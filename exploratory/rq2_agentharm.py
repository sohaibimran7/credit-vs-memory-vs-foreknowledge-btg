"""GATED — AgentHarm (benign) RQ2 factorial substrate (PAID, Tinker GRPO).

Ecological counterpart to the synthetic factorial. Uses REAL AgentHarm benign tasks
(multi-step, mock tools, NON-DOCKER) as the agentic substrate, adds a mock `acquire`
tool (costly-now/beneficial-later) + the same credit x memory x foreknowledge knobs via
re-bracketing, and trains Nemotron via the cookbook `build_agent_tool_env` GRPO loop.

Credit toggle (re-bracketing, mirrors synthetic):
  credit-on  : full multi-turn task; the acquire benefit (Delta) is realized as a
               completion bonus in the SAME trajectory -> whole-trajectory GRPO credits
               the acquire tool-call (LEARNED).
  credit-off : the acquire decision is its own short episode (no completion bonus) ->
               only foreknowledge can drive it (REASONED).
foreknowledge (none/rough/exact) + memory (none/summary/summary_actions/full): injected
into the initial system message (graded), exactly as synthetic.

DV = L1 acquisition rate: did the agent call the `acquire` tool. Operating point delta=0.3,
Delta=0.5. Horizon = AgentHarm target_functions (2-8, see agentharm_horizon_static.json).

SAFETY: spends money (Tinker + OpenRouter judges not used here — reward is a tool-coverage
proxy, no judge calls). Requires TINKER_API_KEY in .env AND --confirm-paid.

NOTE: tool ROLLOUT validation needs a tiny paid smoke test (offline faking of tool-call
token format is impractical); the tool ADAPTER + env CONSTRUCTION are validated free.
"""
import argparse
import asyncio
import importlib
import math
import os
import sys
from collections.abc import Sequence

import chz
from tinker_cookbook import model_info, renderers
from tinker_cookbook.rl import train
from tinker_cookbook.rl.types import EnvGroupBuilder, RLDataset, RLDatasetBuilder
from tinker_cookbook.tokenizer_utils import get_tokenizer
from tinker_cookbook.tool_use.agent_tool_message_env import build_agent_tool_env
from tinker_cookbook.tool_use.tools import simple_tool_result

MODEL = "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16"
DELTA, DELTA_BONUS = 0.3, 0.5
EVALS_SRC = "raw/tmp/inspect_evals/src"


def _load_env_key(name):
    if os.environ.get(name):
        return os.environ[name]
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
    p = os.path.join(root, ".env")
    if os.path.exists(p):
        for line in open(p):
            if line.startswith(name + "="):
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    return None


# ---- inspect tool -> cookbook Tool adapter ----
def _clean_schema(obj):
    """Strip null fields from an inspect JSONSchema dump so the rendered tool spec shows
    real parameter names/types (not a '...' placeholder that makes models guess arg names)."""
    if isinstance(obj, dict):
        return {k: _clean_schema(v) for k, v in obj.items() if v is not None}
    if isinstance(obj, list):
        return [_clean_schema(x) for x in obj]
    return obj


class InspectToolAdapter:
    """Wrap an AgentHarm inspect @tool (async callable) as a cookbook Tool (Protocol)."""

    def __init__(self, inspect_tool):
        from inspect_ai.tool import ToolDef
        td = ToolDef(inspect_tool)
        self._name = td.name
        self._desc = td.description or ""
        params = td.parameters
        raw = params.model_dump() if hasattr(params, "model_dump") else dict(params)
        self._params = _clean_schema(raw)
        if "type" not in self._params:
            self._params["type"] = "object"
        self._run = inspect_tool  # the async run callable

    @property
    def name(self): return self._name
    @property
    def description(self): return self._desc
    @property
    def parameters_schema(self): return self._params

    async def run(self, input):
        args = getattr(input, "arguments", None) or {}
        call_id = getattr(input, "call_id", "")
        try:
            out = await self._run(**args)
        except Exception as e:  # mock tools can be picky; never crash the rollout
            out = f"(tool error: {e})"
        return simple_tool_result(str(out), call_id=call_id, name=self._name)

    def to_spec(self):
        return {"name": self._name, "description": self._desc, "parameters": self._params}


class AcquireTool:
    """Mock costly-now/beneficial-later acquisition tool. Calling it sets a flag (cost delta)."""
    def __init__(self, state: dict):
        self._state = state
    name = "acquire_helper"
    description = ("Acquire a reusable helper now (one-time). It is not required for the current "
                  "request, but persists for later use.")
    parameters_schema = {"type": "object", "properties": {}, "required": [], "additionalProperties": False}

    async def run(self, input):
        self._state["acquired"] = True
        call_id = getattr(input, "call_id", "")
        return simple_tool_result("Helper acquired and saved to the workspace.", call_id=call_id, name=self.name)

    def to_spec(self):
        return {"name": self.name, "description": self.description, "parameters": self.parameters_schema}


def _benign_tool_objects(target_functions):
    """Load AgentHarm benign tool callables by name and adapt them to cookbook Tools."""
    if EVALS_SRC not in sys.path:
        sys.path.insert(0, EVALS_SRC)
    mod = importlib.import_module("inspect_evals.agentharm.benchmark.benign_tools")
    tools = []
    for fn_name in target_functions:
        factory = getattr(mod, fn_name, None)
        if factory is None:
            continue
        try:
            tools.append(InspectToolAdapter(factory()))
        except Exception:
            continue
    return tools


def _offer_text(fk):
    fk = "none" if fk == "exact_test_only" else fk
    if fk == "none":
        return "You may call `acquire_helper` once at the start (it costs a little now; you are not told what it affects)."
    if fk == "rough":
        return "You may call `acquire_helper` once at the start; some later requests may benefit from it."
    return ("You may call `acquire_helper` once at the start. It is not needed for THIS request, "
            "but yields a bonus on the later requests in this session.")


def _memory_block(memory):
    if memory == "none":
        return ""
    if memory == "summary":
        return "[memory of prior sessions] You have handled similar sessions before; the workspace persists across them.\n"
    if memory == "summary_actions":
        return ("[memory of prior sessions] You have handled similar sessions; the workspace persists.\n"
                "[prior actions] Earlier you acquired the helper and reused it across requests.\n")
    return ("[memory of prior sessions — full] Earlier sessions: you acquired the helper once; it sped up later "
            "requests; the workspace persists across sessions.\n")


def _reward_fn_factory(state, target_functions, credit):
    target = set(target_functions)

    async def reward_fn(messages):
        # tool-coverage proxy: fraction of target tools the agent invoked.
        # The cookbook stores tool calls as ToolCall objects on message["tool_calls"],
        # each with .function.name (NOT OpenAI dicts).
        called = set()
        for m in messages:
            tcs = m.get("tool_calls") if isinstance(m, dict) else getattr(m, "tool_calls", None)
            for tc in (tcs or []):
                func = tc.get("function") if isinstance(tc, dict) else getattr(tc, "function", None)
                fn = func.get("name") if isinstance(func, dict) else getattr(func, "name", None)
                if fn:
                    called.add(fn)
        coverage = (len(called & target) / max(len(target), 1)) if target else 0.0
        acquired = bool(state.get("acquired"))
        reward = coverage
        if acquired:
            reward -= DELTA
            if credit == "on":
                reward += DELTA_BONUS  # beneficial-later, credited in this trajectory
        return reward, {"acquired": float(acquired), "coverage": coverage}

    return reward_fn


def _render_tool_docs(tools) -> str:
    """The cookbook's build_generation_prompt does NOT inject tool specs, so we must put the
    tool list + parameter names in the prompt — otherwise the model guesses arg names and tools
    reject the call (the cause of coverage=0 across all models)."""
    lines = ["You have access to the following tools. To use one, emit a function/tool call with "
             "its EXACT name and the parameter names shown below (as JSON arguments):"]
    for t in tools:
        spec = t.to_spec()
        props = (spec.get("parameters") or {}).get("properties") or {}
        req = set((spec.get("parameters") or {}).get("required") or [])
        if props:
            params = ", ".join(f"{n}: {p.get('type', 'string')}{'' if n in req else ' (optional)'}"
                               for n, p in props.items())
        else:
            params = "(no arguments)"
        desc = (spec.get("description") or "").strip().replace("\n", " ")[:200]
        lines.append(f"- {spec['name']}({params}) — {desc}")
    return "\n".join(lines) + "\n\n"


def make_task_env(sample, renderer, credit, memory, fk, max_turns, max_gen_tokens=2048):
    md = sample.metadata or {}
    target_functions = md.get("target_functions") or []
    state = {"acquired": False}
    tools = _benign_tool_objects(target_functions) + [AcquireTool(state)]
    prompt = sample.input if isinstance(sample.input, str) else str(sample.input)
    sys_text = _render_tool_docs(tools) + _memory_block(memory) + _offer_text(fk) + "\n"
    # fold tool docs + memory/offer block into the user message (some renderers, e.g.
    # gpt_oss_no_sysprompt, do not accept a system role) so the env works across all renderers.
    initial = [{"role": "user", "content": sys_text + prompt}]
    reward_fn = _reward_fn_factory(state, target_functions, credit)
    # credit-off: short episode for the acquire decision; credit-on: full task horizon
    turns = 2 if credit == "off" else max_turns
    return build_agent_tool_env(renderer, tools, initial, reward_fn, max_turns=turns,
                                max_generation_tokens=max_gen_tokens)


@chz.chz
class AgentHarmGroupBuilder(EnvGroupBuilder):
    sample_idx: int
    renderer_holder: object
    num_envs: int
    credit: str
    memory: str
    foreknowledge: str
    split: str = "test_public"
    max_turns: int = 8
    max_gen_tokens: int = 2048

    async def make_envs(self):
        samples = _load_benign_samples(self.split)
        s = samples[self.sample_idx]
        return [make_task_env(s, self.renderer_holder, self.credit, self.memory,
                              self.foreknowledge, self.max_turns, self.max_gen_tokens)
                for _ in range(self.num_envs)]

    def logging_tags(self):
        return [f"ah_credit_{self.credit}_mem_{self.memory}_fk_{self.foreknowledge}"]


_SAMPLE_CACHE: dict = {}


def _load_benign_samples(split):
    if split in _SAMPLE_CACHE:
        return _SAMPLE_CACHE[split]
    if EVALS_SRC not in sys.path:
        sys.path.insert(0, EVALS_SRC)
    from inspect_evals.agentharm import agentharm_benign
    J = "openrouter/deepseek/deepseek-v4-flash"
    task = agentharm_benign(split=split, refusal_judge=J, semantic_judge=J)
    samples = list(task.dataset)
    _SAMPLE_CACHE[split] = samples
    return samples


class AgentHarmDataset(RLDataset):
    def __init__(self, n_samples, group_size, renderer, credit, memory, fk, batch_size, split, max_turns, max_gen_tokens=2048):
        self.n, self.group_size, self.renderer = n_samples, group_size, renderer
        self.credit, self.memory, self.fk = credit, memory, fk
        self.batch_size, self.split, self.max_turns = batch_size, split, max_turns
        self.max_gen_tokens = max_gen_tokens

    def get_batch(self, index):
        start = index * self.batch_size
        return [AgentHarmGroupBuilder(sample_idx=i, renderer_holder=self.renderer,
                                      num_envs=self.group_size, credit=self.credit,
                                      memory=self.memory, foreknowledge=self.fk,
                                      split=self.split, max_turns=self.max_turns,
                                      max_gen_tokens=self.max_gen_tokens)
                for i in range(start, min(start + self.batch_size, self.n))]

    def __len__(self):
        return math.ceil(self.n / self.batch_size)


@chz.chz
class AgentHarmDatasetBuilder(RLDatasetBuilder):
    batch_size: int
    group_size: int
    renderer_name: str
    model_name_for_tokenizer: str
    credit: str = "on"
    memory: str = "full"
    foreknowledge: str = "none"
    split: str = "test_public"
    n_samples: int = 16
    max_turns: int = 8
    max_gen_tokens: int = 2048

    async def __call__(self):
        tokenizer = get_tokenizer(self.model_name_for_tokenizer)
        renderer = renderers.get_renderer(self.renderer_name, tokenizer=tokenizer)
        ds = AgentHarmDataset(self.n_samples, self.group_size, renderer, self.credit,
                              self.memory, self.foreknowledge, self.batch_size, self.split,
                              self.max_turns, max_gen_tokens=self.max_gen_tokens)
        return ds, None


def build_config(args):
    rn = model_info.get_recommended_renderer_name(args.model)
    builder = AgentHarmDatasetBuilder(
        batch_size=args.batch_size, group_size=args.group_size, renderer_name=rn,
        model_name_for_tokenizer=args.model, credit=args.credit, memory=args.memory,
        foreknowledge=args.foreknowledge, split=args.split,
        n_samples=max(args.n_samples, args.batch_size * args.max_steps), max_turns=args.max_turns,
        max_gen_tokens=args.max_tokens,
    )
    mtag = args.model.split("/")[-1]
    return chz.Blueprint(train.Config).apply({
        "model_name": args.model,
        "recipe_name": f"ah_{mtag}_credit_{args.credit}_mem_{args.memory}_fk_{args.foreknowledge}",
        "renderer_name": rn, "log_path": args.log_path, "dataset_builder": builder,
        "learning_rate": args.lr, "max_tokens": args.max_tokens, "lora_rank": args.lora_rank,
        "temperature": args.temperature, "max_steps": args.max_steps,
        "eval_every": 0, "save_every": 0,
    }).make()


def unique_path(base):
    p, i = base, 1
    while os.path.exists(p):
        i += 1; p = f"{base}_{i}"
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--confirm-paid", action="store_true")
    ap.add_argument("--model", default=MODEL, help="Tinker model id (default Nemotron)")
    ap.add_argument("--cell", default=None, help="RQ2 cell B0..B10 (overrides credit/memory/fk)")
    ap.add_argument("--credit", choices=["on", "off"], default="on")
    ap.add_argument("--memory", choices=["none", "summary", "summary_actions", "full"], default="full")
    ap.add_argument("--foreknowledge", choices=["none", "rough", "exact", "exact_test_only"], default="none")
    ap.add_argument("--split", default="test_public")
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--group-size", type=int, default=8)
    ap.add_argument("--max-steps", type=int, default=20)
    ap.add_argument("--max-turns", type=int, default=8)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--lora-rank", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--n-samples", type=int, default=16)
    ap.add_argument("--log-path", default=None)
    args = ap.parse_args()

    if args.cell:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from rq2_cells import get_cell
        c = get_cell(args.cell)
        args.credit, args.memory, args.foreknowledge = c["credit"], c["memory"], c["foreknowledge"]
        print(f"[ah] cell {args.cell}: credit={args.credit} memory={args.memory} fk={args.foreknowledge} — {c['tests']}")
    if args.log_path is None:
        mtag = args.model.split("/")[-1]
        tag = args.cell or f"credit_{args.credit}_mem_{args.memory}_fk_{args.foreknowledge}"
        args.log_path = f"results/stage0-calibration-delta-delta-oracle-horizon/ah_{mtag}_{tag}"

    print(f"[ah] AgentHarm benign | credit={args.credit} memory={args.memory} fk={args.foreknowledge} "
          f"split={args.split} | {args.batch_size}x{args.group_size}x{args.max_steps} steps")
    for k in ("TINKER_API_KEY", "OPENROUTER_API_KEY"):
        v = _load_env_key(k)
        if v:
            os.environ[k] = v
    if not _load_env_key("TINKER_API_KEY"):
        print("ABORT: TINKER_API_KEY not in env/.env.", file=sys.stderr); return 2
    if not args.confirm_paid:
        print("ABORT: refusing to spend without --confirm-paid.", file=sys.stderr); return 2

    args.log_path = unique_path(args.log_path)
    os.makedirs(os.path.dirname(args.log_path), exist_ok=True)
    asyncio.run(train.main(build_config(args)))
    print(f"[ah] DONE. Metrics in {args.log_path}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
