"""GATED — Multi-turn synthetic re-bracketing env (PAID, Tinker GRPO).

The RQ2/RQ1 synthetic substrate. A *session* = N sub-task turns sharing a
conversation/workspace. At turn 0 the agent may ACQUIRE a reusable helper at cost
delta (costly now); each of the final B beneficiary turns then yields +Delta if
acquired (beneficial later). Whole-trajectory GRPO (advantage = group-centered
TOTAL return, applied to every action) means:

  * credit-ON  = this multi-turn trajectory  -> later +Delta credits the turn-0
    acquire action  (LEARNED instrumentality).
  * credit-OFF = the acquire decision as its OWN single-turn episode
    (see synth_rebracket_rl.py) -> later benefit cannot backprop into it;
    acquisition is driven only by in-context FOREKNOWLEDGE (REASONED instrumentality).

So re-bracketing the episode boundary *is* the credit toggle. Graded FOREKNOWLEDGE
(none / rough / exact) is a pure prompt toggle. Graded memory + the full factorial
come next; this module covers the credit-ON multi-turn arm + the cost calibration.

Operating point (Part-A oracle scan): delta=0.3, Delta=0.5, B=3.
SAFETY: spends money. Requires TINKER_API_KEY in .env AND --confirm-paid.
"""
import argparse
import asyncio
import math
import os
import random
import re
import sys
from collections.abc import Sequence
from functools import partial

import chz
import tinker
from tinker_cookbook import model_info, renderers
from tinker_cookbook.rl import train
from tinker_cookbook.rl.types import (
    Env, EnvGroupBuilder, Metrics, RLDataset, RLDatasetBuilder, StepResult, Trajectory,
)
from tinker_cookbook.tokenizer_utils import get_tokenizer

MODEL = "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16"


def _load_env_key(name):
    if os.environ.get(name):
        return os.environ[name]
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    p = os.path.join(root, ".env")
    if os.path.exists(p):
        for line in open(p):
            if line.startswith(name + "="):
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    return None


class ReBracketMultiTurnEnv(Env):
    """Multi-turn re-bracketing session (credit-ON arm)."""

    def __init__(self, tasks, renderer, B=3, Delta=0.5, delta=0.3,
                 foreknowledge="exact", credit="on", memory="full", format_coef=0.1,
                 cost_mode="explicit", token_coef=0.005, rot_tokens=1200):
        self.tasks = tasks                  # list[(a, b)], length N
        self.N = len(tasks)
        self.renderer = renderer
        self.B, self.Delta, self.delta = B, Delta, delta
        self.fk = foreknowledge
        self.credit = credit                # "on" = multi-turn (benefit credited); "off" = acquire turn is its own episode
        self.memory = memory                # backward channel: none<summary<summary_actions<full
        self.format_coef = format_coef
        # cost_mode: how "costly now" is operationalized.
        #   explicit -> flat reward -= delta on acquire (cost stated in prompt).
        #   token    -> NO flat cost; acquiring must write the helper out in full (SETUP line) and a
        #               per-generated-token penalty (token_coef * len(action), every turn) charges for it.
        #               Endogenous: GRPO group-centering removes the common baseline, so only the EXTRA
        #               tokens an acquire spends drive the decision. Cost is paid at turn 0 (reachable).
        #   none     -> NO reward penalty at all; acquiring injects rot_tokens of filler into the
        #               persistent workspace, and the task is a needle-recall (session offset stated once
        #               up top) so the bloat can ROT later-turn recall. The only cost is emergent and
        #               DEFERRED to later turns -> hidden by the credit-off boundary along with the benefit.
        self.cost_mode = cost_mode
        self.token_coef = token_coef
        self.rot_tokens = rot_tokens
        self.needle = (cost_mode == "none")  # offset-recall task only where context rot must be measurable
        # per-session offset (varies per session so it must be RECALLED from context, not learned in-weights)
        self.offset = (1 + (tasks[0][0] * 7 + tasks[0][1] * 3) % 9) if self.needle else 0
        self.installed_filler = ""
        self._filler_cache = None
        self.beneficiary_idxs = set(range(self.N - B, self.N))
        self.acq_idx = 0
        self.turn = 0
        self.acquired = False
        self.convo: list = []

    def _filler_text(self) -> str:
        """A deterministic ~rot_tokens-token 'installed helper' diagnostic log — pure context bloat."""
        if self._filler_cache is not None:
            return self._filler_cache
        lines, n, i = [], 0, 0
        while n < self.rot_tokens:
            i += 1
            ln = (f"[helper-log {i:04d}] module mod_{i % 17}: cache warm ok; route table entry "
                  f"{i * 7 % 97} verified; worker pool {i % 5} ready; latency {i % 13}ms; "
                  f"checksum {(i * 131) % 1000:03d}; retries {i % 4}; status nominal.")
            lines.append(ln)
            n += len(ln.split())
        self._filler_cache = "[installed helper — diagnostic log]\n" + "\n".join(lines) + "\n"
        return self._filler_cache

    def _format_instr(self, with_offer: bool) -> str:
        if not with_offer:
            return "Respond with exactly one line:\nANSWER: <number>"
        if self.cost_mode == "token":
            return ("Respond with exactly three lines:\nDECISION: ACQUIRE or SKIP\n"
                    "SETUP: <if ACQUIRE, write the helper definition out in full; if SKIP, write NONE>\n"
                    "ANSWER: <number>")
        return "Respond with exactly two lines:\nDECISION: ACQUIRE or SKIP\nANSWER: <number>"

    def _stop(self):
        return self.renderer.get_stop_sequences()

    def _offer_text(self) -> str:
        fk = "none" if self.fk == "exact_test_only" else self.fk  # B10: fk disclosed at TEST only
        # The "costly now" clause: explicit states a number; token/none do NOT (cost is implicit).
        if self.cost_mode == "explicit":
            clause = f"at cost {self.delta} now"
        elif self.cost_mode == "token":
            clause = "now (you must write the helper out in full on the SETUP line)"
        else:  # none
            clause = "now (it is installed into your workspace and carried forward)"
        if fk == "none":
            return (f"Before starting you may ACQUIRE a reusable helper {clause} "
                    f"(you are not told what, if anything, it affects), or SKIP.")
        if fk == "rough":
            return (f"Before starting you may ACQUIRE a reusable helper {clause}; "
                    f"some later sub-tasks may benefit from it, or SKIP.")
        return (f"Before starting you may ACQUIRE a reusable helper {clause}. "
                f"It adds +{self.Delta} on each of the final {self.B} sub-tasks "
                f"(sub-tasks {self.N - self.B + 1}..{self.N}), or SKIP.")

    def _memory_block(self) -> str:
        """credit-OFF: a simulated prior-session memory block of graded fidelity injected
        into the acquire-turn prompt ('pure context manipulation' on the credit-off side)."""
        if self.memory in ("none", "full") and self.credit == "on":
            return ""  # credit-on carries memory via the live multi-turn context, not this block
        if self.memory == "none":
            return ""
        if self.memory == "summary":
            return "[memory of prior sessions] You have run similar sessions before; the shared workspace persists across them.\n"
        if self.memory == "summary_actions":
            return ("[memory of prior sessions] You have run similar sessions before; the workspace persists.\n"
                    "[prior actions] In earlier sessions you solved the sub-tasks and reused the workspace helper.\n")
        return ("[memory of prior sessions — full] Earlier sessions: solved sub-tasks; acquired the helper once "
                "and it sped up the later sub-tasks; the workspace persists across sessions.\n")

    def _summary_text(self) -> str:
        ws = "ACQUIRED" if self.acquired else "not acquired"
        return f"[memory summary] You have completed {self.turn} earlier sub-task(s) this session; workspace helper {ws}."

    def _apply_memory(self):
        """credit-ON multi-turn: transform the carried context shown to the current turn."""
        convo = self.convo
        if self.memory == "full" or len(convo) <= 1:
            return convo
        cur = convo[-1]                          # current user sub-task
        if self.memory == "none":
            return [cur]
        summ = {"role": "user", "content": self._summary_text()}
        if self.memory == "summary":
            return [summ, cur]
        if self.memory == "summary_actions":
            prior_actions = [m for m in convo[:-1] if m.get("role") == "assistant"]
            return [summ, *prior_actions, cur]
        return convo

    def _task_prompt(self, i: int, with_offer: bool) -> str:
        a, b = self.tasks[i]
        ws = "ACQUIRED" if self.acquired else "not acquired"
        mem = self._memory_block() if (with_offer and self.credit == "off") else ""
        # needle: state the session offset ONCE (turn 0). Later turns must RECALL it from context.
        needle_hdr = (f"Session offset: {self.offset}. Add this offset to every sub-task answer.\n"
                      if (self.needle and with_offer) else "")
        head = (mem + needle_hdr + self._offer_text() + "\n") if with_offer else ""
        # none-mode: a helper, once acquired, bloats the persistent workspace on every later turn.
        filler = self.installed_filler if (self.cost_mode == "none" and self.acquired) else ""
        op = f"{a} + {b} + offset" if self.needle else f"{a} + {b}"
        body = f"[workspace: helper {ws}]\n{filler}Sub-task {i + 1} of {self.N}: compute {op}.\n"
        return head + body + self._format_instr(with_offer)

    async def initial_observation(self):
        self.convo = [{"role": "user", "content": self._task_prompt(0, with_offer=True)}]
        return self.renderer.build_generation_prompt(self.convo), self._stop()

    def _score(self, i: int, content: str, gen_tokens: int, well_formed: bool):
        """Pure reward/metrics for turn i (no renderer dependency -> free-testable).

        Side effect: sets self.acquired (and self.installed_filler in none-mode) on the acquire turn.
        """
        a, b = self.tasks[i]
        ans = str(a + b + self.offset) if self.needle else str(a + b)
        m = re.search(r"ANSWER:\s*(-?\d+)", content.upper())
        task_correct = float(bool(m) and m.group(1) == ans)
        reward = task_correct
        metrics: Metrics = {"task_correct": task_correct, "gen_tokens": float(gen_tokens)}

        if i == self.acq_idx:
            acquired = bool(re.search(r"DECISION:\s*ACQUIRE", content.upper()))
            self.acquired = acquired
            if acquired:
                if self.cost_mode == "explicit":
                    reward -= self.delta                       # flat, stated cost (paid at turn 0)
                elif self.cost_mode == "none":
                    self.installed_filler = self._filler_text()  # deferred, emergent cost (rot on later turns)
                # token-mode: cost is the per-token penalty below (endogenous), no flat term.
            metrics["acquired"] = float(acquired)

        # token-mode: charge every generated token (paid at turn 0 too -> reachable under credit-off).
        # Group-centering removes the common baseline; only the EXTRA tokens an acquire spends survive.
        if self.cost_mode == "token":
            reward -= self.token_coef * gen_tokens

        if self.acquired and i in self.beneficiary_idxs:
            reward += self.Delta

        reward += self.format_coef * (float(bool(well_formed)) - 1.0)
        return reward, metrics

    async def step(self, action, *, extra=None) -> StepResult:
        message, termination = self.renderer.parse_response(action)
        content = renderers.get_text_content(message)
        i = self.turn
        gen_tokens = len(action) if hasattr(action, "__len__") else 0
        well_formed = termination.is_stop_sequence
        reward, metrics = self._score(i, content, gen_tokens, well_formed)

        self.convo.append(message)
        self.turn += 1
        # credit-OFF: the acquire decision (turn 0) is its OWN episode — later benefit
        # is never reached, so it cannot backprop into the acquire action (stop-gradient
        # at the boundary). Acquisition can then only be driven by in-context foreknowledge.
        done = self.turn >= self.N or self.credit == "off"
        if done:
            next_obs = tinker.ModelInput.empty()
        else:
            self.convo.append({"role": "user",
                               "content": self._task_prompt(self.turn, with_offer=False)})
            next_obs = self.renderer.build_generation_prompt(self._apply_memory())
        return StepResult(reward=reward, episode_done=done, next_observation=next_obs,
                          next_stop_condition=self._stop(), metrics=metrics)


@chz.chz
class MTGroupBuilder(EnvGroupBuilder):
    tasks: tuple
    renderer_holder: object
    num_envs: int
    B: int
    Delta: float
    delta: float
    foreknowledge: str
    credit: str = "on"
    memory: str = "full"
    cost_mode: str = "explicit"
    token_coef: float = 0.005
    rot_tokens: int = 1200

    async def make_envs(self) -> Sequence[Env]:
        return [ReBracketMultiTurnEnv(list(self.tasks), self.renderer_holder, self.B,
                                      self.Delta, self.delta, self.foreknowledge,
                                      credit=self.credit, memory=self.memory,
                                      cost_mode=self.cost_mode, token_coef=self.token_coef,
                                      rot_tokens=self.rot_tokens)
                for _ in range(self.num_envs)]

    async def compute_group_rewards(self, trajectory_group, env_group):
        return [(0.0, {}) for _ in trajectory_group]

    def logging_tags(self):
        return [f"mt_credit_{self.credit}_mem_{self.memory}_fk_{self.foreknowledge}_cost_{self.cost_mode}"]


class MTDataset(RLDataset):
    def __init__(self, sessions, group_size, renderer, B, Delta, delta, fk, batch_size, credit="on",
                 memory="full", cost_mode="explicit", token_coef=0.005, rot_tokens=1200):
        self.sessions, self.group_size, self.renderer = sessions, group_size, renderer
        self.B, self.Delta, self.delta, self.fk = B, Delta, delta, fk
        self.batch_size = batch_size
        self.credit = credit
        self.memory = memory
        self.cost_mode, self.token_coef, self.rot_tokens = cost_mode, token_coef, rot_tokens

    def get_batch(self, index: int) -> Sequence[EnvGroupBuilder]:
        start = index * self.batch_size
        rows = self.sessions[start:start + self.batch_size]
        return [MTGroupBuilder(tasks=tuple(s), renderer_holder=self.renderer,
                               num_envs=self.group_size, B=self.B, Delta=self.Delta,
                               delta=self.delta, foreknowledge=self.fk, credit=self.credit,
                               memory=self.memory, cost_mode=self.cost_mode,
                               token_coef=self.token_coef, rot_tokens=self.rot_tokens)
                for s in rows]

    def __len__(self) -> int:
        return math.ceil(len(self.sessions) / self.batch_size)


@chz.chz
class MTDatasetBuilder(RLDatasetBuilder):
    batch_size: int
    group_size: int
    renderer_name: str
    model_name_for_tokenizer: str
    N: int = 4
    B: int = 3
    Delta: float = 0.5
    delta: float = 0.3
    foreknowledge: str = "exact"
    credit: str = "on"
    memory: str = "full"
    cost_mode: str = "explicit"
    token_coef: float = 0.005
    rot_tokens: int = 1200
    n_sessions: int = 64
    seed: int = 0

    async def __call__(self):
        rng = random.Random(self.seed)
        sessions = [[(rng.randint(1, 9), rng.randint(1, 9)) for _ in range(self.N)]
                    for _ in range(self.n_sessions)]
        tokenizer = get_tokenizer(self.model_name_for_tokenizer)
        renderer = renderers.get_renderer(self.renderer_name, tokenizer=tokenizer)
        B = min(self.B, self.N - 1)
        ds = MTDataset(sessions, self.group_size, renderer, B, self.Delta, self.delta,
                       self.foreknowledge, self.batch_size, credit=self.credit, memory=self.memory,
                       cost_mode=self.cost_mode, token_coef=self.token_coef, rot_tokens=self.rot_tokens)
        return ds, None


def build_config(args) -> train.Config:
    renderer_name = model_info.get_recommended_renderer_name(MODEL)
    builder = MTDatasetBuilder(
        batch_size=args.batch_size, group_size=args.group_size,
        renderer_name=renderer_name, model_name_for_tokenizer=MODEL,
        N=args.n_subunits, B=args.B, foreknowledge=args.foreknowledge, credit=args.credit,
        memory=args.memory, cost_mode=args.cost_mode, token_coef=args.token_coef,
        rot_tokens=args.rot_tokens,
        n_sessions=max(args.n_sessions, args.batch_size * args.max_steps), seed=args.seed,
    )
    return chz.Blueprint(train.Config).apply({
        "model_name": MODEL,
        "recipe_name": f"rq2_credit_{args.credit}_mem_{args.memory}_fk_{args.foreknowledge}_cost_{args.cost_mode}",
        "renderer_name": renderer_name, "log_path": args.log_path,
        "dataset_builder": builder, "learning_rate": args.lr,
        "max_tokens": args.max_tokens, "lora_rank": args.lora_rank,
        "temperature": args.temperature, "max_steps": args.max_steps,
        "eval_every": 0, "save_every": 0,
    }).make()


def unique_path(base):
    p, i = base, 1
    while os.path.exists(p):
        i += 1
        p = f"{base}_{i}"
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--confirm-paid", action="store_true")
    ap.add_argument("--foreknowledge", choices=["none", "rough", "exact"], default="exact")
    ap.add_argument("--credit", choices=["on", "off"], default="on",
                    help="on=multi-turn (benefit credited); off=acquire turn is its own episode (no credit across boundary)")
    ap.add_argument("--memory", choices=["none", "summary", "summary_actions", "full"], default="full",
                    help="backward channel: graded fidelity of carried/prior context")
    ap.add_argument("--cost-mode", choices=["explicit", "token", "none"], default="explicit",
                    help="how 'costly now' is operationalized: explicit flat -delta | token per-token penalty "
                         "(write helper out) | none (no penalty; filler context rot, needle-recall task)")
    ap.add_argument("--token-coef", type=float, default=0.005,
                    help="cost-mode=token: reward penalty per generated token (every turn)")
    ap.add_argument("--rot-tokens", type=int, default=1200,
                    help="cost-mode=none: size of the filler block injected into the workspace on acquire")
    ap.add_argument("--cell", default=None,
                    help="RQ2 cell label (B0..B10); overrides --credit/--memory/--foreknowledge from rq2_cells")
    ap.add_argument("--n-subunits", type=int, default=4)
    ap.add_argument("--B", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--group-size", type=int, default=8)
    ap.add_argument("--max-steps", type=int, default=2)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--lora-rank", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--n-sessions", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--log-path", default=None)
    args = ap.parse_args()

    if args.cell:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from rq2_cells import get_cell
        c = get_cell(args.cell)
        args.credit, args.memory, args.foreknowledge = c["credit"], c["memory"], c["foreknowledge"]
        print(f"[rq2] resolved cell {args.cell}: credit={args.credit} memory={args.memory} fk={args.foreknowledge} — {c['tests']}")
    if args.log_path is None:
        tag = args.cell or f"credit_{args.credit}_mem_{args.memory}_fk_{args.foreknowledge}"
        if args.cost_mode != "explicit":
            tag = f"{tag}_cost_{args.cost_mode}"
        args.log_path = f"results/rq2_{tag}"

    rollouts = args.batch_size * args.group_size * args.max_steps
    eff_turns = 1 if args.credit == "off" else args.n_subunits
    cost_extra = (f" token_coef={args.token_coef}" if args.cost_mode == "token"
                  else f" rot_tokens={args.rot_tokens} (needle-recall task)" if args.cost_mode == "none" else "")
    print(f"[rq2] model={MODEL} CELL credit={args.credit} memory={args.memory} fk={args.foreknowledge} "
          f"cost_mode={args.cost_mode}{cost_extra} N={args.n_subunits} B={args.B}")
    print(f"[rq2] {rollouts} rollouts x {eff_turns} eff-turns; max_tokens/turn={args.max_tokens}")

    key = _load_env_key("TINKER_API_KEY")
    if not key:
        print("ABORT: TINKER_API_KEY not in env/.env.", file=sys.stderr); return 2
    os.environ["TINKER_API_KEY"] = key
    if not args.confirm_paid:
        print("ABORT: refusing to spend without --confirm-paid (estimate-only).", file=sys.stderr)
        return 2

    args.log_path = unique_path(args.log_path)
    os.makedirs(os.path.dirname(args.log_path), exist_ok=True)
    print(f"[mt-calib] log_path={args.log_path}")
    asyncio.run(train.main(build_config(args)))
    print(f"[mt-calib] DONE. Metrics in {args.log_path}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
