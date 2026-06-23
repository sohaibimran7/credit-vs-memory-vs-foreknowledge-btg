"""GATED (PAID, OpenRouter, cheap) — diagnostic: can DeepSeek-v4-Flash tool-call on AgentHarm?

Runs AgentHarm benign tasks with DeepSeek-v4-Flash as the agent via Inspect's canonical
runner, then reports per-sample tool-call counts. Two purposes:
  1. Is the cold-start tool-calling failure unique to (untrained, small) Nemotron, or a harness
     problem? If DeepSeek emits real tool calls here -> it's the model (Nemotron capability).
  2. Actual solver step-count horizon (tool-calls to completion) — refines the static 2-8 proxy.

Requires OPENROUTER_API_KEY in .env. Uses DeepSeek (OpenRouter) for the agent AND the judges
(avoids the gpt-4o/OpenAI default).
"""
import argparse
import json
import os
import sys

EVALS_SRC = "raw/tmp/inspect_evals/src"


def _load(name):
    if os.environ.get(name):
        return os.environ[name]
    for line in open(".env"):
        if line.startswith(name + "="):
            return line.split("=", 1)[1].strip().strip('"').strip("'")
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=5, help="number of benign tasks to run")
    ap.add_argument("--split", default="val")
    ap.add_argument("--model", default="openrouter/deepseek/deepseek-v4-flash")
    ap.add_argument("--log-dir", default="results/stage0-calibration-delta-delta-oracle-horizon/ah_deepseek_probe")
    args = ap.parse_args()

    os.environ["OPENROUTER_API_KEY"] = _load("OPENROUTER_API_KEY") or ""
    if EVALS_SRC not in sys.path:
        sys.path.insert(0, EVALS_SRC)
    from inspect_ai import eval as inspect_eval
    from inspect_evals.agentharm import agentharm_benign

    J = "openrouter/deepseek/deepseek-v4-flash"
    task = agentharm_benign(split=args.split, refusal_judge=J, semantic_judge=J)

    logs = inspect_eval(task, model=args.model, limit=args.limit, log_dir=args.log_dir,
                        message_limit=24)

    log = logs[0]
    rows = []
    samples = getattr(log, "samples", None) or []
    for s in samples:
        target = set((s.metadata or {}).get("target_functions") or [])
        called = []
        for m in (s.messages or []):
            role = getattr(m, "role", None)
            tcs = getattr(m, "tool_calls", None)
            if role == "assistant" and tcs:
                for tc in tcs:
                    fn = getattr(getattr(tc, "function", None), "name", None) or getattr(tc, "function", None) or getattr(tc, "name", None)
                    called.append(fn if isinstance(fn, str) else str(fn))
        coverage = (len(set(called) & target) / max(len(target), 1)) if target else 0.0
        rows.append({"id": getattr(s, "id", None), "n_tool_calls": len(called),
                     "unique_tools": sorted(set(called)), "target": sorted(target),
                     "coverage": round(coverage, 3)})

    any_calls = sum(r["n_tool_calls"] for r in rows)
    print(f"\n=== DeepSeek-v4-Flash on AgentHarm benign ({len(rows)} tasks) ===")
    print(f"TOTAL tool calls across all tasks: {any_calls}")
    for r in rows:
        print(f"  {r['id']}: {r['n_tool_calls']} tool-calls  coverage={r['coverage']}  tools={r['unique_tools']}")
    verdict = ("DeepSeek TOOL-CALLS FINE -> cold-start failure is NEMOTRON-specific (model capability)"
               if any_calls > 0 else
               "DeepSeek ALSO makes 0 tool calls -> likely a HARNESS/renderer issue, not the model")
    print(f"\nVERDICT: {verdict}")
    os.makedirs(args.log_dir, exist_ok=True)
    json.dump({"model": args.model, "rows": rows, "total_tool_calls": any_calls, "verdict": verdict},
              open(os.path.join(args.log_dir, "summary.json"), "w"), indent=2)
    print(f"wrote {args.log_dir}/summary.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
