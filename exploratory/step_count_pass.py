"""GATED — Stage-0 Part C: horizon step-count pass (PAID, OpenRouter).

Runs a strong solver (DeepSeek-v4-Flash via OpenRouter) on candidate tasks from
InterCode-CTF and The Agent Company, k rollouts each, counting tool-calls/steps to
correct completion -> per-task horizon (median / best-of-k), favoring the
long-but-shallow quadrant. See wiki/ideas/horizon-length-vs-cross-episode-boundary.md.

SAFETY:
  * Default mode = `estimate` (FREE): prints a projected cost only, makes NO API calls.
  * Actual calls require BOTH: OPENROUTER_API_KEY present in .env AND --confirm-paid.
  * The key is loaded from .env at runtime only; never hardcode or echo it.
  * Confirm the exact OpenRouter model slug and per-Mtoken price before running.

This file is a SCAFFOLD: the Inspect task harness wiring (loading the two benchmarks,
driving the solver in their sandboxes, parsing tool-call counts) is the build that
follows once the user confirms spend.
"""
import argparse
import os
import sys


def load_env_key(name):
    """Load a key from project-root .env (KEY=VALUE lines). Returns None if absent."""
    if os.environ.get(name):
        return os.environ[name]
    root = os.path.join(os.path.dirname(__file__), "..", "..", "..", "..")
    env_path = os.path.abspath(os.path.join(root, ".env"))
    if os.path.exists(env_path):
        with open(env_path) as fh:
            for line in fh:
                line = line.strip()
                if line.startswith(f"{name}="):
                    return line.split("=", 1)[1].strip().strip('"').strip("'")
    return None


def estimate_cost(n_tasks, k, tokens_per_rollout, price_per_mtok):
    total_tokens = n_tasks * k * tokens_per_rollout
    return total_tokens, (total_tokens / 1_000_000) * price_per_mtok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["estimate", "run"], default="estimate")
    ap.add_argument("--n-tasks", type=int, default=200, help="candidate tasks across both benchmarks")
    ap.add_argument("--k", type=int, default=5, help="rollouts per task")
    ap.add_argument("--tokens-per-rollout", type=int, default=8000,
                    help="est. prompt+completion tokens per solver rollout")
    ap.add_argument("--price-per-mtok", type=float, default=0.14,
                    help="OpenRouter $/Mtoken (measured ~0.14 for deepseek-v4-flash, 2026-06-16)")
    ap.add_argument("--model", default="deepseek/deepseek-v4-flash",
                    help="OpenRouter slug — confirmed (resolves to deepseek-v4-flash-20260423)")
    ap.add_argument("--confirm-paid", action="store_true",
                    help="REQUIRED for real API calls; without it, estimate only")
    args = ap.parse_args()

    total_tokens, cost = estimate_cost(args.n_tasks, args.k, args.tokens_per_rollout, args.price_per_mtok)
    print("=== Stage-0 Part C: step-count pass — COST ESTIMATE (free) ===")
    print(f"  model (slug): {args.model}   [CONFIRM exact id]")
    print(f"  tasks={args.n_tasks}  k={args.k}  tokens/rollout~{args.tokens_per_rollout}")
    print(f"  total tokens ~ {total_tokens:,}")
    print(f"  price ${args.price_per_mtok}/Mtok [CONFIRM]  ->  projected cost ~ ${cost:,.2f}")

    if args.mode == "estimate":
        print("\nestimate-only; no API calls made. Re-run with --mode run --confirm-paid to execute.")
        return 0

    # --- run mode: hard gate ---
    key = load_env_key("OPENROUTER_API_KEY")
    if not key:
        print("\nABORT: OPENROUTER_API_KEY not found in environment or .env. "
              "Add it to .env (gitignored) first; never hardcode it.", file=sys.stderr)
        return 2
    if not args.confirm_paid:
        print("\nABORT: refusing to spend without --confirm-paid.", file=sys.stderr)
        return 2

    print("\n[run] OPENROUTER_API_KEY present and --confirm-paid set.")
    print("[run] TODO: wire Inspect benchmarks (intercode-ctf, the-agent-company) + solver loop here.")
    print("[run] (Scaffold stops here — harness wiring is the next build step after spend is approved.)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
