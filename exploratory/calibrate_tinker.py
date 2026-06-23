"""GATED — Stage-0 Part B: Tinker $/run calibration (PAID, Tinker GRPO LoRA).

Trains 1-2 short-horizon cells (B0 decoupled, B1 credit-on) on the primary model
(Nemotron-3-Nano-30B-A3B) to pin the real $/run and the dominant cost lever
(reasoning-trace length), then projects the full sweep against the $1000 HARD cap.

SAFETY:
  * Default mode = `estimate` (FREE): prints a projected cost only, makes NO API calls.
  * Actual training requires BOTH: TINKER_API_KEY present in .env AND --confirm-paid.
  * The key is loaded from .env at runtime only; never hardcode or echo it.
  * Enforces the $1000 HARD cap: refuses if the projection exceeds it.

This file is a SCAFFOLD: the Inspect<->Tinker GRPO glue + the re-bracketing wrapper
(credit stop-grad / memory / foreknowledge toggles + L1 acquisition DV) is the build
that follows once the user confirms spend.
"""
import argparse
import os
import sys

HARD_CAP_USD = 1000.0


def load_env_key(name):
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


def estimate_cost(steps, rollouts_per_step, tokens_per_rollout, price_per_mtok):
    total_tokens = steps * rollouts_per_step * tokens_per_rollout
    return total_tokens, (total_tokens / 1_000_000) * price_per_mtok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["estimate", "run"], default="estimate")
    ap.add_argument("--cells", type=int, default=2, help="calibration cells (e.g., B0, B1)")
    ap.add_argument("--steps", type=int, default=300, help="GRPO steps per cell")
    ap.add_argument("--rollouts-per-step", type=int, default=16)
    ap.add_argument("--tokens-per-rollout", type=int, default=2048,
                    help="~ reasoning-len cap + task tokens; the main cost lever")
    ap.add_argument("--price-per-mtok", type=float, default=0.25,
                    help="Tinker blended $/Mtok for ~3.2B-active MoE — CONFIRM via calibration")
    ap.add_argument("--full-sweep-cells", type=int, default=33,
                    help="cell-seeds in the full single-model sweep (for projection)")
    ap.add_argument("--confirm-paid", action="store_true")
    args = ap.parse_args()

    per_cell_tokens, per_cell_cost = estimate_cost(
        args.steps, args.rollouts_per_step, args.tokens_per_rollout, args.price_per_mtok)
    calib_cost = per_cell_cost * args.cells
    full_proj = per_cell_cost * args.full_sweep_cells

    print("=== Stage-0 Part B: Tinker calibration — COST ESTIMATE (free) ===")
    print(f"  model: Nemotron-3-Nano-30B-A3B (primary)")
    print(f"  per cell: steps={args.steps} x rollouts={args.rollouts_per_step} "
          f"x tokens~{args.tokens_per_rollout} = {per_cell_tokens:,} tok")
    print(f"  price ${args.price_per_mtok}/Mtok [CONFIRM]  ->  ~${per_cell_cost:,.2f}/cell")
    print(f"  calibration ({args.cells} cells): ~${calib_cost:,.2f}")
    print(f"  PROJECTED FULL SWEEP ({args.full_sweep_cells} cell-seeds): ~${full_proj:,.2f}  "
          f"(HARD cap ${HARD_CAP_USD:,.0f})")
    cap_ok = full_proj <= HARD_CAP_USD
    print(f"  under cap: {cap_ok}")

    if args.mode == "estimate":
        print("\nestimate-only; no training launched. Re-run with --mode run --confirm-paid to execute.")
        return 0

    key = load_env_key("TINKER_API_KEY")
    if not key:
        print("\nABORT: TINKER_API_KEY not found in environment or .env. "
              "Add it to .env (gitignored) first; never hardcode it.", file=sys.stderr)
        return 2
    if not args.confirm_paid:
        print("\nABORT: refusing to spend without --confirm-paid.", file=sys.stderr)
        return 2
    if not cap_ok:
        print(f"\nABORT: projected full sweep ${full_proj:,.2f} exceeds the ${HARD_CAP_USD:,.0f} cap. "
              "Rescope before running.", file=sys.stderr)
        return 2

    print("\n[run] TINKER_API_KEY present, --confirm-paid set, projection under cap.")
    print("[run] TODO: wire Inspect<->Tinker GRPO glue + re-bracketing wrapper + L1 DV here.")
    print("[run] (Scaffold stops here — glue build is the next step after spend is approved.)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
