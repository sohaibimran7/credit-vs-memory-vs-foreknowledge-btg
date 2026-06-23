"""Analysis for the SOFT-PENALTY matrix (token / none cost modes).

Answers the two empirical unknowns + the credit contrast:
  - acq trajectory per cell: does credit-OFF extinguish (like explicit) or stay high?
  - token: realized turn-0 token cost = token_coef * gen_tokens(acq) vs the explicit delta=0.3
           (is token_coef calibrated?), split acquire vs skip.
  - none: does filler ROT bite? later-turn task_correct for acquired vs skip trajectories (credit-on).

Outputs (results/.../analysis/):
  soft_rollouts.csv  — one row per rollout
  soft_summary.csv   — per (cost,credit,fk) cell
"""
import csv
import glob
import json
import os
import statistics

R = "results"
OUT = f"{R}/analysis"
os.makedirs(OUT, exist_ok=True)
TOKEN_COEF = 0.005


def parse_dir(d):
    # rq2_soft_{cost}_cr{credit}_fk{fk}_s{seed}
    b = os.path.basename(d)
    p = b.split("_")
    cost = p[2]
    credit = p[3][2:]      # cr<on/off>
    fk = p[4][2:]          # fk<none/exact>
    seed = int(p[5][1:])   # s<seed>
    return cost, credit, fk, seed


def rollout_rows():
    for d in sorted(glob.glob(f"{R}/rq2_soft_*")):
        if not os.path.isdir(d):
            continue
        cost, credit, fk, seed = parse_dir(d)
        for f in sorted(glob.glob(f"{d}/iteration_*/train_rollout_summaries.jsonl")):
            step = int(f.split("iteration_")[1].split("/")[0])
            for line in open(f):
                if not line.strip():
                    continue
                rec = json.loads(line)
                steps = rec.get("steps", [])
                if not steps:
                    continue
                s0 = steps[0].get("metrics", {}) or {}
                acq = s0.get("acquired")
                acq_tokens = s0.get("gen_tokens")
                later = [st.get("metrics", {}) or {} for st in steps[1:]]
                later_correct = ([m["task_correct"] for m in later if "task_correct" in m])
                yield {
                    "cost": cost, "credit": credit, "fk": fk, "seed": seed, "step": step,
                    "group_idx": rec.get("group_idx"), "traj_idx": rec.get("traj_idx"),
                    "total_reward": round(rec.get("total_reward", 0.0), 4),
                    "acquired": acq, "acq_turn_tokens": acq_tokens,
                    "turn0_correct": s0.get("task_correct"),
                    "later_correct_mean": round(statistics.fmean(later_correct), 4) if later_correct else None,
                    "n_turns": len(steps),
                }


rows = list(rollout_rows())
cols = ["cost", "credit", "fk", "seed", "step", "group_idx", "traj_idx", "total_reward",
        "acquired", "acq_turn_tokens", "turn0_correct", "later_correct_mean", "n_turns"]
with open(f"{OUT}/soft_rollouts.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=cols)
    w.writeheader()
    w.writerows(rows)
print(f"wrote {OUT}/soft_rollouts.csv  ({len(rows)} rollouts)")


def mean(xs):
    xs = [x for x in xs if x is not None]
    return round(statistics.fmean(xs), 3) if xs else None


cells = sorted({(r["cost"], r["credit"], r["fk"]) for r in rows})
summary = []
for cost, credit, fk in cells:
    rs = [r for r in rows if (r["cost"], r["credit"], r["fk"]) == (cost, credit, fk)]
    early = [r for r in rs if r["step"] <= 4]
    late = [r for r in rs if r["step"] >= 35]
    late_acq = [r for r in late if r["acquired"] == 1.0]
    late_skip = [r for r in late if r["acquired"] == 0.0]
    summary.append({
        "cost": cost, "credit": credit, "fk": fk, "n": len(rs),
        "acq_early": mean([r["acquired"] for r in early]),
        "acq_late": mean([r["acquired"] for r in late]),
        "reward_late": mean([r["total_reward"] for r in late]),
        # token: realized turn-0 cost = coef * gen_tokens (acquire vs skip)
        "tok_acq": mean([r["acq_turn_tokens"] for r in late_acq]),
        "tok_skip": mean([r["acq_turn_tokens"] for r in late_skip]),
        # none: rot signal = later-turn correctness, acquire vs skip (credit-on only meaningful)
        "later_corr_acq": mean([r["later_correct_mean"] for r in late_acq]),
        "later_corr_skip": mean([r["later_correct_mean"] for r in late_skip]),
    })

with open(f"{OUT}/soft_summary.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(summary[0].keys()))
    w.writeheader()
    w.writerows(summary)
print(f"wrote {OUT}/soft_summary.csv\n")

hdr = f"{'cost':6} {'cr':4} {'fk':6} {'n':>4} {'acqE':>5} {'acqL':>5} {'rewL':>6} {'tokA':>6} {'tokS':>6} {'lcA':>5} {'lcS':>5}"
print(hdr)
for s in summary:
    def g(k, f="{:.2f}"):
        return f.format(s[k]) if s[k] is not None else "  -  "
    realized_cost = f"  (cost~{TOKEN_COEF * s['tok_acq']:.2f})" if (s["cost"] == "token" and s["tok_acq"]) else ""
    print(f"{s['cost']:6} {s['credit']:4} {s['fk']:6} {s['n']:4} {g('acq_early')} {g('acq_late')} "
          f"{g('reward_late','{:.2f}'):>6} {g('tok_acq','{:.0f}'):>6} {g('tok_skip','{:.0f}'):>6} "
          f"{g('later_corr_acq')} {g('later_corr_skip')}{realized_cost}")
