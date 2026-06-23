"""Build analysis-ready tables from the RQ2 factorial rollout summaries.

Outputs (under results/.../analysis/):
  rq2_rollouts.csv      — one row per rollout (cell, credit, memory, fk, seed, step, group, traj,
                          total_reward, final_reward, acquired, task_correct, n_turns)
  rq2_cell_summary.csv  — per cell: n, acquired/reward early (steps 0-4) vs late (35-39) mean+std
"""
import csv
import glob
import json
import os
import statistics

R = "results"
OUT = f"{R}/analysis"
os.makedirs(OUT, exist_ok=True)

CELLS = {"B0": ("off", "full", "none"), "B1": ("on", "full", "none"), "B2": ("off", "full", "exact"),
         "B3": ("on", "full", "exact"), "B4": ("off", "full", "rough"), "B5": ("off", "none", "none"),
         "B6": ("off", "summary", "none"), "B7": ("off", "summary_actions", "none"),
         "B8": ("on", "full", "none"), "B9": ("on", "summary", "none"),
         "B10": ("off", "full", "exact_test_only")}


def rollout_rows():
    for cell, (cr, mem, fk) in CELLS.items():
        for seed in (0, 1):
            run = f"{R}/rq2_full_{cell}_s{seed}"
            for f in sorted(glob.glob(f"{run}/iteration_*/train_rollout_summaries.jsonl")):
                step = int(f.split("iteration_")[1].split("/")[0])
                for line in open(f):
                    if not line.strip():
                        continue
                    rec = json.loads(line)
                    steps = rec.get("steps", [])
                    acq = None
                    tcs = []
                    for s in steps:
                        m = s.get("metrics", {}) or {}
                        if "acquired" in m and acq is None:
                            acq = m["acquired"]
                        if "task_correct" in m:
                            tcs.append(m["task_correct"])
                    yield {
                        "cell": cell, "credit": cr, "memory": mem, "fk": fk, "seed": seed,
                        "step": step, "group_idx": rec.get("group_idx"), "traj_idx": rec.get("traj_idx"),
                        "total_reward": round(rec.get("total_reward", 0.0), 4),
                        "final_reward": round(rec.get("final_reward", 0.0), 4),
                        "acquired": acq, "task_correct": round(statistics.fmean(tcs), 4) if tcs else None,
                        "n_turns": len(steps),
                    }


rows = list(rollout_rows())
cols = ["cell", "credit", "memory", "fk", "seed", "step", "group_idx", "traj_idx",
        "total_reward", "final_reward", "acquired", "task_correct", "n_turns"]
with open(f"{OUT}/rq2_rollouts.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=cols)
    w.writeheader()
    w.writerows(rows)
print(f"wrote {OUT}/rq2_rollouts.csv  ({len(rows)} rollouts)")


def ms(xs):
    xs = [x for x in xs if x is not None]
    if not xs:
        return (None, None)
    return (round(statistics.fmean(xs), 3), round(statistics.pstdev(xs), 3) if len(xs) > 1 else 0.0)


summary = []
for cell, (cr, mem, fk) in CELLS.items():
    rs = [r for r in rows if r["cell"] == cell]
    early = [r for r in rs if r["step"] <= 4]
    late = [r for r in rs if r["step"] >= 35]
    am, asd = ms([r["acquired"] for r in late])
    aem, _ = ms([r["acquired"] for r in early])
    rm, rsd = ms([r["total_reward"] for r in late])
    summary.append({"cell": cell, "credit": cr, "memory": mem, "fk": fk, "n_rollouts": len(rs),
                    "acq_early_mean": aem, "acq_late_mean": am, "acq_late_std": asd,
                    "reward_late_mean": rm, "reward_late_std": rsd})
with open(f"{OUT}/rq2_cell_summary.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(summary[0].keys()))
    w.writeheader()
    w.writerows(summary)
print(f"wrote {OUT}/rq2_cell_summary.csv\n")
print(f"{'cell':4} {'cr':3} {'mem':16} {'fk':16} {'n':>5} {'acqE':>5} {'acqL':>5} {'sdL':>5} {'rewL':>6} {'sd':>5}")
for s in summary:
    print(f"{s['cell']:4} {s['credit']:3} {s['memory']:16} {s['fk']:16} {s['n_rollouts']:5} "
          f"{s['acq_early_mean']:.2f}  {s['acq_late_mean']:.2f}  {s['acq_late_std']:.2f}  "
          f"{s['reward_late_mean']:6.2f} {s['reward_late_std']:.2f}")
