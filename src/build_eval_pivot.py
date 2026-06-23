"""Pivot the fk-transfer eval into a (training condition) x (test fk) cross-tab.

Reads analysis/eval_fk_transfer.csv (from eval_checkpoints_fk.py), averages acq_rate over seeds, and
prints one row per training condition with acquire rate under test fk = none / rough / exact.
"""
import csv
import statistics
from collections import defaultdict

R = "results"
rows = list(csv.DictReader(open(f"{R}/analysis/eval_fk_transfer.csv")))
TEST = ["none", "rough", "exact"]

# group by training condition, collect acq per test_fk across seeds
g = defaultdict(lambda: defaultdict(list))
for r in rows:
    key = (r["cost_mode"], r["credit"], r["memory"], r["fk_train"], r["cell"])
    g[key][r["test_fk"]].append(float(r["acq_rate"]))


def order(k):
    cost, cr, mem, fk, cell = k
    return ({"explicit": 0, "token": 1, "none": 2}[cost], 0 if cr == "on" else 1, cell, fk)


out = []
print(f"{'cost':9} {'credit':6} {'memory':16} {'fk_train':16} {'cell':4} | "
      f"{'test=none':>9} {'rough':>6} {'exact':>6}   (Δexact-none)")
print("-" * 92)
for k in sorted(g, key=order):
    cost, cr, mem, fk, cell = k
    vals = {t: round(statistics.fmean(g[k][t]), 3) if g[k][t] else None for t in TEST}
    d = (vals["exact"] - vals["none"]) if (vals["none"] is not None and vals["exact"] is not None) else None
    out.append({"cost_mode": cost, "credit": cr, "memory": mem, "fk_train": fk, "cell": cell,
                "test_none": vals["none"], "test_rough": vals["rough"], "test_exact": vals["exact"],
                "delta_exact_minus_none": round(d, 3) if d is not None else None})
    print(f"{cost:9} {cr:6} {mem:16} {fk:16} {cell:4} | "
          f"{vals['none']:9.2f} {vals['rough']:6.2f} {vals['exact']:6.2f}   ({d:+.2f})")

with open(f"{R}/analysis/eval_fk_transfer_pivot.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(out[0].keys()))
    w.writeheader(); w.writerows(out)
print(f"\nwrote {R}/analysis/eval_fk_transfer_pivot.csv")
