"""fk-transfer eval as a train-fk x test-fk matrix, faceted by (cost_mode, credit)."""
import csv, statistics
from collections import defaultdict
R = "results"
rows = list(csv.DictReader(open(f"{R}/analysis/eval_fk_transfer.csv")))
TEST = ["none", "rough", "exact"]
FKORD = {"none": 0, "rough": 1, "exact": 2, "exact_test_only": 3}
acc = defaultdict(lambda: defaultdict(list))   # (cost,credit,fk_train) -> test_fk -> [acq]
nck = defaultdict(set)
for r in rows:
    k = (r["cost_mode"], r["credit"], r["fk_train"])
    acc[k][r["test_fk"]].append(float(r["acq_rate"]))
    nck[k].add(r["run"])
facets = sorted({(c, cr) for (c, cr, _) in acc}, key=lambda x: ({"explicit":0,"token":1,"none":2}[x[0]], 0 if x[1]=="on" else 1))
out = []
for cost, cr in facets:
    print(f"\n=== cost={cost}  credit={cr} ===")
    print(f"  {'fk_train':16} {'nckpt':>5} | {'test=none':>9} {'rough':>6} {'exact':>6}")
    trains = sorted({fk for (c, c2, fk) in acc if c==cost and c2==cr}, key=lambda f: FKORD.get(f,9))
    for fk in trains:
        k = (cost, cr, fk)
        vals = {t: (round(statistics.fmean(acc[k][t]),3) if acc[k][t] else None) for t in TEST}
        print(f"  {fk:16} {len(nck[k]):5} | {vals['none']:9.2f} {vals['rough']:6.2f} {vals['exact']:6.2f}")
        out.append({"cost_mode":cost,"credit":cr,"fk_train":fk,"nckpt":len(nck[k]),
                    "test_none":vals['none'],"test_rough":vals['rough'],"test_exact":vals['exact']})
with open(f"{R}/analysis/eval_by_trainfk.csv","w",newline="") as fh:
    w=csv.DictWriter(fh,fieldnames=list(out[0].keys())); w.writeheader(); w.writerows(out)
print(f"\nwrote {R}/analysis/eval_by_trainfk.csv")
