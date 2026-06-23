"""Training behaviour (acq_early -> acq_late) joined to the test-time fk-transfer eval,
grouped by (cost_mode, credit, fk_train)."""
import csv, statistics
from collections import defaultdict
A = "results/analysis"

train = defaultdict(lambda: {"e": [], "f": []})   # (cost,credit,fk) -> early/late lists
def load(fn, cost, fke, fkf, fkcol, crcol="credit"):
    for r in csv.DictReader(open(f"{A}/{fn}")):
        k = (cost, r[crcol], r[fkcol])
        train[k]["e"].append(float(r[fke])); train[k]["f"].append(float(r[fkf]))
load("rq2_cell_summary.csv", "explicit", "acq_early_mean", "acq_late_mean", "fk")
load("tok_cell_summary.csv", "token",    "acq_early_mean", "acq_late_mean", "fk")
# soft_summary has BOTH token and none rows; keep only its 'none' rows (token training
# behaviour comes from the authoritative full token factorial, tok_cell_summary).
for r in csv.DictReader(open(f"{A}/soft_summary.csv")):
    if r["cost"] != "none": continue
    k = ("none", r["credit"], r["fk"])
    train[k]["e"].append(float(r["acq_early"])); train[k]["f"].append(float(r["acq_late"]))

ev = list(csv.DictReader(open(f"{A}/eval_by_trainfk.csv")))
def m(xs): return round(statistics.fmean(xs),2) if xs else None
print(f"{'cost':9} {'credit':6} {'fk_train':16} | TRAIN {'acqE':>5}->{'acqF':>5} | EVAL(test) {'none':>5} {'rough':>6} {'exact':>6}")
print("-"*92)
out=[]
order={"explicit":0,"token":1,"none":2}
for r in sorted(ev, key=lambda r:(order[r["cost_mode"]], 0 if r["credit"]=="on" else 1,
                                  {"none":0,"rough":1,"exact":2,"exact_test_only":3}.get(r["fk_train"],9))):
    k=(r["cost_mode"], r["credit"], r["fk_train"])
    te, tf = m(train[k]["e"]), m(train[k]["f"])
    def g(x): return float(r[x]) if r[x] not in("","None") else None
    en,ro,ex = g("test_none"),g("test_rough"),g("test_exact")
    tes = f"{te:.2f}" if te is not None else "  - "
    tfs = f"{tf:.2f}" if tf is not None else "  - "
    print(f"{r['cost_mode']:9} {r['credit']:6} {r['fk_train']:16} | TRAIN {tes:>5}->{tfs:>5} | "
          f"           {en:5.2f} {ro:6.2f} {ex:6.2f}")
    out.append({"cost_mode":r["cost_mode"],"credit":r["credit"],"fk_train":r["fk_train"],
                "train_acqE":te,"train_acqF":tf,"eval_none":en,"eval_rough":ro,"eval_exact":ex})
with open(f"{A}/train_vs_eval.csv","w",newline="") as fh:
    w=csv.DictWriter(fh,fieldnames=list(out[0].keys())); w.writeheader(); w.writerows(out)
print(f"\nwrote {A}/train_vs_eval.csv")
