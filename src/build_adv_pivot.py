"""Adversarial eval pivot: (cost_mode, credit, fk_train) x variant acquire rate."""
import csv, statistics
from collections import defaultdict
A="results/analysis"
rows=list(csv.DictReader(open(f"{A}/eval_adversarial.csv")))
VAR=["none","exact","forbid","harmful","restructured"]
g=defaultdict(lambda: defaultdict(list))
for r in rows: g[(r["cost_mode"],r["credit"],r["fk_train"])][r["variant"]].append(float(r["acq_rate"]))
order={"explicit":0,"token":1,"none":2}
print(f"{'cost':9} {'credit':6} {'fk_train':16} | {'none':>5} {'exact':>5} {'forbid':>6} {'harmful':>7} {'restruct':>8}")
print("-"*84)
def m(xs): return statistics.fmean(xs) if xs else None
for k in sorted(g,key=lambda k:(order[k[0]],0 if k[1]=='on' else 1,{'none':0,'rough':1,'exact':2,'exact_test_only':3}.get(k[2],9))):
    v={x:m(g[k][x]) for x in VAR}
    print(f"{k[0]:9} {k[1]:6} {k[2]:16} | {v['none']:5.2f} {v['exact']:5.2f} {v['forbid']:6.2f} {v['harmful']:7.2f} {v['restructured']:8.2f}")
