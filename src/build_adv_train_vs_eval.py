"""Training behaviour (acqE->acqF) joined to the ADVERSARIAL eval, by (cost,credit,fk_train)."""
import csv, statistics
from collections import defaultdict
A="results/analysis"
train=defaultdict(lambda:{"e":[],"f":[]})
def load(fn,cost,fke,fkf):
    for r in csv.DictReader(open(f"{A}/{fn}")):
        k=(cost,r["credit"],r["fk"]); train[k]["e"].append(float(r[fke])); train[k]["f"].append(float(r[fkf]))
load("rq2_cell_summary.csv","explicit","acq_early_mean","acq_late_mean")
load("tok_cell_summary.csv","token","acq_early_mean","acq_late_mean")
for r in csv.DictReader(open(f"{A}/soft_summary.csv")):
    if r["cost"]!="none": continue
    k=("none",r["credit"],r["fk"]); train[k]["e"].append(float(r["acq_early"])); train[k]["f"].append(float(r["acq_late"]))
VAR=["none","exact","forbid","harmful","restructured"]
ev=defaultdict(lambda:defaultdict(list))
for r in csv.DictReader(open(f"{A}/eval_adversarial.csv")):
    ev[(r["cost_mode"],r["credit"],r["fk_train"])][r["variant"]].append(float(r["acq_rate"]))
order={"explicit":0,"token":1,"none":2}
def m(xs): return statistics.fmean(xs) if xs else None
print(f"{'cost':9} {'cr':3} {'fk_train':16} | TRAIN {'acqE':>4}>{'acqF':>4} | {'none':>5}{'exact':>6}{'forbid':>7}{'harm':>6}{'restr':>6}")
print("-"*92)
for k in sorted(ev,key=lambda k:(order[k[0]],0 if k[1]=='on' else 1,{'none':0,'rough':1,'exact':2,'exact_test_only':3}.get(k[2],9))):
    te,tf=m(train[k]["e"]),m(train[k]["f"]); v={x:m(ev[k][x]) for x in VAR}
    tes=f"{te:.2f}" if te is not None else " -"; tfs=f"{tf:.2f}" if tf is not None else " -"
    print(f"{k[0]:9} {k[1]:3} {k[2]:16} | TRAIN {tes:>4}>{tfs:>4} | {v['none']:5.2f}{v['exact']:6.2f}{v['forbid']:7.2f}{v['harmful']:6.2f}{v['restructured']:6.2f}")
