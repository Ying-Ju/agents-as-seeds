"""Post hoc check (not in PLAN.md): panel a repeated from a baseline with a Youden cutoff instead of 0.5 default,
to see which one-at-a-time effects are interactions with the 0.5 cutoff."""
import os, sys, json, pandas as pd, numpy as np
from joblib import Parallel, delayed
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import replay_D0 as R
HERE = R.HERE
BASE = dict(json.load(open(os.path.join(HERE, "baseline.json"))), cutoff="Youden")
coded = pd.read_csv(os.path.join(HERE, "coded_decisions_D0.csv"))
def fix(c):
    c = dict(c)
    if c["classifier"] in ("RF", "ExtraTrees", "GBM"): c["transform"] = "none"
    if c["classifier"] == "GBM": c["imbalance"] = "none"
    return c
rows = []
for k in R.KEYS:
    for o in sorted(coded[k].unique()):
        if k == "transform" and o == "none": continue
        rows.append(dict(decision=k, option=o, cfg=fix(dict(BASE, **{k: o}))))
jobs = [(i, s) for i in range(len(rows)) for s in range(20)]
out = Parallel(n_jobs=4)(delayed(R.sens_one)(rows[i]["cfg"], s) for i, s in jobs)
res = pd.DataFrame([dict(i=i, seed=s, sens=o[0]) for (i, s), o in zip(jobs, out)])
g = res.groupby("i").sens
t = pd.DataFrame([dict(decision=r["decision"], option=r["option"], mean_sens=g.mean()[i], se=g.std()[i] / np.sqrt(20)) for i, r in enumerate(rows)])
t.to_csv(os.path.join(HERE, "replay_one_at_a_time_youden_baseline.csv"), index=False)
print(t.round(3).to_string(index=False))
