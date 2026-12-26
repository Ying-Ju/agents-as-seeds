"""Replay the decisions of the 50 main-study runs on dataset D0 in one fixed pipeline (no AI calls).

Decisions per run: coded_decisions_D0.csv (coded by us from the code, not logged by the agents).
Outputs: replay_one_at_a_time.csv, replay_baseline_seeds.csv, replay_runs.csv, replay_agreement.csv
Run:  python replay_D0.py [n_jobs]
"""
import os, sys, json, warnings, numpy as np, pandas as pd
warnings.filterwarnings("ignore", category=FutureWarning)
from joblib import Parallel, delayed
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, RobustScaler, QuantileTransformer, FunctionTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.svm import SVC
from sklearn.model_selection import StratifiedKFold, LeaveOneGroupOut, train_test_split, cross_val_predict
from sklearn.metrics import roc_curve, precision_recall_curve

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "..", "data", "cells_D0.csv")
N_JOBS = int(sys.argv[1]) if len(sys.argv) > 1 else 4
N_SEEDS_A, N_SEEDS_B = 20, 10

df = pd.read_csv(DATA)
y = (df.status == "diseased").astype(int).to_numpy()
plates = df.plate.to_numpy()
ENZ = ["enzyme_A", "enzyme_B", "enzyme_C", "enzyme_D"]


class Winsor(BaseEstimator, TransformerMixin):
    """Clip each column at the training fold's 1st/99th percentile (only the enzyme columns)."""
    def __init__(self, n_enz=4): self.n_enz = n_enz
    def fit(self, X, y=None):
        self.lo_ = np.nanpercentile(X[:, :self.n_enz], 1, axis=0); self.hi_ = np.nanpercentile(X[:, :self.n_enz], 99, axis=0); return self
    def transform(self, X):
        X = X.copy(); X[:, :self.n_enz] = np.clip(X[:, :self.n_enz], self.lo_, self.hi_); return X


def design(cfg):
    cols = ["enzyme_A", "enzyme_B"] if cfg["features"] == "A+B" else ENZ
    X = df[cols].to_numpy(float)
    if cfg["outliers"] == "4 -> NA":
        X[(X <= 0) | (X > 3)] = np.nan
    if cfg["features"] == "A-D + plate":
        X = np.column_stack([X, pd.get_dummies(df.plate).to_numpy(float)])
    return X, len(cols)


def model(cfg, n_enz, seed, need_proba):
    cw = "balanced" if cfg["imbalance"] == "class weights" else None
    steps = []
    if cfg["outliers"] == "clipped": steps.append(Winsor(n_enz))
    steps.append(SimpleImputer(strategy="median"))
    tr = cfg["transform"]
    if tr == "z-score": steps.append(StandardScaler())
    elif tr == "robust": steps.append(RobustScaler())
    elif tr == "quantile": steps.append(QuantileTransformer(n_quantiles=100))
    elif tr == "log": steps += [FunctionTransformer(lambda Z: np.log1p(np.clip(Z, 0, None))), StandardScaler()]
    lr = LogisticRegression(class_weight=cw, max_iter=5000)
    rf = RandomForestClassifier(300, class_weight=cw, random_state=seed, n_jobs=1)
    et = ExtraTreesClassifier(300, class_weight=cw, random_state=seed, n_jobs=1)
    c = cfg["classifier"]
    clf = {"LogReg": lr, "RF": rf, "ExtraTrees": et,
           "GBM": GradientBoostingClassifier(random_state=seed),
           "SVM": SVC(kernel="rbf", class_weight=cw, probability=need_proba, random_state=seed),
           "LR+RF vote": VotingClassifier([("lr", lr), ("rf", rf)], voting="soft"),
           "LR+ET vote": VotingClassifier([("lr", lr), ("et", et)], voting="soft")}[c]
    return make_pipeline(*steps, clf)


def threshold(scores, yy, rule, prev):
    if rule == "prevalence": return prev
    fpr, tpr, thr = roc_curve(yy, scores)
    if rule == "Youden": return thr[np.argmax(tpr - fpr)]
    if rule == "best F1":
        p, r, t = precision_recall_curve(yy, scores)
        f1 = 2 * p[:-1] * r[:-1] / np.clip(p[:-1] + r[:-1], 1e-12, None)
        return t[np.argmax(f1)]
    raise ValueError(rule)


def splits(cfg, X, seed):
    v = cfg["validation"]
    if v.endswith("fold CV"):
        return list(StratifiedKFold(int(v.split("-")[0]), shuffle=True, random_state=seed).split(X, y))
    if v == "LOPO":
        return list(LeaveOneGroupOut().split(X, y, plates))
    if v.startswith("holdout"):
        tr, te = train_test_split(np.arange(len(y)), test_size=int(v.split()[1][:-1]) / 100, stratify=y, random_state=seed)
        return [(tr, te)]
    raise ValueError(v)


def sens_one(cfg, seed):
    warnings.filterwarnings("ignore")
    X, n_enz = design(cfg)
    rule = cfg["cutoff"]; tp = fn = tn = fp = 0
    for tr, te in splits(cfg, X, seed):
        m = model(cfg, n_enz, seed, need_proba=rule != "0.5 default")
        if rule == "0.5 default":
            pred = m.fit(X[tr], y[tr]).predict(X[te]).astype(bool)
        else:
            inner = cross_val_predict(clone(m), X[tr], y[tr], method="predict_proba",
                                      cv=StratifiedKFold(5, shuffle=True, random_state=1000 + seed))[:, 1]
            t = threshold(inner, y[tr], rule, y[tr].mean())
            pred = m.fit(X[tr], y[tr]).predict_proba(X[te])[:, 1] >= t
        yt = y[te] == 1
        tp += np.sum(pred & yt); fn += np.sum(~pred & yt); tn += np.sum(~pred & ~yt); fp += np.sum(pred & ~yt)
    return tp / (tp + fn), tn / (tn + fp)


KEYS = ["outliers", "features", "transform", "classifier", "imbalance", "cutoff", "validation"]
key = lambda cfg: json.dumps({k: cfg[k] for k in KEYS}, sort_keys=True)

if __name__ == "__main__":
    coded = pd.read_csv(os.path.join(HERE, "coded_decisions_D0.csv"))
    # reported sensitivity as in Fig. 1 (exact values, and complete for all 50 runs)
    first = pd.read_csv(os.path.join(HERE, "..", "fig1", "seed_reruns_D0.csv"))
    coded["reported_sens"] = coded.run.map(first[first.seed_offset == 0].set_index("run").sensitivity)
    # baseline = modal coded choice; ties toward the simpler option (order of SIMPLE lists)
    SIMPLE = dict(outliers=["kept", "4 -> NA", "clipped"], features=["A-D", "A-D + plate", "A+B"],
                  transform=["z-score", "none", "robust", "log", "quantile"], classifier=["LogReg"],
                  imbalance=["none", "class weights"], cutoff=["0.5 default", "Youden", "best F1", "prevalence"],
                  validation=["5-fold CV", "10-fold CV", "LOPO", "holdout 20%", "holdout 25%"])
    BASE = {}
    for k in KEYS:
        vc = coded[k].value_counts(); top = vc[vc == vc.max()].index
        BASE[k] = sorted(top, key=lambda o: SIMPLE[k].index(o) if o in SIMPLE[k] else 99)[0]
    print("baseline:", BASE)
    # tree models are run without a transform, as the runs did
    def fix(cfg):
        cfg = dict(cfg)
        if cfg["classifier"] in ("RF", "ExtraTrees", "GBM"): cfg["transform"] = "none"
        if cfg["classifier"] == "GBM": cfg["imbalance"] = "none"
        return cfg

    configs = {}  # key -> (cfg, n_seeds)
    def want(cfg, n):
        cfg = fix(cfg); k = key(cfg)
        configs[k] = (cfg, max(n, configs.get(k, (None, 0))[1])); return k

    # panel a
    one = []
    bk = want(BASE, N_SEEDS_A)
    for k in KEYS:
        for o in sorted(coded[k].unique()):
            cfg = dict(BASE, **{k: o})
            if k == "transform" and o == "none": continue      # 'none' only occurs with tree models
            one.append(dict(decision=k, option=o, n_runs=int((coded[k] == o).sum()), key=want(cfg, N_SEEDS_A)))
    # panel b
    runs = []
    for _, r in coded.iterrows():
        own = {k: r[k] for k in KEYS}
        runs.append(dict(run=r.run, vendor=r.vendor, reported_sens=r.reported_sens,
                         k_full=want(own, N_SEEDS_B),
                         k_cut=want(dict(BASE, cutoff=r.cutoff), N_SEEDS_B),
                         k_rest=want(dict(own, cutoff=BASE["cutoff"]), N_SEEDS_B)))
    jobs = [(k, s) for k, (cfg, n) in configs.items() for s in range(n)]
    print(len(configs), "configurations,", len(jobs), "seed evaluations")
    out = Parallel(n_jobs=N_JOBS, verbose=5)(delayed(sens_one)(configs[k][0], s) for k, s in jobs)
    res = pd.DataFrame([dict(key=k, seed=s, sens=o[0], spec=o[1]) for (k, s), o in zip(jobs, out)])

    def mean(k, n): r = res[(res.key == k) & (res.seed < n)]; return r.sens.mean(), r.sens.std(ddof=1) / np.sqrt(len(r))
    bs = res[res.key == bk].sort_values("seed"); bs[["seed", "sens", "spec"]].to_csv(os.path.join(HERE, "replay_baseline_seeds.csv"), index=False)
    for d in one:
        d["mean_sens"], d["se"] = mean(d["key"], N_SEEDS_A); d["is_baseline"] = d["option"] == BASE[d["decision"]]
    one = pd.DataFrame(one).drop(columns="key"); one.to_csv(os.path.join(HERE, "replay_one_at_a_time.csv"), index=False)
    for d in runs:
        for t in ("full", "cut", "rest"): d[f"replay_{t}"] = mean(d.pop(f"k_{t}"), N_SEEDS_B)[0]
    runs = pd.DataFrame(runs).merge(coded[["run"] + KEYS + ["flags"]], on="run")
    runs.to_csv(os.path.join(HERE, "replay_runs.csv"), index=False)
    ag = []
    for t, lab in [("full", "all coded decisions"), ("cut", "cutoff rule only"), ("rest", "all but the cutoff rule")]:
        d = (runs[f"replay_{t}"] - runs.reported_sens).abs()
        ag.append(dict(replay=lab, n=len(runs), r=np.corrcoef(runs.reported_sens, runs[f"replay_{t}"])[0, 1],
                       median_abs_diff=d.median(), share_within_0_05=(d <= 0.05).mean(),
                       mean_abs_diff=d.mean()))
    ag = pd.DataFrame(ag); ag.to_csv(os.path.join(HERE, "replay_agreement.csv"), index=False)
    with open(os.path.join(HERE, "baseline.json"), "w") as f: json.dump(BASE, f, indent=1)
    print(one.round(3).to_string(index=False)); print(ag.round(3).to_string(index=False))
    print("baseline single 5-fold CV over 20 seeds: 2.5-97.5%:", np.percentile(bs.sens, [2.5, 97.5]).round(3), "SD", bs.sens.std().round(3))
