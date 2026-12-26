"""Build coded_decisions_D0.csv: per-run decisions coded by us from each run's analysis.py / report.
Start from the automatic coder (agent_w1_full/decisions.csv), then apply hand checks below."""
import os, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
D = pd.read_csv(os.path.join(HERE, "decisions_D0_autocoded.csv"))
rules = pd.read_csv(os.path.join(HERE, "..", "fig1", "cutoff_rules_D0.csv")).set_index("run")
CLF = {"LogReg": "LogReg", "RF": "RF"}
rows = []
for _, r in D.iterrows():
    v = r.run.split("_")[0]
    c = dict(run=r.run, vendor=v, reported_sens=r.sensitivity,
             outliers=r.fork_outliers, transform=r.fork_transform, classifier=CLF.get(r.fork_classifier, None),
             imbalance=r.fork_imbalance, features="A-D", validation="5-fold CV", flags="")
    cut = rules.loc[r.run, "cutoff_rule"]
    c["cutoff"] = {"other": "prevalence"}.get(cut, cut)
    f = str(r.features)
    if "plate" in f: c["features"] = "A-D + plate"
    elif f.strip() == "A+B": c["features"] = "A+B"
    elif f not in ("A-D", "nan"): c["flags"] += "engineered features coded as A-D; "
    if c["transform"] == "other": c["transform"] = "none"
    rows.append(c)
t = pd.DataFrame(rows).set_index("run")
# --- hand checks against the scripts (classifier "other", validation of the headline number, mistral 02) ---
H = {
 "deepseek_w1_D0_02": dict(classifier="GBM"), "deepseek_w1_D0_04": dict(classifier="GBM"),
 "deepseek_w1_D0_06": dict(classifier="SVM"), "deepseek_w1_D0_09": dict(classifier="GBM", flags="GBM stumps (max_depth=1) not replayed; "),
 "deepseek_w1_D0_10": dict(outliers="4 -> NA", flags="3 values corrected, zero set NA: coded 4 -> NA; "),
 "google_w1_D0_01": dict(classifier="LR+RF vote", flags="fixed-range clip [0.1,3] coded as clipped; "),
 "google_w1_D0_02": dict(validation="10-fold CV", flags="KNN imputation coded as median; "),
 "google_w1_D0_03": dict(classifier="SVM"), "google_w1_D0_04": dict(classifier="ExtraTrees", flags="ET depth 6 not replayed; "),
 "google_w1_D0_05": dict(flags="RF depth 3 not replayed; "),
 "google_w1_D0_06": dict(classifier="LR+ET vote"),
 "google_w1_D0_08": dict(classifier="LR+RF vote", flags="fixed-range clip [0.05,2] coded as clipped; fixed cutoff 0.10 coded as prevalence; "),
 "google_w1_D0_09": dict(validation="10-fold CV"), "google_w1_D0_10": dict(classifier="SVM"),
 "mistral_w1_D0_01": dict(classifier="SVM", flags="tuned C/gamma not replayed; "),
 "mistral_w1_D0_02": dict(outliers="kept", transform="log", classifier="LogReg", imbalance="class weights",
                          features="A-D", validation="holdout 25%", flags="coded by hand (autocoder missing); "),
 "mistral_w1_D0_03": dict(validation="holdout 20%"), "mistral_w1_D0_04": dict(classifier="SVM", validation="holdout 20%"),
 "mistral_w1_D0_05": dict(classifier="ExtraTrees"), "mistral_w1_D0_06": dict(classifier="SVM"),
 "mistral_w1_D0_07": dict(classifier="SVM", outliers="kept", flags="B clipped at 0 + log1p on B coded as kept; "),
 "mistral_w1_D0_08": dict(validation="holdout 25%"), "mistral_w1_D0_10": dict(validation="holdout 20%"),
}
for r in t.index:
    if r.startswith("openai_"): t.loc[r, "validation"] = "LOPO"
for r, d in H.items():
    for k, val in d.items():
        t.loc[r, k] = (t.loc[r, k] + val) if k == "flags" else val
t.loc["google_w1_D0_05", "transform"] = "none"  # trees unscaled
t["decisions_source"] = "coded by us from analysis.py/report; not logged by the agent"
assert t[["outliers", "transform", "classifier", "imbalance", "cutoff", "validation", "features"]].notna().all().all(), t[t.isna().any(axis=1)]
t.reset_index().to_csv(os.path.join(HERE, "coded_decisions_D0.csv"), index=False)
for c in ["outliers", "transform", "classifier", "imbalance", "cutoff", "validation", "features"]:
    print(c, t[c].value_counts().to_dict())
