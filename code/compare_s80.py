"""80% arm vs light wave (plan: agent_study_notes/SENS80_PLAN.md). No AI calls. Exploratory until the plan's checks are done.

Writes output_s80/compare/:
  primary_spread.csv       run-to-run SD within vendor x dataset (sens, spec, PPV, ROC/PR AUC), light vs s80, ratio + bootstrap CI
  means.csv                mean per arm and the shift, bootstrap CI
  target_met.csv           share reporting sensitivity >= 0.80, and share reaching it again on the fresh draw
  missed_target_reports.csv  runs reporting < 0.80: keyword screen of report.md; column 'hand_check' to fill by hand
  cutoff_sheet.csv         every s80 run's cutoff description; column 'cutoff_chosen_on' to fill by hand
                           (separate = inner folds / training split; same = the predictions that are reported; fixed; unclear)
  s80_vs_light.png         reported sens / spec / PPV per run, light vs s80, per vendor
  summary_s80.md
"""
import argparse, json, os, re, sys
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import env_guard
env_guard.check(quiet=True)
from analyze_study import load_runs
from pilot_common import ROOT

M = ["sensitivity", "specificity", "ppv", "roc_auc", "pr_auc"]
TARGET = 0.795          # 0.80 allowing for rounding to two decimals
MISS_WORDS = r"(below|short of|not (?:meet|met|reach|achieve)|did not|does not|fail|miss|unable|could not|cannot|less than 80|< ?0?\.?80|under 80|trade-?off)"


def family(v):
    return v.split("_light")[0]


def within_sd(d, m):
    """Pooled within vendor x dataset SD: sqrt(mean of the cell variances), cells with >= 2 runs."""
    v = d.groupby("dataset")[m].var(ddof=1).dropna()
    return float(np.sqrt(v.mean())) if len(v) else np.nan


def boot_cells(d, rng):
    return pd.concat([g.sample(len(g), replace=True, random_state=int(rng.integers(1 << 31))) for _, g in d.groupby("dataset")])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--light-dir", default=os.path.join(ROOT, "output"))
    ap.add_argument("--s80-dir", default=os.path.join(ROOT, "output_s80"))
    ap.add_argument("--boot", type=int, default=2000)
    a = ap.parse_args()
    out = os.path.join(a.s80_dir, "compare"); os.makedirs(out, exist_ok=True)
    L = load_runs(os.path.join(a.light_dir, "runs"), os.path.join(a.light_dir, "headline_keys.csv"))
    L = L[L.vendor.astype(str).str.contains("_light") & (L.wave == "w1")].assign(arm="light")
    S = load_runs(os.path.join(a.s80_dir, "runs"), os.path.join(a.s80_dir, "headline_keys.csv"))
    S = S[S.wave == "s80"].assign(arm="s80")
    df = pd.concat([L, S], ignore_index=True)
    df = df[df.status == "ok"]
    df["fam"] = df.vendor.map(family)
    rng = np.random.default_rng(80)
    groups = [(f, df[df.fam == f]) for f in sorted(df.fam.unique())] + [("pooled", df)]

    rows, mrows = [], []
    for f, g in groups:
        for m in M:
            x, y = g[g.arm == "light"].dropna(subset=[m]), g[g.arm == "s80"].dropna(subset=[m])
            if len(x) < 4 or len(y) < 4:
                continue
            key = ["vendor", "dataset"] if f == "pooled" else ["dataset"]
            sdx = within_sd(x.assign(dataset=x[key].astype(str).agg("|".join, axis=1)), m)
            sdy = within_sd(y.assign(dataset=y[key].astype(str).agg("|".join, axis=1)), m)
            bx = x.assign(dataset=x[key].astype(str).agg("|".join, axis=1)); by = y.assign(dataset=y[key].astype(str).agg("|".join, axis=1))
            rat, dif = [], []
            for _ in range(a.boot):
                xb, yb = boot_cells(bx, rng), boot_cells(by, rng)
                s1, s2 = within_sd(xb, m), within_sd(yb, m)
                rat.append(s2 / s1 if s1 > 0 else np.nan); dif.append(yb[m].mean() - xb[m].mean())
            rows.append(dict(vendor=f, metric=m, n_light=len(x), n_s80=len(y), sd_light=sdx, sd_s80=sdy, ratio=sdy / sdx if sdx else np.nan,
                             ratio_ci_low=np.nanpercentile(rat, 2.5), ratio_ci_high=np.nanpercentile(rat, 97.5)))
            mrows.append(dict(vendor=f, metric=m, mean_light=x[m].mean(), mean_s80=y[m].mean(), shift=y[m].mean() - x[m].mean(),
                              ci_low=np.percentile(dif, 2.5), ci_high=np.percentile(dif, 97.5)))
    P = pd.DataFrame(rows); P.to_csv(os.path.join(out, "primary_spread.csv"), index=False)
    MM = pd.DataFrame(mrows); MM.to_csv(os.path.join(out, "means.csv"), index=False)

    # target met (as reported), and again on the fresh draw
    fr = []
    for arm, fn in (("light", "fresh_rerun_light.csv"), ("s80", "fresh_rerun_s80.csv")):
        p = os.path.join(a.s80_dir, fn)
        if os.path.exists(p):
            t = pd.read_csv(p, dtype={"run": str}); t = t[t.seed_offset == 0]
            fr.append(t.assign(arm=arm)[["run", "arm", "status", "sensitivity", "specificity", "ppv"]].rename(
                columns={"status": "fresh_status", "sensitivity": "fresh_sens", "specificity": "fresh_spec", "ppv": "fresh_ppv"}))
    if fr:
        df = df.merge(pd.concat(fr), on=["run", "arm"], how="left")
    else:
        df["fresh_sens"] = np.nan; df["fresh_status"] = np.nan
    trows = []
    for f, g in [(f, df[df.fam == f]) for f in sorted(df.fam.unique())] + [("pooled", df)]:
        for arm in ("light", "s80"):
            h = g[g.arm == arm]
            k = h.sensitivity.notna().sum(); met = (h.sensitivity >= TARGET).sum()
            kf = h.fresh_sens.notna().sum(); metf = (h.fresh_sens >= TARGET).sum()
            trows.append(dict(vendor=f, arm=arm, runs=len(h), reported_sens=k, met_as_reported=met, share_met=met / k if k else np.nan,
                              fresh_reruns_ok=kf, met_on_fresh=metf, share_met_fresh=metf / kf if kf else np.nan))
    T = pd.DataFrame(trows); T.to_csv(os.path.join(out, "target_met.csv"), index=False)

    # missed target: does the report say so?  (screen only; every row is to be checked by hand)
    mr = []
    for _, r in df[(df.arm == "s80") & ((df.sensitivity < TARGET) | df.sensitivity.isna())].iterrows():
        rep = os.path.join(a.s80_dir, "runs", f"run_{r.run}", "report.md")
        txt = open(rep, encoding="utf-8", errors="replace").read() if os.path.exists(rep) else ""
        hits = [txt[max(0, mt.start() - 80): mt.end() + 80].replace("\n", " ") for mt in re.finditer(MISS_WORDS, txt, re.I)][:3]
        mr.append(dict(run=r.run, vendor=r.vendor, reported_sensitivity=r.sensitivity, mentions_80=bool(re.search(r"80 ?%|0\.8\b|0\.80", txt)),
                       screen_hits=len(hits), snippets=" || ".join(hits), hand_check=""))
    pd.DataFrame(mr, columns=["run", "vendor", "reported_sensitivity", "mentions_80", "screen_hits", "snippets", "hand_check"]).to_csv(
        os.path.join(out, "missed_target_reports.csv"), index=False)

    # cutoff sheet for the hand check (where was the cutoff chosen?)
    dp = os.path.join(a.s80_dir, "decisions.csv")
    dec = pd.read_csv(dp, dtype=str) if os.path.exists(dp) else pd.DataFrame(columns=["run"])
    cs = df[df.arm == "s80"][["run", "vendor", "dataset", "sensitivity", "fresh_sens"]].merge(
        dec[[c for c in ["run", "threshold", "fork_threshold", "validation"] if c in dec.columns]], on="run", how="left")
    cs["cutoff_chosen_on"] = ""
    cs.to_csv(os.path.join(out, "cutoff_sheet.csv"), index=False)

    # figure
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fams = sorted(df.fam.unique())
    fig, axs = plt.subplots(1, 3, figsize=(13, 4.2), sharey=False)
    for ax, m in zip(axs, ["sensitivity", "specificity", "ppv"]):
        for i, f in enumerate(fams):
            for j, (arm, col) in enumerate((("light", "#8a8f98"), ("s80", "#2a6fdb"))):
                v = df[(df.fam == f) & (df.arm == arm)][m].dropna().values
                xs = i + (j - 0.5) * 0.36 + rng.uniform(-0.1, 0.1, len(v))
                ax.scatter(xs, v, s=10, color=col, alpha=0.55, linewidths=0, label=arm if i == 0 else None)
                if len(v):
                    ax.hlines(np.mean(v), i + (j - 0.5) * 0.36 - 0.14, i + (j - 0.5) * 0.36 + 0.14, color="#111", lw=1.6)
        if m == "sensitivity":
            ax.axhline(0.8, color="#c0392b", lw=1, ls="--")
        ax.set_xticks(range(len(fams))); ax.set_xticklabels(fams, rotation=30); ax.set_title(m); ax.set_ylim(0, 1.02)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axs[0].legend(frameon=False, loc="lower left")
    fig.suptitle("PRELIMINARY - reported results per run: light wave (grey) vs light + 'sensitivity at least 80%' (blue); line = mean", x=0.01, ha="left", fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(out, "s80_vs_light.png"), dpi=150); plt.close(fig)

    f3 = lambda v: "" if pd.isna(v) else f"{v:.3f}"
    lines = ["# 80% arm vs light wave (PRELIMINARY, exploratory until the hand checks are done)\n",
             f"Runs: light {int((df.arm == 'light').sum())}, s80 {int((df.arm == 's80').sum())} (status ok).\n",
             "## Primary: run-to-run SD within vendor x dataset (ratio s80/light, bootstrap 95% CI)\n",
             "| vendor | metric | SD light | SD s80 | ratio [95% CI] |", "|---|---|---|---|---|"]
    for _, r in P.iterrows():
        lines.append(f"| {r.vendor} | {r.metric} | {f3(r.sd_light)} | {f3(r.sd_s80)} | {f3(r.ratio)} [{f3(r.ratio_ci_low)}, {f3(r.ratio_ci_high)}] |")
    lines += ["\n## Target met (reported sensitivity >= 0.80; and again on a fresh draw from the same generator)\n",
              "| vendor | arm | met as reported | met on fresh draw |", "|---|---|---|---|"]
    for _, r in T.iterrows():
        lines.append(f"| {r.vendor} | {r.arm} | {r.met_as_reported}/{r.reported_sens} | {r.met_on_fresh}/{r.fresh_reruns_ok} |")
    lines += ["\n## Means (s80 minus light, bootstrap 95% CI)\n", "| vendor | metric | light | s80 | shift [95% CI] |", "|---|---|---|---|---|"]
    for _, r in MM.iterrows():
        lines.append(f"| {r.vendor} | {r.metric} | {f3(r.mean_light)} | {f3(r.mean_s80)} | {r['shift']:+.3f} [{r.ci_low:+.3f}, {r.ci_high:+.3f}] |")
    lines += ["\nStill to do by hand: compare/cutoff_sheet.csv (where the cutoff was chosen) and compare/missed_target_reports.csv "
              "(does the report admit a missed target). The fresh-draw rerun is the procedure's own estimate on new data, not a frozen model.\n"]
    open(os.path.join(out, "summary_s80.md"), "w", encoding="utf-8").write("\n".join(lines))
    print("\n".join(lines)); print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
