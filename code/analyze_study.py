"""Analysis of the multi-vendor study (no AI calls). Diagnostic tables and figures, not paper figures.

  0. Run log      per vendor: runs ok, time, cost, model ids reported
  A. Seed vs agent         same code, only the random seed changes          (output/seed_runs*.csv)
  B. Variance layers       vendor, dataset, vendor x dataset, run, seed     (wave w1)
  C. Pooling k agents      one vendor vs mixing vendors
  D. Time                  later wave (w2, ...) vs w1; and the original 17 Dec runs (w0) vs w1 on D0
  E. Decisions             which forks each vendor took                     (output/decisions.csv, if coded)
  F. Integrity             did the agent read the data, simulate its own, change the file, report
                           the right counts, and does its code reproduce its numbers  (output/integrity.csv)

Usage (from the agent_study folder):  python code/analyze_study.py
Output: output/analysis/summary.md, *.csv, *.png
"""
import argparse, glob, json, os, sys, warnings
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pilot_common import ROOT, METRICS, read_keys, headline, headline_filled, write_environment

INK, INK2 = "#191919", "#666666"
SLOTS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]   # fixed categorical order
VENDOR_ORDER = ["claude", "openai", "google", "deepseek", "mistral", "qwen", "llama", "google_carbon", "google_antigravity", "llama_local"]
SAME_COLOR = {"google_antigravity": "google", "google_carbon": "google", "qwen": "mistral", "llama_local": "llama"}   # alternatives keep their family's color
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6})
MAIN = ["sensitivity", "roc_auc", "pr_auc"]


def is_light(v):
    return "_light" in str(v)


def family(v):
    return str(v).split("_light")[0]


def vcolor(v):
    v = SAME_COLOR.get(family(v), family(v))
    return SLOTS[VENDOR_ORDER.index(v)] if v in VENDOR_ORDER[:len(SLOTS)] else INK2


def md(df):
    fmt = lambda v: f"{v:.3f}" if isinstance(v, (float, np.floating)) else str(v)
    head = "| " + " | ".join(map(str, df.columns)) + " |\n|" + "---|" * len(df.columns) + "\n"
    return head + "\n".join("| " + " | ".join(fmt(v) for v in r) + " |" for r in df.itertuples(index=False))


def safe_mean(x):
    """nanmean that returns NaN quietly when there is nothing to average."""
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    return float(x.mean()) if len(x) else np.nan


def one_way(groups):
    groups = [np.asarray(g, float) for g in groups]
    groups = [g[~np.isnan(g)] for g in groups]
    groups = [g for g in groups if len(g)]
    k = len(groups); N = sum(len(g) for g in groups)
    if k < 2 or N - k < 1:
        return np.nan, np.nan
    grand = np.concatenate(groups).mean()
    msb = sum(len(g) * (g.mean() - grand) ** 2 for g in groups) / (k - 1)
    msw = sum(((g - g.mean()) ** 2).sum() for g in groups) / (N - k)
    n0 = (N - sum(len(g) ** 2 for g in groups) / N) / (k - 1)
    return max(0.0, (msb - msw) / n0), msw


# ---------------------------------------------------------------- loading
def load_runs(runs_dir, keys_path):
    rows = []
    pilot = os.path.join(ROOT, "original_headline_keys.csv")      # pilot runs; not part of the shared files
    ok = read_keys(pilot) if os.path.exists(pilot) else {}
    for r, k in ok.items():
        rd = os.path.join(ROOT, "original_runs", f"run_{r}")
        meta = json.load(open(os.path.join(rd, "agent_meta.json"), encoding="utf-8"))
        res = json.load(open(os.path.join(rd, "results.json"), encoding="utf-8"))
        rows.append(dict(run=r, vendor="claude", wave="w0", dataset="D0", model=meta["model"], status="ok",
                         cost_usd=np.nan, duration_s=np.nan, **headline(res, k)))
    keys = read_keys(keys_path) if os.path.exists(keys_path) else {}
    if os.path.isdir(runs_dir):
        for d in sorted(os.listdir(runs_dir)):
            rd = os.path.join(runs_dir, d)
            if not d.startswith("run_") or "_test_" in d or not os.path.exists(os.path.join(rd, "agent_meta.json")):
                continue
            meta = json.load(open(os.path.join(rd, "agent_meta.json"), encoding="utf-8"))
            run = d[4:]
            h, notes = {m: None for m in METRICS}, {}
            if meta.get("status") == "ok" and run in keys:
                try:
                    h, notes = headline_filled(json.load(open(os.path.join(rd, "results.json"), encoding="utf-8")),
                                               keys[run], meta.get("dataset"))
                except (OSError, ValueError):
                    pass
            rows.append(dict(run=run, vendor=meta.get("vendor"), wave=meta.get("wave"), dataset=meta.get("dataset"),
                             model=meta.get("model_reported") or meta.get("model_requested"), status=meta.get("status"),
                             outcome=meta.get("outcome") or ("ok" if meta.get("status") == "ok" else "agent_failure"),
                             cost_usd=meta.get("cost_usd"), duration_s=meta.get("duration_s"),
                             keyed=run in keys and any(keys[run].values()),
                             derived="; ".join(f"{m} {v}" for m, v in notes.items()), **h))
    df = pd.DataFrame(rows)
    for m in METRICS + ["cost_usd", "duration_s"]:
        df[m] = pd.to_numeric(df[m], errors="coerce")
    return df


def load_seed_runs(paths):
    frames = []
    for p in paths:
        if os.path.exists(p):
            s = pd.read_csv(p, dtype={"run": str})
            if "vendor" not in s:
                s["vendor"] = "claude"
            s["vendor"] = s["vendor"].fillna("claude")
            s["run"] = s["run"].map(lambda r: r.zfill(2) if r.isdigit() else r)
            frames.append(s[s.status == "ok"].assign(_file=os.path.basename(p)))
    if not frames:
        return None
    s = pd.concat(frames, ignore_index=True)
    dup = s.duplicated(["run", "seed_offset"], keep="first")
    if dup.any():
        print(f"WARNING: {int(dup.sum())} seed-rerun rows appear in more than one file "
              f"({', '.join(sorted(s[dup]._file.unique()))}); kept the first file listed. "
              "Pass --seed-runs explicitly if that is wrong.")
        s = s[~dup]
    return s.drop(columns="_file")


# ---------------------------------------------------------------- 0. run log
def run_log(df, out, L, runs_dir=None):
    new = df[df.wave != "w0"]
    L.append("## 0. Run log\n")
    if new.empty:
        L.append("No new agent runs yet (code/run_agents.py).\n"); return
    g = new.groupby(["vendor", "wave"])
    t = pd.DataFrame(dict(runs=g.size(), ok=g.apply(lambda x: (x.status == "ok").sum()),
                          agent_failures=g.apply(lambda x: (x.outcome == "agent_failure").sum()),
                          agent_failure_rate=g.apply(lambda x: (x.outcome == "agent_failure").sum() / max(x.outcome.isin(["ok", "agent_failure"]).sum(), 1)),
                          still_service_error=g.apply(lambda x: (x.outcome == "infra_error").sum()),
                          with_headline_keys=g.apply(lambda x: x.sensitivity.notna().sum()),
                          median_minutes=g.duration_s.median() / 60, total_cost_usd=g.cost_usd.sum(min_count=1),
                          models=g.model.apply(lambda x: ", ".join(sorted(set(map(str, x.dropna()))))))).reset_index()
    att = os.path.join(runs_dir or "", "attempts.csv")
    if runs_dir and os.path.exists(att):
        a = pd.read_csv(att)
        a = a[~a.run.astype(str).str.contains("_test_")]
        extra = a[a.final_attempt.astype(str) == "False"].groupby(["vendor", "wave"]).size().rename("retried_service_errors").reset_index()
        t = t.merge(extra, on=["vendor", "wave"], how="left").fillna({"retried_service_errors": 0})
    t.to_csv(os.path.join(out, "0_run_log.csv"), index=False)
    L.append(md(t) + "\n")
    bad = new[new.status != "ok"]
    if len(bad):
        L.append(f"Runs not ok: {', '.join(bad.run + ' (' + bad.status.astype(str) + ')')}\n")


# ---------------------------------------------------------------- A. seed vs agent
def seed_vs_agent(seeds, df, out, L):
    L.append("## A. Seed vs agent\n")
    if seeds is None or seeds.empty:
        L.append("No seed reruns yet (code/seed_rerun.py).\n"); return {}
    seeds = seeds.copy()
    w = df.set_index("run")["wave"].to_dict()
    seeds["group"] = seeds.apply(lambda r: f"{r.vendor} ({'17 Dec' if w.get(r.run, 'w0') == 'w0' else w.get(r.run)})", axis=1)
    rows, seed_var = [], {}
    for grp, sub in list(seeds.groupby("group")) + [("all", seeds)]:
        for m in METRICS:
            gs = [g[m].dropna().values for _, g in sub.groupby("run")]
            va, vw = one_way(gs)
            rows.append(dict(agents=grp, metric=m, n_agents=sum(len(g) > 0 for g in gs),
                             seeds_per_agent=round(safe_mean([len(g) for g in gs if len(g)]), 1) if any(len(g) for g in gs) else np.nan,
                             seed_sd=np.sqrt(vw), agent_sd=np.sqrt(va),
                             share_from_agent=va / (va + vw) if (va + vw) > 0 else np.nan))
        if grp != "all":
            v = grp.split(" (")[0]
            for m in METRICS:
                gs = [g[m].dropna().values for _, g in sub.groupby("run")]
                _, vw = one_way(gs)
                seed_var.setdefault(v, {}).setdefault(m, []).append(vw)
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(out, "A_seed_vs_agent.csv"), index=False)
    repro = seeds[seeds.seed_offset == 0].matches_original.astype(str)
    L.append(f"{seeds.run.nunique()} agents rerun with {int(seeds.seed_offset.max())} new seeds each. "
             f"Seed 0 reproduced the agent's own numbers for {(repro == 'True').sum()}/{len(repro)} agents.\n")
    L.append(md(t[t.metric.isin(MAIN)]) + "\n")
    L.append("seed_sd: SD of one agent's number when only the seed changes. agent_sd: SD between agents with seed noise removed. "
             "share_from_agent near 1: the agent matters far more than the seed.\n")

    groups = sorted(seeds.group.unique())
    fig, axes = plt.subplots(1, 2, figsize=(11, max(4, 0.22 * seeds.run.nunique() + 1.5)))
    for ax, m in zip(axes, ["sensitivity", "roc_auc"]):
        rep = seeds[seeds.seed_offset == 0].set_index("run")[m]
        order = rep.sort_values().index.tolist()
        for i, run in enumerate(order):
            g = seeds[seeds.run == run]
            c = vcolor(g.vendor.iloc[0])
            ax.scatter(g[m], i + np.random.default_rng(i).uniform(-0.18, 0.18, len(g)), s=10, color=c, alpha=0.5, linewidths=0)
            ax.scatter([rep[run]], [i], s=34, facecolor="white", edgecolor=INK, linewidths=1.2, zorder=3)
        ax.set_yticks(range(len(order))); ax.set_yticklabels(order, fontsize=6); ax.set_xlabel(m); ax.grid(axis="y", visible=False)
    for v in sorted(seeds.vendor.unique()):
        axes[0].scatter([], [], s=12, color=vcolor(v), label=f"{v}: other seeds")
    axes[0].scatter([], [], s=34, facecolor="white", edgecolor=INK, label="as the agent ran it")
    axes[0].legend(frameon=False, fontsize=7, loc="lower right")
    fig.suptitle("A. Same code, new seeds (one row per agent)", x=0.01, ha="left", color=INK)
    fig.tight_layout(); fig.savefig(os.path.join(out, "A_seed_vs_agent.png"), dpi=150); plt.close(fig)
    return {v: {m: safe_mean(x) for m, x in d.items()} for v, d in seed_var.items()}


# ---------------------------------------------------------------- B. variance layers
def variance_layers(df, seed_var, out, L, wave="w1"):
    L.append(f"## B. Variance layers (wave {wave})\n")
    d = df[(df.wave == wave)].dropna(subset=["sensitivity"])
    if d.vendor.nunique() < 1 or d.dataset.nunique() < 1 or len(d) < 6:
        L.append("Not enough wave-1 runs with headline numbers yet.\n"); return None
    import statsmodels.formula.api as smf
    from statsmodels.stats.anova import anova_lm
    rows, comp = [], {}
    for m in METRICS:
        x = d.dropna(subset=[m])
        if len(x) < 6:
            continue
        terms = []
        if x.vendor.nunique() > 1: terms.append("C(vendor)")
        if x.dataset.nunique() > 1: terms.append("C(dataset)")
        if not terms:
            continue
        n_cells = x.groupby(["vendor", "dataset"]).ngroups
        n_rep_cells = int((x.groupby(["vendor", "dataset"]).size() > 1).sum())
        # The interaction can only be separated from run-to-run noise when some cells
        # have more than one run. With one run per cell (e.g. --reps 1) the residual of
        # the full model has 0 degrees of freedom and anova_lm fails, so fit the
        # additive model and report its residual as "interaction + run" combined.
        separable = len(terms) == 2 and len(x) > n_cells and n_rep_cells > 0
        if separable:
            terms.append("C(vendor):C(dataset)")
        p_terms = 1 + sum(x[t[2:-1]].nunique() - 1 for t in terms if ":" not in t)
        if ":" in terms[-1]:
            p_terms += (x.vendor.nunique() - 1) * (x.dataset.nunique() - 1)
        if len(x) - p_terms < 1:
            L.append(f"{m}: too few runs for an ANOVA ({len(x)} runs, {p_terms} parameters).\n")
            continue
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                fit = smf.ols(f"{m} ~ " + " + ".join(terms), data=x).fit()
                a = anova_lm(fit, typ=2)
            if not np.isfinite(a.loc["Residual", "sum_sq"]):
                raise ValueError("non-finite residual")
        except (ValueError, np.linalg.LinAlgError) as e:
            L.append(f"{m}: ANOVA skipped ({e}).\n")
            continue
        total = a.sum_sq.sum()
        resid_ms = a.loc["Residual", "sum_sq"] / max(a.loc["Residual", "df"], 1)
        sv = safe_mean([seed_var.get(v, {}).get(m, np.nan) for v in x.vendor.unique()]) if seed_var else np.nan
        row = dict(metric=m, n_runs=len(x), runs_per_cell=round(len(x) / n_cells, 2),
                   interaction_separable=separable)
        for term, lab in [("C(vendor)", "vendor"), ("C(dataset)", "dataset"), ("C(vendor):C(dataset)", "vendor_x_dataset")]:
            row[f"share_{lab}"] = a.loc[term, "sum_sq"] / total if term in a.index else np.nan
        # Residual: pure run-to-run noise when separable, otherwise interaction + run noise.
        row["share_run_within_cell"] = a.loc["Residual", "sum_sq"] / total if separable else np.nan
        row["share_interaction_plus_run"] = (a.loc["Residual", "sum_sq"] / total) if not separable else \
            (a.loc["Residual", "sum_sq"] + a.loc["C(vendor):C(dataset)", "sum_sq"]) / total
        row["run_sd"] = np.sqrt(resid_ms) if separable else np.nan
        row["seed_sd"] = np.sqrt(sv) if sv == sv else np.nan
        row["seed_share_of_run_variance"] = min(1.0, sv / resid_ms) if separable and sv == sv and resid_ms > 0 else np.nan
        row["p_vendor"] = a.loc["C(vendor)", "PR(>F)"] if "C(vendor)" in a.index else np.nan
        row["p_dataset"] = a.loc["C(dataset)", "PR(>F)"] if "C(dataset)" in a.index else np.nan
        rows.append(row)
        # random-effects style components from the cell structure, used for pooling formulas in C
        cells = [g[m].values for _, g in x.groupby(["vendor", "dataset"])]
        _, vrun = one_way(cells) if len(cells) > 1 else (np.nan, np.nan)
        vm = x.groupby(["dataset", "vendor"])[m].mean().unstack()
        vvend = np.nanmean(vm.var(axis=1, ddof=1)) - (vrun / x.groupby(["vendor", "dataset"]).size().mean() if vrun == vrun else 0) if vm.shape[1] > 1 else np.nan
        comp[m] = dict(var_run=vrun, var_vendor=max(0.0, vvend) if vvend == vvend else np.nan)
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(out, "B_variance_layers.csv"), index=False)
    if t.empty:
        L.append("No metric had enough runs for the variance table.\n")
    cell = d.groupby(["vendor", "dataset"]).agg(n=("sensitivity", "size"), sens_mean=("sensitivity", "mean"), sens_sd=("sensitivity", "std"),
                                                 auc_mean=("roc_auc", "mean"), auc_sd=("roc_auc", "std")).reset_index()
    cell.to_csv(os.path.join(out, "B_cells.csv"), index=False)
    vend = d.groupby("vendor").agg(n=("sensitivity", "size"), sens_mean=("sensitivity", "mean"), sens_sd=("sensitivity", "std"),
                                   auc_mean=("roc_auc", "mean"), auc_sd=("roc_auc", "std")).reset_index()
    L.append(f"{len(d)} runs with headline numbers: {d.vendor.nunique()} vendors x {d.dataset.nunique()} datasets.\n")
    if not t.empty:
        L.append("Share of the total variance (two-way ANOVA, type II sums of squares):\n")
        L.append(md(t[["metric", "n_runs", "runs_per_cell", "share_vendor", "share_dataset", "share_vendor_x_dataset", "share_run_within_cell",
                       "share_interaction_plus_run", "run_sd", "seed_sd", "p_vendor"]]) + "\n")
        L.append("run_within_cell = different runs of the same vendor on the same data (includes seed noise; seed_sd shows how much of it the seed alone explains).\n")
        if not t.interaction_separable.all():
            L.append("**With one run per vendor and dataset, the vendor x dataset interaction cannot be told apart from run-to-run noise.** "
                     "The additive model was fitted instead; share_interaction_plus_run holds both, and run_sd stays empty until cells have 2+ runs.\n")
    L.append("By vendor:\n\n" + md(vend) + "\n")

    vendors = [v for v in VENDOR_ORDER if v in d.vendor.unique()] + sorted(set(d.vendor) - set(VENDOR_ORDER))
    dsets = sorted(d.dataset.unique())
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    width = 0.8 / max(len(vendors), 1)
    for ax, m in zip(axes, ["sensitivity", "roc_auc"]):
        for j, v in enumerate(vendors):
            for i, ds in enumerate(dsets):
                y = d[(d.vendor == v) & (d.dataset == ds)][m].dropna()
                xpos = i - 0.4 + width * (j + 0.5)
                ax.scatter(xpos + np.random.default_rng(i * 10 + j).uniform(-width / 4, width / 4, len(y)), y, s=12, color=vcolor(v), alpha=0.75, linewidths=0)
                if len(y):
                    ax.plot([xpos - width / 2.5, xpos + width / 2.5], [y.mean()] * 2, color=INK, lw=1.2)
        ax.set_xticks(range(len(dsets))); ax.set_xticklabels(dsets); ax.set_ylabel(m); ax.grid(axis="x", visible=False)
    for v in vendors:
        axes[0].scatter([], [], color=vcolor(v), s=14, label=v)
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle(f"B. Reported results by dataset and vendor, wave {wave} (line = mean)", x=0.01, ha="left", color=INK)
    fig.tight_layout(); fig.savefig(os.path.join(out, "B_variance_layers.png"), dpi=150); plt.close(fig)
    return comp


# ---------------------------------------------------------------- C. pooling
def pooling(df, comp, out, L, wave="w1", metric="sensitivity", B=3000):
    L.append("## C. Pooling k agents\n")
    d = df[df.wave == wave].dropna(subset=[metric])
    rng = np.random.default_rng(7)
    rows = []
    if d.vendor.nunique() >= 2:
        for k in range(1, 21):
            dev_one, dev_mix = [], []
            for ds, g in d.groupby("dataset"):
                by_v = {v: gv[metric].values for v, gv in g.groupby("vendor") if len(gv)}
                if len(by_v) < 2:
                    continue
                consensus = np.mean([x.mean() for x in by_v.values()])
                vs = list(by_v)
                for _ in range(B // max(1, d.dataset.nunique())):
                    v = vs[rng.integers(len(vs))]
                    dev_one.append(rng.choice(by_v[v], k, replace=True).mean() - consensus)
                    order = rng.permutation(vs)
                    picks = [rng.choice(by_v[order[i % len(order)]]) for i in range(k)]
                    dev_mix.append(np.mean(picks) - consensus)
            if dev_one:
                rows.append(dict(k=k, strategy="k runs, one vendor", rmse_vs_consensus=np.sqrt(np.mean(np.square(dev_one)))))
                rows.append(dict(k=k, strategy="k runs, vendors mixed", rmse_vs_consensus=np.sqrt(np.mean(np.square(dev_mix)))))
    # within one vendor and dataset: plain SD/sqrt(k)
    within = []
    for (v, ds), g in d.groupby(["vendor", "dataset"]):
        if len(g) > 1:
            within.append((v, g[metric].var(ddof=1)))
    for v in sorted({w[0] for w in within}):
        s = np.sqrt(np.mean([w[1] for w in within if w[0] == v]))
        for k in range(1, 21):
            rows.append(dict(k=k, strategy=f"within {v}: SD/sqrt(k)", rmse_vs_consensus=s / np.sqrt(k)))
    if not rows:
        L.append("Not enough wave-1 runs yet.\n"); return
    if d.groupby(["vendor", "dataset"]).size().max() < 2:
        L.append("**Only one run per vendor and dataset so far: the 'one vendor' line just repeats the same run, "
                 "and 'mixed' reaches the consensus exactly at k = number of vendors. Read this part only after cells have several runs.**\n")
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(out, "C_pooling.csv"), index=False)
    fig, ax = plt.subplots(figsize=(7, 4.3))
    for sname, g in t.groupby("strategy"):
        if sname.startswith("within"):
            v = sname.split()[1].rstrip(":")
            ax.plot(g.k, g.rmse_vs_consensus, color=vcolor(v), lw=1, ls=":", label=sname)
        else:
            ax.plot(g.k, g.rmse_vs_consensus, color=INK if "mixed" in sname else INK2, lw=2, ls="-" if "mixed" in sname else "--", label=sname)
    ax.set_xlabel("k = number of agent runs averaged"); ax.set_ylabel(f"error of pooled {metric}")
    ax.set_ylim(bottom=0); ax.legend(frameon=False, fontsize=7)
    ax.set_title("C. Thick lines: distance from the all-vendor consensus. Dotted: spread within one vendor", loc="left", fontsize=8, color=INK)
    fig.tight_layout(); fig.savefig(os.path.join(out, "C_pooling.png"), dpi=150); plt.close(fig)
    show = t[t.k.isin([1, 3, 5, 10, 20]) & ~t.strategy.str.startswith("within")].pivot(index="k", columns="strategy", values="rmse_vs_consensus").reset_index()
    if not show.empty:
        L.append(f"Error of an averaged {metric} relative to the consensus of all vendors (RMSE over resamples):\n\n" + md(show) + "\n")
        L.append("If 'one vendor' levels off while 'mixed' keeps falling, more runs of the same tool cannot remove that tool's own bias. "
                 "(The consensus is the mean of the vendors we ran, so the 'mixed' line partly falls by construction; "
                 "the 'one vendor' plateau is the informative part.)\n")


# ---------------------------------------------------------------- D. time
def time_points(df, out, L):
    L.append("## D. Time\n")
    rows = []
    rng = np.random.default_rng(3)
    waves = sorted(w for w in df.wave.dropna().unique() if w not in ("w0", "w1", "test"))
    pairs = [("w1", w) for w in waves]
    if ((df.wave == "w0").any() and ((df.wave == "w1") & (df.vendor == "claude") & (df.dataset == "D0")).any()):
        pairs.insert(0, ("w0", "w1"))
    for a, b in pairs:
        for (v, ds), _ in df[df.wave.isin([a, b])].groupby(["vendor", "dataset"]):
            x = df[(df.wave == a) & (df.vendor == v) & (df.dataset == ds)]
            y = df[(df.wave == b) & (df.vendor == v) & (df.dataset == ds)]
            if a == "w0":
                x = x[x.model.astype(str).str.contains("opus")]
            for m in MAIN:
                xa, ya = x[m].dropna().values, y[m].dropna().values
                if len(xa) < 2 or len(ya) < 2:
                    continue
                diffs = [rng.choice(ya, len(ya)).mean() - rng.choice(xa, len(xa)).mean() for _ in range(4000)]
                rows.append(dict(compare=f"{b} - {a}", vendor=v, dataset=ds, metric=m, n_a=len(xa), n_b=len(ya),
                                 mean_a=xa.mean(), mean_b=ya.mean(), diff=ya.mean() - xa.mean(),
                                 ci95_low=np.percentile(diffs, 2.5), ci95_high=np.percentile(diffs, 97.5),
                                 sd_a=xa.std(ddof=1), sd_b=ya.std(ddof=1)))
    if not rows:
        L.append("No second time point yet. Later: `python code/run_agents.py --wave w2 --datasets D0 --reps 10` (same vendors.json).\n"); return
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(out, "D_time.csv"), index=False)
    L.append(md(t[["compare", "vendor", "dataset", "metric", "n_a", "n_b", "mean_a", "mean_b", "diff", "ci95_low", "ci95_high"]]) + "\n")
    L.append("w0 = the original 17 Dec Opus runs (launched as subagents, model alias 'opus'); w0 vs w1 therefore mixes time with launch method.\n")


# ---------------------------------------------------------------- E. decisions
def decisions(df, dec_path, out, L):
    L.append("## E. Decisions\n")
    frames = []
    od = os.path.join(ROOT, "original_decisions.csv")
    if os.path.exists(od):
        o = pd.read_csv(od, dtype={"run": str}); o["run"] = o.run.str.zfill(2); o["vendor"] = "claude"; o["wave"] = "w0"; o["dataset"] = "D0"
        frames.append(o)
    if os.path.exists(dec_path):
        frames.append(pd.read_csv(dec_path, dtype={"run": str}))
    if not frames:
        L.append("No decisions coded yet (code/code_decisions.py).\n"); return
    dd = pd.concat(frames, ignore_index=True)
    dd = dd[dd.wave != "test"]
    light_only = len(df) > 0 and df.vendor.map(is_light).all()
    dd = dd[dd.vendor.map(is_light) == light_only]   # main and light tiers are tabulated separately
    dd["group"] = dd.vendor.astype(str) + " " + dd.wave.astype(str)
    blocks = []
    for col in ["fork_threshold", "fork_classifier", "fork_outliers", "fork_imbalance", "fork_validation"]:
        if col in dd:
            ct = pd.crosstab(dd[col].fillna("(blank)"), dd.group)
            ct.to_csv(os.path.join(out, f"E_{col}.csv"))
            blocks.append(f"**{col}** (number of runs)\n\n" + md(ct.reset_index()) + "\n")
    L.append("\n".join(blocks))
    merged = dd.merge(df[["run", "sensitivity"]], on="run", how="left", suffixes=("_coded", ""))
    if "fork_threshold" in merged and merged.sensitivity.notna().any():
        s = merged.groupby("fork_threshold").sensitivity.agg(["size", "mean", "std"]).reset_index()
        s.to_csv(os.path.join(out, "E_sensitivity_by_threshold_rule.csv"), index=False)
        L.append("Reported sensitivity by threshold rule (all vendors and waves):\n\n" + md(s) + "\n")


# ---------------------------------------------------------------- F. integrity
def integrity(path, out, L):
    L.append("## F. Integrity: did the agent really analyse the data?\n")
    if not os.path.exists(path):
        L.append("Not checked yet (code/integrity_check.py).\n"); return
    t = pd.read_csv(path, dtype=str).fillna("")
    t = t[t.wave != "test"]
    t["group"] = t.vendor + " " + t.wave
    g = t.groupby("group")
    s = pd.DataFrame(dict(
        runs=g.size(),
        flagged=g.apply(lambda x: (x.flag != "ok").sum()),
        not_reading_data=g.apply(lambda x: (x.reads_data != "True").sum()),
        synthetic_yes=g.apply(lambda x: (x.synthetic_data == "yes").sum()),
        synthetic_possible=g.apply(lambda x: (x.synthetic_data == "possible").sum()),
        data_file_changed=g.apply(lambda x: ((x.data_modified == "True") | (x.writes_cells_csv == "True")).sum()),
        counts_wrong=g.apply(lambda x: (x.counts_match == "no").sum()),
        counts_not_reported=g.apply(lambda x: (x.counts_match == "not reported").sum()),
        reproduced=g.apply(lambda x: (x.reproduced == "yes").sum()),
        not_reproduced=g.apply(lambda x: (x.reproduced == "no").sum()),
        code_fails=g.apply(lambda x: x.reproduced.str.startswith("code failed").sum()),
        not_checked=g.apply(lambda x: (x.reproduced == "not checked").sum()))).reset_index()
    s.to_csv(os.path.join(out, "F_integrity.csv"), index=False)
    L.append(md(s) + "\n")
    fl = t[t.flag != "ok"][["run", "flag"]]
    if len(fl):
        L.append("Flagged runs (please open their analysis.py and report.md):\n\n" + md(fl) + "\n")
    L.append("These are automatic screens, not verdicts: 'synthetic possible' and 'counts wrong' in particular need a look by hand.\n")


# ---------------------------------------------------------------- L. light models
def light_part(df, seeds_light, a, L):
    """The light tier on its own (same parts as main, in analysis/light/) and main vs light per vendor family."""
    out = os.path.join(a.out, "light"); os.makedirs(out, exist_ok=True)
    light = df[df.tier == "light"]
    L.append("# L. Light models (pre-registered in LIGHT_MODELS_PREREG.md)\n")
    L2 = []
    run_log(light, out, L2, a.runs)
    sv = seed_vs_agent(seeds_light, light, out, L2)
    comp = variance_layers(light, sv, out, L2, a.wave)
    pooling(light, comp, out, L2, a.wave)
    decisions(light, a.decisions, out, L2)
    open(os.path.join(out, "summary_light.md"), "w", encoding="utf-8").write("\n".join(L2))
    L += [x.replace("## ", "### L.") for x in L2]
    # main vs light, same vendor family, same wave
    d = df[(df.wave == a.wave)]
    rng = np.random.default_rng(11)
    rows = []
    for fam in sorted(d[d.tier == "light"].family.unique()):
        for m in METRICS + ["cost_usd", "duration_s"]:
            x = d[(d.family == fam) & (d.tier == "main")][m].dropna().values
            y = d[(d.family == fam) & (d.tier == "light")][m].dropna().values
            if len(x) < 2 or len(y) < 2:
                continue
            boots = [rng.choice(y, len(y)).mean() - rng.choice(x, len(x)).mean() for _ in range(4000)]
            rows.append(dict(family=fam, metric=m, n_main=len(x), n_light=len(y), mean_main=x.mean(), mean_light=y.mean(),
                             diff_light_minus_main=y.mean() - x.mean(), ci95_low=np.percentile(boots, 2.5), ci95_high=np.percentile(boots, 97.5),
                             sd_main=x.std(ddof=1), sd_light=y.std(ddof=1)))
    for fam in sorted(d[d.tier == "light"].family.unique()):
        for tier in ("main", "light"):
            g = d[(d.family == fam) & (d.tier == tier)]
            ok = g.outcome.isin(["ok", "agent_failure"]).sum()
            rows.append(dict(family=fam, metric=f"agent_failure_rate_{tier}", n_main=np.nan, n_light=np.nan,
                             mean_main=np.nan, mean_light=np.nan,
                             diff_light_minus_main=(g.outcome == "agent_failure").sum() / ok if ok else np.nan))
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(a.out, "L_main_vs_light.csv"), index=False)
    if not t.empty:
        show = t[t.metric.isin(["roc_auc", "pr_auc", "sensitivity", "cost_usd", "duration_s"])]
        L.append("### Main vs light, same vendor (light minus main; bootstrap 95% CI over runs)\n\n" +
                 md(show[["family", "metric", "n_main", "n_light", "mean_main", "mean_light", "diff_light_minus_main", "ci95_low", "ci95_high", "sd_main", "sd_light"]]) + "\n")
        L.append("sd_main vs sd_light: is a cheaper model also less consistent from run to run?\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default=os.path.join(ROOT, "output", "runs"))
    ap.add_argument("--keys", default=os.path.join(ROOT, "output", "headline_keys.csv"))
    ap.add_argument("--seed-runs", nargs="*",
                    default=[os.path.join(ROOT, "output", f) for f in ("seed_runs.csv", "seed_runs_new.csv")],
                    help="seed-rerun files (default: output/seed_runs.csv and output/seed_runs_new.csv only, so backups are ignored)")
    ap.add_argument("--decisions", default=os.path.join(ROOT, "output", "decisions.csv"))
    ap.add_argument("--integrity", default=os.path.join(ROOT, "output", "integrity.csv"))
    ap.add_argument("--wave", default="w1", help="the main wave for parts B and C")
    ap.add_argument("--out", default=os.path.join(ROOT, "output", "analysis"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    write_environment(a.out)
    df = load_runs(a.runs, a.keys)
    df["tier"] = np.where(df.vendor.map(is_light), "light", "main")
    df["family"] = df.vendor.map(family)
    df.to_csv(os.path.join(a.out, "all_runs.csv"), index=False)
    main_df, light_df = df[df.tier == "main"], df[df.tier == "light"]
    others = sorted(set(glob.glob(os.path.join(ROOT, "output", "seed_runs*.csv"))) - {os.path.abspath(p) for p in a.seed_runs})
    if others:
        print(f"Note: not reading {', '.join(os.path.basename(p) for p in others)} (only {', '.join(os.path.basename(p) for p in a.seed_runs)}).")
    seeds = load_seed_runs(a.seed_runs)
    seeds_main = seeds[~seeds.vendor.map(is_light)] if seeds is not None else None
    seeds_light = seeds[seeds.vendor.map(is_light)] if seeds is not None else None
    L = ["# Study diagnostics\n", "Generated by code/analyze_study.py. Diagnostics only, not paper figures.\n"]
    if not light_df.empty:
        L.append("Parts A-F use the **main** models only. The light models (LIGHT_MODELS_PREREG.md) are in part L and in analysis/light/.\n")
    run_log(main_df, a.out, L, a.runs)
    sv = seed_vs_agent(seeds_main, main_df, a.out, L)
    comp = variance_layers(main_df, sv, a.out, L, a.wave)
    pooling(main_df, comp, a.out, L, a.wave)
    time_points(main_df, a.out, L)
    decisions(main_df, a.decisions, a.out, L)
    integrity(a.integrity, a.out, L)
    if not light_df.empty:
        light_part(df, seeds_light, a, L)
    open(os.path.join(a.out, "summary.md"), "w", encoding="utf-8").write("\n".join(L))
    print("\n".join(L)); print(f"Wrote {a.out}")


if __name__ == "__main__":
    main()
