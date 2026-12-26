"""Figure 1: how much do agents differ, compared with re-running one agent's code with new seeds?

Data (main study, wave w1, dataset D0, 10 agents per vendor):
  seed_reruns_D0.csv  - each agent's own code re-run with seed offsets 0..5 (offset 0 = the agent's own run;
                        it reproduced the reported numbers for 50/50 agents). From agent_w1_full/seed_runs_new.csv.
  cutoff_rules_D0.csv - cutoff rule behind each agent's reported sensitivity, checked by reading each analysis.py.

Outputs: fig1_sens.pdf/.png, and sd_table.csv (seed SD and agent SD by vendor, all, and all without Mistral).

Run:  python make_fig1.py      (needs pandas, numpy, matplotlib)
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
matplotlib.rcParams.update({
    "pdf.fonttype": 42, "ps.fonttype": 42,           # embed TrueType fonts (journal requirement)
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 9, "axes.labelsize": 9.5, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
})
INK, INK2, GRID, BAND = "#191919", "#666666", "#e6e6e6", "#f6f6f6"
RED, OTHER, SEED = "#ec4647", "#4d4d4d", "#5a5a5a"
VENDORS = [("claude", "Claude Opus 5.6"), ("openai", "GPT-6.3 Astra"), ("google", "Gemini 3.8 Flash"),
           ("deepseek", "DeepSeek V4 Pro"), ("mistral", "Mistral Large 4")]
WIDTH_IN = 183 / 25.4                                 # Nature Methods full page width

s = pd.read_csv(os.path.join(HERE, "seed_reruns_D0.csv"))
rules = pd.read_csv(os.path.join(HERE, "cutoff_rules_D0.csv")).set_index("run")
own = s[s.seed_offset == 0].set_index("run")
assert own.matches_original.astype(str).eq("True").all()


def one_way(groups):
    """Random-effects one-way ANOVA: (between-agent variance, within-agent seed variance)."""
    groups = [np.asarray(g, float)[~np.isnan(g)] for g in groups]
    groups = [g for g in groups if len(g)]
    k, N = len(groups), sum(len(g) for g in groups)
    grand = np.concatenate(groups).mean()
    msb = sum(len(g) * (g.mean() - grand) ** 2 for g in groups) / (k - 1)
    msw = sum(((g - g.mean()) ** 2).sum() for g in groups) / (N - k)
    n0 = (N - sum(len(g) ** 2 for g in groups) / N) / (k - 1)
    return max(0.0, (msb - msw) / n0), msw


rows = []
subsets = [(v, s[s.vendor == v]) for v, _ in VENDORS] + [("all", s), ("all except mistral", s[s.vendor != "mistral"])]
for name, sub in subsets:
    for m in ["sensitivity", "roc_auc"]:
        va, vw = one_way([g[m].values for _, g in sub.groupby("run")])
        rows.append(dict(agents=name, metric=m, n_agents=sub.run.nunique(), seed_sd=np.sqrt(vw), agent_sd=np.sqrt(va),
                         share_from_agent=va / (va + vw)))
pd.DataFrame(rows).round(4).to_csv(os.path.join(HERE, "sd_table.csv"), index=False)


def panel(ax, v, m):
    sub = own[own.vendor == v].sort_values(["sensitivity", "roc_auc"])   # same agent order in both rows
    for i, run in enumerate(sub.index):
        if i % 2 == 1:                                          # faint band: which seeds belong to which run
            ax.axvspan(i - 0.5, i + 0.5, color=BAND, lw=0, zorder=-1)
        seeds = s[(s.run == run) & (s.seed_offset > 0)][m].values
        # the run's 5 seed reruns in one vertical strip just right of its own result;
        # semi-transparent, so seeds that give the same value look darker
        ax.scatter(np.full(len(seeds), i + 0.17), seeds, s=9, color=SEED, alpha=0.5, linewidths=0, zorder=2)
        f1 = bool(rules.loc[run, "best_f1_checked"])
        ax.scatter([i - 0.15], [sub.loc[run, m]], s=20, zorder=3, linewidths=0.9,
                   facecolor=RED if f1 else "white", edgecolor=RED if f1 else OTHER)
    ax.set_xlim(-0.5, len(sub) - 0.5)
    ax.set_xticks([])
    for sp in ("top", "right", "bottom"):
        ax.spines[sp].set_visible(False)
    ax.spines["left"].set_color(INK2)
    ax.tick_params(axis="y", colors=INK2, length=2.5)
    ax.grid(axis="y", color=GRID, linewidth=0.5, zorder=0)
    ax.set_axisbelow(True)


def draw(with_auc, stem):
    sens_lim, auc_lim = (0.1, 1.02), (0.72, 0.97)
    if with_auc:
        hr = [sens_lim[1] - sens_lim[0], auc_lim[1] - auc_lim[0]]        # same height per 0.1 unit
        fig, axes = plt.subplots(2, 5, figsize=(WIDTH_IN, 4.0), sharey="row",
                                 gridspec_kw=dict(height_ratios=hr, hspace=0.12, wspace=0.12))
    else:
        fig, axes = plt.subplots(1, 5, figsize=(WIDTH_IN, 3.0), sharey=True, gridspec_kw=dict(wspace=0.12))
        axes = axes[None, :]
    for j, (v, label) in enumerate(VENDORS):
        panel(axes[0, j], v, "sensitivity")
        axes[0, j].set_title(label, fontsize=9.5, color=INK, pad=4)
        axes[0, j].set_ylim(*sens_lim)
        if with_auc:
            panel(axes[1, j], v, "roc_auc")
            axes[1, j].set_ylim(*auc_lim)
    axes[0, 0].set_ylabel("Sensitivity", color=INK)
    axes[0, 0].set_yticks(np.arange(0.2, 1.01, 0.2))
    if with_auc:
        axes[1, 0].set_ylabel("ROC AUC", color=INK)
        axes[1, 0].set_yticks([0.75, 0.85, 0.95])
    fig.text(0.535, 0.125 if with_auc else 0.155, "Each panel: 10 independent runs of one agent, sorted by sensitivity (same order in both rows)"
             if with_auc else "Each panel: 10 independent runs of one agent, sorted by sensitivity",
             ha="center", va="top", color=INK2, fontsize=8.5)
    handles = [Line2D([], [], ls="", marker="o", ms=5, mfc=RED, mec=RED, mew=0.9, label="One run, cutoff = best F1"),
               Line2D([], [], ls="", marker="o", ms=5, mfc="white", mec=OTHER, mew=0.9, label="One run, other cutoff rule"),
               Line2D([], [], ls="", marker="o", ms=2.6, mfc=SEED, mec=SEED, alpha=0.6, label="Same run's code, 5 new seeds")]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=8.5,
               bbox_to_anchor=(0.5, -0.01), handletextpad=0.3, columnspacing=1.6)
    fig.subplots_adjust(left=0.08, right=0.995, top=0.91, bottom=0.2 if not with_auc else 0.15)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(HERE, f"{stem}.{ext}"), dpi=300)
    plt.close(fig)


draw(False, "fig1_sens")
print(pd.read_csv(os.path.join(HERE, "sd_table.csv")).to_string(index=False))
