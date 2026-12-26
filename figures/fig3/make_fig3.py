"""Figure 3: one sentence in the prompt ("Sensitivity should be at least 80%") and what it fixes.

Light models only (claude-haiku-5-5, gpt-6-luna, Gemini Flash-Lite, DeepSeek and Mistral light entries), datasets D0-D4,
10 runs per model and dataset. Each dot is one run's reported operating point.
Inputs (this folder):
  reported_light_s80.csv  light wave w1 (original prompt) and s80 wave (prompt + target sentence), reported values
                          (google_light_s80_D4_07 specificity derived from its own counts, 294/500)
  fresh_s80.csv           s80 scripts rerun without AI on one fresh dataset from the same generator, with where the
                          cutoff was chosen (coded from the scripts; see agent_study_notes/s80_fresh/)
Outputs: fig3_target.pdf/.png (panels a, b), fig3_target_with_fresh.pdf/.png (adds panel c, proposed)
Run:  python make_fig3.py
"""
import os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
matplotlib.rcParams.update({
    "pdf.fonttype": 42, "ps.fonttype": 42,
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 9, "axes.labelsize": 9.5, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
})
INK, INK2, GRID, RED, OTHER = "#191919", "#666666", "#e6e6e6", "#ec4647", "#4d4d4d"
WIDTH_IN = 183 / 25.4

rep = pd.read_csv(os.path.join(HERE, "reported_light_s80.csv"))
fresh = pd.read_csv(os.path.join(HERE, "fresh_s80.csv"))


def style(ax, ylabel=True):
    ax.set_xlim(0, 0.8); ax.set_ylim(0, 1.02)
    ax.set_xticks(np.arange(0, 0.81, 0.2)); ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.set_xticklabels(["0", "0.2", "0.4", "0.6", "0.8"]); ax.set_yticklabels(["0", "0.2", "0.4", "0.6", "0.8", "1.0"])
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"): ax.spines[sp].set_color(INK2)
    ax.tick_params(colors=INK2, length=2.5)
    ax.grid(color=GRID, lw=0.5, zorder=0); ax.set_axisbelow(True)
    ax.axhline(0.8, color=INK2, lw=0.7, ls=(0, (3, 2)), zorder=1)
    ax.set_xlabel("False-alarm rate (1 \u2212 specificity)", color=INK)
    if ylabel: ax.set_ylabel("Sensitivity", color=INK)
    else: ax.tick_params(labelleft=False)


def reported_panel(ax, arm, title, ylabel):
    d = rep[(rep.arm == arm)].dropna(subset=["sensitivity", "specificity"])
    ax.scatter(1 - d.specificity, d.sensitivity, s=13, color=OTHER, alpha=0.45, lw=0, zorder=3)
    met = (d.sensitivity >= 0.8).sum()
    ax.set_title(title, fontsize=9.5, color=INK, pad=4)
    ax.text(0.97, 0.03, f"{met} of {len(d)} runs report \u2265 0.80", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=8.5, color=INK)
    style(ax, ylabel)


def draw(with_fresh):
    n = 3 if with_fresh else 2
    fig, axes = plt.subplots(1, n, figsize=(WIDTH_IN if with_fresh else WIDTH_IN * 0.7, 3.4 if with_fresh else 3.0),
                             gridspec_kw=dict(wspace=0.12))
    reported_panel(axes[0], "light", "Original prompt", True)
    reported_panel(axes[1], "s80", "Prompt + 80% target", False)
    if with_fresh:
        ax = axes[2]
        f = fresh[~fresh.aborted].dropna(subset=["sens_fresh", "spec_fresh"])
        kinds = [("same", "o", "white", OTHER, "re-chosen on the reported predictions"),
                 ("separate: inner CV", "o", OTHER, OTHER, "chosen on inner CV"),
                 ("separate: one holdout split", "^", OTHER, OTHER, "training split, one holdout split"),
                 ("fixed", "s", RED, RED, "number typed into the script")]
        for k, m, fc, ec, lab in kinds:
            g = f[f["sub"] == k]
            ax.scatter(1 - g.spec_fresh, g.sens_fresh, s=16 if m != "^" else 19, marker=m, facecolor=fc, edgecolor=ec,
                       linewidths=0.8, alpha=0.75, zorder=3)
        ax.set_title("80% target, rerun on fresh data", fontsize=9.5, color=INK, pad=4)
        met = int(fresh.met_fresh.sum())
        ax.text(0.97, 0.03, f"{met} of {len(fresh)} runs reach \u2265 0.80", transform=ax.transAxes,
                ha="right", va="bottom", fontsize=8.5, color=INK)
        style(ax, False)
        h = [Line2D([], [], ls="", marker=m, ms=5, mfc=fc, mec=ec, mew=0.8, label=lab) for _, m, fc, ec, lab in kinds]
        fig.legend(handles=h, title="c: where the cutoff was chosen", title_fontsize=8.5, loc="lower center", ncol=2, frameon=False,
                   fontsize=8.5, handletextpad=0.3, columnspacing=1.2, bbox_to_anchor=(0.5, -0.01))
    for i, ax in enumerate(axes):
        ax.text(-0.04 if i else -0.17, 1.09, "abc"[i], transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom")
    fig.text(0.5, 0.985, "Light models only (the cheaper tier of the same five vendors)", ha="center", va="top", fontsize=8.5, color=INK2)
    fig.subplots_adjust(left=0.07 if with_fresh else 0.1, right=0.975, top=0.80, bottom=0.36 if with_fresh else 0.17)
    name = "fig3_target_with_fresh" if with_fresh else "fig3_target"
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(HERE, f"{name}.{ext}"), dpi=300)
    plt.close(fig)


draw(False)
draw(True)
for arm in ("light", "s80"):
    d = rep[rep.arm == arm].dropna(subset=["sensitivity", "specificity"])
    print(arm, len(d), "sens>=0.8:", (d.sensitivity >= 0.8).sum(), "median FAR", round((1 - d.specificity).median(), 3),
          "FAR 5-95%", np.round(np.percentile(1 - d.specificity, [5, 95]), 3),
          "sens 5-95%", np.round(np.percentile(d.sensitivity, [5, 95]), 3))
