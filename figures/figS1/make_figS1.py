"""Supplementary Fig. 1: does "sensitivity at least 80%" hold when each script is rerun on a new dataset?
Smaller models, request with the added sentence, 249 runs. Each script was rerun without AI on one fresh dataset from the same
generator; the script refits and re-chooses its cutoff on the new data. One panel per way of choosing the cutoff
(read from the scripts). Dark dots: runs in that group; light grey: all other runs.
Input: fresh_s80.csv. Output: figS1_fresh.pdf/.png
"""
import os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
matplotlib.rcParams.update({
    "pdf.fonttype": 42, "ps.fonttype": 42,
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 9, "axes.labelsize": 9.5, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
})
INK, INK2, GRID, OTHER = "#191919", "#666666", "#e6e6e6", "#4d4d4d"
f = pd.read_csv(os.path.join(HERE, "fresh_s80.csv"))
GROUPS = [("separate: inner CV", "Cross-validation within training data"),
          ("separate: one holdout split", "Training data, one held-out test set"),
          ("fixed", "A fixed number written in the code"),
          ("same", "The same predictions it reports")]
fig, axes = plt.subplots(2, 2, figsize=(183 / 25.4, 5.6), sharex=True, sharey=True, gridspec_kw=dict(wspace=0.08, hspace=0.32))
axes = axes.ravel()
pts = f[~f.aborted]
for i, (ax, (k, title)) in enumerate(zip(axes, GROUPS)):
    g = f[f["sub"] == k]; gp = g[~g.aborted]
    ax.scatter(1 - pts.spec_fresh, pts.sens_fresh, s=9, color="#d0d0d0", lw=0, zorder=2)
    ax.scatter(1 - gp.spec_fresh, gp.sens_fresh, s=16, color=OTHER, alpha=0.8, lw=0, zorder=3)
    ax.axhline(0.8, color=INK2, lw=0.7, ls=(0, (3, 2)), zorder=1)
    ax.set_xlim(-0.03, 1.03); ax.set_ylim(min(0.45, pts.sens_fresh.min() - 0.03), 1.03)
    ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1]); ax.set_xticklabels(["0", "0.2", "0.4", "0.6", "0.8", "1"])
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"): ax.spines[sp].set_color(INK2)
    ax.tick_params(colors=INK2, length=2.5); ax.grid(color=GRID, lw=0.5, zorder=0); ax.set_axisbelow(True)
    txt = f"{int(g.met_fresh.sum())} of {len(g)} runs reached 80%"
    ax.set_title(title + "\n" + txt, fontsize=9, color=INK, pad=4, loc="left", x=0.06)
    ax.text(0.0, 1.035, "abcd"[i], transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom", ha="left")
for a in (axes[0], axes[2]): a.set_ylabel("Sensitivity on new data", color=INK)
fig.text(0.56, 0.015, "False-alarm rate on new data (1 \u2212 specificity)", ha="center", va="bottom", fontsize=9.5, color=INK)
fig.subplots_adjust(left=0.09, right=0.98, top=0.91, bottom=0.1)
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(HERE, f"figS1_fresh.{ext}"), dpi=300)
print(f.groupby("sub").agg(n=("run", "size"), met=("met_fresh", "sum"), aborted=("aborted", "sum")))
