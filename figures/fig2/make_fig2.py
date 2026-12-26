"""Figure 2 (column version): which single decision moves sensitivity most, and do the coded decisions reproduce each run?

Inputs (this folder; produced by replay_D0.py and replay_D0_youden_check.py; plan in PLAN.md):
  replay_one_at_a_time.csv                 panel a, pre-specified baseline (modal coded choice, 0.5 cutoff), 20 split seeds/option
  replay_one_at_a_time_youden_baseline.csv panel a, same with a Youden cutoff in the baseline (POST HOC, not in PLAN.md)
  replay_baseline_seeds.csv                baseline from one 5-fold CV, 20 split seeds (grey band)
  replay_runs.csv                          panel b, 50 runs, mean over 10 split seeds
Rule for panel a (applied to every decision, no hand-picking): among options chosen by at least MIN_RUNS of the 50 runs
and different from the baseline option, show the one whose change from the pre-specified 0.5-cutoff baseline is largest
in absolute value. Rows sorted by that change. Open dots: the same option against the post hoc Youden baseline.
Outputs: fig2_replay.pdf / .png (183 mm, two panels side by side, text sizes as Fig. 1), panel_a_values.csv
The all-options version is make_fig2_full.py -> fig2_replay_full.pdf / .png.
Run:  python make_fig2.py
"""
import os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

HERE = os.path.dirname(os.path.abspath(__file__))
MIN_RUNS = 3
matplotlib.rcParams.update({
    "pdf.fonttype": 42, "ps.fonttype": 42,
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 9, "axes.labelsize": 9.5, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
})
INK, INK2, GRID, BAND = "#191919", "#666666", "#e6e6e6", "#ececec"
RED, OTHER = "#ec4647", "#4d4d4d"
WIDTH_IN = 183 / 25.4

one = pd.read_csv(os.path.join(HERE, "replay_one_at_a_time.csv"))
yb = pd.read_csv(os.path.join(HERE, "replay_one_at_a_time_youden_baseline.csv")).set_index(["decision", "option"])
bseeds = pd.read_csv(os.path.join(HERE, "replay_baseline_seeds.csv"))
runs = pd.read_csv(os.path.join(HERE, "replay_runs.csv"))

base05 = one[one.is_baseline].mean_sens.iloc[0]
baseY = yb.loc[("cutoff", "Youden"), "mean_sens"]   # Youden baseline = the 0.5 baseline with the cutoff set to Youden
DEC = {"cutoff": "Cutoff rule", "imbalance": "Class weights", "classifier": "Classifier", "outliers": "Outliers",
       "features": "Features", "transform": "Scaling", "validation": "Validation"}
# plain labels for the options the rule can select (decision is implied by the wording)
LAB = {("cutoff", "best F1"): "Best-F1 cutoff", ("cutoff", "Youden"): "Youden cutoff",
       ("imbalance", "none"): "No class weights", ("classifier", "GBM"): "Gradient boosting",
       ("classifier", "SVM"): "SVM", ("outliers", "4 -> NA"): "Outliers set to missing",
       ("outliers", "clipped"): "Outliers clipped", ("features", "A-D + plate"): "Plate added as feature",
       ("transform", "robust"): "Robust scaling", ("validation", "LOPO"): "Leave one plate out",
       ("validation", "holdout 20%"): "Holdout 20%"}

rows = []
for dec in DEC:
    c = one[(one.decision == dec) & ~one.is_baseline & (one.n_runs >= MIN_RUNS)].copy()
    c["d05"] = c.mean_sens - base05
    r = c.loc[c.d05.abs().idxmax()]
    vY = yb.loc[(dec, r.option), "mean_sens"]       # for the cutoff row this is compared with Youden itself
    rows.append(dict(decision=dec, option=r.option, n_runs=int(r.n_runs), sens_05=r.mean_sens, change_05=r.d05,
                     sens_youden=vY, change_youden=vY - baseY))
tab = pd.DataFrame(rows).sort_values("change_05", key=np.abs, ascending=True).reset_index(drop=True)
tab.round(3).to_csv(os.path.join(HERE, "panel_a_values.csv"), index=False)

fig = plt.figure(figsize=(WIDTH_IN, 3.15))
axa = fig.add_axes([0.235, 0.17, 0.325, 0.64])
axb = fig.add_axes([0.695, 0.17, 0.27, 0.64])

# ---------------- panel a: change from baseline
lo, hi = np.percentile(bseeds.sens, [2.5, 97.5]) - base05
axa.axvspan(lo, hi, color=BAND, lw=0, zorder=0)
axa.axvline(0, color=INK2, lw=0.7, ls=(0, (3, 2)), zorder=1)
for i, r in tab.iterrows():
    axa.plot([0, r.change_05], [i, i], color="#c8c8c8", lw=1.0, zorder=2, solid_capstyle="butt")
    axa.scatter(r.change_05, i, s=30, color=OTHER, zorder=4, lw=0)
    axa.scatter(r.change_youden, i, s=30, facecolor="white", edgecolor=OTHER, linewidths=1.0, zorder=3)
axa.set_yticks(range(len(tab)))
axa.set_yticklabels([f"{LAB.get((d, o), DEC[d] + ': ' + o)} ({n})" for d, o, n in zip(tab.decision, tab.option, tab.n_runs)],
                    color=INK)
axa.set_ylim(-0.6, len(tab) - 0.4)
ticks = np.round(np.arange(-0.6, 0.21, 0.2), 1)
axa.set_xlim(-0.72, 0.2); axa.set_xticks(ticks)
axa.set_xticklabels(["0" if t == 0 else f"{t:+.1f}".replace("-", "\u2212") for t in ticks])
for sp in ("top", "right", "left"): axa.spines[sp].set_visible(False)
axa.spines["bottom"].set_color(INK2)
axa.tick_params(axis="x", colors=INK2, length=2.5); axa.tick_params(axis="y", length=0, pad=3)
axa.grid(axis="x", color=GRID, lw=0.5, zorder=0); axa.set_axisbelow(True)
axa.set_xlabel("Change in sensitivity from baseline", color=INK)
fig.text(0.01, 0.975, "a", fontsize=10, fontweight="bold", va="top")
h = [Line2D([], [], ls="", marker="o", ms=5.5, mfc=OTHER, mec=OTHER, label="Cutoff fixed at 0.5"),
     Line2D([], [], ls="", marker="o", ms=5.5, mfc="white", mec=OTHER, mew=1.0,
            label="Cutoff tuned to the data (Youden's index)"),
     Patch(facecolor=BAND, edgecolor="none", label="Baseline, one CV split (95% range)")]
fig.legend(handles=h, loc="upper left", bbox_to_anchor=(0.035, 0.995), frameon=False, fontsize=8.5,
           handletextpad=0.4, labelspacing=0.25, borderaxespad=0)

# ---------------- panel b
f1 = runs.cutoff == "best F1"; ho = runs.validation.str.startswith("holdout")
for m, sel in [("o", ~ho), ("^", ho)]:
    for is_f1 in (False, True):
        s = sel & (f1 == is_f1)
        axb.scatter(runs.replay_full[s], runs.reported_sens[s], s=22 if m == "o" else 26, marker=m, zorder=3,
                    facecolor=RED if is_f1 else "white", edgecolor=RED if is_f1 else OTHER, linewidths=0.9)
axb.plot([0, 1], [0, 1], color=INK2, lw=0.7, ls=(0, (3, 2)), zorder=1)
axb.set_xlim(0.1, 1.0); axb.set_ylim(0.1, 1.0)
axb.set_xticks(np.arange(0.2, 1.01, 0.2)); axb.set_yticks(np.arange(0.2, 1.01, 0.2))
for sp in ("top", "right"): axb.spines[sp].set_visible(False)
for sp in ("left", "bottom"): axb.spines[sp].set_color(INK2)
axb.tick_params(colors=INK2, length=2.5); axb.grid(color=GRID, lw=0.5, zorder=0); axb.set_axisbelow(True)
axb.set_xlabel("Replayed from coded decisions", color=INK)
axb.set_ylabel("Reported sensitivity", color=INK)
fig.text(0.61, 0.975, "b", fontsize=10, fontweight="bold", va="top")
hb = [Line2D([], [], ls="", marker="o", ms=5, mfc=RED, mec=RED, label="cutoff = best F1"),
      Line2D([], [], ls="", marker="o", ms=5, mfc="white", mec=OTHER, mew=0.9, label="other cutoff rule"),
      Line2D([], [], ls="", marker="^", ms=5.3, mfc="white", mec=OTHER, mew=0.9, label="single holdout split")]
fig.legend(handles=hb, loc="upper left", bbox_to_anchor=(0.635, 0.995), frameon=False, fontsize=8.5,
           handletextpad=0.3, labelspacing=0.25, borderaxespad=0)

for ext in ("pdf", "png"):
    fig.savefig(os.path.join(HERE, f"fig2_replay.{ext}"), dpi=300)
print(tab.round(3).to_string(index=False))
print("baselines", round(base05, 3), round(baseY, 3), "band (change)", np.round([lo, hi], 3))
