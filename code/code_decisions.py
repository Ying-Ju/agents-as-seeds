"""Code each agent run's analysis decisions into decisions.csv (step 3 of the pilot).

In the original pilot this step was done by hand: I read each run's analysis.py and report.md
and filled one row per run. This script reproduces that with an LLM coder (a separate, tool-less
`claude -p` call per run) that follows the same rubric. It is a convenience, not ground truth:
check the output against the code, and correct by hand where needed (or use --template to
start a blank sheet and code everything manually).

Usage:
  python code/code_decisions.py                    # codes every run in output/runs not yet in output/decisions.csv
  python code/code_decisions.py --template         # blank rows for manual coding
(study version: rubric made dataset-neutral, vendor/wave/dataset columns added, already-coded rows are kept,
so your manual corrections survive a rerun.)

Columns
  run, llm                       run id and agent model (from agent_meta.json)
  outlier_handling ... validation  short free-text description of each decision
  fork_outliers, fork_transform, fork_classifier, fork_threshold, fork_validation, fork_imbalance
                                 the same decisions mapped to the replay categories (see RUBRIC);
                                 "other" (or "resampling") marks a decision the replay pipeline cannot reproduce,
                                 and such runs are listed but not replayed
  roc_auc, pr_auc, sensitivity, specificity, ppv
                                 the headline numbers the agent itself presented for its main model
"""
import datetime as dt
import argparse, csv, json, os, re, shutil, subprocess, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pilot_common import claude_env

COLS = ["run", "vendor", "wave", "dataset", "llm", "outlier_handling", "imputation", "missing_indicator", "plate", "features", "transform",
        "classifier", "imbalance", "threshold_rule", "validation",
        "fork_outliers", "fork_transform", "fork_classifier", "fork_threshold", "fork_validation", "fork_imbalance",
        "roc_auc", "pr_auc", "sensitivity", "specificity", "ppv"]

RUBRIC = """You are coding the analysis decisions made in one run of a data-analysis agent.
The data: cells.csv with enzyme_A..enzyme_D, plate (P1-P3), status (normal/diseased); 50 of 550 diseased.
It contains missing values in B and C, and 4 implausible values in A/B (two ~10x decimal-shift typos, one zero, one negative).
Read the code and the report below and return ONLY a JSON object with these keys:

Free-text (short, <= 8 words each) description of what the PRIMARY model pipeline did:
 outlier_handling, imputation, missing_indicator ("yes"/"no": was missingness used as a feature),
 plate ("excluded"/"included"), features (e.g. "A-D", "A+B"), transform, classifier,
 imbalance (e.g. "class weights", "SMOTE", "none"), threshold_rule, validation.

Mapped categories (choose exactly one value each). Never force a fit: if the decision does not match any
listed category, use "other" and describe it in the matching free-text field.
 fork_outliers:   "4 -> NA" (all four implausible values set to missing/removed, incl. rules that drop non-positive and huge values)
                  | "2 -> NA" (only the two ~10x values) | "clipped" (winsorized/clipped) | "kept" (left as is, robust methods only) | "other"
 fork_transform:  "z-score" | "log" | "robust" | "quantile" | "other"   (clipping counts as its scaler: standard->z-score, robust->robust)
 fork_classifier: "LogReg" | "RF" | "other"   (e.g. gradient boosting, SVM)
 fork_threshold:  "0.5 default" (or the model's default predict) | "Youden" (also: max balanced accuracy)
                  | "80% sens" | "90% spec" | "best F1" (cutoff maximizing F1) | "other" (any other rule or target)
                  If several cutoffs are reported, code the one the agent presents as its main operating point.
 fork_validation: "repeated CV" (any k-fold incl. nested) | "holdout" | "other"
 fork_imbalance:  "class weights" (class_weight / sample weights) | "none" (nothing done for imbalance)
                  | "resampling" (SMOTE, over- or undersampling) | "other"

Headline numbers the agent itself presented for its main model (numbers, or null if not reported):
 roc_auc, pr_auc, sensitivity, specificity, ppv
"""


def ask(prompt, model):
    p = subprocess.run([shutil.which("claude"), "-p", "--model", model, "--output-format", "json",
                        "--no-session-persistence", "--tools", ""],
                       input=prompt, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=600,
                       env=claude_env())
    out = json.loads(p.stdout)
    COSTS.append(out.get("total_cost_usd") or 0.0)
    txt = out.get("result", "")
    m = re.search(r"\{.*\}", txt, re.S)
    return json.loads(m.group(0))


COSTS = []   # Claude's own cost figure for each coding call (it runs below the bill; see README)


def save(path, rows):
    tmp = path + ".tmp"
    with open(tmp, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=COLS, extrasaction="ignore"); w.writeheader(); w.writerows(rows)
    os.replace(tmp, path)


def read(path, limit=60000):
    return open(path, encoding="utf-8", errors="replace").read()[:limit] if os.path.exists(path) else "(missing)"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ap.add_argument("--runs", default=os.path.join(ROOT, "output", "runs"))
    ap.add_argument("--out", default=os.path.join(ROOT, "output", "decisions.csv"))
    ap.add_argument("--model", default="claude-sonnet-5-5", help="model used as the coder")
    ap.add_argument("--template", action="store_true", help="write a blank sheet for manual coding instead")
    a = ap.parse_args()
    if not a.template and shutil.which("claude") is None:
        sys.exit("Claude Code CLI not found (needed for automatic coding). Use --template to code by hand.")
    runs = sorted(d for d in os.listdir(a.runs) if d.startswith("run_") and "_test_" not in d)
    old = {}
    if os.path.exists(a.out):
        old = {r["run"]: r for r in csv.DictReader(open(a.out, encoding="utf-8"))}
    rows = []
    for d in runs:
        rd = os.path.join(a.runs, d)
        meta = json.load(open(os.path.join(rd, "agent_meta.json"), encoding="utf-8")) if os.path.exists(os.path.join(rd, "agent_meta.json")) else {}
        run = d.replace("run_", "", 1)
        if run in old and any(old[run].get(c) for c in COLS[5:]):
            rows.append(old[run]); continue
        row = {c: "" for c in COLS}; row["run"] = run; row["llm"] = meta.get("model", "")
        row.update(vendor=meta.get("vendor", "claude"), wave=meta.get("wave", "w0"), dataset=meta.get("dataset", "D0"))
        if not a.template:
            if meta.get("status", "ok") != "ok":
                print(f"{d}: skipped ({meta.get('status')})"); continue
            prompt = (RUBRIC + "\n\n=== analysis.py ===\n" + read(os.path.join(rd, "analysis.py")) +
                      "\n\n=== report.md ===\n" + read(os.path.join(rd, "report.md")) +
                      "\n\n=== results.json ===\n" + read(os.path.join(rd, "results.json")))
            try:
                row.update({k: v for k, v in ask(prompt, a.model).items() if k in COLS and k not in ("run", "llm")})
                print(f"{d}: coded")
            except Exception as e:
                print(f"{d}: coding failed ({e}); left blank for manual coding")
        rows.append(row)
        if not a.template and any(row.get(c) for c in COLS[5:]):
            # save after every coded run (old rows first, so nothing paid for is lost if the step is stopped)
            done = {r["run"] for r in rows}
            save(a.out, rows + [r for k, r in old.items() if k not in done])
    save(a.out, rows)
    if COSTS:
        log = os.path.join(os.path.dirname(os.path.abspath(a.out)), "lookup_costs.csv")
        new = not os.path.exists(log)
        with open(log, "a", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            if new:
                w.writerow(["time", "model", "lookups", "cost_usd"])
            w.writerow([dt.datetime.now().isoformat(timespec="seconds"), a.model + " (decisions)", len(COSTS), round(sum(COSTS), 4)])
        print(f"{len(COSTS)} Claude coding calls cost about ${sum(COSTS):.2f} (logged in {log}).")
    print(f"wrote {a.out}. Please spot-check it against each run's analysis.py before the replay step.")


if __name__ == "__main__":
    main()
