"""Find each new agent's headline numbers: which entry of its results.json is the sensitivity, ROC AUC, ...
that the agent itself presents as its main result. (For the original 20 agents this was done by hand:
original_headline_keys.csv.)

Every agent names its results differently (cv_sensitivity, recall_at_0.5, logreg_sens, ...), so a separate,
tool-less Claude call reads report.md + results.json and names the KEYS (not the numbers). Because it returns
key names, every choice can be checked against results.json. It costs a few cents per run.
Please open the CSV afterwards and check it; rows you edit are kept when you rerun this script.

Usage (from the agent_pilot_v2 folder):
  python code/extract_headline_keys.py                       # Claude fills the rows that are missing
  python code/extract_headline_keys.py --template            # blank rows only, fill them in by hand
Output: output/headline_keys.csv  (columns: run, roc_auc, pr_auc, sensitivity, specificity, ppv, note)
"""
import argparse, csv, datetime as dt, json, os, re, shutil, subprocess, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pilot_common import ROOT, METRICS, lookup, claude_env

PROMPT = """Below are the final report (report.md) and the results file (results.json) of one data-analysis run
that built a classifier for diseased vs normal cells. Identify the headline numbers the report presents as
its MAIN result: the primary model, and its main operating point (if several cutoffs are reported, the one the
report presents as the main one).
Return ONLY a JSON object with keys roc_auc, pr_auc, sensitivity, specificity, ppv, note.
For each metric give the EXACT key from results.json that holds that headline number (precision = ppv,
recall = sensitivity, average precision = pr_auc), or null if results.json has no entry for it.
If the number sits inside a nested object, give the path with dots, e.g. "metrics.test.sensitivity".
note: at most 15 words on the operating point (e.g. "LogReg, Youden cutoff from nested CV").
"""


def ask(prompt, model):
    p = subprocess.run([shutil.which("claude"), "-p", "--model", model, "--output-format", "json",
                        "--no-session-persistence", "--tools", ""],
                       input=prompt, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=600,
                       env=claude_env())
    out = json.loads(p.stdout)
    COSTS.append(out.get("total_cost_usd") or 0.0)
    txt = out.get("result", "")
    return json.loads(re.search(r"\{.*\}", txt, re.S).group(0))


COSTS = []   # Claude's own cost figure for each lookup, so the bill can be reconciled


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs-dir", default=os.path.join(ROOT, "output", "runs"))
    ap.add_argument("--out", default=os.path.join(ROOT, "output", "headline_keys.csv"))
    ap.add_argument("--model", default="claude-sonnet-5-5", help="model used for this small lookup")
    ap.add_argument("--template", action="store_true")
    ap.add_argument("--redo", action="store_true", help="ask again for rows that are already filled")
    a = ap.parse_args()
    cols = ["run"] + METRICS + ["note"]
    old = {}
    if os.path.exists(a.out):
        old = {r["run"]: r for r in csv.DictReader(open(a.out, encoding="utf-8"))}
    if not a.template and shutil.which("claude") is None:
        sys.exit("Claude Code CLI not found. Use --template and fill the keys by hand.")
    rows = []
    for d in sorted(os.listdir(a.runs_dir)):
        rd = os.path.join(a.runs_dir, d)
        if not d.startswith("run_") or "_test_" in d or not os.path.exists(os.path.join(rd, "results.json")):
            continue
        run = d[4:]
        if run in old and not a.redo and any(old[run].get(m) for m in METRICS):
            rows.append(old[run]); continue
        row = {c: "" for c in cols}; row["run"] = run
        if not a.template:
            res = json.load(open(os.path.join(rd, "results.json"), encoding="utf-8"))
            rep = open(os.path.join(rd, "report.md"), encoding="utf-8", errors="replace").read()[:40000] if os.path.exists(os.path.join(rd, "report.md")) else "(missing)"
            try:
                ans = ask(PROMPT + "\n=== report.md ===\n" + rep + "\n\n=== results.json ===\n" + json.dumps(res, indent=1), a.model)
                for m in METRICS:
                    k = ans.get(m)
                    if k and lookup(res, k) is not None:
                        row[m] = k
                    elif k:
                        row["note"] += f" [{m}: '{k}' not in results.json]"
                row["note"] = (str(ans.get("note") or "") + row["note"]).strip()
                print(f"{run}: " + ", ".join(f"{m}={row[m]}" for m in METRICS))
            except Exception as e:
                row["note"] = f"lookup failed ({e}); fill in by hand"
                print(f"{run}: lookup failed ({e})")
        rows.append(row)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore"); w.writeheader(); w.writerows(rows)
    if COSTS:
        log = os.path.join(os.path.dirname(os.path.abspath(a.out)), "lookup_costs.csv")
        new = not os.path.exists(log)
        with open(log, "a", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            if new:
                w.writerow(["time", "model", "lookups", "cost_usd"])
            w.writerow([dt.datetime.now().isoformat(timespec="seconds"), a.model, len(COSTS), round(sum(COSTS), 4)])
        print(f"{len(COSTS)} Claude lookups cost about ${sum(COSTS):.2f} (Anthropic account; logged in {log}).")
    print(f"Wrote {a.out}. Please check each row against the run's report.md before the analysis step.")


if __name__ == "__main__":
    main()
