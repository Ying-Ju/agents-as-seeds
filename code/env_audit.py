"""Which Python did each agent run use? Reads only the saved transcripts; runs nothing, calls no AI.

  python code/env_audit.py --runs output_s80/runs --out output_s80/env_audit.csv

Added Dec 26 after the light wave, where Codex shells that loaded the PowerShell profile got Anaconda's
python (scikit-learn 1.2.2) instead of the study venv (1.9.1).

Evidence used, per shell command the agent ran:
  Anaconda: a path under anaconda3\\Lib\\site-packages, or scikit-learn 1.2.2 printed
  venv:     a path under venvs\\study\\Lib\\site-packages, scikit-learn 1.9.1 printed, the 1.9 deprecation
            warning, or "No module named 'tabulate'" (the venv has no tabulate, Anaconda does)
For Codex runs the shell type of each command is known too. In the light wave every command whose output
showed which python it used followed one rule without exception: PowerShell that loaded the profile ->
Anaconda; PowerShell -NoProfile or cmd.exe -> venv. So a run is classified by the shell of the last
successful `python ... analysis.py` command (that one wrote results.json), and the column `basis` says whether
there was direct evidence in that command, elsewhere in the run, or only the shell rule.
A script that calls DataFrame.to_markdown and still finished must have had tabulate, i.e. Anaconda.
"""
import argparse, csv, glob, json, os, re, sys

ANA = re.compile(r"anaconda3\\+Lib\\+site-packages|(?:sklearn|scikit-learn)[^\n0-9]{0,20}1\.2\.2", re.I)
VEN = re.compile(r"venvs\\+study\\+Lib\\+site-packages|(?:sklearn|scikit-learn)[^\n0-9]{0,20}1\.9\.1|"
                 r"deprecated in 1\.9|No module named .?tabulate", re.I)


def shell_of(cmd):
    head = cmd[:120]
    if re.search(r"venvs\\+study\\+Scripts\\+python", cmd):
        return "venv-by-path"
    if "cmd.exe" in head:
        return "cmd"
    if "powershell" in head.lower() or "pwsh" in head.lower():
        return "ps-noprofile" if "-NoProfile" in head else "ps-profile"
    return "other"


RULE = {"ps-profile": "anaconda", "ps-noprofile": "venv", "cmd": "venv", "venv-by-path": "venv"}


def codex_calls(path):
    for line in open(path, encoding="utf-8", errors="replace"):
        try:
            j = json.loads(line)
        except ValueError:
            continue
        it = j.get("item") or {}
        if j.get("type") == "item.completed" and it.get("type") == "command_execution":
            yield it.get("command", ""), it.get("aggregated_output") or "", it.get("exit_code")


def generic_text(path):
    return open(path, encoding="utf-8", errors="replace").read()


def audit_run(d):
    run = os.path.basename(d)[4:]
    tr = os.path.join(d, "transcript.jsonl")
    row = dict(run=run, environment="unknown", basis="", final_shell="", anaconda_evidence=0, venv_evidence=0)
    if not os.path.exists(tr):
        row["basis"] = "no transcript"
        return row
    calls = list(codex_calls(tr))
    script = os.path.join(d, "analysis.py")
    needs_tab = os.path.exists(script) and re.search(r"to_markdown|import tabulate|from tabulate",
                                                     open(script, encoding="utf-8", errors="replace").read())
    if calls:                                         # Codex
        final = None
        for cmd, out, rc in calls:
            a, v = bool(ANA.search(out)), bool(VEN.search(out))
            row["anaconda_evidence"] += a; row["venv_evidence"] += v
            if "analysis.py" in cmd and "python" in cmd and rc == 0:
                final = (shell_of(cmd), a, v)
        if final is None:
            row["basis"] = "no successful python analysis.py command found"
            return row
        sh, a, v = final
        row["final_shell"] = sh
        if a or v:
            row["environment"], row["basis"] = ("anaconda" if a else "venv"), "printed by the final command"
        elif sh in RULE:
            row["environment"] = RULE[sh]
            other = row["anaconda_evidence"] if RULE[sh] == "anaconda" else row["venv_evidence"]
            row["basis"] = "shell rule + evidence in other commands of the run" if other else "shell rule only"
        if needs_tab and rc_ok(calls):
            row["environment"], row["basis"] = "anaconda", "script needs tabulate and finished"
    else:                                             # other tools: evidence only
        t = generic_text(tr)
        row["anaconda_evidence"], row["venv_evidence"] = len(ANA.findall(t)), len(VEN.findall(t))
        if row["anaconda_evidence"] and not row["venv_evidence"]:
            row["environment"], row["basis"] = "anaconda", "evidence in transcript"
        elif row["venv_evidence"] and not row["anaconda_evidence"]:
            row["environment"], row["basis"] = "venv", "evidence in transcript"
        elif row["venv_evidence"]:
            row["environment"], row["basis"] = "mixed", "both kinds of evidence; check by hand"
        else:
            row["basis"] = "no evidence either way"
    return row


def rc_ok(calls):
    return any("analysis.py" in c and "python" in c and rc == 0 for c, _, rc in calls)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", required=True, help="folder with run_<id> subfolders")
    ap.add_argument("--select", default="", help="only runs whose id contains this text")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows = [audit_run(d) for d in sorted(glob.glob(os.path.join(a.runs, "run_*")))
            if os.path.isdir(d) and a.select in os.path.basename(d)]
    if not rows:
        sys.exit(f"No run folders in {a.runs}")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    groups = {}
    for r in rows:
        key = (r["run"].split("_")[0] + ("_light" if "_light" in r["run"] else ""), r["environment"])
        groups[key] = groups.get(key, 0) + 1
    for (v, e), n in sorted(groups.items()):
        print(f"  {v:16s} {e:9s} {n}")
    bad = [r["run"] for r in rows if r["environment"] == "anaconda"]
    print(f"{len(bad)} run(s) used Anaconda" + (": " + " ".join(bad) if bad else "") + f". Details: {a.out}")


if __name__ == "__main__":
    main()
