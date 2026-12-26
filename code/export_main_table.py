"""Write results/main_runs.csv: one row for each of the 250 main runs, with the numbers the agent reported.

  python code/export_main_table.py "<folder that holds runs/ and headline_keys.csv>"

No AI is called and nothing in the source folder is changed.
"""
import json, os, sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from pilot_common import METRICS, read_keys
from analyze_study import headline_filled

VENDORS = ["claude", "openai", "google", "deepseek", "mistral"]
src = sys.argv[1]
keys = read_keys(os.path.join(src, "headline_keys.csv"))
rows = []
for d in sorted(os.listdir(os.path.join(src, "runs"))):
    meta_path = os.path.join(src, "runs", d, "agent_meta.json")
    if not d.startswith("run_") or "_test_" in d or not os.path.exists(meta_path):
        continue
    meta = json.load(open(meta_path, encoding="utf-8"))
    if meta.get("vendor") not in VENDORS or meta.get("wave") != "w1":
        continue
    run, values, notes = d[4:], {m: None for m in METRICS}, {}
    if meta.get("status") == "ok" and run in keys:
        results = json.load(open(os.path.join(src, "runs", d, "results.json"), encoding="utf-8"))
        values, notes = headline_filled(results, keys[run], meta.get("dataset"))
    rows.append(dict(run=run, vendor=meta["vendor"], dataset=meta.get("dataset"), status=meta.get("status"),
                     **values, derived="; ".join(notes)))
t = pd.DataFrame(rows)
for m in METRICS:
    t[m] = pd.to_numeric(t[m], errors="coerce")
out = os.path.join(HERE, "..", "results", "main_runs.csv")
os.makedirs(os.path.dirname(out), exist_ok=True)
t.to_csv(out, index=False)
print(f"{len(t)} runs written (expected 250)")
print(t.groupby("vendor").size().to_string())
print("Means:\n" + t[METRICS].mean().round(3).to_string())
print("Expected means: sensitivity 0.641, specificity 0.850, ppv 0.364, roc_auc 0.841")
