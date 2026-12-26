#!/usr/bin/env python3
"""Checklist for a batch of agent runs before spending on the rest (no AI calls).

    python code\\check_batch.py                 # wave w1, all runs so far (e.g. after `agents --reps 1`)
    python code\\check_batch.py --wave w2

Per vendor: runs and outcomes, the three files, valid results.json, model versions reported, data modified,
time and cost (mean / max) with a projection for 50 runs; then headline numbers (output/headline_keys.csv) and
integrity flags (output/integrity.csv) if `python code\\run_study.py post` has made them.
Writes output/check_<wave>.md as well.
"""
import argparse, csv, json, os, statistics as st, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pilot_common import ROOT, METRICS, headline_filled

ORDER = ["claude", "openai", "google", "deepseek", "mistral",
         "claude_light", "openai_light", "google_light", "deepseek_light", "mistral_light"]


def read_csv(p):
    if not os.path.exists(p):
        return None
    with open(p, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wave", default="w1")
    ap.add_argument("--runs", default=os.path.join(ROOT, "output", "runs"))
    ap.add_argument("--keys", default=os.path.join(ROOT, "output", "headline_keys.csv"))
    ap.add_argument("--integrity", default=os.path.join(ROOT, "output", "integrity.csv"))
    ap.add_argument("--out", default=None, help="default: output/check_<wave>.md")
    ap.add_argument("--per-vendor", type=int, default=50, help="runs per vendor in the full wave (for the projection)")
    a = ap.parse_args()
    metas = []
    for d in sorted(os.listdir(a.runs)):
        p = os.path.join(a.runs, d, "agent_meta.json")
        if d.startswith("run_") and os.path.exists(p):
            m = json.load(open(p, encoding="utf-8"))
            if m.get("wave") == a.wave:
                m["_dir"] = os.path.join(a.runs, d)
                metas.append(m)
    if not metas:
        sys.exit(f"No runs of wave {a.wave} in {a.runs}")
    attempts = read_csv(os.path.join(a.runs, "attempts.csv")) or []
    keys = {r["run"]: r for r in (read_csv(a.keys) or [])}
    integ = {r["run"]: r for r in (read_csv(a.integrity) or [])}
    vendors = [v for v in ORDER if any(m["vendor"] == v for m in metas)] + \
              sorted({m["vendor"] for m in metas} - set(ORDER))
    L = [f"# Check of wave {a.wave}: {len(metas)} runs\n"]
    L.append("| vendor | runs | ok | agent fail | service err | 3 files + valid JSON | models reported | "
             "data modified | min mean / max | $ mean / max | $ for 50 | retried attempts |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
    problems = []
    for v in vendors:
        ms = [m for m in metas if m["vendor"] == v]
        ok = [m for m in ms if m.get("outcome") == "ok"]
        fail = [m for m in ms if m.get("outcome") == "agent_failure"]
        infra = [m for m in ms if m.get("outcome") == "infra_error"]
        files_ok = 0
        for m in ms:
            d = m["_dir"]
            good = all(os.path.exists(os.path.join(d, f)) for f in ("analysis.py", "report.md", "results.json"))
            if good:
                try:
                    json.load(open(os.path.join(d, "results.json"), encoding="utf-8"))
                except Exception:
                    good = False
            files_ok += good
        models = sorted({x for m in ms for x in (m.get("models_seen") or m.get("model_reported") or "").split(";") if x})
        mism = [m["run"] for m in ms if m.get("model_mismatch")]
        dmod = [m["run"] for m in ms if m.get("data_modified")]
        mins = [m["duration_s"] / 60 for m in ms if isinstance(m.get("duration_s"), (int, float))]
        cost = [m["cost_usd"] for m in ms if isinstance(m.get("cost_usd"), (int, float))]
        n_att = sum(1 for r in attempts if r.get("vendor") == v and r.get("wave") == a.wave) - len(ms)
        f = lambda xs: f"{st.mean(xs):.1f} / {max(xs):.1f}" if xs else "-"
        g = lambda xs: f"{st.mean(xs):.2f} / {max(xs):.2f}" if xs else "-"
        proj = f"{st.mean(cost) * a.per_vendor:.0f}" if cost else "-"
        L.append(f"| {v} | {len(ms)} | {len(ok)} | {len(fail)} | {len(infra)} | {files_ok}/{len(ms)} | "
                 f"{', '.join(models) or '-'} | {len(dmod)} | {f(mins)} | {g(cost)} | {proj} | {max(n_att, 0)} |")
        tv = sorted({str(m.get("tool_version")) for m in ms})
        if len(tv) > 1:
            problems.append(f"{v}: tool version changed during the wave: {tv}")
        if mism:
            problems.append(f"{v}: model differs from the pinned one in {mism}")
        if len(models) > 1:
            problems.append(f"{v}: more than one model reported: {models} (a helper model in the tool can explain this; "
                            "check that the main one did the analysis)")
        if dmod:
            problems.append(f"{v}: cells.csv modified in {dmod}")
        if fail:
            problems.append(f"{v}: agent failures {[(m['run'], m.get('status')) for m in fail]}")
        if infra:
            problems.append(f"{v}: still a service/setup error in {[(m['run'], m.get('outcome_reason')) for m in infra]}")
        slow = [m["run"] for m in ms if isinstance(m.get("duration_s"), (int, float)) and m["duration_s"] > 75 * 60]
        if slow:
            problems.append(f"{v}: close to the 90-minute limit: {slow}")
    tot = sum(m["cost_usd"] for m in metas if isinstance(m.get("cost_usd"), (int, float)))
    L.append(f"\nCost of these runs: about ${tot:.2f} (our figures; compare with the vendors' billing pages).")
    if keys:
        L.append("\n## Headline numbers (from output/headline_keys.csv; spot-check a few against report.md)\n")
        L.append("Values are looked up in each run's results.json under the key named in headline_keys.csv. "
                 "* = not reported by the agent but derived exactly from its own numbers; - = not reported.\n")
        L.append("| run | ROC AUC | PR AUC | sensitivity | specificity | precision | how the agent got them |")
        L.append("|---|---|---|---|---|---|---|")
        for m in sorted(metas, key=lambda m: m["run"]):
            k = keys.get(m["run"])
            if not k:
                if m.get("outcome") == "ok":
                    problems.append(f"{m['run']}: no headline numbers extracted yet")
                continue
            try:
                res = json.load(open(os.path.join(m["_dir"], "results.json"), encoding="utf-8"))
            except Exception:
                problems.append(f"{m['run']}: results.json missing or not valid JSON")
                continue
            kk = {x: (k.get(x) or "").strip() for x in METRICS}
            h, notes = headline_filled(res, kk, m.get("dataset"))
            cells = []
            for x in METRICS:
                if h[x] is None:
                    cells.append("-")
                    if kk[x]:
                        problems.append(f"{m['run']}: key '{kk[x]}' for {x} not found in results.json (or not a number)")
                else:
                    cells.append(f"{h[x]:.3f}" + ("*" if x in notes else ""))
                    if not 0 <= h[x] <= 1:
                        problems.append(f"{m['run']}: {x} = {h[x]} is outside 0-1")
            L.append(f"| {m['run']} | " + " | ".join(cells) + f" | {k.get('note', '')} |")
    else:
        L.append("\n(No output/headline_keys.csv yet: run `python code\\run_study.py post --no-rerun` for headline numbers and integrity checks.)")
    if integ:
        flagged = [(r, integ[r]["flag"]) for r in sorted(integ) if r in {m["run"] for m in metas} and integ[r].get("flag") not in ("ok", "")]
        L.append(f"\n## Integrity flags: {len(flagged)} of {len(metas)} runs flagged\n")
        for r, fl in flagged:
            L.append(f"- {r}: {fl}")
    L.append("\n## To look at\n")
    L += [f"- {p}" for p in problems] or ["- nothing obvious"]
    text = "\n".join(L)
    print(text)
    out = a.out or os.path.join(ROOT, "output", f"check_{a.wave}.md")
    with open(out, "w", encoding="utf-8") as fh:
        fh.write(text + "\n")
    print(f"\n(saved to {out})")


if __name__ == "__main__":
    main()
