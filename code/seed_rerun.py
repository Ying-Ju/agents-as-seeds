"""Seed vs agent. No AI calls; this only reruns code the agents already wrote.

Each saved analysis.py is rerun unchanged on the same cells.csv, many times. The only thing that changes
between reruns is the random seed: a seed shim (code/seedshim/sitecustomize.py) replaces every integer seed
the script uses (random_state=0, default_rng(42), ...) by a new one derived from the seed offset.
Offset 0 is the script exactly as the agent wrote it, so it should reproduce the agent's own results.json.

Usage (from the agent_pilot_v2 folder):
  python code/seed_rerun.py                          # 20 original agents x offsets 0..10
  python code/seed_rerun.py --seeds 5 --runs 01 11   # quick test: 2 agents x offsets 0..5
  python code/seed_rerun.py --runs-dir output/runs --keys output/headline_keys.csv \
      --select "_w1_D0_" --seeds 5 --out output/seed_runs_new.csv
                                                     # the new agents (here: wave 1, dataset D0, all vendors)
Each run uses the dataset its agent analysed (from agent_meta.json); --data is the fallback.

Output: output/seed_runs.csv, one row per (agent, seed offset) with the agent's headline metrics,
plus output/seed_runs_raw/ (each rerun's results.json and log) and output/environment_seed_runs.json.
The script can be stopped and restarted: finished (agent, offset) pairs are skipped.
"""
import argparse, csv, glob, json, os, shutil, subprocess, sys, tempfile, time
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pilot_common import ROOT, HERE, METRICS, headline, read_keys, write_environment, sha256, clean_env

SHIM = os.path.join(HERE, "seedshim")
FIELDS = ["run", "vendor", "agent_model", "seed_offset", "status", "seconds", "remapped_seeds", "matches_original", "path_rewritten"] + METRICS + ["results_json"]


def run_one(run, offset, script, data, work_root, raw_root, keys, original, timeout_min):
    wd = os.path.join(work_root, f"run_{run}", f"seed_{offset:03d}")
    shutil.rmtree(wd, ignore_errors=True); os.makedirs(wd)
    code = open(script, encoding="utf-8", errors="replace").read()
    # Agents sometimes hard-code the folder they worked in. Point such paths at this rerun's folder
    # (only the path text changes; the analysis itself is untouched).
    old_wd = ""
    mp = os.path.join(os.path.dirname(script), "agent_meta.json")
    if os.path.exists(mp):
        try:
            old_wd = json.load(open(mp, encoding="utf-8")).get("workdir") or ""
        except ValueError:
            pass
    rewritten = False
    if old_wd:
        for variant in {old_wd, old_wd.replace("\\", "/"), old_wd.replace("\\", "\\\\")}:
            if variant and variant in code:
                code = code.replace(variant, wd.replace("\\", "/")); rewritten = True
    with open(os.path.join(wd, "analysis.py"), "w", encoding="utf-8") as fh:
        fh.write(code)
    shutil.copy(data, os.path.join(wd, "cells.csv"))
    env = clean_env(dict(os.environ))
    env["PYTHONPATH"] = SHIM + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env["PILOT_SEED_OFFSET"] = str(offset)
    env["MPLBACKEND"] = "Agg"; env["PYTHONIOENCODING"] = "utf-8"
    t0 = time.time(); status = "ok"
    try:
        p = subprocess.run([sys.executable, "analysis.py"], cwd=wd, env=env, capture_output=True, text=True,
                           encoding="utf-8", errors="replace", timeout=timeout_min * 60)
        log = p.stdout + "\n--- stderr ---\n" + p.stderr
        if p.returncode:
            status = f"exit {p.returncode}"
    except subprocess.TimeoutExpired:
        log, status = "timeout", "timeout"
    secs = round(time.time() - t0)
    res = {}
    rj = os.path.join(wd, "results.json")
    if os.path.exists(rj):
        try:
            res = json.load(open(rj, encoding="utf-8"))
        except ValueError:
            status = "bad results.json"
    elif status == "ok":
        status = "no results.json"
    hits = 0
    for f in glob.glob(os.path.join(wd, "_seed_hits_*.json")):
        try:
            hits += json.load(open(f))["remapped_seeds"]
        except Exception:
            pass
    dest = os.path.join(raw_root, f"run_{run}", f"seed_{offset:03d}")
    os.makedirs(dest, exist_ok=True)
    with open(os.path.join(dest, "log.txt"), "w", encoding="utf-8") as fh:
        fh.write(log[-20000:])
    if res:
        json.dump(res, open(os.path.join(dest, "results.json"), "w"), indent=1)
    shutil.rmtree(wd, ignore_errors=True)
    h = headline(res, keys)
    match = ""
    if offset == 0 and res and original:
        o = headline(original, keys)
        match = all(o[m] is None or (h[m] is not None and abs(o[m] - h[m]) < 0.0015) for m in METRICS)
    return dict(run=run, seed_offset=offset, status=status, path_rewritten=rewritten, seconds=secs, remapped_seeds=hits,
                matches_original=match, results_json=json.dumps(res), **h)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs-dir", default=os.path.join(ROOT, "original_runs"))
    ap.add_argument("--keys", default=os.path.join(ROOT, "original_headline_keys.csv"),
                    help="which results.json entry is each agent's headline sensitivity, AUC, ...")
    ap.add_argument("--data", default=os.path.join(ROOT, "data", "cells_D0.csv"),
                    help="the data the agents analysed (default: the original cells.csv)")
    ap.add_argument("--seeds", type=int, default=10, help="number of new seeds per agent (offsets 1..N; 0 is always run)")
    ap.add_argument("--runs", nargs="*", help="only these agents, e.g. 01 02 11")
    ap.add_argument("--select", default=None, help="only run ids matching this regular expression, e.g. _w1_D0_")
    ap.add_argument("--parallel", type=int, default=max(1, min(4, (os.cpu_count() or 2) - 1)))
    ap.add_argument("--timeout-min", type=int, default=60)
    ap.add_argument("--out", default=os.path.join(ROOT, "output", "seed_runs.csv"))
    ap.add_argument("--force-data", action="store_true",
                    help="use --data for every run instead of the dataset each agent analysed (fresh-draw check of the 80%% arm)")
    ap.add_argument("--work", default=None, help="scratch folder (default: system temp, outside Dropbox)")
    a = ap.parse_args()

    out_dir = os.path.dirname(os.path.abspath(a.out))
    raw_root = os.path.join(out_dir, os.path.splitext(os.path.basename(a.out))[0] + "_raw")
    info = write_environment(out_dir, "environment_" + os.path.splitext(os.path.basename(a.out))[0] + ".json")
    keys = read_keys(a.keys)
    runs = sorted(d[4:] for d in os.listdir(a.runs_dir) if d.startswith("run_") and os.path.exists(os.path.join(a.runs_dir, d, "analysis.py")))
    if a.runs:
        runs = [r for r in runs if r in a.runs]
    if a.select:
        import re
        runs = [r for r in runs if re.search(a.select, r)]
    runs = [r for r in runs if "_test_" not in r]
    missing = [r for r in runs if r not in keys or not any(keys[r].values())]
    if missing:
        print(f"Skipping {len(missing)} runs without headline keys in {a.keys}: {missing[:10]}")
        runs = [r for r in runs if r not in missing]
    def data_for(r):
        if a.force_data:
            return a.data
        mp = os.path.join(a.runs_dir, f"run_{r}", "agent_meta.json")
        try:
            ds = json.load(open(mp, encoding="utf-8")).get("dataset")
        except (OSError, ValueError):
            ds = None
        p = os.path.join(ROOT, "data", f"cells_{ds}.csv") if ds else None
        return p if p and os.path.exists(p) else a.data

    done = set()
    if os.path.exists(a.out):
        with open(a.out, encoding="utf-8") as fh:
            done = {(r["run"], int(r["seed_offset"])) for r in csv.DictReader(fh) if r["status"] == "ok"}
        rows_keep = [r for r in csv.DictReader(open(a.out, encoding="utf-8")) if r["status"] == "ok"]
    else:
        rows_keep = []
    jobs = []
    for offset in range(0, a.seeds + 1):           # all agents at offset 0 first, then offset 1, ...
        for r in runs:
            if (r, offset) not in done:
                jobs.append((r, offset))
    work = a.work or tempfile.mkdtemp(prefix="seed_rerun_")
    print(f"Python {info['python']}, numpy {info['numpy']}, scikit-learn {info['sklearn']}; data sha256 {sha256(a.data)[:12]}")
    print(f"{len(runs)} agents x offsets 0..{a.seeds}: {len(jobs)} reruns to do ({len(done)} already done), {a.parallel} at a time")

    with open(a.out, "w", newline="", encoding="utf-8") as fh:   # rewrite: keep finished rows, drop failed ones
        w = csv.DictWriter(fh, fieldnames=FIELDS); w.writeheader(); w.writerows(rows_keep); fh.flush()
        t_start = time.time(); n = 0
        with ThreadPoolExecutor(a.parallel) as ex:
            futs = []
            for r, off in jobs:
                rd = os.path.join(a.runs_dir, f"run_{r}")
                orig = json.load(open(os.path.join(rd, "results.json"), encoding="utf-8")) if os.path.exists(os.path.join(rd, "results.json")) else {}
                meta = json.load(open(os.path.join(rd, "agent_meta.json"), encoding="utf-8")) if os.path.exists(os.path.join(rd, "agent_meta.json")) else {}
                f = ex.submit(run_one, r, off, os.path.join(rd, "analysis.py"), data_for(r), work, raw_root, keys[r], orig, a.timeout_min)
                f.agent_model = meta.get("model_reported") or meta.get("model_resolved") or meta.get("model", "")
                f.vendor = meta.get("vendor", "claude")
                futs.append(f)
            for f in as_completed(futs):
                row = f.result(); row["agent_model"] = f.agent_model; row["vendor"] = f.vendor; n += 1
                w.writerow(row); fh.flush()
                eta = (time.time() - t_start) / n * (len(jobs) - n) / 60
                extra = f" matches original: {row['matches_original']}" if row["seed_offset"] == 0 else ""
                print(f"[{n}/{len(jobs)}] run {row['run']} seed {row['seed_offset']}: {row['status']} in {row['seconds']}s, "
                      f"sens={row['sensitivity']} auc={row['roc_auc']}, {row['remapped_seeds']} seeds remapped{extra}; ~{eta:.0f} min left", flush=True)
    shutil.rmtree(work, ignore_errors=True)
    print(f"Wrote {a.out}")


if __name__ == "__main__":
    main()
