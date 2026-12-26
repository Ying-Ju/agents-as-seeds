"""One entry point for the whole study, in stages. Run from the agent_study folder.

  python code/run_study.py setup                       check Python, datasets and which agent tools are installed (free)
  python code/run_study.py test --vendors openai       ONE agent run for a vendor, to check sign-in and flags
  python code/run_study.py agents --vendors claude openai google deepseek mistral
                                                       wave 1: 5 datasets x 10 runs per vendor (asks before starting)
  python code/run_study.py post                        after the agents: find headline numbers, code decisions,
                                                       seed reruns of the new D0 agents, integrity checks, analysis
  python code/run_study.py analyze                     redo the analysis only (e.g. after fixing headline_keys.csv)
  python code/run_study.py later --vendors claude openai google deepseek mistral
                                                       the later time point: wave w2, D0 x 10 runs per vendor, then post

Every stage can be stopped with Ctrl+C and started again; finished work is kept and skipped.
You can run 'agents' one vendor at a time, in any order, on different days.
"""
import argparse, os, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from pilot_common import ROOT, DATA_SEEDS, PACKAGES, sha256, write_environment
import env_guard
if __name__ == "__main__":
    env_guard.check()   # stop unless Python and the packages have the recorded versions


def run(title, args, allow_fail=False):
    print(f"\n=== {title}", flush=True)
    p = subprocess.Popen([sys.executable, os.path.join(HERE, args[0])] + args[1:], cwd=ROOT)
    while True:                                   # Ctrl+C reaches the child too; let it clean up (close the agent tools)
        try:
            while p.poll() is None:               # short waits: an endless wait cannot be interrupted on Windows
                try:
                    p.wait(timeout=0.5)
                except subprocess.TimeoutExpired:
                    pass
            rc = p.returncode
            break
        except KeyboardInterrupt:
            print("\n(Ctrl+C: waiting for the step to close its programs; press Ctrl+C again to force)", flush=True)
            try:
                t_end = time.time() + 120
                while p.poll() is None and time.time() < t_end:
                    try:
                        p.wait(timeout=0.5)
                    except subprocess.TimeoutExpired:
                        pass
                if p.poll() is None:
                    raise subprocess.TimeoutExpired(args, 120)
                rc = p.returncode
                break
            except (KeyboardInterrupt, subprocess.TimeoutExpired):
                p.kill(); rc = 130; break
    if rc == 130 or rc == -2 or rc == 0xC000013A:
        sys.exit(f"Stopped by you (Ctrl+C) at: {title}. Run the same command again to continue; finished runs are kept.")
    class R: returncode = rc
    r = R
    if r.returncode and not allow_fail:
        sys.exit(f"Stopped at: {title} (exit {r.returncode}). Fix the message above, then run the same command again.")
    return r.returncode


def setup(a):
    print("=== Python environment")
    import importlib.util
    missing = [p for p in PACKAGES if importlib.util.find_spec(p) is None]
    if missing:
        sys.exit(f"Missing packages: {missing}. Activate the venv and run: pip install -r requirements.txt")
    info = write_environment(os.path.join(ROOT, "output"))
    print(f"   {info['os']}; Python {info['python']}; numpy {info['numpy']}, scikit-learn {info['sklearn']}")
    print("\n=== datasets")
    os.makedirs(os.path.join(ROOT, "output"), exist_ok=True)
    for d, seed in DATA_SEEDS.items():
        p = os.path.join(ROOT, "data", f"cells_{d}.csv")
        tmp = os.path.join(ROOT, "output", f"_check_{d}.csv")
        subprocess.run([sys.executable, os.path.join(HERE, "simulate_data.py"), tmp, "--seed", str(seed)], capture_output=True, cwd=ROOT)
        if not os.path.exists(p):
            os.replace(tmp, p); print(f"   {d}: created"); continue
        same = os.path.exists(tmp) and sha256(tmp) == sha256(p)
        print(f"   {d} (data seed {seed}): " + ("identical when regenerated" if same else "regenerated file differs (other numpy?); the shipped file is used"))
        if os.path.exists(tmp):
            os.remove(tmp)
    if "dropbox" in ROOT.lower() or "onedrive" in ROOT.lower():
        print(f"\n!!! WARNING: this folder is inside Dropbox/OneDrive ({ROOT}).\n"
              "    Syncing thousands of output files slows the runs down, and the .env file with your API keys would be uploaded.\n"
              "    Please move this folder outside Dropbox/OneDrive and run it from there.\n")
    run("agent tools", ["run_agents.py", "--check", "--vendors", *a.vendors])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["setup", "test", "agents", "post", "analyze", "later"])
    ap.add_argument("--vendors", nargs="+", default=["claude", "openai", "google", "deepseek", "mistral"])
    ap.add_argument("--datasets", nargs="+", default=None)
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--wave", default=None)
    ap.add_argument("--seeds", type=int, default=None, help="new seeds per agent for seed reruns")
    ap.add_argument("--parallel", type=int, default=None)
    ap.add_argument("--yes", action="store_true")
    ap.add_argument("--no-rerun", action="store_true", help="post: skip rerunning every analysis.py in the integrity check")
    a = ap.parse_args()
    par = ["--parallel", str(a.parallel)] if a.parallel else []
    yes = ["--yes"] if a.yes else []

    if a.stage == "setup":
        setup(a)
    elif a.stage == "test":
        run("one test run per vendor (calls the AI)", ["run_agents.py", "--test", "--vendors", *a.vendors] + yes)
    elif a.stage in ("agents", "later"):
        wave = a.wave or ("w1" if a.stage == "agents" else "w2")
        ds = a.datasets or (["D0", "D1", "D2", "D3", "D4"] if a.stage == "agents" else ["D0"])
        run(f"agent runs, wave {wave} (calls the AI)", ["run_agents.py", "--vendors", *a.vendors, "--wave", wave,
                                                         "--datasets", *ds, "--reps", str(a.reps)] + par + yes)
        if a.stage == "later":
            a.stage = "post"
    if a.stage == "post":
        run("headline numbers of each new run (small Claude calls)", ["extract_headline_keys.py"], allow_fail=True)
        run("decision coding (small Claude calls; please spot-check)", ["code_decisions.py"], allow_fail=True)
        run("seed reruns of the new wave-1 D0 agents (no AI)", ["seed_rerun.py", "--runs-dir", os.path.join(ROOT, "output", "runs"),
            "--keys", os.path.join(ROOT, "output", "headline_keys.csv"), "--select", "_w1_D0_", "--seeds", str(a.seeds or 5),
            "--out", os.path.join(ROOT, "output", "seed_runs_new.csv")] + par, allow_fail=True)
        run("integrity checks: did each agent really read and analyse the data? (no AI)",
            ["integrity_check.py"] + (["--rerun"] if not a.no_rerun else []) + par, allow_fail=True)
    if a.stage in ("post", "analyze"):
        run("analysis", ["analyze_study.py"])
        print("\nOpen output/analysis/summary.md and the PNGs next to it.")


if __name__ == "__main__":
    main()
