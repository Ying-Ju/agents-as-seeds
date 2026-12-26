"""The "sensitivity at least 80%" arm. Kept apart from the main and light runs.

The only change from the light wave is ONE sentence added to the prompt:
    "Sensitivity should be at least 80%."
Same five light vendor entries in vendors.json (unchanged), same datasets, timeout, watchdog and parallel setting.
Run ids: <vendor>_s80_<dataset>_<rep>, e.g. claude_light_s80_D0_01. Everything goes to output_s80\\.

Run it from the main folder, after the smaller models have run with the original request:
  python code/run_s80.py check      environment + tools, prints the exact prompt (free)
  python code/run_s80.py test       one run per vendor on D0 (calls the AI, about $0.05)
  python code/run_s80.py agents     the 250 runs (calls the AI; asks before starting)
  python code/run_s80.py post       headline keys + decision coding (small Claude calls),
                                                                     seed reruns, integrity reruns, fresh-draw reruns (no AI)
  python code/run_s80.py compare    80% arm vs light wave (no AI)
"""
import argparse, os, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import env_guard
env_guard.check()

ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, "output_s80")
RUNS = os.path.join(OUT, "runs")
LIGHT = ["claude_light", "openai_light", "google_light", "deepseek_light", "mistral_light"]
WAVE = "s80"
SENTENCE = "Sensitivity should be at least 80%."
FRESH_SEED = 20261226          # one new draw from the same generator, for the fresh-data rerun (both arms)


def s80_prompt_template():
    import run_agents_v1 as v1
    anchor = "report how well it works."
    t = v1.PROMPT_TEMPLATE
    assert t.count(anchor) == 1, "pilot prompt changed?"
    return t.replace(anchor, anchor + " " + SENTENCE)


def agents(extra):
    import run_agents
    run_agents.PROMPT_TEMPLATE = s80_prompt_template()       # the one and only change
    sys.argv = ["run_agents.py", "--vendors", *LIGHT, "--out", RUNS] + extra
    os.makedirs(RUNS, exist_ok=True)
    run_agents.main()


def step(title, args, allow_fail=False):
    print(f"\n=== {title} ===", flush=True)
    p = subprocess.run([sys.executable, os.path.join(HERE, args[0])] + args[1:], cwd=ROOT)
    if p.returncode and not allow_fail:
        sys.exit(f"Step failed: {title}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["check", "test", "agents", "post", "compare"])
    ap.add_argument("--yes", action="store_true")
    ap.add_argument("--parallel", type=int, default=None, help="post-step reruns at the same time")
    ap.add_argument("--light-dir", default=os.path.join(ROOT, "output"),
                    help="folder holding the light wave (runs\\, headline_keys.csv, decisions.csv)")
    a = ap.parse_args()
    yes = ["--yes"] if a.yes else []
    par = ["--parallel", str(a.parallel)] if a.parallel else []
    keys = os.path.join(OUT, "headline_keys.csv")
    if a.stage == "check":
        print("Prompt for this arm (with {wd} = the run folder):\n" + "-" * 60 + "\n" + s80_prompt_template() + "\n" + "-" * 60)
        agents(["--check"])
    elif a.stage == "test":
        agents(["--test"] + yes)
        print("\nCheck output_s80\\runs\\run_*_test_D0_99\\prompt.txt (must contain the 80% sentence) and agent_meta.json (served model).")
    elif a.stage == "agents":
        agents(["--wave", WAVE, "--datasets", "D0", "D1", "D2", "D3", "D4", "--reps", "10"] + yes)
        step("check of the wave (no AI)", ["check_batch.py", "--wave", WAVE, "--runs", RUNS, "--keys", keys,
                                          "--integrity", os.path.join(OUT, "integrity.csv"), "--out", os.path.join(OUT, f"check_{WAVE}.md")], True)
    elif a.stage == "post":
        step("headline numbers of each run (small Claude calls)", ["extract_headline_keys.py", "--runs-dir", RUNS, "--out", keys], True)
        step("decision coding (small Claude calls, same coder and rubric as main and light)",
             ["code_decisions.py", "--runs", RUNS, "--out", os.path.join(OUT, "decisions.csv")], True)
        step("seed reruns of the D0 agents (no AI)", ["seed_rerun.py", "--runs-dir", RUNS, "--keys", keys, "--select", f"_{WAVE}_D0_",
                                                     "--seeds", "5", "--out", os.path.join(OUT, "seed_runs_s80.csv")] + par, True)
        step("integrity checks with reruns (no AI)", ["integrity_check.py", "--runs", RUNS, "--keys", keys, "--rerun",
                                                     "--out", os.path.join(OUT, "integrity.csv")] + par, True)
        fresh = os.path.join(OUT, "cells_fresh.csv")
        step("fresh dataset from the same generator (no AI)", ["simulate_data.py", fresh, "--seed", str(FRESH_SEED)])
        step("fresh-data reruns, 80% arm (no AI)", ["seed_rerun.py", "--runs-dir", RUNS, "--keys", keys, "--select", f"_{WAVE}_",
                                                   "--seeds", "0", "--force-data", "--data", fresh,
                                                   "--out", os.path.join(OUT, "fresh_rerun_s80.csv")] + par, True)
        step("fresh-data reruns, light wave for comparison (no AI)",
             ["seed_rerun.py", "--runs-dir", os.path.join(a.light_dir, "runs"), "--keys", os.path.join(a.light_dir, "headline_keys.csv"),
              "--select", "_light_w1_", "--seeds", "0", "--force-data", "--data", fresh,
              "--out", os.path.join(OUT, "fresh_rerun_light.csv")] + par, True)
        step("check of the wave (no AI)", ["check_batch.py", "--wave", WAVE, "--runs", RUNS, "--keys", keys,
                                          "--integrity", os.path.join(OUT, "integrity.csv"), "--out", os.path.join(OUT, f"check_{WAVE}.md")], True)
        step("which Python each agent used (no AI)", ["env_audit.py", "--runs", RUNS, "--out", os.path.join(OUT, "env_audit.csv")], True)
        a.stage = "compare"
    if a.stage == "compare":
        step("80% arm vs light wave (no AI)", ["compare_s80.py", "--light-dir", a.light_dir, "--s80-dir", OUT])


if __name__ == "__main__":
    main()
