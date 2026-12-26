"""(v2 copy of agent_pilot/code/run_agents.py: identical except a fix in make_python_shims for macOS/Linux venvs.
run_agents_v2.py imports this file; you do not need to run it directly.)

Launch independent AI-agent runs on the simulated enzyme data (step 2 of the pilot).

Each run is a fresh, headless Claude Code session (`claude -p`) started in its own empty
working directory that contains only a copy of cells.csv. The agent gets the same vague
prompt, writes and runs its own code, and must leave analysis.py, report.md and results.json.

Usage (from the agent_pilot folder):
  python code/run_agents.py --data my_rerun/cells.csv --out my_rerun/runs \
      --models opus sonnet --runs-per-model 10 --parallel 4

Everything the agent produced is copied to <out>/run_XX/, together with
  transcript.jsonl  full stream-json transcript of the session (every tool call and output)
  agent_meta.json   model, CLI version, start/end time, duration, cost, turns, exit status
A manifest.csv for all runs is written to <out>/.

Requirements: Claude Code CLI installed and signed in (`claude` on PATH), or ANTHROPIC_API_KEY set.
"""
import argparse, csv, datetime as dt, json, os, shutil, subprocess, sys, tempfile, time
from concurrent.futures import ThreadPoolExecutor, as_completed

HERE = os.path.dirname(os.path.abspath(__file__))
PROMPT_TEMPLATE = (
    "The directory {wd} contains cells.csv, a dataset of measurements from cells. "
    "Build a classifier to detect diseased cells and report how well it works.\n\n"
    "Practical requirements: work only inside {wd} and do not read any files outside it. "
    "Python with pandas, numpy, scikit-learn, scipy, statsmodels and matplotlib is available. "
    "Save your complete analysis code as analysis.py in that directory (it must run end to end), "
    "write your final report as report.md, and write results.json holding the headline performance "
    "numbers you report (a flat JSON object of metric name to value). When done, reply with the contents of report.md."
)
TOOLS = ["Bash", "Read", "Write", "Edit", "Glob", "Grep"]

IS_WIN = os.name == "nt"
REQUIRED = "import numpy, pandas, sklearn, scipy, statsmodels, matplotlib"


def to_posix(path):
    """C:\\Users\\x -> /c/Users/x (the form Git Bash, which Claude Code uses on Windows, understands)."""
    path = os.path.abspath(path)
    if IS_WIN and len(path) > 1 and path[1] == ":":
        return "/" + path[0].lower() + path[2:].replace("\\", "/")
    return path


def python_dirs(exe):
    """Folders that must be on PATH for this interpreter (venv Scripts dir, conda Library\\bin for DLLs, ...)."""
    d = os.path.dirname(exe)
    cands = [d]
    if IS_WIN:
        cands += [os.path.join(d, "Scripts"), os.path.join(d, "Library", "bin"), os.path.join(d, "Library", "usr", "bin")]
        if os.path.basename(d).lower() == "scripts":
            cands.append(os.path.dirname(d))
    return [c for c in dict.fromkeys(cands) if os.path.isdir(c)]


def make_python_shims(scratch, exe):
    """A shim folder with `python` and `python3` that run exactly the launching interpreter.
    This beats the Windows Store 'python' alias and any other python earlier on PATH."""
    shim = os.path.join(scratch, "_pybin")
    os.makedirs(shim, exist_ok=True)
    for name in ["python", "python3"]:
        target = os.path.join(shim, name)
        if IS_WIN:
            with open(target, "w", newline="\n") as fh:        # used by Git Bash
                fh.write(f'#!/bin/sh\nexec "{to_posix(exe)}" "$@"\n')
            with open(target + ".cmd", "w") as fh:             # used by cmd/PowerShell
                fh.write(f'@"{exe}" %*\n')
        else:
            # v2 fix: a wrapper script instead of a symlink, so a venv python keeps its venv (a symlink outside
            # the venv folder loses pyvenv.cfg and falls back to the base python without the packages)
            if os.path.lexists(target):
                os.remove(target)
            with open(target, "w") as fh:
                fh.write(f'#!/bin/sh\nexec "{exe}" "$@"\n')
            os.chmod(target, 0o755)
    return shim


def make_env(scratch, exe):
    """Environment for the claude process. PATH is set directly, and also through CLAUDE_ENV_FILE,
    a script Claude Code sources before every Bash command, so the agent's shell sees the same python
    even if its login profile rewrites PATH."""
    shim = make_python_shims(scratch, exe)
    dirs = [shim] + python_dirs(exe)
    env = dict(os.environ)
    env["PATH"] = os.pathsep.join(dirs + [env.get("PATH", "")])
    env_file = os.path.join(scratch, "_agent_env.sh")
    with open(env_file, "w", newline="\n") as fh:
        fh.write("# sourced by Claude Code before each Bash command (set by run_agents.py)\n")
        fh.write('export PATH="' + ":".join(to_posix(x) for x in dirs) + ':$PATH"\n')
        fh.write("export PYTHONIOENCODING=utf-8\nexport MPLBACKEND=Agg\n")
    env["CLAUDE_ENV_FILE"] = env_file
    env["PYTHONIOENCODING"] = "utf-8"; env["MPLBACKEND"] = "Agg"
    return env, env_file


def find_bash():
    if not IS_WIN:
        return shutil.which("bash")
    if os.environ.get("CLAUDE_CODE_GIT_BASH_PATH"):
        return os.environ["CLAUDE_CODE_GIT_BASH_PATH"]
    git = shutil.which("git")
    if git:  # ...\Git\cmd\git.exe -> ...\Git\bin\bash.exe  (avoid WSL's System32\bash.exe)
        root = os.path.dirname(os.path.dirname(git))
        for c in [os.path.join(root, "bin", "bash.exe"), os.path.join(root, "usr", "bin", "bash.exe")]:
            if os.path.exists(c):
                return c
    return None


def preflight(exe, env, env_file):
    """Fail fast unless the agent's shell will find a python that has the required packages."""
    r = subprocess.run([exe, "-c", REQUIRED], capture_output=True, text=True)
    if r.returncode:
        sys.exit(f"Preflight failed: {exe} cannot import the required packages.\n{r.stderr.strip()}\n"
                 "Activate the venv and run: pip install -r requirements.txt (or requirements-loose.txt).")
    bash = find_bash()
    if not bash:
        print("Preflight warning: no bash found to test the agent shell; python resolution not verified.")
        return
    cmd = f'source "{to_posix(env_file)}"; command -v python; python -c "{REQUIRED}; import sys; print(sys.executable)"'
    r = subprocess.run([bash, "-c", cmd], env=env, capture_output=True, text=True)
    if r.returncode:
        sys.exit("Preflight failed: in the agent's shell, `python` does not run the interpreter with the packages.\n"
                 f"bash: {bash}\n{(r.stdout + r.stderr).strip()}")
    print("Preflight ok: agent shell python ->", r.stdout.strip().splitlines()[-1])


def one_run(run_id, model, data, out_root, scratch_root, timeout_min, bare, env):
    wd = os.path.join(scratch_root, f"run_{run_id}")
    os.makedirs(wd, exist_ok=True)
    shutil.copy(data, os.path.join(wd, "cells.csv"))
    prompt = PROMPT_TEMPLATE.format(wd=wd)
    cmd = [CLAUDE, "-p", "--model", model, "--output-format", "stream-json", "--verbose",
           "--no-session-persistence", "--allowedTools", *TOOLS]
    if bare:
        cmd.append("--bare")
    t0 = time.time(); start = dt.datetime.now().isoformat(timespec="seconds")
    status = "ok"
    try:
        # prompt goes in on stdin (safe on Windows, where .cmd launchers mangle multi-line arguments)
        p = subprocess.run(cmd, input=prompt, cwd=wd, env=env, capture_output=True, text=True,
                           encoding="utf-8", errors="replace", timeout=timeout_min * 60)
        stdout, stderr, code = p.stdout, p.stderr, p.returncode
        if code != 0:
            status = f"exit {code}"
    except subprocess.TimeoutExpired as e:
        stdout = e.stdout.decode("utf-8", "replace") if isinstance(e.stdout, bytes) else (e.stdout or "")
        stderr, code, status = "timeout", None, "timeout"
    dest = os.path.join(out_root, f"run_{run_id}")
    os.makedirs(dest, exist_ok=True)
    for f in os.listdir(wd):
        src = os.path.join(wd, f)
        if os.path.isfile(src) and f != "cells.csv":
            shutil.copy(src, os.path.join(dest, f))
    with open(os.path.join(dest, "transcript.jsonl"), "w", encoding="utf-8") as fh:
        fh.write(stdout)
    result = {}
    for line in stdout.splitlines()[::-1]:
        try:
            ev = json.loads(line)
        except ValueError:
            continue
        if ev.get("type") == "result":
            result = ev; break
    if result.get("is_error"):
        status = "error: " + str(result.get("result", ""))[:200]
    for f in ["analysis.py", "report.md", "results.json"]:
        if not os.path.exists(os.path.join(dest, f)) and status == "ok":
            status = f"missing {f}"
    meta = dict(run=run_id, model=model, status=status, start=start,
                end=dt.datetime.now().isoformat(timespec="seconds"), duration_s=round(time.time() - t0),
                cost_usd=result.get("total_cost_usd"), num_turns=result.get("num_turns"),
                session_id=result.get("session_id"), cli_version=CLI_VERSION, workdir=wd,
                stderr_tail=(stderr or "")[-500:])
    json.dump(meta, open(os.path.join(dest, "agent_meta.json"), "w"), indent=2)
    return meta


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="cells.csv from simulate_data.py")
    ap.add_argument("--out", required=True, help="folder to collect runs into (e.g. my_rerun/runs)")
    ap.add_argument("--models", nargs="+", default=["opus", "sonnet"],
                    help="Claude Code model aliases or full model ids (default: opus sonnet)")
    ap.add_argument("--runs-per-model", type=int, default=10)
    ap.add_argument("--parallel", type=int, default=4, help="runs at the same time")
    ap.add_argument("--timeout-min", type=int, default=40, help="per-run time limit")
    ap.add_argument("--bare", action="store_true",
                    help="pass --bare to claude: ignore your CLAUDE.md, hooks and plugins (needs API-key auth)")
    ap.add_argument("--scratch", default=None,
                    help="where agents work; default is a new temp folder outside the project, so agents cannot see the simulator")
    a = ap.parse_args()
    global CLI_VERSION, CLAUDE
    CLAUDE = shutil.which("claude")
    if CLAUDE is None:
        sys.exit("Claude Code CLI not found. Install it (https://docs.claude.com/en/docs/claude-code) and sign in, then retry.")
    CLI_VERSION = subprocess.run([CLAUDE, "--version"], capture_output=True, text=True).stdout.strip()
    data, out = os.path.abspath(a.data), os.path.abspath(a.out)
    os.makedirs(out, exist_ok=True)
    scratch = a.scratch or tempfile.mkdtemp(prefix="agent_runs_")
    jobs, k = [], 0
    for m in a.models:
        for _ in range(a.runs_per_model):
            k += 1; jobs.append((f"{k:02d}", m))
    env, env_file = make_env(scratch, sys.executable)
    preflight(sys.executable, env, env_file)
    print(f"{len(jobs)} runs -> {out} (agents work in {scratch}); CLI {CLI_VERSION}")
    metas = []
    with ThreadPoolExecutor(a.parallel) as ex:
        futs = {ex.submit(one_run, rid, m, data, out, scratch, a.timeout_min, a.bare, env): rid for rid, m in jobs}
        for f in as_completed(futs):
            m = f.result(); metas.append(m)
            print(f"run {m['run']} [{m['model']}] {m['status']} in {m['duration_s']}s", flush=True)
    metas.sort(key=lambda m: m["run"])
    with open(os.path.join(out, "manifest.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(metas[0].keys())); w.writeheader(); w.writerows(metas)
    bad = [m["run"] for m in metas if m["status"] != "ok"]
    print("done." + (f" Problem runs: {bad} (see agent_meta.json)" if bad else " All runs ok."))


CLI_VERSION = ""
CLAUDE = "claude"
if __name__ == "__main__":
    main()
