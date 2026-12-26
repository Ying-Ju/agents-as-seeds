"""Run AI agents from several vendors on the simulated datasets. THIS CALLS THE VENDORS' AI AND COSTS MONEY/USAGE.

Design: vendors x datasets x replicates, all with the same prompt as the original pilot. Every run is a fresh,
headless session of the vendor's own coding-agent tool, started in its own empty folder that holds only
cells.csv. The commands for each vendor are in vendors.json (edit there if a tool's flags change).

  * run ids:  <vendor>_<wave>_<dataset>_<rep>, e.g. openai_w1_D3_07. 'wave' is the time point: w1 now,
    w2 for the later re-run with the same settings.
  * order: interleaved (D0_01, D1_01, ..., D0_02, ...), and each vendor runs in its own queue at the same time,
    so time of day is not confounded with dataset or vendor.
  * recorded per run: vendor, requested model, the model id the tool reports, tool version, tokens, cost
    (reported or estimated), OS/Python/package versions, data seed and sha256, exact prompt.
  * finished runs are skipped: stop with Ctrl+C and start the same command again at any time.

Usage (from the agent_study folder):
  python code/run_agents.py --check                                  # which tools are installed and signed in? no AI calls
  python code/run_agents.py --vendors openai --test                  # ONE run on D0, to try a vendor
  python code/run_agents.py --vendors claude openai google --dry-run # show the plan
  python code/run_agents.py --vendors claude openai google           # the full wave-1 grid (5 datasets x 10 runs each)
  python code/run_agents.py --vendors claude openai google --wave w2 --datasets D0 --reps 10   # later time point
"""
import argparse, csv, datetime as dt, json, os, re, shutil, subprocess, sys, tempfile, threading, time
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_agents_v1 as v1
from pilot_common import ROOT, DATA_SEEDS, environment_info, sha256, study_keys, clean_env, redact, env_file_path

KEYS, KEY_SOURCES = study_keys()     # from %USERPROFILE%\\agent_study.env (wins) or Windows environment variables

PROMPT_TEMPLATE = v1.PROMPT_TEMPLATE          # identical to the original pilot
SKIP_COPY = {"cells.csv", "_tmp", "__pycache__", ".venv", "node_modules", ".git"}
PRINT_LOCK = threading.Lock()


def say(*a):
    with PRINT_LOCK:
        print(*a, flush=True)


def load_vendors(path):
    cfg = json.load(open(path, encoding="utf-8"))
    return {k: v for k, v in cfg.items() if not k.startswith("_")}


def build_cmd(exe, vcfg, model, prompt):
    out = [exe]
    for tok in vcfg["args"]:
        m = re.fullmatch(r"\{model_flag:([^}]+)\}", tok)
        if m:
            if model:
                out += [m.group(1), model]
        elif tok == "{model}":
            out.append(model)
        elif tok == "{prompt}":
            out.append(" ".join(prompt.split()))      # one line: safe as a command-line argument
        else:
            out.append(tok)
    return out


def tool_version(exe, vcfg):
    try:
        r = subprocess.run([exe] + vcfg.get("version_args", ["--version"]), capture_output=True, text=True,
                           encoding="utf-8", errors="replace", timeout=60)
        return (r.stdout or r.stderr).strip().splitlines()[0] if (r.stdout or r.stderr).strip() else ""
    except Exception as e:
        return f"error: {e}"


# ---------------------------------------------------------------- parsing the tools' JSON output
MODEL_KEYS = re.compile(r"^(model|model_name|modelName|model_id|modelId|modelVersion|model_version)$")


def _walk(obj, models, usage):
    if isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(v, str) and MODEL_KEYS.match(k) and v and len(v) < 100:
                models.append(v)
            if k in ("modelUsage", "models") and isinstance(v, dict):
                models.extend(x for x in v.keys() if isinstance(x, str))
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                lk = k.lower()
                if lk in ("input_tokens", "inputtokens", "prompt_tokens", "prompttokencount", "input"):
                    usage["input"] = usage.get("input", 0) + v
                elif lk in ("cached_input_tokens", "cache_read_input_tokens", "cachedcontenttokencount", "cached"):
                    usage["cached_input"] = usage.get("cached_input", 0) + v
                elif lk in ("cache_write_input_tokens", "cache_creation_input_tokens"):
                    usage["cache_write"] = usage.get("cache_write", 0) + v
                elif lk in ("output_tokens", "outputtokens", "completion_tokens", "candidatestokencount", "output"):
                    usage["output"] = usage.get("output", 0) + v
                elif lk in ("total_cost_usd", "cost_usd"):
                    usage["cost_usd"] = v
            _walk(v, models, usage)
    elif isinstance(obj, list):
        for v in obj:
            _walk(v, models, usage)


CREDIT_RE = re.compile(
    r"credit balance is too low|insufficient[_ ]quota|exceeded your current quota|insufficient (credits|funds|balance)"
    r"|requires more credits|can only afford|payment required|prepayment credits are depleted"
    r"|billing (hard )?limit|out of credits?|add (more )?credits|quota exceeded", re.I)


def credit_problem(stdout, stderr):
    """Text of the first error message about credit/billing/quota, or None. Only error messages are searched
    (stderr, error events, non-JSON lines), never the agent's own analysis text."""
    chunks = [stderr or ""]
    for line in (stdout or "").splitlines():
        t = line.strip()
        if not t:
            continue
        if not t.startswith("{"):
            chunks.append(t); continue
        try:
            ev = json.loads(t)
        except ValueError:
            chunks.append(t); continue
        if isinstance(ev, dict) and (re.search(r"error|fail", str(ev.get("type", "")), re.I) or ev.get("is_error")
                                     or "error" in ev):
            chunks.append(t)
    def strings(o):
        if isinstance(o, str):
            yield o
        elif isinstance(o, dict):
            for x in o.values():
                yield from strings(x)
        elif isinstance(o, list):
            for x in o:
                yield from strings(x)
    for c in chunks:                             # a JSON error event: report just its message text
        if c.startswith("{"):
            try:
                hit = next((x for x in strings(json.loads(c)) if CREDIT_RE.search(x)), None)
                if hit:
                    return hit[:300]
            except ValueError:
                pass
    for c in chunks:
        m = CREDIT_RE.search(c)
        if m:
            i = m.start()
            return c[max(0, i - 150): i + 150].replace("\n", " ")
    return None


def parse_opencode(events):
    """OpenCode --format json: one step_finish event per model call, with part.tokens and part.cost."""
    usage, n = {}, 0
    for e in events:
        if isinstance(e, dict) and e.get("type") == "step_finish":
            part = e.get("part") or {}
            tok = part.get("tokens") or {}
            cache = tok.get("cache") or {}
            n += 1
            usage["input"] = usage.get("input", 0) + (tok.get("input") or 0) + (cache.get("read") or 0) + (cache.get("write") or 0)
            usage["cached_input"] = usage.get("cached_input", 0) + (cache.get("read") or 0)
            usage["output"] = usage.get("output", 0) + (tok.get("output") or 0) + (tok.get("reasoning") or 0)
            usage["reasoning"] = usage.get("reasoning", 0) + (tok.get("reasoning") or 0)
            if isinstance(part.get("cost"), (int, float)):
                usage["cost_usd"] = usage.get("cost_usd", 0) + part["cost"]
    return usage if n else None


def parse_gemini(events):
    """Gemini CLI stream-json: the final {"type":"result","stats":{...}} event. Only its top-level totals are used:
    input_tokens = whole prompt incl. cached, cached = cache hits, output_tokens + thinking tokens.
    (Walking the whole event would count the per-model breakdown and the 'input' field a second time.)"""
    res = [e for e in events if isinstance(e, dict) and e.get("type") == "result" and isinstance(e.get("stats"), dict)]
    if not res:
        return None
    st = res[-1]["stats"]
    num = lambda k: st.get(k) if isinstance(st.get(k), (int, float)) else 0
    inp = num("input_tokens") or (num("input") + num("cached"))
    # thinking tokens are billed as output but are not in output_tokens: total - input - output (Dec 24 2026 batch:
    # e.g. 3,001,575 - 2,952,137 - 34,321 = 15,117)
    thoughts = num("thoughts") or max(num("total_tokens") - inp - num("output_tokens"), 0)
    return dict(input=inp, cached_input=num("cached"), output=num("output_tokens") + thoughts, reasoning=thoughts)


def parse_transcript(text):
    """Best-effort, vendor-neutral: model ids mentioned, token totals and cost from the final summary events."""
    events = []
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("{"):
            try:
                events.append(json.loads(line))
            except ValueError:
                pass
    if not events and text.strip().startswith("{"):
        try:
            events = [json.loads(text)]
        except ValueError:
            pass
    models = []
    for ev in events:
        m = []
        _walk(ev, m, {})
        models += m
    # token usage: per-turn summaries (Codex: turn.completed) are summed; otherwise use the final result event
    usage = parse_opencode(events) or parse_gemini(events) or {}
    turn_events = [e for e in events if isinstance(e, dict) and str(e.get("type", "")).startswith("turn.completed")]
    final = [e for e in events if isinstance(e, dict) and e.get("type") in ("result", "turn.completed", "done", "final")]
    if not usage:
        for e in (turn_events or final[-1:]):
            _walk(e, [], usage)
    seen = list(dict.fromkeys(models))
    return dict(model_reported=seen[0] if seen else None, models_seen=";".join(seen), usage=usage,
                final_event=json.dumps(final[-1])[:3000] if final else None, n_events=len(events))


def estimate_cost(usage, price):
    toks = (usage.get("input") or 0) + (usage.get("output") or 0)
    if "cost_usd" in usage and (usage["cost_usd"] or not toks):
        return usage["cost_usd"], "reported"
    note = " (tool reported $0, e.g. OpenCode does not know this model's price)" if "cost_usd" in usage else ""
    if not price or not any(k in usage for k in ("input", "output")):
        return None, ""
    inp, cached, outp = usage.get("input", 0), usage.get("cached_input", 0), usage.get("output", 0)
    fresh = max(inp - cached, 0) if cached <= inp else inp
    # Codex counts cache writes inside input_tokens; OpenAI bills them at their own (higher) rate.
    cw = usage.get("cache_write", 0) if "cache_write" in price else 0
    cw = min(cw, fresh)
    c = ((fresh - cw) * price.get("input", 0) + cw * price.get("cache_write", 0)
         + cached * price.get("cached_input", 0) + outp * price.get("output", 0)) / 1e6
    return round(c, 4), "estimated from tokens" + note


# ---------------------------------------------------------------- one run
def copy_outputs(wd, dest, limit=20 * 2**20):
    os.makedirs(dest, exist_ok=True)
    for root, dirs, files in os.walk(wd):
        dirs[:] = [d for d in dirs if d not in SKIP_COPY]
        for f in files:
            if f in SKIP_COPY and root == wd:
                continue
            src = os.path.join(root, f)
            if os.path.getsize(src) > limit:
                continue
            rel = os.path.relpath(src, wd)
            os.makedirs(os.path.dirname(os.path.join(dest, rel)), exist_ok=True)
            shutil.copy2(src, os.path.join(dest, rel))


INFRA_RE = re.compile(
    r"rate.?limit|too many requests|\b429\b|overloaded|\b529\b|\b50[0234]\b|internal server error|service unavailable"
    r"|bad gateway|gateway time-?out|ECONNRESET|ETIMEDOUT|ECONNREFUSED|ENOTFOUND|EAI_AGAIN|socket hang up|network error"
    r"|connection (error|reset|refused|closed)|fetch failed|stream (disconnected|error)|no endpoints found|no allowed providers"
    r"|provider returned error", re.I)
AUTH_RE = re.compile(r"invalid (x-)?api.?key|api key not valid|incorrect api key|authentication_error|unauthorized|\b401\b"
                     r"|permission denied.*(key|model)|model.{0,40}(not found|does not exist|not available|no access|no longer available)"
                     r"|ModelNotFound|model_not_found|no endpoints found|training violation|guardrail", re.I)
SETUP_RE = re.compile(r"approval request failed|rejects approval requests|Rejected\(|sandbox (error|denied|failed)"
                      r"|Failed to write file|blocked by filesystem permissions|Access is denied: '\.'", re.I)
TOOL_HOMES = os.path.join(ROOT, "_h")              # short: Windows paths must stay under 260 characters      # outside the system temp folder (Codex refuses a home there)
TOOL_CACHE = os.path.join(ROOT, "_tool_cache")
# Where each agent's work folder is made. Not the user's TEMP folder: on Windows that sits inside the user profile,
# which Codex's Windows sandbox (a restricted token) cannot read or write (3rd test, Dec 24 2026: "Access is denied").
# A neutral folder at the root of the drive that holds the study, e.g. A:\_cells\cells_k3j9x2. Same for every vendor.
WORK_ROOT = os.environ.get("AGENT_STUDY_WORKDIR") or (
    os.path.join(os.path.splitdrive(ROOT)[0] + os.sep, "_cells") if os.name == "nt" else tempfile.gettempdir())
SECRET_NAME = re.compile(r"auth|cred|token|secret|key", re.I)


def error_texts(stdout, stderr):
    """stderr plus the tools' error events (never the agent's own analysis text)."""
    out = [stderr or ""]
    for line in (stdout or "").splitlines():
        t = line.strip()
        if not t:
            continue
        try:
            ev = json.loads(t) if t.startswith("{") else None
        except ValueError:
            ev = None
        if ev is None:
            out.append(t)
        elif isinstance(ev, dict) and "tool" not in str(ev.get("type", "")).lower() and (re.search(r"error|fail", str(ev.get("type", "")), re.I) or ev.get("is_error")
                                       or "error" in ev or str(ev.get("status", "")).lower() == "error"):
            out.append(t)
    return "\n".join(out)


def classify(status, stdout, stderr, usage):
    """Fixed in advance:
       ok             finished, wrote analysis.py + report.md + valid results.json, no credit/API error
       infra_error    the service failed, not the agent: out of credit, bad key, rate limit, server/network error,
                      or the tool never got a model answer (no tokens). Retried; every attempt is kept.
       agent_failure  the agent itself did not deliver (missing/invalid files, gave up, timeout). This IS a result:
                      kept, counted, and not retried (unless you ask for --retry-agent-failures)."""
    if status == "ok":
        return "ok", ""
    errs = error_texts(stdout, stderr)
    if status == "out of credit":
        return "infra_error", "credit"
    if status.startswith("could not start"):
        return "infra_error", "tool did not start"
    if status.startswith("stopped by you"):
        return "infra_error", "stopped by you"
    if status.startswith("hung"):
        return "infra_error", "tool hung"
    if AUTH_RE.search(errs):
        return "infra_error", "key or model access"
    if SETUP_RE.search(errs):
        return "infra_error", "tool setup"
    if status != "timeout" and INFRA_RE.search(errs):
        return "infra_error", "API/network"
    if status != "timeout" and not any(usage.get(k) for k in ("input", "output", "cost_usd")):
        return "infra_error", "no model answer"
    return "agent_failure", status


IDLE_MIN = 20          # --idle-min: no output, no file change (work folder or tool folder) and no CPU use for this long = hung
HEARTBEAT_MIN = 5     # print a "still running" line this often
ABORT = threading.Event()       # set by Ctrl+C: stop everything, start nothing new
ACTIVE, ACTIVE_LOCK = set(), threading.Lock()   # running agent processes (killed with their whole tree on Ctrl+C)


def kill_all_active():
    with ACTIVE_LOCK:
        procs = list(ACTIVE)
    for p in procs:
        if p.poll() is None:
            _kill_tree(p)
    return len(procs)


def _kill_tree(p):
    if os.name == "nt":
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(p.pid)], capture_output=True)
    else:
        import signal
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except OSError:
            p.kill()


def _newest_mtime(folder):
    newest = 0.0
    for d, _, files in os.walk(folder):
        for f in files:
            try:
                newest = max(newest, os.path.getmtime(os.path.join(d, f)))
            except OSError:
                pass
    return newest


def tree_cpu_seconds(pid):
    """Total CPU seconds used by a process and all its descendants (no extra packages needed).
    Returns None if it cannot be measured."""
    try:
        import psutil                                   # used if present
        root = psutil.Process(pid)
        total = 0.0
        for q in [root] + root.children(recursive=True):
            try:
                t = q.cpu_times(); total += t.user + t.system
            except Exception:
                pass
        return total
    except ImportError:
        pass
    except Exception:
        return None
    try:
        rows = []
        if os.name == "nt":
            ps = ("Get-CimInstance Win32_Process | ForEach-Object { \"$($_.ProcessId) $($_.ParentProcessId) "
                  "$([double]($_.UserModeTime + $_.KernelModeTime) / 1e7)\" }")
            out = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, text=True, timeout=60).stdout
            for line in out.splitlines():
                a = line.split()
                if len(a) == 3:
                    rows.append((int(a[0]), int(a[1]), float(a[2])))
        else:
            out = subprocess.run(["ps", "-e", "-o", "pid=,ppid=,time="], capture_output=True, text=True, timeout=60).stdout
            for line in out.splitlines():
                a = line.split()
                if len(a) == 3:
                    d, _, hms = a[2].rpartition("-")
                    h, m, sec = (["0"] * 3 + hms.split(":"))[-3:]
                    rows.append((int(a[0]), int(a[1]), (int(d) if d else 0) * 86400 + int(h) * 3600 + int(m) * 60 + float(sec)))
        kids = {}
        for c, par, _ in rows:
            kids.setdefault(par, []).append(c)
        cpu = {c: t for c, _, t in rows}
        todo, seen, total = [pid], set(), 0.0
        while todo:
            q = todo.pop()
            if q in seen:
                continue
            seen.add(q); total += cpu.get(q, 0.0); todo += kids.get(q, [])
        return total if pid in cpu else None
    except Exception:
        return None


def run_tree(cmd, input_text, cwd, env, timeout_s, live_base=None, label="", watch_dirs=()):
    """Run the agent; the whole process tree is killed on timeout or when it hangs.
    stdout/stderr are also written line by line to <live_base>.out/.err while it runs, so a partial
    transcript survives a hang or a crash. Returns (returncode, stdout, stderr, None | "timeout" | "hung")."""
    kw = dict(creationflags=subprocess.CREATE_NEW_PROCESS_GROUP) if os.name == "nt" else dict(start_new_session=True)
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, cwd=cwd, env=env,
                         text=True, encoding="utf-8", errors="replace", **kw)
    with ACTIVE_LOCK:
        ACTIVE.add(p)
    if ABORT.is_set():
        _kill_tree(p)
    bufs = {"out": [], "err": []}
    last = [time.time()]

    def pump(stream, key):
        live = f"{live_base}.{key}" if live_base else None
        if live:
            open(live, "w").close()
        for line in iter(stream.readline, ""):
            bufs[key].append(line)
            last[0] = time.time()
            if live:            # open-append-close: Windows only shows the new size of a file once it is closed
                try:
                    with open(live, "a", encoding="utf-8") as fh:
                        fh.write(redact(line, KEYS))
                except OSError:
                    pass

    threads = [threading.Thread(target=pump, args=(p.stdout, "out"), daemon=True),
               threading.Thread(target=pump, args=(p.stderr, "err"), daemon=True)]
    for t in threads:
        t.start()
    try:
        if input_text:
            p.stdin.write(input_text)
        p.stdin.close()
    except OSError:
        pass
    t0 = time.time(); next_beat = t0 + HEARTBEAT_MIN * 60; why = None
    cpu_last, cpu_check = None, 0.0
    while p.poll() is None:
        try:
            p.wait(timeout=2)
            break
        except subprocess.TimeoutExpired:
            pass
        if ABORT.is_set():
            why = "aborted"; _kill_tree(p); break
        now = time.time()
        active = max([last[0]] + [_newest_mtime(d) for d in (cwd, *watch_dirs) if d])
        quiet = min(5 * 60, IDLE_MIN * 30)
        if now - active > quiet and now - cpu_check > quiet / 5:  # quiet for a while: is something still computing?
            cpu_check = now
            cpu = tree_cpu_seconds(p.pid)
            if cpu is not None and cpu_last is not None and cpu - cpu_last > 1.0:
                last[0] = now; active = now                      # a model fit is running: that is activity
            cpu_last = cpu if cpu is not None else cpu_last
        if now - t0 > timeout_s:
            why = "timeout"
        elif now - active > IDLE_MIN * 60:
            why = "hung"
        if why:
            _kill_tree(p)
            break
        if now >= next_beat:
            say(f"  [{label}] still running: {round((now - t0) / 60)} min, last activity {round((now - active) / 60)} min ago")
            next_beat += HEARTBEAT_MIN * 60
    try:
        p.wait(timeout=60)
    except Exception:
        pass
    for t in threads:
        t.join(timeout=30)
    with ACTIVE_LOCK:
        ACTIVE.discard(p)
    if ABORT.is_set() and not why:
        why = "aborted"
    return (None if why else p.returncode), "".join(bufs["out"]), "".join(bufs["err"]), why


def _fill(v, home):
    return os.path.normpath(v.replace("{home}", home).replace("{cache}", TOOL_CACHE))


def make_home(vcfg, run_id):
    if not (vcfg.get("home_env") or vcfg.get("home_files")):
        return None, {}
    os.makedirs(TOOL_HOMES, exist_ok=True)
    home = tempfile.mkdtemp(prefix="", dir=TOOL_HOMES)
    for rel, content in vcfg.get("home_files", {}).items():
        f = os.path.join(home, os.path.normpath(rel))
        os.makedirs(os.path.dirname(f), exist_ok=True)
        if isinstance(content, str):                 # e.g. Codex config.toml
            open(f, "w", encoding="utf-8").write(content)
        else:
            json.dump(content, open(f, "w", encoding="utf-8"), indent=2)
    env = {}
    for k, v in vcfg.get("home_env", {}).items():
        env[k] = _fill(v, home)
        if k != "OPENCODE_CONFIG" and not os.path.splitext(env[k])[1]:
            os.makedirs(env[k], exist_ok=True)
    return home, env


def save_home(home, dest, patterns, limit=20 * 2**20):
    """Keep only the tool's own session logs (keep_from_home), flattened into tool_logs/ with short names."""
    import glob as _glob
    for pat in patterns:
        for src in sorted(_glob.glob(os.path.join(home, os.path.normpath(pat)), recursive=True)):
            if not os.path.isfile(src) or SECRET_NAME.search(os.path.basename(src)) or os.path.getsize(src) > limit:
                continue
            rel = os.path.relpath(src, home).replace(os.sep, "_").replace("/", "_")
            name = rel if len(rel) <= 80 else rel[:30] + "_" + rel[-49:]
            to = os.path.join(dest, "tool_logs", name)
            os.makedirs(os.path.dirname(to), exist_ok=True)
            try:
                data = open(src, "rb").read()
                try:
                    data = redact(data.decode("utf-8"), KEYS).encode("utf-8")
                except UnicodeDecodeError:
                    pass
                open(to, "wb").write(data)
            except OSError:
                pass


def model_from_home(vcfg, home):
    spec = vcfg.get("model_from_home")
    if not (spec and home):
        return None
    import glob as _glob
    seen = []
    for f in sorted(_glob.glob(os.path.join(home, os.path.normpath(spec["glob"])), recursive=True)):
        seen += re.findall(spec["regex"], open(f, encoding="utf-8", errors="replace").read())
    return ";".join(dict.fromkeys(seen)) or None


def archive_previous(out_root, run_id):
    """A previous attempt that is not final is moved to output/runs/_attempts/, never deleted."""
    dest = os.path.join(out_root, f"run_{run_id}")
    if not os.path.exists(dest):
        return 1
    arch = os.path.join(out_root, "_attempts")
    os.makedirs(arch, exist_ok=True)
    k = 1
    while os.path.exists(os.path.join(arch, f"run_{run_id}__attempt{k}")):
        k += 1
    shutil.move(dest, os.path.join(arch, f"run_{run_id}__attempt{k}"))
    return k + 1


def one_attempt(job, vcfg, exe, tool_ver, base_env, out_root, timeout_min, env_info):
    run_id, vendor, wave, ds, data = job["run_id"], job["vendor"], job["wave"], job["dataset"], job["data"]
    attempt = archive_previous(out_root, run_id)
    os.makedirs(WORK_ROOT, exist_ok=True)
    wd = tempfile.mkdtemp(prefix="cells_", dir=WORK_ROOT)   # neutral random name: the agent cannot tell vendor, wave or dataset
    os.makedirs(os.path.join(wd, "_tmp"))
    shutil.copy(data, os.path.join(wd, "cells.csv"))
    prompt = PROMPT_TEMPLATE.format(wd=wd)
    model = vcfg.get("model", "")
    cmd = build_cmd(exe, vcfg, model, prompt)
    env = clean_env(base_env)                    # no API keys at all ...
    for name in vcfg.get("needs_env", []):       # ... except this vendor's own
        if KEYS.get(name):
            env[name] = KEYS[name]
    for dst, src in vcfg.get("env_map", {}).items():
        if KEYS.get(src):
            env[dst] = KEYS[src]
    env.update(vcfg.get("env", {}))
    home, home_env = make_home(vcfg, run_id)    # fresh tool settings folder: none of the person's own settings
    env.update(home_env)
    tmp = os.path.join(wd, "_tmp")              # keep temp/cache files inside the agent's own folder (sandbox-friendly)
    env.update(TMP=tmp, TEMP=tmp, TMPDIR=tmp, MPLCONFIGDIR=tmp)
    t0 = time.time(); start = dt.datetime.now().astimezone().isoformat(timespec="seconds")
    status = "ok"
    try:
        live_dir = os.path.join(out_root, "_live"); os.makedirs(live_dir, exist_ok=True)
        live_base = os.path.join(live_dir, run_id)
        rc, stdout, stderr, why = run_tree(cmd, prompt if vcfg.get("prompt_via", "stdin") == "stdin" else "",
                                           wd, env, timeout_min * 60, live_base, f"{vendor}] [{run_id}", (home,))
        for ext in (".out", ".err"):
            try:
                os.remove(live_base + ext)
            except OSError:
                pass
        if why == "timeout":
            status = "timeout"
        elif why == "aborted":
            status = "stopped by you (Ctrl+C)"
        elif why == "hung":
            status = f"hung (no output or file change for {IDLE_MIN} min)"
        elif rc:
            status = f"exit {rc}"
    except OSError as e:
        stdout, stderr, status = "", str(e), f"could not start: {e}"
    duration = round(time.time() - t0)
    stdout, stderr = redact(stdout, KEYS), redact(stderr, KEYS)   # in case a tool ever echoes a key
    cells_after = os.path.join(wd, "cells.csv")
    data_modified = (not os.path.exists(cells_after)) or sha256(cells_after) != sha256(data)
    dest = os.path.join(out_root, f"run_{run_id}")
    copy_outputs(wd, dest)
    with open(os.path.join(dest, "transcript.jsonl"), "w", encoding="utf-8") as fh:
        fh.write(stdout)
    with open(os.path.join(dest, "stderr.txt"), "w", encoding="utf-8") as fh:
        fh.write(stderr or "")
    with open(os.path.join(dest, "prompt.txt"), "w", encoding="utf-8") as fh:
        fh.write(prompt)
    home_model = None
    if home:
        save_home(home, dest, vcfg.get("keep_from_home", []))
        home_model = model_from_home(vcfg, home)
        shutil.rmtree(home, ignore_errors=True)
    info = parse_transcript(stdout)
    credit = credit_problem(stdout, stderr)
    if credit:                                   # never 'ok', even if the tool exited 0 and wrote all files
        status = "out of credit"
    elif status == "ok" and (AUTH_RE.search(error_texts(stdout, stderr)) or INFRA_RE.search(error_texts(stdout, stderr))) \
            and not os.path.exists(os.path.join(dest, "results.json")):
        status = "API error"
    for f in ["analysis.py", "report.md", "results.json"]:
        if status == "ok" and not os.path.exists(os.path.join(dest, f)):
            status = f"missing {f}"
    if status == "ok":
        try:
            json.load(open(os.path.join(dest, "results.json"), encoding="utf-8"))
        except ValueError:
            status = "results.json is not valid JSON"
    outcome, reason = classify(status, stdout, stderr, info["usage"])
    excerpt = None
    if outcome == "infra_error":
        errs = error_texts(stdout, stderr)
        mm = (CREDIT_RE.search(errs) or AUTH_RE.search(errs) or SETUP_RE.search(errs) or INFRA_RE.search(errs))
        if mm:
            excerpt = errs[max(0, mm.start() - 200): mm.end() + 200].replace("\n", " ")
    cost, cost_src = estimate_cost(info["usage"], vcfg.get("price_per_mtok"))
    reported = home_model or info["model_reported"]
    meta = dict(run=run_id, vendor=vendor, wave=wave, dataset=ds, rep=job["rep"], status=status, outcome=outcome,
                outcome_reason=reason, error_excerpt=excerpt, attempt=attempt,
                model_requested=model or "(tool default)", model_reported=reported,
                models_seen=";".join(x for x in [home_model, info["models_seen"]] if x),
                tool=vcfg.get("label", vendor), tool_version=tool_ver, command=" ".join("<prompt>" if c == " ".join(prompt.split()) else c for c in cmd),
                start=start, end=dt.datetime.now().astimezone().isoformat(timespec="seconds"), duration_s=duration,
                timeout_min=timeout_min,
                input_tokens=info["usage"].get("input"), cached_input_tokens=info["usage"].get("cached_input"),
                 cache_write_tokens=info["usage"].get("cache_write"),
                output_tokens=info["usage"].get("output"), cost_usd=cost, cost_source=cost_src + (" (tool's list price; the bill is on the vendor's site)" if cost_src == "reported" and vcfg.get("openrouter_provider") else ""),
                data_seed=DATA_SEEDS.get(ds), data_sha256=sha256(data), data_modified=data_modified, credit_error=credit,
                openrouter_provider=vcfg.get("openrouter_provider"), reasoning_tokens=info["usage"].get("reasoning"),
                n_json_events=info["n_events"],
                final_event=info["final_event"], stderr_tail=(stderr or "")[-800:], workdir=wd,
                **{f"env_{k}": v for k, v in env_info.items() if k not in ("time", "claude_cli")})
    meta["model"] = reported or model
    pinned = model.split("/")[-1] if model else ""
    meta["model_mismatch"] = bool(pinned and meta["models_seen"] and pinned not in meta["models_seen"])
    json.dump(meta, open(os.path.join(dest, "agent_meta.json"), "w", encoding="utf-8"), indent=2)
    shutil.rmtree(wd, ignore_errors=True)
    return meta


RETRY_WAITS = [int(x) for x in os.environ.get("AGENT_STUDY_RETRY_WAITS", "120,600").split(",")]     # seconds before the 2nd and 3rd try of a service (infra) error; credit/key errors stop instead


def one_run(job, vcfg, exe, tool_ver, base_env, scratch, out_root, timeout_min, env_info):
    for i in range(len(RETRY_WAITS) + 1):
        m = one_attempt(job, vcfg, exe, tool_ver, base_env, out_root, timeout_min, env_info)
        if m["outcome"] != "infra_error" or m["outcome_reason"] in ("credit", "key or model access", "tool did not start", "tool setup", "stopped by you") or ABORT.is_set():
            return m
        if i < len(RETRY_WAITS):
            say(f"  [{job['vendor']}] {job['run_id']}: service error ({m['status']}: {(m.get('error_excerpt') or '')[:200]}); trying again in {RETRY_WAITS[i] // 60} min (attempt kept)")
            if ABORT.wait(RETRY_WAITS[i]):          # Ctrl+C during the wait: stop at once
                return m
    return m


def recost(out, cfg):
    """Re-read every saved transcript and recompute tokens and cost with the current parser and prices."""
    dirs = [os.path.join(out, d) for d in sorted(os.listdir(out)) if d.startswith("run_")]
    arch = os.path.join(out, "_attempts")
    if os.path.isdir(arch):
        dirs += [os.path.join(arch, d) for d in sorted(os.listdir(arch)) if d.startswith("run_")]
    for d in dirs:
        mp, tp = os.path.join(d, "agent_meta.json"), os.path.join(d, "transcript.jsonl")
        if not (os.path.exists(mp) and os.path.exists(tp)):
            continue
        m = json.load(open(mp, encoding="utf-8"))
        vcfg = cfg.get(m.get("vendor"), {})
        info = parse_transcript(open(tp, encoding="utf-8", errors="replace").read())
        cost, src = estimate_cost(info["usage"], vcfg.get("price_per_mtok"))
        old = m.get("cost_usd")
        m.update(input_tokens=info["usage"].get("input"), cached_input_tokens=info["usage"].get("cached_input"),
                 cache_write_tokens=info["usage"].get("cache_write"),
                 output_tokens=info["usage"].get("output"), cost_usd=cost,
                 cost_source=src + (" (tool's list price; the bill is on the vendor's site)" if src == "reported" and vcfg.get("openrouter_provider") else ""))
        json.dump(m, open(mp, "w", encoding="utf-8"), indent=2)
        if old != cost:
            fmt = lambda x: f"${x:.2f}" if isinstance(x, (int, float)) else str(x)
            print(f"  {os.path.basename(d)}: {fmt(old)} -> {fmt(cost)} ({src}); tokens in {m['input_tokens']}, "
                  f"cached {m['cached_input_tokens']}, out {m['output_tokens']}")
    write_manifest(out)
    print("costs recomputed; manifest.csv and attempts.csv updated.")


def is_done(out, run_id, retry_agent_failures=False):
    """Final = ok, or an agent failure (a result, not retried). Service errors are retried on the next start."""
    p = os.path.join(out, f"run_{run_id}", "agent_meta.json")
    try:
        m = json.load(open(p, encoding="utf-8"))
    except (OSError, ValueError):
        return False
    outcome = m.get("outcome") or ("ok" if m.get("status") == "ok" else "infra_error")
    return outcome == "ok" or (outcome == "agent_failure" and not retry_agent_failures)


def _metas(folder, final):
    out = []
    if not os.path.isdir(folder):
        return out
    for d in sorted(os.listdir(folder)):
        p = os.path.join(folder, d, "agent_meta.json")
        if d.startswith("run_") and os.path.exists(p):
            try:
                m = json.load(open(p, encoding="utf-8")); m["final_attempt"] = final; m["folder"] = d; out.append(m)
            except ValueError:
                pass
    return out


def write_manifest(out):
    """manifest.csv: the current attempt of every run. attempts.csv: every attempt ever made, including retried ones."""
    allm = _metas(out, True)
    if not allm:
        return
    every = allm + _metas(os.path.join(out, "_attempts"), False)
    first = ["run", "vendor", "wave", "dataset", "rep", "status", "outcome", "outcome_reason", "attempt", "model_requested", "model_reported", "duration_s", "cost_usd"]
    cols = first + sorted({k for m in allm for k in m} - set(first))
    with open(os.path.join(out, "manifest.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore"); w.writeheader(); w.writerows(allm)
    cols2 = ["folder", "final_attempt"] + [c for c in cols if c not in ("folder", "final_attempt")]
    with open(os.path.join(out, "attempts.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols2, extrasaction="ignore"); w.writeheader(); w.writerows(every)


# Added Dec 26 (after the light wave): Codex runs `powershell.exe -Command ...` WITHOUT -NoProfile, so the person's
# PowerShell profile runs, and a conda hook there can put Anaconda's python ahead of the study venv. In the light
# wave this happened for 30 of 50 openai_light runs. Two fixes, both only for processes this script starts:
#  1. tell conda not to activate its base environment in the agents' shells (the person's own conda settings are untouched);
#  2. before any agent starts, run python the way each shell type would and stop unless it is the study venv.
NO_CONDA_BASE = {"CONDA_AUTO_ACTIVATE_BASE": "false",   # conda up to 25.x
                 "CONDA_AUTO_ACTIVATE": "false"}        # newer conda name for the same setting


def check_agent_shells(env):
    """Stop unless `python` in every shell an agent may use (PowerShell with and without profile, cmd) is the
    study venv with the study's scikit-learn. Windows only; returns the lines it printed."""
    if os.name != "nt":
        return []
    want = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "study_env.json"), encoding="utf-8"))
    import ntpath
    want_prefix = ntpath.normcase(ntpath.dirname(ntpath.dirname(want["interpreter_windows"])))
    probe = "import sys, sklearn; print(sys.prefix); print(sklearn.__version__)"
    shells = [("PowerShell with profile (how Codex runs it)", ["powershell.exe", "-Command", f'python -c "{probe}"']),
              ("PowerShell -NoProfile", ["powershell.exe", "-NoProfile", "-Command", f'python -c "{probe}"']),
              ("cmd.exe", ["cmd.exe", "/c", f'python -c "{probe}"'])]
    bad, lines = [], []
    for label, cmd in shells:
        try:
            r = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=180)
            out = [l.strip() for l in r.stdout.splitlines() if l.strip()]
            prefix, ver = (out[-2], out[-1]) if len(out) >= 2 else ("?", "?")
        except Exception as e:
            prefix, ver = "?", f"error {e}"
        ok = ntpath.normcase(prefix) == want_prefix and ver == want["sklearn"]
        lines.append(f"  {label:45s} {'ok' if ok else 'WRONG'}: {prefix}  scikit-learn {ver}")
        if not ok:
            bad.append(label)
    print("Agent shell check (which python an agent gets):"); print("\n".join(lines))
    if bad:
        sys.exit("STOPPED before any agent run: in " + ", ".join(bad) + " `python` is not the study venv "
                 f"({want_prefix}, scikit-learn {want['sklearn']}). Nothing was run and no credit was used.")
    return lines


def check_tools(vendors, cfg):
    print("Tool check (no AI calls):")
    for v in vendors:
        c = cfg[v]; exe = shutil.which(c["exe"])
        if not exe:
            print(f"  {v:18s} NOT INSTALLED ({c['exe']} not on PATH). Setup: {c.get('setup', '')}")
            continue
        model = c.get("model") or "(tool default: NOT pinned; set 'model' in vendors.json)"
        miss = [e for e in c.get("needs_env", []) if not KEYS.get(e)]
        extra = f"   MISSING key(s): {', '.join(miss)} (add to {env_file_path()})" if miss else ""
        print(f"  {v:18s} {tool_version(exe, c)}   model: {model}{extra}")
    print(f"API keys (values are never printed or saved): key file {env_file_path()} "
          f"{'found' if os.path.exists(env_file_path()) else 'NOT FOUND'}")
    for k, src in KEY_SOURCES.items():
        print(f"  {k:20s} from {src}")
    print("Sign-in is not checked here; a --test run will show it.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--vendors", nargs="+", default=["claude", "openai", "google", "deepseek", "mistral"])
    ap.add_argument("--datasets", nargs="+", default=["D0", "D1", "D2", "D3", "D4"])
    ap.add_argument("--reps", type=int, default=10, help="runs per vendor x dataset")
    ap.add_argument("--wave", default="w1", help="time point label: w1 now, w2 for the later re-run")
    ap.add_argument("--parallel", type=int, default=2, help="runs at the same time PER VENDOR")
    ap.add_argument("--timeout-min", type=int, default=90, help="per run; a run that takes longer counts as an agent failure")
    ap.add_argument("--retry-agent-failures", action="store_true", help="also redo runs where the agent itself failed (normally final)")
    ap.add_argument("--recost", action="store_true",
                    help="only recompute tokens and cost of the runs already in --out from their transcripts (no AI call)")
    ap.add_argument("--idle-min", type=float, default=20,
                    help="stop a run as hung after this many minutes with no output and no file change (default 20)")
    ap.add_argument("--allow-unpinned", action="store_true", help="allow a vendor without a fixed model in the main runs")
    ap.add_argument("--config", default=os.path.join(ROOT, "vendors.json"))
    ap.add_argument("--out", default=os.path.join(ROOT, "output", "runs"))
    ap.add_argument("--test", action="store_true", help="only one run per vendor (D0, rep 99), to try the setup")
    ap.add_argument("--check", action="store_true", help="show which tools are installed, then exit")
    ap.add_argument("--dry-run", action="store_true", help="print the plan and exit")
    ap.add_argument("--yes", action="store_true", help="do not ask for confirmation")
    a = ap.parse_args()
    global IDLE_MIN
    IDLE_MIN = a.idle_min
    if a.recost:
        return recost(a.out, json.load(open(a.config, encoding="utf-8")))

    cfg = load_vendors(a.config)
    bad = [v for v in a.vendors if v not in cfg]
    if bad:
        sys.exit(f"Unknown vendor(s) {bad}. Known: {sorted(cfg)}")
    if a.check:
        check_tools(a.vendors, cfg); return
    data = {}
    for d in a.datasets:
        p = os.path.join(ROOT, "data", f"cells_{d}.csv")
        if not os.path.exists(p):
            sys.exit(f"{p} not found. Run: python code/simulate_data.py {p} --seed {DATA_SEEDS.get(d, '<seed>')}")
        data[d] = p
    jobs = {}
    for v in a.vendors:
        if a.test:
            lst = [dict(run_id=f"{v}_test_D0_99", vendor=v, wave="test", dataset="D0", rep=99, data=data.get("D0") or os.path.join(ROOT, "data", "cells_D0.csv"))]
        else:
            lst = [dict(run_id=f"{v}_{a.wave}_{d}_{k:02d}", vendor=v, wave=a.wave, dataset=d, rep=k, data=data[d])
                   for k in range(1, a.reps + 1) for d in a.datasets]
        jobs[v] = lst if a.test else [j for j in lst if not is_done(a.out, j["run_id"], a.retry_agent_failures)]
        n_all = len(lst)
        model = cfg[v].get("model") or "tool default (NOT pinned)"
        print(f"{v:18s} {n_all} runs, {n_all - len(jobs[v])} already done, {len(jobs[v])} to run; model {model}; {min(a.parallel, cfg[v].get('max_parallel', a.parallel))} at a time")
    total = sum(len(j) for j in jobs.values())
    unpinned = [v for v in a.vendors if jobs[v] and not cfg[v].get("model")]
    if unpinned and not a.test and not a.allow_unpinned and not a.dry_run:
        sys.exit(f"No fixed model for {unpinned} in vendors.json. The main runs must all use the same model version: "
                 "fill in 'model' (the test run's agent_meta.json shows which model the tool used).")
    if a.dry_run or total == 0:
        if total:
            print("First runs:", " ".join(j["run_id"] for v in jobs for j in jobs[v][:3]), "...")
        return
    exes = {}
    for v in a.vendors:
        if jobs[v]:
            miss = [e for e in cfg[v].get("needs_env", []) if not KEYS.get(e)]
            if miss:
                sys.exit(f"Vendor {v} needs {miss}: add a line like {miss[0]}=... to {env_file_path()}. Setup: {cfg[v].get('setup', '')}")
            exes[v] = shutil.which(cfg[v]["exe"])
            if not exes[v]:
                sys.exit(f"{cfg[v]['exe']} not found for vendor {v}. Setup: {cfg[v].get('setup', '')}")
    if not a.yes:
        ans = input(f"This starts {total} AI agent runs ({', '.join(f'{v}: {len(j)}' for v, j in jobs.items() if j)}), "
                    "which uses your plans or API credit. Type yes to continue: ")
        if ans.strip().lower() not in ("yes", "y"):
            sys.exit("Stopped; nothing was run.")

    os.makedirs(a.out, exist_ok=True)
    env_info = environment_info()
    versions = {v: tool_version(exes[v], cfg[v]) for v in exes}
    for v in exes:                      # e.g. Ollama: record the exact weights ID of a local model
        cmd = cfg[v].get("model_digest_cmd")
        if cmd and shutil.which(cmd[0]):
            try:
                outp = subprocess.run(cmd, capture_output=True, text=True, timeout=60).stdout
                line = next((l for l in outp.splitlines() if cfg[v].get("model") and cfg[v]["model"] in l), "")
                versions[v] += f" | model digest: {' '.join(line.split()[:2]) or 'model not found'}"
            except Exception as e:
                versions[v] += f" | model digest: error {e}"
    env_info["tools"] = versions
    json.dump(env_info, open(os.path.join(a.out, f"environment_{a.wave if not a.test else 'test'}_{dt.date.today()}.json"), "w"), indent=2)
    scratch = tempfile.mkdtemp(prefix="agent_runs_")
    base_env, env_file = v1.make_env(scratch, sys.executable)
    base_env = clean_env(base_env)
    base_env.update(NO_CONDA_BASE)
    v1.preflight(sys.executable, base_env, env_file)
    env_info["agent_shells"] = check_agent_shells(base_env)
    json.dump(env_info, open(os.path.join(a.out, f"environment_{a.wave if not a.test else 'test'}_{dt.date.today()}.json"), "w"), indent=2)
    for v, ver in versions.items():
        print(f"  {v}: {ver}")
    print(f"Each agent works in its own new folder {os.path.join(WORK_ROOT, 'cells_*')}; results go to {a.out}")

    results, no_credit = [], {}
    def vendor_queue(v):
        stop = threading.Event()
        def guarded(j):
            if stop.is_set() or ABORT.is_set():
                return None                                 # vendor out of credit: do not start more runs
            m = one_run(j, cfg[v], exes[v], versions[v], base_env, scratch, a.out, a.timeout_min, env_info)
            if m.get("outcome_reason") in ("credit", "key or model access", "tool setup"):
                stop.set()                                  # at once, so the next queued run does not start
            return m
        with ThreadPoolExecutor(min(a.parallel, cfg[v].get("max_parallel", a.parallel))) as ex:
            futs = [ex.submit(guarded, j) for j in jobs[v]]
            for f in futs:
                try:
                    m = f.result()
                except Exception as e:                      # never let one broken run stop the queue
                    say(f"  [{v}] run crashed in the runner: {e}"); continue
                if m is None:
                    continue
                if m.get("outcome_reason") in ("key or model access", "tool setup") and v not in no_credit:
                    no_credit[v] = "key"
                    say(f"  [{v}] {'API KEY / MODEL / ACCOUNT' if m['outcome_reason'] != 'tool setup' else 'TOOL SETUP'} PROBLEM: {m.get('error_excerpt')}\n"
                        f"  [{v}] (details: output/runs/run_{m['run']}/stderr.txt and transcript.jsonl) "
                        f"Stopping {v}; the other vendors continue. Fix the key in {env_file_path()} or the model in vendors.json, then run the same command again.")
                if m.get("outcome_reason") == "credit" and v not in no_credit:
                    no_credit[v] = m.get("credit_error")
                    say(f"  [{v}] OUT OF CREDIT (or quota): {m.get('credit_error')}\n"
                        f"  [{v}] Stopping {v}; the other vendors continue. Top up {cfg[v].get('account', 'the ' + v + ' account')}, then run the same command again "
                        "(finished runs are kept; this run and the rest are done then).")
                results.append(m)
                cost = f", ${m['cost_usd']:.2f}" if isinstance(m.get("cost_usd"), (int, float)) else ""
                if m.get("model_mismatch"):
                    say(f"  [{v}] WARNING: {m['run']} asked for {m['model_requested']} but the tool reports {m['models_seen']}")
                say(f"  [{v}] {m['run']} {m['status']} in {m['duration_s']}s, model {m.get('model_reported') or m.get('model') or m.get('model_requested')}{cost}")
                write_manifest(a.out)

    threads = [threading.Thread(target=vendor_queue, args=(v,), daemon=True) for v in a.vendors if jobs[v]]
    for t in threads: t.start()
    try:
        while any(t.is_alive() for t in threads):  # short joins: Ctrl+C works at any moment, also on Windows
            for t in threads:
                t.join(0.5)
    except KeyboardInterrupt:
        ABORT.set()
        n = kill_all_active()
        say(f"\nCtrl+C: stopping. Closed {n} running agent tool(s) and everything they started; no new runs will start.\n"
            "Saving what the stopped runs did (a few seconds; press Ctrl+C again to quit at once) ...")
        try:
            t_end = time.time() + 90
            while any(t.is_alive() for t in threads) and time.time() < t_end:
                kill_all_active()
                for t in threads:
                    t.join(0.5)
        except KeyboardInterrupt:
            kill_all_active()
            os._exit(130)
        write_manifest(a.out)
        print("Stopped by you. Runs that were stopped are kept in output/runs (status 'stopped by you') and will be redone "
              "when you run the same command again; finished runs are kept and not redone.")
        sys.exit(130)
    write_manifest(a.out)
    bad = [m["run"] for m in results if m["status"] != "ok"]
    tot = sum(m["cost_usd"] for m in results if isinstance(m.get("cost_usd"), (int, float)))
    print(f"done. {len(results) - len(bad)}/{len(results)} runs ok; cost this session about ${tot:.2f} (reported or estimated).")
    for v, msg in no_credit.items():
        if msg == "key":
            print(f"KEY/MODEL PROBLEM: {v} stopped. Fix it and run the same command again."); continue
        left = sum(1 for j in jobs[v] if not is_done(a.out, j["run_id"], a.retry_agent_failures))
        print(f"OUT OF CREDIT: {v} stopped with {left} runs not done. Top up {cfg[v].get('account', 'the ' + v + ' account')} and run the same command again.")
    fails = [m["run"] for m in results if m.get("outcome") == "agent_failure"]
    infra = [m["run"] for m in results if m.get("outcome") == "infra_error"]
    if fails:
        print(f"Agent failures (a result of the study, kept and NOT redone): {fails}. See their agent_meta.json and stderr.txt.")
    if infra:
        print(f"Service errors (not the agent's fault): {infra}. Run the same command again later to redo only these; every attempt is kept in output/runs/_attempts.")
    if a.test:
        print("Test runs are kept in output/runs/run_*_test_*; they are not used in the analysis.")


if __name__ == "__main__":
    main()
