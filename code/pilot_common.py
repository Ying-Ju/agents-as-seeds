"""Shared helpers for the study: paths, environment logging, headline-metric lookup."""
import csv, datetime as dt, hashlib, json, os, platform, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
METRICS = ["roc_auc", "pr_auc", "sensitivity", "specificity", "ppv"]
PACKAGES = ["numpy", "pandas", "sklearn", "scipy", "statsmodels", "matplotlib"]
DATA_SEEDS = {"D0": 20261217, "D1": 20261218, "D2": 20261219, "D3": 20261220, "D4": 20261221}   # D0 = the original cells.csv


# ---------------------------------------------------------------- API keys
# All keys live in ONE file: agent_study\.env, next to vendors.json (copy .env.example to .env and fill it in).
# If that file does not exist, %USERPROFILE%\agent_study.env is used; AGENT_STUDY_ENV can point anywhere else.
# Lines look like  NAME=value  ; blank lines and lines starting with # are ignored; quotes, spaces and a BOM are fine.
KEY_NAMES = ["ANTHROPIC_API_KEY", "OPENAI_API_KEY", "GEMINI_API_KEY", "OPENROUTER_API_KEY"]
STRIP_KEYS = KEY_NAMES + ["CODEX_API_KEY", "GOOGLE_API_KEY", "DEEPSEEK_API_KEY"]   # never passed on unless a tool needs it


def env_file_path():
    if os.environ.get("AGENT_STUDY_ENV"):
        return os.environ["AGENT_STUDY_ENV"]
    here, home = os.path.join(ROOT, ".env"), os.path.join(os.path.expanduser("~"), "agent_study.env")
    return here if os.path.exists(here) or not os.path.exists(home) else home


def read_env_file(path=None):
    path = path or env_file_path()
    out = {}
    if not os.path.exists(path):
        return out
    with open(path, encoding="utf-8-sig", errors="replace") as fh:
        for line in fh:
            line = line.strip().lstrip("\ufeff")
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k = k.strip()
            if k.lower().startswith("export "):
                k = k[7:].strip()
            v = v.strip()
            if len(v) >= 2 and v[0] == v[-1] and v[0] in "\"'":
                v = v[1:-1].strip()
            elif " #" in v:
                v = v.split(" #", 1)[0].strip()
            if k and v:
                out[k] = v
    return out


def study_keys():
    """(keys, sources): the file wins over Windows environment variables. sources says where each came from (never the value)."""
    keys, src = {}, {}
    for k in KEY_NAMES:
        if os.environ.get(k):
            keys[k], src[k] = os.environ[k], "Windows environment variable"
    for k, v in read_env_file().items():
        if k in KEY_NAMES:
            keys[k], src[k] = v, env_file_path()
    return keys, src


def clean_env(env):
    """A copy of env without any API key, so a tool or script only gets the keys we hand it explicitly."""
    return {k: v for k, v in env.items() if k.upper() not in STRIP_KEYS}


def redact(text, keys):
    """Remove any key value that a tool might have echoed, before anything is written to disk."""
    if not text:
        return text
    for v in keys.values():
        if v and len(v) >= 8:
            text = text.replace(v, "<API key removed>")
    return text


def claude_env():
    """Environment for the small 'claude -p' helper calls: the Anthropic key from the file if there is one
    (otherwise Claude Code uses however it is signed in). No other vendor's key."""
    env = clean_env(dict(os.environ))
    keys, _ = study_keys()
    if keys.get("ANTHROPIC_API_KEY"):
        env["ANTHROPIC_API_KEY"] = keys["ANTHROPIC_API_KEY"]
    return env


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def environment_info():
    """Machine, OS, Python and package versions (no user names or host names)."""
    info = dict(time=dt.datetime.now().astimezone().isoformat(timespec="seconds"),
                os=platform.platform(), machine=platform.machine(), processor=platform.processor(),
                cpu_count=os.cpu_count(), python=sys.version.split()[0], python_impl=platform.python_implementation())
    for p in PACKAGES:
        try:
            info[p] = __import__(p).__version__
        except Exception:
            info[p] = None
    try:
        import shutil
        c = shutil.which("claude")
        info["claude_cli"] = subprocess.run([c, "--version"], capture_output=True, text=True, timeout=60).stdout.strip() if c else None
    except Exception:
        info["claude_cli"] = None
    return info


def write_environment(out_dir, name="environment.json"):
    os.makedirs(out_dir, exist_ok=True)
    info = environment_info()
    path = os.path.join(out_dir, name)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(info, fh, indent=2)
    return info


def read_keys(path):
    """run -> {metric: results.json key}."""
    with open(path, encoding="utf-8") as fh:
        return {r["run"]: {m: (r.get(m) or "").strip() for m in METRICS} for r in csv.DictReader(fh)}


def lookup(results, key):
    """results[key]; a key with dots (a.b.c) is followed into nested objects if no flat key matches."""
    if not key:
        return None
    if key in results:
        return results[key]
    cur = results
    for part in key.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return None
        cur = cur[part]
    return cur


def headline(results, keys):
    out = {}
    for m in METRICS:
        k = keys.get(m, "")
        v = lookup(results, k)
        out[m] = float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None
    return out


# ---------------------------------------------------------------- filling in a missing specificity
# Some agents report sensitivity and precision but not specificity. When the agent's own numbers pin it
# down exactly, derive it instead of leaving a hole; analyses mark these values as derived.
TN_NAMES = ["tn", "true_negative", "true_negatives", "confusion_tn"]
FP_NAMES = ["fp", "false_positive", "false_positives", "confusion_fp"]


def _num(v):
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None


def class_counts(dataset):
    """(n_diseased, n_normal) of data/cells_<dataset>.csv, or None."""
    p = os.path.join(ROOT, "data", f"cells_{dataset}.csv")
    if not os.path.exists(p):
        return None
    with open(p, newline="", encoding="utf-8") as fh:
        st = [r.get("status") for r in csv.DictReader(fh)]
    return st.count("diseased"), st.count("normal")


def derive_specificity(results, keys, dataset=None):
    """(value, how) for a specificity the agent did not report, or (None, reason)."""
    sk = keys.get("sensitivity", "")
    # same prefix as the sensitivity key, e.g. "test_recall" -> "test_", "pooled_sensitivity" -> "pooled_"
    prefix = ""
    for word in ("sensitivity", "recall"):
        if word in sk:
            prefix = sk.split(word)[0]
            break
    suffix = ""
    for word in ("sensitivity", "recall"):
        if word in sk:
            suffix = sk.split(word, 1)[1]
            break
    # 1. counts in results.json: flat keys with the same prefix, or a nested confusion-matrix object
    for tn_n in TN_NAMES:
        for fp_n in FP_NAMES:
            tn, fp = _num(results.get(prefix + tn_n)), _num(results.get(prefix + fp_n))
            if tn is not None and fp is not None and tn + fp > 0:
                return tn / (tn + fp), f"tn/(tn+fp) from {prefix + tn_n}, {prefix + fp_n}"
    for k, v in results.items():
        if isinstance(v, dict) and "confusion" in k.lower() and not prefix:
            tn = next((_num(v.get(n)) for n in TN_NAMES if _num(v.get(n)) is not None), None)
            fp = next((_num(v.get(n)) for n in FP_NAMES if _num(v.get(n)) is not None), None)
            if tn is not None and fp is not None and tn + fp > 0:
                return tn / (tn + fp), f"tn/(tn+fp) from {k}"
    # 2. sensitivity + precision over ALL cells (not a held-out subset) and the dataset's class counts
    if any(w in (prefix + suffix).lower() for w in ("test", "holdout", "hold_out", "val")):
        return None, "metrics are on a held-out subset of unknown size"
    sens, ppv = _num(lookup(results, sk)), _num(lookup(results, keys.get("ppv", "")))
    cc = class_counts(dataset) if dataset else None
    if sens is None or not ppv or not cc:
        return None, "not enough numbers"
    pos, neg = cc
    tp = sens * pos
    if abs(tp - round(tp)) > 0.02:
        return None, "sensitivity is not a whole number of cells (probably averaged over folds)"
    tp = round(tp)
    fp = tp * (1 - ppv) / ppv
    if abs(fp - round(fp)) > 0.05:
        return None, "precision does not give a whole number of false positives"
    fp = round(fp)
    acc = _num(results.get(prefix + "accuracy" + suffix))
    if acc is not None and abs((tp + neg - fp) / (pos + neg) - acc) > 0.002:
        return None, "derived counts disagree with the reported accuracy"
    return (neg - fp) / neg, f"from sensitivity, precision and {pos}/{neg} cells (TP={tp}, FP={fp})"


def headline_filled(results, keys, dataset=None):
    """headline() plus a derived specificity where the agent left it out. Returns (values, notes)."""
    h = headline(results, keys)
    notes = {}
    if h.get("specificity") is None and h.get("sensitivity") is not None:
        v, how = derive_specificity(results, keys, dataset)
        if v is not None:
            h["specificity"] = v
            notes["specificity"] = "derived: " + how
    return h, notes
