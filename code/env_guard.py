"""Stop with a clear message unless Python and the packages have the recorded versions.

Call check() at the top of a script. The expected versions are in code/study_env.json.
Set the environment variable STUDY_ENV_STRICT=0 to skip the check.
"""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
PKGS = ["numpy", "pandas", "sklearn", "scipy", "statsmodels", "matplotlib"]


def check(quiet=False):
    exp = json.load(open(os.path.join(HERE, "study_env.json"), encoding="utf-8"))
    problems = []
    got = {"python": sys.version.split()[0]}
    for p in PKGS:
        try:
            got[p] = __import__(p).__version__
        except Exception as e:
            got[p] = f"missing ({type(e).__name__})"
    for k, v in got.items():
        if v != exp[k]:
            problems.append(f"{k} is {v}, expected {exp[k]}")
    if problems and os.environ.get("STUDY_ENV_STRICT", "1") != "0":
        sys.exit("\nSTOPPED: this is not the study Python environment, so nothing was run.\n  - " + "\n  - ".join(problems) +
                 "\nInstall the versions in requirements.txt, or set STUDY_ENV_STRICT=0 to run anyway.\n")
    if not quiet:
        print(f"Environment OK: {sys.executable} (Python {got['python']}, sklearn {got['sklearn']}, numpy {got['numpy']})")
    return got


if __name__ == "__main__":
    check()
