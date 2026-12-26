"""Seed shim for the seed-vs-agent pilot (loaded automatically by Python when this folder is on PYTHONPATH).

When the environment variable PILOT_SEED_OFFSET is set to an integer s > 0, every *integer* random seed
that an unmodified analysis script passes to numpy / scikit-learn / scipy / pandas is replaced by a new
integer derived from (original seed, s). Seed 0 means "leave everything as the agent wrote it".

So the agent's code, data and every analysis decision stay exactly the same; only the random numbers
(CV fold assignment, random-forest bootstraps, bootstrap CIs, ...) change. Different original seeds
inside one script stay different (e.g. random_state=r for r in range(10) still gives 10 distinct seeds).

How it works: np.random.RandomState, np.random.default_rng and np.random.seed are wrapped. scikit-learn
(check_random_state), scipy and pandas all build their generators through these, so `random_state=0`
anywhere ends up remapped. Python's own `random` module is wrapped too. Worker processes started by
joblib inherit PYTHONPATH and the variable, so they are remapped the same way.
Every remapped seed is counted and written to _seed_hits_<pid>.json in the working directory, so the
runner can check that a script really was affected.
"""
import os

_S = os.environ.get("PILOT_SEED_OFFSET", "").strip()
if _S not in ("", "0"):
    import atexit, json, numbers
    import numpy as _np

    _S = int(_S)
    _hits = {"n": 0}
    _orig_RS = _np.random.RandomState
    _orig_default_rng = _np.random.default_rng
    _orig_seed = _np.random.seed

    def _remap(x):
        if isinstance(x, bool) or not isinstance(x, numbers.Integral):
            return x
        _hits["n"] += 1
        return int(_np.random.SeedSequence([int(x) % (2**32), _S, 7919]).generate_state(1)[0])

    class _RSMeta(type):
        # keep isinstance(..., np.random.RandomState) true for generators made before/without the shim
        def __instancecheck__(cls, obj):
            return isinstance(obj, _orig_RS)

        def __subclasscheck__(cls, sub):
            return issubclass(sub, _orig_RS)

    class RandomState(_orig_RS, metaclass=_RSMeta):
        def __init__(self, seed=None):
            super().__init__(_remap(seed))

    def default_rng(seed=None):
        return _orig_default_rng(_remap(seed))

    def seed(seed=None):
        return _orig_seed(_remap(seed))

    RandomState.__module__ = "numpy.random"
    _np.random.RandomState = RandomState
    _np.random.default_rng = default_rng
    _np.random.seed = seed

    import random as _random
    _orig_pyseed = _random.Random.seed

    def _pyseed(self, a=None, version=2):
        return _orig_pyseed(self, _remap(a), version)

    _random.Random.seed = _pyseed
    _random.seed = lambda a=None, version=2: _pyseed(_random._inst, a, version)

    def _dump():
        try:
            with open(f"_seed_hits_{os.getpid()}.json", "w") as fh:
                json.dump({"pid": os.getpid(), "offset": _S, "remapped_seeds": _hits["n"]}, fh)
        except OSError:
            pass

    atexit.register(_dump)
