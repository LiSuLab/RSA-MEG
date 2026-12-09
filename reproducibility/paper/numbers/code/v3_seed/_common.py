"""Shared helpers for W-A local-integrity scripts (provenance, paths, thread caps).

Every output written by a W-A script carries a provenance block built here:
script path + md5, input files + md5, start/end time, host, n_workers.
"""
import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path

# R3: at most 2 cores locally. Set before numpy is imported by callers.
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "2")

ROOT = Path(__import__("os").environ["RSA_MEEG_NUMBERS_ROOT"])
RESULTS = ROOT / "results"
SCRIPTS_V2 = ROOT / "scripts"
OUT = ROOT / "v3" / "local_integrity"
CODE = OUT / "code"
TABLES = OUT / "tables"
FIGS = OUT / "figs"
V2_COPIES = CODE / "v2_script_copies"
N_WORKERS = 1  # all W-A scripts are single-process


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class Provenance:
    """Collects input files and timing for one script run."""

    def __init__(self, script_file):
        self.script = Path(script_file).resolve()
        self.t0 = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        self.inputs = {}

    def add_input(self, path):
        p = Path(path).resolve()
        if str(p) not in self.inputs:
            self.inputs[str(p)] = md5(p)
        return p

    def block(self):
        return {
            "script": str(self.script),
            "script_md5": md5(self.script),
            "common_md5": md5(Path(__file__).resolve()),
            "inputs": dict(self.inputs),
            "started": self.t0,
            "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "host": platform.node(),
            "python": sys.version.split()[0],
            "n_workers": N_WORKERS,
            "thread_caps": {k: os.environ.get(k) for k in (
                "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS")},
        }


def dump_json(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=1, ensure_ascii=False, default=_default)
        f.write("\n")


def _default(o):
    try:
        import numpy as np
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.floating):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, np.bool_):
            return bool(o)
    except ImportError:
        pass
    if isinstance(o, Path):
        return str(o)
    raise TypeError(type(o))


def get_path(obj, keypath):
    """Resolve a '/'-separated key path in nested dict/list JSON."""
    cur = obj
    for k in keypath.split("/"):
        if isinstance(cur, list):
            cur = cur[int(k)]
        else:
            cur = cur[k]
    return cur
