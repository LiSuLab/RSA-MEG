"""Shared helpers for the W-B simulation (paths, config, seeds, provenance, status files).

Spec: V3_EXECUTION_SPEC.md sections 1 (R1, R2) and 3.
"""
import os

# BLAS/OMP threads = 1 per process (spec R2). Must be set before numpy import.
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import hashlib
import json
import socket
import subprocess
import sys
import time
import zlib
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

CODE_DIR = Path(__file__).resolve().parents[1]
CONFIG_PATH = CODE_DIR / "sim_config.json"


def load_config():
    return json.loads(CONFIG_PATH.read_text())


CFG = load_config()
R = Path(CFG["paths"]["R"])
OPS = R / CFG["paths"]["operators"]
HMS = R / CFG["paths"]["head_models"]
SUBJECTS_DIR = R / CFG["paths"]["subjects_dir"]
V3 = R / CFG["paths"]["v3"]
SIM = R / CFG["paths"]["sim"]
CACHE = SIM / "cache"
RESULTS = SIM / "results"
NULLDIR = SIM / "null"
RUNS = SIM / "runs"
PILOT = SIM / "pilot"
FIGQC = SIM / "figures_qc"
LOGS = V3 / "logs"
STATUS = V3 / "status"

for _d in (CACHE, RESULTS, NULLDIR, RUNS, PILOT, FIGQC, LOGS, STATUS):
    _d.mkdir(parents=True, exist_ok=True)


def utcnow():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def md5_file(path, chunk=1 << 20):
    h = hashlib.md5()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def provenance(script_path, inputs=(), n_workers=1, start=None, extra=None):
    """Provenance block required by spec R1 for every result file."""
    script_path = Path(script_path).resolve()
    lib_md5 = {p.name: md5_file(p) for p in sorted((CODE_DIR / "simlib").glob("*.py"))}
    prov = {
        "script": str(script_path),
        "script_md5": md5_file(script_path),
        "simlib_md5": lib_md5,
        "config_md5": md5_file(CONFIG_PATH),
        "inputs_md5": {str(p): md5_file(p) for p in inputs if Path(p).exists()},
        "start_utc": start,
        "end_utc": utcnow(),
        "host": socket.gethostname(),
        "n_workers": int(n_workers),
        "python": sys.version.split()[0],
        "numpy": np.__version__,
    }
    try:
        import mne
        import scipy
        prov["mne"] = mne.__version__
        prov["scipy"] = scipy.__version__
    except Exception:
        pass
    if extra:
        prov.update(extra)
    return prov


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=_json_default))
    os.replace(tmp, path)


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(type(o))


def save_npz_atomic(path, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(".tmp_" + path.name)      # hidden name: never matched by the n*.npz / r*.npz globs (FIX-A3)
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


def stable_int(*parts):
    """Deterministic 32-bit integer from strings/ints (used to build seeds)."""
    s = "|".join(str(p) for p in parts)
    return zlib.crc32(s.encode()) & 0x7FFFFFFF


def rng_for(*parts):
    """Seeded generator: SeedSequence([seed_master, crc32(parts)]). Seeds are logged by callers."""
    seed = [int(CFG["seed_master"]), stable_int(*parts)]
    return np.random.default_rng(seed), seed


def status_running(job, pid, cmd, expected_h, extra=None):
    obj = {"job": job, "pid": int(pid), "start_utc": utcnow(), "command": cmd,
           "expected_duration_h": expected_h, "host": socket.gethostname()}
    if extra:
        obj.update(extra)
    write_json(STATUS / f"RUNNING_{job}.json", obj)


def status_done(job, exit_code, outputs, extra=None):
    obj = {"job": job, "end_utc": utcnow(), "exit_code": int(exit_code), "outputs": outputs}
    if extra:
        obj.update(extra)
    write_json(STATUS / f"DONE_{job}.json", obj)
    run = STATUS / f"RUNNING_{job}.json"
    if run.exists():
        run.unlink()


def loadavg():
    out = subprocess.run(["sysctl", "-n", "vm.loadavg"], capture_output=True, text=True).stdout
    vals = [float(x) for x in out.replace("{", "").replace("}", "").split()]
    return vals


def free_mem_pct():
    out = subprocess.run(["memory_pressure"], capture_output=True, text=True).stdout
    for line in out.splitlines():
        if "free percentage" in line:
            return float(line.split(":")[-1].strip().rstrip("%"))
    return float("nan")


def choose_workers(requested):
    """Spec R2: if 1-min load > 26 or free memory < 40%, halve the workers. Cap at 12."""
    requested = min(int(requested), int(CFG["compute"]["max_workers"]))
    la = loadavg()[0]
    fm = free_mem_pct()
    n = requested
    if la > CFG["compute"]["load_halve_threshold"] or (fm == fm and fm < CFG["compute"]["free_mem_halve_pct"]):
        n = max(1, requested // 2)
    return n, {"loadavg_1min": la, "free_mem_pct": fm, "requested": requested, "used": n}


def ps_snapshot(tag):
    out = subprocess.run(["ps", "-Ao", "pid,ppid,user,lstart,%cpu,rss,command"], capture_output=True, text=True).stdout
    (LOGS / f"ps_{tag}.txt").write_text(out)


def log(msg):
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


class Timer:
    def __init__(self):
        self.t = {}

    def __call__(self, key):
        return _TimerCtx(self, key)


class _TimerCtx:
    def __init__(self, parent, key):
        self.p, self.k = parent, key

    def __enter__(self):
        self.t0 = time.perf_counter()

    def __exit__(self, *a):
        self.p.t[self.k] = self.p.t.get(self.k, 0.0) + time.perf_counter() - self.t0
