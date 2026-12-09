"""Experiment A (DV-B13) / B (DV-B14): shared constants, paths, seeds, provenance and status helpers.

The frozen v3 simulation code ($V/sim/code, incl. simlib/) is imported read-only and never modified.
Everything this experiment writes lives under $V/sim/q2mod/.
"""
import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import sys
import json

# never write bytecode next to the frozen v3 code ($V/sim/code): set before any v3 import; the environment variable is
# inherited by the joblib/loky worker processes (which do not inherit the -B flag)
sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
import hashlib
import socket
import zlib
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

R = Path(__import__("os").environ["RSA_MEEG_ROOT"])
V = R / "revision_20261204_v3"
V3_CODE = V / "sim" / "code"
V3_CACHE = V / "sim" / "cache"
V3_RESULTS = V / "sim" / "results"
Q2 = V / "sim" / "q2mod"
CODE = Q2 / "code"
CACHE = Q2 / "cache"
RESULTS = Q2 / "results"
STATUS = Q2 / "status"
LOGS = Q2 / "logs"
NULLDIR = Q2 / "null"
RUNDIR = Q2 / "runs"
QCDIR = Q2 / "qc"
APPENDIX = Q2 / "APPENDIX_DV-B13_B14.json"

if str(V3_CODE) not in sys.path:
    sys.path.insert(0, str(V3_CODE))

# ------------------------------------------------------------------ frozen design (plan v4 section 3, Experiment A)
HEADS = ["E1", "E9", "E10", "E18"]                    # all head models with both MEG and EEG caches
SITES = ["HG", "STG", "IFG"]
PATCH_RADIUS = 15
CODES = ["uniform", "heterogeneous", "mixed", "pure_pattern"]   # v3 order (sim_config.json codes.list)
AMP_FACTORS = [1, 2, 4]                               # x Q_E2 of results/snr_levels.json (power x1, x4, x16)
R_MAX = 50
R_MIN = 25
N_REPS = 8
N_COND = 64
SL_RADIUS = 20.0                                      # v3 searchlight radius (mm)
KERNEL = "MNE"                                        # v3 main kernel; joint = MNE operator on MEG+EEG
READOUTS = ["MEG", "EEG", "JOINT", "MEG2", "EEG2"]
SOURCE_METHODS = ["F", "U1", "U2", "M1", "M2d"]       # U2 descriptive
GATE_METHODS = ["F", "U1", "M1", "M2d"]
GATE_KEYS = [f"{ro}|{m}" for ro in READOUTS for m in GATE_METHODS]   # 20 gated keys
LATE_FUSION_KEYS = ["LF|M1"]                          # mean of the MEG and EEG group M1 maps (descriptive)
SENSOR_READOUTS = ["MEG", "EEG", "JOINT", "MEG2", "EEG2", "EEG32", "EEG16"]
SENSOR_STATS = ["U1ch_max", "CN_group"]
EEG_SUBSETS = {"EEG32": 32, "EEG16": 16}
# EEG 32/16 channel lists: the DV-C16 frozen farthest-point lists of the story-data arm (same 64 channel names), shared so
# that simulation and story data use identical montages (lead instruction 2026-12-08)
STORY_SUBSETS_FILE = V / "real" / "q2mod" / "results" / "c16" / "eeg_fps_channels.json"
STORY_SUBSETS_MD5 = "4178abc1f3ef73efbc7a4e22eea620a7"
OPERATOR_OF = {"MEG": "MEG", "EEG": "EEG", "JOINT": "JOINT", "MEG2": "MEG", "EEG2": "EEG"}   # inverse operator per readout
N_NULL_CAL, N_NULL_VAL, N_NULL_CAL_EXTRA, N_NULL_VAL_R2 = 500, 500, 500, 500
THRESHOLD_QUANTILE = 0.95
GATE_ALPHA = 0.05
# Experiment A generation: EEG with a perturbed skull conductivity (inverse keeps MNE's default 0.3/0.006/0.3 S/m)
SIGMA_DEFAULT = (0.3, 0.006, 0.3)
SIGMA_PERTURBED = (0.3, 0.3 / 15.0, 0.3)              # brain:skull:scalp = 1 : 1/15 : 1 (Oostendorp et al. 2000)
# ON (lead decision D1, 2026-12-08, before any null or grid output): the perturbed conductivity defines the EEG field
# PATTERN only; each head's perturbed EEG generation gain matrix (whitened, per nAm) is rescaled by one scalar so that its
# total power (sum of squares over all channels and generation sources) equals that of the default-conductivity forward.
EEG_GEN_GAIN_MATCH = True
CONDUCTIVITY_REFERENCE = ("Oostendorp TF, Delbeke J, Stegeman DF (2000) The conductivity of the human skull: results of "
                          "in vivo and in vitro measurements. IEEE Trans Biomed Eng 47(11):1487-1492. In vitro (fresh "
                          "skull in saline) and in vivo (scalp current injection, two subjects) both gave a skull "
                          "conductivity of about 0.015 S/m and a brain:skull:scalp ratio of about 1 : 1/15 : 1.")
# scoring (plan section 3, "口径")
TRUE_MM, FALSE_MM = 10.0, 20.0
SEED_MASTER = 20261204
SEED_TAG = "q2mod"


def stable_int(*parts):
    return zlib.crc32("|".join(str(p) for p in parts).encode()) & 0x7FFFFFFF


KIND_INT = {"null": 0, "signal": 1, "smoke": 2, "timing": 3}
HEAD_INT = {h: int(h[1:]) for h in HEADS}


def q2_seed(kind, cell_idx, r, head):
    """Fixed-length (6 words) SeedSequence entropy: unique for every (kind, cell, realisation, head); no 31-bit hash
    collisions possible within the experiment (unlike crc32 seed words)."""
    return [SEED_MASTER, stable_int(SEED_TAG), KIND_INT[kind], int(cell_idx), int(r), HEAD_INT[head]]


def q2_rng(kind, cell_idx, r, head):
    s = q2_seed(kind, cell_idx, r, head)
    return np.random.default_rng(s), s


def eeg_gain_match_scale(bg_pert, bg_default):
    """Scalar s with sum((s * bg_pert)^2) = sum(bg_default^2) (float64 sums of the cached float32 matrices)."""
    return float(np.sqrt(np.sum(np.asarray(bg_default, np.float64) ** 2) / np.sum(np.asarray(bg_pert, np.float64) ** 2)))


def gain_pattern_correlation(a, b):
    """Pattern agreement of two gain matrices (channels x sources): Pearson correlation across channels per source
    (median, 5th percentile, minimum) and of the vectorised matrices. Invariant to the gain-match scalar."""
    a = np.asarray(a, np.float64)
    b = np.asarray(b, np.float64)
    ac = a - a.mean(0)
    bc = b - b.mean(0)
    col = np.sum(ac * bc, 0) / np.sqrt(np.sum(ac ** 2, 0) * np.sum(bc ** 2, 0))
    return {"column_corr_median": float(np.median(col)), "column_corr_p05": float(np.percentile(col, 5)),
            "column_corr_min": float(col.min()), "matrix_corr": float(np.corrcoef(a.ravel(), b.ravel())[0, 1])}


def amplitudes_nAm():
    lv = json.loads((V3_RESULTS / "snr_levels.json").read_text())
    q = float(lv["Q_nAm"]["E2"])
    return {f"A{k}": q * k for k in AMP_FACTORS}


def cells():
    """Frozen cell list (index = seed word): site x code x amplitude, all 15 mm patches."""
    out = []
    for site in SITES:
        for code in CODES:
            for k in AMP_FACTORS:
                out.append({"site": site, "code": code, "amp": f"A{k}", "radius": PATCH_RADIUS,
                            "cell_key": f"{site}-{PATCH_RADIUS}_{code}_A{k}"})
    for i, c in enumerate(out):
        c["cell_idx"] = i
    return out


CUT_ORDER = ["never cut: nulls, the 5 readouts, F / U1 / M1, the sensor arm",
             "1. reduce R (realisation-major grid; stop after any complete round; R >= 25)",
             "2. drop the IFG cells (--drop-sites IFG)",
             "3. drop the lowest amplitude (--drop-amps A1)"]


def cells_subset(drop_sites=(), drop_amps=()):
    """Cell list after the frozen cut order (steps 2-3); cell_idx (seed word) is unchanged."""
    return [c for c in cells() if c["site"] not in set(drop_sites) and c["amp"] not in set(drop_amps)]


def parse_drop(s):
    return tuple(x for x in (s or "").split(",") if x)


# ------------------------------------------------------------------ helpers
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


def code_md5():
    return {p.name: md5_file(p) for p in sorted(CODE.glob("*.py")) + sorted(CODE.glob("*.sh"))}


def v3_md5():
    files = sorted((V3_CODE / "simlib").glob("*.py")) + [V3_CODE / "run_sim.py", V3_CODE / "build_cache.py",
                                                         V3_CODE / "evaluate.py", V3_CODE / "sim_config.json"]
    return {str(p.relative_to(V3_CODE)): md5_file(p) for p in files}


def provenance(script, inputs=(), start=None, n_workers=1, extra=None):
    import mne
    import scipy
    prov = {"script": str(Path(script).resolve()), "script_md5": md5_file(script), "code_md5": code_md5(),
            "v3_code_md5_read_only": v3_md5(),
            "inputs_md5": {str(p): md5_file(p) for p in inputs if Path(p).exists()},
            "start_utc": start, "end_utc": utcnow(), "host": socket.gethostname(), "n_workers": int(n_workers),
            "python": sys.version.split()[0], "numpy": np.__version__, "scipy": scipy.__version__, "mne": mne.__version__}
    if extra:
        prov.update(extra)
    return prov


def _json_default(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(type(o))


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(".tmp_" + path.name)
    tmp.write_text(json.dumps(obj, indent=1, default=_json_default))
    os.replace(tmp, path)


def save_npz_atomic(path, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(".tmp_" + path.name)
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


def log(msg):
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


def check_freeze():
    """Nulls and grid run only with the code, caches and v3 files recorded in the frozen appendix."""
    if not APPENDIX.exists():
        raise SystemExit("APPENDIX_DV-B13_B14.json missing: freeze first")
    ap = json.loads(APPENDIX.read_text())
    fz = ap["freeze"]
    md5_rec = (APPENDIX.with_name(APPENDIX.name + ".md5")).read_text().split()[0]
    if md5_file(APPENDIX) != md5_rec:
        raise SystemExit("appendix md5 differs from its .md5 record")
    bad = [k for k, v in fz["code_md5"].items() if not (CODE / k).exists() or md5_file(CODE / k) != v]
    bad += [f"unfrozen code file {k}" for k in sorted(set(code_md5()) - set(fz["code_md5"]))]
    bad += [k for k, v in fz["v3_code_md5_read_only"].items() if md5_file(V3_CODE / k) != v]
    bad += [k for k, v in fz["inputs_md5"].items() if md5_file(Path(k)) != v]
    if bad:
        raise SystemExit(f"frozen files differ: {bad}")


def status_running(job, extra=None):
    obj = {"job": job, "pid": os.getpid(), "start_utc": utcnow(), "host": socket.gethostname(), "argv": sys.argv}
    if extra:
        obj.update(extra)
    write_json(STATUS / f"RUNNING_{job}.json", obj)


def status_done(job, exit_code, extra=None):
    obj = {"job": job, "pid": os.getpid(), "end_utc": utcnow(), "exit_code": int(exit_code)}
    if extra:
        obj.update(extra)
    write_json(STATUS / f"DONE_{job}.json", obj)
    run = STATUS / f"RUNNING_{job}.json"
    if run.exists():
        run.unlink()
