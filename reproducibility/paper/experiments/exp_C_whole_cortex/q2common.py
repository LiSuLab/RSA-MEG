"""Shared helpers for the v4 q2mod real-data executor (DV-C16 Experiment C, DV-C17 Experiment E).

Everything here is new code in $V/real/q2mod/code. The frozen v3 real-data code ($V/real/code) is imported
read-only: callers must set sys.dont_write_bytecode = True before importing anything (no .pyc is written into the
frozen tree), and every launcher runs python with -B as well.

setup_v3(pin) must be called before the first import of a v3 module:
  * pin='v1': WC_MODELS_FROZEN = real/models/pinned/MODELS_FROZEN_plan_v1.json, the byte-identical plan-v1 file the
    v3 stage-2 sensor and source jobs used (DV-C12); the v3 numbers are therefore reproduced with the same plan.
  * pin='v2': the unpinned real/models/MODELS_FROZEN.json (plan v2), as used by the v3 C8 run (DV-C14).
"""
import datetime as _dt
import hashlib
import json
import os
import socket
import sys
from pathlib import Path

import numpy as np

R = Path(__import__("os").environ["RSA_MEEG_ROOT"])
V = R / 'revision_20261204_v3'
REAL = V / 'real'
V3CODE = REAL / 'code'
Q2 = REAL / 'q2mod'
Q2CODE = Q2 / 'code'
RESULTS = Q2 / 'results'
STATUS = Q2 / 'status'
PIN_V1 = REAL / 'models' / 'pinned' / 'MODELS_FROZEN_plan_v1.json'
PLAN_V2 = REAL / 'models' / 'MODELS_FROZEN.json'

# v3 code files whose md5 every q2mod output records (the modules q2mod imports, directly or through them)
V3_FILES_USED = ('common.py', 'rsa_core.py', 'model_layer.py', 'stats_real.py', 'run_subject.py', 'baselines.py',
                 'geometry.py', 'run_source.py', 'epochs_v3.py', 'overlap.py', 'c8_wb.py', 'theory_models.py',
                 'config_real.json')


def setup_v3(pin='v1'):
    if not sys.dont_write_bytecode:
        raise SystemExit('set sys.dont_write_bytecode = True before importing q2common (the v3 tree is read-only)')
    if pin == 'v1':
        os.environ['WC_MODELS_FROZEN'] = str(PIN_V1)
    elif pin == 'v2':
        os.environ.pop('WC_MODELS_FROZEN', None)
    else:
        raise ValueError(pin)
    for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        os.environ.setdefault(k, '1')
    if str(V3CODE) not in sys.path:
        sys.path.insert(1, str(V3CODE))


def md5_file(path, chunk=1 << 20):
    h = hashlib.md5()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(chunk), b''):
            h.update(b)
    return h.hexdigest()


def utc_now():
    return _dt.datetime.now(_dt.timezone.utc).strftime('%Y-%m-%dT%H:%M:%S.%fZ')


def code_md5():
    """md5 of every q2mod code file (the git-free code version) and of the v3 files q2mod uses."""
    own = {str(p.relative_to(Q2CODE)): md5_file(p) for p in sorted(Q2CODE.rglob('*')) if p.is_file() and p.suffix in ('.py', '.sh', '.json')
           and '__pycache__' not in p.parts}
    v3 = {f: md5_file(V3CODE / f) for f in V3_FILES_USED if (V3CODE / f).exists()}
    return own, v3


class Prov:
    def __init__(self, script, inputs=(), n_workers=1, extra=None):
        self.start = utc_now()
        self.script = str(Path(script).resolve())
        self.inputs = [str(p) for p in inputs]
        self.n_workers = int(n_workers)
        self.extra = dict(extra or {})

    def add(self, *paths):
        self.inputs.extend(str(p) for p in paths)

    def finish(self):
        own, v3 = code_md5()
        fz = os.environ.get('WC_MODELS_FROZEN') or str(PLAN_V2)
        inp = {}
        for p in sorted(set(self.inputs + [fz])):
            inp[p] = md5_file(p) if Path(p).is_file() else 'NOT_A_FILE'
        return dict(script=self.script, script_md5=md5_file(self.script), q2mod_code_md5=own, v3_code_md5=v3,
                    frozen_model_file=fz, input_md5=inp, start_utc=self.start, end_utc=utc_now(), host=socket.gethostname(),
                    n_workers=self.n_workers, pid=os.getpid(), python=sys.version.split()[0], numpy=np.__version__,
                    omp_threads=os.environ.get('OMP_NUM_THREADS'), **self.extra)


def _json_default(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.floating):
        return float(x)
    if isinstance(x, np.bool_):
        return bool(x)
    if isinstance(x, Path):
        return str(x)
    raise TypeError(type(x))


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=1, default=_json_default))
    os.replace(tmp, path)


def save_npz(path, prov, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp.npz')
    np.savez_compressed(tmp, provenance_json=np.array(json.dumps(prov, default=_json_default)), **arrays)
    os.replace(tmp, path)


def assert_inside_q2(path):
    """Every q2mod output must lie under $V/real/q2mod (hard rule 2)."""
    p = Path(path).resolve()
    if Q2.resolve() not in p.parents:
        raise SystemExit(f'refusing to write outside {Q2}: {p}')
    return p
