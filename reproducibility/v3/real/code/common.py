"""Shared helpers for W-C real-data code (config, provenance, status files, windows).

Every result file written by W-C carries provenance (spec R1): script path, script md5,
input md5s, start/end time, host, n_workers.
"""
import datetime as _dt
import hashlib
import json
import os
import socket
import sys
from pathlib import Path

import numpy as np

CODE_DIR = Path(__file__).resolve().parent
CONFIG_PATH = CODE_DIR / 'config_real.json'


def load_config(path=None, merge_plan=True):
    p = Path(path) if path else CONFIG_PATH
    cfg = json.loads(p.read_text())
    cfg['_config_path'] = str(p)
    cfg['_config_md5'] = md5_file(p)
    if merge_plan:  # model-dependent choices come from MODELS_FROZEN.json -> analysis_plan (model_layer.py)
        import model_layer
        model_layer.merge(cfg)
    return cfg


def md5_file(path, chunk=1 << 20):
    h = hashlib.md5()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(chunk), b''):
            h.update(b)
    return h.hexdigest()


def md5_array(a):
    a = np.ascontiguousarray(a)
    h = hashlib.md5()
    h.update(str(a.dtype).encode())
    h.update(str(a.shape).encode())
    h.update(a.tobytes())
    return h.hexdigest()


def utc_now():
    return _dt.datetime.now(_dt.timezone.utc).strftime('%Y-%m-%dT%H:%M:%S.%fZ')


class Provenance:
    """Collect provenance for one result file."""

    def __init__(self, script, inputs=(), n_workers=1, extra=None):
        self.start = utc_now()
        self.script = str(Path(script).resolve())
        self.inputs = [str(p) for p in inputs]
        self.n_workers = int(n_workers)
        self.extra = dict(extra or {})

    def add_inputs(self, paths):
        self.inputs.extend(str(p) for p in paths)

    def finish(self):
        code_md5 = {p.name: md5_file(p) for p in sorted(CODE_DIR.glob('*.py'))}
        code_md5['config_real.json'] = md5_file(CONFIG_PATH)
        try:  # the frozen model file (analysis plan) in force, recorded in every result file
            fz = Path(os.environ.get('WC_MODELS_FROZEN') or Path(json.loads(CONFIG_PATH.read_text())['real']) / 'models' / 'MODELS_FROZEN.json')
            if fz.is_file():
                self.inputs.append(str(fz))
        except (OSError, KeyError, ValueError):  # pragma: no cover
            pass
        inp = {}
        for p in sorted(set(self.inputs)):
            try:
                inp[p] = md5_file(p) if Path(p).is_file() else 'NOT_A_FILE'
            except OSError as e:  # pragma: no cover
                inp[p] = f'ERROR {e}'
        return dict(script=self.script, script_md5=md5_file(self.script), code_md5=code_md5,
                    input_md5=inp, start_utc=self.start, end_utc=utc_now(), host=socket.gethostname(),
                    n_workers=self.n_workers, python=sys.version.split()[0],
                    numpy=np.__version__, pid=os.getpid(), **self.extra)


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2, default=_json_default))
    os.replace(tmp, path)


def _json_default(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    if isinstance(x, Path):
        return str(x)
    raise TypeError(type(x))


def save_npz(path, provenance, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp.npz')
    np.savez_compressed(tmp, provenance_json=np.array(json.dumps(provenance, default=_json_default)), **arrays)
    os.replace(tmp, path)


def windows(cfg, sfreq=None, tmin=None):
    """Analysis windows. Returns list of dicts with start/stop ms and sample slices
    relative to an epoch starting at analysis_tmin."""
    w = cfg['windows']
    sfreq = sfreq or cfg['epochs']['sfreq']
    tmin = cfg['epochs']['analysis_tmin'] if tmin is None else tmin
    out = []
    s = w['start_ms']
    while s + w['width_ms'] <= w['stop_ms'] + 1e-9:
        i0 = int(round((s / 1000.0 - tmin) * sfreq))
        n = int(round(w['width_ms'] / 1000.0 * sfreq))
        out.append(dict(start_ms=s, stop_ms=s + w['width_ms'], centre_ms=s + w['width_ms'] / 2.0,
                        i0=i0, i1=i0 + n))
        s += w['step_ms']
    return out


def window_indices_inside(wins, lo_ms, hi_ms):
    """Indices of windows whose full span lies inside [lo_ms, hi_ms]."""
    return [k for k, w in enumerate(wins) if w['start_ms'] >= lo_ms - 1e-9 and w['stop_ms'] <= hi_ms + 1e-9]


def status(cfg, kind, job, **fields):
    d = Path(cfg['v3']) / 'status'
    d.mkdir(parents=True, exist_ok=True)
    write_json(d / f'{kind}_{job}.json', dict(job=job, time_utc=utc_now(), host=socket.gethostname(),
                                               pid=os.getpid(), **fields))


def set_single_thread_env():
    for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
              'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        os.environ.setdefault(k, '1')
