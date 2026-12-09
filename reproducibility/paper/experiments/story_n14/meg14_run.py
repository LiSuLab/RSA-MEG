#!/usr/bin/env python3
"""meg14_run.py -- runs one frozen real-data script for the E6/E7 MEG extension without changing any frozen file
(PI decision 2026-12-09; lead decision (b): exact sign-flip enumeration at N = 14). EXEC-PIPE.

Usage: python -I -B meg14_run.py JOB SCRIPT [args...]
  SCRIPT is a frozen script in $V/real/code or $V/real/q2mod/code (path checked).
Runtime changes only (nothing is written into the frozen trees):
  * common.CONFIG_PATH -> $V/real_meg14/config_real_meg14.json (meg_sensor + E6, E7; real -> real_meg14;
    cluster.exhaustive_max_n = 14);
  * stats_real defaults max_exhaustive 13 -> 14 (sign_matrix, signflip_one_sided, cluster_test_1d,
    cluster_test_graph) and fusion_core.signflip_two_sided 13 -> 14, so every sign-flip test stays exact at N = 14
    (the original defaults are asserted first);
  * Exp C (q2mod): q2common.REAL / Q2 / RESULTS / STATUS -> real_meg14 and real_meg14/q2mod/...;
    c16_subject.EXPECTED_FUSION and c16_group.FUSION -> the listeners in meg_sensor and eeg_sensor (8).
The models plan in force comes from the environment as in the frozen launchers (WC_MODELS_FROZEN: plan-v1 pin for
the stage-2/3 jobs; unset for theory_models, plan v2); q2mod scripts set it themselves (q2common.setup_v3).
Writes $V/real_meg14/status/WRAP_<JOB>.json: wrapper, script, config and every imported frozen module with md5,
the patched values, argv, WC_MODELS_FROZEN, start/end UTC and the exit state.
"""
import sys
sys.dont_write_bytecode = True
import datetime  # noqa: E402
import hashlib  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import runpy  # noqa: E402
from pathlib import Path  # noqa: E402

R = Path(__import__("os").environ["RSA_MEEG_ROOT"])
V = R / 'revision_20261204_v3'
NEW = V / 'real_meg14'
CFG = NEW / 'config_real_meg14.json'
V3CODE = V / 'real' / 'code'
Q2CODE = V / 'real' / 'q2mod' / 'code'
CAP = 14


def md5(p, chunk=1 << 22):
    h = hashlib.md5()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(chunk), b''):
            h.update(b)
    return h.hexdigest()


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def main():
    job, script, args = sys.argv[1], Path(sys.argv[2]).resolve(), sys.argv[3:]
    if script.parent not in (V3CODE, Q2CODE):
        raise SystemExit(f'not a frozen real-data script: {script}')
    rec = dict(job=job, wrapper=str(Path(__file__).resolve()), wrapper_md5=md5(Path(__file__).resolve()),
               script=str(script), script_md5=md5(script), args=args, config=str(CFG), config_md5=md5(CFG),
               WC_MODELS_FROZEN=os.environ.get('WC_MODELS_FROZEN'), start_utc=now(), patched={})
    cfg = json.loads(CFG.read_text())
    fusion = [s for s in cfg['cohorts']['meg_sensor'] if s in cfg['cohorts']['eeg_sensor']]
    sys.path.insert(0, str(V3CODE))
    import common
    common.CONFIG_PATH = CFG
    rec['patched']['common.CONFIG_PATH'] = str(CFG)
    import stats_real as st
    exp = {'sign_matrix': (13, 10000, 0), 'signflip_one_sided': (13,), 'cluster_test_1d': (0.05, 13),
           'cluster_test_graph': (0.05, 13, False)}
    for fn, d in exp.items():
        f = getattr(st, fn)
        if f.__defaults__ != d:
            raise SystemExit(f'stats_real.{fn} defaults {f.__defaults__} != expected {d}')
        f.__defaults__ = tuple(CAP if x == 13 else x for x in d)
        rec['patched'][f'stats_real.{fn}.__defaults__'] = [d, f.__defaults__]
    q2 = None
    if script.parent == Q2CODE:
        sys.path.insert(0, str(Q2CODE))
        import q2common as q2
        for k, v in (('REAL', NEW), ('Q2', NEW / 'q2mod'), ('RESULTS', NEW / 'q2mod' / 'results'),
                     ('STATUS', NEW / 'q2mod' / 'status')):
            rec['patched'][f'q2common.{k}'] = [str(getattr(q2, k)), str(v)]
            setattr(q2, k, v)
        import fusion_core
        if fusion_core.signflip_two_sided.__defaults__ != (13,):
            raise SystemExit('fusion_core.signflip_two_sided defaults changed')
        fusion_core.signflip_two_sided.__defaults__ = (CAP,)
        rec['patched']['fusion_core.signflip_two_sided.__defaults__'] = [[13], [CAP]]
    sys.argv = [str(script)] + args
    ok = False
    try:
        if script.name in ('c16_subject.py', 'c16_group.py'):
            m = load_module(script.stem, script)
            attr = 'EXPECTED_FUSION' if script.name == 'c16_subject.py' else 'FUSION'
            rec['patched'][f'{script.stem}.{attr}'] = [list(getattr(m, attr)), fusion]
            setattr(m, attr, list(fusion))
            if script.name == 'c16_subject.py':
                if Path(m.CHANNELS) != NEW / 'q2mod' / 'results' / 'c16' / 'eeg_fps_channels.json':
                    raise SystemExit(f'c16 channel file not redirected: {m.CHANNELS}')
            m.main()
        else:
            runpy.run_path(str(script), run_name='__main__')
        ok = True
    except SystemExit as e:
        ok = e.code in (None, 0)
        rec['system_exit'] = str(e.code)
        if not ok:
            raise
    finally:
        rec['end_utc'] = now()
        rec['ok'] = ok
        rec['frozen_modules'] = {n: dict(path=getattr(m, '__file__', None), md5=md5(m.__file__))
                                 for n, m in sorted(sys.modules.items())
                                 if getattr(m, '__file__', None) and Path(m.__file__).resolve().parent in (V3CODE, Q2CODE)}
        (NEW / 'status').mkdir(parents=True, exist_ok=True)
        (NEW / 'status' / f'WRAP_{job}.json').write_text(json.dumps(rec, indent=1) + '\n')


if __name__ == '__main__':
    main()
