#!/usr/bin/env python3
"""meg14_facts.py -- re-runs the two frozen model-free QC extractions of the v3 real-data tree on the E6/E7 MEG
extension tree $V/real_meg14, without changing any frozen file (PI decision 2026-12-09). EXEC-PIPE.

Usage: python -I -B meg14_facts.py {dvc13|story}
  dvc13  runs $V/real/qc/dvc13_diag_presence.py (frozen, md5 checked) unchanged with runpy, after pointing
         common.CONFIG_PATH at $V/real_meg14/config_real_meg14.json; arguments as in the frozen run (N = 200
         permutations), output $V/real_meg14/qc/dvc13_diag_presence.json.
  story  executes $V/real/qc/extract_story_pipeline_facts.py (frozen, md5 checked) with exactly two literal path
         substitutions applied in memory, each asserted to occur once:
           "V + '/real/cache/E*_epochs_meta.json'"   -> "V + '/real_meg14/cache/E*_epochs_meta.json'"
           "dst = V + '/real/qc/story_pipeline_facts.json'" -> "dst = V + '/real_meg14/qc/story_pipeline_facts.json'"
         Everything else (software facts, the overlap-lambda summary) runs as written.
Writes $V/real_meg14/status/FACTS_<job>.json with script/wrapper/config md5, the substitutions, start/end UTC.
"""
import sys
sys.dont_write_bytecode = True
import datetime  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import runpy  # noqa: E402
from pathlib import Path  # noqa: E402

R = Path(__import__("os").environ["RSA_MEEG_ROOT"])
V = R / 'revision_20261204_v3'
NEW = V / 'real_meg14'
CFG = NEW / 'config_real_meg14.json'
DVC13 = V / 'real' / 'qc' / 'dvc13_diag_presence.py'
STORY = V / 'real' / 'qc' / 'extract_story_pipeline_facts.py'
MD5 = {DVC13: '536a89aaadece9f9896def1ddc5dc19c', STORY: '5e2d10e583c49d055932426ed7ff6891'}
SUBS = (("V + '/real/cache/E*_epochs_meta.json'", "V + '/real_meg14/cache/E*_epochs_meta.json'"),
        ("dst = V + '/real/qc/story_pipeline_facts.json'", "dst = V + '/real_meg14/qc/story_pipeline_facts.json'"))


def md5(p):
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def main():
    job = sys.argv[1]
    script = {'dvc13': DVC13, 'story': STORY}[job]
    if md5(script) != MD5[script]:
        raise SystemExit(f'frozen script changed: {script}')
    rec = dict(job=job, wrapper=str(Path(__file__).resolve()), wrapper_md5=md5(Path(__file__).resolve()),
               script=str(script), script_md5=md5(script), config=str(CFG), config_md5=md5(CFG),
               WC_MODELS_FROZEN=os.environ.get('WC_MODELS_FROZEN'), start_utc=now())
    (NEW / 'qc').mkdir(exist_ok=True)
    if job == 'dvc13':
        out = NEW / 'qc' / 'dvc13_diag_presence.json'
        sys.path.insert(0, str(V / 'real' / 'code'))
        import common
        common.CONFIG_PATH = CFG
        rec['patched'] = {'common.CONFIG_PATH': str(CFG)}
        sys.argv = [str(script), '200', str(out)]
        rec['argv'] = sys.argv[1:]
        runpy.run_path(str(script), run_name='__main__')
    else:
        out = NEW / 'qc' / 'story_pipeline_facts.json'
        src = script.read_text()
        for a, b in SUBS:
            if src.count(a) != 1:
                raise SystemExit(f'substitution target not found exactly once: {a}')
            src = src.replace(a, b)
        rec['substitutions'] = [list(x) for x in SUBS]
        exec(compile(src, str(script) + ' [meg14 paths]', 'exec'), {'__name__': '__main__'})
    rec.update(output=str(out), output_md5=md5(out), end_utc=now(), ok=True)
    (NEW / 'status' / f'FACTS_{job}.json').write_text(json.dumps(rec, indent=1) + '\n')
    print(json.dumps({k: rec[k] for k in ('job', 'output', 'output_md5', 'ok')}))


if __name__ == '__main__':
    main()
