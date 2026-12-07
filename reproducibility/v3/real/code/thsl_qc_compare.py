#!/usr/bin/env python3
"""QC (D8 theory searchlight): theory_source.py --qc-models A1,B1 at one window must reproduce the stage-2 C4
searchlight maps (subjects/<S>_megsource.npz, olc/searchlight/{crossnobis,correlation}_{A1,B1}) at that window.
Writes real/qc/theory_source_qc_<S>.json. Usage: thsl_qc_compare.py SUBJ WINDOW_INDEX"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import load_config, md5_file, utc_now, write_json  # noqa: E402

S, w = sys.argv[1], int(sys.argv[2])
cfg = load_config()
res = Path(cfg['real']) / 'results'
qc_f = res / 'theory' / f'{S}_theory_megsource_sl_QC.npz'
st_f = res / 'subjects' / f'{S}_megsource.npz'
q, s = np.load(qc_f, allow_pickle=True), np.load(st_f, allow_pickle=True)
out = dict(time_utc=utc_now(), subject=S, window_index=w, qc_file=str(qc_f), qc_md5=md5_file(qc_f), stage2_file=str(st_f),
           stage2_md5=md5_file(st_f), comparisons={})
ok = True
for d in ('crossnobis', 'correlation'):
    for m in ('A1', 'B1'):
        a = np.asarray(q[f'olc__searchlight__{d}_{m}'], float)[:, 0]
        b = np.asarray(s[f'olc__searchlight__{d}_{m}'], float)[:, w]
        diff = float(np.nanmax(np.abs(a - b)))
        same_nan = bool(np.array_equal(np.isnan(a), np.isnan(b)))
        out['comparisons'][f'{d}_{m}'] = dict(max_abs_diff=diff, nan_pattern_equal=same_nan, n_centres=int(a.size))
        ok &= same_nan and diff < 1e-5
out['pass'] = bool(ok)
write_json(Path(cfg['real']) / 'qc' / f'theory_source_qc_{S}.json', out)
print(json.dumps(out['comparisons'], indent=1), 'PASS' if ok else 'FAIL')
sys.exit(0 if ok else 1)
