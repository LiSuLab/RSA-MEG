#!/usr/bin/env python3
"""DV-C14: seed census for C8 (S-SIM condition 2). Every C8 seed integer (simlib.common.stable_int of the seed parts
'wc_c8', 'meg', S, H, M, 'r<k>') over the MEG-source cohort, C8 hypotheses, C8 models and realisations is checked
for duplicates and against W-B's G2 seed integers (sim/supervisor_scratch/wb_g2_seed_ints.npy). Exit 1 on any hit.
Writes real/qc/c8_wb_seed_census.json."""
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import load_config, md5_file, utc_now, write_json  # noqa: E402
import c8_wb  # noqa: E402

if os.environ.get('PYTHONDONTWRITEBYTECODE') != '1':
    raise SystemExit('PYTHONDONTWRITEBYTECODE=1 required (simlib is read-only)')
cfg = load_config()
sys.path.insert(0, str(c8_wb.SIM_CODE))
from simlib.common import stable_int  # noqa: E402
wb_path = c8_wb.SIM_CODE.parent / 'supervisor_scratch' / 'wb_g2_seed_ints.npy'
wb = set(np.load(wb_path).tolist())
c8 = cfg['c8']
rows = []
for S in cfg['cohorts']['meg_source']:
    for H in c8['hypotheses']:
        for M in c8_wb.c8_models(cfg):
            for k in range(c8['n_realisations']):
                p = c8_wb.seed_parts(S, H, M, k)
                rows.append(('|'.join(p), int(stable_int(*p))))
ints = [r[1] for r in rows]
dup = len(ints) - len(set(ints))
hits = sorted(set(ints) & wb)
out = dict(time_utc=utc_now(), n_c8_seeds=len(ints), n_duplicates_within_c8=dup, n_wb_g2_seed_ints=len(wb),
           wb_file=str(wb_path), wb_file_md5=md5_file(wb_path), collisions_with_wb=hits, models=c8_wb.c8_models(cfg),
           hypotheses=list(c8['hypotheses']), subjects=cfg['cohorts']['meg_source'], n_realisations=c8['n_realisations'],
           example=rows[:3], simlib_md5=c8_wb.simlib_md5())
write_json(Path(cfg['real']) / 'qc' / 'c8_wb_seed_census.json', out)
print(json.dumps({k: v for k, v in out.items() if k != 'example'}, indent=1))
sys.exit(1 if dup or hits else 0)
