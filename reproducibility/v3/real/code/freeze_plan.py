#!/usr/bin/env python3
"""Plan-only re-freeze (DV-C9): attach an analysis plan (model_layer.py) to the frozen model file
real/models/MODELS_FROZEN.json WITHOUT rebuilding the models. models_frozen.npz and every RDM stay
byte-identical (asserted before and after); frozen_utc (the RDM freeze) is unchanged; the previous
MODELS_FROZEN.json is moved to real/models/superseded_<UTC>/ and referenced in plan_supersedes.

Usage: freeze_plan.py PLAN.json --reason TEXT [--allow-replace-plan]
A later model revision (if the PI approves one) is a full freeze with build_models.py --analysis-plan.
"""
import argparse
import json
import os
import shutil
import stat
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import Provenance, load_config, md5_array, md5_file, utc_now, write_json  # noqa: E402
import model_layer  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('plan')
    ap.add_argument('--reason', required=True)
    ap.add_argument('--allow-replace-plan', action='store_true')
    a = ap.parse_args()
    cfg = load_config(merge_plan=False)
    fz = model_layer.frozen_path(cfg)
    old = json.loads(fz.read_text())
    npz = Path(old['models_npz'])
    md5_before = md5_file(npz)
    if md5_before != old['models_npz_md5']:
        raise SystemExit('models_frozen.npz differs from the md5 recorded in MODELS_FROZEN.json; refusing')
    if old.get('analysis_plan') is not None and not a.allow_replace_plan:
        raise SystemExit('MODELS_FROZEN.json already carries an analysis plan; refusing without --allow-replace-plan')
    plan_path = Path(a.plan).resolve()
    plan = json.loads(plan_path.read_text())
    z = np.load(npz, allow_pickle=True)
    model_layer.validate(plan, [k[4:] for k in z.files if k.startswith('rdm_')], set(z.files))
    for n, h in old['rdm_md5'].items():  # the RDMs the plan refers to are the frozen ones
        if md5_array(np.ascontiguousarray(z[f'rdm_{n}'], dtype=np.float64)) != h:
            raise SystemExit(f'rdm_{n}: md5 differs from MODELS_FROZEN.json; refusing')
    prov = Provenance(__file__, inputs=[fz, npz, plan_path])
    ts = utc_now()
    sup = fz.parent / ('superseded_' + ts.replace('-', '').replace(':', '')[:15] + 'Z_planonly')
    sup.mkdir(parents=False, exist_ok=False)
    prev = sup / 'MODELS_FROZEN.json'
    shutil.copy2(fz, prev)
    os.chmod(prev, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
    new = dict(old)
    new['note'] = (old.get('note', '') + ' | PLAN-ONLY RE-FREEZE ' + ts + ': analysis_plan attached (model_layer.py); '
                   'models_frozen.npz, token table and every RDM unchanged (md5 asserted); frozen_utc is the RDM freeze.')
    new['analysis_plan'] = plan
    new['analysis_plan_frozen_utc'] = ts
    new['analysis_plan_source'] = dict(path=str(plan_path), md5=md5_file(plan_path))
    new['code_md5'] = dict(old.get('code_md5', {}), **{'model_layer.py': md5_file(Path(__file__).parent / 'model_layer.py'),
                                                       'freeze_plan.py': md5_file(__file__)})
    new['plan_supersedes'] = dict(previous_json=str(prev), previous_json_md5=md5_file(prev), reason=a.reason,
                                  models_npz_md5_unchanged=True, rdm_md5_unchanged=True)
    new['plan_provenance'] = prov.finish()
    os.chmod(fz, stat.S_IRUSR | stat.S_IWUSR | stat.S_IRGRP | stat.S_IROTH)
    write_json(fz, new)
    os.chmod(fz, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
    if md5_file(npz) != md5_before:
        raise SystemExit('models_frozen.npz changed during the plan freeze')
    cfg2 = load_config()  # merge + validate the plan now in force
    print(json.dumps(dict(analysis_plan_frozen_utc=ts, superseded=str(prev), npz_md5=md5_before,
                          models=list(plan['models']), hypotheses={h: d['model'] for h, d in plan['hypotheses'].items()},
                          merged_primary=cfg2['rsa']['primary_models']), indent=1))


if __name__ == '__main__':
    main()
