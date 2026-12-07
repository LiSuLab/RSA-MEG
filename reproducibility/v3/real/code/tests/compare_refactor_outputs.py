#!/usr/bin/env python3
"""Real-data check of the model-layer refactor: every array of the E9 smoke outputs written by the
pre-refactor G2 code (real/superseded/g2_prerefactor_smoke) is compared with the same output of the
refactored code (np.array_equal, NaN = NaN). Reports equal / differing / missing keys only, no values. Wall-clock timing keys are not compared.
Writes real/qc/tests/refactor_output_equality.json.
Usage: compare_refactor_outputs.py
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common import Provenance, load_config, write_json  # noqa: E402

SKIP = ('provenance_json',)


def is_timing(k):  # wall-clock durations stored next to the results (rsa_block time_*_s)
    return k.split('__')[-1].startswith('time_') and k.endswith('_s')


def arrays(p):
    if p.suffix == '.npy':
        return {'array': np.load(p, allow_pickle=True)}
    z = np.load(p, allow_pickle=True)
    return {k: z[k] for k in z.files if k not in SKIP}


def same(a, b):
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape:
        return False
    if a.dtype.kind in 'fc' and b.dtype.kind in 'fc':
        return bool(np.array_equal(a, b, equal_nan=True))
    return bool(np.array_equal(a, b))


def main():
    cfg = load_config()
    real = Path(cfg['real'])
    old = real / 'superseded' / 'g2_prerefactor_smoke'
    pairs = [(p, real / 'results' / 'subjects' / p.name) for p in sorted((old / 'subjects').glob('*.npz'))]
    pairs += [(p, real / 'results' / 'c8_smoke_fix7' / p.name) for p in sorted((old / 'c8_smoke_fix7').glob('*.npy'))]
    prov = Provenance(__file__, inputs=[x for pr in pairs for x in pr if x.exists()])
    rep, ok_all = {}, True
    for po, pn in pairs:
        if not pn.exists():
            rep[pn.name] = dict(status='new output missing')
            ok_all = False
            continue
        A, B = arrays(po), arrays(pn)
        tim = sorted(k for k in A if is_timing(k))
        eq = sorted(k for k in A if k in B and not is_timing(k) and same(A[k], B[k]))
        diff = sorted(k for k in A if k in B and not is_timing(k) and not same(A[k], B[k]))
        rep[pn.name] = dict(n_keys_old=len(A), n_equal=len(eq), n_timing_keys_not_compared=len(tim), differing=diff,
                            only_old=sorted(set(A) - set(B)), only_new=sorted(set(B) - set(A)))
        ok_all &= not diff and not rep[pn.name]['only_old']
    out = dict(all_identical=bool(ok_all), files=rep, note='E9 smoke outputs, pre-refactor vs model-layer code (same inputs, seeds and plan values)')
    out['provenance'] = prov.finish()
    write_json(Path(cfg['v3']) / 'real' / 'qc' / 'tests' / 'refactor_output_equality.json', out)
    print(json.dumps({k: (v if k != 'provenance' else '...') for k, v in out.items()}, indent=1))
    return 0 if ok_all else 1


if __name__ == '__main__':
    sys.exit(main())
