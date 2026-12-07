#!/usr/bin/env python3
"""DV-C13 tests: the Fig 3b common-metric permutation null keeps the observed presence mask.
Plain runner (no pytest in the venv). Test 1 and 5 read the presence mask of E1's EEG epochs (mask only).

Usage: test_dvc13_cm_permutation.py [--code-dir DIR] [--label new|old]
Writes real/qc/tests/test_report_dvc13_<label>.json.
"""
import argparse
import importlib
import json
import sys
import traceback
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def load(code_dir):
    sys.path.insert(0, str(code_dir))
    M = {m: importlib.import_module(m) for m in ('common', 'rsa_core', 'stats_real', 'run_subject', 'common_metric')}
    M['cfg'] = M['common'].load_config()
    M['z'], _ = M['run_subject'].load_models(M['cfg'])
    return M


def den_min(mask):
    Mt = mask.T.astype(np.float64)
    R = Mt.shape[0]
    Q = Mt[:, None, :] * Mt[None, :, :]
    Q[np.arange(R), np.arange(R)] = 0.0
    den = np.einsum('abi,abj->ij', Q, Q)
    return den[np.triu_indices(mask.shape[0], 1)].min()


def relabelled_mask(P, mask):
    return mask[P.T, np.arange(mask.shape[1])[None, :]]


def e1_eeg_mask(M):
    cfg = M['cfg']
    E = np.load(Path(cfg['real']) / 'cache' / 'E1_epochs.npz', allow_pickle=True)
    return np.asarray(E['mask_eeg'], bool), cfg['fig3b']['seed'] + 1


def small_data(mask, F=4, T=20, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((mask.shape[0], mask.shape[1], F, T)).astype(np.float32)
    X[~mask] = 0.0
    return X


def wins_small(T=20):
    return [dict(start_ms=0, stop_ms=50, i0=0, i1=T // 2), dict(start_ms=50, stop_ms=100, i0=T // 2, i1=T)]


def _raises(f, *a, **k):
    try:
        f(*a, **k)
    except ValueError:
        return True
    return False


def _first_failing(P_all, mask):
    for k in range(P_all.shape[0]):
        if den_min(relabelled_mask(P_all[k], mask)) <= 0:
            return k
    return None


def test_dvc13_reproduces_failure_on_real_E1_mask(M):
    cm, rc = M['common_metric'], M['rsa_core']
    mask, seed = e1_eeg_mask(M)
    tid = M['z']['word_type_id']
    assert den_min(mask) > 0, 'observed E1 EEG mask must satisfy the fold requirement'
    old = cm.playback_permutations(tid, 200, mask.shape[1], seed)
    k = _first_failing(old, mask)
    assert k is not None, 'DV-C7 permutations of E1 EEG should break the fold requirement within 200 permutations'
    X = small_data(mask)
    Xp, mp = cm.relabel(X, mask, old[k])
    assert _raises(rc.crossnobis_windows, Xp, mp, wins_small()), 'crossnobis_windows should raise on the DV-C7 permutation'
    new = cm.playback_permutations(tid, 1000, mask.shape[1], seed, mask=mask)
    cm.check_presence_preserved(new, mask)
    for kk in (k, 0, 999):
        Xp, mp = cm.relabel(X, mask, new[kk])
        assert np.array_equal(mp, mask)
        rc.crossnobis_windows(Xp, mp, wins_small())  # must not raise
    print(f'    E1 EEG: DV-C7 first failing permutation {k}; DV-C13 1000/1000 keep the mask')


def test_dvc13_synthetic_E1_like_mask(M):
    cm = M['common_metric']
    tid = np.asarray(M['z']['word_type_id'])
    singles = [c for c in range(tid.size) if np.sum(tid == tid[c]) == 1]
    mask = np.ones((tid.size, 4), bool)
    for r, c in zip((0, 1, 2), singles[:3]):  # 3 rejected cells, 3 different words, 3 different playbacks
        mask[c, r] = False
    assert den_min(mask) > 0
    old = cm.playback_permutations(tid, 1000, 4, 12345)
    n_fail = sum(den_min(relabelled_mask(old[k], mask)) <= 0 for k in range(1000))
    assert n_fail > 0, 'DV-C7 should fail on an E1-like mask'
    new = cm.playback_permutations(tid, 1000, 4, 12345, mask=mask)
    cm.check_presence_preserved(new, mask)
    assert all(den_min(relabelled_mask(new[k], mask)) == den_min(mask) for k in range(1000))
    print(f'    synthetic E1-like mask: DV-C7 fails {n_fail}/1000; DV-C13 0/1000')


def test_dvc13_complete_mask_identical_to_dvc7(M):
    cm = M['common_metric']
    tid = M['z']['word_type_id']
    for R, seed in ((4, 7), (8, 20261214 + 3)):
        old = cm.playback_permutations(tid, 40, R, seed)
        new = cm.playback_permutations(tid, 40, R, seed, mask=np.ones((len(tid), R), bool))
        assert np.array_equal(old, new), f'complete mask R={R}: draws differ from DV-C7'


def test_dvc13_block_structure(M):
    cm = M['common_metric']
    tid = np.asarray(M['z']['word_type_id'])
    rng = np.random.default_rng(3)
    mask = rng.random((tid.size, 8)) > 0.1
    P = cm.playback_permutations(tid, 50, 8, 99, mask=mask)
    types = np.unique(tid)
    members = {t: np.flatnonzero(tid == t) for t in types}
    for k in range(P.shape[0]):
        for r in range(8):
            p = P[k, r]
            assert np.array_equal(np.sort(p), np.arange(tid.size))
            for t in types:
                src = set(tid[p[members[t]]])
                assert len(src) == 1, 'tokens of a type must come from one type'
                s = src.pop()
                assert len(members[s]) == len(members[t])
                assert mask[members[s], r].sum() == mask[members[t], r].sum()
            assert np.array_equal(mask[p, r], mask[:, r])


def test_dvc13_full_statistic_runs_on_failing_permutation(M):
    cm, common = M['common_metric'], M['common']
    cfg, z = M['cfg'], M['z']
    mask, seed = e1_eeg_mask(M)
    wins = common.windows(cfg)
    stat = cm.Stat(cfg, z, wins)
    T = max(w['i1'] for w in wins)
    X = small_data(mask, F=8, T=T, seed=5)
    old = cm.playback_permutations(z['word_type_id'], 200, mask.shape[1], seed)
    k = _first_failing(old, mask)
    Xp, mp = cm.relabel(X, mask, old[k])
    assert _raises(stat, Xp, mp), 'the DV-C7 permutation should make the Fig 3b statistic raise'
    new = cm.playback_permutations(z['word_type_id'], k + 1, mask.shape[1], seed, mask=mask)
    v = stat(*cm.relabel(X, mask, new[k]))
    assert np.all(np.isfinite(v)) and v.size == len(stat.methods)
    v0 = stat(X, mask)
    assert np.all(np.isfinite(v0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--code-dir', default=str(HERE.parent))
    ap.add_argument('--label', default='new')
    a = ap.parse_args()
    M = load(a.code_dir)
    rep = {}
    for name, f in [(k, v) for k, v in globals().items() if k.startswith('test_')]:
        try:
            f(M)
            rep[name] = 'PASS'
        except Exception as e:  # noqa: BLE001
            rep[name] = f'FAIL: {type(e).__name__}: {str(e)[:300]}'
            if a.label == 'new':
                traceback.print_exc()
        print(f'{rep[name][:4]}  {name}  {rep[name][6:] if rep[name] != "PASS" else ""}', flush=True)
    out = Path(M['cfg']['v3']) / 'real' / 'qc' / 'tests' / f'test_report_dvc13_{a.label}.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(label=a.label, code_dir=a.code_dir, numpy=np.__version__, results=rep), indent=1))
    print('wrote', out)
    return 0 if all(v == 'PASS' for v in rep.values()) else 1


if __name__ == '__main__':
    sys.exit(main())
