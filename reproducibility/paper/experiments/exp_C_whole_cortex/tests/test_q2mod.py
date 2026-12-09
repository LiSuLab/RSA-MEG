#!/usr/bin/env python3
"""Unit tests for the q2mod code (DV-C16, DV-C17) on toy data with known answers.
Run: python -B tests/test_q2mod.py  -> writes real/q2mod/qc/tests/test_report.json (exit 1 on any failure)."""
import sys
sys.dont_write_bytecode = True
import json  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import q2common as q2  # noqa: E402
q2.setup_v3('v1')
import rsa_core as rc  # noqa: E402
import stats_real as st  # noqa: E402
import fusion_core as fc  # noqa: E402
import e17_core as ec  # noqa: E402

C = 64
WINS = [dict(start_ms=0, stop_ms=50, i0=0, i1=10), dict(start_ms=25, stop_ms=75, i0=5, i1=15)]


def toy(R=4, F=5, T=20, seed=0, missing=0.05, signal=1.0):
    rng = np.random.default_rng(seed)
    P = rng.normal(size=(C, 1, F, T)) * signal
    X = (P + rng.normal(size=(C, R, F, T))).astype(np.float32)
    mask = rng.random((C, R)) > missing
    mask[:, :2] = True  # every word keeps >= 2 playbacks
    X[~mask] = 0.0
    return X, mask


def rel(a, b):
    return float(np.abs(np.asarray(a, float) - np.asarray(b, float)).max() / np.abs(np.asarray(b, float)).max())


def test_distance_sum_equals_joint_crossnobis_blockdiag():
    X1, mask = toy(F=5, seed=1)
    X2, _ = toy(F=3, seed=2)
    X2[~mask] = 0.0
    w1, W1, _ = fc.whiten_block(X1, mask)
    w2, W2, _ = fc.whiten_block(X2, mask)
    r1, _ = fc.raw_crossnobis(w1, mask, WINS)
    r2, _ = fc.raw_crossnobis(w2, mask, WINS)
    fused = fc.distance_sum([r1, r2], [5, 3], WINS)
    joint = fc.joint_crossnobis_concat([w1, w2], mask, WINS)
    e1 = rel(fused, joint)
    f64, j64 = fc.equivalence_check([X1, X2], mask, WINS, [W1, W2])
    e2 = rel(f64, j64)
    assert e1 < 1e-12 and e2 < 1e-12, (e1, e2)
    # and NOT equal to the per-block-normalised average (the definition matters)
    avg = (fc.normalise(r1, 5, WINS) + fc.normalise(r2, 3, WINS)) / 2
    assert rel(avg, joint) > 1e-3
    return dict(fused_vs_concat=e1, float64_fused_vs_blockdiag_joint=e2)


def test_raw_crossnobis_known_answer_noise_free():
    """Identical repetitions (no noise): crossnobis = squared Euclidean distance of the patterns (summed over the
    window's features), for any mask with >= 2 playbacks per word; fusion = joint squared distance / (F1+F2) x 10."""
    rng = np.random.default_rng(3)
    P1, P2 = rng.normal(size=(C, 4, 20)), rng.normal(size=(C, 2, 20))
    R = 3
    X1 = np.repeat(P1[:, None], R, 1).astype(np.float32)
    X2 = np.repeat(P2[:, None], R, 1).astype(np.float32)
    mask = np.ones((C, R), bool)
    mask[::7, 2] = False
    X1[~mask] = 0
    X2[~mask] = 0
    r1, _ = fc.raw_crossnobis(X1, mask, WINS)
    r2, _ = fc.raw_crossnobis(X2, mask, WINS)
    fused = fc.distance_sum([r1, r2], [4, 2], WINS)
    errs = []
    for k, w in enumerate(WINS):
        Y = np.concatenate([P1[:, :, w['i0']:w['i1']], P2[:, :, w['i0']:w['i1']]], 1).reshape(C, -1).astype(np.float32).astype(float)
        D = rc.gram_rdm_from_patterns(Y)
        errs.append(rel(fused[k], D / (6 * 10)))
        Y1 = P1[:, :, w['i0']:w['i1']].reshape(C, -1).astype(np.float32).astype(float)
        errs.append(rel(r1[k], rc.gram_rdm_from_patterns(Y1)))
    assert max(errs) < 1e-10, errs
    return dict(max_rel_err=max(errs))


def test_normalise_is_bitwise_v3():
    X, mask = toy(seed=4)
    w, _, _ = fc.whiten_block(X, mask)
    raw, _ = fc.raw_crossnobis(w, mask, WINS)
    v3, _ = rc.crossnobis_windows(w, mask, WINS, n_feat_norm=True)
    assert np.array_equal(fc.normalise(raw, X.shape[2], WINS), v3)
    return dict(bitwise=True)


def _toy_stat(seed=5):
    rng = np.random.default_rng(seed)
    model = rng.random(2016)
    covs = [rng.random(2016) for _ in range(3)]
    return rc.PartialSpearman({'A1': model}, covs, rank=True)


def test_partial_rho_invariant_to_global_normalisation():
    ps = _toy_stat()
    X, mask = toy(seed=6)
    w, _, _ = fc.whiten_block(X, mask)
    raw, _ = fc.raw_crossnobis(w, mask, WINS)
    a = ps(raw, names=['A1'])['A1']
    b = ps(raw / 2680.0, names=['A1'])['A1']
    assert np.max(np.abs(a - b)) < 1e-12
    return dict(max_abs_diff=float(np.max(np.abs(a - b))))


def test_fps_known_answer_and_nested():
    pos = np.c_[np.arange(11.0), np.zeros(11), np.zeros(11)]
    seq = fc.fps_order(pos, 6, 0)
    assert seq == [0, 10, 5, 2, 7, 1], seq
    rng = np.random.default_rng(7)
    P = rng.normal(size=(64, 3))
    s32 = fc.fps_order(P, 32, 3)
    assert fc.fps_order(P, 16, 3) == s32[:16] and len(set(s32)) == 32
    return dict(line_sequence=seq)


def test_reref_subset():
    X, mask = toy(F=8, seed=8)
    X = (X - X.mean(2, keepdims=True)).astype(np.float32)  # average-referenced over 8
    X[~mask] = 0
    Xs = fc.reref_subset(X, [0, 2, 5])
    assert np.abs(Xs.astype(float).mean(2)).max() < 1e-6
    assert np.all(Xs[~mask] == 0)
    Xa = fc.reref_subset(X, list(range(8)))
    e = float(np.abs(Xa - X).max())
    assert e < 1e-5
    return dict(full_reref_max_change=e)


def test_meg306_unit_invariance():
    Xg, mask = toy(F=6, seed=9)
    Xm, _ = toy(F=3, seed=10)
    Xm[~mask] = 0
    a, sg, sm = fc.meg306_block(Xg, Xm, mask)
    b, sg2, sm2 = fc.meg306_block((Xg * 1e-11).astype(np.float32), (Xm * 1e-13).astype(np.float32), mask)
    e = rel(b, a)
    assert e < 1e-5, e
    wa, _, _ = fc.whiten_block(a, mask)
    wb, _, _ = fc.whiten_block(b, mask)
    da, _ = fc.raw_crossnobis(wa, mask, WINS)
    db, _ = fc.raw_crossnobis(wb, mask, WINS)
    e2 = rel(db, da)
    assert e2 < 1e-4, e2
    return dict(block_rel=e, crossnobis_rel=e2)


def test_group_summaries():
    x = np.array([1.0, 2, 3, 4, 5, 6])
    sf = fc.signflip_two_sided(x)
    assert abs(sf['p_two_sided'] - 2 / 64) < 1e-12 and sf['n_signs'] == 64
    one = st.signflip_one_sided(x)
    assert abs(one['p_one_sided'] - 1 / 64) < 1e-12
    idx = fc.boot_index(6, 10000, 1)
    ci = fc.boot_ci(np.full(6, 0.3), idx)
    assert abs(ci[0] - 0.3) < 1e-15 and abs(ci[1] - 0.3) < 1e-15
    y = np.array([-1.0, 1, -2, 2, -3, 3])
    assert fc.signflip_two_sided(y)['p_two_sided'] == 1.0
    ci2 = fc.boot_ci(x, idx)
    assert ci2[0] < 3.5 < ci2[1]
    return dict(p_two_sided=sf['p_two_sided'], p_one_sided=one['p_one_sided'], ci=ci2)


def test_residual_sd_matches_v3_residuals():
    X, mask = toy(F=7, seed=11)
    sd, n = ec.residual_sd(X, mask)
    Z = rc.residuals(X, mask)
    ref = np.sqrt(np.mean(Z ** 2, 0))
    e = rel(sd, ref)
    assert e < 1e-12 and n == Z.shape[0], (e, n, Z.shape)
    return dict(rel=e)


def _loro(Y, P):
    """Explicit leave-one-repetition-out crossnobis with noise precision P on complete data.
    Y (C, R, F, T) one window; D_ij = mean_{a != b} (y_ia - y_ja)' P (y_ib - y_jb), summed over samples."""
    Cn, R, F, T = Y.shape
    iu = np.triu_indices(Cn, 1)
    D = np.zeros(iu[0].size)
    n = 0
    for a in range(R):
        for b in range(R):
            if a == b:
                continue
            da = Y[iu[0], a] - Y[iu[1], a]  # (P, F, T)
            db = Y[iu[0], b] - Y[iu[1], b]
            D += np.einsum('pft,fg,pgt->p', da, P, db)
            n += 1
    return D / n


def test_m2d_m2e_reference_loops():
    rng = np.random.default_rng(12)
    R, V, T = 3, 6, 10
    scale = np.array([1.0, 3.0, 0.5, 2.0, 1.0, 10.0])
    F = (rng.normal(size=(C, 1, V, T)) + rng.normal(size=(C, R, V, T)) * scale[None, None, :, None]).astype(np.float32)
    mask = np.ones((C, R), bool)
    wins = [dict(start_ms=0, stop_ms=50, i0=0, i1=10)]
    sd, _ = ec.residual_sd(F, mask)
    rng2 = np.random.default_rng(13)
    ps = rc.PartialSpearman({'A1': rng2.random(2016)}, [rng2.random(2016)], rank=True)
    nbrs = [np.arange(V)] * V
    out = ec.searchlight_variants(F, mask, wins, nbrs, ps, ['A1'], sd, centres=[0], log_every=0)
    Y = F.astype(float)
    De = _loro(Y, np.eye(V)) / (V * T)
    Dd = _loro(Y, np.diag(1 / sd ** 2)) / (V * T)
    re = float(np.abs(out['M2e_A1'][0, 0] - ps(De[None], names=['A1'])['A1'][0]))
    rd = float(np.abs(out['M2d_A1'][0, 0] - ps(Dd[None], names=['A1'])['A1'][0]))
    cn_e, _ = rc.crossnobis_windows(F, mask, wins)
    cn_d, _ = rc.crossnobis_windows((F / sd[None, None, :, None]).astype(np.float32), mask, wins)
    ee, ed = rel(cn_e[0], De), rel(cn_d[0], Dd)
    assert ee < 1e-6 and ed < 1e-6 and re < 1e-5 and rd < 1e-5, (ee, ed, re, rd)
    # M2d is invariant to a per-vertex rescaling of the data; M2e is not
    F2 = (F * scale[None, None, :, None] ** -1).astype(np.float32)
    sd2, _ = ec.residual_sd(F2, mask)
    o2 = ec.searchlight_variants(F2, mask, wins, nbrs, ps, ['A1'], sd2, centres=[0], log_every=0)
    inv = float(abs(o2['M2d_A1'][0, 0] - out['M2d_A1'][0, 0]))
    assert inv < 1e-5, inv
    return dict(rdm_rel_err_M2e=ee, rdm_rel_err_M2d=ed, rho_err_M2e=re, rho_err_M2d=rd, M2d_rescale_invariance=inv,
                M2e_changes_under_rescale=float(abs(o2['M2e_A1'][0, 0] - out['M2e_A1'][0, 0])))


def test_m1_equals_v3_searchlight_correlation():
    from run_source import searchlight as v3_sl
    rng = np.random.default_rng(14)
    R, V, T = 4, 12, 20
    F = (rng.normal(size=(C, 1, V, T)) + rng.normal(size=(C, R, V, T))).astype(np.float32)
    mask = rng.random((C, R)) > 0.05
    mask[:, :2] = True
    F[~mask] = 0
    nbrs = [np.flatnonzero(np.abs(np.arange(V) - v) <= 3) for v in range(V)]
    rng2 = np.random.default_rng(15)
    ps = rc.PartialSpearman({'A1': rng2.random(2016), 'B1': rng2.random(2016)}, [rng2.random(2016)], rank=True)
    sd, _ = ec.residual_sd(F, mask)
    mine = ec.searchlight_variants(F, mask, WINS, nbrs, ps, ['A1', 'B1'], sd, log_every=0)
    ref = v3_sl(F, mask, WINS, nbrs, ps, ['A1', 'B1'], do_corr=True, log_every=0)
    ok = all(np.array_equal(mine[f'M1_{m}'], ref[f'correlation_{m}']) for m in ('A1', 'B1'))
    assert ok
    return dict(bitwise=ok)


def test_c8_score_and_boot_index():
    rng = np.random.default_rng(16)
    Obs = rng.normal(size=(9, 50))
    pred = {'H_a': Obs + rng.normal(size=(9, 50)) * 0.1, 'H_b': rng.normal(size=(9, 50))}
    b = ec.c8_boot_index(20261209, 9, 200)
    b2 = np.random.default_rng(20261209).integers(0, 9, size=(200, 9))
    assert np.array_equal(b, b2)
    out = ec.c8_score(Obs, pred, b)
    assert out['best'] == 'H_a' and out['H_a']['r'] > 0.9 and out['H_a']['p_best_bootstrap'] == 1.0
    return dict(r_a=out['H_a']['r'], r_b=out['H_b']['r'])


def test_m2d_m2e_zero_vertex_contributes_nothing():
    rng = np.random.default_rng(17)
    R, V, T = 3, 5, 10
    F = (rng.normal(size=(C, 1, V, T)) + rng.normal(size=(C, R, V, T))).astype(np.float32)
    F[:, :, 2, :] = 0.0  # a vertex without data
    mask = np.ones((C, R), bool)
    wins = [dict(start_ms=0, stop_ms=50, i0=0, i1=10)]
    sd, _ = ec.residual_sd(F, mask)
    assert sd[2] == 0 and sd.min() == 0
    rng2 = np.random.default_rng(18)
    ps = rc.PartialSpearman({'A1': rng2.random(2016)}, [rng2.random(2016)], rank=True)
    full = ec.searchlight_variants(F, mask, wins, [np.arange(V)], ps, ['A1'], sd, centres=[0], log_every=0)
    keep = np.array([0, 1, 3, 4])
    red = ec.searchlight_variants(F[:, :, keep], mask, wins, [np.arange(4)], ps, ['A1'], sd[keep], centres=[0], log_every=0)
    d = {me: float(abs(full[f'{me}_A1'][0, 0] - red[f'{me}_A1'][0, 0])) for me in ('M2d', 'M2e')}
    assert all(np.isfinite(full[f'{me}_A1'][0, 0]) for me in ec.METHODS) and max(d.values()) < 1e-6, d
    return d


def test_t_interval_and_dz_known_answer():
    from scipy.special import stdtrit
    x = np.arange(1.0, 7.0)  # N = 6
    ti = fc.t_interval(x)
    h = stdtrit(5, 0.975) * np.sqrt(3.5) / np.sqrt(6)  # SD of 1..6 (ddof 1) = sqrt(3.5)
    assert abs(ti['ci95'][0] - (3.5 - h)) < 1e-12 and abs(ti['ci95'][1] - (3.5 + h)) < 1e-12, ti
    dz = fc.dz_summary(x)
    assert abs(dz['d_z'] - 3.5 / np.sqrt(3.5)) < 1e-12 and dz['d_z_ci_method'] == 'noncentral-t inversion', dz
    assert dz['d_z_ci95'][0] < dz['d_z'] < dz['d_z_ci95'][1]
    return dict(t_ci95=ti['ci95'], d_z=dz['d_z'], d_z_ci95=dz['d_z_ci95'])


TESTS = [v for k, v in sorted(globals().items()) if k.startswith('test_')]

if __name__ == '__main__':
    report = dict(time_utc=q2.utc_now(), tests={})
    fails = 0
    for t in TESTS:
        t0 = time.time()
        try:
            r = t()
            report['tests'][t.__name__] = dict(status='PASS', result=r, seconds=time.time() - t0)
        except Exception as e:  # noqa: BLE001
            fails += 1
            report['tests'][t.__name__] = dict(status='FAIL', error=repr(e), trace=traceback.format_exc())
    report['n_pass'] = len(TESTS) - fails
    report['n_fail'] = fails
    report['provenance'] = q2.Prov(__file__).finish()
    out = q2.assert_inside_q2(q2.Q2 / 'qc' / 'tests' / 'test_report.json')
    q2.write_json(out, report)
    print(json.dumps({k: v['status'] for k, v in report['tests'].items()}, indent=1), f'\n{len(TESTS) - fails}/{len(TESTS)} PASS')
    sys.exit(1 if fails else 0)
