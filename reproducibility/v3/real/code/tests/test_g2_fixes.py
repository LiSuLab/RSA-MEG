#!/usr/bin/env python3
"""Unit tests for the S-REAL G1 FIXes (REVIEW_REAL_G1.md). Each test fails on the G1 code
(real/superseded/code_g1) and passes on the fixed code (real/code). No pytest in the venv: plain runner.

Usage: test_g2_fixes.py [--code-dir DIR] [--label new|old] [--c0-json PATH] [--c8-json PATH]
Writes real/qc/tests/test_report_<label>.json (one PASS/FAIL line per test, with the error text).
"""
import argparse
import importlib
import json
import subprocess
import sys
import traceback
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def load(code_dir):
    sys.path.insert(0, str(code_dir))
    mods = {}
    for m in ('common', 'rsa_core', 'stats_real', 'run_subject', 'group_real', 'geometry'):
        mods[m] = importlib.import_module(m)
    return mods


def fake_epochs(rng, C=64, R=8, F=6, T=30, p_reject=0.12, signal=0.5):
    """Random epochs with a condition signal and a mask with rejections (every word keeps >= 5)."""
    mu = rng.standard_normal((C, 1, F, T)) * signal
    X = (mu + rng.standard_normal((C, R, F, T))).astype(np.float32)
    mask = rng.random((C, R)) > p_reject
    for c in range(C):
        while mask[c].sum() < 5:
            mask[c, rng.integers(R)] = True
    X[~mask] = 0.0
    return X, mask


def wins_for(T, n=3, width=10):
    return [dict(start_ms=i * 50, stop_ms=i * 50 + 50, i0=i * width, i1=i * width + width) for i in range(n)]


class PS:
    """Stand-in for PartialSpearman without covariates (plain Spearman), for synthetic tests."""

    def __init__(self, rc, models):
        self.inner = rc.PartialSpearman(models, [])

    def __call__(self, D, names=None):
        return self.inner(D, names)

    def resid_data(self, D):
        return self.inner.resid_data(D)


# ------------------------------------------------------------------------------------------------
# FIX-1
# ------------------------------------------------------------------------------------------------
def test_fix1_repetition_curve_k2_finite(M):
    """k = 2 draws must never leave a word empty, so every draw is finite (G1: 0/0 -> NaN rows)."""
    rc, rs = M['rsa_core'], M['run_subject']
    rng = np.random.default_rng(1)
    X, mask = fake_epochs(rng, p_reject=0.25)
    wins = wins_for(30)
    models = {'A1': rng.random(rc.NP), 'B1': rng.random(rc.NP)}
    ps = PS(rc, models)
    if hasattr(rs, 'repetition_curve'):
        RC = dict(k=[2, 4, 8], n_draws=10, k_max_rule=dict(k=8, min_retained=5))
        import inspect
        if 'hyp' in inspect.signature(rs.repetition_curve).parameters:  # model layer: hypotheses from the plan
            curve, used, nvalid, _ = rs.repetition_curve(X, mask, wins, [0, 1, 2], [('H1', 'A1', [0, 1]), ('H2', 'B1', [1, 2])], ps, RC, rng)
        else:
            curve, used, nvalid, _ = rs.repetition_curve(X, mask, wins, [0, 1, 2], [0, 1], [1, 2], ps, RC, rng)
        vals = curve[used > 0]
        assert used[0] == 2 and nvalid[0] == 10, (used, nvalid)
    else:  # G1 algorithm: whole playbacks drawn
        vals = []
        for _ in range(10):
            reps = np.sort(rng.choice(8, 2, replace=False))
            D = rs.crossnobis_subset(X, mask, wins, reps)
            o = ps(D, names=['A1', 'B1'])
            vals.append([o['A1'][:2].mean(), o['B1'][1:].mean()])
        vals = np.array(vals)
    assert np.all(np.isfinite(vals)), f'{int(np.sum(~np.isfinite(vals)))} non-finite repetition-curve values'


def test_fix1_split_half_finite(M):
    rc, rs = M['rsa_core'], M['run_subject']
    rng = np.random.default_rng(2)
    X, mask = fake_epochs(rng, p_reject=0.25)
    wins = wins_for(30)
    ps = PS(rc, {'A1': rng.random(rc.NP)})
    if hasattr(rs, 'split_half'):
        raw, res, ok = rs.split_half(X, mask, wins, ps, 10, rng)
        assert ok
    else:
        raw = []
        for _ in range(10):
            perm = rng.permutation(8)
            Da = rs.crossnobis_subset(X, mask, wins, np.sort(perm[:4]))
            Db = rs.crossnobis_subset(X, mask, wins, np.sort(perm[4:]))
            ra, rb = rc.rank_rows(Da), rc.rank_rows(Db)
            raw.append([np.corrcoef(ra[k], rb[k])[0, 1] for k in range(len(wins))])
        raw = np.array(raw)
    assert np.all(np.isfinite(raw)), 'non-finite split-half reliability'


def test_fix1_perword_estimator_equals_primary_on_complete_mask(M):
    rc = M['rsa_core']
    rng = np.random.default_rng(3)
    X, _ = fake_epochs(rng, p_reject=0.0)
    mask = np.ones((64, 8), bool)
    wins = wins_for(30)
    D1, _ = rc.crossnobis_windows(X, mask, wins)
    D2, _ = rc.crossnobis_windows_perword(X, mask, wins)
    assert np.allclose(D1, D2, rtol=1e-10, atol=1e-10)


def test_fix1_perword_estimator_unbiased(M):
    """Pure noise: the per-word-subset crossnobis has mean ~0 (only different-playback products)."""
    rc = M['rsa_core']
    rng = np.random.default_rng(4)
    acc = []
    for _ in range(40):
        X = rng.standard_normal((64, 8, 4, 10)).astype(np.float32)
        mask = rc.draw_k_per_word(np.ones((64, 8), bool), 2, rng)
        D, _ = rc.crossnobis_windows_perword(X, mask, wins_for(10, n=1))
        acc.append(D.mean())
    m, se = np.mean(acc), np.std(acc) / np.sqrt(len(acc))
    assert abs(m) < 4 * se + 1e-3, (m, se)


def test_fix1_nan_draw_raises(M):
    """A draw that still yields a non-finite value must raise."""
    rc = M['rsa_core']
    G = np.zeros((4, 4, 64, 64))
    mask = np.ones((64, 4), bool)
    G[0, 1, 0, 0] = np.nan
    Y = np.ones((64, 4, 2, 10), np.float32)
    Y[0, 0] = np.nan
    try:
        rc.crossnobis_windows_perword(Y, mask, wins_for(10, n=1))
    except (FloatingPointError, ValueError):
        return
    raise AssertionError('no error on a non-finite draw')


# ------------------------------------------------------------------------------------------------
# FIX-2
# ------------------------------------------------------------------------------------------------
def _raises(f, *a, **k):
    try:
        f(*a, **k)
    except (ValueError, FloatingPointError):
        return True
    return False


def test_fix2_tests_raise_on_nonfinite(M):
    st = M['stats_real']
    rng = np.random.default_rng(5)
    x = rng.standard_normal(8)
    x[3] = np.nan
    X = rng.standard_normal((8, 31))
    X[2, 5] = np.nan
    import scipy.sparse as sp
    adj = sp.diags([np.ones(9), np.ones(9)], [-1, 1], shape=(10, 10))
    Y = rng.standard_normal((8, 10))
    Y[0, 0] = np.inf
    R = rng.standard_normal((6, 3, 50))
    R[1, 1, 1] = np.nan
    bad = {
        'signflip_one_sided': _raises(st.signflip_one_sided, x),
        'cluster_test_1d': _raises(st.cluster_test_1d, X),
        'cluster_test_graph': _raises(st.cluster_test_graph, Y, adj),
        'estimation': _raises(st.estimation, x),
        'noise_ceiling': _raises(st.noise_ceiling, R),
        'freedman_lane_group': _raises(st.freedman_lane_group, R, rng.standard_normal(50), np.ones((50, 1)),
                                       np.tile(np.arange(50), (3, 1)), [0, 1]),
    }
    missing = [k for k, v in bad.items() if not v]
    assert not missing, f'no error on non-finite input: {missing}'


def test_fix2_crossnobis_zero_fold_pairs_raises(M):
    rc = M['rsa_core']
    X = np.random.default_rng(6).standard_normal((64, 4, 3, 10)).astype(np.float32)
    mask = np.ones((64, 4), bool)
    mask[0] = [True, True, False, False]
    mask[1] = [False, False, True, True]  # words 0 and 1 never share a fold pair
    assert _raises(rc.crossnobis_windows, X, mask, wins_for(10, n=1)), 'crossnobis with an empty fold-pair set did not raise'


def test_fix2_signflip_p_never_below_exact_minimum(M):
    """For every input either a p >= 1/2^N is returned or the input is refused (non-finite)."""
    st = M['stats_real']
    rng = np.random.default_rng(7)
    for N in range(1, 14):
        cases = [rng.standard_normal(N) * s + m for s in (1e-300, 1e-8, 1.0, 1e150) for m in (-1.0, 0.0, 1.0)]
        cases += [np.zeros(N), np.ones(N), -np.ones(N), np.round(rng.standard_normal(N)), np.full(N, 1e-320)]
        cases += [np.r_[np.full(N - 1, 0.1), np.nan], np.r_[np.full(N - 1, 0.1), np.inf], np.r_[np.full(N - 1, 0.1), -np.inf]]
        for x in cases:
            x = np.asarray(x, float)[:N] if x.size >= N else x
            try:
                r = st.signflip_one_sided(x)
            except (ValueError, FloatingPointError):
                assert not np.all(np.isfinite(x)), f'finite input refused: N={N} {x}'
                continue
            assert r['p_one_sided'] >= 1.0 / 2 ** N - 1e-15, f'N={N}: p={r["p_one_sided"]} < 1/2^N for {x}'
    r = st.signflip_one_sided(rng.standard_normal(20), max_exhaustive=13)  # random mode
    assert r['p_one_sided'] >= 1.0 / r['n_signs']


# ------------------------------------------------------------------------------------------------
# FIX-3
# ------------------------------------------------------------------------------------------------
def test_fix3_per_participant_arrays_keep_cohorts(M):
    gr, common = M['group_real'], M['common']
    cfg = common.load_config()
    coh = cfg['cohorts']
    W = 31
    rng = np.random.default_rng(8)

    def loader(cfg_, kind, subjects, tag=''):
        out = {}
        for s in subjects:
            d = {}
            if s in coh['meg_sensor']:
                for t in ('grad', 'mag'):
                    d[f'olc/{t}/prho_crossnobis_A1'] = rng.standard_normal(W)
            if s in coh['eeg_sensor']:
                d['olc/eeg/prho_crossnobis_A1'] = rng.standard_normal(W)
            out[s] = d
        return out

    if hasattr(gr, 'sensor_per_participant'):
        pp = gr.sensor_per_participant(cfg, '', loader)
    else:  # G1 main() loop
        pp = {}
        for kind, c in (('sensor', 'meg_sensor'), ('sensor', 'eeg_sensor')):
            pp.update(gr.per_participant_arrays(loader(cfg, kind, coh[c], '')))
    shapes = {t: pp[f'olc__{t}__prho_crossnobis_A1'].shape for t in ('grad', 'mag', 'eeg')}
    assert shapes['grad'] == (len(coh['meg_sensor']), W), shapes
    assert shapes['mag'] == (len(coh['meg_sensor']), W), shapes
    assert shapes['eeg'] == (len(coh['eeg_sensor']), W), shapes
    assert list(pp['olc__grad__prho_crossnobis_A1__subjects']) == list(coh['meg_sensor'])


# ------------------------------------------------------------------------------------------------
# FIX-4
# ------------------------------------------------------------------------------------------------
def _x_with_t(N, t, seed):
    e = np.random.default_rng(seed).standard_normal(N)
    e = (e - e.mean()) / e.std(ddof=1)
    return e + t / np.sqrt(N)


def test_fix4_dz_ci_finite_and_correct(M):
    from scipy.stats import nct
    st = M['stats_real']
    for N, t in ((8, 2.70), (5, -5.92), (5, 2.0), (8, -2.7), (12, 0.3), (5, 9.0)):
        x = _x_with_t(N, t, N)
        e = st.estimation(x)
        lo, hi = e['d_z_ci95']
        assert np.isfinite(lo) and np.isfinite(hi) and lo < e['d_z'] < hi, (N, t, e['d_z_ci95'])
        if e.get('d_z_ci_method', 'noncentral-t inversion').startswith('noncentral'):
            tt = e['d_z'] * np.sqrt(N)
            assert abs(nct.cdf(tt, N - 1, lo * np.sqrt(N)) - 0.975) < 1e-6, (N, t, 'lower')
            assert abs(nct.cdf(tt, N - 1, hi * np.sqrt(N)) - 0.025) < 1e-6, (N, t, 'upper')
        assert np.isfinite(e['mde_d_z'])


# ------------------------------------------------------------------------------------------------
# FIX-6 / FIX-10 (new functions)
# ------------------------------------------------------------------------------------------------
def test_fix6_ctf_profile_reference(M):
    geo = M['geometry']
    n, n_lh = 200, 100
    rng = np.random.default_rng(9)
    pos = np.c_[np.r_[np.full(n_lh, -50.0), np.full(n - n_lh, 50.0)], rng.uniform(0, 100, n), rng.uniform(0, 100, n)]
    roi = np.array([3, 4, 5, 103, 104])
    K, G = np.eye(n), np.eye(n)  # perfect resolution: the CTF of the ROI lies entirely inside it
    prof, maps = geo.ctf_profile(K, G, roi, pos, n_lh, {})
    assert abs(prof['roi']['vertex_mean'] - 1) < 1e-12 and abs(prof['roi']['roi_sum'] - 1) < 1e-12
    assert abs(prof['roi']['vertex_share'] - roi.size / n) < 1e-12
    assert prof['roi_20mm']['n_vertices'] >= prof['roi_10mm']['n_vertices'] >= roi.size
    assert prof['contralateral']['vertex_mean'] == 0.0
    G2 = np.ones((n, n))  # no resolution: every CTF is flat -> share = vertex share
    prof2, _ = geo.ctf_profile(np.eye(n), G2, roi, pos, n_lh, {})
    assert abs(prof2['roi']['vertex_mean'] - roi.size / n) < 1e-12
    assert maps['roisum_energy'].shape == (n,)


def test_fix10_stelzer_group_test(M):
    st = M['stats_real']
    rng = np.random.default_rng(10)
    nulls = [rng.standard_normal(100) for _ in range(10)]
    r0 = st.stelzer_group_test(np.zeros(10), nulls, 5000, 1)
    r1 = st.stelzer_group_test(np.full(10, 2.0), nulls, 5000, 1)
    assert 0.2 < r0['p_one_sided'] < 0.8 and r1['p_one_sided'] <= 2.0 / 5001 + 1e-12
    assert r1['p_one_sided'] >= 1.0 / 5001


# ------------------------------------------------------------------------------------------------
# FIX-8 (driver) and FIX-5 / FIX-7 (outputs)
# ------------------------------------------------------------------------------------------------
def test_fix8_stage5_refuses_without_c8(M, code_dir):
    """Stage 5 (C8 group) must refuse to start unless every C8 job is DONE, even with the approval file present
    (dry run with precondition checks and a temporary approval file; nothing is launched)."""
    import tempfile
    p = subprocess.run(['bash', str(Path(code_dir) / 'run_g2.sh'), '5'], env={'DRYRUN': '1', 'PATH': '/usr/bin:/bin'},
                       capture_output=True, text=True)
    assert p.returncode != 0, f'stage 5 dry run started without C8 outputs: {p.stdout[-200:]}'
    with tempfile.NamedTemporaryFile() as ok:
        p = subprocess.run(['bash', str(Path(code_dir) / 'run_g2.sh'), '5'], capture_output=True, text=True,
                           env={'DRYRUN': '1', 'CHECK_PRECONDITIONS': '1', 'C8_APPROVAL_FILE': ok.name, 'PATH': '/usr/bin:/bin'})
    assert p.returncode == 2 and 'precondition missing: DONE_g2_c8_' in p.stdout, f'stage 5 did not check the C8 jobs: rc={p.returncode} {p.stdout[-200:]}'


def test_fix5_fix7_c0_two_levels_and_provenance(M, c0_json):
    d = json.loads(Path(c0_json).read_text())
    dec = d['pipeline_equivalence']['decision']
    assert 'level_same_run' in dec and 'level_participant' in dec, 'C0 decision lacks the two levels'
    assert 'effectively identical' not in dec['outcome']
    assert any(k.endswith('models_frozen.npz') for k in d['provenance']['input_md5']), 'models_frozen.npz not in C0 provenance'


def test_fix7_c8_provenance(M, c8_json):
    d = json.loads(Path(c8_json).read_text())
    assert 'provenance' in d and d['provenance']['input_md5'], 'C8 JSON lacks full provenance'
    assert any('operators' in k or k.endswith('-inv.fif') for k in d['provenance']['input_md5'])


# ------------------------------------------------------------------------------------------------
# FIX-11 (REVIEW_REAL_G1r2 §3.4; DEVIATIONS DV-C11): Fig 6a source regression tested against its null mean
# ------------------------------------------------------------------------------------------------
def _fix11_setup(M, V=24, R=4, T=30, signal=0.0, seed=11):
    rs = importlib.import_module('run_source')
    cfg = M['common'].load_config()
    z = np.load(Path(cfg['real']) / 'models' / 'models_frozen.npz', allow_pickle=True)
    rng = np.random.default_rng(seed)
    feats = {'A': rng.standard_normal((64, 3)), 'B': rng.standard_normal((64, 7))}
    F = rng.standard_normal((64, R, V, T)).astype(np.float32)
    if signal:
        W = rng.standard_normal((3, V // 2))
        F[:, :, V // 2:, :] += (signal * feats['A'] @ W)[:, None, :, None].astype(np.float32)
    F[:, :, 0, :] = 0.0  # one vertex without morphed data
    valid = np.ones(V, bool)
    valid[0] = False
    mask = np.ones((64, R), bool)
    wins = wins_for(T, n=3, width=10)
    manner, type_id = z['manner_labels'], z['word_type_id']
    return rs, cfg, z, F, mask, wins, feats, manner, type_id, valid


def test_fix11_null_mean_removes_cv_bias(M):
    st = M['stats_real']
    # 400 vertices x 3 windows: the sampling SD of the mean raw r (~0.001) is well below the CV bias
    rs, cfg, z, F, mask, wins, feats, manner, type_id, valid = _fix11_setup(M, V=400, R=2)
    nc = cfg['source']['srcregr_null']
    assert nc['n_perm'] >= 50, nc
    r = rs.regression_map(F, mask, wins, feats, manner, type_id, cfg['decoding'], valid)
    perms = st.block_permutations(type_id, nc['n_perm'] + 1, nc['seed'])[1:]
    nm = rs.regression_null_mean(F, mask, wins, feats, manner, type_id, cfg['decoding'], valid, perms)
    for k in feats:
        assert nm[k].shape == r[k].shape and np.isnan(nm[k][0]).all() and np.isfinite(nm[k][1:]).all(), k
        raw, null, corr = float(np.mean(r[k][1:])), float(np.mean(nm[k][1:])), float(np.mean(r[k][1:] - nm[k][1:]))
        assert raw < 0 and null < 0, (k, raw, null)  # the bias FIX-11 removes: CV r < 0 under the null
        assert abs(corr) < 0.5 * abs(raw), (k, raw, null, corr)
    # deterministic for a fixed seed; precomputed word means give the same map
    nm2 = rs.regression_null_mean(None, None, wins, feats, manner, type_id, cfg['decoding'], valid, perms, Mw=rs.word_means(F, mask))
    assert all(np.array_equal(nm[k], nm2[k], equal_nan=True) for k in feats)
    assert _raises(rs.regression_null_mean, F, mask, wins, feats, manner, type_id, cfg['decoding'], valid,
                   st.block_permutations(type_id, 3, 1))  # identity row must be dropped


def test_fix11_planted_signal_survives_correction(M):
    st = M['stats_real']
    rs, cfg, z, F, mask, wins, feats, manner, type_id, valid = _fix11_setup(M, signal=0.3, seed=12)
    V = F.shape[2]
    r = rs.regression_map(F, mask, wins, feats, manner, type_id, cfg['decoding'], valid)
    perms = st.block_permutations(type_id, 21, 5)[1:]
    nm = rs.regression_null_mean(F, mask, wins, feats, manner, type_id, cfg['decoding'], valid, perms)
    d = r['A'] - nm['A']
    assert np.mean(d[V // 2:]) > 0.1 and abs(np.mean(d[1:V // 2])) < 0.05, (np.mean(d[V // 2:]), np.mean(d[1:V // 2]))


def test_fix11_observed_r_unchanged(M):
    """The observed map is bit-identical to the pre-FIX-11 regression_map (real/superseded/code_g2_prefix11)."""
    import importlib.util
    rs, cfg, z, F, mask, wins, feats, manner, type_id, valid = _fix11_setup(M, seed=14)
    ref = Path(cfg['real']) / 'superseded' / 'code_g2_prefix11' / 'run_source.py'
    spec = importlib.util.spec_from_file_location('run_source_prefix11', ref)
    old = importlib.util.module_from_spec(spec)
    saved_path = list(sys.path)
    try:
        spec.loader.exec_module(old)  # the module inserts its own directory into sys.path: restore it
    finally:
        sys.path[:] = saved_path
    a = rs.regression_map(F, mask, wins, feats, manner, type_id, cfg['decoding'], valid)
    b = old.regression_map(F, mask, wins, feats, manner, type_id, cfg['decoding'], valid)
    c = rs.regression_map(None, None, wins, feats, manner, type_id, cfg['decoding'], valid, Mw=rs.word_means(F, mask))
    assert all(np.array_equal(a[k], b[k], equal_nan=True) and np.array_equal(c[k], b[k], equal_nan=True) for k in feats)


def test_fix11_group_section_tests_r_minus_null(M):
    import mne
    ge = importlib.import_module('group_extras')
    common = M['common']
    cfg = common.load_config()
    ml = importlib.import_module('model_layer')
    g = M['geometry'].fsaverage_geometry(cfg, mne)
    Vf = g['adjacency'].shape[0]
    wins = common.windows(cfg)
    wsel = common.window_indices_inside(wins, *cfg['source']['c4_window_ms'])
    subs = list(cfg['cohorts']['meg_source'])
    rng = np.random.default_rng(13)
    bias = -0.03
    data = {}
    for s in subs:
        d = {'olc/srcregr/valid': np.ones(Vf, bool), 'olc/srcregr/null_window_index': np.array(wsel)}
        for m in ml.regression_features_names(cfg):
            d[f'olc/srcregr/{m}_r'] = (bias + 0.01 * rng.standard_normal((Vf, len(wins)))).astype(np.float32)
            d[f'olc/srcregr/{m}_null_mean'] = np.full((Vf, len(wsel)), bias, np.float32)
        data[s] = d
    res, maps = ge.source_regression_section(cfg, '', mne, lambda cfg_, kind, subjects, tag='': data)
    for m in ml.regression_features_names(cfg):
        X = np.stack([data[s][f'olc/srcregr/{m}_r'] for s in subs])
        expect = (X[:, :, wsel] - bias).mean(2).mean(0)
        assert np.allclose(maps[f'{m}_mean'], expect, atol=1e-6), m
        assert abs(np.mean(maps[f'{m}_mean'])) < 0.005 and np.mean(maps[f'{m}_mean_uncorrected_r']) < -0.02
        assert not any(c['p_fwer'] < 0.05 for c in res[f'{m}/window_{cfg["source"]["c4_window_ms"]}']['clusters'])
    # without the null-mean map the section refuses to run (no silent uncorrected test)
    for s in subs:
        for m in ml.regression_features_names(cfg):
            data[s].pop(f'olc/srcregr/{m}_null_mean')
    try:
        ge.source_regression_section(cfg, '', mne, lambda cfg_, kind, subjects, tag='': data)
        raise AssertionError('srcregr ran without the FIX-11 null-mean maps')
    except FileNotFoundError:
        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--code-dir', default=str(HERE.parent))
    ap.add_argument('--label', default='new')
    ap.add_argument('--c0-json', default=None)
    ap.add_argument('--c8-json', default=None)
    a = ap.parse_args()
    M = load(a.code_dir)
    tests = [(k, v) for k, v in globals().items() if k.startswith('test_')]
    rep = {}
    for name, f in tests:
        args = [M]
        if 'code_dir' in f.__code__.co_varnames[:f.__code__.co_argcount]:
            args.append(a.code_dir)
        if 'c0_json' in f.__code__.co_varnames[:f.__code__.co_argcount]:
            if not a.c0_json:
                continue
            args.append(a.c0_json)
        if 'c8_json' in f.__code__.co_varnames[:f.__code__.co_argcount]:
            if not a.c8_json:
                continue
            args.append(a.c8_json)
        try:
            f(*args)
            rep[name] = 'PASS'
        except Exception as e:  # noqa: BLE001
            rep[name] = f'FAIL: {type(e).__name__}: {str(e)[:300]}'
            if a.label == 'new':
                traceback.print_exc()
        print(f'{rep[name][:4]}  {name}  {rep[name][6:] if rep[name] != "PASS" else ""}', flush=True)
    import scipy
    out = Path(M['common'].load_config()['v3']) / 'real' / 'qc' / 'tests' / f'test_report_{a.label}.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(label=a.label, code_dir=a.code_dir, scipy=scipy.__version__, numpy=np.__version__,
                                   c0_json=a.c0_json, c8_json=a.c8_json, results=rep), indent=1))
    print('wrote', out)
    return 0 if all(v == 'PASS' for v in rep.values()) else 1


if __name__ == '__main__':
    sys.exit(main())
