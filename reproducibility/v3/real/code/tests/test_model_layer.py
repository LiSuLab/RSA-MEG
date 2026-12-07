#!/usr/bin/env python3
"""Unit tests for the data-driven model layer (model_layer.py; coordinator: "keep the model layer
data-driven, i.e. read from MODELS_FROZEN.json, so a later change would need no code edits").

  test_plan_in_force_equals_g1_config        the plan attached to MODELS_FROZEN.json reproduces every
                                             model-dependent value of the G1 config (moved unchanged)
  test_refactor_identical_numbers_v3_plan    on synthetic data, the refactored code gives bit-identical
                                             outputs to the pre-refactor code (--ref-code-dir) for the
                                             v3 plan: rsa_block, decoding, common metric, group sensor
                                             section
  test_renamed_model_set_runs_without_code_change
                                             a toy frozen file with other model names, per-model
                                             distances, windows, covariates and rank statistic runs
                                             through the subject-, common-metric-, sensor-searchlight-
                                             and group-level code, and the outputs carry the new names
  test_invalid_plan_raises                   inconsistent plans are refused before any analysis
  test_rank_statistic_switch                 partial_pearson = Pearson of covariate-residualised values;
                                             partial_spearman unchanged
No pytest in the venv: plain runner. Writes real/qc/tests/test_report_model_layer.json.
Usage: test_model_layer.py --ref-code-dir DIR [--g1-config PATH]
"""
import argparse
import copy
import importlib
import importlib.util
import json
import sys
import tempfile
import traceback
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CODE = HERE.parent
sys.path.insert(0, str(CODE))
NEW = {m: importlib.import_module(m) for m in ('common', 'model_layer', 'rsa_core', 'stats_real', 'baselines', 'run_subject',
                                                'common_metric', 'group_real', 'group_extras', 'sensor_extras')}
ml, rc, common = NEW['model_layer'], NEW['rsa_core'], NEW['common']


def load_ref(ref_dir):
    """Pre-refactor baselines, run_subject, common_metric and group_real under alias names, wired to each
    other (sys.modules is pointed at the pre-refactor versions while they load, then restored); common,
    rsa_core and stats_real are the current ones (unchanged apart from the rank flag, default = ranks)."""
    out = {}
    saved = {m: sys.modules[m] for m in ('baselines', 'run_subject')}
    try:
        for m in ('baselines', 'run_subject', 'common_metric', 'group_real'):
            spec = importlib.util.spec_from_file_location(f'ref_{m}', str(Path(ref_dir) / f'{m}.py'))
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            out[m] = mod
            if m in saved:
                sys.modules[m] = mod
    finally:
        sys.modules.update(saved)
        while str(ref_dir) in sys.path:
            sys.path.remove(str(ref_dir))
    assert out['common_metric'].bl is out['baselines'] and out['common_metric'].model_sets is out['run_subject'].model_sets
    return out


def fake_epochs(rng, C=64, R=6, F=8, T=160, signal=0.4):
    mu = rng.standard_normal((C, 1, F, T)) * signal
    X = (mu + rng.standard_normal((C, R, F, T))).astype(np.float32)
    mask = rng.random((C, R)) > 0.1
    for c in range(C):
        while mask[c].sum() < 4:
            mask[c, rng.integers(R)] = True
    X[~mask] = 0.0
    return X, mask


# ------------------------------------------------------------------------------------------------
def test_plan_in_force_equals_g1_config(g1_config):
    cfg = common.load_config()
    old = json.loads(Path(g1_config).read_text())
    assert cfg['analysis_plan'] is not None, 'no analysis plan in MODELS_FROZEN.json'
    for k in ('primary_models', 'secondary_models', 'exploratory_models', 'covariates'):
        assert cfg['rsa'][k] == old['rsa'][k], (k, cfg['rsa'][k], old['rsa'][k])
    for h in ('H1', 'H2'):
        for k in ('model', 'window_ms', 'sensor'):
            assert cfg['hypotheses'][h][k] == old['hypotheses'][h][k], (h, k)
    assert cfg['hypotheses']['alpha_bonferroni'] == old['hypotheses']['alpha_bonferroni']
    for k in ('c4_models', 'c4_window_ms', 'searchlight_exploratory_models'):
        assert cfg['source'][k] == old['source'][k], k
    assert cfg['c8']['models'] == old['c8']['models']
    assert cfg['c8']['observed_window_ms'] == old['c8']['observed_window_ms']
    if 'sensor_searchlight' in old:
        assert cfg['sensor_searchlight']['models'] == old['sensor_searchlight']['models']
    raw = json.loads(Path(cfg['_config_path']).read_text())  # config_real.json itself holds no model list
    assert not any(k in raw['rsa'] for k in ('primary_models', 'secondary_models', 'exploratory_models', 'covariates'))
    assert 'H1' not in raw['hypotheses'] and 'models' not in raw['c8'] and 'c4_models' not in raw['source']


# ------------------------------------------------------------------------------------------------
def _cmp(a, b, path=''):
    """Recursive equality of nested results (dicts / lists / arrays); returns list of differences."""
    d = []
    if isinstance(a, dict) and isinstance(b, dict):
        for k in a:
            if k in b:
                d += _cmp(a[k], b[k], f'{path}/{k}')
            else:
                d.append(f'{path}/{k}: missing in new')
        return d
    if isinstance(a, (list, tuple, np.ndarray)) and not isinstance(a, str):
        A, B = np.asarray(a, dtype=object), np.asarray(b, dtype=object)
        if A.shape != B.shape:
            return [f'{path}: shape {A.shape} vs {B.shape}']
        try:
            ok = np.array_equal(np.asarray(a, float), np.asarray(b, float), equal_nan=True)
        except (TypeError, ValueError):
            ok = all(not _cmp(x, y) for x, y in zip(A.ravel(), B.ravel()))
        return [] if ok else [f'{path}: values differ']
    if isinstance(a, float) and isinstance(b, float) and np.isnan(a) and np.isnan(b):
        return []
    return [] if a == b else [f'{path}: {a!r} vs {b!r}']


def test_refactor_identical_numbers_v3_plan(ref):
    cfg = common.load_config()
    cfg['block_permutation'] = dict(cfg['block_permutation'], n_perm=200)
    z, _ = NEW['run_subject'].load_models(cfg)
    rng = np.random.default_rng(11)
    X, mask = fake_epochs(rng)
    wins = common.windows(cfg)
    rs_new, rs_old = NEW['run_subject'], ref['run_subject']
    # subject level: every RSA output of rsa_block
    bn, _ = rs_new.rsa_block(X, mask, wins, *rs_new.model_sets(cfg, z), rs_new.model_distances(cfg))
    bo, _ = rs_old.rsa_block(X, mask, wins, *rs_old.model_sets(cfg, z))
    assert set(bn) == set(bo), set(bn) ^ set(bo)
    diff = [k for k in bo if not k.startswith('time_') and not np.array_equal(np.asarray(bn[k]), np.asarray(bo[k]))]
    assert not diff, f'rsa_block differs: {diff[:5]}'
    # decoding / regression
    Mw = rng.standard_normal((64, 8, 4))
    dn, _ = ml.decode(cfg, z, Mw)
    do, _ = ref['baselines'].decode_and_regress(Mw, z['manner_labels'], z['word_type_id'], z['A1_pcs3'], z['A1_features_z'],
                                                z['B1_onehot'].astype(float), cfg['decoding'])
    assert set(dn) == set(do), set(dn) ^ set(do)
    assert all(np.array_equal(dn[k], do[k]) for k in do), 'decoding differs'
    p = NEW['stats_real'].block_permutations(z['word_type_id'], 2, 5)[1]
    dn, _ = ml.decode(cfg, z, Mw, perm=p)
    do, _ = ref['baselines'].decode_and_regress(Mw, z['manner_labels'][p], z['word_type_id'], z['A1_pcs3'][p], z['A1_features_z'][p],
                                                z['B1_onehot'][p].astype(float), cfg['decoding'])
    assert all(np.array_equal(dn[k], do[k]) for k in do), 'permuted decoding differs'
    # Fig 3b common metric (all 14 methods, same names and values)
    Xs, ms = X[:, :4], mask[:, :4]
    for c in range(64):
        while ms[c].sum() < 3:
            ms[c, rng.integers(4)] = True
    sn = NEW['common_metric'].Stat(cfg, z, wins)
    H = cfg['hypotheses']
    so = ref['common_metric'].Stat(cfg, z, wins, common.window_indices_inside(wins, *H['H1']['window_ms']),
                                   common.window_indices_inside(wins, *H['H2']['window_ms']))
    assert sn.methods == list(ref['common_metric'].METHODS), (sn.methods, ref['common_metric'].METHODS)
    assert np.array_equal(sn(Xs, ms), so(Xs, ms)), 'common metric differs'
    # group sensor section on a fake cohort (keys of both code versions present)
    subs = sorted(set(cfg['cohorts']['meg_sensor'][:5]) | set(cfg['cohorts']['eeg_sensor']))
    data = {}
    for i, s in enumerate(subs):
        Xi, mi = fake_epochs(np.random.default_rng(100 + i), R=4, F=6)
        b, _ = rs_new.rsa_block(Xi, mi, wins, *rs_new.model_sets(cfg, z), rs_new.model_distances(cfg))
        d = {f'olc/grad/{k}': v for k, v in b.items()}
        d.update({f'olc/eeg/{k}': v for k, v in b.items()})
        r_ = np.random.default_rng(200 + i)
        d['olc/grad/tauA_crossnobis_B1'] = r_.standard_normal(len(wins))
        for k in ('manner_bacc_minus_chance', 'a1pc_ridge_r', 'regr_A1_r', 'regr_B1_r'):
            d[f'olc/grad/{k}'] = r_.standard_normal(len(wins))
            d[f'olc/grad/{k}_minus_null'] = r_.standard_normal(len(wins))
            d[f'olc/grad/{k}_null'] = r_.standard_normal((20, len(wins)))
        for m in ('A1', 'B1', 'A2'):
            d[f'olc/grad/gfp_prho_{m}'] = r_.standard_normal(len(wins))
        for m in ('A1', 'B1'):
            d[f'olc/grad/shuffle_crossnobis_{m}'] = r_.standard_normal((10, len(wins)))
        cv = r_.standard_normal((3, 20, 2))
        d['olc/grad/repcurve_H1H2'] = d['olc/grad/repcurve_hyp'] = cv
        d['olc/grad/repcurve_columns'] = np.array(['H1:A1', 'H2:B1'])
        d['olc/grad/repcurve_k_used'] = np.array([2, 4, 8])
        d['olc/grad/repcurve_n_valid_draws'] = np.array([20, 20, 20])
        data[s] = d

    def loader(cfg_, kind, subjects, tag=''):
        return {s: data[s] for s in subjects if s in data} if kind == 'sensor' else {}
    out = {}
    for lab, mod in (('new', NEW['group_real']), ('old', ref['group_real'])):
        saved = mod.load_subjects
        mod.load_subjects = loader
        try:
            out[lab] = mod.sensor_section(copy.deepcopy(cfg), z, '')
        finally:
            mod.load_subjects = saved
    o = out['old']  # the comparison is not vacuous: every compared section is populated
    assert {'H1/olc/crossnobis', 'H2/olc/correlation', 'H2/olc/crossnobis/tauA', 'H1/olc/crossnobis/block_permutation'} <= set(o['hypotheses'])
    assert len(o['time_courses_meg']) >= 24 and len(o['time_courses_eeg_descriptive']) >= 24 and len(o['noise_ceiling']) >= 4
    assert 'H2/k8' in o['repetition_curve'] and len(o['sanity']) == 4
    assert 'grad/regr_B1_r/stelzer/H2_window_test' in o['baselines_and_decoding'] and len(o['eeg_estimation']) == 6
    diffs = []
    for sec in ('hypotheses', 'noise_ceiling', 'sanity', 'baselines_and_decoding', 'eeg_estimation', 'time_courses_meg',
                'time_courses_eeg_descriptive', 'H1_windows', 'H2_windows'):
        diffs += _cmp(out['old'][sec], out['new'][sec], sec)
    rc_o = {k: v for k, v in out['old']['repetition_curve'].items()}
    diffs += _cmp(rc_o, out['new']['repetition_curve'], 'repetition_curve')
    assert not diffs, diffs[:8]


# ------------------------------------------------------------------------------------------------
TOY_PLAN = {
    'version': 99, 'created_note': 'unit-test toy plan',
    'rank_statistic': {'name': 'partial_pearson'},
    'covariates': ['CV_x', 'CV_y'],
    'models': {
        'ACU': {'role': 'primary', 'neural_distances': ['crossnobis', 'correlation'], 'window_ms': [75, 175],
                'regression_features': 'feat_acu', 'sensitivity_statistics': []},
        'PHON': {'role': 'primary', 'neural_distances': ['crossnobis'], 'window_ms': [150, 300],
                 'regression_features': 'feat_phon', 'sensitivity_statistics': ['kendall_tau_a']},
        'LEX': {'role': 'primary', 'neural_distances': ['crossnobis'], 'window_ms': [200, 400],
                'regression_features': None, 'sensitivity_statistics': []},
        'CTRL': {'role': 'secondary', 'neural_distances': ['correlation', 'crossnobis'], 'window_ms': [75, 175],
                 'regression_features': None, 'sensitivity_statistics': []},
        'XPL': {'role': 'exploratory', 'neural_distances': ['crossnobis'], 'window_ms': [0, 400],
                'regression_features': None, 'sensitivity_statistics': []}},
    'mutual_partialling': {'ACU': ['PHON'], 'PHON': ['ACU', 'LEX']},
    'hypotheses': {'Ha': {'model': 'ACU', 'window_ms': [75, 175], 'sensor': 'grad', 'distance': 'crossnobis', 'version': 'olc'},
                   'Hb': {'model': 'PHON', 'window_ms': [150, 300], 'sensor': 'grad', 'distance': 'crossnobis', 'version': 'olc'},
                   'Hc': {'model': 'LEX', 'window_ms': [200, 400], 'sensor': 'grad', 'distance': 'crossnobis', 'version': 'olc'}},
    'alpha': 0.0167, 'test': 'one-sided exact sign-flip',
    'decoding': {'classes': {'name': 'place', 'npz_key': 'lab_place', 'hypothesis': 'Hb'},
                 'continuous': {'name': 'acupc', 'npz_key': 'acu_pcs', 'hypothesis': 'Ha'}},
    'c4': {'models': ['ACU', 'PHON', 'LEX'], 'contrasts': [['PHON', 'ACU']], 'window_ms': [100, 300]},
    'c8': {'models': ['ACU', 'PHON']},
    'searchlight': {'both_distances': ['ACU', 'CTRL'], 'crossnobis_only': ['PHON', 'LEX', 'XPL']},
    'eeg_estimation': [['ACU', 'Ha'], ['LEX', 'Hc']],
    'eeg_source_estimation': [['PHON', 'Hb']],
    'display_models': ['ACU', 'PHON', 'LEX'],
    'sensor_searchlight_models': ['PHON', 'LEX'],
    'group_rdm_peak_model': 'PHON'}


def toy_frozen(tmp):
    rng = np.random.default_rng(3)
    NP = rc.NP
    arrays = {f'rdm_{m}': rng.random(NP) for m in list(TOY_PLAN['models']) + TOY_PLAN['covariates']}
    arrays.update(feat_acu=rng.standard_normal((64, 12)), feat_phon=np.eye(4)[np.arange(64) % 4],
                  lab_place=np.array(['lab', 'cor', 'dor', 'glo'])[np.arange(64) % 4], acu_pcs=rng.standard_normal((64, 2)),
                  word_type_id=np.arange(64))
    d = Path(tmp) / 'models'
    d.mkdir(parents=True)
    npz = d / 'models_frozen.npz'
    np.savez(npz, **arrays)
    fr = dict(status='FROZEN', frozen_utc='toy', models_npz=str(npz), models_npz_md5=common.md5_file(npz), analysis_plan=TOY_PLAN,
              analysis_plan_frozen_utc='toy')
    (d / 'MODELS_FROZEN.json').write_text(json.dumps(fr))
    return np.load(npz, allow_pickle=True)


def test_renamed_model_set_runs_without_code_change():
    with tempfile.TemporaryDirectory() as tmp:
        z = toy_frozen(tmp)
        cfg = common.load_config(merge_plan=False)
        cfg['real'] = tmp
        ml.merge(cfg)
        assert cfg['rsa']['primary_models'] == ['ACU', 'PHON', 'LEX'] and cfg['c8']['observed_window_ms']['PHON'] == [150, 300]
        rs = NEW['run_subject']
        rng = np.random.default_rng(4)
        X, mask = fake_epochs(rng, R=6, F=10)
        wins = common.windows(cfg)
        ps, plain, mutual = rs.model_sets(cfg, z)
        assert ps.rank is False, 'rank statistic not taken from the plan'
        b, _ = rs.rsa_block(X, mask, wins, ps, plain, mutual, rs.model_distances(cfg))
        assert {'prho_crossnobis_PHON', 'prho_correlation_ACU', 'prho_correlation_CTRL', 'mutual_crossnobis_PHON', 'rho_crossnobis_LEX'} <= set(b)
        assert 'prho_correlation_PHON' not in b and 'mutual_correlation_PHON' not in b and not any(k.endswith(('_A1', '_B1')) for k in b)
        hyp = [(h, m, common.window_indices_inside(wins, *w)) for h, m, w in ml.hypotheses(cfg)]
        sub_w = sorted(set().union(*[set(i) for _, _, i in hyp]))
        RC = dict(cfg['repetition_curve'], k=[2, 4], n_draws=2)
        curve, used_k, nvalid, _ = rs.repetition_curve(X, mask, [wins[k] for k in sub_w], sub_w, hyp, ps, RC, np.random.default_rng(0))
        assert curve.shape == (2, 2, 3) and np.all(np.isfinite(curve)), curve.shape
        Mw = np.random.default_rng(5).standard_normal((64, 10, 3))
        dec, _ = ml.decode(cfg, z, Mw)
        assert set(dec) == {'place_bacc_minus_chance', 'acupc_ridge_r', 'regr_ACU_r', 'regr_PHON_r'}, set(dec)
        assert [k for k, _ in ml.decoding_keys(cfg)] == ['acupc_ridge_r', 'place_bacc_minus_chance', 'regr_ACU_r', 'regr_PHON_r']
        st_ = NEW['common_metric'].Stat(cfg, z, wins)
        v = st_(X[:, :4], mask[:, :4] | (np.arange(4)[None, :] < 2))
        assert 'rsa_crossnobis_LEX_Hc' in st_.methods and 'decoding_place_Hb' in st_.methods and np.all(np.isfinite(v))
        pos = np.random.default_rng(6).standard_normal((10, 3)) * 40
        nb = NEW['sensor_extras'].neighbourhoods(pos, 60.0)
        sub = sorted(set().union(*[set(common.window_indices_inside(wins, *ml.model_window(cfg, m))) for m in cfg['sensor_searchlight']['models']]))
        maps, _ = NEW['sensor_extras'].sensor_searchlight(X, mask, [wins[k] for k in sub], nb, ps, cfg['sensor_searchlight']['models'])
        assert set(maps) == {'PHON', 'LEX'}
        # group sensor section on a fake cohort built from the toy outputs
        gr = NEW['group_real']
        cfg['block_permutation'] = dict(cfg['block_permutation'], n_perm=100)
        data = {}
        for i, s in enumerate(cfg['cohorts']['meg_sensor'][:4]):
            Xi, mi = fake_epochs(np.random.default_rng(50 + i), R=4, F=6)
            bi, _ = rs.rsa_block(Xi, mi, wins, ps, plain, mutual, rs.model_distances(cfg))
            d = {f'olc/grad/{k}': val for k, val in bi.items()}
            d['olc/grad/tauA_crossnobis_PHON'] = np.random.default_rng(i).standard_normal(len(wins))
            d['olc/grad/repcurve_hyp'] = np.random.default_rng(i).standard_normal((3, 20, 3))
            d['olc/grad/repcurve_columns'] = np.array([f'{h}:{m}' for h, m, _ in ml.hypotheses(cfg)])
            d['olc/grad/repcurve_k_used'] = np.array([2, 4, 8])
            d['olc/grad/repcurve_n_valid_draws'] = np.array([20, 20, 20])
            for k in ml.all_decoding_outputs(cfg):
                d[f'olc/grad/{k}'] = np.random.default_rng(i + 9).standard_normal(len(wins))
            data[s] = d
        saved = gr.load_subjects
        gr.load_subjects = lambda cfg_, kind, subjects, tag='': {s: data[s] for s in subjects if s in data} if kind == 'sensor' else {}
        try:
            res = gr.sensor_section(cfg, z, '')
        finally:
            gr.load_subjects = saved
        assert set(k.split('/')[0] for k in res['hypotheses']) == {'Ha', 'Hb', 'Hc'}, sorted(res['hypotheses'])[:6]
        assert res['hypotheses']['Hb/olc/crossnobis']['model'] == 'PHON' and 'Hb/olc/correlation' not in res['hypotheses']
        assert 'Hb/olc/crossnobis/tauA' in res['hypotheses'] and res['hypotheses']['Ha/olc/crossnobis']['alpha'] == 0.0167
        assert 'grad/place_bacc_minus_chance/Hb_window_test' in res['baselines_and_decoding']
        assert res['time_courses_meg']['olc/grad/prho_crossnobis_XPL']['label'] == 'exploratory'
        assert res['repetition_curve']['columns'] == ['Ha:ACU', 'Hb:PHON', 'Hc:LEX']


# ------------------------------------------------------------------------------------------------
def test_invalid_plan_raises():
    with tempfile.TemporaryDirectory() as tmp:
        z = toy_frozen(tmp)
        names = [k[4:] for k in z.files if k.startswith('rdm_')]
        ml.validate(TOY_PLAN, names, set(z.files))  # the toy plan itself is valid
        bad = []

        def mod(f):
            p = copy.deepcopy(TOY_PLAN)
            f(p)
            return p
        bad.append(mod(lambda p: p['models'].update(NEW={'role': 'primary', 'neural_distances': ['crossnobis'], 'window_ms': [0, 100]})))
        bad.append(mod(lambda p: p['hypotheses']['Ha'].update(model='CTRL', window_ms=[75, 175])))
        bad.append(mod(lambda p: p['hypotheses']['Ha'].update(window_ms=[50, 200])))
        bad.append(mod(lambda p: p.update(rank_statistic={'name': 'kendall_partial'})))
        bad.append(mod(lambda p: p['models']['ACU'].update(regression_features='no_such_key')))
        bad.append(mod(lambda p: p['models']['ACU'].update(neural_distances=['euclidean'])))
        bad.append(mod(lambda p: p['c4'].update(contrasts=[['PHON', 'CTRL']])))
        bad.append(mod(lambda p: p['c8'].update(models=['LEX'])))
        bad.append(mod(lambda p: p['hypotheses'].update(H_d={'model': 'ACU', 'window_ms': [75, 175], 'sensor': 'grad',
                                                              'distance': 'crossnobis', 'version': 'olc'})))
        bad.append(mod(lambda p: p.update(covariates=['CV_x', 'ACU'])))
        for i, p in enumerate(bad):
            try:
                ml.validate(p, names, set(z.files))
            except ValueError:
                continue
            raise AssertionError(f'invalid plan {i} accepted')
        # merge refuses a plan whose npz md5 does not match
        fr = json.loads((Path(tmp) / 'models' / 'MODELS_FROZEN.json').read_text())
        fr['models_npz_md5'] = '0' * 32
        (Path(tmp) / 'models' / 'MODELS_FROZEN.json').write_text(json.dumps(fr))
        cfg = common.load_config(merge_plan=False)
        cfg['real'] = tmp
        try:
            ml.merge(cfg)
        except ValueError:
            pass
        else:
            raise AssertionError('md5 mismatch accepted')
        # no plan -> analysis code fails loudly
        cfg = common.load_config(merge_plan=False)
        cfg['analysis_plan'] = None
        try:
            ml.get(cfg)
        except RuntimeError:
            pass
        else:
            raise AssertionError('missing plan accepted')


def test_rank_statistic_switch():
    from scipy.stats import rankdata
    rng = np.random.default_rng(9)
    NP = rc.NP
    m, c1, c2 = rng.random(NP), rng.random(NP), rng.random(NP)
    D = rng.random((3, NP))
    for rank in (True, False):
        P = rc.PartialSpearman({'m': m}, [c1, c2], rank=rank)
        tr = (lambda v: rankdata(v)) if rank else (lambda v: np.asarray(v, float))
        Z = np.column_stack([np.ones(NP), tr(c1), tr(c2)])
        res = lambda v: v - Z @ np.linalg.lstsq(Z, v, rcond=None)[0]  # noqa: E731
        want = [np.corrcoef(res(tr(D[k])), res(tr(m)))[0, 1] for k in range(3)]
        assert np.allclose(P(D)['m'], want, atol=1e-10), (rank, P(D)['m'], want)
    assert np.array_equal(rc.PartialSpearman({'m': m}, [c1])(D)['m'], rc.PartialSpearman({'m': m}, [c1], rank=True)(D)['m'])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ref-code-dir', required=True, help='pre-refactor code (real/superseded/code_g2_prerefactor)')
    ap.add_argument('--g1-config', default=None, help='G1 config_real.json (default: <ref-code-dir>/config_real.json)')
    a = ap.parse_args()
    ref = load_ref(a.ref_code_dir)
    g1c = a.g1_config or str(Path(a.ref_code_dir) / 'config_real.json')
    rep = {}
    for name, f in [(k, v) for k, v in globals().items() if k.startswith('test_')]:
        args = []
        if 'ref' in f.__code__.co_varnames[:f.__code__.co_argcount]:
            args.append(ref)
        if 'g1_config' in f.__code__.co_varnames[:f.__code__.co_argcount]:
            args.append(g1c)
        try:
            f(*args)
            rep[name] = 'PASS'
        except Exception as e:  # noqa: BLE001
            rep[name] = f'FAIL: {type(e).__name__}: {str(e)[:400]}'
            traceback.print_exc()
        print(f'{rep[name][:4]}  {name}  {rep[name][6:] if rep[name] != "PASS" else ""}', flush=True)
    cfg = common.load_config()
    out = Path(cfg['v3']) / 'real' / 'qc' / 'tests' / 'test_report_model_layer.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(ref_code_dir=a.ref_code_dir, g1_config=g1c, analysis_plan=ml.describe(cfg), results=rep), indent=1))
    print('wrote', out)
    return 0 if all(v == 'PASS' for v in rep.values()) else 1


if __name__ == '__main__':
    sys.exit(main())
