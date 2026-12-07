#!/usr/bin/env python3
"""Group-level inference for W-C (spec §4.4, §4.5). Reads per-participant result files from
real/results/subjects/ and writes real/results/group/*.json (+ npz for maps).

Sections (each can be run alone with --section):
  sensor   H1/H2 (one-sided exact sign-flip, Bonferroni 0.025), tau_A sensitivity, Freedman-Lane block
           permutation robustness, time courses (two-sided cluster mass) for every model x sensor type x
           distance x data version, noise ceilings, mutual partialling, exploratory models, repetition
           curve, split-half reliability, sanity (label shuffle, pre-onset), baselines, decoding;
           EEG sensor estimation (d_z, CI, MDE)
  source   MEG source ROI time courses (N=9) + CTF; EEG source ROI estimation (N=5)
  c4       searchlight cluster tests (A1, B1, A1-B1) on fsaverage
  c8       leakage-prediction comparison with bootstrap over participants
Usage: group_real.py [--section sensor|source|c4|c8|all] [--subjects-tag ''] [--selftest]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import Provenance, load_config, save_npz, set_single_thread_env, window_indices_inside, windows, write_json  # noqa: E402
import model_layer as ml  # noqa: E402
import rsa_core as rc  # noqa: E402
import stats_real as st  # noqa: E402
from run_subject import load_models  # noqa: E402

LABEL_PRE = 'pre-specified; windows informed by v2 exploratory results; existing cohort'


def load_subjects(cfg, kind, subjects, tag=''):
    d = Path(cfg['real']) / 'results' / 'subjects'
    out = {}
    for s in subjects:
        p = d / f'{s}_{kind}{tag}.npz'
        if p.exists():
            z = np.load(p, allow_pickle=True)
            out[s] = {k.replace('__', '/'): z[k] for k in z.files if k != 'provenance_json'}
    return out


def stack(data, key):
    subs = [s for s in data if key in data[s]]
    return subs, (np.stack([data[s][key] for s in subs]) if subs else None)


PP_PREFIXES = ('prho_', 'rho_', 'mutual_', 'tauA_', 'gfp_prho_', 'regr_', 'splithalf_')
PP_DECODING = ('_bacc_minus_chance', '_ridge_r')  # decoding outputs, whatever the plan names the targets


def per_participant_arrays(data, include=PP_PREFIXES, sensor_types=None):
    """Per-participant statistic arrays (participants x windows, or x maps) for every key that
    matches, so that exact (two-sided or other) tests can be recomputed from the group files.
    sensor_types: keep only keys '<version>/<type>/...' whose type is listed (FIX-3: grad/mag keys come
    from the MEG cohort only, eeg keys from the EEG cohort only)."""
    keys = sorted({k for d in data.values() for k in d if (any(k.split('/')[-1].startswith(p) for p in include)
                                                             or any(x in k.split('/')[-1] for x in PP_DECODING))
                   and (sensor_types is None or (k.count('/') >= 2 and k.split('/')[1] in sensor_types))})
    out = {}
    for k in keys:
        subs, X = stack(data, k)
        if X is not None:
            out[k.replace('/', '__')] = X
            out[k.replace('/', '__') + '__subjects'] = np.array(subs)
    return out


def sensor_per_participant(cfg, tag, loader=None):
    """FIX-3: the per-participant deliverable for the sensor level. grad/mag arrays from the MEG-sensor
    cohort, eeg arrays from the EEG-sensor cohort; asserts that every stacked array has one row per
    cohort member with a result file."""
    loader = loader or load_subjects
    coh = cfg['cohorts']
    pp = {}
    for coh_name, types in (('meg_sensor', ('grad', 'mag')), ('eeg_sensor', ('eeg',))):
        data = loader(cfg, 'sensor', coh[coh_name], tag)
        arr = per_participant_arrays(data, sensor_types=types)
        clash = set(arr) & set(pp)
        if clash:
            raise AssertionError(f'per-participant key clash between cohorts: {sorted(clash)[:5]}')
        for k, v in arr.items():
            if not k.endswith('__subjects'):
                subs = list(arr[k + '__subjects'])
                if not set(subs) <= set(coh[coh_name]):
                    raise AssertionError(f'{k}: participants outside the {coh_name} cohort')
        expect = {t: sorted(s_ for s_ in data if any(k.split('/')[1:2] == [t] for k in data[s_])) for t in types}
        m0 = ml.hypotheses(cfg)[0][1]  # model of the first confirmatory hypothesis (v3 plan: A1)
        for t in types:
            k0 = f'olc__{t}__prho_crossnobis_{m0}'
            if expect[t]:
                if k0 not in arr or arr[k0].shape[0] != len(expect[t]):
                    raise AssertionError(f'{k0}: expected {len(expect[t])} participants')
        pp.update(arr)
    return pp


def tc_tests(data, keys, wins, cfg):
    out = {}
    for k in keys:
        subs, X = stack(data, k)
        if X is None or len(subs) < 3:
            continue
        r = st.cluster_test_1d(X, cfg['cluster']['t_threshold_two_sided_p'], cfg['cluster']['exhaustive_max_n'])
        for c in r['clusters']:
            c['start_ms'] = wins[c['start_win']]['start_ms']
            c['end_ms'] = wins[c['end_win']]['stop_ms']
        r['subjects'] = subs
        out[k] = r
    return out


def sensor_section(cfg, z, tag):
    wins = windows(cfg)
    H = cfg['hypotheses']
    hyps = ml.hypotheses(cfg)  # [(name, model, window_ms)] from MODELS_FROZEN.json -> analysis_plan
    hw = {h: window_indices_inside(wins, *w) for h, _, w in hyps}
    dists = {m: d['neural_distances'] for m, d in ml.get(cfg)['models'].items()}
    pre = [k for k, w in enumerate(wins) if w['stop_ms'] <= 0]
    coh = cfg['cohorts']
    meg = load_subjects(cfg, 'sensor', coh['meg_sensor'], tag)
    eeg = load_subjects(cfg, 'sensor', coh['eeg_sensor'], tag)
    res = dict(windows=[[w['start_ms'], w['stop_ms']] for w in wins], **{f'{h}_windows': hw[h] for h in hw}, pre_onset_windows=pre,
               n_meg=len(meg), n_eeg=len(eeg), meg_subjects=sorted(meg), eeg_subjects=sorted(eeg), analysis_plan=ml.describe(cfg))
    ps = ml.stat_for(cfg, z, sorted({m for _, m, _ in hyps}))
    corr_text = f"Bonferroni over {' and '.join(h for h, _, _ in hyps)} (alpha {H['alpha_bonferroni']} each)"
    # ---- confirmatory hypotheses (v3 plan: H1 = A1, H2 = B1) -----------------------------------------
    hyp = {}
    for v in ('olc', 'unc'):
        for dist in ('crossnobis', 'correlation'):
            for hname, model, _ in hyps:
                hd = ml.hypothesis(cfg, hname)
                wsel = hw[hname]
                if dist not in dists[model]:
                    continue
                subs, X = stack(meg if hd['sensor'] != 'eeg' else eeg, f"{v}/{hd['sensor']}/prho_{dist}_{model}")
                if X is None:
                    continue
                x = X[:, wsel].mean(1)
                r = st.signflip_one_sided(x)
                r.update(subjects=subs, per_subject=x.tolist(), model=model, sensor=hd['sensor'], distance=dist, version=v,
                         windows_ms=[[wins[k]['start_ms'], wins[k]['stop_ms']] for k in wsel],
                         alpha=H['alpha_bonferroni'], significant=bool(r['p_one_sided'] < H['alpha_bonferroni']),
                         role='PRIMARY' if (v == hd['version'] and dist == hd['distance']) else 'secondary (reported alongside)',
                         label=LABEL_PRE, correction=corr_text)
                hyp[f'{hname}/{v}/{dist}'] = r
    # tau_A sensitivity (models whose plan entry lists it; v3 plan: B1 for H2)
    for m in ml.with_sensitivity(cfg, 'kendall_tau_a'):
        hname = ml.hypothesis_of(cfg, m)
        if hname is None:
            continue
        hd = ml.hypothesis(cfg, hname)
        subs, X = stack(meg if hd['sensor'] != 'eeg' else eeg, f"{hd['version']}/{hd['sensor']}/tauA_crossnobis_{m}")
        if X is not None:
            r = st.signflip_one_sided(X[:, hw[hname]].mean(1))
            r.update(subjects=subs, statistic=f'Kendall tau_A(covariate-residualised data ranks, {m} RDM), {hname} windows', role='sensitivity')
            hyp[f"{hname}/{hd['version']}/crossnobis/tauA"] = r
    # Freedman-Lane block permutation (robustness; does not adjudicate)
    BP = cfg['block_permutation']
    perms = st.block_permutations(z['word_type_id'], BP['n_perm'] + 1, BP['seed'])
    pidx = rc.perm_index_table(perms)
    for v in ('olc', 'unc'):
        subs, D = stack(meg, f'{v}/grad/rdm_crossnobis')
        if D is None:
            continue
        Rr = np.stack([ps.resid_data(D[i].astype(np.float64)) for i in range(len(subs))])
        for hname, model, _ in hyps:
            wsel = hw[hname]
            fl = st.freedman_lane_group(Rr, ps.models[model], ps.Z, pidx, wsel)
            hyp[f'{hname}/{v}/crossnobis/block_permutation'] = dict(observed=fl['observed'], p_one_sided=fl['p_one_sided'],
                n_perm=fl['n_perm'], seed=BP['seed'], role='robustness (does not adjudicate)',
                test='stimulus-level block permutation (word type = block; types permuted within multiplicity class), Freedman-Lane residual permutation, group-mean partial rho over the hypothesis windows')
    res['hypotheses'] = hyp
    # ---- time courses ------------------------------------------------------------------------------
    models_all = ml.models(cfg)
    keys, kmodel = [], {}
    for v in ('olc', 'unc'):
        for t in ('grad', 'mag'):
            for d in ('crossnobis', 'correlation'):
                for kind, ms in (('prho', models_all), ('mutual', list(cfg['rsa']['mutual_partialling']))):
                    for m in ms:
                        if d in dists[m]:
                            k = f'{v}/{t}/{kind}_{d}_{m}'
                            keys.append(k)
                            kmodel[k] = kmodel[k.replace('/grad/', '/eeg/')] = m
    res['time_courses_meg'] = tc_tests(meg, keys, wins, cfg)
    keys_e = [k.replace('/grad/', '/eeg/') for k in keys if '/grad/' in k]
    res['time_courses_eeg_descriptive'] = tc_tests(eeg, keys_e, wins, cfg)
    for k in res['time_courses_meg']:
        res['time_courses_meg'][k]['label'] = 'exploratory' if ml.role(cfg, kmodel[k]) == 'exploratory' else 'pre-specified time course'
        res['time_courses_meg'][k]['model'] = kmodel[k]
    # ---- noise ceilings ----------------------------------------------------------------------------
    nc = {}
    for data, typ in ((meg, 'grad'), (meg, 'mag'), (eeg, 'eeg')):
        for v in ('olc', 'unc'):
            for d in ('crossnobis', 'correlation'):
                subs, D = stack(data, f'{v}/{typ}/rdm_{d}')
                if D is None or len(subs) < 3:
                    continue
                Rr = np.stack([ps.resid_data(D[i].astype(np.float64)) for i in range(len(subs))])
                n = st.noise_ceiling(Rr)
                nc[f'{v}/{typ}/{d}'] = dict(upper=n['upper'].tolist(), lower=n['lower'].tolist(), subjects=subs,
                                            method='Nili 2014 on covariate-residualised rank RDMs')
    res['noise_ceiling'] = nc
    # ---- repetition curve -----------------------------------------------------------------------------
    subs, Cv = stack(meg, 'olc/grad/repcurve_hyp')
    if Cv is not None:
        cols = [f'{h}:{m}' for h, m, _ in hyps]
        for s_ in subs:
            if [str(c) for c in meg[s_]['olc/grad/repcurve_columns']] != cols:
                raise AssertionError(f'{s_}: repetition-curve columns differ from the plan in force')
        rc_out = {'columns': cols}
        _, kused = stack(meg, 'olc/grad/repcurve_k_used')
        _, nvalid = stack(meg, 'olc/grad/repcurve_n_valid_draws')
        for ik, k in enumerate(cfg['repetition_curve']['k']):
            ok = kused[:, ik] == k  # only participants with enough retained playbacks for every word (FIX-1)
            if ok.any() and np.any(nvalid[ok, ik] != Cv.shape[2]):
                raise AssertionError(f'repetition curve k={k}: an included participant has invalid draws')
            for ih, hname in enumerate(h for h, _, _ in hyps):
                if ok.sum() < 3:
                    continue
                ps_ = [st.signflip_one_sided(Cv[ok, ik, d, ih])['p_one_sided'] for d in range(Cv.shape[2])]
                rc_out[f'{hname}/k{k}'] = dict(detection_rate=float(np.mean(np.array(ps_) < H['alpha_bonferroni'])), p_per_draw=ps_,
                                               mean_effect=float(np.mean(Cv[ok, ik, :, ih])), n_draws=int(Cv.shape[2]),
                                               n_valid_draws=int(nvalid[ok, ik].min()),
                                               subjects=[s_ for s_, o in zip(subs, ok) if o], n=int(ok.sum()))
        rc_out['k_used_per_subject'] = dict(zip(subs, kused.tolist()))
        rc_out['note'] = cfg['repetition_curve']['k_max_rule']['note'] + ' Draws take k retained playbacks per word (no empty word).'
        res['repetition_curve'] = rc_out
    for typ, data in (('grad', meg), ('eeg', eeg)):
        subs, S = stack(data, f'olc/{typ}/splithalf_covresid')
        if S is not None:
            _, Sr = stack(data, f'olc/{typ}/splithalf_raw')
            _, okc = stack(data, f'olc/{typ}/splithalf_computed')
            okc = okc.astype(bool).ravel()
            if okc.sum():
                Sc, Src = st.require_finite(S[okc], 'split-half'), st.require_finite(Sr[okc], 'split-half raw')
                res[f'split_half_reliability_{typ}'] = dict(covresid_mean=Sc.mean(1).mean(0).tolist(), raw_mean=Src.mean(1).mean(0).tolist(),
                                                             subjects=[s_ for s_, o in zip(subs, okc) if o],
                                                             not_computed=[s_ for s_, o in zip(subs, okc) if not o], n=int(okc.sum()))
    # ---- sanity ---------------------------------------------------------------------------------------
    san = {}
    for m in ml.models(cfg, 'primary'):
        subs, S = stack(meg, f'olc/grad/shuffle_crossnobis_{m}')
        if S is not None:
            san[f'label_shuffle_{m}'] = dict(mean_over_shuffles_and_subjects=S.mean((0, 1)).tolist(), sd_of_group_mean=S.mean(0).std(0).tolist())
        subs, X = stack(meg, f'olc/grad/prho_crossnobis_{m}')
        if X is not None:
            san[f'pre_onset_{m}'] = dict(per_window_mean=X[:, pre].mean(0).tolist(), mean=float(X[:, pre].mean()), descriptive=True)
    res['sanity'] = san
    # ---- baselines & decoding -------------------------------------------------------------------------
    bk = {}
    for data, typ in ((meg, 'grad'), (eeg, 'eeg')):
        for key in ('u1_real', 'anova_F'):
            subs, X = stack(data, f'olc/{typ}/{key}')
            if X is None:
                continue
            Xc = X.mean(1)  # mean over channels -> (N, W)
            if key == 'u1_real':
                bk[f'{typ}/{key}'] = tc_tests({s: {'x': Xc[i]} for i, s in enumerate(subs)}, ['x'], wins, cfg).get('x')
            else:
                bk[f'{typ}/{key}'] = dict(mean_over_channels=Xc.mean(0).tolist(), descriptive=True, subjects=subs)
        dec_keys = ml.all_decoding_outputs(cfg)
        kk = [f'olc/{typ}/gfp_prho_{m}' for m in ml.get(cfg)['display_models']] + [f'olc/{typ}/{k}' for k in dec_keys] + \
             [f'olc/{typ}/{k}_minus_null' for k in dec_keys]
        bk.update({f'{typ}/{k.split("/")[-1]}': v for k, v in tc_tests(data, kk, wins, cfg).items()})
        for k in dec_keys:
            if f'{typ}/{k}' in bk:
                bk[f'{typ}/{k}']['role'] = 'descriptive (theoretical chance / raw r; below-chance bias under the null, see *_minus_null)'
            if f'{typ}/{k}_minus_null' in bk:
                bk[f'{typ}/{k}_minus_null']['role'] = 'primary decoding statistic: observed minus the participant permutation-null mean (empirical chance)'
    for typ, data in (('grad', meg),):
        for key, hname in ml.decoding_keys(cfg):
            wsel = hw[hname]
            for suffix in ('_minus_null', ''):
                subs, X = stack(data, f'olc/{typ}/{key}{suffix}')
                if X is not None:
                    r = st.signflip_one_sided(X[:, wsel].mean(1))
                    r.update(window=hname, subjects=subs, per_subject=X[:, wsel].mean(1).tolist(),
                             role='side-by-side comparison with RSA (not a primary test)' + ('' if suffix else '; raw metric, descriptive'))
                    bk[f'{typ}/{key}{suffix}/{hname}_window_test'] = r
            # FIX-10: second group test from the saved per-participant nulls (Stelzer et al. 2013)
            subs, X = stack(data, f'olc/{typ}/{key}')
            subs_n, Nl = stack(data, f'olc/{typ}/{key}_null')
            if X is not None and Nl is not None and subs == subs_n and len(subs) >= 3:
                r = st.stelzer_group_test(X[:, wsel].mean(1), [n_[:, wsel].mean(1) for n_ in Nl], cfg['decoding']['stelzer_n_draw'],
                                          cfg['decoding']['stelzer_seed'])
                r.update(window=hname, subjects=subs, role='second group test (labelled): raw metric against the group null built from the per-participant permutation nulls')
                bk[f'{typ}/{key}/stelzer/{hname}_window_test'] = r
    res['baselines_and_decoding'] = bk
    # ---- EEG estimation ---------------------------------------------------------------------------------
    est = {}
    for m, hname in ml.get(cfg)['eeg_estimation']:
        wsel = hw[hname]
        for v in ('olc', 'unc'):
            for d in dists[m]:
                subs, X = stack(eeg, f'{v}/eeg/prho_{d}_{m}')
                if X is not None and len(subs) >= 3:
                    e = st.estimation(X[:, wsel].mean(1))
                    e.update(subjects=subs, window=hname, note='estimation only; no confirmatory test')
                    est[f'{m}/{v}/{d}/{hname}_window'] = e
    res['eeg_estimation'] = est
    return res


def source_section(cfg, z, tag):
    wins = windows(cfg)
    coh = cfg['cohorts']
    meg = load_subjects(cfg, 'megsource', coh['meg_source'], tag)
    eeg = load_subjects(cfg, 'eegsource', coh['eeg_source'], tag)
    dists = {m: d['neural_distances'] for m, d in ml.get(cfg)['models'].items()}
    keys = [f'{v}/{r}/prho_{d}_{m}' for v in ('olc', 'unc') for r in cfg['source']['rois'] for d in ('crossnobis', 'correlation')
            for m in ml.models(cfg) if d in dists[m]]
    res = dict(n_meg=len(meg), n_eeg=len(eeg), meg_time_courses=tc_tests(meg, keys, wins, cfg))
    ctf = {}
    for s in meg:
        p = Path(cfg['real']) / 'results' / 'subjects' / f'{s}_megsource{tag}.json'
        if p.exists():
            ctf[s] = json.loads(p.read_text())['meta'].get('ctf')
    res['ctf'] = ctf
    import group_extras as gx
    res['ctf_profile'] = gx.ctf_profile_summary(cfg, tag, list(meg))  # FIX-6
    est = {}
    H = cfg['hypotheses']
    for arm in ('shrunk', 'isotropic'):
        for r in cfg['source']['rois']:
            for m, hname in ml.get(cfg)['eeg_source_estimation']:
                wsel = window_indices_inside(wins, *H[hname]['window_ms'])
                subs, X = stack(eeg, f'{arm}_olc/{r}/prho_crossnobis_{m}')
                if X is not None and len(subs) >= 3:
                    e = st.estimation(X[:, wsel].mean(1))
                    e.update(subjects=subs, note='EEG source N=5, estimation only')
                    est[f'{arm}/{r}/{m}'] = e
    res['eeg_source_estimation'] = est
    return res


def c4_section(cfg, z, tag, mne):
    import geometry as geo
    wins = windows(cfg)
    g = geo.fsaverage_geometry(cfg, mne)
    meg = load_subjects(cfg, 'megsource', cfg['cohorts']['meg_source'], tag)
    wsel = window_indices_inside(wins, *cfg['source']['c4_window_ms'])
    res, maps = {}, {}
    dists = {m: d['neural_distances'] for m, d in ml.get(cfg)['models'].items()}
    for d in ('crossnobis', 'correlation'):
        arrs = {}
        for m in cfg['source']['c4_models']:  # plan c4 models (v3: A1, B1) and contrasts (v3: A1 - B1)
            if d not in dists[m]:
                continue
            subs_m, Xm_ = stack(meg, f'olc/searchlight/{d}_{m}')
            if Xm_ is not None and Xm_.shape[2] == len(wins):
                arrs[m] = (subs_m, Xm_)
        items = [(m, arrs[m][1], arrs[m][0]) for m in arrs]
        for a_, b_ in cfg['source']['c4_contrasts']:
            if a_ in arrs and b_ in arrs:
                if arrs[a_][0] != arrs[b_][0]:
                    raise AssertionError(f'C4 contrast {a_}-{b_}: participant lists differ')
                items.append((f'{a_}_minus_{b_}', arrs[a_][1] - arrs[b_][1], arrs[a_][0]))
        for name, X, subs in items:
            Xw = X[:, :, wsel].mean(2)
            r = st.cluster_test_graph(Xw, g['adjacency'], cfg['cluster']['t_threshold_two_sided_p'], cfg['cluster']['exhaustive_max_n'])
            maps[f'{d}_{name}_mean'] = Xw.mean(0)
            maps[f'{d}_{name}_per_participant'] = Xw.astype(np.float32)
            maps[f'{d}_{name}_subjects'] = np.array(subs)
            maps[f'{d}_{name}_t'] = r.pop('t')
            r.pop('null_max_abs_mass')
            res[f'{d}/{name}/window_{cfg["source"]["c4_window_ms"]}'] = dict(r, subjects=subs, test='two-sided exhaustive sign-flip spatial cluster mass on fsaverage ico4 adjacency')
            if d == 'crossnobis':
                r2 = st.cluster_test_graph(X, g['adjacency'], cfg['cluster']['t_threshold_two_sided_p'], cfg['cluster']['exhaustive_max_n'])
                r2.pop('t')
                r2.pop('null_max_abs_mass')
                for c in r2['clusters']:
                    c['nodes'] = c['nodes'][:50]
                res[f'{d}/{name}/spatiotemporal'] = dict(r2, role='secondary')
    # exploratory whole-cortex searchlight maps for the v2 models (crossnobis), labelled exploratory
    for m in cfg['source']['searchlight_exploratory_models']:
        subs, X = stack(meg, f'olc/searchlight/crossnobis_{m}')
        if X is None or X.shape[2] != len(wins):
            continue
        Xw = X[:, :, wsel].mean(2)
        r = st.cluster_test_graph(Xw, g['adjacency'], cfg['cluster']['t_threshold_two_sided_p'], cfg['cluster']['exhaustive_max_n'])
        maps[f'crossnobis_{m}_mean'] = Xw.mean(0)
        maps[f'crossnobis_{m}_per_participant'] = Xw.astype(np.float32)
        maps[f'crossnobis_{m}_subjects'] = np.array(subs)
        maps[f'crossnobis_{m}_t'] = r.pop('t')
        r.pop('null_max_abs_mass')
        res[f'crossnobis/{m}/window_{cfg["source"]["c4_window_ms"]}'] = dict(r, subjects=subs, label='EXPLORATORY (v2 model; whole-cortex searchlight)')
    return res, maps


def c8_predictions_from_disk(cfg):
    d8 = Path(cfg['real']) / 'results' / 'c8'

    def load(s, Hn, M):
        return [np.load(x) for x in sorted(d8.glob(f'{s}_{Hn}_{M}_r*.npy'))]
    return load


def c8_section(cfg, z, tag, mne, pred_loader=None):
    c8 = cfg['c8']
    wins = windows(cfg)
    pred_loader = pred_loader or c8_predictions_from_disk(cfg)
    meg = load_subjects(cfg, 'megsource', cfg['cohorts']['meg_source'], tag)
    rng = np.random.default_rng(c8['seed'])
    res = {}
    for M in c8['models']:
        wsel = window_indices_inside(wins, *c8['observed_window_ms'][M])
        subs, Obs = stack(meg, f'olc/searchlight/crossnobis_{M}')
        if Obs is None:
            continue
        Obs = Obs[:, :, wsel].mean(2)  # (N, V)
        pred = {}
        for Hn in c8['hypotheses']:
            P = []
            for s in subs:
                f = pred_loader(s, Hn, M)
                if f:
                    P.append(np.mean(f, 0))
            if len(P) == len(subs):
                pred[Hn] = np.stack(P)
        if not pred:
            continue
        boot = rng.integers(0, len(subs), size=(c8['n_boot'], len(subs)))
        out = {}
        best_counts = {h: 0 for h in pred}
        rb_all = {}
        for Hn, P in pred.items():
            st.require_finite(Obs, f'C8 observed {M}')
            st.require_finite(P, f'C8 prediction {Hn} {M}')
            ok = np.ones(Obs.shape[1], bool)
            r_obs = float(np.corrcoef(Obs[:, ok].mean(0), P[:, ok].mean(0))[0, 1])
            rb = np.array([np.corrcoef(Obs[b][:, ok].mean(0), P[b][:, ok].mean(0))[0, 1] for b in boot])
            rb_all[Hn] = rb
            out[Hn] = dict(r=r_obs, ci95=np.percentile(rb, [2.5, 97.5]).tolist(), n_boot=c8['n_boot'])
        Rb = np.stack([rb_all[h] for h in pred])
        for i, h in enumerate(pred):
            out[h]['p_best_bootstrap'] = float(np.mean(np.argmax(Rb, 0) == i))
        out['best'] = max(pred, key=lambda h: out[h]['r'])
        out['subjects'] = subs
        out['observed_window_ms'] = c8['observed_window_ms'][M]
        out['expectation_stated_beforehand'] = 'H_lang expected to fit no better than H_early or H_assoc for acoustic and phonetic models'
        res[M] = out
    return res


def selftest(cfg, z):
    """Exercise the group functions on fake participants derived from random data (no real results)."""
    rng = np.random.default_rng(0)
    N, W = 12, len(windows(cfg))
    X = rng.standard_normal((N, W)) * 0.02 + 0.01
    print('signflip', st.signflip_one_sided(X[:, 10]))
    print('cluster1d', {k: v for k, v in st.cluster_test_1d(X).items() if k in ('clusters', 'n_signs')})
    D = rng.random((N, 5, rc.NP))
    m0 = ml.hypotheses(cfg)[0][1]
    ps = ml.stat_for(cfg, z, [m0])
    Rr = np.stack([ps.resid_data(D[i]) for i in range(N)])
    perms = st.block_permutations(z['word_type_id'], 201, 1)
    fl = st.freedman_lane_group(Rr, ps.models[m0], ps.Z, rc.perm_index_table(perms), [0, 1, 2])
    print('freedman-lane on noise: p', fl['p_one_sided'])
    print('noise ceiling', {k: np.round(v, 3).tolist() for k, v in st.noise_ceiling(Rr).items() if k in ('upper', 'lower')})
    print('estimation', st.estimation(rng.standard_normal(8) * 0.02 + 0.01))
    import scipy.sparse as sp
    adj = sp.diags([np.ones(99), np.ones(99)], [-1, 1], shape=(100, 100))
    Y = rng.standard_normal((9, 100))
    Y[:, 40:50] += 1.5
    r = st.cluster_test_graph(Y, adj)
    print('graph cluster', [(c['sign'], c['n_nodes'], round(c['p_fwer'], 4)) for c in r['clusters'][:3]])


SECTIONS = ['sensor', 'source', 'c4', 'c8', 'srcregr', 'sensor_sl', 'fig3b', 'fusion']


def run_section(sec, cfg, z, tag, out, mne, prov_inputs, pred_loader=None):
    """One group section, as run by main() and by the self-test (FIX-3: the self-test goes through
    exactly this path). Writes group_<sec><tag>.json and the section's npz files into out."""
    import group_extras as gx
    prov = Provenance(__file__, inputs=prov_inputs)
    if sec == 'sensor':
        r = sensor_section(cfg, z, tag)
        pp = sensor_per_participant(cfg, tag)
        save_npz(out / f'group_sensor_per_participant{tag}.npz', prov.finish(), **pp)
        r['per_participant_file'] = f'group_sensor_per_participant{tag}.npz'
        m0 = ml.hypotheses(cfg)[0][1]
        r['per_participant_shapes'] = {k: list(v.shape) for k, v in pp.items() if k.endswith(f'prho_crossnobis_{m0}') and k.startswith('olc__')}
        rd = gx.group_rank_rdm(cfg, z, tag, load_subjects)
        if rd is not None:
            arrays, info = rd
            save_npz(out / f'group_rdm_grad_crossnobis{tag}.npz', prov.finish(), **arrays)
            r['group_rank_rdm'] = info
    elif sec == 'source':
        r = source_section(cfg, z, tag)
        pp = {}
        for kind, coh in (('megsource', 'meg_source'), ('eegsource', 'eeg_source')):
            pp.update({f'{kind}__{k}': v for k, v in per_participant_arrays(load_subjects(cfg, kind, cfg['cohorts'][coh], tag)).items()})
        save_npz(out / f'group_source_per_participant{tag}.npz', prov.finish(), **pp)
        maps = gx.ctf_maps(cfg, load_subjects(cfg, 'megsource', cfg['cohorts']['meg_source'], tag))
        if maps:
            save_npz(out / f'group_ctf_maps{tag}.npz', prov.finish(), **maps)
    elif sec == 'c4':
        r, maps = c4_section(cfg, z, tag, mne)
        save_npz(out / f'C4_maps{tag}.npz', prov.finish(), **maps)
    elif sec == 'c8':
        r = c8_section(cfg, z, tag, mne, pred_loader=pred_loader)
    elif sec == 'srcregr':
        r, maps = gx.source_regression_section(cfg, tag, mne, load_subjects)
        save_npz(out / f'srcregr_maps{tag}.npz', prov.finish(), **maps)
    elif sec == 'sensor_sl':
        r, maps = gx.sensor_searchlight_section(cfg, tag, load_subjects)
        save_npz(out / f'sensor_searchlight_and_topo{tag}.npz', prov.finish(), **maps)
    elif sec == 'fig3b':
        r, arrays = gx.fig3b_section(cfg, tag, load_subjects)
        save_npz(out / f'fig3b_common_metric{tag}.npz', prov.finish(), **arrays)
    elif sec == 'fusion':
        r, arrays = gx.fusion_section(cfg, z, tag, load_subjects)
        save_npz(out / f'fusion_meg_eeg{tag}.npz', prov.finish(), **arrays)
    else:
        raise ValueError(sec)
    r['provenance'] = prov.finish()
    write_json(out / f'group_{sec}{tag}.json', r)
    return r


def selftest_plumbing(cfg, z, tag='_SMOKE'):
    """Run every group section end to end through run_section (the main() path) on fake cohorts: each
    cohort member is the smoke participant's per-subject result files plus independent Gaussian noise
    (searchlight maps and C8 predictions are pure noise). Checks plumbing, shapes and run time only;
    writes results/group_selftest/."""
    import time
    import mne
    import geometry as geo
    S = cfg['smoke_participant']
    rng = np.random.default_rng(1)
    d = Path(cfg['real']) / 'results' / 'subjects'
    base = {}
    for p in sorted(d.glob(f'{S}_*{tag}.npz')):
        kind = p.name[len(S) + 1:-len(tag) - 4]
        zz = np.load(p, allow_pickle=True)
        base[kind] = {k.replace('__', '/'): zz[k] for k in zz.files if k != 'provenance_json'}
    W = len(windows(cfg))
    V = geo.fsaverage_geometry(cfg, mne)['adjacency'].shape[0]

    def fake(cfg_, kind, subjects, tag_=''):
        out = {}
        for s in subjects:
            dd = {}
            for k, v in base.get(kind, {}).items():
                v = np.asarray(v)
                if v.dtype.kind == 'f' and v.size > 1 and 'searchlight' not in k and np.isfinite(v).all():
                    sd = float(np.std(v)) or 1.0
                    dd[k] = (v + rng.standard_normal(v.shape) * (0.5 * sd + 1e-12)).astype(v.dtype)
                elif 'searchlight' not in k:
                    dd[k] = v
            if kind == 'megsource':
                for k in [k for k in base.get(kind, {}) if 'searchlight' in k and k.split('/')[-1] != 'lw_shrinkage']:
                    dd[k] = (rng.standard_normal((V, W)) * 0.05).astype(np.float32)
            out[s] = dd
        return out

    globals()['load_subjects'] = fake
    out = Path(cfg['real']) / 'results' / 'group_selftest'
    out.mkdir(parents=True, exist_ok=True)
    timing = {}
    zpath = load_models(cfg)[1]
    checks = {}
    for sec in SECTIONS:
        t0 = time.time()
        try:
            r = run_section(sec, cfg, z, '', out, mne, [zpath], pred_loader=lambda s, h, m: [rng.standard_normal(V) * 0.05])
            checks[sec] = 'ok'
        except FileNotFoundError as e:  # a per-participant input the smoke participant does not have
            checks[sec] = f'skipped: {e}'
            continue
        timing[sec] = time.time() - t0
        print(sec, f'{timing[sec]:.1f}s', 'top-level keys:', sorted(r)[:12], flush=True)
    pp = np.load(out / 'group_sensor_per_participant.npz', allow_pickle=True)
    nW = len(windows(cfg))
    m0 = ml.hypotheses(cfg)[0][1]
    shapes = {t: list(pp[f'olc__{t}__prho_crossnobis_{m0}'].shape) for t in ('grad', 'mag', 'eeg')}
    assert shapes['grad'] == [len(cfg['cohorts']['meg_sensor']), nW], shapes
    assert shapes['mag'] == [len(cfg['cohorts']['meg_sensor']), nW], shapes
    assert shapes['eeg'] == [len(cfg['cohorts']['eeg_sensor']), nW], shapes
    write_json(out / 'selftest_timing.json', dict(timing_s=timing, smoke_tag=tag, sections=checks, per_participant_shapes=shapes,
                                                 SELFTEST='fake cohort: smoke participant + noise; not a result'))


def main():
    set_single_thread_env()
    ap = argparse.ArgumentParser()
    ap.add_argument('--section', default='all', help='all (sensor, source, c4, srcregr, sensor_sl, fig3b, fusion) or one of ' + ', '.join(SECTIONS))
    ap.add_argument('--subjects-tag', default='')
    ap.add_argument('--selftest', action='store_true')
    ap.add_argument('--selftest-tag', default='_SMOKE')
    a = ap.parse_args()
    cfg = load_config()
    z, zpath = load_models(cfg)
    if a.selftest:
        selftest(cfg, z)
        selftest_plumbing(cfg, z, a.selftest_tag)
        return
    import mne
    out = Path(cfg['real']) / 'results' / 'group'
    out.mkdir(parents=True, exist_ok=True)
    secs = [s_ for s_ in SECTIONS if s_ != 'c8'] if a.section == 'all' else [a.section]
    for s_ in secs:
        inputs = [zpath] + sorted((Path(cfg['real']) / 'results' / 'subjects').glob(f'*{a.subjects_tag}.npz'))
        if s_ == 'c8':
            inputs += sorted((Path(cfg['real']) / 'results' / 'c8').glob('*.npy'))
        run_section(s_, cfg, z, a.subjects_tag, out, mne, inputs)
        print('wrote', out / f'group_{s_}{a.subjects_tag}.json', flush=True)


if __name__ == '__main__':
    main()
