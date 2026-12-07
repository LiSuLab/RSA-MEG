#!/usr/bin/env python3
"""Theory models C and D (PI decision D8; DEVIATIONS DV-C12, DV-C12a): plan v2 block, validation, evaluation.

The plan v2 key analysis_plan.theory_models (MODELS_FROZEN.json) names every theory model, its RDMs and its
covariate set. model_layer.py ignores the key, so the stage-2 pipeline and plan v1 are unaffected.

Evaluation (main) runs on the SAVED per-participant data RDMs, with the windows, statistic, cohorts, sensor
types, data versions and distances of the A1/B1/A2 time courses (group_real.sensor_section / source_section):
  per participant: partial Spearman (plan rank_statistic) of every theory RDM with every saved data RDM
    sensor  {olc,unc} x {grad,mag} (MEG-sensor cohort), {olc,unc} x eeg (EEG-sensor cohort) x {crossnobis,correlation}
    source  {olc,unc} x {HG,STG} (MEG-source cohort) x {crossnobis,correlation}
    covariates: C = the frozen set; D_x = the frozen set + D_x_prev + D_x_next + D_x_dsurp + SAMEWORD
  group: two-sided 1-D cluster-mass exhaustive sign-flip test over the 31 windows (st.cluster_test_1d, config
    cluster), MEG labelled as the A1/B1/A2 time courses, EEG descriptive; the C layer x time panel; the C
    layer-latency summary (Spearman of layer index with the group-mean peak latency, participant bootstrap CI).
  QC: A1/B1/A2 partial rho recomputed from the saved RDMs with the same code path, compared with the saved values.
Writes real/results/theory/<S>_theory.npz and real/results/group/group_theory_models.json/.npz.
Usage: theory_models.py   (venv python, unpinned: needs plan v2 in MODELS_FROZEN.json)
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

C_LAYERS = 13
D_MODELS = ('q14', 'g12')
LATENCY_SEED = 20261300
LATENCY_NBOOT = 10000


def theory_block(cfg, feat_json):
    """The analysis_plan.theory_models entry of plan v2 (called by d8_freeze_v2.py)."""
    cj = feat_json['C_hubert']
    c_rdms = [f'C_L{L:02d}' for L in range(C_LAYERS)]
    d = {}
    for x in D_MODELS:
        j = feat_json[f'D_{x}']
        d[f'D_{x}'] = dict(
            family='D', label=f"{j['label']}, layer {j['layer']} of {j['n_layers']}", rdms=[f'D_{x}'],
            extra_covariates=[f'D_{x}_prev', f'D_{x}_next', f'D_{x}_dsurp', 'SAMEWORD'],
            features=f'D_{x}_state_z',
            definition=('M-COMP section 2 E1 (mcomp_extract_nets.py port, d8_extract_llm.py): one causal fp32 CPU forward pass over the '
                        '1,396 MFA speech words joined by spaces (no punctuated transcript exists); hidden_states[31] (index 0 = '
                        'embeddings, L = output of decoder layer L) at the target\'s last sub-token; z-score per dimension; '
                        'correlation distance. Covariates: the same construction at the previous / next narrative word, '
                        '|delta surprisal| (sum of -log2 p over the target\'s sub-tokens) and SAMEWORD'),
            model_path=j['path'], layer=j['layer'], n_layers=j['n_layers'], bos_prepended=j['bos_prepended'],
            text_md5=j['text_md5'], features_file_md5=j['output_md5'],
            searchlight='later D-only MEG source pass (C4 style, MEG source N=9), after G2 stage 2/3',
            c8=('C8 model set A1 + D_q14 (D_q14 replaces B1 if the budget is tight)' if x == 'q14' else None))
    return dict(
        decision='PI decision D8 (2026-12-04); DEVIATIONS DV-C12, DV-C12a',
        role=('theory models in the main analysis alongside A1/B1/A2; no confirmatory hypothesis: H1/H2, alpha, the primary '
              'family and every plan v1 entry are unchanged; A1/B1/A2 are not partialled out of C or D (PI specification)'),
        statistic='analysis_plan.rank_statistic per participant and window on the saved per-participant data RDMs; covariates = '
                  'analysis_plan.covariates + the model\'s extra_covariates',
        windows='every analysis window (config windows: -200..600 ms, 50 ms wide, 25 ms step)',
        test='two-sided 1-D cluster mass over windows, exhaustive sign-flip (config cluster), as for the A1/B1/A2 time courses',
        data=dict(sensor=dict(meg_sensor=['grad', 'mag'], eeg_sensor=['eeg'], versions=['olc', 'unc'], distances=['crossnobis', 'correlation'],
                              eeg_label='descriptive (as for A1/B1/A2)'),
                  meg_source_rois=dict(cohort='meg_source', rois=sorted(cfg['source']['rois']), versions=['olc', 'unc'],
                                       distances=['crossnobis', 'correlation'])),
        models=dict(
            C=dict(family='C', label='HuBERT-base English (facebook/hubert-base-ls960 @ dba3bb02), hidden states 0-12',
                   rdms=c_rdms, extra_covariates=[], features='C_hubert_layers',
                   definition=('M-COMP section 2 E2 (d8_extract_hubert.py): audio onset-8 s .. onset+4 s, 16 kHz, segment normalised; '
                               'all 13 hidden states; mean of the frames starting in [onset, onset+200 ms); z-score; correlation distance'),
                   files=cj['files'], revision=cj['revision'], features_file_md5=cj['output_md5'],
                   layer_latency=dict(sensor='grad', version='olc', distance='crossnobis',
                                      peak='window centre of the maximum group-mean partial rho among the windows starting at or after 0 ms',
                                      statistic='Spearman(layer index 0-12, peak latency)', ci='95% percentile, participant bootstrap',
                                      n_boot=LATENCY_NBOOT, seed=LATENCY_SEED, best_layer_selection=False),
                   searchlight='later C-only MEG source pass, after G2 stage 2/3'),
            **d))


def validate(plan, rdm_names, npz_keys):
    tmb = plan.get('theory_models')
    if tmb is None:
        raise ValueError('analysis_plan has no theory_models (plan v2)')
    err = []
    names = set(rdm_names)
    for m, d in tmb['models'].items():
        for r in d['rdms'] + d['extra_covariates']:
            if r not in names:
                err.append(f'{m}: RDM {r} not in the npz')
        if d.get('features') and d['features'] not in npz_keys:
            err.append(f'{m}: features {d["features"]} not in the npz')
        for r in d['rdms']:
            if r in plan['models'] or r in plan['covariates']:
                err.append(f'{m}: {r} clashes with a plan v1 model/covariate')
    if err:
        raise ValueError('theory_models invalid: ' + '; '.join(err))


def stats(cfg, z):
    """{model: PartialSpearman over its RDMs with its covariate set}."""
    import model_layer as ml
    plan = ml.get(cfg)
    covs = [z[f'rdm_{c}'] for c in plan['covariates']]
    out = {}
    for m, d in plan['theory_models']['models'].items():
        out[m] = ml.make_stat(cfg, {r: z[f'rdm_{r}'] for r in d['rdms']}, covs + [z[f'rdm_{c}'] for c in d['extra_covariates']])
    return out


def participant(cfg, z, S, kinds):
    """Per-participant partial rho of every theory RDM with every saved data RDM of S."""
    import model_layer as ml
    d = Path(cfg['real']) / 'results' / 'subjects'
    ps = stats(cfg, z)
    ref = ml.stat_for(cfg, z, ['A1', 'B1', 'A2'])
    res, qc = {}, {}
    for kind, groups in kinds:
        p = d / f'{S}_{kind}.npz'
        if not p.exists():
            raise FileNotFoundError(p)
        q = np.load(p, allow_pickle=True)
        for g in groups:
            for v in ('olc', 'unc'):
                for dist in ('crossnobis', 'correlation'):
                    key = f'{v}__{g}__rdm_{dist}'
                    if key not in q.files:
                        continue
                    D = np.asarray(q[key], np.float64)
                    for m, st_ in ps.items():
                        for r, val in st_(D).items():
                            res[f'{kind}/{v}/{g}/prho_{dist}_{r}'] = val
                    for r, val in ref(D).items():
                        k0 = f'{v}__{g}__prho_{dist}_{r}'
                        if k0 in q.files:
                            qc[f'{kind}/{v}/{g}/{dist}/{r}'] = float(np.max(np.abs(np.asarray(q[k0], float) - val)))
    return res, qc, [str(d / f'{S}_{k}.npz') for k, _ in kinds]


def layer_latency(X, wins, seed, n_boot):
    """X (N, 13, W): per-participant partial rho. Spearman(layer, group-mean peak latency) + bootstrap CI."""
    from scipy.stats import spearmanr
    post = [k for k, w in enumerate(wins) if w['start_ms'] >= 0]
    cen = np.array([wins[k]['centre_ms'] for k in post])
    L = np.arange(X.shape[1])

    def stat(Xs):
        pk = cen[np.argmax(Xs.mean(0)[:, post], axis=1)]
        r = spearmanr(L, pk)[0] if np.ptp(pk) > 0 else np.nan
        return r, pk

    r0, pk0 = stat(X)
    rng = np.random.default_rng(seed)
    N = X.shape[0]
    boots = np.array([stat(X[rng.integers(0, N, N)])[0] for _ in range(n_boot)])
    ok = np.isfinite(boots)
    return dict(spearman_layer_vs_peak_latency=float(r0), peak_latency_ms=pk0.tolist(),
                ci95=[float(np.percentile(boots[ok], 2.5)), float(np.percentile(boots[ok], 97.5))] if ok.any() else None,
                n_boot=n_boot, n_boot_defined=int(ok.sum()), seed=seed, n=N,
                peak_search_windows_ms=[[wins[k]['start_ms'], wins[k]['stop_ms']] for k in post])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--subjects-tag', default='')
    a = ap.parse_args()
    from common import Provenance, load_config, save_npz, set_single_thread_env, windows, write_json
    import model_layer as ml
    import stats_real as st
    set_single_thread_env()
    cfg = load_config()
    plan = ml.get(cfg)
    if plan.get('version') != 2 or 'theory_models' not in plan:
        raise SystemExit('the plan in force is not plan v2 (theory_models missing); unset WC_MODELS_FROZEN')
    fr = json.loads(ml.frozen_path(cfg).read_text())
    zpath = Path(fr['models_npz'])
    z = np.load(zpath, allow_pickle=True)
    validate(plan, [k[4:] for k in z.files if k.startswith('rdm_')], set(z.files))
    wins = windows(cfg)
    coh = cfg['cohorts']
    rois = sorted(cfg['source']['rois'])
    out_s = Path(cfg['real']) / 'results' / 'theory'
    out_g = Path(cfg['real']) / 'results' / 'group'
    out_s.mkdir(parents=True, exist_ok=True)
    jobs = {}
    for s in coh['meg_sensor']:
        jobs.setdefault(s, []).append(('sensor', ['grad', 'mag']))
    for s in coh['eeg_sensor']:
        jobs.setdefault(s, []).append(('sensor', ['eeg']))
    for s in coh['meg_source']:
        jobs.setdefault(s, []).append(('megsource', rois))
    data, qc_all, inputs = {}, {}, [zpath, ml.frozen_path(cfg)]
    for s in sorted(jobs, key=lambda x: int(x[1:])):
        kinds = {}
        for k, g in jobs[s]:
            kinds.setdefault(k, []).extend(g)
        res, qc, inp = participant(cfg, z, s, list(kinds.items()))
        prov = Provenance(__file__, inputs=[zpath] + inp)
        save_npz(out_s / f'{s}_theory{a.subjects_tag}.npz', prov.finish(), **{k.replace('/', '__'): v for k, v in res.items()})
        data[s] = res
        qc_all[s] = qc
        inputs += inp
        print(s, len(res), 'arrays; QC max |diff| A1/B1/A2:', max(qc.values()) if qc else None, flush=True)
    # ---- group ----------------------------------------------------------------------------------------
    tmods = plan['theory_models']['models']
    rdms = [r for d in tmods.values() for r in d['rdms']]

    def tc(kind, typ_or_roi, cohort):
        out = {}
        for v in ('olc', 'unc'):
            for dist in ('crossnobis', 'correlation'):
                for r in rdms:
                    k = f'{kind}/{v}/{typ_or_roi}/prho_{dist}_{r}'
                    subs = [s for s in coh[cohort] if s in data and k in data[s]]
                    if len(subs) < 3:
                        continue
                    X = np.stack([data[s][k] for s in subs])
                    t = st.cluster_test_1d(X, cfg['cluster']['t_threshold_two_sided_p'], cfg['cluster']['exhaustive_max_n'])
                    for c in t['clusters']:
                        c['start_ms'] = wins[c['start_win']]['start_ms']
                        c['end_ms'] = wins[c['end_win']]['stop_ms']
                    t['subjects'] = subs
                    out[f'{v}/{typ_or_roi}/prho_{dist}_{r}'] = t
        return out

    res = dict(windows=[[w['start_ms'], w['stop_ms']] for w in wins], analysis_plan=ml.describe(cfg),
               theory_models={m: dict(rdms=d['rdms'], extra_covariates=d['extra_covariates'], label=d['label']) for m, d in tmods.items()},
               covariates=list(plan['covariates']), cohorts={k: coh[k] for k in ('meg_sensor', 'eeg_sensor', 'meg_source')})
    res['time_courses_meg'] = {**tc('sensor', 'grad', 'meg_sensor'), **tc('sensor', 'mag', 'meg_sensor')}
    for k in res['time_courses_meg']:
        res['time_courses_meg'][k]['label'] = 'theory model time course (D8)'
    res['time_courses_eeg_descriptive'] = tc('sensor', 'eeg', 'eeg_sensor')
    res['meg_source_roi_time_courses'] = {}
    for r in rois:
        res['meg_source_roi_time_courses'].update(tc('megsource', r, 'meg_source'))
    # ---- C layer x time panel and layer-latency ----------------------------------------------------------
    arrays = {}
    panel = {}
    for typ, cohort in (('grad', 'meg_sensor'), ('mag', 'meg_sensor'), ('eeg', 'eeg_sensor')):
        for v in ('olc', 'unc'):
            for dist in ('crossnobis', 'correlation'):
                ks = [f'sensor/{v}/{typ}/prho_{dist}_{r}' for r in tmods['C']['rdms']]
                subs = [s for s in coh[cohort] if s in data and all(k in data[s] for k in ks)]
                if len(subs) < 3:
                    continue
                X = np.stack([[data[s][k] for k in ks] for s in subs])  # (N, 13, W)
                arrays[f'C_panel__{v}__{typ}__{dist}'] = X
                arrays[f'C_panel__{v}__{typ}__{dist}__subjects'] = np.array(subs)
                panel[f'{v}/{typ}/{dist}'] = dict(group_mean=X.mean(0).round(5).tolist(), n=len(subs), subjects=subs)
    res['C_layer_time_panel'] = panel
    ll = tmods['C']['layer_latency']
    kpan = f"C_panel__{ll['version']}__{ll['sensor']}__{ll['distance']}"
    res['C_layer_latency'] = layer_latency(arrays[kpan], wins, ll['seed'], ll['n_boot']) if kpan in arrays else None
    if res['C_layer_latency'] is not None:
        res['C_layer_latency'].update(sensor=ll['sensor'], version=ll['version'], distance=ll['distance'])
    # per-participant arrays of every theory key (exact tests recomputable)
    keys = sorted({k for d in data.values() for k in d})
    for k in keys:
        subs = [s for s in sorted(data, key=lambda x: int(x[1:])) if k in data[s]]
        arrays[k.replace('/', '__')] = np.stack([data[s][k] for s in subs])
        arrays[k.replace('/', '__') + '__subjects'] = np.array(subs)
    res['qc_reproduce_saved_A1_B1_A2'] = dict(max_abs_diff=float(max(max(q.values()) for q in qc_all.values() if q)),
                                             n_compared=int(sum(len(q) for q in qc_all.values())),
                                             note='saved data RDMs are float32; the saved prho were computed from float64 RDMs')
    prov = Provenance(__file__, inputs=inputs)
    save_npz(out_g / f'group_theory_models{a.subjects_tag}.npz', prov.finish(), **arrays)
    res['per_participant_file'] = f'group_theory_models{a.subjects_tag}.npz'
    res['provenance'] = prov.finish()
    write_json(out_g / f'group_theory_models{a.subjects_tag}.json', res)
    print('wrote', out_g / f'group_theory_models{a.subjects_tag}.json')


if __name__ == '__main__':
    main()
