#!/usr/bin/env python3
"""C0 — inventory and pipeline-equivalence check (spec §4.1).

Writes real/results/C0_inventory.json:
  * per cohort member: v2 data path and pipeline of origin, runs, channel counts, repetitions per
    word (v2 exports: retained playbacks; v3: single-playback epochs retained by the DV-C1 rule);
  * pipeline-equivalence check on E9/E10/E18 between the sensors_approved_v1 path and the
    source_samefold_nominal_export_v1 path: epoch correlation, RMS difference, A1 RSA time-course
    difference (frozen A1; correlation distance on the 0-300 ms exports, which is what both paths
    contain), decision rule outcome;
  * continuous cleaned data: existence of the caches (signal-level overlap correction feasibility).
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import Provenance, load_config, set_single_thread_env, write_json  # noqa: E402
import rsa_core as rc  # noqa: E402


def load_runs(paths):
    d = {}
    for p in paths:
        z = np.load(p, allow_pickle=True)
        d[p.name.split('_')[0]] = dict(data=z['data'].astype(np.float64), ch=[str(c) for c in z['feature_ids']],
                                       nave=z['actual_nave'] if 'actual_nave' in z.files else None, times=z['times'])
    return d


def v3_masks(cfg, subj, mne):
    """Rejection masks of the DV-C1 rule (MEG and EEG separately), computed from the caches."""
    import epochs_v3 as ev
    E = cfg['epochs']
    sf = E['sfreq']
    R = Path(cfg['root'])
    base = R / 'derivatives' / subj / 'sensors_approved_v1'
    ecfg = json.loads((base / 'effective_config.json').read_text())
    projs = mne.read_proj(ecfg['ssp_projector_path'], verbose=False)
    tgt, _ = ev.story_words(cfg)
    i0, i1 = int(round(E['reject_tmin'] * sf)), int(round(E['reject_tmax'] * sf))
    out = dict(runs=[], mask_meg=[], mask_eeg=[], channels={})
    for r in ecfg['runs']:
        f = base / f"{r['id']}_preprocessed_raw.fif"
        if not f.exists():
            continue
        raw = mne.io.read_raw_fif(f, preload=True, verbose=False)
        raw.add_proj(projs, verbose=False)
        raw.apply_proj(verbose=False)
        picks = {t: mne.pick_types(raw.info, meg=t if t != 'eeg' else False, eeg=(t == 'eeg'), exclude='bads') for t in ('grad', 'mag', 'eeg')}
        out['channels'] = {t: int(len(p)) for t, p in picks.items()}
        out['bads'] = list(raw.info['bads'])
        Y = {t: raw.get_data(picks=p) for t, p in picks.items()}
        for al in r['audio_alignment']:
            if al['repeat_index'] not in r['included_repeat_indices']:
                continue
            ev_ = ev.to_200hz(al, tgt) - raw.first_samp
            idx = ev_[:, None] + np.arange(i0, i1 + 1)[None, :]
            inside = (idx[:, 0] >= 0) & (idx[:, -1] < raw.n_times)
            idx = np.clip(idx, 0, raw.n_times - 1)
            p2p = {t: (Y[t][:, idx].max(2) - Y[t][:, idx].min(2)).max(0) for t in Y}
            out['mask_meg'].append(inside & (p2p['grad'] <= E['reject_meg']['grad']) & (p2p['mag'] <= E['reject_meg']['mag']))
            out['mask_eeg'].append(inside & (p2p['eeg'] <= E['reject_eeg']['eeg']))
            out['runs'].append(f"{r['id']}/pb{al['repeat_index']}")
        del raw, Y
    mm = np.array(out['mask_meg']).T
    me = np.array(out['mask_eeg']).T
    return dict(playbacks=out['runs'], n_playbacks=len(out['runs']), channels=out['channels'], bads=out.get('bads'),
                reps_per_word_meg=dict(min=int(mm.sum(1).min()), median=float(np.median(mm.sum(1))), max=int(mm.sum(1).max()), per_word=mm.sum(1).tolist()),
                reps_per_word_eeg=dict(min=int(me.sum(1).min()), median=float(np.median(me.sum(1))), max=int(me.sum(1).max()), per_word=me.sum(1).tolist()),
                retained_fraction_meg=float(mm.mean()), retained_fraction_eeg=float(me.mean()))


def main():
    set_single_thread_env()
    import mne
    cfg = load_config()
    R = Path(cfg['root'])
    D = R / 'derivatives'
    prov = Provenance(__file__)
    t0 = time.time()
    coh = cfg['cohorts']
    members = sorted(set(sum(coh.values(), [])), key=lambda s: int(s[1:]))
    fallback = set(cfg['v2_meg_sensor_source_path_fallback'])
    inv = {}
    for s in members:
        sa = D / s / 'sensors_approved_v1'
        se = D / s / 'modality_meg_source_v1' / 'source_samefold_nominal_export_v1'
        ecfg = json.loads((sa / 'effective_config.json').read_text())
        rec = dict(cohorts=[k for k, v in coh.items() if s in v],
                   raw_runs=sorted(p.name for p in (R / 'data' / f'sub-{s}' / 'meg').glob(f'sub-{s}_task-en_run-*_meg.fif')),
                   caches={p.name: dict(bytes=p.stat().st_size) for p in sorted(sa.glob('run*_preprocessed_raw.fif'))},
                   effective_config=str(sa / 'effective_config.json'), ssp_projector=ecfg.get('ssp_projector_path'),
                   playbacks_per_run={r['id']: len([a for a in r['audio_alignment'] if a['repeat_index'] in r['included_repeat_indices']]) for r in ecfg['runs']},
                   sensors_approved_v1_status=json.loads((sa / 'participant_status.json').read_text()).get('status'))
        prov.add_inputs([sa / 'effective_config.json'])
        # v2 MEG sensor path (v2_05 l.~294-317)
        if s in coh['meg_sensor']:
            if s in fallback:
                files = sorted(se.glob('run*_grad.npz'))
                rec['v2_meg_sensor'] = dict(pipeline='source_samefold_nominal_export_v1 (107_export_MEG_samefold_source_and_sensors_v6.py; MEG-only rejection grad/mag)',
                                            path=str(se), runs=[f.name.split('_')[0] for f in files])
            else:
                runs_v2 = {'E1': ['run1', 'run2'], 'E9': ['run1', 'run2', 'run3', 'run4'], 'E10': ['run1', 'run2', 'run3', 'run4'],
                           'E11': ['run1', 'run3', 'run4'], 'E13': ['run1', 'run2', 'run4'], 'E18': ['run2', 'run3', 'run4']}[s]
                files = [sa / f'{r}_grad.npz' for r in runs_v2]
                rec['v2_meg_sensor'] = dict(pipeline='sensors_approved_v1 (01_preprocess_and_source.py; joint MEG+EEG rejection, complete-64-per-run gate)',
                                            path=str(sa), runs=runs_v2)
            nav = None
            for f in files:
                z = np.load(f, allow_pickle=True)
                rec['v2_meg_sensor'].setdefault('channels_grad', int(z['data'].shape[1]))
                if 'actual_nave' in z.files:
                    nav = z['actual_nave'] if nav is None else nav + z['actual_nave']
            # v2 retained playbacks per word, from the pipelines' own QA records
            runs_used = rec['v2_meg_sensor']['runs']
            if s in fallback:
                man = json.loads((D / s / 'modality_meg_source_v1' / 'input_manifest.json').read_text())
                per = [np.array(rr['retained_per_condition']) for rr in man['all_acquired_run_records'] if rr['run'] in runs_used]
            else:
                per = []
                for r in runs_used:
                    q = json.loads((sa / f'{r}_qa.json').read_text())['retained_per_condition']
                    per.append(np.array([q[c] for c in json.loads((R / cfg['paths']['condition_ids']).read_text())['condition_ids']]))
            nav = np.sum(per, 0)
            rec['v2_meg_sensor']['playbacks_per_word'] = dict(min=int(nav.min()), median=float(np.median(nav)), max=int(nav.max()))
        if s in coh['meg_source']:
            ops = sorted(p.name for p in (D / s / 'modality_meg_source_v1' / 'operators_nominal_output_v1').glob('run*_meg_operators_v1'))
            rec['v2_meg_source'] = dict(path=str(se), runs=sorted(p.name.split('_')[0] for p in se.glob('run*_meg_source.npz')), operators=ops)
        if s in coh['eeg_sensor']:
            base = D / s / 'sensors_included_folds_v2'
            base = base if (base / 'run1_eeg.npz').exists() else sa
            rec['v2_eeg_sensor'] = dict(path=str(base), note='v2_05 loaded runX_eeg.npz from sensors_included_folds_v2 if present else sensors_approved_v1')
        if s in coh['eeg_source']:
            rec['v2_eeg_source'] = dict(path=str(R / (cfg['paths']['v2_eeg_source_prepared'] if s == 'E10' else cfg['paths']['v2_eeg_source_full']) / s),
                                        v3_operators=str(R / cfg['paths']['v2_operators'] / s))
        tm = time.time()
        rec['v3_single_playback'] = v3_masks(cfg, s, mne)
        rec['v3_single_playback']['mask_time_s'] = time.time() - tm
        inv[s] = rec
        print(s, rec['v3_single_playback']['n_playbacks'], rec['v3_single_playback']['reps_per_word_meg']['median'], flush=True)

    # ---- pipeline-equivalence check -------------------------------------------------------------
    models_path = Path(cfg['real']) / 'models' / 'models_frozen.npz'
    models = np.load(models_path, allow_pickle=True)
    prov.add_inputs([models_path])  # FIX-7
    covs = [models[f'rdm_{c}'] for c in cfg['rsa']['covariates']]
    ps = rc.PartialSpearman({'A1': models['rdm_A1']}, covs)
    ps0 = rc.PartialSpearman({'A1': models['rdm_A1']}, [])
    wins = [w for w in [dict(start_ms=s0, stop_ms=s0 + 50, i0=int(s0 / 5), i1=int(s0 / 5) + 10) for s0 in range(0, 251, 25)]]
    check = {}
    all_r = []
    for s in cfg['pipeline_check_subjects']:
        sa = D / s / 'sensors_approved_v1'
        se = D / s / 'modality_meg_source_v1' / 'source_samefold_nominal_export_v1'
        res = {}
        for typ in ('grad', 'mag'):
            A = load_runs(sorted(sa.glob(f'run*_{typ}.npz')))
            B = load_runs(sorted(se.glob(f'run*_{typ}.npz')))
            prov.add_inputs(sorted(sa.glob(f'run*_{typ}.npz')) + sorted(se.glob(f'run*_{typ}.npz')))
            common = sorted(set(A) & set(B))
            per_run = {}
            for r in common:
                a, b = A[r], B[r]
                assert a['ch'] == b['ch'], 'channel order differs'
                rr = np.array([np.corrcoef(a['data'][c].ravel(), b['data'][c].ravel())[0, 1] for c in range(64)])
                rms = np.array([np.sqrt(np.mean((a['data'][c] - b['data'][c]) ** 2)) / np.sqrt(np.mean(a['data'][c] ** 2)) for c in range(64)])
                same_nave = None if a['nave'] is None or b['nave'] is None else int(np.sum(a['nave'] == b['nave']))
                per_run[r] = dict(r_median=float(np.median(rr)), r_min=float(rr.min()), rel_rms_diff_median=float(np.median(rms)),
                                  rel_rms_diff_max=float(rms.max()), conditions_with_equal_nave=same_nave,
                                  r_per_condition=rr.tolist(), rel_rms_per_condition=rms.tolist())
                if typ == 'grad':
                    all_r.extend(rr.tolist())
            # participant-level arrays exactly as v2 used them (mean over each path's runs)
            mA = np.mean([A[r]['data'] for r in sorted(A)], 0)
            mB = np.mean([B[r]['data'] for r in sorted(B)], 0)
            rp = np.array([np.corrcoef(mA[c].ravel(), mB[c].ravel())[0, 1] for c in range(64)])
            rdmA = rc.correlation_windows(mA[:, None].astype(np.float32), np.ones((64, 1), bool), wins)
            rdmB = rc.correlation_windows(mB[:, None].astype(np.float32), np.ones((64, 1), bool), wins)
            tcA, tcB = ps(rdmA)['A1'], ps(rdmB)['A1']
            tcA0, tcB0 = ps0(rdmA)['A1'], ps0(rdmB)['A1']
            res[typ] = dict(common_runs=common, runs_sensor_path=sorted(A), runs_source_path=sorted(B), per_common_run=per_run,
                            participant_level=dict(r_median=float(np.median(rp)), r_min=float(rp.min())),
                            a1_partial_rho_sensor_path=tcA.tolist(), a1_partial_rho_source_path=tcB.tolist(),
                            a1_partial_rho_abs_diff_max=float(np.max(np.abs(tcA - tcB))),
                            a1_spearman_sensor_path=tcA0.tolist(), a1_spearman_source_path=tcB0.tolist(),
                            a1_spearman_abs_diff_max=float(np.max(np.abs(tcA0 - tcB0))),
                            rdm_spearman_between_paths=[float(np.corrcoef(rc.rank_rows(rdmA)[k], rc.rank_rows(rdmB)[k])[0, 1]) for k in range(len(wins))])
        check[s] = res
    med = float(np.median(all_r))
    thr = cfg['pipeline_check_rule']['threshold_median_r']
    ar = np.array(all_r)
    n_diff = int(np.sum(ar < thr))
    pl = {s: {t: check[s][t]['participant_level']['r_median'] for t in check[s]} for s in check}
    rdm_r = [x for s in check for t in check[s] for x in check[s][t]['rdm_spearman_between_paths']]
    a1d = {t: float(max(check[s][t]['a1_partial_rho_abs_diff_max'] for s in check)) for t in ('grad', 'mag')}
    # FIX-5: both levels; the rule's statistic (same-run level) alone does not describe what v2 analysed
    decision = dict(
        statistic=cfg['pipeline_check_rule']['statistic'], value=med, threshold=thr, n_values=len(all_r),
        level_same_run=dict(what='same run, same condition, both v2 export paths (grad)', median_r=med, n_values=len(all_r),
                            n_conditions_below_threshold=n_diff, fraction_below_threshold=float(n_diff / len(all_r)),
                            r_range_below_threshold=[float(ar[ar < thr].min()), float(ar[ar < thr].max())] if n_diff else None,
                            cause='joint MEG+EEG rejection (sensor path) vs MEG-only rejection (source path) retained different epochs for these conditions'),
        level_participant=dict(what='participant level as v2 analysed it (mean over each path\'s own runs; the fallback path held only the source-eligible runs, 4-6 playbacks, MEG-only rejection)',
                               r_median_per_participant=pl, data_rdm_spearman_between_paths_range=[float(min(rdm_r)), float(max(rdm_r))],
                               a1_partial_rho_abs_diff_max=a1d),
        outcome=('rule satisfied at the same-run level (median r > threshold), but the two v2 paths are NOT equivalent at the participant level; '
                 'v3 takes the spec\'s "re-export all 12 from one path" branch: one extraction from the same cleaned continuous caches for every participant (DV-C1). '
                 'N = 12 kept; the v2 path difference is disclosed.') if med > thr else
                'NOT IDENTICAL at the same-run level -> re-export all 12 from one path (v3: one extraction for every participant, DV-C1)',
        do_not_write='the v2 paths were effectively identical')
    out = dict(spec='§4.1 C0', members=inv, pipeline_equivalence=dict(windows=[[w['start_ms'], w['stop_ms']] for w in wins],
               window_note='0-300 ms only: both existing export paths are cropped to 0-300 ms', rsa='frozen A1; correlation distance on condition-average channels x samples; partial Spearman with the frozen covariates (and plain Spearman)',
               subjects=check, decision=decision),
               continuous_data=dict(exists=all(len(inv[s]['caches']) > 0 for s in inv),
                                    what='derivatives/E*/sensors_approved_v1/run*_preprocessed_raw.fif: cleaned continuous data (SSS, 0.5-40 Hz FIR, EEG average reference, 200 Hz, double) written by 01_preprocess_and_source.py; the frozen EOG-SSP projector is applied by v3 on load',
                                    regeneration_needed=False, outcome='signal-level overlap correction (§4.3) feasible; fallback not needed'),
               elapsed_s=time.time() - t0, provenance=prov.finish())
    write_json(Path(cfg['real']) / 'results' / 'C0_inventory.json', out)
    print(json.dumps(decision, indent=1))


if __name__ == '__main__':
    main()
