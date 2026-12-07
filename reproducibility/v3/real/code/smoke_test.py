#!/usr/bin/env python3
"""G1 smoke test on the smoke participant (config smoke_participant; E9). Read-only on everything except
real/results/smoke_<S>.json.

Sections
  export_equivalence  v3 run averages (uncorrected, MEG-only mask) vs the v2 source-path exports of the
                      same runs (grad, mag: channels x 0-300 ms; MEG source: K of the same run applied to
                      the v3 run average vs the exported source estimate).
  overlap             lambda choice and CV curve per sensor type (from the epochs meta).
  sensor_rsa          A1 and B1 grad partial-rho time courses (crossnobis; olc and unc), H1/H2 values,
                      pre-onset windows, stimulus-label shuffle distribution, decoding time course.
  searchlight         summary of the one-window searchlight map (run_source --windows).
  sl_benchmark        per-centre overhead vs per-window cost of the searchlight on a fixed centre subset.
  timing              wall-clock of each measured component (read from the result files).
Usage: smoke_test.py [--sensor-tag _SMOKE] [--source-tag _SMOKE] [--bench-centres 200]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import Provenance, load_config, set_single_thread_env, window_indices_inside, windows, write_json  # noqa: E402
import model_layer as ml  # noqa: E402
import rsa_core as rc  # noqa: E402


def corr(a, b):
    a, b = np.ravel(a), np.ravel(b)
    return float(np.corrcoef(a, b)[0, 1])


def export_equivalence(cfg, S, E, mne, prov):
    from epochs_v3 import inverse_kernel
    R = Path(cfg['root'])
    se = R / 'derivatives' / S / 'modality_meg_source_v1' / 'source_samefold_nominal_export_v1'
    man_in = json.loads((R / 'derivatives' / S / 'modality_meg_source_v1' / 'input_manifest.json').read_text())
    keep_v2 = {rr['run']: np.array(rr['retained_per_condition']) for rr in man_in['all_acquired_run_records']}
    t = E['times']
    sel = (t >= -1e-9) & (t <= 0.3 + 1e-9)
    mask = E['mask_meg']
    rep_run = np.array([str(x) for x in E['rep_run']])
    out = {}
    for f in sorted(se.glob('run*_grad.npz')):
        run = f.name.split('_')[0]
        reps = np.flatnonzero(rep_run == run)
        m = mask[:, reps].astype(float)
        n = m.sum(1)
        res = dict(v3_playbacks_per_word=n.astype(int).tolist(),
                   v2_playbacks_per_word=keep_v2[run].astype(int).tolist() if run in keep_v2 else None)
        res['n_words_equal_count'] = None if res['v2_playbacks_per_word'] is None else int(np.sum(n == keep_v2[run]))
        avg = {}
        for typ in ('grad', 'mag'):
            z = np.load(se / f'{run}_{typ}.npz', allow_pickle=True)
            prov.add_inputs([se / f'{run}_{typ}.npz'])
            chs = list(E[f'ch_{typ}'])
            order = [chs.index(c) for c in z['feature_ids']]
            X = E[f'X_{typ}_unc'][:, reps][:, :, order]
            A = np.einsum('cr,crkt->ckt', m, X) / np.maximum(n, 1)[:, None, None]
            avg[typ] = (A, [chs[i] for i in order])
            B = z['data']
            Asel = A[:, :, sel]
            r = np.array([corr(Asel[c], B[c]) for c in range(64)])
            rms = np.array([np.sqrt(np.mean((Asel[c] - B[c]) ** 2) / np.mean(B[c] ** 2)) for c in range(64)])
            eq = n == keep_v2.get(run, np.full(64, -1))
            res[typ] = dict(r_median=float(np.median(r)), r_min=float(r.min()), rel_rms_median=float(np.median(rms)),
                            rel_rms_max=float(rms.max()),
                            r_median_equal_count_words=float(np.median(r[eq])) if eq.any() else None)
        # MEG source: kernel of this run applied to the v3 run average
        sp = se / f'{run}_meg_source.npz'
        opd = R / 'derivatives' / S / 'modality_meg_source_v1' / 'operators_nominal_output_v1' / f'{run}_meg_operators_v1'
        if sp.exists() and opd.exists():
            man = json.loads((opd / 'operators_manifest.json').read_text())
            K, chn, vertno, _ = inverse_kernel(man['runs'][0]['inv'], cfg['source']['nave'], cfg['source']['lambda2'])
            K2, _, _, _ = inverse_kernel(man['runs'][0]['inv'], 2, cfg['source']['lambda2'])
            megA = np.concatenate([avg['grad'][0], avg['mag'][0]], 1)
            megn = avg['grad'][1] + avg['mag'][1]
            Y = megA[:, [megn.index(c) for c in chn]][:, :, sel]
            Sv3 = np.einsum('sc,nct->nst', K, Y)
            z = np.load(sp, allow_pickle=True)
            prov.add_inputs([sp])
            ids = [f'lh:{int(v)}' for v in vertno[0]] + [f'rh:{int(v)}' for v in vertno[1]]
            pos = {s_: i for i, s_ in enumerate(ids)}
            ix = [pos[str(f)] for f in z['feature_ids']]
            B = z['data']
            r = np.array([corr(Sv3[c, ix], B[c]) for c in range(64)])
            sc = np.array([np.sum(Sv3[c, ix] * B[c]) / np.sum(Sv3[c, ix] ** 2) for c in range(64)])
            res['meg_source'] = dict(r_median=float(np.median(r)), r_min=float(r.min()),
                                     amplitude_ratio_v2_over_v3_median=float(np.median(sc)),
                                     kernel_rel_diff_nave1_vs_nave2=float(np.linalg.norm(K - K2) / np.linalg.norm(K)),
                                     n_sources_v2=int(len(ix)))
        out[run] = res
    return out


def decoding_null_check(cfg, E):
    """Decoding / regression on the smoke participant with all targets block-permuted at the word-type
    level (st.block_permutations): the null mean of every metric should be ~0."""
    import baselines as bl
    import stats_real as st
    from run_subject import load_models
    z, _ = load_models(cfg)
    wins = windows(cfg)
    X, mask = E['X_grad_olc'], E['mask_meg']
    Xm = bl.window_means(X, wins)
    Mw = np.einsum('cr,crfw->cfw', mask.astype(float), Xm) / np.maximum(mask.sum(1), 1)[:, None, None]
    d = cfg['decoding']
    perms = st.block_permutations(z['word_type_id'], d['null_check_n_perm'] + 1, d['null_check_seed'])[1:]
    out = {}
    t0 = time.time()
    for p in perms:
        r, _ = ml.decode(cfg, z, Mw, d, perm=p)
        for k, v in r.items():
            out.setdefault(k, []).append(v)
    res = {k: dict(null_mean=float(np.mean(v)), null_sd_of_window_mean=float(np.std(np.mean(v, 1))),
                   null_mean_per_window=np.mean(v, 0).tolist()) for k, v in out.items()}
    res['n_perm'] = int(len(perms))
    res['seconds'] = time.time() - t0
    return res


def sl_benchmark(cfg, S, n_centres, mne, tag=''):
    """Time the searchlight on a fixed subset of centres with 1 window and with all windows."""
    import geometry as geo
    from run_source import searchlight
    from run_subject import load_models, model_sets
    z, _ = load_models(cfg)
    ps, _, _ = model_sets(cfg, z)
    wins = windows(cfg)
    cache = Path(cfg['real']) / 'cache'
    mt = np.load(cache / f'{S}_megsrc_meta{tag}.npz', allow_pickle=True)
    g = geo.fsaverage_geometry(cfg, mne)
    A = geo.morph_matrix(cfg, S, mt['source_ids'], g['target_ids'])
    Sx = np.load(cache / f'{S}_megsrc_olc{tag}.npy', mmap_mode='r')
    t0 = time.time()
    F = np.empty((Sx.shape[0], Sx.shape[1], A.shape[0], Sx.shape[3]), np.float32)
    for c in range(Sx.shape[0]):
        for r in range(Sx.shape[1]):
            F[c, r] = A @ Sx[c, r]
    t_morph = time.time() - t0
    rng = np.random.default_rng(0)
    centres = np.sort(rng.choice(A.shape[0], n_centres, replace=False))
    models = cfg['source']['searchlight_models_both']
    res = dict(n_centres=n_centres, n_vertices=int(A.shape[0]), morph_s=t_morph,
               neighbourhood_size_median=float(np.median([len(g['neighbours'][v]) for v in centres])))
    for lab, ws, corr_ in (('w1_crossnobis', [wins[12]], False), ('w31_crossnobis', wins, False), ('w31_both', wins, True)):
        t0 = time.time()
        searchlight(F, mt['mask'], ws, g['neighbours'], ps, models, do_corr=corr_, centres=centres, log_every=0)
        res[f'{lab}_s_per_centre'] = (time.time() - t0) / n_centres
    res['per_window_s_per_centre_crossnobis'] = (res['w31_crossnobis_s_per_centre'] - res['w1_crossnobis_s_per_centre']) / (len(wins) - 1)
    res['overhead_s_per_centre'] = res['w1_crossnobis_s_per_centre'] - res['per_window_s_per_centre_crossnobis']
    res['full_map_all_windows_both_distances_min'] = res['w31_both_s_per_centre'] * A.shape[0] / 60
    res['full_map_all_windows_crossnobis_only_min'] = res['w31_crossnobis_s_per_centre'] * A.shape[0] / 60
    return res


def main():
    set_single_thread_env()
    import mne
    ap = argparse.ArgumentParser()
    ap.add_argument('--sensor-tag', default='_SMOKE')
    ap.add_argument('--source-tag', default='_SMOKE')
    ap.add_argument('--bench-centres', type=int, default=200)
    ap.add_argument('--skip-bench', action='store_true')
    a = ap.parse_args()
    cfg = load_config()
    S = cfg['smoke_participant']
    real = Path(cfg['real'])
    ep = real / 'cache' / f'{S}_epochs.npz'
    E = np.load(ep, allow_pickle=True)
    prov = Provenance(__file__, inputs=[ep])
    out = dict(subject=S)
    out['export_equivalence'] = export_equivalence(cfg, S, E, mne, prov)
    meta = json.loads((real / 'cache' / f'{S}_epochs_meta.json').read_text())
    out['overlap'] = {t: dict(alpha=d['alpha'], lambda_abs=d['lambda_abs'], cv_scores=d['cv_scores'],
                              alpha_at_grid_edge=d['alpha'] in (cfg['overlap']['alpha_grid'][0], cfg['overlap']['alpha_grid'][-1]),
                              pred_rms_ratio=d['pred_rms_ratio'], artifact_fraction=d['artifact_fraction'])
                      for t, d in meta['meta']['overlap'].items()}
    out['epochs_timing_s'] = meta['timing_s']
    # ---- sensor RSA ------------------------------------------------------------------------------------
    sp = real / 'results' / 'subjects' / f'{S}_sensor{a.sensor_tag}.npz'
    wins = windows(cfg)
    centres = [w['centre_ms'] for w in wins]
    hyps = ml.hypotheses(cfg)
    hw = {h: window_indices_inside(wins, *w) for h, _, w in hyps}
    mw = {m: hw[h] for h, m, _ in hyps}  # model -> windows of its hypothesis
    h1 = hw[hyps[0][0]]  # first hypothesis (v3 plan: H1)
    pre = window_indices_inside(wins, cfg['windows']['start_ms'], 0)
    if sp.exists():
        z = np.load(sp, allow_pickle=True)
        prov.add_inputs([sp])
        sr = dict(window_centres_ms=centres, pre_onset_windows=pre, **{f'{h}_windows': hw[h] for h in hw})
        for v in ('olc', 'unc'):
            for m in mw:
                k = f'{v}__grad__prho_crossnobis_{m}'
                if k not in z.files:
                    continue
                tc = z[k]
                sr[f'{v}_{m}'] = dict(timecourse=tc.tolist(), H_window_mean=float(tc[mw[m]].mean()),
                                      pre_onset_mean=float(tc[pre].mean()), pre_onset_max_abs=float(np.abs(tc[pre]).max()),
                                      peak_ms=float(centres[int(np.argmax(tc))]), peak=float(tc.max()),
                                      correlation_distance_H_window_mean=float(z[f'{v}__grad__prho_correlation_{m}'][mw[m]].mean())
                                      if f'{v}__grad__prho_correlation_{m}' in z.files else None)
        for m in mw:
            k = f'olc__grad__shuffle_crossnobis_{m}'
            if k in z.files:
                sh = z[k]
                obs = z[f'olc__grad__prho_crossnobis_{m}']
                hw_m = mw[m]
                shH = sh[:, hw_m].mean(1)
                sr[f'label_shuffle_{m}'] = dict(n=int(sh.shape[0]), mean_over_shuffles_and_windows=float(sh.mean()),
                                                sd_per_window_median=float(np.median(sh.std(0))),
                                                H_window_shuffle_mean=float(shH.mean()), H_window_shuffle_sd=float(shH.std()),
                                                H_window_observed=float(obs[hw_m].mean()),
                                                H_window_rank_of_observed=int(np.sum(shH >= obs[hw_m].mean())),
                                                pre_onset_observed_over_shuffle_sd=float(obs[pre].mean() / np.median(sh.std(0))))
        for k in ml.all_decoding_outputs(cfg) + [x + '_minus_null' for x in ml.all_decoding_outputs(cfg)]:
            kk = f'olc__grad__{k}'
            if kk in z.files:
                tc = z[kk]
                sr[f'decoding_{k}'] = dict(timecourse=np.asarray(tc).tolist(), pre_onset_mean=float(np.mean(tc[pre])),
                                           H1_mean=float(np.mean(tc[h1])), max=float(np.max(tc)), peak_ms=float(centres[int(np.argmax(tc))]))
        for m in ml.with_sensitivity(cfg, 'kendall_tau_a'):
            if f'olc__grad__tauA_crossnobis_{m}' in z.files and m in mw:
                sr[f'tauA_{m}_{ml.hypothesis_of(cfg, m)}_mean'] = float(z[f'olc__grad__tauA_crossnobis_{m}'][mw[m]].mean())
        if 'olc__grad__repcurve_hyp' in z.files:
            c = z['olc__grad__repcurve_hyp']
            cols = [str(x) for x in z['olc__grad__repcurve_columns']]
            sr['repetition_curve'] = dict(k=cfg['repetition_curve']['k'], k_used=z['olc__grad__repcurve_k_used'].tolist(),
                                          **{f"{col.replace(':', '_')}_mean": np.nanmean(c[:, :, i], 1).tolist() for i, col in enumerate(cols)})
        if 'olc__grad__splithalf_raw' in z.files:
            sr['splithalf_raw_H1_mean'] = float(np.nanmean(z['olc__grad__splithalf_raw'][:, h1]))
            sr['splithalf_covresid_H1_mean'] = float(np.nanmean(z['olc__grad__splithalf_covresid'][:, h1]))
        sr['lw_shrinkage_grad_olc'] = float(np.asarray(z['olc__grad__lw_shrinkage']).ravel()[0]) if 'olc__grad__lw_shrinkage' in z.files else None
        out['sensor_rsa'] = sr
        out['timing_sensor_s'] = json.loads(sp.with_suffix('.json').read_text())['meta']['timing_s']
    # ---- searchlight window ----------------------------------------------------------------------------
    qp = real / 'results' / 'subjects' / f'{S}_megsource{a.source_tag}.npz'
    if qp.exists():
        q = np.load(qp, allow_pickle=True)
        prov.add_inputs([qp])
        qm = json.loads(qp.with_suffix('.json').read_text())['meta']
        sl = {}
        for m in cfg['source']['searchlight_models_both']:
            k = f'olc__searchlight__crossnobis_{m}'
            if k in q.files:
                mp = q[k]
                col = np.flatnonzero(np.isfinite(mp).any(0))
                v = mp[:, col[0]] if col.size else np.array([np.nan])
                sl[m] = dict(window=qm['searchlight']['windows'], n_finite=int(np.isfinite(v).sum()), mean=float(np.nanmean(v)),
                             sd=float(np.nanstd(v)), max=float(np.nanmax(v)), min=float(np.nanmin(v)))
        roi = {}
        for v in ('olc', 'unc'):
            for r in cfg['source']['rois']:
                for m in mw:
                    k = f'{v}__{r}__prho_crossnobis_{m}'
                    if k in q.files:
                        tc = q[k]
                        roi[f'{v}_{r}_{m}'] = dict(H_window_mean=float(tc[mw[m]].mean()), pre_onset_mean=float(tc[pre].mean()))
        out['source'] = dict(searchlight=sl, roi=roi, ctf=qm.get('ctf'), searchlight_meta=qm.get('searchlight'), timing_s=qm['timing_s'],
                             n_source_repetitions=int(np.load(real / 'cache' / f'{S}_megsrc_meta.npz', allow_pickle=True)['mask'].shape[1]))
    ee = real / 'results' / 'subjects' / f'{S}_eegsource{a.source_tag}.json'
    if ee.exists():
        out['timing_eeg_source_s'] = json.loads(ee.read_text())['meta']['timing_s']
    c8 = sorted((real / 'results' / 'c8').glob(f'{S}_*.json')) if (real / 'results' / 'c8').exists() else []
    if c8:
        out['c8_realisations'] = [json.loads(p.read_text()) for p in c8]
    out['decoding_null_check'] = decoding_null_check(cfg, E)
    if not a.skip_bench and (real / 'cache' / f'{S}_megsrc_olc.npy').exists():
        out['sl_benchmark'] = sl_benchmark(cfg, S, a.bench_centres, mne)
    out['provenance'] = prov.finish()
    write_json(real / 'results' / f'smoke_{S}.json', out)
    print(json.dumps({k: out[k] for k in out if k not in ('provenance', 'c8_realisations')}, indent=1, default=str)[:20000])


if __name__ == '__main__':
    main()
