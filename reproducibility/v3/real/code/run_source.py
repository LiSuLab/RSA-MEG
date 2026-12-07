#!/usr/bin/env python3
"""Per-participant source-level analyses (spec §4.4 C3, C4; EEG source estimation).

MEG (cohort meg_source, N=9):
  * ROI RSA (individual aparc: HG = transversetemporal, STG = superiortemporal; both hemispheres)
    for both data versions, both distances, all models (partial Spearman with frozen covariates);
  * CTF fraction of each ROI (resolution matrix K G of each source-eligible run, averaged);
  * C4 whole-cortex searchlight on fsaverage ico4 (existing v2 morph matrices), radius 20 mm
    graph-geodesic, primary data version only: crossnobis (primary) and correlation (secondary)
    partial rho maps for A1, B1, A2 over all windows.
EEG (cohort eeg_source, N=5): ROI RSA for the shrunk and isotropic v2 operators (estimation only).
Usage: run_source.py SUBJ --modality meg|eeg [--windows 0,5,...] [--no-searchlight] [--no-correlation-sl] [--force] [--out-tag X]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import Provenance, load_config, save_npz, set_single_thread_env, window_indices_inside, windows, write_json  # noqa: E402
import geometry as geo  # noqa: E402
import model_layer as ml  # noqa: E402
import rsa_core as rc  # noqa: E402
import stats_real as st  # noqa: E402
from run_subject import load_models, model_distances, model_sets, rsa_block  # noqa: E402


def searchlight(F, mask, wins, nbrs, ps, models, do_corr=True, centres=None, log_every=500, models_cn_extra=()):
    """F: (C, R, V, T) float32 data on fsaverage; returns dict of (V, W) partial-rho maps.
    models_cn_extra: further (exploratory) models evaluated on the crossnobis RDMs only."""
    C, R, V, T = F.shape
    centres = np.arange(V) if centres is None else np.asarray(centres)
    m = mask.astype(np.float32)
    n_c = m.sum(1)
    mean = np.einsum('cr,crvt->cvt', m, F) / np.maximum(n_c, 1)[:, None, None]
    keep = mask & (n_c >= 2)[:, None]
    out = {f'{d}_{mm}': np.full((V, len(wins)), np.nan, np.float32) for d in (['crossnobis'] + (['correlation'] if do_corr else [])) for mm in models}
    out.update({f'crossnobis_{mm}': np.full((V, len(wins)), np.nan, np.float32) for mm in models_cn_extra})
    shrink = np.full(V, np.nan, np.float32)
    t0 = time.time()
    for k, v in enumerate(centres):
        nb = nbrs[v]
        Fv = F[:, :, nb, :]
        Z = (Fv - mean[:, None, nb, :])[keep].transpose(0, 2, 1).reshape(-1, nb.size).astype(np.float64)
        S, sh = rc.ledoit_wolf(Z)
        w_, U = np.linalg.eigh(S)
        Wm = (U / np.sqrt(np.maximum(w_, w_.max() * 1e-12))) @ U.T
        Xw = rc.apply_whitener(Fv, Wm)
        cn, _ = rc.crossnobis_windows(Xw, mask, wins)
        for mm, val in ps(cn, names=list(models) + list(models_cn_extra)).items():
            out[f'crossnobis_{mm}'][v] = val
        if do_corr:
            co = rc.correlation_windows(Fv, mask, wins)
            for mm, val in ps(co, names=models).items():
                out[f'correlation_{mm}'][v] = val
        shrink[v] = sh
        if log_every and (k + 1) % log_every == 0:
            print(f'  searchlight {k + 1}/{len(centres)} {time.time() - t0:.1f}s', flush=True)
    out['lw_shrinkage'] = shrink
    return out


def word_means(F, mask):
    """(C, R, V, T) -> (C, V, T): mean over the accepted repetitions of each word."""
    m = mask.astype(np.float32)
    return np.einsum('cr,crvt->cvt', m, F) / np.maximum(m.sum(1), 1)[:, None, None]


def regression_map(F, mask, wins, feats, manner, type_id, dcfg, valid, Mw=None):
    """Fig 6a (orchestrator addendum C3): source-level model-feature regression, the univariate
    counterpart of the C4 searchlight. For each window, ridge regression (RidgeCV, alpha grid of the
    sensor-level regression, one alpha per fold chosen by GCV over all targets) from the model features
    to every source's word-averaged response (the window's samples), cross-validated over words with
    the sensor-level word-type-grouped stratified folds. r per source = correlation of held-out
    predictions and data over words x samples after centring within each test fold.
    F (C, R, V, T) on fsaverage; feats name -> (64, k); valid (V,) = fsaverage vertices that receive data
    from the participant's morph matrix (the v2 matrices leave a few vertices empty; r is undefined
    there and set to NaN, and the group test excludes them). Returns name -> (V, W) float32.
    Mw: precomputed word_means(F, mask) (then F and mask are not used)."""
    import warnings
    from sklearn.linear_model import RidgeCV
    import baselines as bl
    Mw = word_means(F, mask) if Mw is None else Mw
    folds = bl.folds_over_words(manner, type_id, dcfg['n_folds'], dcfg['seed'])
    C, V = Mw.shape[:2]
    out = {nm: np.zeros((V, len(wins)), np.float32) for nm in feats}
    for k, w in enumerate(wins):
        Y = Mw[:, :, w['i0']:w['i1']].reshape(C, -1).astype(np.float64)
        for nm, Xf in feats.items():
            P = np.zeros_like(Y)
            Yc = Y.copy()
            for tr, te in folds:
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore')
                    P[te] = RidgeCV(alphas=dcfg['ridge_alphas']).fit(Xf[tr], Y[tr]).predict(Xf[te])
                P[te] -= P[te].mean(0)
                Yc[te] -= Yc[te].mean(0)
            P3, Y3 = P.reshape(C, V, -1), Yc.reshape(C, V, -1)
            num = np.einsum('cvt,cvt->v', P3[:, valid], Y3[:, valid])
            den = np.sqrt(np.einsum('cvt,cvt->v', P3[:, valid], P3[:, valid]) * np.einsum('cvt,cvt->v', Y3[:, valid], Y3[:, valid]))
            r = num / den
            if not np.all(np.isfinite(r)):
                raise FloatingPointError(f'regression_map: non-finite r at a vertex with data ({nm}, window {k})')
            out[nm][:, k] = np.nan
            out[nm][valid, k] = r
    return out


def regression_null_mean(F, mask, wins, feats, manner, type_id, dcfg, valid, perms, Mw=None):
    """FIX-11 (DEVIATIONS DV-C11): per-participant null-mean map of regression_map's cross-validated r.
    The same procedure (same word-type-grouped folds, same windows, same ridge grid) with the feature rows
    permuted by each row of perms (word-type-blocked, stats_real.block_permutations without the identity
    row); the data are not permuted. Cross-validated r over 64 words with fold-wise centring is biased
    below 0 under the null; the group test of Fig 6a uses r minus this mean (as DV-C5 at sensor level).
    Returns name -> (V, W) float32 (NaN at vertices without data)."""
    Mw = word_means(F, mask) if Mw is None else Mw
    perms = np.asarray(perms)
    if perms.ndim != 2 or perms.shape[0] < 1 or np.any(np.all(perms == np.arange(perms.shape[1]), axis=1)):
        raise ValueError('regression_null_mean: perms must be non-identity permutations (drop row 0 of block_permutations)')
    acc = {nm: np.zeros((Mw.shape[1], len(wins))) for nm in feats}
    for p in perms:
        rp = regression_map(None, None, wins, {nm: np.asarray(X)[p] for nm, X in feats.items()}, manner, type_id, dcfg, valid, Mw=Mw)
        for nm in feats:
            acc[nm] += rp[nm]
    return {nm: (a / len(perms)).astype(np.float32) for nm, a in acc.items()}


def main():
    set_single_thread_env()
    import mne
    ap = argparse.ArgumentParser()
    ap.add_argument('subj')
    ap.add_argument('--modality', choices=['meg', 'eeg'], required=True)
    ap.add_argument('--windows', default=None, help='comma-separated window indices for the searchlight (smoke)')
    ap.add_argument('--no-searchlight', action='store_true')
    ap.add_argument('--no-correlation-sl', action='store_true')
    ap.add_argument('--force', action='store_true')
    ap.add_argument('--out-tag', default='')
    ap.add_argument('--epochs-tag', default='')
    a = ap.parse_args()
    cfg = load_config()
    cache = Path(cfg['real']) / 'cache'
    out_path = Path(cfg['real']) / 'results' / 'subjects' / f'{a.subj}_{a.modality}source{a.out_tag}.npz'
    if out_path.exists() and not a.force:
        print('exists, skipping', out_path)
        return
    z, zpath = load_models(cfg)
    ps, plain, mutual = model_sets(cfg, z)
    dists = model_distances(cfg)
    wins = windows(cfg)
    models_sl = cfg['source']['searchlight_models_both']  # plan searchlight sets (v3: A1, B1, A2 both distances)
    prov = Provenance(__file__, inputs=[zpath])
    res, timing, meta = {}, {}, {}
    rois = cfg['source']['rois']
    if a.modality == 'meg':
        mt = np.load(cache / f'{a.subj}_megsrc_meta{a.epochs_tag}.npz', allow_pickle=True)
        vl, vr = mt['vert_lh'], mt['vert_rh']
        mask = mt['mask']
        versions = [v for v in ('olc', 'unc') if (cache / f'{a.subj}_megsrc_{v}{a.epochs_tag}.npy').exists()]
        roi_idx = {r: geo.individual_roi_index(cfg, a.subj, vl, vr, labs, mne) for r, labs in rois.items()}
        for v in versions:
            S = np.load(cache / f'{a.subj}_megsrc_{v}{a.epochs_tag}.npy', mmap_mode='r')
            prov.add_inputs([cache / f'{a.subj}_megsrc_{v}{a.epochs_tag}.npy'])
            for r, ix in roi_idx.items():
                tt = time.time()
                blk, _ = rsa_block(np.ascontiguousarray(S[:, :, ix, :]), mask, wins, ps, plain, mutual, dists)
                timing[f'roi_{v}_{r}_s'] = time.time() - tt
                for k, val in blk.items():
                    res[f'{v}/{r}/{k}'] = val
        # CTF of each ROI (per source-eligible run, then averaged); FIX-6 profile and fsaverage maps
        tt = time.time()
        opbase = Path(cfg['root']) / 'derivatives' / a.subj / 'modality_meg_source_v1' / 'operators_nominal_output_v1'
        from epochs_v3 import inverse_kernel
        g = geo.fsaverage_geometry(cfg, mne)
        A = geo.morph_matrix(cfg, a.subj, mt['source_ids'], g['target_ids'])
        lab = geo.individual_label_masks(cfg, a.subj, vl, vr, mne)
        broad = np.zeros(vl.size + vr.size, bool)
        for nm in cfg['source']['ctf_broad_region']:
            broad |= lab[nm]
        ctf, prof, cmaps = {}, {}, {}
        runs_ctf = sorted(set(str(x) for x in mt['rep_run']))
        for run in runs_ctf:
            man = json.loads((opbase / f'{run}_meg_operators_v1' / 'operators_manifest.json').read_text())
            prov.add_inputs([man['runs'][0]['inv'], man['runs'][0]['fwd']])
            K, chn, vertno, inv = inverse_kernel(man['runs'][0]['inv'], cfg['source']['nave'], cfg['source']['lambda2'])
            G = geo.fixed_gain(man['runs'][0]['fwd'], chn, vl, vr, mne)
            pos_mm = 1000.0 * np.vstack([inv['src'][0]['rr'][vl], inv['src'][1]['rr'][vr]])
            for r, ix in roi_idx.items():
                ctf.setdefault(r, {})[run] = geo.ctf_fractions(K, G, ix)
                pr, mp = geo.ctf_profile(K, G, ix, pos_mm, vl.size, {'broad_auditory': broad})
                prof.setdefault(r, {})[run] = pr
                for mk, mv in mp.items():
                    cmaps.setdefault(f'ctf/{r}/{mk}_fsavg', []).append(np.asarray(A @ mv, np.float32))
        meta['ctf'] = {r: dict(per_run=d, vertex_mean=float(np.mean([x['vertex_mean'] for x in d.values()])),
                               roi_sum=float(np.mean([x['roi_sum'] for x in d.values()]))) for r, d in ctf.items()}
        meta['ctf_profile'] = {r: dict(per_run=d, mean_over_runs={reg: {q: float(np.mean([d[run][reg][q] for run in d]))
                                                                        for q in ('vertex_mean', 'roi_sum', 'vertex_share')}
                                                                   for reg in d[runs_ctf[0]] if isinstance(d[runs_ctf[0]][reg], dict)},
                                       broad_region_labels=cfg['source']['ctf_broad_region'])
                               for r, d in prof.items()}
        for k, v in cmaps.items():
            res[k] = np.stack(v)
        res['ctf/runs'] = np.array(runs_ctf)
        timing['ctf_s'] = time.time() - tt
        meta['roi_n_vertices'] = {r: int(ix.size) for r, ix in roi_idx.items()}
        meta['n_sources'] = int(vl.size + vr.size)
        # C4 searchlight (primary version only)
        if not a.no_searchlight:
            tt = time.time()
            S = np.load(cache / f'{a.subj}_megsrc_{versions[0]}{a.epochs_tag}.npy', mmap_mode='r')
            Cn, Rn, Vn, Tn = S.shape
            F = np.empty((Cn, Rn, A.shape[0], Tn), np.float32)
            for c in range(Cn):
                for r in range(Rn):
                    F[c, r] = A @ S[c, r]
            timing['morph_s'] = time.time() - tt
            wsel = wins if a.windows is None else [wins[int(k)] for k in a.windows.split(',')]
            tt = time.time()
            sl = searchlight(F, mask, wsel, g['neighbours'], ps, models_sl, do_corr=not a.no_correlation_sl,
                             models_cn_extra=cfg['source']['searchlight_exploratory_models'])
            timing['searchlight_s'] = time.time() - tt
            timing['searchlight_n_windows'] = len(wsel)
            for k, val in sl.items():
                res[f'{versions[0]}/searchlight/{k}'] = val
            meta['searchlight'] = dict(version=versions[0], windows=[[w['start_ms'], w['stop_ms']] for w in wsel],
                                       radius_mm=g['radius_mm'], n_centres=len(g['neighbours']),
                                       neighbourhood_size=dict(min=int(min(len(x) for x in g['neighbours'])),
                                                               median=float(np.median([len(x) for x in g['neighbours']])),
                                                               max=int(max(len(x) for x in g['neighbours']))))
            # Fig 6a: source-level model-feature regression map (all windows)
            tt = time.time()
            valid = np.asarray(abs(A).sum(1)).ravel() > 0
            feats = ml.regression_features(cfg, z)  # plan models with features (v3: A1, B1)
            manner_c, type_c = z[ml.decoding_spec(cfg)['classes']['npz_key']], z['word_type_id']
            Mw = word_means(F, mask)
            rm = regression_map(None, None, wsel, feats, manner_c, type_c, cfg['decoding'], valid, Mw=Mw)
            for k, val in rm.items():
                res[f'{versions[0]}/srcregr/{k}_r'] = val
            res[f'{versions[0]}/srcregr/valid'] = valid
            timing['source_regression_s'] = time.time() - tt
            # FIX-11 (DV-C11): null-mean r map, C4 windows only (indices into the full window list)
            tt = time.time()
            nc = cfg['source']['srcregr_null']
            c4i = window_indices_inside(wins, *cfg['source']['c4_window_ms'])
            perms = st.block_permutations(type_c, nc['n_perm'] + 1, nc['seed'])[1:]
            nm_ = regression_null_mean(None, None, [wins[k] for k in c4i], feats, manner_c, type_c, cfg['decoding'], valid, perms, Mw=Mw)
            for k, val in nm_.items():
                res[f'{versions[0]}/srcregr/{k}_null_mean'] = val
            res[f'{versions[0]}/srcregr/null_window_index'] = np.array(c4i)
            timing['source_regression_null_s'] = time.time() - tt
            del Mw
            meta['source_regression'] = dict(version=versions[0], n_vertices_without_data=int((~valid).sum()), features={m: f"{ml.get(cfg)['models'][m]['regression_features']} ({feats[m].shape[1]})" for m in feats},
                                             folds='decoding.n_folds word-type-grouped stratified, seed decoding.seed',
                                             label='univariate counterpart of the C4 searchlight (Fig 6a)',
                                             null=dict(dv='DV-C11 (FIX-11)', n_perm=int(nc['n_perm']), seed=int(nc['seed']),
                                                       windows=[[wins[k]['start_ms'], wins[k]['stop_ms']] for k in c4i],
                                                       scheme='feature rows permuted, word-type-blocked (stats_real.block_permutations, identity dropped); same folds; data not permuted'))
            del F
    else:
        for arm in ('shrunk', 'isotropic'):
            mt = np.load(cache / f'{a.subj}_eegsrc_{arm}_meta{a.epochs_tag}.npz', allow_pickle=True)
            E = np.load(cache / f'{a.subj}_epochs{a.epochs_tag}.npz', allow_pickle=True)
            mask = E['mask_eeg']
            roi_idx = {r: geo.individual_roi_index(cfg, a.subj, mt['vert_lh'], mt['vert_rh'], labs, mne) for r, labs in rois.items()}
            for v in ('olc', 'unc'):
                p = cache / f'{a.subj}_eegsrc_{arm}_{v}{a.epochs_tag}.npy'
                if not p.exists():
                    continue
                S = np.load(p, mmap_mode='r')
                for r, ix in roi_idx.items():
                    tt = time.time()
                    blk, _ = rsa_block(np.ascontiguousarray(S[:, :, ix, :]), mask, wins, ps, plain, mutual, dists)
                    timing[f'roi_{arm}_{v}_{r}_s'] = time.time() - tt
                    for k, val in blk.items():
                        res[f'{arm}_{v}/{r}/{k}'] = val
    meta.update(subject=a.subj, modality=a.modality, timing_s=timing, windows=[[w['start_ms'], w['stop_ms']] for w in wins])
    p = prov.finish()
    p['meta'] = meta
    save_npz(out_path, p, **{k.replace('/', '__'): np.asarray(v) for k, v in res.items()})
    write_json(out_path.with_suffix('.json'), dict(meta=meta, provenance=p))
    print(json.dumps(dict(subject=a.subj, timing=timing, ctf=meta.get('ctf')), indent=1, default=str))


if __name__ == '__main__':
    main()
