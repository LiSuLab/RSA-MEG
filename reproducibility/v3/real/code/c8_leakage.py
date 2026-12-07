#!/usr/bin/env python3
"""C8 leakage predictions (spec §4.4 C8; DEVIATIONS DV-C3).

For each MEG-source participant, hypothesis H (aparc masks on the participant's own source space:
H_early, H_assoc, H_lang, H_distr) and model (A1, B1): simulate the model-RDM information only in H
with the §3.2 generator (mixed code, energy-matched uniform + column-centred pattern loadings; sensor
noise drawn from the operator noise covariance; 500 random background dipoles with i.i.d. Gaussian
amplitudes per trial; one spatial pattern per condition x repetition = one analysis window), project
with the participant's own forward (fixed surface-normal gain) and inverse (same run, MNE, nave=1),
morph to fsaverage ico4 and run the same crossnobis searchlight + partial Spearman as C4.
One output file per (participant, H, model, realisation): real/results/c8/<S>_<H>_<M>_r<k>.npy.
Usage: c8_leakage.py SUBJ [--hyp H_early,...] [--models A1,B1] [--reals 0-9] [--out-subdir c8]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import Provenance, load_config, set_single_thread_env, write_json, md5_file, utc_now  # noqa: E402
import geometry as geo  # noqa: E402
import model_layer as ml  # noqa: E402
from run_source import searchlight  # noqa: E402
from run_subject import load_models, model_sets  # noqa: E402


def loadings(n_patch, K, code, rng):
    def unit(M):
        return M / np.linalg.norm(M)
    b = rng.standard_normal(K)
    A_u = unit(np.tile(b, (n_patch, 1)))
    A_p = rng.standard_normal((n_patch, K))
    A_p = unit(A_p - A_p.mean(0, keepdims=True))
    if code == 'uniform':
        return A_u
    if code == 'pattern':
        return A_p
    if code == 'mixed':
        return 0.5 * A_u + 0.5 * A_p
    raise ValueError(code)


def main():
    set_single_thread_env()
    import mne
    ap = argparse.ArgumentParser()
    ap.add_argument('subj')
    ap.add_argument('--hyp', default=None)
    ap.add_argument('--models', default=None)
    ap.add_argument('--reals', default=None)
    ap.add_argument('--out-subdir', default='c8', help='results/<subdir>; use c8_smoke for timing runs')
    a = ap.parse_args()
    cfg = load_config()
    c8 = cfg['c8']
    out_dir = Path(cfg['real']) / 'results' / a.out_subdir
    out_dir.mkdir(parents=True, exist_ok=True)
    hyps = a.hyp.split(',') if a.hyp else list(c8['hypotheses'])
    models = a.models.split(',') if a.models else c8['models']
    if a.reals:
        lo, hi = (int(x) for x in a.reals.split('-'))
        reals = list(range(lo, hi + 1))
    else:
        reals = list(range(c8['n_realisations']))
    z, zpath = load_models(cfg)
    ps, _, _ = model_sets(cfg, z)
    feats = ml.regression_features(cfg, z)  # generator features of the plan's models (v3: A1, B1)
    cache = Path(cfg['real']) / 'cache'
    mt = np.load(cache / f'{a.subj}_megsrc_meta.npz', allow_pickle=True)
    vl, vr = mt['vert_lh'], mt['vert_rh']
    run = sorted(set(str(x) for x in mt['rep_run']))[0]
    opbase = Path(cfg['root']) / 'derivatives' / a.subj / 'modality_meg_source_v1' / 'operators_nominal_output_v1'
    man = json.loads((opbase / f'{run}_meg_operators_v1' / 'operators_manifest.json').read_text())
    from epochs_v3 import inverse_kernel
    K, chn, vertno, inv = inverse_kernel(man['runs'][0]['inv'], cfg['source']['nave'], cfg['source']['lambda2'])
    G = geo.fixed_gain(man['runs'][0]['fwd'], chn, vl, vr, mne)
    cov = mne.read_cov(man['runs'][0]['cov'], verbose=False)
    # FIX-7: full provenance (code, config and every input file md5) in each realisation's JSON
    prov_inputs = [zpath, cache / f'{a.subj}_megsrc_meta.npz', opbase / f'{run}_meg_operators_v1' / 'operators_manifest.json',
                   man['runs'][0]['inv'], man['runs'][0]['fwd'], man['runs'][0]['cov'],
                   Path(cfg['root']) / cfg['paths']['morph_dir'] / a.subj / 'geometry_matrix.npz']
    ci = [cov['names'].index(c) for c in chn]
    Cn = cov.data[np.ix_(ci, ci)]
    # projector of the operator (SSP) applied to simulated sensor data, as for real data
    try:
        from mne._fiff.proj import make_projector
    except ImportError:  # older MNE
        from mne.io.proj import make_projector
    P, _, _ = make_projector(inv['projs'], chn)
    w_, U = np.linalg.eigh(Cn)
    Lc = U * np.sqrt(np.maximum(w_, 0))
    labels = geo.individual_label_masks(cfg, a.subj, vl, vr, mne)
    g = geo.fsaverage_geometry(cfg, mne)
    A_m = geo.morph_matrix(cfg, a.subj, mt['source_ids'], g['target_ids'])
    n_src = G.shape[1]
    n_rep = int(mt['mask'].shape[1]) if c8['n_reps'] == 'participant' else int(c8['n_reps'])  # default: the participant's source repetitions
    W1 = [dict(start_ms=0, stop_ms=0, i0=0, i1=1)]
    snr_lin = 10 ** (c8['placeholder_snr_db'] / 10.0)
    noise_pow = np.trace(P @ Cn @ P.T)
    for H in hyps:
        names = c8['hypotheses'][H]
        if names == ['__all__']:
            region = np.ones(n_src, bool)
            for nm in ('unknown', 'corpuscallosum'):
                if nm in labels:
                    region &= ~labels[nm]
        else:
            region = np.zeros(n_src, bool)
            for nm in names:
                region |= labels[nm]
        patch = np.flatnonzero(region)
        for M in models:
            f = feats[M]
            for k in reals:
                out = out_dir / f'{a.subj}_{H}_{M}_r{k}.npy'
                if out.exists():
                    continue
                t0 = time.time()
                # seed from the position in the CONFIG lists (not the command-line subset), so per-job runs do not collide
                seed = c8['seed'] + 100000 * int(a.subj[1:]) + 1000 * list(c8['hypotheses']).index(H) + 100 * c8['models'].index(M) + k
                rng = np.random.default_rng(seed)
                Aload = loadings(patch.size, f.shape[1], c8['code'], rng)
                S_sig = np.zeros((64, n_src))
                S_sig[:, patch] = f @ Aload.T
                B_sig = (P @ G @ S_sig.T).T  # (64, ch)
                sig_pow = np.mean(np.sum(B_sig ** 2, 1))
                B_sig *= np.sqrt(snr_lin * noise_pow / sig_pow)
                bg = rng.choice(n_src, c8['n_background_dipoles'], replace=False)
                Gbg = P @ G[:, bg]
                bg_scale = np.sqrt(noise_pow / np.trace(Gbg @ Gbg.T))
                Y = np.empty((64, n_rep, len(chn)))
                for r in range(n_rep):
                    noise = (Lc @ rng.standard_normal((len(chn), 64))).T @ P.T
                    back = (Gbg @ (bg_scale * rng.standard_normal((bg.size, 64)))).T
                    Y[:, r] = B_sig + noise + back
                Est = np.einsum('sc,nrc->nrs', K, Y)  # (64, R, n_src)
                F = np.stack([np.asarray(A_m @ Est[:, r].T).T for r in range(n_rep)], 1)[..., None].astype(np.float32)
                sl = searchlight(F, np.ones((64, n_rep), bool), W1, g['neighbours'], ps, [M], do_corr=False, log_every=0)
                np.save(out, sl[f'crossnobis_{M}'][:, 0])
                write_json(out.with_suffix('.json'), dict(subject=a.subj, hypothesis=H, labels=names, model=M, realisation=k, seed=seed,
                                                          n_patch_sources=int(patch.size), code=c8['code'], snr_db_placeholder=c8['placeholder_snr_db'],
                                                          operator_run=run, n_reps=n_rep, elapsed_s=time.time() - t0, time_utc=utc_now(),
                                                          code_md5=md5_file(__file__), models_md5=md5_file(zpath),
                                                          provenance=Provenance(__file__, inputs=prov_inputs).finish()))
                print(a.subj, H, M, k, f'{time.time() - t0:.1f}s', flush=True)


if __name__ == '__main__':
    main()
