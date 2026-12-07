#!/usr/bin/env python3
"""C8 leakage predictions with W-B's frozen generator (DEVIATIONS DV-C14; spec section 4.4 C8; S-SIM REVIEW_SIM_G1r2 section 5).

For each MEG-source participant, C8 hypothesis H (aparc masks, config c8.hypotheses) and C8 model M (A1 and D_q14,
plan v2: analysis_plan.c8 + theory_models D_q14.c8), realisation k:
  1. patch = the participant's ico5 GENERATION sources (W-B head model hm_<S>_meg: gen_vertno_lh/rh, gen_hemi) inside
     the aparc labels of H on the participant's own surface (H_distr: every labelled source except unknown /
     corpuscallosum);
  2. features f (64 x 8; simlib NF = 8): the top-8 principal-component scores of the model's metric embedding
     (A1: A1_features_z, Euclidean RDM; D_q14: rows of the z-scored layer-31 states centred and unit-normed, so that
     squared Euclidean distance = 2 x correlation distance); fidelity Spearman(pdist(f), model RDM) is recorded;
  3. z = simlib.generator.simulate_subject(hm, f, sigma_bg, n_reps, [patch, code 'mixed', Q = frozen level E2], rng),
     rng = simlib.common.rng_for('wc_c8', 'meg', S, H, M, 'r<k>') (W-C tag + modality + hypothesis; seed integers
     checked against sim/supervisor_scratch/wb_g2_seed_ints.npy by c8_wb_seeds.py before any run);
  4. source estimate with the participant's cached MNE kernel (simlib.api.source_data), fsaverage ico4 by W-B's
     nearest-vertex morph (ordering checked against real/cache/fsaverage_ico4_geometry.npz);
  5. the C4 searchlight (run_source.searchlight; 20 mm fsaverage neighbourhoods, crossnobis, one pattern per word x
     repetition) with the model's own partial Spearman: A1 with the frozen covariates (as its observed C4 map), D_q14
     with the D covariate set (as its observed theory searchlight map).
simlib is imported read-only (no file written; PYTHONDONTWRITEBYTECODE must be 1); the md5s of simlib/api.py,
generator.py and common.py are recorded before and asserted unchanged after.
One output per (participant, H, M, realisation): real/results/c8_wb/<S>_<H>_<M>_r<k>.npy (+ .json).
Usage: c8_wb.py SUBJ [--hyp H_early,...] [--models A1,D_q14] [--reals 0-9] [--out-subdir c8_wb]
"""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from scipy.spatial.distance import pdist
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import Provenance, load_config, md5_file, set_single_thread_env, utc_now, write_json  # noqa: E402
import geometry as geo  # noqa: E402
import model_layer as ml  # noqa: E402
import theory_models as tm  # noqa: E402
from run_source import searchlight  # noqa: E402

SIM_CODE = Path('/Users/mickey/Documents/Codex/rsa-soto-2026-10-03/revision_20261204_v3/sim/code')
SIMLIB_FILES = ('api.py', 'generator.py', 'common.py')
NF = 8
SEED_TAG = ('wc_c8', 'meg')


def c8_models(cfg):
    """C8 model set of plan v2: A1 (analysis_plan.c8) + the theory model whose entry names C8 (D_q14)."""
    plan = ml.get(cfg)
    ms = [m for m in plan['c8']['models'] if m == 'A1']
    ms += [m for m, d in plan['theory_models']['models'].items() if d.get('c8')]
    return ms


def embedding(z, M):
    if M == 'A1':
        return np.asarray(z['A1_features_z'], float), 'euclidean'
    if M.startswith('D_'):
        X = np.asarray(z[f'{M}_state_z'], float)
        X = X - X.mean(1, keepdims=True)
        return X / np.linalg.norm(X, axis=1, keepdims=True), 'correlation (rows centred, unit norm)'
    raise ValueError(M)


def features8(z, M):
    E, kind = embedding(z, M)
    E = E - E.mean(0)
    U, s, _ = np.linalg.svd(E, full_matrices=False)
    f = U[:, :NF] * s[:NF]
    fid = float(spearmanr(pdist(f), z[f'rdm_{M}'])[0])
    return f, dict(embedding=kind, variance_explained_8pc=float(np.sum(s[:NF] ** 2) / np.sum(s ** 2)), rdm_spearman_8pc_vs_model=fid)


def stat_for_model(cfg, z, M):
    if M in ml.get(cfg)['models']:
        return ml.stat_for(cfg, z, [M])
    return tm.stats(cfg, z)[[m for m, d in ml.get(cfg)['theory_models']['models'].items() if M in d['rdms']][0]]


def seed_parts(S, H, M, k):
    return SEED_TAG + (S, H, M, f'r{k}')


def simlib_md5():
    return {f: md5_file(SIM_CODE / 'simlib' / f) for f in SIMLIB_FILES}


def main():
    set_single_thread_env()
    if os.environ.get('PYTHONDONTWRITEBYTECODE') != '1':
        raise SystemExit('PYTHONDONTWRITEBYTECODE=1 required (simlib is read-only)')
    import mne
    ap = argparse.ArgumentParser()
    ap.add_argument('subj')
    ap.add_argument('--hyp', default=None)
    ap.add_argument('--models', default=None)
    ap.add_argument('--reals', default=None)
    ap.add_argument('--out-subdir', default='c8_wb')
    a = ap.parse_args()
    cfg = load_config()
    if ml.get(cfg).get('version') != 2:
        raise SystemExit('plan v2 required')
    md5_before = simlib_md5()
    sys.path.insert(0, str(SIM_CODE))
    from simlib import api, generator as gen  # noqa: E402
    from simlib.common import rng_for, stable_int  # noqa: E402
    c8 = cfg['c8']
    fr = json.loads(ml.frozen_path(cfg).read_text())
    zpath = Path(fr['models_npz'])
    z = np.load(zpath, allow_pickle=True)
    out_dir = Path(cfg['real']) / 'results' / a.out_subdir
    out_dir.mkdir(parents=True, exist_ok=True)
    hyps = a.hyp.split(',') if a.hyp else list(c8['hypotheses'])
    models = a.models.split(',') if a.models else c8_models(cfg)
    reals = list(range(c8['n_realisations'])) if not a.reals else list(range(int(a.reals.split('-')[0]), int(a.reals.split('-')[1]) + 1))
    hm = api.load_head_model(a.subj, 'meg')
    mt = np.load(Path(cfg['real']) / 'cache' / f'{a.subj}_megsrc_meta.npz', allow_pickle=True)
    n_rep = int(mt['mask'].shape[1]) if c8['n_reps'] == 'participant' else int(c8['n_reps'])
    g = geo.fsaverage_geometry(cfg, mne)
    fsb = np.load(SIM_CODE.parent / 'cache' / 'fsbase.npz')
    if hm['morph'].shape[0] != len(g['neighbours']) or np.abs(fsb['xyz'] * (1000.0 if np.abs(fsb['xyz']).max() < 1 else 1.0) - g['pos_mm']).max() > 0.01:
        raise SystemExit('W-B fsaverage ico4 order differs from real/cache/fsaverage_ico4_geometry.npz')
    gl, gr = hm['gen_vertno_lh'], hm['gen_vertno_rh']
    if not np.array_equal(hm['gen_hemi'], np.r_[np.zeros(gl.size, np.int8), np.ones(gr.size, np.int8)]):
        raise SystemExit('unexpected gen_hemi layout')
    labels = geo.individual_label_masks(cfg, a.subj, gl, gr, mne)
    Q = float(api.levels()['Q_nAm']['E2'])
    sig_bg = api.sigma_bg()
    W1 = [dict(start_ms=0, stop_ms=0, i0=0, i1=1)]
    prov_inputs = [zpath, SIM_CODE.parent / 'cache' / f'hm_{a.subj}_meg.npz', SIM_CODE.parent / 'cache' / 'group.npz',
                   SIM_CODE.parent / 'results' / 'snr_levels.json'] + [SIM_CODE / 'simlib' / f for f in SIMLIB_FILES]
    feats = {M: features8(z, M) for M in models}
    pss = {M: stat_for_model(cfg, z, M) for M in models}
    for H in hyps:
        names = c8['hypotheses'][H]
        if names == ['__all__']:
            region = np.zeros(gl.size + gr.size, bool)
            for nm, m in labels.items():
                if nm not in ('unknown', 'corpuscallosum'):
                    region |= m
        else:
            region = np.zeros(gl.size + gr.size, bool)
            for nm in names:
                region |= labels[nm]
        patch = np.flatnonzero(region)
        if patch.size == 0:
            raise SystemExit(f'{a.subj} {H}: empty patch')
        for M in models:
            f, finfo = feats[M]
            for k in reals:
                out = out_dir / f'{a.subj}_{H}_{M}_r{k}.npy'
                if out.exists():
                    continue
                t0 = time.time()
                parts = seed_parts(a.subj, H, M, k)
                rng, seed = rng_for(*parts)
                zz, meta, _ = gen.simulate_subject(hm, f, sig_bg, n_rep, [{'patch': patch, 'code': c8['code'], 'Q': Q}], rng)
                y = api.source_data(hm, zz, 'MNE')  # (n_src, n_rep, 64)
                F = np.ascontiguousarray(y[hm['morph']].transpose(2, 1, 0)[..., None], dtype=np.float32)  # (64, n_rep, 5124, 1)
                sl = searchlight(F, np.ones((64, n_rep), bool), W1, g['neighbours'], pss[M], [M], do_corr=False, log_every=0)
                np.save(out, sl[f'crossnobis_{M}'][:, 0])
                write_json(out.with_suffix('.json'), dict(
                    subject=a.subj, hypothesis=H, labels=names, model=M, realisation=k, seed_parts=list(parts), seed=seed,
                    seed_int=int(stable_int(*parts)), n_patch_gen_sources=int(patch.size), code=c8['code'], level='E2', Q_nAm=Q,
                    sigma_bg_nAm=sig_bg, n_reps=n_rep, features=finfo, generator_meta={k_: (v if not isinstance(v, (np.floating, np.integer)) else float(v))
                                                                                        for k_, v in meta.items()},
                    kernel='MNE (W-B cached, participant ico4)', morph='W-B nearest-vertex fsaverage ico4',
                    simlib_md5=md5_before, elapsed_s=time.time() - t0, time_utc=utc_now(), code_md5=md5_file(__file__),
                    models_md5=md5_file(zpath), provenance=Provenance(__file__, inputs=prov_inputs).finish()))
                print(a.subj, H, M, k, f'{time.time() - t0:.1f}s', flush=True)
    if simlib_md5() != md5_before:
        raise SystemExit('simlib files changed during the run')


if __name__ == '__main__':
    main()
