#!/usr/bin/env python3
"""DV-C17 (Experiment E): C8 leakage predictions for the M1 / M2d / M2e searchlights.

The simulated data are regenerated exactly as in the v3 C8 run (real/code/c8_wb.py, DV-C14): W-B's frozen generator
(simlib, imported read-only), the participant's ico5 generation sources inside the aparc labels of each C8 hypothesis,
the A1 8-PC features (c8_wb.features8), the frozen E2 source level, mixed code, n_reps = the participant's number of
source playbacks, and the SAME seed parts ('wc_c8', 'meg', S, H, 'A1', 'r<k>') -> identical simulated data and
identical source estimates (MNE kernel, W-B nearest-vertex fsaverage morph). Only the searchlight method differs:
each realisation is evaluated with M1, M2d and M2e (e17_core.searchlight_variants; one pattern per word x repetition,
one 'window' of one sample, as in c8_wb) with A1's partial Spearman (frozen covariates).
Checks against the stored v3 C8 run (addendum 1, MINOR-2): every realisation asserts, before generating, that its
seed integer, simlib md5s (api, generator, common), source level Q_nAm (E2, from sim/results/snr_levels.json via
simlib.api.levels), n_reps and number of patch sources equal those in real/results/c8_wb/<S>_<H>_A1_r<k>.json.
--check-m2 first|all also recomputes the v3 M2 searchlight (run_source.searchlight) for r0 of every S x H (first) or
every realisation (all) and asserts it equals the stored v3 C8 map <S>_<H>_A1_r<k>.npy bitwise (the regenerated data
are identical). The full run uses --check-m2 first. A failed check stops the job before the realisation is written.
Model: A1 only (the C8 model that is also a C4 model; D_q14 is not a C4 model).
Writes real/q2mod/results/e17<tag>/c8/<S>_<H>_A1_r<k>.npz (+ .json).
Usage: e17_c8.py SUBJ [--hyp H_early,...] [--reals 0-9] [--out-tag _DRYRUN] [--check-m2 none|first|all]
"""
import sys
sys.dont_write_bytecode = True
import argparse  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import q2common as q2  # noqa: E402
q2.setup_v3('v2')  # as the v3 C8 run (c8_wb.py requires plan v2); A1 arrays are byte-identical in v1 and v2
from common import load_config  # noqa: E402  (v3)
import geometry as geo  # noqa: E402
import model_layer as ml  # noqa: E402
import c8_wb  # noqa: E402
from run_source import searchlight as v3_searchlight  # noqa: E402
import e17_core as ec  # noqa: E402

MODEL = 'A1'


def main():
    if os.environ.get('PYTHONDONTWRITEBYTECODE') != '1':
        raise SystemExit('PYTHONDONTWRITEBYTECODE=1 required (simlib is read-only)')
    import mne
    ap = argparse.ArgumentParser()
    ap.add_argument('subj')
    ap.add_argument('--hyp', default=None)
    ap.add_argument('--reals', default=None)
    ap.add_argument('--out-tag', default='')
    ap.add_argument('--check-m2', nargs='?', const='all', default='none', choices=['none', 'first', 'all'])
    a = ap.parse_args()
    cfg = load_config()
    if ml.get(cfg).get('version') != 2:
        raise SystemExit('plan v2 required (as c8_wb.py)')
    md5_before = c8_wb.simlib_md5()
    sys.path.insert(0, str(c8_wb.SIM_CODE))
    from simlib import api, generator as gen  # noqa: E402
    from simlib.common import rng_for, stable_int  # noqa: E402
    c8 = cfg['c8']
    fr = json.loads(ml.frozen_path(cfg).read_text())
    zpath = Path(fr['models_npz'])
    z = np.load(zpath, allow_pickle=True)
    out_dir = q2.RESULTS / f'e17{a.out_tag}' / 'c8'
    q2.assert_inside_q2(out_dir / 'x')
    out_dir.mkdir(parents=True, exist_ok=True)
    hyps = a.hyp.split(',') if a.hyp else list(c8['hypotheses'])
    reals = list(range(c8['n_realisations'])) if not a.reals else list(range(int(a.reals.split('-')[0]), int(a.reals.split('-')[1]) + 1))
    hm = api.load_head_model(a.subj, 'meg')
    mt = np.load(q2.REAL / 'cache' / f'{a.subj}_megsrc_meta.npz', allow_pickle=True)
    n_rep = int(mt['mask'].shape[1]) if c8['n_reps'] == 'participant' else int(c8['n_reps'])
    if not (q2.REAL / 'cache' / 'fsaverage_ico4_geometry.npz').exists():
        raise SystemExit('fsaverage geometry cache missing')
    g = geo.fsaverage_geometry(cfg, None)
    fsb = np.load(c8_wb.SIM_CODE.parent / 'cache' / 'fsbase.npz')
    if hm['morph'].shape[0] != len(g['neighbours']) or np.abs(fsb['xyz'] * (1000.0 if np.abs(fsb['xyz']).max() < 1 else 1.0) - g['pos_mm']).max() > 0.01:
        raise SystemExit('W-B fsaverage ico4 order differs from real/cache/fsaverage_ico4_geometry.npz')
    gl, gr = hm['gen_vertno_lh'], hm['gen_vertno_rh']
    if not np.array_equal(hm['gen_hemi'], np.r_[np.zeros(gl.size, np.int8), np.ones(gr.size, np.int8)]):
        raise SystemExit('unexpected gen_hemi layout')
    labels = geo.individual_label_masks(cfg, a.subj, gl, gr, mne)
    Q = float(api.levels()['Q_nAm']['E2'])
    sig_bg = api.sigma_bg()
    W1 = [dict(start_ms=0, stop_ms=0, i0=0, i1=1)]
    prov_inputs = [zpath, c8_wb.SIM_CODE.parent / 'cache' / f'hm_{a.subj}_meg.npz', c8_wb.SIM_CODE.parent / 'cache' / 'group.npz',
                   c8_wb.SIM_CODE.parent / 'results' / 'snr_levels.json'] + [c8_wb.SIM_CODE / 'simlib' / f for f in c8_wb.SIMLIB_FILES]
    f, finfo = c8_wb.features8(z, MODEL)
    ps = c8_wb.stat_for_model(cfg, z, MODEL)
    for H in hyps:
        names = c8['hypotheses'][H]
        region = np.zeros(gl.size + gr.size, bool)
        if names == ['__all__']:
            for nm, m in labels.items():
                if nm not in ('unknown', 'corpuscallosum'):
                    region |= m
        else:
            for nm in names:
                region |= labels[nm]
        patch = np.flatnonzero(region)
        if patch.size == 0:
            raise SystemExit(f'{a.subj} {H}: empty patch')
        for k in reals:
            out = out_dir / f'{a.subj}_{H}_{MODEL}_r{k}.npz'
            if out.exists():
                continue
            t0 = time.time()
            parts = c8_wb.seed_parts(a.subj, H, MODEL, k)
            ref_p = q2.REAL / 'results' / 'c8_wb' / f'{a.subj}_{H}_{MODEL}_r{k}.npy'
            ref_meta = json.loads(ref_p.with_suffix('.json').read_text())
            same = dict(seed_int=int(ref_meta['seed_int']) == int(stable_int(*parts)), simlib_md5=ref_meta['simlib_md5'] == md5_before,
                        Q_nAm=float(ref_meta['Q_nAm']) == Q, n_reps=int(ref_meta['n_reps']) == n_rep,
                        n_patch_gen_sources=int(ref_meta['n_patch_gen_sources']) == int(patch.size))
            if not all(same.values()):
                raise SystemExit(f'{a.subj} {H} r{k}: differs from the stored v3 C8 realisation: {same}')
            rng, seed = rng_for(*parts)
            zz, meta, _ = gen.simulate_subject(hm, f, sig_bg, n_rep, [{'patch': patch, 'code': c8['code'], 'Q': Q}], rng)
            y = api.source_data(hm, zz, 'MNE')  # (n_src, n_rep, 64)
            F = np.ascontiguousarray(y[hm['morph']].transpose(2, 1, 0)[..., None], dtype=np.float32)  # (64, n_rep, 5124, 1)
            t_gen = time.time() - t0
            mask = np.ones((64, n_rep), bool)
            sigma, _ = ec.residual_sd(F, mask)
            if not sigma.min() > 0:
                raise FloatingPointError('C8: zero residual SD at a vertex (nearest-vertex morph gives every vertex data)')
            t1 = time.time()
            sl = ec.searchlight_variants(F, mask, W1, g['neighbours'], ps, [MODEL], sigma, log_every=0)
            t_sl = time.time() - t1
            maps = {me: sl[f'{me}_{MODEL}'][:, 0] for me in ec.METHODS}
            for me, v in maps.items():
                if not np.all(np.isfinite(v)):
                    raise FloatingPointError(f'{me}: non-finite C8 map')
            chk = dict(v3_c8_json=str(ref_p.with_suffix('.json')), equal_to_v3_c8_json=same)
            if a.check_m2 == 'all' or (a.check_m2 == 'first' and k == 0):
                t2 = time.time()
                m2 = v3_searchlight(F, mask, W1, g['neighbours'], ps, [MODEL], do_corr=False, log_every=0)[f'crossnobis_{MODEL}'][:, 0]
                ref = np.load(ref_p)
                chk.update(m2_vs_stored_v3_c8=dict(file=str(ref_p), bitwise_equal=bool(np.array_equal(m2, ref)),
                                                   max_abs_diff=float(np.abs(m2.astype(float) - ref).max())), m2_s=time.time() - t2)
                chk['seed_int_equal_v3'] = same['seed_int']
                if not chk['m2_vs_stored_v3_c8']['bitwise_equal']:
                    raise SystemExit(f'{a.subj} {H} r{k}: regenerated M2 map differs from the stored v3 C8 map')
            prov_k = q2.Prov(__file__, inputs=prov_inputs).finish()
            q2.write_json(out.with_suffix('.json'), dict(
                subject=a.subj, hypothesis=H, labels=names, model=MODEL, realisation=k, seed_parts=list(parts), seed=seed,
                seed_int=int(stable_int(*parts)), n_patch_gen_sources=int(patch.size), code=c8['code'], level='E2', Q_nAm=Q,
                sigma_bg_nAm=sig_bg, n_reps=n_rep, features=finfo, methods=list(ec.METHODS), check=chk,
                timing_s=dict(generate_and_project=t_gen, searchlights=t_sl, total=time.time() - t0),
                generator_meta={k_: (v if not isinstance(v, (np.floating, np.integer)) else float(v)) for k_, v in meta.items()},
                simlib_md5=md5_before, provenance=prov_k))
            # the npz is written last: its existence marks a finished realisation (re-runs skip it)
            q2.save_npz(out, prov_k, **{f'{me}_{MODEL}': v.astype(np.float32) for me, v in maps.items()}, sigma_v=sigma.astype(np.float32))
            print(a.subj, H, MODEL, k, f'{time.time() - t0:.1f}s', json.dumps(chk), flush=True)
    if c8_wb.simlib_md5() != md5_before:
        raise SystemExit('simlib files changed during the run')


if __name__ == '__main__':
    main()
