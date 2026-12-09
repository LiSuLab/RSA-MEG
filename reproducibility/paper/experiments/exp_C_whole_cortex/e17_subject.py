#!/usr/bin/env python3
"""DV-C17 (Experiment E), one MEG-source listener: whole-cortex searchlight maps for M1, M2d, M2e (e17_core) on the
v3 C4 data (olc single-playback MNE source estimates from the per-run v2 operators, morphed to fsaverage ico4 with the
v2 morph matrices exactly as run_source.py does), all 31 windows (or --windows for the dry run), models = the v3
searchlight set (A1, B1, A2; partial Spearman with the frozen covariates, plan v1 pinned as in v3 stage 2).
QC: the M1 maps are compared with the stored v3 C4 correlation maps (real/results/subjects/<S>_megsource.npz).
Writes real/q2mod/results/e17<tag>/<S>_e17.npz + .json.
Usage: e17_subject.py SUBJ [--windows 12] [--methods M1,M2d,M2e] [--out-tag _DRYRUN] [--force]
"""
import sys
sys.dont_write_bytecode = True
import argparse  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import q2common as q2  # noqa: E402
q2.setup_v3('v1')
from common import load_config, windows  # noqa: E402  (v3)
import geometry as geo  # noqa: E402
import model_layer as ml  # noqa: E402
from run_subject import load_models  # noqa: E402
import e17_core as ec  # noqa: E402

EXPECTED_SOURCE = ['E2', 'E3', 'E4', 'E9', 'E10', 'E14', 'E15', 'E17', 'E18']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('subj')
    ap.add_argument('--windows', default=None)
    ap.add_argument('--methods', default=','.join(ec.METHODS))
    ap.add_argument('--out-tag', default='')
    ap.add_argument('--force', action='store_true')
    a = ap.parse_args()
    out_path = q2.assert_inside_q2(q2.RESULTS / f'e17{a.out_tag}' / f'{a.subj}_e17.npz')
    if out_path.exists() and not a.force:
        print('exists, skipping', out_path)
        return
    cfg = load_config()
    if list(cfg['cohorts']['meg_source']) != EXPECTED_SOURCE or a.subj not in EXPECTED_SOURCE:
        raise SystemExit('cohort mismatch')
    methods = [m for m in a.methods.split(',') if m]
    if any(m not in ec.METHODS for m in methods):
        raise SystemExit(f'unknown method in {methods}')
    z, zpath = load_models(cfg)
    models = list(cfg['source']['searchlight_models_both'])  # v3 plan: A1, B1, A2
    ps = ml.stat_for(cfg, z, models)
    wins = windows(cfg)
    widx = list(range(len(wins))) if a.windows is None else [int(k) for k in a.windows.split(',')]
    wsel = [wins[k] for k in widx]
    cache = q2.REAL / 'cache'
    if not (cache / 'fsaverage_ico4_geometry.npz').exists():
        raise SystemExit('fsaverage geometry cache missing (geometry.fsaverage_geometry would write into real/cache)')
    g = geo.fsaverage_geometry(cfg, None)
    meta_p = cache / f'{a.subj}_megsrc_meta.npz'
    mt = np.load(meta_p, allow_pickle=True)
    mask = mt['mask']
    version = [v for v in ('olc', 'unc') if (cache / f'{a.subj}_megsrc_{v}.npy').exists()][0]
    if version != 'olc':
        raise SystemExit('primary source version is not olc')
    src = cache / f'{a.subj}_megsrc_{version}.npy'
    stored_p = q2.REAL / 'results' / 'subjects' / f'{a.subj}_megsource.npz'
    prov = q2.Prov(__file__, inputs=[zpath, src, meta_p, stored_p, cache / 'fsaverage_ico4_geometry.npz',
                                     q2.R / cfg['paths']['morph_dir'] / a.subj / 'geometry_matrix.npz'])
    timing = {}
    t0 = time.time()
    A = geo.morph_matrix(cfg, a.subj, mt['source_ids'], g['target_ids'])
    S = np.load(src, mmap_mode='r')
    Cn, Rn, Vn, Tn = S.shape
    F = np.empty((Cn, Rn, A.shape[0], Tn), np.float32)
    for c in range(Cn):
        for r in range(Rn):
            F[c, r] = A @ S[c, r]
    timing['morph_s'] = time.time() - t0
    t0 = time.time()
    sigma, n_res = ec.residual_sd(F, mask)
    valid = np.asarray(abs(A).sum(1)).ravel() > 0  # fsaverage vertices that receive data from this listener's morph
    if not np.array_equal(sigma > 0, valid):
        raise SystemExit('zero-residual vertices differ from the vertices without morphed data')
    timing['sigma_s'] = time.time() - t0
    t0 = time.time()
    maps = ec.searchlight_variants(F, mask, wsel, g['neighbours'], ps, models, sigma, methods=methods)
    timing['searchlight_s'] = time.time() - t0
    timing['searchlight_n_windows'] = len(wsel)
    for k, v in maps.items():
        if not np.all(np.isfinite(v)):
            raise FloatingPointError(f'{k}: non-finite map value')
    qc = {}
    if 'M1' in methods:
        st_ = np.load(stored_p, allow_pickle=True)
        for mm in models:
            ref = np.asarray(st_[f'olc__searchlight__correlation_{mm}'])[:, widx]
            qc[f'M1_{mm}_vs_v3_correlation'] = dict(bitwise_equal=bool(np.array_equal(maps[f'M1_{mm}'], ref)),
                                                    max_abs_diff=float(np.abs(maps[f'M1_{mm}'].astype(float) - ref).max()))
    gate = [k for k, v in qc.items() if not v['bitwise_equal']]
    qc['gate_failures'] = gate
    if gate:  # keep the outputs for diagnosis under another name; the listener counts as not done
        out_path = out_path.with_name(out_path.stem + '_QCFAIL.npz')
    res = {f'olc__{k}': v for k, v in maps.items()}
    res['sigma_v'] = sigma.astype(np.float32)
    res['window_index'] = np.array(widx)
    meta = dict(subject=a.subj, methods=methods, models=models, version=version, n_playbacks=int(Rn), n_epochs=int(mask.sum()),
                n_vertices_without_data=int((~valid).sum()),
                n_residual_rows=int(n_res), windows=[[w['start_ms'], w['stop_ms']] for w in wsel], window_index=widx,
                n_centres=len(g['neighbours']), radius_mm=g['radius_mm'], timing_s=timing, qc=qc, analysis_plan=ml.describe(cfg))
    p = prov.finish()
    p['meta'] = meta
    q2.write_json(out_path.with_suffix('.json'), dict(meta=meta, provenance=p))
    q2.save_npz(out_path, p, **res)  # written last: its existence marks a finished listener (re-runs skip it)
    print(json.dumps(dict(subject=a.subj, timing=timing, qc=qc), indent=1))
    if gate:
        raise SystemExit(f'QC gate failed (M1 is not the stored v3 correlation searchlight): {gate}')


if __name__ == '__main__':
    main()
