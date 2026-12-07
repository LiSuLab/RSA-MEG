#!/usr/bin/env python3
"""Theory models C and D (PI decision D8; DV-C12, DV-C12a): MEG source searchlight pass for the theory models only
(the stage-2 C4 searchlight RDMs are not saved). Same data, morph, neighbourhoods, whitening, windows and distances as
the stage-2 C4 searchlight (run_source.searchlight); the crossnobis / correlation RDMs of each centre and window are
computed once and evaluated with each theory model's own covariate set (theory_models.stats): C = the frozen set,
D_x = the frozen set + D_x_prev + D_x_next + D_x_dsurp + SAMEWORD.
Writes real/results/theory/<S>_theory_megsource_sl.npz (maps (V, W) per distance and theory RDM).
Usage: theory_source.py SUBJ   (venv python, unpinned: plan v2)
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import Provenance, load_config, save_npz, set_single_thread_env, windows, write_json  # noqa: E402
import geometry as geo  # noqa: E402
import model_layer as ml  # noqa: E402
import rsa_core as rc  # noqa: E402
import theory_models as tm  # noqa: E402


def main():
    set_single_thread_env()
    import mne
    ap = argparse.ArgumentParser()
    ap.add_argument('subj')
    ap.add_argument('--windows', default=None, help='comma-separated window indices (smoke)')
    ap.add_argument('--out-tag', default='')
    ap.add_argument('--qc-models', default=None, help='QC only (with --windows): also evaluate these plan models with the '
                    'stage-2 statistic, to compare with the stage-2 C4 searchlight maps')
    a = ap.parse_args()
    if a.qc_models and not a.out_tag:
        raise SystemExit('--qc-models needs --out-tag (QC output only)')
    cfg = load_config()
    plan = ml.get(cfg)
    if plan.get('version') != 2:
        raise SystemExit('plan v2 required')
    fr = json.loads(ml.frozen_path(cfg).read_text())
    zpath = Path(fr['models_npz'])
    z = np.load(zpath, allow_pickle=True)
    out_path = Path(cfg['real']) / 'results' / 'theory' / f'{a.subj}_theory_megsource_sl{a.out_tag}.npz'
    if out_path.exists():
        raise SystemExit(f'{out_path} exists')
    cache = Path(cfg['real']) / 'cache'
    mt = np.load(cache / f'{a.subj}_megsrc_meta.npz', allow_pickle=True)
    mask = mt['mask']
    version = [v for v in ('olc', 'unc') if (cache / f'{a.subj}_megsrc_{v}.npy').exists()][0]  # primary version, as run_source
    src = cache / f'{a.subj}_megsrc_{version}.npy'
    prov = Provenance(__file__, inputs=[zpath, src, cache / f'{a.subj}_megsrc_meta.npz'])
    g = geo.fsaverage_geometry(cfg, mne)
    A = geo.morph_matrix(cfg, a.subj, mt['source_ids'], g['target_ids'])
    S = np.load(src, mmap_mode='r')
    Cn, Rn, Vn, Tn = S.shape
    F = np.empty((Cn, Rn, A.shape[0], Tn), np.float32)
    for c in range(Cn):
        for r in range(Rn):
            F[c, r] = A @ S[c, r]
    wins = windows(cfg)
    wsel = wins if a.windows is None else [wins[int(k)] for k in a.windows.split(',')]
    pss = tm.stats(cfg, z)  # {model: PartialSpearman over its RDMs with its covariate set}
    if a.qc_models:
        pss['__qc__'] = ml.stat_for(cfg, z, a.qc_models.split(','))
    names = {m: list(p.models) for m, p in pss.items()}
    V = F.shape[2]
    out = {f'{d}_{r}': np.full((V, len(wsel)), np.nan, np.float32) for d in ('crossnobis', 'correlation') for m in names for r in names[m]}
    nbrs = g['neighbours']
    m_ = mask.astype(np.float32)
    n_c = m_.sum(1)
    mean = np.einsum('cr,crvt->cvt', m_, F) / np.maximum(n_c, 1)[:, None, None]
    keep = mask & (n_c >= 2)[:, None]
    t0 = time.time()
    for v in range(V):  # identical to run_source.searchlight up to the model evaluation
        nb = nbrs[v]
        Fv = F[:, :, nb, :]
        Zr = (Fv - mean[:, None, nb, :])[keep].transpose(0, 2, 1).reshape(-1, nb.size).astype(np.float64)
        Sh, _ = rc.ledoit_wolf(Zr)
        w_, U = np.linalg.eigh(Sh)
        Wm = (U / np.sqrt(np.maximum(w_, w_.max() * 1e-12))) @ U.T
        Xw = rc.apply_whitener(Fv, Wm)
        cn, _ = rc.crossnobis_windows(Xw, mask, wsel)
        co = rc.correlation_windows(Fv, mask, wsel)
        for m, p in pss.items():
            for r, val in p(cn).items():
                out[f'crossnobis_{r}'][v] = val
            for r, val in p(co).items():
                out[f'correlation_{r}'][v] = val
        if (v + 1) % 500 == 0:
            print(f'  searchlight {v + 1}/{V} {time.time() - t0:.1f}s', flush=True)
    meta = dict(subject=a.subj, version=version, windows=[[w['start_ms'], w['stop_ms']] for w in wsel], radius_mm=g['radius_mm'],
                n_centres=V, theory_models={m: dict(rdms=names[m], extra_covariates=plan['theory_models']['models'][m]['extra_covariates'])
                                            for m in names if m != '__qc__'}, qc_models=a.qc_models, seconds=time.time() - t0, analysis_plan=ml.describe(cfg))
    p = prov.finish()
    p['meta'] = meta
    save_npz(out_path, p, **{f'{version}__searchlight__{k}': val for k, val in out.items()})
    write_json(out_path.with_suffix('.json'), dict(meta=meta, provenance=p))
    print('wrote', out_path, f'{time.time() - t0:.0f}s')


if __name__ == '__main__':
    main()
