#!/usr/bin/env python3
"""DV-C17 (Experiment E) group step, identical in windows, models and tests to the pre-specified v3 C4
(group_real.c4_section) and scored with C8 exactly as the v3 C8 group step (c8_wb_group.py):

C4 frame, for each method in M1 (Q4 MEG default, primary for E), M2d, M2e (secondary) and each item in A1, B1, A1-B1:
  per-participant map = mean partial rho over the 7 windows inside 50-250 ms; two-sided exhaustive sign-flip spatial
  cluster-mass test on the fsaverage ico4 mesh adjacency (stats_real.cluster_test_graph; |t| > t(0.975, 8); 512
  patterns at N = 9); the spatiotemporal test (vertices x 31 windows) as secondary. Each method x item is its own
  family, as in C4. A cluster is reported as significant at p_FWER < 0.05.
C8, model A1, each method: observed = per-participant A1 map averaged over A1's window (50-200 ms); prediction of each
  hypothesis = per-participant mean over its 10 realisations (e17_c8.py); vertex-wise Pearson r between the group-mean
  observed and predicted maps; 95 % participant-bootstrap CI and bootstrap probability of being best with the v3 C8
  resamples (default_rng(c8.seed = 20261209), first integers(0, 9, (10000, 9)) draw, as group_c8_wb.json's A1 entry).
References (read, not recomputed): v3 C4 crossnobis (M2) and correlation entries (group/group_c4.json) and the v3 C8
A1 entry (group/group_c8_wb.json); the M1 C4 result must equal the v3 correlation entry (QC).
Writes real/q2mod/results/e17<tag>/group_e17.json and e17_maps.npz.
Usage: e17_group.py [--tag _DRYRUN] [--base qc/selftest] [--allow-partial]   (--base relative to real/q2mod; self-test only)
"""
import sys
sys.dont_write_bytecode = True
import argparse  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import q2common as q2  # noqa: E402
q2.setup_v3('v1')
from common import load_config, window_indices_inside, windows  # noqa: E402
import geometry as geo  # noqa: E402
import model_layer as ml  # noqa: E402
import stats_real as st  # noqa: E402
import e17_core as ec  # noqa: E402

C8_MODEL = 'A1'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', default='')
    ap.add_argument('--base', default=None)
    ap.add_argument('--allow-partial', action='store_true')
    a = ap.parse_args()
    cfg = load_config()
    d = (q2.Q2 / a.base if a.base else q2.RESULTS) / f'e17{a.tag}'
    out_json = q2.assert_inside_q2(d / 'group_e17.json')
    subs = list(cfg['cohorts']['meg_source'])
    wins = windows(cfg)
    g = geo.fsaverage_geometry(cfg, None)
    thr, mx = cfg['cluster']['t_threshold_two_sided_p'], cfg['cluster']['exhaustive_max_n']
    c4w = window_indices_inside(wins, *cfg['source']['c4_window_ms'])
    files = {s: d / f'{s}_e17.npz' for s in subs}
    missing = [s for s, f in files.items() if not f.exists()]
    if missing and not a.allow_partial:
        raise SystemExit(f'missing: {missing}')
    data = {s: np.load(f, allow_pickle=True) for s, f in files.items() if f.exists()}
    subs = [s for s in subs if s in data]
    prov = q2.Prov(__file__, inputs=list(files[s] for s in subs))
    res = dict(role='DV-C17 Experiment E: supplementary re-analysis of the story whole-cortex searchlight with the Q4 MEG default '
                    '(M1) and M2d, M2e; the v3 C4 (M2) keeps its pre-specified label', subjects=subs,
               c4_window_ms=cfg['source']['c4_window_ms'], c4_window_index=c4w, threshold='|t| > t(0.975, N-1)')
    maps = {}
    c4_models = list(cfg['source']['c4_models'])
    contrasts = [tuple(x) for x in cfg['source']['c4_contrasts']]
    for me in ec.METHODS:
        X = {}
        for mm in c4_models:
            arr = np.stack([data[s][f'olc__{me}_{mm}'] for s in subs])  # (N, V, W) float32, as v3 c4_section (no cast)
            if arr.shape[2] != len(wins):
                raise SystemExit(f'{me} {mm}: {arr.shape[2]} windows (need all {len(wins)})')
            X[mm] = arr
        items = [(mm, X[mm]) for mm in c4_models] + [(f'{a_}_minus_{b_}', X[a_] - X[b_]) for a_, b_ in contrasts]
        for name, A3 in items:
            r, r2, Xw = ec.c4_item_test(A3, g['adjacency'], c4w, thr, mx)
            maps[f'{me}_{name}_mean'] = Xw.mean(0)
            maps[f'{me}_{name}_per_participant'] = Xw.astype(np.float32)
            maps[f'{me}_{name}_t'] = r.pop('t')
            r.pop('null_max_abs_mass')
            r['n_significant_clusters'] = int(sum(c['p_fwer'] < 0.05 for c in r['clusters']))
            for c in r['clusters']:
                c['nodes'] = c['nodes'] if c['p_fwer'] < 0.05 else c['nodes'][:50]
            res[f'{me}/{name}/window_{cfg["source"]["c4_window_ms"]}'] = dict(r, role='primary (Q4 MEG default)' if me == 'M1' else 'secondary')
            for c in r2['clusters']:
                c['nodes'] = c['nodes'][:50]
            res[f'{me}/{name}/spatiotemporal'] = dict(r2, role='secondary')
    # references from v3 and QC (M1 = v3 correlation C4)
    v3c4 = json.loads((q2.REAL / 'results' / 'group' / 'group_c4.json').read_text())
    prov.add(q2.REAL / 'results' / 'group' / 'group_c4.json', q2.REAL / 'results' / 'group' / 'group_c8_wb.json')
    res['v3_reference_c4'] = {k: dict(clusters=[dict(sign=c['sign'], n_nodes=c.get('n_nodes'), p_fwer=c['p_fwer']) for c in v['clusters'][:5]])
                              for k, v in v3c4.items() if isinstance(v, dict) and 'clusters' in v and k.split('/')[1] in c4_models + [f'{a_}_minus_{b_}' for a_, b_ in contrasts]}
    qc = {}
    for name in c4_models + [f'{a_}_minus_{b_}' for a_, b_ in contrasts]:
        k3 = f'correlation/{name}/window_{cfg["source"]["c4_window_ms"]}'
        kE = f'M1/{name}/window_{cfg["source"]["c4_window_ms"]}'
        if k3 in v3c4:
            a_ = [(c['sign'], c['n_nodes'], round(c['p_fwer'], 10), round(c['mass'], 8)) for c in v3c4[k3]['clusters']]
            b_ = [(c['sign'], c['n_nodes'], round(c['p_fwer'], 10), round(c['mass'], 8)) for c in res[kE]['clusters']]
            qc[f'M1_{name}_equals_v3_correlation_C4'] = bool(a_ == b_)
    res['qc'] = qc
    # C8 scoring (A1)
    c8 = cfg['c8']
    wA = window_indices_inside(wins, *ml.model_window(cfg, C8_MODEL))
    boot = ec.c8_boot_index(c8['seed'], len(subs), c8['n_boot'])
    c8d = d / 'c8'
    c8res = {}
    for me in ec.METHODS:
        Obs = np.stack([np.asarray(data[s][f'olc__{me}_{C8_MODEL}'], float)[:, wA].mean(1) for s in subs])  # as c8_wb_group
        st.require_finite(Obs, f'C8 observed {me}')
        pred, ok = {}, True
        for H in c8['hypotheses']:
            P = []
            for s in subs:
                fs = sorted(c8d.glob(f'{s}_{H}_{C8_MODEL}_r*.npz'))
                if len(fs) != c8['n_realisations']:
                    ok = False
                    break
                P.append(np.mean([np.load(x)[f'{me}_{C8_MODEL}'] for x in fs], 0))  # float32 mean, as c8_wb_group
            if not ok:
                break
            pred[H] = np.stack(P)
        if not ok:
            if not a.allow_partial:
                raise SystemExit(f'C8 realisations incomplete for {me}')
            continue
        out = ec.c8_score(Obs, pred, boot)
        out.update(observed_window_ms=ml.model_window(cfg, C8_MODEL), n_realisations=c8['n_realisations'], bootstrap_seed=c8['seed'])
        c8res[me] = out
    v3c8 = json.loads((q2.REAL / 'results' / 'group' / 'group_c8_wb.json').read_text())
    c8res['v3_reference_M2'] = {h: v for h, v in v3c8[C8_MODEL].items() if h in c8['hypotheses'] or h == 'best'}
    res['c8'] = c8res
    p = prov.finish()
    res['provenance'] = p
    q2.save_npz(d / 'e17_maps.npz', p, **maps)
    q2.write_json(out_json, res)
    print(json.dumps({k: [(c['sign'], c.get('n_nodes'), round(c['p_fwer'], 4)) for c in v['clusters'][:3]]
                      for k, v in res.items() if isinstance(v, dict) and 'clusters' in v and 'window' in k}, indent=1))
    print(json.dumps({me: {h: round(v['r'], 3) for h, v in o.items() if isinstance(v, dict) and 'r' in v} for me, o in c8res.items()}, indent=1))


if __name__ == '__main__':
    main()
