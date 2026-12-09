#!/usr/bin/env python3
"""DV-C17 pre-run QC of the group code: the E group functions (e17_core.c4_item_test, c8_boot_index, c8_score) applied
to the STORED v3 inputs must reproduce the stored v3 group results exactly:
  * C4: v3 per-participant searchlight maps (real/results/subjects/<S>_megsource.npz, crossnobis and correlation, A1,
    B1, A1-B1) -> group_c4.json window tests (sign, size, mass, p_FWER of every cluster) and the crossnobis
    spatiotemporal tests;
  * C8: v3 observed A1 crossnobis map + v3 C8 predictions (real/results/c8_wb/*_A1_r*.npy) -> group_c8_wb.json A1 entry
    (r, CI, p_best, best).
Writes real/q2mod/qc/e17_group_code_reproduces_v3.json. Uses no new data and computes no new result.
"""
import sys
sys.dont_write_bytecode = True
import json  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import q2common as q2  # noqa: E402
q2.setup_v3('v1')
from common import load_config, window_indices_inside, windows  # noqa: E402
import geometry as geo  # noqa: E402
import model_layer as ml  # noqa: E402
import e17_core as ec  # noqa: E402


def sig(clusters):
    return [(c['sign'], int(c['n_nodes']), round(float(c['mass']), 9), round(float(c['p_fwer']), 12)) for c in clusters]


def main():
    cfg = load_config()
    subs = list(cfg['cohorts']['meg_source'])
    wins = windows(cfg)
    g = geo.fsaverage_geometry(cfg, None)
    thr, mx = cfg['cluster']['t_threshold_two_sided_p'], cfg['cluster']['exhaustive_max_n']
    c4w = window_indices_inside(wins, *cfg['source']['c4_window_ms'])
    files = [q2.REAL / 'results' / 'subjects' / f'{s}_megsource.npz' for s in subs]
    data = [np.load(f, allow_pickle=True) for f in files]
    v3c4p = q2.REAL / 'results' / 'group' / 'group_c4.json'
    v3c8p = q2.REAL / 'results' / 'group' / 'group_c8_wb.json'
    v3c4 = json.loads(v3c4p.read_text())
    v3c8 = json.loads(v3c8p.read_text())
    prov = q2.Prov(__file__, inputs=files + [v3c4p, v3c8p])
    out = {}
    W = cfg['source']['c4_window_ms']
    for d in ('crossnobis', 'correlation'):
        X = {m: np.stack([q[f'olc__searchlight__{d}_{m}'] for q in data]) for m in ('A1', 'B1')}
        items = [('A1', X['A1']), ('B1', X['B1']), ('A1_minus_B1', X['A1'] - X['B1'])]
        for name, A3 in items:
            r, r2, _ = ec.c4_item_test(A3, g['adjacency'], c4w, thr, mx, spatiotemporal=(d == 'crossnobis'))
            ref = v3c4[f'{d}/{name}/window_{W}']
            out[f'{d}/{name}/window'] = dict(equal=sig(r['clusters']) == sig(ref['clusters']), n_clusters=len(r['clusters']))
            if r2 is not None:
                ref2 = v3c4[f'{d}/{name}/spatiotemporal']
                out[f'{d}/{name}/spatiotemporal'] = dict(equal=sig(r2['clusters']) == sig(ref2['clusters']), n_clusters=len(r2['clusters']))
    c8 = cfg['c8']
    wA = window_indices_inside(wins, *ml.model_window(cfg, 'A1'))
    Obs = np.stack([np.asarray(q['olc__searchlight__crossnobis_A1'], float)[:, wA].mean(1) for q in data])
    pred = {}
    for H in c8['hypotheses']:
        P = []
        for s in subs:
            fs = sorted((q2.REAL / 'results' / 'c8_wb').glob(f'{s}_{H}_A1_r*.npy'))
            assert len(fs) == c8['n_realisations']
            P.append(np.mean([np.load(x) for x in fs], 0))
        pred[H] = np.stack(P)
    boot = ec.c8_boot_index(c8['seed'], len(subs), c8['n_boot'])
    sc = ec.c8_score(Obs, pred, boot)
    ref = v3c8['A1']
    out['c8_A1'] = dict(equal=all(sc[h]['r'] == ref[h]['r'] and sc[h]['ci95'] == ref[h]['ci95'] and sc[h]['p_best_bootstrap'] == ref[h]['p_best_bootstrap']
                                  for h in c8['hypotheses']) and sc['best'] == ref['best'],
                        max_abs_diff_r=max(abs(sc[h]['r'] - ref[h]['r']) for h in c8['hypotheses']))
    res = dict(role='DV-C17 pre-run QC: E group functions on stored v3 inputs reproduce stored v3 group results', checks=out,
               all_equal=bool(all(v['equal'] for v in out.values())), provenance=prov.finish())
    q2.write_json(q2.assert_inside_q2(q2.Q2 / 'qc' / 'e17_group_code_reproduces_v3.json'), res)
    print(json.dumps(dict(all_equal=res['all_equal'], checks=out), indent=1))


if __name__ == '__main__':
    main()
