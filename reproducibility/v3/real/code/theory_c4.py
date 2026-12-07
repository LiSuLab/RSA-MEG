#!/usr/bin/env python3
"""Theory models (D8; DV-C12a): group whole-cortex searchlight maps, C4 style (group_real.c4_section), from the
theory searchlight pass (theory_source.py; MEG source N=9): for every theory RDM and distance, the per-participant
mean over the C4 window, two-sided exhaustive sign-flip spatial cluster mass on the fsaverage ico4 adjacency; for
the D models (crossnobis) also the spatiotemporal test (secondary), as for A1/B1.
Writes real/results/group/group_theory_c4.json and theory_c4_maps.npz.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import Provenance, load_config, save_npz, set_single_thread_env, window_indices_inside, windows, write_json  # noqa: E402
import geometry as geo  # noqa: E402
import model_layer as ml  # noqa: E402
import stats_real as st  # noqa: E402


def main():
    set_single_thread_env()
    import mne
    cfg = load_config()
    plan = ml.get(cfg)
    if plan.get('version') != 2:
        raise SystemExit('plan v2 required')
    wins = windows(cfg)
    g = geo.fsaverage_geometry(cfg, mne)
    wsel = window_indices_inside(wins, *cfg['source']['c4_window_ms'])
    d_theory = Path(cfg['real']) / 'results' / 'theory'
    subs = cfg['cohorts']['meg_source']
    files = [d_theory / f'{s}_theory_megsource_sl.npz' for s in subs]
    data = [np.load(f, allow_pickle=True) for f in files]
    tmods = plan['theory_models']['models']
    res, maps = {}, {}
    thr, mx = cfg['cluster']['t_threshold_two_sided_p'], cfg['cluster']['exhaustive_max_n']
    for m, dm in tmods.items():
        for r in dm['rdms']:
            for d in ('crossnobis', 'correlation'):
                X = np.stack([np.asarray(q[f'olc__searchlight__{d}_{r}'], float) for q in data])  # (N, V, W)
                if X.shape[2] != len(wins):
                    raise SystemExit(f'{r} {d}: {X.shape[2]} windows')
                Xw = X[:, :, wsel].mean(2)
                t = st.cluster_test_graph(Xw, g['adjacency'], thr, mx)
                maps[f'{d}_{r}_mean'] = Xw.mean(0)
                maps[f'{d}_{r}_per_participant'] = Xw.astype(np.float32)
                maps[f'{d}_{r}_t'] = t.pop('t')
                t.pop('null_max_abs_mass')
                res[f'{d}/{r}/window_{cfg["source"]["c4_window_ms"]}'] = dict(t, subjects=subs, family=dm['family'],
                                                                                test='two-sided exhaustive sign-flip spatial cluster mass on fsaverage ico4 adjacency')
                if d == 'crossnobis' and dm['family'] == 'D':
                    t2 = st.cluster_test_graph(X, g['adjacency'], thr, mx)
                    t2.pop('t')
                    t2.pop('null_max_abs_mass')
                    for c in t2['clusters']:
                        c['nodes'] = c['nodes'][:50]
                    res[f'{d}/{r}/spatiotemporal'] = dict(t2, role='secondary')
    prov = Provenance(__file__, inputs=files)
    out = Path(cfg['real']) / 'results' / 'group'
    save_npz(out / 'theory_c4_maps.npz', prov.finish(), **maps)
    res['provenance'] = prov.finish()
    res['c4_window_ms'] = cfg['source']['c4_window_ms']
    write_json(out / 'group_theory_c4.json', res)
    print(json.dumps({k: [(c['sign'], c.get('n_nodes'), round(c['p_fwer'], 4)) for c in v['clusters'][:3]]
                      for k, v in res.items() if isinstance(v, dict) and 'clusters' in v and ('D_' in k)}, indent=1))


if __name__ == '__main__':
    main()
