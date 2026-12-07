#!/usr/bin/env python3
"""DV-C14: C8 group comparison for the W-B-generator predictions (stage 5). Same statistic as group_real.c8_section:
vertex-wise Pearson r between the group-mean observed map and the group-mean prediction of each hypothesis, 95%
participant-bootstrap CI (c8.n_boot, seed c8.seed), bootstrap probability of being best; the expectation stated
beforehand is kept. Observed maps: A1 = stage-2 C4 searchlight (olc/searchlight/crossnobis_A1) averaged over A1's
window; D_q14 = theory searchlight pass (theory_source.py) averaged over the C4 window (theory models have no own window).
Writes real/results/group/group_c8_wb.json.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import Provenance, load_config, window_indices_inside, windows, write_json  # noqa: E402
import c8_wb  # noqa: E402
import model_layer as ml  # noqa: E402
import stats_real as st  # noqa: E402


def main():
    cfg = load_config()
    c8 = cfg['c8']
    wins = windows(cfg)
    real = Path(cfg['real'])
    subs_all = cfg['cohorts']['meg_source']
    rng = np.random.default_rng(c8['seed'])
    res, inputs = {}, [ml.frozen_path(cfg)]
    for M in c8_wb.c8_models(cfg):
        if M in ml.get(cfg)['models']:
            win = ml.model_window(cfg, M)
            src, key = 'subjects/{s}_megsource.npz', f'olc__searchlight__crossnobis_{M}'
        else:
            win = list(cfg['source']['c4_window_ms'])
            src, key = 'theory/{s}_theory_megsource_sl.npz', f'olc__searchlight__crossnobis_{M}'
        wsel = window_indices_inside(wins, *win)
        obs, subs = [], []
        for s in subs_all:
            p = real / 'results' / src.format(s=s)
            q = np.load(p, allow_pickle=True)
            obs.append(np.asarray(q[key], float)[:, wsel].mean(1))
            subs.append(s)
            inputs.append(p)
        Obs = np.stack(obs)
        st.require_finite(Obs, f'C8 observed {M}')
        pred = {}
        for H in c8['hypotheses']:
            P = []
            for s in subs:
                fs = sorted((real / 'results' / 'c8_wb').glob(f'{s}_{H}_{M}_r*.npy'))
                if len(fs) != c8['n_realisations']:
                    raise SystemExit(f'{s} {H} {M}: {len(fs)} realisations, expected {c8["n_realisations"]}')
                P.append(np.mean([np.load(x) for x in fs], 0))
            pred[H] = np.stack(P)
            st.require_finite(pred[H], f'C8 prediction {H} {M}')
        boot = rng.integers(0, len(subs), size=(c8['n_boot'], len(subs)))
        out, rb_all = {}, {}
        for H, P in pred.items():
            r_obs = float(np.corrcoef(Obs.mean(0), P.mean(0))[0, 1])
            rb = np.array([np.corrcoef(Obs[b].mean(0), P[b].mean(0))[0, 1] for b in boot])
            rb_all[H] = rb
            out[H] = dict(r=r_obs, ci95=np.percentile(rb, [2.5, 97.5]).tolist(), n_boot=c8['n_boot'])
        Rb = np.stack([rb_all[h] for h in pred])
        for i, h in enumerate(pred):
            out[h]['p_best_bootstrap'] = float(np.mean(np.argmax(Rb, 0) == i))
        out['best'] = max(pred, key=lambda h: out[h]['r'])
        out.update(subjects=subs, observed_window_ms=win, observed_source=src.format(s='<S>') + ':' + key,
                   expectation_stated_beforehand='H_lang expected to fit no better than H_early or H_assoc for acoustic and phonetic models',
                   generator='W-B frozen generator (simlib), DV-C14')
        res[M] = out
    res['provenance'] = Provenance(__file__, inputs=inputs).finish()
    write_json(real / 'results' / 'group' / 'group_c8_wb.json', res)
    print(json.dumps({m: {h: (v if not isinstance(v, dict) else {k: v[k] for k in ('r', 'ci95', 'p_best_bootstrap')}) for h, v in d.items()
                          if h in c8['hypotheses'] or h == 'best'} for m, d in res.items() if m != 'provenance'}, indent=1))


if __name__ == '__main__':
    main()
