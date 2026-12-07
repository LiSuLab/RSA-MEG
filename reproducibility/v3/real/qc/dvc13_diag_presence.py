#!/usr/bin/env python3
"""DV-C13 diagnosis (model-free; reads only the presence masks of the epoch caches, no data values).
For every participant/type of the Fig 3b common metric: presence-mask summary and, for the first
N permutations of the DV-C7 scheme (same seeds as common_metric.py), how many break the crossnobis
fold requirement (a word pair with no ordered playback pair a != b holding both words)."""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, '/Users/mickey/Documents/Codex/rsa-soto-2026-10-03/revision_20261204_v3/real/code')
from common import load_config
from common_metric import playback_permutations
from run_subject import load_models

def den_min(mask):
    M = mask.T.astype(np.float64)  # (R, C)
    R = M.shape[0]
    Q = M[:, None, :] * M[None, :, :]
    Q[np.arange(R), np.arange(R)] = 0.0
    den = np.einsum('abi,abj->ij', Q, Q)
    iu = np.triu_indices(mask.shape[0], 1)
    return den[iu].min(), int((den[iu] <= 0).sum())

cfg = load_config()
z, _ = load_models(cfg)
N = int(sys.argv[1]) if len(sys.argv) > 1 else 200
out = {}
for typ, key, coh in (('eeg', 'mask_eeg', 'eeg_sensor'), ('grad', 'mask_meg', 'meg_sensor')):
    for s in cfg['cohorts'][coh]:
        E = np.load(Path(cfg['real']) / 'cache' / f'{s}_epochs.npz', allow_pickle=True)
        mask = np.asarray(E[key], bool)
        seed = cfg['fig3b']['seed'] + int(s[1:])
        P = playback_permutations(z['word_type_id'], N, mask.shape[1], seed)
        rows = np.arange(mask.shape[0])
        fails, pairs0 = 0, []
        for k in range(N):
            mp = mask[P[k].T, np.arange(mask.shape[1])[None, :]]
            d, n0 = den_min(mp)
            if d <= 0:
                fails += 1; pairs0.append(n0)
        first_fail = None
        for k in range(N):
            mp = mask[P[k].T, np.arange(mask.shape[1])[None, :]]
            if den_min(mp)[0] <= 0:
                first_fail = k; break
        out[f'{typ}_{s}'] = dict(R=int(mask.shape[1]), rejected_cells=int((~mask).sum()),
            playbacks_complete=int(mask.all(0).sum()), playbacks_empty=int((~mask).all(0).sum()),
            per_word_min=int(mask.sum(1).min()), per_word_max=int(mask.sum(1).max()),
            observed_den_min=float(den_min(mask)[0]), perms_checked=N, perms_failing=fails,
            first_failing_perm=first_fail, max_pairs_without_fold_pair=max(pairs0) if pairs0 else 0)
        print(typ, s, out[f'{typ}_{s}'], flush=True)
Path(sys.argv[2]).write_text(json.dumps(out, indent=1))
