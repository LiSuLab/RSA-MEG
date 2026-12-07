#!/usr/bin/env python3
"""Per-participant sensor-level data displays (orchestrator G1 addendum, Option B; pre-specified before
stage 2/3 results exist).

  * Evoked arrays: the participant's average over all retained target epochs (olc), per sensor type,
    all channels x samples, plus the topography values at 100 and 200 ms; channel names and positions.
  * Sensor-space searchlight (MEG grad; EEG descriptive): neighbourhood = channels whose sensor position
    lies within sensor_searchlight.radius_mm (3-D distance; MEG device coordinates, EEG head coordinates)
    of the centre channel; per neighbourhood: Ledoit-Wolf whitening of the single-playback residuals,
    crossnobis RDMs for the windows inside the analysis windows of the sensor-searchlight models, frozen
    rank statistic (frozen covariates) for those models (MODELS_FROZEN.json -> analysis_plan; v3 plan:
    A1 in 50-200 ms, B1 in 100-250 ms).
Writes results/subjects/<S>_sensorextras<tag>.npz/.json.
Usage: sensor_extras.py SUBJ [--force] [--out-tag X]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import Provenance, load_config, save_npz, set_single_thread_env, window_indices_inside, windows, write_json  # noqa: E402
import model_layer as ml  # noqa: E402
import rsa_core as rc  # noqa: E402
from run_subject import load_models, model_sets  # noqa: E402


def channel_positions_mm(info, names):
    idx = [info['ch_names'].index(n) for n in names]
    return 1000.0 * np.array([info['chs'][i]['loc'][:3] for i in idx])


def neighbourhoods(pos_mm, radius_mm):
    d = np.linalg.norm(pos_mm[:, None, :] - pos_mm[None, :, :], axis=-1)
    return [np.flatnonzero(d[i] <= radius_mm) for i in range(pos_mm.shape[0])]


def sensor_searchlight(X, mask, wins, nbrs, ps, models):
    """X (C, R, F, T). Returns name -> (F, W) partial-rho maps and neighbourhood sizes."""
    m = mask.astype(np.float32)
    n_c = m.sum(1)
    mean = np.einsum('cr,crft->cft', m, X) / np.maximum(n_c, 1)[:, None, None]
    keep = mask & (n_c >= 2)[:, None]
    out = {mm: np.zeros((X.shape[2], len(wins))) for mm in models}
    for i, nb in enumerate(nbrs):
        Xv = X[:, :, nb, :]
        Z = (Xv - mean[:, None, nb, :])[keep].transpose(0, 2, 1).reshape(-1, nb.size).astype(np.float64)
        S, _ = rc.ledoit_wolf(Z)
        w_, U = np.linalg.eigh(S)
        Wm = (U / np.sqrt(np.maximum(w_, w_.max() * 1e-12))) @ U.T
        cn, _ = rc.crossnobis_windows(rc.apply_whitener(Xv, Wm), mask, wins)
        for mm, val in ps(cn, names=models).items():
            out[mm][i] = val
    for mm, v in out.items():
        if not np.all(np.isfinite(v)):
            raise FloatingPointError(f'sensor searchlight: non-finite value for {mm}')
    return out, np.array([nb.size for nb in nbrs])


def main():
    set_single_thread_env()
    import mne
    ap = argparse.ArgumentParser()
    ap.add_argument('subj')
    ap.add_argument('--force', action='store_true')
    ap.add_argument('--out-tag', default='')
    ap.add_argument('--epochs-tag', default='')
    a = ap.parse_args()
    cfg = load_config()
    sc = cfg['sensor_searchlight']
    out_path = Path(cfg['real']) / 'results' / 'subjects' / f'{a.subj}_sensorextras{a.out_tag}.npz'
    if out_path.exists() and not a.force:
        print('exists, skipping', out_path)
        return
    z, zpath = load_models(cfg)
    ps, _, _ = model_sets(cfg, z)
    ep_path = Path(cfg['real']) / 'cache' / f'{a.subj}_epochs{a.epochs_tag}.npz'
    E = np.load(ep_path, allow_pickle=True)
    ecfg = json.loads((Path(cfg['root']) / 'derivatives' / a.subj / 'sensors_approved_v1' / 'effective_config.json').read_text())
    raw_path = next(p for p in (Path(cfg['root']) / 'derivatives' / a.subj / 'sensors_approved_v1' / f"{r['id']}_preprocessed_raw.fif"
                                for r in ecfg['runs']) if p.exists())
    info = mne.io.read_info(raw_path, verbose=False)
    prov = Provenance(__file__, inputs=[zpath, ep_path, raw_path])
    coh = cfg['cohorts']
    types = (['grad', 'mag'] if a.subj in coh['meg_sensor'] else []) + (['eeg'] if a.subj in coh['eeg_sensor'] else [])
    wins = windows(cfg)
    widx = {m: window_indices_inside(wins, *ml.model_window(cfg, m)) for m in sc['models']}
    sub_w = sorted(set().union(*[set(v) for v in widx.values()]))
    wsub = [wins[k] for k in sub_w]
    times = E['times']
    res, timing, meta = {}, {}, {}
    for t in types:
        X = E[f'X_{t}_olc']
        mask = E['mask_meg'] if t != 'eeg' else E['mask_eeg']
        names = [str(c) for c in E[f'ch_{t}']]
        pos = channel_positions_mm(info, names)
        m = mask.astype(np.float32)
        ev = np.einsum('cr,crft->ft', m, X) / m.sum()
        res[f'evoked/{t}'] = ev.astype(np.float32)
        for ms in sc['topo_times_ms']:
            res[f'topo/{t}/{ms}ms'] = ev[:, int(np.argmin(np.abs(times - ms / 1000.0)))]
        res[f'pos_mm/{t}'] = pos
        res[f'ch/{t}'] = np.array(names)
        if t in sc['types']:
            tt = time.time()
            nb = neighbourhoods(pos, sc['radius_mm'])
            maps, sizes = sensor_searchlight(X, mask, wsub, nb, ps, sc['models'])
            for mm, v in maps.items():
                res[f'ssl/{t}/{mm}'] = v.astype(np.float32)
            res[f'ssl/{t}/nb_size'] = sizes
            timing[f'ssl_{t}_s'] = time.time() - tt
            meta[f'ssl_{t}'] = dict(n_centres=len(nb), nb_size=dict(min=int(sizes.min()), median=float(np.median(sizes)), max=int(sizes.max())))
    res['ssl_window_index'] = np.array(sub_w)
    meta.update(subject=a.subj, types=types, searchlight_windows=[[w['start_ms'], w['stop_ms']] for w in wsub], searchlight_window_index=sub_w,
                model_windows_in_subset={m: [sub_w.index(k) for k in v] for m, v in widx.items()},
                radius_mm=sc['radius_mm'], position_frames=dict(meg='device (m -> mm)', eeg='head (m -> mm)'), info_file=str(raw_path),
                timing_s=timing, analysis_plan=ml.describe(cfg))
    p = prov.finish()
    p['meta'] = meta
    save_npz(out_path, p, **{k.replace('/', '__'): np.asarray(v) for k, v in res.items()})
    write_json(out_path.with_suffix('.json'), dict(meta=meta, provenance=p))
    print(json.dumps(dict(subject=a.subj, timing=timing, meta={k: v for k, v in meta.items() if k.startswith('ssl')}), indent=1))


if __name__ == '__main__':
    main()
