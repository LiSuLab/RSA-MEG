#!/usr/bin/env python3
"""DV-C16: freeze the EEG 32- and 16-channel subsets (farthest-point sampling) BEFORE any subset RSA is computed.

Positions: the mean digitised EEG positions (head coordinates, mm) of the 8 EEG-sensor listeners, as stored by v3 in
real/results/group/sensor_searchlight_and_topo.npz (pos_mm_mean__eeg, ch__eeg); asserted equal to the mean of the
per-listener positions in real/results/subjects/<S>_sensorextras.npz (pos_mm__eeg, ch__eeg), same channel order.
Rule: start = the channel with the largest z (most superior, the vertex) in the mean positions; then add, one at a
time, the channel whose minimum 3-D Euclidean distance to the channels already chosen is largest (ties -> lowest
channel index). The 32-channel list is the first 32 of the sequence and the 16-channel list its first 16 (nested).
Writes real/q2mod/results/c16/eeg_fps_channels.json (refuses to overwrite).
"""
import sys
sys.dont_write_bytecode = True
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import q2common as q2  # noqa: E402
q2.setup_v3('v1')
from common import load_config  # noqa: E402
import fusion_core as fc  # noqa: E402

OUT = q2.RESULTS / 'c16' / 'eeg_fps_channels.json'
SIZES = (32, 16)


def main():
    q2.assert_inside_q2(OUT)
    if OUT.exists():
        raise SystemExit(f'{OUT} exists (frozen); refusing to overwrite')
    cfg = load_config()
    subs = list(cfg['cohorts']['eeg_sensor'])
    gpath = q2.REAL / 'results' / 'group' / 'sensor_searchlight_and_topo.npz'
    g = np.load(gpath, allow_pickle=True)
    names = [str(c) for c in g['ch__eeg']]
    pos = np.asarray(g['pos_mm_mean__eeg'], float)
    gsubs = [str(s) for s in g['subjects__eeg']]
    if sorted(gsubs) != sorted(subs):
        raise SystemExit(f'group file EEG subjects {gsubs} differ from the cohort {subs}')
    per, inputs = [], [gpath]
    for s in subs:
        p = q2.REAL / 'results' / 'subjects' / f'{s}_sensorextras.npz'
        q = np.load(p, allow_pickle=True)
        if [str(c) for c in q['ch__eeg']] != names:
            raise SystemExit(f'{s}: EEG channel order differs')
        per.append(np.asarray(q['pos_mm__eeg'], float))
        inputs.append(p)
    per = np.stack(per)
    diff = float(np.abs(per.mean(0) - pos).max())
    if diff > 1e-9:
        raise SystemExit(f'mean of per-listener positions differs from the group file by {diff} mm')
    ep = q2.REAL / 'cache'
    for s in subs:  # the epochs use the same 64 channels in the same order
        e = np.load(ep / f'{s}_epochs.npz', allow_pickle=True)
        if [str(c) for c in e['ch_eeg']] != names:
            raise SystemExit(f'{s}: epoch EEG channel order differs from the position files')
    start = int(np.argmax(pos[:, 2]))
    seq = fc.fps_order(pos, max(SIZES), start)
    lists = {str(k): dict(indices=seq[:k], names=[names[i] for i in seq[:k]]) for k in SIZES}
    for k in SIZES:
        sub = pos[seq[:k]]
        d = np.linalg.norm(sub[:, None] - sub[None], axis=-1)
        np.fill_diagonal(d, np.inf)
        lists[str(k)]['min_spacing_mm'] = float(d.min())
        lists[str(k)]['median_nn_spacing_mm'] = float(np.median(d.min(1)))
    dev = np.linalg.norm(per - pos[None], axis=-1)
    prov = q2.Prov(__file__, inputs=inputs).finish()
    q2.write_json(OUT, dict(
        role='DV-C16 frozen EEG channel subsets (farthest-point sampling); written before any subset RSA',
        rule='start = argmax z of the mean head-coordinate positions (vertex); greedy farthest-point sampling with '
             '3-D Euclidean distance; ties -> lowest channel index; 16 = first 16 of the 32-channel sequence',
        positions='mean digitised positions (head coordinates, mm) of the 8 EEG listeners ' + ', '.join(subs),
        start_channel=names[start], sequence_indices=seq, sequence_names=[names[i] for i in seq], subsets=lists,
        channel_names_all=names, mean_positions_mm=pos, per_listener_deviation_mm=dict(median=float(np.median(dev)), max=float(dev.max())),
        provenance=prov))
    print(OUT)
    for k in SIZES:
        print(k, lists[str(k)]['names'])


if __name__ == '__main__':
    main()
