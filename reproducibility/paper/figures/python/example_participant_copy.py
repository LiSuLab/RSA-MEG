#!/usr/bin/env python3
# example_participant_copy.py -- EXEC-FIGD v4 (2026-12-08), FIG_RULINGS_S0 K1 (released): COPY of the frozen
# real/code/example_participant.py, md5 4abab0cee76f85ac01a00c5689981f3f (not modified). Changes, and only these:
#   (1) the frozen code folder is put on sys.path (read-only imports of common, model_layer, rsa_core, epochs_v3);
#   (2) --subject selects the participant (default: config example_participant, E9);
#   (3) --out-dir sets the output folder (under $F/panels/Fig1; never real/results).
# Validation (K1): run with --subject E9 must reproduce real/results/C2C6_example_E9.npz exactly (validate_copy.py).
"""C2 / C6 example participant arrays (spec §4.4). Arrays only; figures come later.

Pre-specified participant: config example_participant (E9; chosen on data completeness).
Pre-specified segment: run1, playback 0, story time from 1 s before the first target to 1 s after the
fifth target (targets 1-5 marked). Channels: per sensor type, the channel with the largest ratio of the
target-locked grand-average RMS (all 64 words, all playbacks, uncorrected) in 50-200 ms to that in
-200-0 ms; MEG restricted to the Neuromag Left/Right-temporal selections (a non-RSA criterion).
Saves: speech waveform (48 kHz) and MEG/EEG channel traces of the segment, target marks, word-locked
responses of all 64 words (condition means) for the selected channels, the participant's sensor RDM
(grad, crossnobis, primary version, all windows and the H1-window mean), HG-ROI RDM, the group RDM
(mean over the MEG-sensor cohort of rank-transformed RDMs) and the model RDMs.
"""
import json
import sys
from pathlib import Path

import numpy as np

FROZEN_CODE = Path((__import__("os").environ["RSA_MEEG_ROOT"] + "/revision_20261204_v3/real/code"))  # (1)
sys.path.insert(0, str(FROZEN_CODE))
from common import Provenance, load_config, save_npz, set_single_thread_env, window_indices_inside, windows  # noqa: E402
import model_layer as ml  # noqa: E402
import rsa_core as rc  # noqa: E402
import epochs_v3 as ev  # noqa: E402


def main():
    set_single_thread_env()
    import argparse
    import mne
    from scipy.io import wavfile
    ap = argparse.ArgumentParser()
    ap.add_argument('--sensor-tag', default='')
    ap.add_argument('--source-tag', default='')
    ap.add_argument('--subject', default=None)  # (2)
    ap.add_argument('--out-dir', required=True)  # (3)
    a = ap.parse_args()
    cfg = load_config()
    S = a.subject or cfg['example_participant']['id']  # (2)
    R = Path(cfg['root'])
    base = R / 'derivatives' / S / 'sensors_approved_v1'
    ecfg = json.loads((base / 'effective_config.json').read_text())
    run = ecfg['runs'][0]
    al = [x for x in run['audio_alignment'] if x['repeat_index'] == 0][0]
    raw = mne.io.read_raw_fif(base / f"{run['id']}_preprocessed_raw.fif", preload=True, verbose=False)
    raw.add_proj(mne.read_proj(ecfg['ssp_projector_path'], verbose=False), verbose=False)
    raw.apply_proj(verbose=False)
    tgt, _ = ev.story_words(cfg)
    E = np.load(Path(cfg['real']) / 'cache' / f'{S}_epochs.npz', allow_pickle=True)
    prov = Provenance(__file__, inputs=[base / f"{run['id']}_preprocessed_raw.fif", Path(cfg['real']) / 'cache' / f'{S}_epochs.npz'])
    t = E['times']
    sel_t = (t >= 0.05) & (t <= 0.2)
    pre_t = t < 0
    temporal = set(mne.read_vectorview_selection(['Left-temporal', 'Right-temporal'], info=raw.info))
    chans, resp = {}, {}
    for typ in ('grad', 'mag', 'eeg'):
        X = E[f'X_{typ}_unc']
        mask = E['mask_meg'] if typ != 'eeg' else E['mask_eeg']
        Mn = rc.condition_means(X, mask)  # (64, ch, T)
        ga = Mn.mean(0)
        ratio = np.sqrt(np.mean(ga[:, sel_t] ** 2, 1)) / np.sqrt(np.mean(ga[:, pre_t] ** 2, 1))
        names = [str(c) for c in E[f'ch_{typ}']]
        if typ != 'eeg':  # MEG: temporal-lobe channels only (Neuromag selections)
            ratio = np.where([c in temporal for c in names], ratio, -np.inf)
        k = int(np.argmax(ratio))
        resp[f'channel_selection_ratio_{typ}'] = np.array(ratio[k])
        chans[typ] = str(E[f'ch_{typ}'][k])
        resp[f'word_locked_{typ}_unc'] = Mn[:, k]
        v = 'olc' if f'X_{typ}_olc' in E.files else 'unc'
        resp[f'word_locked_{typ}_{v}'] = rc.condition_means(E[f'X_{typ}_{v}'], mask)[:, k]
    ev_s = ev.to_200hz(al, tgt) - raw.first_samp
    a0, a1 = int(ev_s[0] - 200), int(ev_s[4] + 200)
    seg = {f'trace_{typ}': raw.get_data(picks=[chans[typ]], start=a0, stop=a1)[0] for typ in chans}
    fs, wav = wavfile.read(R / cfg['paths']['wav'], mmap=True)
    w0, w1 = int(round((tgt[0] - 1.0) * fs)), int(round((tgt[4] + 1.0) * fs))
    speech = np.asarray(wav[w0:w1], dtype=np.float32).mean(1)
    res = {}
    sub = np.load(Path(cfg['real']) / 'results' / 'subjects' / f'{S}_sensor{a.sensor_tag}.npz', allow_pickle=True)
    wins = windows(cfg)
    h_first = ml.hypotheses(cfg)[0][0]  # first confirmatory hypothesis (v3 plan: H1)
    h1 = window_indices_inside(wins, *ml.h_window(cfg, h_first))
    key = 'olc__grad__rdm_crossnobis' if 'olc__grad__rdm_crossnobis' in sub.files else 'unc__grad__rdm_crossnobis'
    res['sensor_rdm_grad_crossnobis'] = sub[key]
    res[f'sensor_rdm_grad_crossnobis_{h_first}mean'] = sub[key][h1].mean(0)
    src = Path(cfg['real']) / 'results' / 'subjects' / f'{S}_megsource{a.source_tag}.npz'
    if src.exists():
        zs = np.load(src, allow_pickle=True)
        k2 = key.replace('grad', 'HG')
        if k2 in zs.files:
            res['hg_roi_rdm_crossnobis'] = zs[k2]
    grp = []
    for s in cfg['cohorts']['meg_sensor']:
        p = Path(cfg['real']) / 'results' / 'subjects' / f'{s}_sensor{a.sensor_tag}.npz'
        if p.exists():
            grp.append(rc.rank_rows(np.load(p, allow_pickle=True)[key]))
    if grp:
        res['group_rank_rdm_grad_crossnobis'] = np.mean(grp, 0)
        res['group_n'] = np.array(len(grp))
    m = np.load(json.loads(ml.frozen_path(cfg).read_text())['models_npz'], allow_pickle=True)
    for n in ml.get(cfg)['display_models']:
        res[f'model_rdm_{n}'] = m[f'rdm_{n}']
    save_npz(Path(a.out_dir) / f'C2C6_example_{S}{a.sensor_tag}.npz',  # (3)
             dict(prov.finish(), channels=chans, run=run['id'], playback=0,
             segment_story_s=[float(tgt[0] - 1.0), float(tgt[4] + 1.0)]),
             speech_48k=speech, speech_fs=np.array(fs), segment_start_sample_200hz=np.array(a0), target_marks_200hz=ev_s[:5] - a0,
             target_words=np.array([str(w) for w in m['words'][:5]]), times=t, **seg, **resp, **res)
    print('example participant', S, chans)


if __name__ == '__main__':
    main()
