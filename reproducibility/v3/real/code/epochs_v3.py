#!/usr/bin/env python3
"""v3 single-playback epochs from the existing cleaned continuous caches (DEVIATIONS DV-C1),
with optional §4.3 overlap correction, and MEG/EEG source projection (DV-C2).

Usage: epochs_v3.py SUBJ [--no-overlap] [--runs run1,run2] [--source] [--eeg-source]

Writes real/cache/<SUBJ>_epochs.npz with, per sensor type (grad, mag, eeg):
  X_<type>_unc, X_<type>_olc   (64, R, ch, T) float32, analysis window -0.2..0.6 s (161 samples)
  mask_meg, mask_eeg           (64, R) bool, peak-to-peak rejection on -0.5..0.6 s (MEG: grad+mag; EEG: eeg)
  rep_run, rep_playback        (R,) run id and playback index of each repetition
and, with --source, real/cache/<SUBJ>_megsrc_{unc,olc}.npy (64, R_src, n_src, T) + _megsrc_meta.npz.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import Provenance, load_config, save_npz, set_single_thread_env, write_json  # noqa: E402
import overlap as ovl  # noqa: E402

TYPES = ('grad', 'mag', 'eeg')


def story_words(cfg):
    """All MFA narrative words (non-silence) with onset (s) and whether they are one of the 64 targets."""
    R = Path(cfg['root'])
    P = cfg['paths']
    lab = (R / P['mfa_word']).read_text().splitlines()
    st = np.loadtxt(R / P['mfa_word_stime'])
    cond = json.loads((R / P['condition_ids']).read_text())
    target_rows = set(int(a) - 1 for a in cond['annotation_lines'])
    excl = set(cfg['overlap']['nontarget_tokens_excluded'])
    rows = [r for r, l in enumerate(lab) if l.strip() not in excl]
    nontarget = np.array([st[r] for r in rows if r not in target_rows])
    return np.asarray(cond['onsets_s'], float), nontarget


def to_200hz(align, onset_s, sf_orig=1000.0, sf=200.0):
    s = align['trigger_absolute_sample'] + np.round(sf_orig * (align['delay_s'] + (1 + align['drift_s_per_s']) * np.asarray(onset_s)))
    return np.rint(s * sf / sf_orig).astype(np.int64)


def inverse_kernel(inv_path, nave, lambda2, method='MNE', pick_ori='normal'):
    import mne
    from mne.minimum_norm import prepare_inverse_operator, read_inverse_operator
    from mne.minimum_norm.inverse import _assemble_kernel
    inv = read_inverse_operator(inv_path, verbose=False)
    invp = prepare_inverse_operator(inv, nave=nave, lambda2=lambda2, method=method, verbose=False)
    K, noise_norm, vertno, _ = _assemble_kernel(invp, None, method, pick_ori, use_cps=True)
    assert noise_norm is None
    return K, list(invp['eigen_fields']['col_names']), vertno, inv


def main():
    set_single_thread_env()
    import mne
    ap = argparse.ArgumentParser()
    ap.add_argument('subj')
    ap.add_argument('--no-overlap', action='store_true')
    ap.add_argument('--runs', default=None)
    ap.add_argument('--source', action='store_true', help='project MEG epochs with the per-run v2 operators')
    ap.add_argument('--eeg-source', action='store_true', help='project EEG epochs with the v2 EEG operators')
    ap.add_argument('--tag', default='')
    a = ap.parse_args()
    cfg = load_config()
    E = cfg['epochs']
    O = cfg['overlap']
    sf = E['sfreq']
    R = Path(cfg['root'])
    base = R / 'derivatives' / a.subj / 'sensors_approved_v1'
    ecfg_path = base / 'effective_config.json'
    ecfg = json.loads(ecfg_path.read_text())
    assert ecfg.get('ocular_protocol_approved') and ecfg.get('ssp_projector_path')
    ssp_path = Path(ecfg['ssp_projector_path'])
    runs = [r for r in ecfg['runs'] if (base / f"{r['id']}_preprocessed_raw.fif").exists()]
    if a.runs:
        keep = a.runs.split(',')
        runs = [r for r in runs if r['id'] in keep]
    prov = Provenance(__file__, inputs=[ecfg_path, ssp_path] + [base / f"{r['id']}_preprocessed_raw.fif" for r in runs])
    tgt_on, nt_on = story_words(cfg)
    i_ext0 = int(round(E['extract_tmin'] * sf))
    i_ext1 = int(round(E['extract_tmax'] * sf))
    i_an0 = int(round(E['analysis_tmin'] * sf)) - i_ext0
    n_an = int(round((E['analysis_tmax'] - E['analysis_tmin']) * sf)) + 1
    i_rj0 = int(round(E['reject_tmin'] * sf)) - i_ext0
    i_rj1 = int(round(E['reject_tmax'] * sf)) - i_ext0 + 1
    lag0 = int(round(O['lags_s'][0] * sf))
    nlag = int(round((O['lags_s'][1] - O['lags_s'][0]) * sf)) + 1
    excl = (int(round(O['target_exclusion_s'][0] * sf)), int(round(O['target_exclusion_s'][1] * sf)))
    t0 = time.time()
    timing = {}
    run_data = []
    ch_names = None
    projs = mne.read_proj(ssp_path, verbose=False)
    for r in runs:
        tr = time.time()
        raw = mne.io.read_raw_fif(base / f"{r['id']}_preprocessed_raw.fif", preload=True, verbose=False)
        assert raw.info['sfreq'] == sf
        raw.add_proj(projs, verbose=False)
        raw.apply_proj(verbose=False)
        picks = {t: mne.pick_types(raw.info, meg=t if t != 'eeg' else False, eeg=(t == 'eeg'), exclude='bads') for t in TYPES}
        names = {t: [raw.ch_names[i] for i in picks[t]] for t in TYPES}
        if ch_names is None:
            ch_names = names
        assert names == ch_names, 'channel set differs across runs'
        Y = {t: raw.get_data(picks=picks[t]) for t in TYPES}
        fs0 = raw.first_samp
        reps = [al for al in r['audio_alignment'] if al['repeat_index'] in r['included_repeat_indices']]
        ev_t = [to_200hz(al, tgt_on) - fs0 for al in reps]
        ev_n = np.concatenate([to_200hz(al, nt_on) - fs0 for al in reps])
        spans = [(int(min(e.min(), n.min()) - O['segment_pad_s'] * sf), int(max(e.max(), n.max()) + O['segment_pad_s'] * sf))
                 for e, n in zip(ev_t, [to_200hz(al, nt_on) - fs0 for al in reps])]
        meg_names = [raw.ch_names[i] for i in mne.pick_types(raw.info, meg=True, eeg=False, exclude='bads')]
        run_data.append(dict(id=r['id'], Y=Y, ev_t=ev_t, ev_n=ev_n, spans=spans, playbacks=[al['repeat_index'] for al in reps],
                             n_times=raw.n_times, dev_head_t=raw.info['dev_head_t']['trans'].copy(), info=raw.info.copy(),
                             meg_names=meg_names))
        del raw
        timing[f"load_{r['id']}_s"] = time.time() - tr
    # ---- overlap correction ----------------------------------------------------------------------
    olc = not a.no_overlap
    lam_info = {}
    if olc:
        tl = time.time()
        for t in TYPES:
            stats = []
            for rd in run_data:
                X = ovl.lag_design(rd['n_times'], rd['ev_n'], lag0, nlag)
                art = ovl.artifact_blocks(rd['Y'][t], int(O['artifact_block_s'] * sf), O['artifact_p2p'][t])
                m = ovl.fit_mask(rd['n_times'], rd['spans'], np.concatenate(rd['ev_t']), excl, art)
                rs = ovl.RunStats(X, rd['Y'][t], m, O['cv_folds'])
                rs.X = X
                rs.artifact_fraction = float(art.mean())
                rs.n_fit = int(m.sum())
                stats.append(rs)
            best_a, lam, scores = ovl.choose_lambda(stats, O['alpha_grid'])
            lam_info[t] = dict(alpha=best_a, lambda_abs=lam, cv_scores=scores,
                               artifact_fraction={rd['id']: s.artifact_fraction for rd, s in zip(run_data, stats)},
                               n_fit_samples={rd['id']: s.n_fit for rd, s in zip(run_data, stats)}, trf={})
            for rd, rs in zip(run_data, stats):
                B = rs.fit(lam)  # (nlag, ch)
                pred = np.asarray(rs.X @ B).T  # (ch, n_times)
                rd.setdefault('Yc', {})[t] = rd['Y'][t] - pred
                lam_info[t]['trf'][rd['id']] = B.mean(1).tolist()  # channel-mean TRF for QC
                lam_info[t].setdefault('pred_rms_ratio', {})[rd['id']] = float(np.sqrt(np.mean(pred ** 2)) / np.sqrt(np.mean(rd['Y'][t] ** 2)))
        timing['overlap_fit_s'] = time.time() - tl
    # ---- epochs ------------------------------------------------------------------------------------
    nrep = sum(len(rd['ev_t']) for rd in run_data)
    out = {}
    mask = {'meg': np.zeros((64, nrep), bool), 'eeg': np.zeros((64, nrep), bool), 'meg_v2win': np.zeros((64, nrep), bool)}
    i_v2_1 = int(round(0.5 * sf)) - i_ext0 + 1  # QC only: v2 rejection window -0.5..0.5 s
    rep_run, rep_pb = [], []
    versions = ['unc'] + (['olc'] if olc else [])
    for v in versions:
        for t in TYPES:
            out[f'X_{t}_{v}'] = np.zeros((64, nrep, len(ch_names[t]), n_an), np.float32)
    k = 0
    for rd in run_data:
        for pb, ev in zip(rd['playbacks'], rd['ev_t']):
            rep_run.append(rd['id'])
            rep_pb.append(pb)
            idx = ev[:, None] + np.arange(i_ext0, i_ext1 + 1)[None, :]  # (64, n_ext)
            inside = (idx[:, 0] >= 0) & (idx[:, -1] < rd['n_times'])
            idx = np.clip(idx, 0, rd['n_times'] - 1)
            ep = {t: rd['Y'][t][:, idx].transpose(1, 0, 2) for t in TYPES}  # (64, ch, n_ext)
            p2p = {t: (ep[t][:, :, i_rj0:i_rj1].max(2) - ep[t][:, :, i_rj0:i_rj1].min(2)).max(1) for t in TYPES}
            mask['meg'][:, k] = inside & (p2p['grad'] <= E['reject_meg']['grad']) & (p2p['mag'] <= E['reject_meg']['mag'])
            mask['eeg'][:, k] = inside & (p2p['eeg'] <= E['reject_eeg']['eeg'])
            p2p_v2 = {t: (ep[t][:, :, i_rj0:i_v2_1].max(2) - ep[t][:, :, i_rj0:i_v2_1].min(2)).max(1) for t in ('grad', 'mag')}
            mask['meg_v2win'][:, k] = inside & (p2p_v2['grad'] <= E['reject_meg']['grad']) & (p2p_v2['mag'] <= E['reject_meg']['mag'])
            for v in versions:
                src = rd['Y'] if v == 'unc' else rd['Yc']
                for t in TYPES:
                    e = src[t][:, idx].transpose(1, 0, 2)[:, :, i_an0:i_an0 + n_an]
                    mm = mask['meg' if t != 'eeg' else 'eeg'][:, k]
                    out[f'X_{t}_{v}'][:, k] = np.where(mm[:, None, None], e, 0.0).astype(np.float32)
            k += 1
    times = (np.arange(n_an) + int(round(E['analysis_tmin'] * sf))) / sf
    cache = Path(cfg['real']) / 'cache'
    cache.mkdir(parents=True, exist_ok=True)
    meta = dict(subject=a.subj, runs=[rd['id'] for rd in run_data], n_repetitions=nrep,
                repetitions_per_word_meg=mask['meg'].sum(1).tolist(), repetitions_per_word_eeg=mask['eeg'].sum(1).tolist(),
                overlap=lam_info, timing_s=timing, versions=versions,
                n_nontarget_words_per_playback=int(len(nt_on)), lag_samples=[lag0, lag0 + nlag - 1])
    prov_d = prov.finish()
    prov_d['meta'] = meta
    save_npz(cache / f'{a.subj}_epochs{a.tag}.npz', prov_d, mask_meg=mask['meg'], mask_eeg=mask['eeg'], mask_meg_v2window_qc=mask['meg_v2win'],
             rep_run=np.array(rep_run), rep_playback=np.array(rep_pb), times=times,
             ch_grad=np.array(ch_names['grad']), ch_mag=np.array(ch_names['mag']), ch_eeg=np.array(ch_names['eeg']),
             dev_head_t=np.stack([rd['dev_head_t'] for rd in run_data]), **out)
    timing['epochs_total_s'] = time.time() - t0
    # ---- MEG source projection (DV-C2) ---------------------------------------------------------------
    if a.source:
        ts = time.time()
        opbase = R / 'derivatives' / a.subj / 'modality_meg_source_v1' / 'operators_nominal_output_v1'
        src_runs = [rd for rd in run_data if (opbase / f"{rd['id']}_meg_operators_v1").exists()]
        sel = [k for k, rr in enumerate(rep_run) if rr in {rd['id'] for rd in src_runs}]
        vert_ref = None
        kern = {}
        for rd in src_runs:
            man = json.loads((opbase / f"{rd['id']}_meg_operators_v1" / 'operators_manifest.json').read_text())
            K, chn, vertno, _ = inverse_kernel(man['runs'][0]['inv'], cfg['source']['nave'], cfg['source']['lambda2'])
            if vert_ref is None:
                vert_ref = vertno
            assert all(np.array_equal(a_, b_) for a_, b_ in zip(vertno, vert_ref)), 'vertex sets differ across runs'
            kern[rd['id']] = (K.astype(np.float32), chn)
            prov.add_inputs([man['runs'][0]['inv']])
        n_src = sum(len(v) for v in vert_ref)
        for v in versions:
            S = np.zeros((64, len(sel), n_src, n_an), np.float32)
            for j, k in enumerate(sel):
                K, chn = kern[rep_run[k]]
                megX = np.concatenate([out[f'X_grad_{v}'][:, k], out[f'X_mag_{v}'][:, k]], axis=1)
                megn = list(ch_names['grad']) + list(ch_names['mag'])
                order = [megn.index(c) for c in chn]
                S[:, j] = np.einsum('sc,nct->nst', K, megX[:, order, :], optimize=True)
            np.save(cache / f'{a.subj}_megsrc_{v}{a.tag}.npy', S)
        np.savez(cache / f'{a.subj}_megsrc_meta{a.tag}.npz', rep_index=np.array(sel), rep_run=np.array([rep_run[k] for k in sel]),
                 mask=mask['meg'][:, sel], vert_lh=vert_ref[0], vert_rh=vert_ref[1],
                 source_ids=np.array([f'lh:{int(x)}' for x in vert_ref[0]] + [f'rh:{int(x)}' for x in vert_ref[1]]),
                 provenance_json=np.array(json.dumps(prov.finish(), default=str)))
        timing['meg_source_s'] = time.time() - ts
    if a.eeg_source:
        ts = time.time()
        opd = R / cfg['paths']['v2_operators'] / a.subj
        for arm in ('shrunk', 'isotropic'):
            K, chn, vertno, _ = inverse_kernel(opd / f'{a.subj}_eeg_{arm}-inv.fif', cfg['source']['nave'], cfg['source']['lambda2'])
            order = [list(ch_names['eeg']).index(c) for c in chn]
            for v in versions:
                S = np.einsum('sc,nrct->nrst', K.astype(np.float32), out[f'X_eeg_{v}'][:, :, order, :], optimize=True)
                np.save(cache / f'{a.subj}_eegsrc_{arm}_{v}{a.tag}.npy', S.astype(np.float32))
            np.savez(cache / f'{a.subj}_eegsrc_{arm}_meta{a.tag}.npz', vert_lh=vertno[0], vert_rh=vertno[1],
                     source_ids=np.array([f'lh:{int(x)}' for x in vertno[0]] + [f'rh:{int(x)}' for x in vertno[1]]))
        timing['eeg_source_s'] = time.time() - ts
    write_json(cache / f'{a.subj}_epochs{a.tag}_meta.json', dict(meta=meta, timing_s=timing))
    print(json.dumps(dict(subject=a.subj, n_rep=nrep, reps_meg_min=int(mask['meg'].sum(1).min()),
                          reps_meg_mean=float(mask['meg'].sum(1).mean()), reps_eeg_mean=float(mask['eeg'].sum(1).mean()),
                          timing=timing, lambda_alpha={t: lam_info[t]['alpha'] for t in lam_info}), indent=1))


if __name__ == '__main__':
    main()
