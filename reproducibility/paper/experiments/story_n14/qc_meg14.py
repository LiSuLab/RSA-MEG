#!/usr/bin/env python3
"""qc_meg14.py -- QC of the E6/E7 MEG extension (EXEC-PIPE, 2026-12-09). Read-only on the frozen trees; writes
$V/real_meg14/qc/QC_<part>.json.
Part A (after re-extraction), per listener as for the other 12:
  * re-extraction vs the 2026-12-04 v3 caches of E6/E7 (same frozen epochs_v3.py): every array equal?
  * retained MEG playbacks per word (mask_meg: grad 4e-10 and mag 4e-12 peak-to-peak on -0.5..0.6 s, DV-C1), and the
    64-word inclusion check of the frozen code: every word >= 2 retained playbacks (crossnobis, rsa_core) and >= 4
    (split-half, rsa_core.split_halves_per_word); the same numbers for all 14 MEG listeners;
  * Maxwell summary from each cleaned run's proc_history (SSS orders, origin, nfree, tSSS buffer and correlation
    limit, fine-calibration / cross-talk, bad channels, filter band, sampling rate), for all 14.
Part B (after the group runs): reproduction of every number that must not move (EEG and source parts), and the
frozen-tree md5 re-check of every clone source in MANIFEST_tree.json.
Usage: venv/bin/python -I -B qc_meg14.py A|B
"""
import sys
sys.dont_write_bytecode = True
import datetime, hashlib, json  # noqa: E401,E402
from pathlib import Path  # noqa: E402
import numpy as np  # noqa: E402

R = Path(__import__("os").environ["RSA_MEEG_ROOT"])
V = R / 'revision_20261204_v3'
OLD, NEW = V / 'real', V / 'real_meg14'
ADD = ['E6', 'E7']


def md5(p, chunk=1 << 22):
    h = hashlib.md5()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(chunk), b''):
            h.update(b)
    return h.hexdigest()


def maxwell_summary(s):
    import mne
    ecfg = json.loads((R / 'derivatives' / s / 'sensors_approved_v1' / 'effective_config.json').read_text())
    out = {}
    for r in ecfg['runs']:
        p = R / 'derivatives' / s / 'sensors_approved_v1' / f"{r['id']}_preprocessed_raw.fif"
        if not p.exists():
            continue
        info = mne.io.read_info(p, verbose=False)
        ph = info.get('proc_history') or []
        mi = ph[0]['max_info'] if ph else {}
        si, st = mi.get('sss_info', {}), mi.get('max_st', {})
        out[r['id']] = dict(
            sss_applied=bool(si), int_order=si.get('in_order'), ext_order=si.get('out_order'),
            origin_m=[round(float(x), 4) for x in si.get('origin', [])], frame=si.get('frame'), nfree=si.get('nfree'),
            tsss_buffer_s=st.get('buflen'), tsss_corr_limit=st.get('subspcorr'),
            fine_calibration=bool(mi.get('sss_cal')), cross_talk=bool(mi.get('sss_ctc')),
            bads=list(info['bads']), highpass_hz=info['highpass'], lowpass_hz=info['lowpass'], sfreq_hz=info['sfreq'],
            n_grad=len(mne.pick_types(info, meg='grad')), n_mag=len(mne.pick_types(info, meg='mag')))
    return out


def part_a():
    cfg = json.loads((NEW / 'config_real_meg14.json').read_text())
    c0 = json.loads((OLD / 'results' / 'C0_inventory.json').read_text())['members']
    res = dict(part='A', utc=datetime.datetime.now(datetime.timezone.utc).isoformat(), script=str(Path(__file__).resolve()),
               script_md5=md5(Path(__file__).resolve()), listeners={})
    for s in cfg['cohorts']['meg_sensor']:
        p = NEW / 'cache' / f'{s}_epochs.npz'
        z = np.load(p, allow_pickle=True)
        m = z['mask_meg']
        n = m.sum(1)
        rec = dict(cache=str(p), cache_md5=md5(p), n_playbacks=int(m.shape[1]),
                   meg_playbacks_per_word=dict(min=int(n.min()), median=float(np.median(n)), max=int(n.max()),
                                               per_word=n.tolist()),
                   meg_epochs_retained=int(m.sum()), meg_epochs_total=int(m.size),
                   inclusion_64_words=dict(rule='every one of the 64 words has >= 2 retained MEG playbacks (crossnobis, '
                                                'rsa_core) and >= 4 (split-half, rsa_core.split_halves_per_word)',
                                           n_words=int(m.shape[0]), min_retained=int(n.min()),
                                           passes_crossnobis=bool(m.shape[0] == 64 and n.min() >= 2),
                                           passes_split_half=bool(m.shape[0] == 64 and n.min() >= 4)),
                   maxwell=maxwell_summary(s))
        c0w = ((c0.get(s) or {}).get('v3_single_playback') or {}).get('reps_per_word_meg', {}).get('per_word')
        rec['equals_C0_reps_per_word_meg'] = (c0w == n.tolist()) if c0w is not None else None
        if s in ADD:
            o = np.load(OLD / 'cache' / f'{s}_epochs.npz', allow_pickle=True)
            keys = sorted(k for k in z.files if k != 'provenance_json')
            diff = [k for k in keys if k not in o.files or not np.array_equal(z[k], o[k])]
            rec['reextraction_vs_20261204_cache'] = dict(old=str(OLD / 'cache' / f'{s}_epochs.npz'),
                                                         old_md5=md5(OLD / 'cache' / f'{s}_epochs.npz'),
                                                         n_arrays=len(keys), arrays_differing=diff)
        res['listeners'][s] = rec
    res['summary'] = {s: dict(min=r['meg_playbacks_per_word']['min'], median=r['meg_playbacks_per_word']['median'],
                              retained=f"{r['meg_epochs_retained']}/{r['meg_epochs_total']}",
                              inclusion=r['inclusion_64_words']['passes_split_half'],
                              nfree=sorted({v['nfree'] for v in r['maxwell'].values()}),
                              tsss_buffer_s=sorted({v['tsss_buffer_s'] for v in r['maxwell'].values()}, key=str),
                              reextraction_equal=(not r['reextraction_vs_20261204_cache']['arrays_differing'])
                              if 'reextraction_vs_20261204_cache' in r else None)
                      for s, r in res['listeners'].items()}
    return res


def eq_json(a, b, path='', skip=('provenance',), out=None, tol=0.0):
    """Paths where two JSON trees differ (numbers exactly, unless tol)."""
    out = [] if out is None else out
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k in skip:
                continue
            if k not in a or k not in b:
                out.append(f'{path}/{k} (missing on one side)')
            else:
                eq_json(a[k], b[k], f'{path}/{k}', skip, out, tol)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out.append(f'{path} (length {len(a)} vs {len(b)})')
        else:
            for i, (x, y) in enumerate(zip(a, b)):
                eq_json(x, y, f'{path}[{i}]', skip, out, tol)
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
        if not (a == b or (tol and abs(a - b) <= tol)):
            out.append(f'{path} ({a} vs {b})')
    elif a != b:
        out.append(f'{path} ({str(a)[:40]} vs {str(b)[:40]})')
    return out


def arr_eq(x, y):
    """Array equality; NaN == NaN for float / complex arrays only (string and object arrays compare as is)."""
    x, y = np.asarray(x), np.asarray(y)
    nan_ok = x.dtype.kind in 'fc' and y.dtype.kind in 'fc'
    return x.shape == y.shape and bool(np.array_equal(x, y, equal_nan=nan_ok))


def part_b():
    res = dict(part='B', utc=datetime.datetime.now(datetime.timezone.utc).isoformat(), script=str(Path(__file__).resolve()),
               script_md5=md5(Path(__file__).resolve()))
    # 1. E6/E7 EEG results unchanged by the MEG extension (per-listener arrays)
    per = {}
    for s in ADD:
        for kind in ('sensor', 'sensorextras'):
            a = np.load(NEW / 'results' / 'subjects' / f'{s}_{kind}.npz', allow_pickle=True)
            b = np.load(OLD / 'results' / 'subjects' / f'{s}_{kind}.npz', allow_pickle=True)
            ek = sorted(k for k in b.files if k != 'provenance_json')
            per[f'{s}_{kind}'] = dict(n_old_arrays=len(ek), n_new_arrays=len([k for k in a.files if k != 'provenance_json']),
                                      old_arrays_missing=[k for k in ek if k not in a.files],
                                      old_arrays_differing=[k for k in ek if k in a.files and not arr_eq(a[k], b[k])])
    res['E6_E7_old_arrays_reproduced'] = per
    # 2. group sections that must not move (MEG source N = 9, EEG): numbers equal
    g = {}
    for nm in ('group_source.json', 'group_c4.json', 'group_srcregr.json'):
        a = json.loads((NEW / 'results' / 'group' / nm).read_text())
        b = json.loads((OLD / 'results' / 'group' / nm).read_text())
        d = eq_json(a, b)
        g[nm] = dict(n_diff=len(d), first=d[:10])
    res['source_groups_reproduced'] = g
    # 3. Exp C EEG-subset section and E6/E7 EEG subset arrays unchanged
    a = json.loads((NEW / 'q2mod' / 'results' / 'c16' / 'group_c16.json').read_text())
    b = json.loads((OLD / 'q2mod' / 'results' / 'c16' / 'group_c16.json').read_text())
    sec = [k for k in b if 'eeg' in k.lower()]
    res['c16_eeg_sections_reproduced'] = {k: eq_json(a.get(k), b.get(k))[:10] for k in sec}
    # 4. frozen tree unchanged (every clone source)
    man = json.loads((NEW / 'MANIFEST_tree.json').read_text())
    bad = [c['src'] for c in man['clones'] if md5(c['src']) != c['md5']]
    res['frozen_clone_sources_unchanged'] = dict(n=len(man['clones']), changed=bad)
    res['frozen_config_unchanged'] = md5(OLD / 'code' / 'config_real.json') == man['source_config_md5']
    return res


if __name__ == '__main__':
    part = sys.argv[1]
    r = part_a() if part == 'A' else part_b()
    out = NEW / 'qc' / f'QC_{part}.json'
    out.write_text(json.dumps(r, indent=1) + '\n')
    print(json.dumps(r.get('summary') or {k: v for k, v in r.items() if k not in ('utc', 'script')}, indent=1)[:4000])
