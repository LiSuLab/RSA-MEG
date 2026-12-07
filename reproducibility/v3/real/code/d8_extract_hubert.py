#!/usr/bin/env python3
"""PI decision D8, model C (DEVIATIONS DV-C12 / DV-C12a): English HuBERT-base layer features for the 64 targets.
Port of M-COMP's mcomp_extract_nets.py, SSL part (M-COMP report section 2, E2), with facebook/hubert-base-ls960
@ dba3bb02fda4248b6e082697eee756de8fe8aa8a (downloaded by the coordinator with the PI's approval) instead of the
Mandarin stand-in. Model-only: no neural data.

Usage (trans-py312 via real/code/launch_trans.sh):  d8_extract_hubert.py [--threads 1]
Per target: stimulus audio onset-8 s .. onset+4 s, 48 kHz -> 16 kHz (resample_poly 1/3), segment normalised
(x - mean) / (std + 1e-7); all 13 hidden states (0 = transformer input after the CNN feature projection and
positional convolution, 12 = last layer); mean over the frames whose start time (a + k*320)/16000 lies in
[onset, onset + 200 ms). Files verified (bytes, sha256 vs SHA256SUMS.txt and the LFS pointer oid) before loading;
every torch.load call must use weights_only=True (guarded).
Writes real/models/d8/C_hubert_features.npz + .json.
"""
import argparse
import hashlib
import json
import os
import time
from pathlib import Path

for k in ('HF_HUB_OFFLINE', 'TRANSFORMERS_OFFLINE'):
    if os.environ.get(k) != '1':
        raise SystemExit(f'{k} must be 1 (launch through launch_trans.sh)')
R = Path('/Users/mickey/Documents/Codex/rsa-soto-2026-10-03')
V = R / 'revision_20261204_v3'
if not os.environ.get('HF_HOME', '').startswith(str(V / 'real/models/hf_tmp')):
    raise SystemExit('HF_HOME must point to real/models/hf_tmp')

import numpy as np  # noqa: E402
import torch  # noqa: E402

MDIR = V / 'real/models/hubert_base_ls960_dba3bb02'
REVISION = 'dba3bb02fda4248b6e082697eee756de8fe8aa8a'
EXPECT_BYTES = {'pytorch_model.bin': 377569754, 'config.json': 1385, 'preprocessor_config.json': 213}
OUT = V / 'real/models/d8'
T0 = time.time()
_torch_load = torch.load
LOAD_CALLS = []


def _guarded_load(*a, **k):
    if k.get('weights_only') is not True:
        raise RuntimeError('torch.load called without weights_only=True')
    LOAD_CALLS.append(str(a[0]) if a else str(k.get('f')))
    return _torch_load(*a, **k)


torch.load = _guarded_load


def log(*a):
    print(f'[{time.time() - T0:7.1f}s]', *a, flush=True)


def digest(p, algo):
    h = hashlib.new(algo)
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 24), b''):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--threads', type=int, default=1)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    OUT.mkdir(parents=True, exist_ok=True)
    out_npz = OUT / 'C_hubert_features.npz'
    if out_npz.exists():
        raise SystemExit(f'{out_npz} exists; refusing to overwrite')
    # ---- verify the files ---------------------------------------------------------------------------
    sums = dict(line.split()[::-1] for line in (MDIR / 'SHA256SUMS.txt').read_text().splitlines() if line.strip())
    ptr = dict(line.split(' ', 1) for line in (MDIR / 'pointer_pytorch_model.bin.txt').read_text().splitlines() if line.strip())
    files = {}
    for n, b in EXPECT_BYTES.items():
        p = MDIR / n
        sha = digest(p, 'sha256')
        files[n] = dict(bytes=p.stat().st_size, sha256=sha, md5=digest(p, 'md5'))
        if files[n]['bytes'] != b:
            raise SystemExit(f'{n}: {files[n]["bytes"]} bytes, expected {b}')
        if sums.get(n) != sha:
            raise SystemExit(f'{n}: sha256 differs from SHA256SUMS.txt')
    if ptr.get('oid') != 'sha256:' + files['pytorch_model.bin']['sha256'] or int(ptr.get('size', -1)) != EXPECT_BYTES['pytorch_model.bin']:
        raise SystemExit('pytorch_model.bin does not match the LFS pointer (oid/size)')
    log('files verified', {n: (d['bytes'], d['sha256'][:12]) for n, d in files.items()})
    # ---- audio --------------------------------------------------------------------------------------
    from scipy.io import wavfile
    from scipy.signal import resample_poly
    import transformers
    from transformers import HubertModel
    toks = json.loads((V / 'real/models/token_table.json').read_text())
    wav_path = R / 'data/stimuli/audio/stimulus.wav'
    fs, wav = wavfile.read(wav_path, mmap=True)
    if fs != 48000:
        raise SystemExit(f'stimulus.wav at {fs} Hz; the 1/3 resampling assumes 48 kHz')
    x = np.asarray(wav, np.float64)
    x = x.mean(1) if x.ndim == 2 else x
    x16 = resample_poly(x, 1, 3).astype(np.float32)
    model, linfo = HubertModel.from_pretrained(str(MDIR), local_files_only=True, output_loading_info=True)
    model.eval()
    linfo = {k: sorted(map(str, v)) for k, v in linfo.items() if isinstance(v, (list, set, tuple))}
    if linfo.get('missing_keys'):
        raise SystemExit(f'missing weights: {linfo["missing_keys"][:5]}')
    if not LOAD_CALLS:
        raise SystemExit('weights were not read through torch.load(weights_only=True)')
    n_par = sum(p.numel() for p in model.parameters())
    log('HuBERT loaded', n_par, 'params; torch.load calls (all weights_only=True):', len(LOAD_CALLS))
    feats, nframes = None, []
    for i, t in enumerate(toks):
        on = t['onset_s']
        a0 = int(round(max(0.0, on - 8.0) * 16000))
        b0 = int(round(min(len(x16) / 16000, on + 4.0) * 16000))
        seg = x16[a0:b0]
        seg = (seg - seg.mean()) / (seg.std() + 1e-7)
        with torch.inference_mode():
            o = model(torch.from_numpy(seg)[None], output_hidden_states=True)
        hs = torch.stack(o.hidden_states, 0)[:, 0].numpy()  # (13, frames, 768)
        tfr = (a0 + np.arange(hs.shape[1]) * 320) / 16000.0
        m = (tfr >= on) & (tfr < on + 0.2)
        if not m.any():
            raise SystemExit(f'target {i}: no frame in [onset, onset + 200 ms)')
        if feats is None:
            feats = np.zeros((hs.shape[0], len(toks), hs.shape[2]), np.float32)
        feats[:, i] = hs[:, m].mean(1)
        nframes.append(int(m.sum()))
        if i % 16 == 0:
            log('target', i, int(m.sum()), 'frames')
    if feats.shape[0] != 13 or not np.all(np.isfinite(feats)):
        raise SystemExit(f'unexpected features {feats.shape}')
    np.savez_compressed(out_npz, layers=feats, n_frames=np.array(nframes))
    meta = dict(model='facebook/hubert-base-ls960', revision=REVISION, dir=str(MDIR), files=files,
                lfs_pointer=ptr, torch_load_weights_only=True, torch_load_calls=LOAD_CALLS,
                loading_info={k: (len(v), v[:20]) for k, v in linfo.items()}, n_params=int(n_par),
                layers=int(feats.shape[0]), dim=int(feats.shape[2]),
                layer_convention='hidden_states[0] = transformer input (CNN features -> projection + positional conv); [L] = output of transformer layer L',
                audio=dict(path=str(wav_path), md5=digest(wav_path, 'md5'), fs=int(fs), resample='scipy.signal.resample_poly(x, 1, 3) -> 16 kHz'),
                segment='onset-8 s .. onset+4 s (clipped to the file), (x - mean) / (std + 1e-7)',
                window='mean over frames whose start (a + k*320)/16000 lies in [onset, onset + 200 ms)',
                frames_per_target=dict(min=int(min(nframes)), max=int(max(nframes))),
                device='cpu', dtype='float32', torch_threads=a.threads, torch=torch.__version__,
                transformers=transformers.__version__, seconds=time.time() - T0,
                script=str(Path(__file__).resolve()), script_md5=digest(__file__, 'md5'), neural_data_read=False,
                output=str(out_npz), output_md5=digest(out_npz, 'md5'))
    (OUT / 'C_hubert_features.json').write_text(json.dumps(meta, indent=1))
    os.chmod(out_npz, 0o444)
    log('done')


if __name__ == '__main__':
    main()
