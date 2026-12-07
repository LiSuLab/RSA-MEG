#!/usr/bin/env python3
"""PI decision D8, model D (DEVIATIONS DV-C12 / DV-C12a): contextual LLM states for the 64 target tokens.
Port of M-COMP's mcomp_extract_nets.py, LLM part (M-COMP report section 2, E1). Model-only: no neural data.

Usage (trans-py312 via real/code/launch_trans.sh):  d8_extract_llm.py q14|g12 [--threads 1]
  q14 = Qwen2.5-14B (base), g12 = Gemma-4-12B (text input only); layer 31 of 48 for both.
Text: the 1,396 MFA speech words (no punctuated transcript exists), lower-case, joined by single spaces.
One causal forward pass on CPU (fp32: bf16 matmul on this CPU is ~400x slower, DV-C12a).
Per target: hidden_states[31] (index 0 = embeddings, index L = output of decoder layer L; asserted with a
forward hook on layers[30]) at the target's last sub-token, at the last sub-token of the previous and of the
next narrative word; surprisal = sum over the target's sub-tokens of -log2 p.
Writes real/models/d8/D_<tag>_features.npz + .json (model files: sizes, sha256; tokens; timings).
"""
import argparse
import hashlib
import json
import os
import sys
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

BASE = Path('/Users/Codes/Machine_Intelligence/Syntax oscillation/models')
MODELS = {
    'q14': dict(path=BASE / 'Qwen/Qwen2.5-14B', cls='AutoModelForCausalLM', bos=False, n_layers=48, hidden=5120,
                label='Qwen2.5-14B (base)'),
    'g12': dict(path=BASE / 'gemma/gemma-4-12B', cls='Gemma4UnifiedForConditionalGeneration', bos=True, n_layers=48,
                hidden=3840, label='Gemma-4-12B (gemma4_unified; text input only)'),
}
LAYER = 31
SIL = {'<sp>', 'sp', 'sil', ''}
OUT = V / 'real/models/d8'
T0 = time.time()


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
    ap.add_argument('tag', choices=sorted(MODELS))
    ap.add_argument('--threads', type=int, default=1)
    a = ap.parse_args()
    spec = MODELS[a.tag]
    torch.set_num_threads(a.threads)
    OUT.mkdir(parents=True, exist_ok=True)
    out_npz = OUT / f'D_{a.tag}_features.npz'
    if out_npz.exists():
        raise SystemExit(f'{out_npz} exists; refusing to overwrite')
    mdir = spec['path']
    files = sorted(p for p in mdir.iterdir() if p.is_file() and not p.name.startswith('.'))
    t = time.time()
    fileinfo = {p.name: dict(bytes=p.stat().st_size, sha256=digest(p, 'sha256'), mtime=p.stat().st_mtime) for p in files}
    log('hashed model files', len(files), f'{time.time() - t:.0f}s')

    toks = json.loads((V / 'real/models/token_table.json').read_text())
    w_lab = (R / 'data/stimuli/audio/mfa_word.txt').read_text().splitlines()
    speech_rows = [r for r, lab in enumerate(w_lab) if lab.strip() not in SIL]
    words = [w_lab[r].strip() for r in speech_rows]
    tgt_k = [speech_rows.index(t['mfa_word_row_0based']) for t in toks]
    assert len(tgt_k) == 64 and min(tgt_k) >= 1 and max(tgt_k) <= len(words) - 2
    text, spans = '', []
    for i, w in enumerate(words):
        if i:
            text += ' '
        s = len(text)
        text += w
        spans.append((s, len(text)))

    from transformers import AutoTokenizer
    import transformers
    tok = AutoTokenizer.from_pretrained(str(mdir), local_files_only=True)
    enc = tok(text, return_offsets_mapping=True, add_special_tokens=False)
    ids_list = list(enc['input_ids'])
    offs = [tuple(o) for o in enc['offset_mapping']]
    shift = 0
    if spec['bos']:
        assert tok.bos_token_id is not None
        ids_list = [tok.bos_token_id] + ids_list
        offs = [(-1, -1)] + offs
        shift = 1
    ids = torch.tensor([ids_list])
    wtok = []
    for (s, e) in spans:
        j = [k for k, (x, y) in enumerate(offs) if x >= 0 and y > s and x < e]
        wtok.append(j)
    assert all(len(j) for j in wtok), 'a word without tokens'
    straddle = sum(1 for k in range(1, len(wtok)) if set(wtok[k]) & set(wtok[k - 1]))
    assert straddle == 0, f'{straddle} tokens straddle two words'
    log(spec['label'], 'tokens', ids.shape[1], 'words', len(words))

    t = time.time()
    if spec['cls'] == 'AutoModelForCausalLM':
        from transformers import AutoModelForCausalLM as Cls
    else:
        Cls = getattr(transformers, spec['cls'])
    model, linfo = Cls.from_pretrained(str(mdir), local_files_only=True, dtype=torch.float32, low_cpu_mem_usage=True,
                                       output_loading_info=True)
    model.eval()
    linfo = {k: sorted(map(str, v)) for k, v in linfo.items() if isinstance(v, (list, set, tuple))}
    bad = [k for k in linfo.get('missing_keys', []) if k.startswith(('model.layers', 'model.embed_tokens', 'model.norm', 'model.language_model'))]
    if bad:
        raise SystemExit(f'text-model weights missing from the checkpoint: {bad[:5]}')
    t_load = time.time() - t
    n_par = sum(p.numel() for p in model.parameters())
    log('loaded', type(model).__name__, f'{n_par / 1e9:.2f}B params', f'{t_load:.0f}s')
    # the decoder layers of the text model
    lm = model.model.language_model if hasattr(model.model, 'language_model') else model.model
    layers = lm.layers
    assert len(layers) == spec['n_layers'], (len(layers), spec['n_layers'])
    captured = {}
    hk = layers[LAYER - 1].register_forward_hook(lambda m, i, o: captured.__setitem__('h', (o[0] if isinstance(o, tuple) else o).detach().clone()))
    t = time.time()
    with torch.inference_mode():
        o = model(input_ids=ids, output_hidden_states=True)
    hk.remove()
    t_fwd = time.time() - t
    log('forward done', f'{t_fwd:.0f}s')
    hs = o.hidden_states
    assert len(hs) == spec['n_layers'] + 1, len(hs)
    H = hs[LAYER][0].float()
    assert H.shape[-1] == spec['hidden']
    hook_maxdiff = float((captured['h'][0].float() - H).abs().max())
    assert hook_maxdiff == 0.0, f'hidden_states[{LAYER}] is not the output of layers[{LAYER - 1}] (max diff {hook_maxdiff})'
    lp = torch.log_softmax(o.logits[0].float(), -1)
    surpr, last_ix, prev_ix, next_ix, ntok, tok_strs = [], [], [], [], [], []
    for k in tgt_k:
        J = wtok[k]
        assert J[0] >= 1
        surpr.append(-sum(float(lp[j - 1, ids[0, j]]) for j in J) / np.log(2))
        last_ix.append(J[-1]); prev_ix.append(wtok[k - 1][-1]); next_ix.append(wtok[k + 1][-1]); ntok.append(len(J))
        tok_strs.append([tok.convert_ids_to_tokens(int(ids[0, j])) for j in J])
    Hn = H.numpy().astype(np.float32)
    feats = dict(state_word=Hn[last_ix], state_prev=Hn[prev_ix], state_next=Hn[next_ix],
                 surprisal_bits=np.array(surpr), n_subtokens=np.array(ntok), target_word_index=np.array(tgt_k),
                 token_index_word=np.array(last_ix), token_index_prev=np.array(prev_ix), token_index_next=np.array(next_ix))
    for k_, v_ in feats.items():
        if v_.dtype.kind == 'f' and not np.all(np.isfinite(v_)):
            raise FloatingPointError(k_)
    # QC against M-COMP's Qwen2.5-7B-Instruct surprisal (model-only; same text and targets)
    qc = {}
    mc = V / 'real/model_panel/M-COMP/out/net_features_llm.npz'
    if mc.exists():
        s7 = np.load(mc)['llm_surprisal_bits']
        from scipy.stats import spearmanr
        qc['spearman_surprisal_vs_mcomp_qwen25_7b'] = float(spearmanr(s7, feats['surprisal_bits'])[0])
    np.savez_compressed(out_npz, **feats)
    meta = dict(model=a.tag, label=spec['label'], path=str(mdir), class_name=type(model).__name__,
                files=fileinfo, n_params=int(n_par), loading_info={k: (len(v), v[:20]) for k, v in linfo.items()}, dtype='float32', bf16_note='bf16 CPU matmul ~0.6 GFLOP/s vs fp32 ~258 GFLOP/s (DV-C12a)',
                device='cpu', torch_threads=a.threads, torch=torch.__version__, transformers=transformers.__version__,
                layer=LAYER, n_layers=spec['n_layers'], relative_depth=LAYER / spec['n_layers'],
                hidden_states_convention='index 0 = embeddings (input of layers[0]); index L = output of decoder layer L (layers[L-1]); asserted by a forward hook',
                hook_max_abs_diff=hook_maxdiff, bos_prepended=spec['bos'], token_index_shift=shift,
                text_source='MFA speech words (data/stimuli/audio/mfa_word.txt), lower-case, joined by single spaces; no punctuated transcript exists',
                text_md5=hashlib.md5(text.encode()).hexdigest(), n_words=len(words), n_tokens=int(ids.shape[1]),
                tokens_straddling_words=straddle, target_words=[words[k] for k in tgt_k], target_subtokens=tok_strs,
                surprisal_bits=[round(x, 3) for x in surpr], qc=qc, seconds=dict(load=t_load, forward=t_fwd, total=time.time() - T0),
                script=str(Path(__file__).resolve()), script_md5=digest(__file__, 'md5'), neural_data_read=False,
                output=str(out_npz), output_md5=digest(out_npz, 'md5'))
    (OUT / f'D_{a.tag}_features.json').write_text(json.dumps(meta, indent=1))
    os.chmod(out_npz, 0o444)
    log('done', json.dumps(dict(n_tokens=meta['n_tokens'], qc=qc, surprisal_mean=float(np.mean(surpr)))))


if __name__ == '__main__':
    main()
