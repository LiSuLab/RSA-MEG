#!/usr/bin/env python3
"""C1 — build and freeze the W-C model RDMs (spec §4.2) BEFORE any v3 neural RSA.

Outputs (real/models/):
  models_frozen.npz      all RDM vectors (upper triangle, np.triu_indices(64, 1) order) + features
  token_table.json/.csv  64 tokens <-> MFA rows mapping, phones, classes, neighbours
  MODELS_FROZEN.json     definitions, code md5, RDM md5s, UTC timestamp, inter-model correlations

Definitions (spec §4.2):
  A1  cochleagram: 32 gammatone channels, ERB-number spaced 80-8000 Hz (scipy.signal.gammatone,
      FIR form, 0.15 s taps, causal), Hilbert envelope, log(env + eps), mean in 4 x 50 ms bins over
      0-200 ms after word onset -> 128 features, each z-scored across the 64 tokens, Euclidean RDM.
  B1  manner class of the first phone (stop/fricative/affricate/nasal/liquid/glide/vowel),
      one-hot, Hamming distance.
  A2  band-power loudness proxy: sum over the 32 ERB channels of (envelope power)^0.23,
      averaged 0-200 ms; |difference| RDM.  Named "band-power loudness proxy".
  Covariates: narrative-neighbour A1 (previous and next MFA word, not neighbouring targets),
      |d onset time in passage|, |d word duration|, word-initial sibilant (yes/no; ARPAbet S Z SH ZH CH JH).
  Exploratory: v2 M1-M3 and legacy_32band (loaded from v2 files), place and voicing of first phone.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.io import loadmat, wavfile
from scipy.signal import gammatone, hilbert, oaconvolve
from scipy.spatial.distance import pdist
from scipy.stats import rankdata, spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import Provenance, load_config, md5_array, md5_file, save_npz, utc_now, write_json  # noqa: E402

N = 64
IU = np.triu_indices(N, 1)
SILENCE = {'<sp>', 'sp', 'sil', ''}

# ---- phone classes (ARPAbet, stress digits stripped) ---------------------------------------
VOWELS = {'AA', 'AE', 'AH', 'AO', 'AW', 'AY', 'EH', 'ER', 'EY', 'IH', 'IY', 'OW', 'OY', 'UH', 'UW'}
MANNER = {**{p: 'stop' for p in ('P', 'B', 'T', 'D', 'K', 'G')},
          **{p: 'fricative' for p in ('F', 'V', 'TH', 'DH', 'S', 'Z', 'SH', 'ZH', 'HH')},
          **{p: 'affricate' for p in ('CH', 'JH')},
          **{p: 'nasal' for p in ('M', 'N', 'NG')},
          **{p: 'liquid' for p in ('L', 'R')},
          **{p: 'glide' for p in ('W', 'Y')},
          **{p: 'vowel' for p in VOWELS}}
MANNER_ORDER = ['stop', 'fricative', 'affricate', 'nasal', 'liquid', 'glide', 'vowel']
PLACE = {**{p: 'bilabial' for p in ('P', 'B', 'M', 'W')}, **{p: 'labiodental' for p in ('F', 'V')},
         **{p: 'dental' for p in ('TH', 'DH')}, **{p: 'alveolar' for p in ('T', 'D', 'S', 'Z', 'N', 'L')},
         **{p: 'postalveolar' for p in ('SH', 'ZH', 'CH', 'JH', 'R')}, 'Y': 'palatal',
         **{p: 'velar' for p in ('K', 'G', 'NG')}, 'HH': 'glottal', **{p: 'vowel' for p in VOWELS}}
VOICED = {'B', 'D', 'G', 'V', 'DH', 'Z', 'ZH', 'JH', 'M', 'N', 'NG', 'L', 'R', 'W', 'Y'} | VOWELS
SIBILANT = {'S', 'Z', 'SH', 'ZH', 'CH', 'JH'}  # sibilants (fricatives + affricates); F, V, TH, DH excluded (spec §4.2, clarified 2026-12-04)


def clean_phone(p):
    return ''.join(c for c in p.upper() if not c.isdigit())


def onehot_hamming(labels, order=None):
    order = order or sorted(set(labels))
    X = np.array([[1.0 if l == o else 0.0 for o in order] for l in labels])
    return pdist(X, metric='cityblock'), X  # Hamming count on one-hot = city-block


def zscore_cols(X):
    X = np.asarray(X, float)
    return (X - X.mean(0)) / (X.std(0, ddof=0) + 1e-12)


def kendall_tau_a(x, y):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    n = len(x)
    s = 0.0
    for i in range(n - 1):
        s += np.sum(np.sign(x[i] - x[i + 1:]) * np.sign(y[i] - y[i + 1:]))
    return s / (n * (n - 1) / 2.0)


def erb_space(lo, hi, n):
    e = lambda f: 21.4 * np.log10(1.0 + 0.00437 * f)  # noqa: E731
    einv = lambda v: (10 ** (v / 21.4) - 1.0) / 0.00437  # noqa: E731
    return einv(np.linspace(e(lo), e(hi), n))


def main():
    cfg = load_config(merge_plan=False)  # builds the models: the plan is attached below, not read
    R = Path(cfg['root'])
    P = cfg['paths']
    out_dir = Path(cfg['real']) / 'models'
    if '--out' in sys.argv:  # dry run into a scratch directory (no freeze)
        out_dir = Path(sys.argv[sys.argv.index('--out') + 1])
    out_dir.mkdir(parents=True, exist_ok=True)
    frozen_json = out_dir / 'MODELS_FROZEN.json'
    if frozen_json.exists() and '--force' not in sys.argv:
        raise SystemExit(f'{frozen_json} exists: models are frozen. Refusing to overwrite.')
    previous = None
    if '--supersedes' in sys.argv:  # re-freeze: path of the superseded MODELS_FROZEN.json + reason
        prev_path = Path(sys.argv[sys.argv.index('--supersedes') + 1])
        previous = dict(path=str(prev_path), json=json.loads(prev_path.read_text()),
                        reason=sys.argv[sys.argv.index('--reason') + 1] if '--reason' in sys.argv else None)
    inputs = [R / P[k] for k in ('condition_ids', 'wav', 'mfa_word', 'mfa_word_stime', 'mfa_phone',
                                 'mfa_phone_stime', 'v2_model_npz', 'legacy_model_mat')]
    prov = Provenance(__file__, inputs=inputs)

    # ---- 1. tokens and MFA mapping ----------------------------------------------------------
    cond = json.loads((R / P['condition_ids']).read_text())
    words = cond['words']
    onsets = np.asarray(cond['onsets_s'], float)
    ann_lines = cond['annotation_lines']
    assert len(words) == N == len(onsets) == len(ann_lines) == len(cond['condition_ids'])
    w_lab = (R / P['mfa_word']).read_text().splitlines()
    w_st = np.loadtxt(R / P['mfa_word_stime'])
    p_lab = (R / P['mfa_phone']).read_text().splitlines()
    p_st = np.loadtxt(R / P['mfa_phone_stime'])
    assert len(w_lab) == len(w_st) and len(p_lab) == len(p_st)

    def word_end(row):
        return float(w_st[row + 1]) if row + 1 < len(w_st) else float(w_st[row]) + 0.25

    def first_phone(row):
        a, b = float(w_st[row]), word_end(row)
        idx = [k for k in np.where((p_st >= a - 1e-3) & (p_st < b - 1e-3))[0] if p_lab[k].strip() not in SILENCE]
        if not idx:
            raise ValueError(f'no phone for MFA row {row}')
        return clean_phone(p_lab[idx[0]]), int(idx[0]), [clean_phone(p_lab[k]) for k in idx]

    speech_rows = [r for r, l in enumerate(w_lab) if l.strip() not in SILENCE]
    tokens = []
    for i in range(N):
        row = ann_lines[i] - 1
        assert w_lab[row].strip().lower() == words[i].strip().lower(), (i, w_lab[row], words[i])
        assert abs(w_st[row] - onsets[i]) < 1e-4, (i, w_st[row], onsets[i])
        ph, ph_row, seq = first_phone(row)
        k = speech_rows.index(row)
        prev_row = speech_rows[k - 1] if k > 0 else None
        next_row = speech_rows[k + 1] if k + 1 < len(speech_rows) else None
        tokens.append(dict(
            condition_index=i + 1, condition_id=cond['condition_ids'][i], word=words[i],
            mfa_word_row_0based=row, mfa_annotation_line_1based=ann_lines[i], mfa_word=w_lab[row],
            onset_s=float(w_st[row]), offset_s=word_end(row), duration_s=word_end(row) - float(w_st[row]),
            first_phone=ph, first_phone_mfa_row_0based=ph_row, phones='-'.join(seq),
            manner=MANNER[ph], place=PLACE[ph], voicing='voiced' if ph in VOICED else 'voiceless',
            sibilant=int(ph in SIBILANT),
            prev_word=w_lab[prev_row] if prev_row is not None else None, prev_row_0based=prev_row,
            prev_onset_s=float(w_st[prev_row]) if prev_row is not None else None,
            next_word=w_lab[next_row] if next_row is not None else None, next_row_0based=next_row,
            next_onset_s=float(w_st[next_row]) if next_row is not None else None))
    types = sorted(set(t['word'].lower() for t in tokens))
    type_id = np.array([types.index(t['word'].lower()) for t in tokens])
    for t, g in zip(tokens, type_id):
        t['word_type_id'] = int(g)

    # ---- 2. cochleagram features ------------------------------------------------------------
    fs, wav = wavfile.read(R / P['wav'], mmap=True)
    mono = np.asarray(wav, dtype=np.float64)
    mono = mono.mean(axis=1) if mono.ndim == 2 else mono
    mono = mono / np.sqrt(np.mean(mono ** 2))
    cf = erb_space(80.0, 8000.0, 32)
    numtaps = int(round(0.15 * fs))
    eps = 1e-5
    seg_pre, seg_post = int(0.5 * fs), int(0.7 * fs)
    nbin, binlen = 4, int(round(0.05 * fs))
    roles = {'target': [t['onset_s'] for t in tokens],
             'prev': [t['prev_onset_s'] for t in tokens],
             'next': [t['next_onset_s'] for t in tokens]}
    feats = {r: np.zeros((N, 32, nbin)) for r in roles}
    power_inst = {r: np.zeros((N, 32, nbin * binlen)) for r in roles}
    for b, f in enumerate(cf):
        h, _ = gammatone(f, 'fir', numtaps=numtaps, fs=fs)
        y = oaconvolve(mono, h)[:len(mono)]
        for r, ons in roles.items():
            for i, t0 in enumerate(ons):
                c = int(round(t0 * fs))
                a, z = max(0, c - seg_pre), min(len(y), c + seg_post)
                env = np.abs(hilbert(y[a:z]))
                e = env[c - a:c - a + nbin * binlen]
                feats[r][i, b] = np.log(e + eps).reshape(nbin, binlen).mean(1)
                power_inst[r][i, b] = e ** 2
        del y
    A1_raw = feats['target'].reshape(N, -1)  # channel-major: [ch0 bin0..3, ch1 bin0..3, ...]
    A1_z = zscore_cols(A1_raw)
    rdm = {}
    rdm['A1'] = pdist(A1_z, 'euclidean')
    rdm['COV_prevA1'] = pdist(zscore_cols(feats['prev'].reshape(N, -1)), 'euclidean')
    rdm['COV_nextA1'] = pdist(zscore_cols(feats['next'].reshape(N, -1)), 'euclidean')
    loud = np.mean(np.sum(power_inst['target'] ** 0.23, axis=1), axis=1)
    rdm['A2'] = pdist(loud[:, None], 'euclidean')

    # ---- 3. phonetic models and covariates --------------------------------------------------
    rdm['B1'], B1_onehot = onehot_hamming([t['manner'] for t in tokens], MANNER_ORDER)
    on = np.array([t['onset_s'] for t in tokens])
    du = np.array([t['duration_s'] for t in tokens])
    rdm['COV_donset'] = pdist(on[:, None], 'euclidean')
    rdm['COV_dduration'] = pdist(du[:, None], 'euclidean')
    rdm['COV_sibilant'] = pdist(np.array([t['sibilant'] for t in tokens], float)[:, None], 'cityblock')
    rdm['EXP_place'], _ = onehot_hamming([t['place'] for t in tokens])
    rdm['EXP_voicing'], _ = onehot_hamming([t['voicing'] for t in tokens])

    # ---- 4. exploratory v2 RDMs (loaded, labelled exploratory) ------------------------------
    v2 = np.load(R / P['v2_model_npz'], allow_pickle=True)
    assert [str(w) for w in v2['words']] == list(words), 'v2 model token order differs'
    assert np.allclose(v2['onsets_s'], onsets), 'v2 onsets differ'
    rdm['V2_M1'] = np.asarray(v2['rdm_model1_vec'], float)
    rdm['V2_M2'] = np.asarray(v2['rdm_model2_vec'], float)
    rdm['V2_M3'] = np.asarray(v2['rdm_model3_vec'], float)
    leg = loadmat(R / P['legacy_model_mat'], simplify_cells=True)['model_rdm']
    rdm['V2_legacy32'] = np.asarray(leg, float)[IU]
    assert np.allclose(rdm['V2_legacy32'], v2['rdm_legacy_vec'])

    names = ['A1', 'B1', 'A2', 'COV_prevA1', 'COV_nextA1', 'COV_donset', 'COV_dduration', 'COV_sibilant',
             'V2_M1', 'V2_M2', 'V2_M3', 'V2_legacy32', 'EXP_place', 'EXP_voicing']
    for n in names:
        assert rdm[n].shape == (N * (N - 1) // 2,) and np.all(np.isfinite(rdm[n])), n
    labels = {'A1': 'primary (H1)', 'B1': 'primary (H2)', 'A2': 'secondary (band-power loudness proxy)'}
    labels.update({n: 'covariate' for n in names if n.startswith('COV_')})
    labels.update({n: 'exploratory (supplementary only)' for n in names if n.startswith(('V2_', 'EXP_'))})

    # ---- 5. inter-model correlations --------------------------------------------------------
    ranks = {n: rankdata(rdm[n]) for n in names}
    rho = {a: {b: float(np.corrcoef(ranks[a], ranks[b])[0, 1]) for b in names} for a in names}
    tau_b1 = {b: float(kendall_tau_a(rdm['B1'], rdm[b])) for b in names}
    # A1 PCs (for decoding ii), fixed here so that decoding targets are frozen too
    U, S, Vt = np.linalg.svd(A1_z - A1_z.mean(0), full_matrices=False)
    A1_pcs = U[:, :3] * S[:3]
    var_expl = (S ** 2 / np.sum(S ** 2))[:3]

    # ---- 6. write -----------------------------------------------------------------------------
    tok_csv = out_dir / 'token_table.csv'
    cols = list(tokens[0].keys())
    with open(tok_csv, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for t in tokens:
            w.writerow(t)
    write_json(out_dir / 'token_table.json', tokens)
    arrays = {f'rdm_{n}': rdm[n] for n in names}
    arrays.update(A1_features_raw=A1_raw, A1_features_z=A1_z, A1_pcs3=A1_pcs, A1_pcs3_var_explained=var_expl,
                  prevA1_features_raw=feats['prev'].reshape(N, -1), nextA1_features_raw=feats['next'].reshape(N, -1),
                  A2_loudness_proxy=loud, B1_onehot=B1_onehot, manner_labels=np.array([t['manner'] for t in tokens]),
                  manner_order=np.array(MANNER_ORDER), word_type_id=type_id, words=np.array(words),
                  onsets_s=on, durations_s=du, cochlear_cf_hz=cf, model_names=np.array(names))
    prov_d = prov.finish()
    npz_path = out_dir / 'models_frozen.npz'
    save_npz(npz_path, prov_d, **arrays)
    md5s = {n: md5_array(np.ascontiguousarray(rdm[n], dtype=np.float64)) for n in names}
    manner_counts = {m: int(sum(t['manner'] == m for t in tokens)) for m in MANNER_ORDER}
    reps = {t: int(np.sum(type_id == k)) for k, t in enumerate(types)}
    frozen = dict(
        status='FROZEN', frozen_utc=utc_now(),
        note='Written before any v3 neural RSA (including smoke tests). Supervisors: compare this timestamp with every real/results file.',
        spec='V3_EXECUTION_SPEC.md §4.2',
        rdm_vector_order='upper triangle, numpy.triu_indices(64, 1), condition order of condition_ids.json',
        definitions={
            'A1': 'cochleagram: 32 gammatone channels (scipy.signal.gammatone FIR form, 0.15 s taps, causal; IIR form is numerically unstable below ~115 Hz at 48 kHz), centre frequencies equally spaced on the ERB-number scale 80-8000 Hz; Hilbert envelope; log(env + 1e-5) with audio normalised to unit RMS; mean in 4 bins of 50 ms over 0-200 ms after MFA word onset -> 128 features; each z-scored across 64 tokens; Euclidean RDM',
            'B1': 'manner class of first MFA phone (ARPAbet; stop/fricative/affricate/nasal/liquid/glide/vowel; HH counted as fricative); one-hot; Hamming distance; ties by average ranks; sensitivity Kendall tau_A',
            'A2': 'band-power loudness proxy: sum over the 32 ERB channels of (Hilbert envelope power)^0.23, mean over 0-200 ms; |difference| RDM. NOT a Glasberg-Moore/ISO 532 loudness model',
            'COV_prevA1': 'A1 features (same pipeline) of the preceding narrative word in MFA (not the preceding target), z-scored across 64, Euclidean',
            'COV_nextA1': 'A1 features of the following narrative word in MFA, z-scored across 64, Euclidean',
            'COV_donset': '|difference of word onset time in passage| (s)',
            'COV_dduration': '|difference of MFA word duration| (s); duration = next MFA row start - word start',
            'COV_sibilant': 'word-initial sibilant onset yes/no; sibilant set = ARPAbet {S, Z, SH, ZH, CH, JH}; F, V, TH and DH excluded; |difference| RDM',
            'V2_M1': 'v2 model 1 (exploratory; loaded from v2_three_tier_speech_model_rdms.npz; NOT a TVL model)',
            'V2_M2': 'v2 model 2 (exploratory; word-initial ERB spectral centroid + F0; NOT tonotopy)',
            'V2_M3': 'v2 model 3 (exploratory; hand-set manner prototype coordinates + 0.22 x acoustic residual)',
            'V2_legacy32': 'v2 legacy_32band (exploratory; acoustic_model.mat)',
            'EXP_place': 'place of articulation of first phone, one-hot Hamming (exploratory)',
            'EXP_voicing': 'voicing of first phone, one-hot Hamming (exploratory)'},
        labels=labels, rdm_md5=md5s, models_npz=str(npz_path), models_npz_md5=md5_file(npz_path),
        token_table_csv=str(tok_csv), token_table_md5=md5_file(tok_csv),
        code_md5={'build_models.py': md5_file(__file__), 'common.py': md5_file(Path(__file__).parent / 'common.py'),
                  'config_real.json': md5_file(Path(__file__).parent / 'config_real.json')},
        n_tokens=N, n_word_types=len(types), tokens_per_type=reps,
        n_same_word_pairs=int(sum(v * (v - 1) // 2 for v in reps.values())),
        manner_counts=manner_counts, sibilant_count=int(sum(t['sibilant'] for t in tokens)),
        A1_pcs3_variance_explained=var_expl.tolist(),
        inter_model_spearman=rho, B1_kendall_tau_a=tau_b1, provenance=prov_d)
    if previous is not None:
        old = previous['json']
        old_md5 = dict(old['rdm_md5'])
        rename = {'COV_strident': 'COV_sibilant'}
        frozen['note'] = ('RE-FREEZE. Supersedes the freeze of ' + old['frozen_utc'] + ' (' + previous['path'] + '). '
                          'The C0 pipeline check and the G1 smoke test on E9 ran on the superseded freeze; see rdm_md5_compared_with_previous.')
        frozen['supersedes'] = dict(previous_frozen_utc=old['frozen_utc'], previous_json=previous['path'], reason=previous['reason'],
                                    label_renames=rename,
                                    rdm_md5_compared_with_previous={n: (old_md5.get({v: k for k, v in rename.items()}.get(n, n)) == md5s[n]) for n in names})
    # analysis plan (model_layer.py): every model-dependent analysis choice, frozen with the models.
    # --analysis-plan PATH (JSON) is required for a freeze; a dry run (--out) without it writes no plan.
    if '--analysis-plan' in sys.argv:
        import model_layer
        plan_path = Path(sys.argv[sys.argv.index('--analysis-plan') + 1])
        plan = json.loads(plan_path.read_text())
        zz = np.load(npz_path, allow_pickle=True)
        model_layer.validate(plan, [k[4:] for k in zz.files if k.startswith('rdm_')], set(zz.files))
        frozen['analysis_plan'] = plan
        frozen['analysis_plan_frozen_utc'] = frozen['frozen_utc']
        frozen['analysis_plan_source'] = dict(path=str(plan_path), md5=md5_file(plan_path))
        frozen['code_md5']['model_layer.py'] = md5_file(Path(__file__).parent / 'model_layer.py')
    elif '--out' not in sys.argv:
        raise SystemExit('a freeze needs --analysis-plan PATH (model_layer.py); nothing written to MODELS_FROZEN.json')
    write_json(frozen_json, frozen)
    print(json.dumps(dict(frozen_utc=frozen['frozen_utc'], manner_counts=manner_counts,
                          n_types=len(types), pairs=frozen['n_same_word_pairs'],
                          rho_A1_B1=rho['A1']['B1'], rho_A1_A2=rho['A1']['A2']), indent=1))


if __name__ == '__main__':
    main()
