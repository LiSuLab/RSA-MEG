#!/usr/bin/env python3
"""PI decision D8 (DEVIATIONS DV-C12, DV-C12a): build the C and D RDMs and freeze them as plan v2.

Reads the model-only features of d8_extract_hubert.py / d8_extract_llm.py (real/models/d8/), builds
  C_L00..C_L12        HuBERT-base layer 0..12: pdist(z-scored features, 'correlation')
  D_<x>               LLM layer-31 state at the target's last sub-token   (x = q14, g12)
  D_<x>_prev/_next    the same at the previous / next narrative word      (D's own covariates)
  D_<x>_dsurp         |delta surprisal| of that LLM: pdist(surprisal[:, None])
  SAMEWORD            0 for two tokens of the same word type, else 1 (from word_type_id)
and writes real/models/models_frozen_v2.npz = every array of models_frozen.npz (byte-identical, asserted)
+ the new arrays, and real/models/MODELS_FROZEN.json with analysis_plan v2 = plan v1 (unchanged) + version 2
+ the key theory_models (read by theory_models.py only; model_layer.py ignores it). The plan v1 file is kept in
real/models/superseded_<UTC>_planv1/; real/models/models_frozen.npz and the plan v1 pin stay untouched.
Usage: d8_freeze_v2.py   (venv python, through launch.sh)
"""
import json
import os
import shutil
import stat
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.distance import pdist
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import Provenance, load_config, md5_array, md5_file, utc_now, write_json  # noqa: E402
import model_layer  # noqa: E402
import theory_models as tm  # noqa: E402

PIN_MD5 = '3b0a17559bfaa8a08696f86be1504351'  # plan v1 (DV-C12 pin)


def zc(X):
    X = np.asarray(X, float)
    return (X - X.mean(0)) / (X.std(0) + 1e-12)


def corr_rdm(X):
    return pdist(zc(X), 'correlation')


def main():
    cfg = load_config(merge_plan=False)
    real = Path(cfg['real'])
    md = real / 'models'
    fz = md / 'MODELS_FROZEN.json'
    pin = md / 'pinned' / 'MODELS_FROZEN_plan_v1.json'
    if md5_file(fz) != PIN_MD5 or md5_file(pin) != PIN_MD5:
        raise SystemExit('MODELS_FROZEN.json or the pin is not plan v1; refusing')
    old = json.loads(fz.read_text())
    npz1 = Path(old['models_npz'])
    npz1_md5 = md5_file(npz1)
    if npz1_md5 != old['models_npz_md5']:
        raise SystemExit('models_frozen.npz md5 differs from MODELS_FROZEN.json')
    out_npz = md / 'models_frozen_v2.npz'
    if out_npz.exists():
        raise SystemExit(f'{out_npz} exists; refusing')
    d8 = md / 'd8'
    feat_json = {k: json.loads((d8 / f'{k}_features.json').read_text()) for k in ('C_hubert', 'D_q14', 'D_g12')}
    for k, j in feat_json.items():
        if md5_file(j['output']) != j['output_md5']:
            raise SystemExit(f'{k}: feature file md5 differs from its json')
    prov = Provenance(__file__, inputs=[fz, pin, npz1] + [j['output'] for j in feat_json.values()] +
                      [d8 / f'{k}_features.json' for k in feat_json])
    z1 = np.load(npz1, allow_pickle=True)
    v1 = {k: z1[k] for k in z1.files}
    new = {}
    # ---- C ------------------------------------------------------------------------------------------
    C = np.load(feat_json['C_hubert']['output'])['layers']
    if C.shape != (13, 64, 768):
        raise SystemExit(f'C features {C.shape}')
    new['C_hubert_layers'] = C
    for L in range(13):
        new[f'rdm_C_L{L:02d}'] = corr_rdm(C[L])
    # ---- D ------------------------------------------------------------------------------------------
    for x in ('q14', 'g12'):
        F = np.load(feat_json[f'D_{x}']['output'])
        if feat_json[f'D_{x}']['layer'] != 31 or F['state_word'].shape[0] != 64:
            raise SystemExit(f'D_{x}: unexpected layer/shape')
        new[f'D_{x}_state_raw'] = F['state_word']
        new[f'D_{x}_state_z'] = zc(F['state_word'])
        new[f'D_{x}_prev_raw'] = F['state_prev']
        new[f'D_{x}_next_raw'] = F['state_next']
        new[f'D_{x}_surprisal_bits'] = np.asarray(F['surprisal_bits'], float)
        new[f'rdm_D_{x}'] = corr_rdm(F['state_word'])
        new[f'rdm_D_{x}_prev'] = corr_rdm(F['state_prev'])
        new[f'rdm_D_{x}_next'] = corr_rdm(F['state_next'])
        new[f'rdm_D_{x}_dsurp'] = pdist(np.asarray(F['surprisal_bits'], float)[:, None])
    tid = np.asarray(v1['word_type_id'])
    new['rdm_SAMEWORD'] = pdist(tid[:, None], lambda a, b: float(a[0] != b[0]))
    if int((new['rdm_SAMEWORD'] == 0).sum()) != int(old['n_same_word_pairs']):
        raise SystemExit('SAMEWORD: same-word pair count differs from the frozen token table')
    for k, v in new.items():
        if not np.all(np.isfinite(v)):
            raise SystemExit(f'{k}: non-finite')
        if k.startswith('rdm_') and (v.shape != (2016,) or np.ptp(v) == 0):
            raise SystemExit(f'{k}: bad RDM')
    clash = set(new) & set(v1)
    if clash:
        raise SystemExit(f'new arrays clash with v1 arrays: {sorted(clash)}')
    theory_rdms = sorted(k[4:] for k in new if k.startswith('rdm_'))
    new['theory_rdm_names'] = np.array(theory_rdms)
    ts = utc_now()
    # ---- plan v2 ------------------------------------------------------------------------------------
    plan1 = old['analysis_plan']
    plan2 = json.loads(json.dumps(plan1))
    plan2['version'] = 2
    plan2['created_note'] = (plan1.get('created_note', '') + ' | plan v2 (' + ts + '): PI decision D8, theory models C and D '
                             'added under theory_models (DV-C12, DV-C12a); every plan v1 entry unchanged')
    plan2['theory_models'] = tm.theory_block(cfg, feat_json)
    rdm_names = [k[4:] for k in v1 if k.startswith('rdm_')] + theory_rdms
    keys = set(v1) | set(new)
    model_layer.validate(plan2, rdm_names, keys)
    tm.validate(plan2, rdm_names, keys)
    if {k: v for k, v in plan2.items() if k not in ('version', 'created_note', 'theory_models')} != \
            {k: v for k, v in plan1.items() if k not in ('version', 'created_note')}:
        raise SystemExit('plan v1 entries changed')
    # ---- model-model Spearman (model-only) ----------------------------------------------------------
    allr = {**{k[4:]: v for k, v in v1.items() if k.startswith('rdm_')}, **{k[4:]: v for k, v in new.items() if k.startswith('rdm_')}}
    pick = ['A1', 'B1', 'A2', 'C_L00', 'C_L06', 'C_L12', 'D_q14', 'D_g12']
    rho = [[float(spearmanr(allr[a], allr[b])[0]) for b in pick] for a in pick]
    full_names = ['A1', 'B1', 'A2'] + list(plan1['covariates']) + theory_rdms
    rho_full = {a: {b: float(spearmanr(allr[a], allr[b])[0]) for b in full_names} for a in full_names}
    # ---- write the npz (v1 arrays byte-identical + new) ---------------------------------------------
    tmp = md / 'models_frozen_v2.tmp.npz'
    np.savez_compressed(tmp, **v1, **new, provenance_json_v2=np.array(json.dumps(dict(created_utc=ts, script=str(Path(__file__).resolve()),
                                                                                    script_md5=md5_file(__file__)))))
    os.replace(tmp, out_npz)
    os.chmod(out_npz, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
    z2 = np.load(out_npz, allow_pickle=True)
    for k, v in v1.items():
        if z2[k].dtype != v.dtype or z2[k].shape != v.shape or md5_array(z2[k]) != md5_array(v):
            raise SystemExit(f'{k}: v1 array changed in models_frozen_v2.npz')
    for n, h in old['rdm_md5'].items():
        if md5_array(np.ascontiguousarray(z2[f'rdm_{n}'], dtype=np.float64)) != h:
            raise SystemExit(f'rdm_{n}: md5 differs from plan v1')
    rdm_md5_new = {n: md5_array(np.ascontiguousarray(z2[f'rdm_{n}'], dtype=np.float64)) for n in theory_rdms}
    # ---- write MODELS_FROZEN.json (plan v2) ---------------------------------------------------------
    sup = md / ('superseded_' + ts.replace('-', '').replace(':', '')[:15] + 'Z_planv1')
    sup.mkdir(parents=False, exist_ok=False)
    prev = sup / 'MODELS_FROZEN.json'
    shutil.copy2(fz, prev)
    os.chmod(prev, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
    plan_file = md / 'analysis_plan_v2.json'
    write_json(plan_file, plan2)
    os.chmod(plan_file, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
    j2 = dict(old)
    j2['note'] = (old.get('note', '') + ' | PLAN v2 FREEZE ' + ts + ': PI decision D8 (DV-C12, DV-C12a): theory models C '
                  '(HuBERT-base, 13 layers) and D (D_q14 = Qwen2.5-14B, D_g12 = Gemma-4-12B, layer 31/48) with their own '
                  'covariate RDMs in models_frozen_v2.npz; analysis_plan.theory_models. A1/B1/A2, covariates, hypotheses '
                  'and every plan v1 entry unchanged; v1 arrays byte-identical (asserted).')
    j2['models_npz'] = str(out_npz)
    j2['models_npz_md5'] = md5_file(out_npz)
    j2['models_npz_v1'] = dict(path=str(npz1), md5=npz1_md5, note='untouched; still used by the G2 stage 2/3 jobs pinned to plan v1')
    j2['rdm_md5'] = dict(old['rdm_md5'], **rdm_md5_new)
    j2['labels'] = dict(old.get('labels', {}), **{n: 'theory model C (D8)' for n in theory_rdms if n.startswith('C_')},
                        **{n: ('theory model D (D8)' if n in ('D_q14', 'D_g12') else 'covariate of a D model (D8)')
                           for n in theory_rdms if n.startswith('D_') or n == 'SAMEWORD'})
    j2['analysis_plan'] = plan2
    j2['analysis_plan_frozen_utc'] = ts
    j2['theory_rdms_frozen_utc'] = ts
    j2['analysis_plan_source'] = dict(path=str(plan_file), md5=md5_file(plan_file))
    j2['plan_supersedes'] = dict(previous_json=str(prev), previous_json_md5=md5_file(prev), previous_plan_version=1,
                                 reason='PI decision D8: theory models C and D (DEVIATIONS DV-C12, DV-C12a)',
                                 v1_arrays_byte_identical=True, v1_rdm_md5_unchanged=True)
    j2['theory_feature_sources'] = {k: dict(features=j['output'], features_md5=j['output_md5'], script=j['script'],
                                            script_md5=j['script_md5'], files=j.get('files'), model=j.get('model'),
                                            revision=j.get('revision'), path=j.get('path') or j.get('dir'))
                                    for k, j in feat_json.items()}
    j2['theory_inter_model_spearman'] = dict(names=pick, rho=rho)
    j2['theory_inter_model_spearman_full'] = rho_full
    j2['code_md5'] = dict(old.get('code_md5', {}), **{n: md5_file(Path(__file__).parent / n) for n in
                                                       ('d8_freeze_v2.py', 'theory_models.py', 'd8_extract_llm.py', 'd8_extract_hubert.py', 'model_layer.py')})
    j2['plan_v2_provenance'] = prov.finish()
    os.chmod(fz, stat.S_IRUSR | stat.S_IWUSR | stat.S_IRGRP | stat.S_IROTH)
    write_json(fz, j2)
    os.chmod(fz, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
    if md5_file(npz1) != npz1_md5 or md5_file(pin) != PIN_MD5:
        raise SystemExit('models_frozen.npz or the plan v1 pin changed')
    cfg2 = load_config()  # merge + validate the plan now in force (unpinned)
    tm.validate(cfg2['analysis_plan'], rdm_names, keys)
    write_json(d8 / 'model_rho_matrix.json', dict(names=pick, rho=rho, full=rho_full, frozen_json=str(fz), frozen_md5=md5_file(fz),
                                                  npz=str(out_npz), npz_md5=j2['models_npz_md5'], time_utc=ts))
    print(json.dumps(dict(plan_v2_frozen_utc=ts, frozen_json_md5=md5_file(fz), npz_v2_md5=j2['models_npz_md5'],
                          analysis_plan_v2_md5=md5_file(plan_file), superseded=str(prev), theory_rdms=theory_rdms,
                          merged_primary=cfg2['rsa']['primary_models'],
                          rho=dict(names=pick, rho=[[round(x, 3) for x in r] for r in rho])), indent=1))


if __name__ == '__main__':
    main()
