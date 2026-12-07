#!/usr/bin/env python3
"""QC: the individual FreeSurfer reconstruction used for ROI labels (config paths.subjects_dir) is the
one the inverse operators were built on. For every source-cohort participant and operator, compares
the source-space vertex positions stored in the operator with <subjects_dir>/<S>/surf/{lh,rh}.white at
the same vertex numbers. Writes real/qc/source_anatomy_check.json."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import Provenance, load_config, set_single_thread_env, write_json  # noqa: E402


def check(inv_path, sd, s, mne):
    from mne.minimum_norm import read_inverse_operator
    from mne.transforms import apply_trans, invert_transform
    inv = read_inverse_operator(inv_path, verbose=False)
    out = {}
    for k, h in enumerate(('lh', 'rh')):
        src = inv['src'][k]
        rr, _ = mne.read_surface(sd / s / 'surf' / f'{h}.white', verbose=False)
        v = src['vertno']
        pos = src['rr'][v]
        if src['coord_frame'] == mne.io.constants.FIFF.FIFFV_COORD_HEAD:  # operators store sources in head coordinates
            pos = apply_trans(invert_transform(inv['mri_head_t']), pos)
        out[h] = dict(n_src=int(v.size), max_abs_diff_mm=float(np.max(np.abs(pos * 1000.0 - rr[v]))),
                      n_surface_vertices_operator=int(src['np']), n_surface_vertices_recon=int(rr.shape[0]))
    out['match'] = all(out[h]['n_surface_vertices_operator'] == out[h]['n_surface_vertices_recon'] and out[h]['max_abs_diff_mm'] < 1e-3
                       for h in ('lh', 'rh'))
    return out


def main():
    set_single_thread_env()
    import mne
    cfg = load_config()
    R = Path(cfg['root'])
    sd = R / cfg['paths']['subjects_dir']
    prov = Provenance(__file__)
    res = {'meg_source': {}, 'eeg_source': {}}
    for s in cfg['cohorts']['meg_source']:
        opbase = R / 'derivatives' / s / 'modality_meg_source_v1' / 'operators_nominal_output_v1'
        for d in sorted(opbase.glob('run*_meg_operators_v1')):
            man = json.loads((d / 'operators_manifest.json').read_text())
            res['meg_source'][f'{s}/{d.name.split("_")[0]}'] = check(man['runs'][0]['inv'], sd, s, mne)
    for s in cfg['cohorts']['eeg_source']:
        for arm in ('shrunk', 'isotropic'):
            p = R / cfg['paths']['v2_operators'] / s / f'{s}_eeg_{arm}-inv.fif'
            res['eeg_source'][f'{s}/{arm}'] = check(p, sd, s, mne)
    res['all_match'] = all(v['match'] for d in ('meg_source', 'eeg_source') for v in res[d].values())
    res['subjects_dir'] = str(sd)
    res['provenance'] = prov.finish()
    (Path(cfg['real']) / 'qc').mkdir(exist_ok=True)
    write_json(Path(cfg['real']) / 'qc' / 'source_anatomy_check.json', res)
    print('all_match', res['all_match'])
    for d in ('meg_source', 'eeg_source'):
        for k, v in res[d].items():
            if not v['match']:
                print('MISMATCH', d, k, v)


if __name__ == '__main__':
    main()
