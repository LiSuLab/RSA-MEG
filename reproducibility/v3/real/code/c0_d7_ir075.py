#!/usr/bin/env python3
"""C0 / D7 — integrity entry IR075: did the v2 "isotropic" source results silently use the shrunk
operator through a fallback? Read-only on v2 code, logs, operators and source files.

Evidence collected
  1. code paths (v2_05 MEG and EEG source loading; v2_06 operator loading; v2_01 operator build);
  2. MEG: whether v2_05's fallback branch (isotropic arm := shrunk estimate when the run's operator
     directory is missing) was reachable for any run actually loaded;
  3. EEG: the v2_05 input files of both arms (md5, relative difference);
  4. EEG: the two operators of each run (file identity, noise/source covariance, kernel difference);
  5. EEG: which operator generated the "isotropic" source files (K_iso x sensor data vs K_shrunk x
     sensor data, correlated with each stored file);
  6. v2 stored group results: isotropic vs shrunk arm differences; v2 logs; timestamps.
Writes real/results/C0_D7_IR075.json and merges the verdict into real/results/C0_inventory.json.
"""
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import Provenance, load_config, md5_file, set_single_thread_env, utc_now, write_json  # noqa: E402

EEG_RUNS_V2_05 = {'E6': ['run1', 'run3'], 'E9': ['run1', 'run2', 'run3', 'run4'], 'E10': ['run1', 'run2'],
                  'E11': ['run1', 'run2', 'run3', 'run4'], 'E18': ['run2', 'run3', 'run4']}  # v2_05 eeg_runs_map
MEG_SUBJECTS_V2_05 = ['E2', 'E3', 'E4', 'E9', 'E10', 'E14', 'E15', 'E17', 'E18']


def grep_lines(path, patterns):
    lines = Path(path).read_text().splitlines()
    return {p: [dict(line=i + 1, text=l.strip()) for i, l in enumerate(lines) if re.search(p, l)] for p in patterns}


def rel(a, b):
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-300))


def corr(a, b):
    return float(np.corrcoef(np.ravel(a), np.ravel(b))[0, 1])


def offdiag_fraction(C):
    C = np.asarray(C)
    if C.ndim == 1:
        return 0.0
    return float(np.sum((C - np.diag(np.diag(C))) ** 2) / np.sum(C ** 2))


def main():
    set_single_thread_env()
    import mne
    from mne.minimum_norm import read_inverse_operator
    from epochs_v3 import inverse_kernel
    cfg = load_config()
    R = Path(cfg['root'])
    V2 = R / 'revision_20261104_v2_experiments'
    s05 = V2 / 'scripts' / 'v2_05_run_soto_meg_eeg_rsa_and_group_inference.py'
    s06 = V2 / 'scripts' / 'v2_06_group_inverse_and_preprocessing_benchmark.py'
    s01 = V2 / 'scripts' / 'v2_01_audit_and_build_full_cohort_operators.py'
    prov = Provenance(__file__, inputs=[s05, s06, s01])
    out = dict(item='D7 / IR075', question='Did the v2 "isotropic" source results silently use the shrunk operator through a fallback?')
    # ---- 1. code paths ------------------------------------------------------------------------------
    out['code'] = dict(
        v2_05=dict(md5=md5_file(s05), lines=grep_lines(s05, [r'iso_runs\.append', r'if op_dir\.exists', r'support_trace_isotropic_full_eeg_source',
                                                                r'make_inverse_operator', r'cov_iso = ', r'actual_nave'])),
        v2_06=dict(md5=md5_file(s06), lines=grep_lines(s06, [r'support_trace_isotropic', r'except', r'fallback', r'make_inverse_operator\('])),
        v2_01=dict(md5=md5_file(s01), lines=grep_lines(s01, [r'_isotropic-inv', r'safe_symlink\(.*isotropic', r'make_isotropic_covariance\('])),
        reading=('v2_05 MEG: the isotropic arm is rebuilt per run (make_inverse_operator from the run operator directory with a '
                 'per-type mean-variance diagonal covariance); if the run operator directory is missing, the shrunk source '
                 'estimate is appended to the isotropic arm without any message (iso_runs.append(X_shrunk_fs)). '
                 'v2_05 EEG: the isotropic arm reads separate *_support_trace_isotropic_full_eeg_source.npz files; no fallback branch '
                 '(a missing file would raise). v2_06 EEG: both operators read from separate files; runs lacking either file are skipped. '
                 'v2_01 EEG: operators/<S>/<S>_eeg_isotropic-inv.fif is a symlink to the bounded pipeline run1_support_trace_isotropic-inv.fif.'))
    # ---- 2. MEG fallback reachability ----------------------------------------------------------------
    meg = {}
    for s in MEG_SUBJECTS_V2_05:
        se = R / 'derivatives' / s / 'modality_meg_source_v1' / 'source_samefold_nominal_export_v1'
        ob = R / 'derivatives' / s / 'modality_meg_source_v1' / 'operators_nominal_output_v1'
        runs = sorted(p.name.split('_')[0] for p in se.glob('run*_meg_source.npz'))
        missing = [r for r in runs if not (ob / f'{r}_meg_operators_v1').exists()]
        meg[s] = dict(source_runs_loaded=runs, runs_without_operator_dir=missing, fallback_reached=bool(missing))
    out['meg'] = dict(per_subject=meg, fallback_reached_any=any(v['fallback_reached'] for v in meg.values()))
    # ---- 3-5. EEG ---------------------------------------------------------------------------------------
    eeg = {}
    bounded = R / 'analysis' / 'EEG_six_conditional_two_weight_bounded_v1'
    for s, runs in EEG_RUNS_V2_05.items():
        d_src = R / ('analysis/EEG_native_full_v4/prepared/E10' if s == 'E10' else f'analysis/EEG_native_full_v4/full_v1/sources/{s}')
        rec = dict(files={}, operators={}, generation={})
        for r in runs:
            f_sh = d_src / f'{r}_saved_loo_shrunk_full_eeg_source.npz'
            f_is = d_src / f'{r}_support_trace_isotropic_full_eeg_source.npz'
            a, b = dict(np.load(f_sh, allow_pickle=True)), dict(np.load(f_is, allow_pickle=True))  # read each member once
            prov.add_inputs([f_sh, f_is])
            rec['files'][r] = dict(md5_shrunk=md5_file(f_sh), md5_isotropic=md5_file(f_is), identical_files=md5_file(f_sh) == md5_file(f_is),
                                   data_rel_diff_iso_vs_shrunk=rel(b['data'], a['data']), data_corr_iso_vs_shrunk=corr(b['data'], a['data']),
                                   same_feature_ids=bool(np.array_equal(a['feature_ids'], b['feature_ids'])))
            # operators of this run in the bounded pipeline
            p_sh, p_is = bounded / s / f'{r}_saved_loo_shrunk-inv.fif', bounded / s / f'{r}_support_trace_isotropic-inv.fif'
            if p_sh.exists() and p_is.exists():
                i_sh, i_is = read_inverse_operator(p_sh, verbose=False), read_inverse_operator(p_is, verbose=False)
                K_sh, ch_sh, vno, _ = inverse_kernel(p_sh, 1, cfg['source']['lambda2'])
                K_is, ch_is, _, _ = inverse_kernel(p_is, 1, cfg['source']['lambda2'])
                rec['operators'][r] = dict(
                    real_paths=[str(p_sh.resolve()), str(p_is.resolve())], identical_files=md5_file(p_sh) == md5_file(p_is),
                    noise_cov_rel_diff=rel(np.asarray(i_is['noise_cov']['data']), np.asarray(i_sh['noise_cov']['data'])),
                    source_cov_rel_diff=rel(np.asarray(i_is['source_cov']['data']), np.asarray(i_sh['source_cov']['data'])),
                    noise_cov_offdiag_energy_fraction=dict(shrunk=offdiag_fraction(i_sh['noise_cov']['data']), isotropic=offdiag_fraction(i_is['noise_cov']['data'])),
                    kernel_rel_diff=rel(K_is, K_sh) if ch_is == ch_sh else None, same_channels=ch_is == ch_sh)
                # 5. which operator generated the stored isotropic file
                fs = bounded / s / f'{r}_eeg.npz'
                if fs.exists():
                    y = np.load(fs, allow_pickle=True)
                    prov.add_inputs([fs])
                    chs = [str(c) for c in y['feature_ids']]
                    Y = y['data'][:, [chs.index(c) for c in ch_sh], :]
                    ids = [f'lh:{int(v)}' for v in vno[0]] + [f'rh:{int(v)}' for v in vno[1]]
                    pos = {q: i for i, q in enumerate(ids)}
                    ix = [pos[str(f)] for f in a['feature_ids']]
                    P_sh = np.einsum('sc,nct->nst', K_sh, Y)[:, ix]
                    P_is = np.einsum('sc,nct->nst', K_is, Y)[:, ix]
                    g = {}
                    for pn, P in (('K_shrunk_x_sensor', P_sh), ('K_isotropic_x_sensor', P_is)):
                        for fn, F in (('stored_shrunk_file', a['data']), ('stored_isotropic_file', b['data'])):
                            g[f'{pn}__vs__{fn}'] = float(np.median([corr(P[c], F[c]) for c in range(64)]))
                    rec['generation'][r] = g
        # v2 operators directory used by v3 (symlinks)
        od = R / cfg['paths']['v2_operators'] / s
        rec['v2_operators_dir'] = {arm: str((od / f'{s}_eeg_{arm}-inv.fif').resolve()) for arm in ('shrunk', 'isotropic')}
        eeg[s] = rec
    out['eeg'] = eeg
    gen = [g for s in eeg.values() for g in s['generation'].values()]
    iso_from_iso = [g['K_isotropic_x_sensor__vs__stored_isotropic_file'] for g in gen]
    iso_from_sh = [g['K_shrunk_x_sensor__vs__stored_isotropic_file'] for g in gen]
    any_identical = any(f['identical_files'] for s in eeg.values() for f in s['files'].values())
    # ---- 6. stored v2 group results; logs; timestamps ------------------------------------------------------
    summ = json.loads((V2 / 'results' / 'v2_soto_meg_eeg_rsa_group_inference_summary.json').read_text())
    prov.add_inputs([V2 / 'results' / 'v2_soto_meg_eeg_rsa_group_inference_summary.json'])
    arm_diff = {}
    for mod in ('MEG', 'EEG'):
        c = summ['cortical_roi_rsa'].get(mod, {})
        sh, iso = c.get('saved_loo_shrunk', {}), c.get('support_trace_isotropic', {})
        for roi in sh:
            if roi not in iso or not isinstance(sh[roi], dict):
                continue
            for m, v in sh[roi].items():
                if isinstance(v, dict) and 'mean_tc' in v and m in iso[roi]:
                    arm_diff[f'{mod}/{roi}/{m}'] = float(np.max(np.abs(np.array(v['mean_tc']) - np.array(iso[roi][m]['mean_tc']))))
    out['v2_results_arm_max_abs_diff'] = arm_diff
    out['v2_results_any_identical_arm'] = any(v == 0.0 for v in arm_diff.values())
    logs = {}
    for f in sorted((V2 / 'logs').glob('*.log')):
        t = f.read_text(errors='replace')
        logs[f.name] = dict(mtime_epoch_s=f.stat().st_mtime, n_lines=len(t.splitlines()),
                            mentions_fallback=bool(re.search('fallback', t, re.I)), traceback=bool('Traceback' in t))
    out['v2_logs'] = logs
    out['timestamps'] = {str(p.relative_to(R)): p.stat().st_mtime for p in
                         [V2 / 'results' / 'v2_soto_meg_eeg_rsa_group_inference_summary.json', s05, V2 / 'logs' / 'v2_05.log', V2 / 'logs' / 'v2_01.log']}
    # ---- verdict ----------------------------------------------------------------------------------------------
    meg_v = 'no' if not out['meg']['fallback_reached_any'] else 'yes (partial: runs listed in meg.per_subject)'
    if any_identical:
        eeg_v = 'yes'
    elif gen and min(iso_from_iso) > 0.99 and max(iso_from_sh) < min(iso_from_iso):
        eeg_v = 'no'
    else:
        eeg_v = 'undetermined'
    out['verdict'] = dict(
        MEG=meg_v, EEG=eeg_v,
        overall='no' if (meg_v == 'no' and eeg_v == 'no') else ('yes' if 'yes' in (meg_v, eeg_v) else 'undetermined'),
        evidence_summary=dict(meg_fallback_branch_exists_in_code=True, meg_fallback_reached=out['meg']['fallback_reached_any'],
                              eeg_identical_arm_files=any_identical,
                              eeg_iso_file_vs_K_iso_x_sensor_median_r_min=float(min(iso_from_iso)) if gen else None,
                              eeg_iso_file_vs_K_shrunk_x_sensor_median_r_max=float(max(iso_from_sh)) if gen else None,
                              v2_results_any_identical_arm=out['v2_results_any_identical_arm']),
        caveat='The MEG fallback branch is silent (no log line), so its use can only be established from file existence at audit time; '
               'operator directories carry earlier timestamps than the v2_05 results, see timestamps.')
    out['provenance'] = prov.finish()
    real = Path(cfg['real'])
    write_json(real / 'results' / 'C0_D7_IR075.json', out)
    c0p = real / 'results' / 'C0_inventory.json'
    c0 = json.loads(c0p.read_text())
    c0['D7_IR075'] = dict(verdict=out['verdict'], detail_file=str(real / 'results' / 'C0_D7_IR075.json'), added_utc=utc_now(),
                          added_by=str(Path(__file__).name), code_md5=md5_file(__file__))
    write_json(c0p, c0)
    print(json.dumps(out['verdict'], indent=1))
    print('EEG files:', {s: {r: (round(f['data_rel_diff_iso_vs_shrunk'], 3), round(f['data_corr_iso_vs_shrunk'], 3)) for r, f in e['files'].items()} for s, e in eeg.items()})
    print('EEG generation:', {s: e['generation'] for s, e in eeg.items()})
    print('EEG operators:', {s: {r: (o['identical_files'], round(o['noise_cov_rel_diff'], 3), round(o['source_cov_rel_diff'], 3), o['kernel_rel_diff'] and round(o['kernel_rel_diff'], 3), o['noise_cov_offdiag_energy_fraction']) for r, o in e['operators'].items()} for s, e in eeg.items()})
    print('MEG:', {s: v['runs_without_operator_dir'] for s, v in meg.items()})


if __name__ == '__main__':
    main()
