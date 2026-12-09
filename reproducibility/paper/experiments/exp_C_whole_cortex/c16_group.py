#!/usr/bin/env python3
"""DV-C16 group summaries (estimation only; N = 6 fusion listeners, N = 8 EEG listeners).

For every arm: the per-listener H1 value (A1 mean partial rho over the 5 windows inside 50-200 ms), the group mean,
the PRIMARY 95 % interval mean +/- t(0.975, N-1) SD/sqrt(N) ('t_ci95'; addendum 1, MAJOR-1; the Fig 3d interval),
d_z with the v3 noncentral-t CI (stats_real.dz_ci_noncentral_t, v3 bootstrap fallback), the SECONDARY 95 % percentile
bootstrap CI over listeners ('boot_ci95'; 10,000 resamples; one shared resample-index matrix per cohort, seed
20261601 for the fusion cohort and 20261602 for the EEG cohort, so all arms and differences are resampled together),
and the exact one-sided sign-flip p of the mean over all 2^N patterns (stats_real.signflip_one_sided; descriptive; minimum 1/64 at N = 6,
1/256 at N = 8). Paired differences: per-listener differences, mean, t_ci95 (primary), d_z, bootstrap CI (same
indices; secondary) and the exact two-sided sign-flip p (minimum 2/2^N). No verdict is attached to any number.
Fig 3d: joint-mask arms G, E, GE with t_ci95; G_own, E_own, GE_own go to the supplementary table.
Fusion arms (joint mask): G, E, GE, M, ME; references: G_own, E_own (= v3), GE_own (descriptive).
Fusion differences: GE-G, GE-E, ME-M, ME-GE, M-G.
EEG subsets: E_own (64 channels, = v3), S32, S16; differences S32-E_own, S16-E_own.
Writes real/q2mod/results/c16<tag>/group_c16.json and group_c16_per_listener.npz.
Usage: c16_group.py [--tag _SMOKE] [--base qc/selftest] [--allow-partial]   (--base / --allow-partial only for
smoke and self-test runs; --base is relative to real/q2mod, default results/)
"""
import sys
sys.dont_write_bytecode = True
import argparse  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import q2common as q2  # noqa: E402
q2.setup_v3('v1')
import stats_real as st  # noqa: E402
import fusion_core as fc  # noqa: E402

FUSION = ['E1', 'E9', 'E10', 'E11', 'E13', 'E18']
EEG = ['E1', 'E6', 'E7', 'E9', 'E10', 'E11', 'E13', 'E18']
N_BOOT = 10000
SEED_FUSION = 20261601
SEED_EEG = 20261602
FUSION_ARMS = ['G', 'E', 'GE', 'M', 'ME', 'G_own', 'E_own', 'GE_own']
FUSION_DIFFS = [('GE', 'G'), ('GE', 'E'), ('ME', 'M'), ('ME', 'GE'), ('M', 'G')]
EEG_ARMS = ['E_own', 'S32', 'S16']
EEG_DIFFS = [('S32', 'E_own'), ('S16', 'E_own')]


def interval_block(x, idx):
    ti = fc.t_interval(x)
    out = dict(t_ci95=ti['ci95'], interval_primary='t_ci95', sd=ti['sd'], se=ti['se'], t_crit=ti['t_crit'], df=ti['df'])
    out.update(fc.dz_summary(x))
    out['boot_ci95'] = fc.boot_ci(x, idx)  # secondary
    return out


def summarise(x, idx):
    x = np.asarray(x, float)
    out = dict(per_listener=x.tolist(), mean=float(x.mean()), **interval_block(x, idx))
    if x.size >= 3:
        sf = st.signflip_one_sided(x)
        out.update(signflip_p_one_sided=sf['p_one_sided'], n_signs=sf['n_signs'], min_p=sf['min_p'])
    return out


def summarise_diff(x, idx):
    x = np.asarray(x, float)
    out = dict(per_listener=x.tolist(), mean=float(x.mean()), **interval_block(x, idx))
    if x.size >= 2:
        sf = fc.signflip_two_sided(x)
        out.update(signflip_p_two_sided=sf['p_two_sided'], n_signs=sf['n_signs'], min_p=sf['min_p'])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', default='')
    ap.add_argument('--base', default=None)
    ap.add_argument('--allow-partial', action='store_true')
    a = ap.parse_args()
    d = (q2.Q2 / a.base if a.base else q2.RESULTS) / f'c16{a.tag}'
    out_json = q2.assert_inside_q2(d / 'group_c16.json')
    files = {s: d / f'{s}_c16.npz' for s in sorted(set(FUSION + EEG), key=lambda s: int(s[1:]))}
    missing = [s for s, f in files.items() if not f.exists()]
    if missing and not a.allow_partial:
        raise SystemExit(f'missing per-listener files: {missing}')
    data = {s: np.load(f, allow_pickle=True) for s, f in files.items() if f.exists()}
    prov = q2.Prov(__file__, inputs=[files[s] for s in data])
    res = dict(role='DV-C16 Experiment C: estimation only (no confirmatory test); N = 6 (fusion) and N = 8 (EEG subsets)',
               statistic='A1 partial Spearman (frozen covariates), crossnobis, olc; H1 = mean over the 5 windows inside 50-200 ms',
               n_boot=N_BOOT, seeds=dict(fusion=SEED_FUSION, eeg=SEED_EEG),
               interval_primary='t_ci95 = mean +/- t(0.975, N-1) SD/sqrt(N) (Fig 3d); boot_ci95 = percentile bootstrap (secondary)',
               fig_3d=dict(arms=['G', 'E', 'GE'], interval='t_ci95', epoch_set='joint mask: epochs retained under both the MEG and the EEG rejection',
                           supplementary_table=['G', 'E', 'GE', 'M', 'ME', 'G_own', 'E_own', 'GE_own']))
    arrays = {}
    for label, subs_all, arms, diffs, seed in (('fusion', FUSION, FUSION_ARMS, FUSION_DIFFS, SEED_FUSION),
                                               ('eeg_subsets', EEG, EEG_ARMS, EEG_DIFFS, SEED_EEG)):
        subs = [s for s in subs_all if s in data]
        if not subs:
            continue
        idx = fc.boot_index(len(subs), N_BOOT, seed)
        H = {k: np.array([float(data[s][f'h1__{k}']) for s in subs]) for k in arms}
        sec = dict(subjects=subs, arms={k: summarise(H[k], idx) for k in arms},
                   differences={f'{a_}-{b_}': summarise_diff(H[a_] - H[b_], idx) for a_, b_ in diffs})
        sec['time_course_group_mean'] = {k: np.mean([data[s][f'rho__{k}'] for s in subs], 0).tolist() for k in arms}
        res[label] = sec
        for k in arms:
            arrays[f'{label}__h1__{k}'] = H[k]
            arrays[f'{label}__rho__{k}'] = np.stack([data[s][f'rho__{k}'] for s in subs])
        arrays[f'{label}__subjects'] = np.array(subs)
    # QC roll-up
    qc = {}
    for s, z in data.items():
        m = json.loads(str(z['provenance_json']))['meta']['qc']
        q = {}
        for k in ('reproduce_v3_G_own', 'reproduce_v3_E_own'):
            if k in m:
                q[k] = dict(rho_bitwise_equal=m[k]['rho_bitwise_equal'], rdm_float32_bitwise_equal=m[k]['rdm_float32_bitwise_equal'],
                            rho_max_abs_diff=m[k]['rho_max_abs_diff'])
        if 'fusion_equivalence' in m:
            fe = m['fusion_equivalence']
            q['fusion_equivalence_max_rel'] = max(fe[k]['rdm_max_rel_diff'] for k in ('i_GE_vs_concat', 'i_ME_vs_concat', 'ii_float64_fusion_vs_blockdiag_whitener_joint'))
            q['fusion_equivalence_rho_max_abs'] = max(fe[k]['rho_max_abs_diff'] for k in ('i_GE_vs_concat', 'i_ME_vs_concat', 'ii_float64_fusion_vs_blockdiag_whitener_joint'))
            q['qc_306'] = m['qc_306']
            q['masks'] = m['masks']
            q['joint_mask_meg_epochs_excluded'] = int(m['masks']['n_meg'] - m['masks']['n_joint'])
            q['joint_mask_eeg_epochs_excluded'] = int(m['masks']['n_eeg'] - m['masks']['n_joint'])
        if 'subset_pipeline_64_vs_v3' in m:
            q['subset_pipeline_64_vs_v3_rho_max_abs'] = m['subset_pipeline_64_vs_v3']['rho_max_abs_diff']
        qc[s] = q
    res['qc'] = qc
    res['qc_all_v3_reproductions_bitwise'] = bool(all(v['rho_bitwise_equal'] and v['rdm_float32_bitwise_equal']
                                                      for q in qc.values() for k, v in q.items() if k.startswith('reproduce_v3')))
    p = prov.finish()
    res['provenance'] = p
    q2.save_npz(d / 'group_c16_per_listener.npz', p, **arrays)
    q2.write_json(out_json, res)
    show = {lab: {k: (round(v['mean'], 4), [round(x, 4) for x in v['t_ci95']]) for k, v in res[lab]['arms'].items()}
            for lab in ('fusion', 'eeg_subsets') if lab in res}
    print(json.dumps(dict(summary=show, all_v3_bitwise=res['qc_all_v3_reproductions_bitwise']), indent=1))


if __name__ == '__main__':
    main()
