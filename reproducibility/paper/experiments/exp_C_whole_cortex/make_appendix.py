#!/usr/bin/env python3
"""Freeze the DV-C16 / DV-C17 pre-run appendix: real/q2mod/APPENDIX_DV-C16_C17.json (+ .md5 with the UTC time).

Every definition is read from the code constants, the v3 config or the frozen files; every number is read from a
file the q2mod code wrote (pre-gate QC, smoke and dry runs) or from stored v3 outputs. Nothing is typed in.
Run once, after the code is final and the pre-gate checks have been re-run with it (the appendix records the md5 of
every code file and refuses if a pre-gate output was written by a different code version).
Usage: make_appendix.py
"""
import sys
sys.dont_write_bytecode = True
import json  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import q2common as q2  # noqa: E402
q2.setup_v3('v1')
from common import load_config, window_indices_inside, windows  # noqa: E402  (v3)
import model_layer as ml  # noqa: E402
import c16_subject as cs  # noqa: E402
import c16_group as cg  # noqa: E402
import e17_core as ec  # noqa: E402
import e17_group as eg  # noqa: E402

OUT = q2.Q2 / 'APPENDIX_DV-C16_C17.json'
PLAN_COPY = q2.Q2 / 'qc' / 'inputs' / 'PLAN_v4_update.md'
SMOKE_C = q2.RESULTS / 'c16_SMOKE' / 'E10_c16.json'
DRY_E1 = q2.RESULTS / 'e17_DRYRUN' / 'E10_e17.json'
DRY_E4 = q2.RESULTS / 'e17_DRYRUN4W' / 'E10_e17.json'
DRY_C8 = q2.RESULTS / 'e17_DRYRUN' / 'c8' / 'E10_H_early_A1_r0.json'
TESTS = q2.Q2 / 'qc' / 'tests' / 'test_report.json'
SELFTEST = q2.Q2 / 'qc' / 'tests' / 'selftest_groups.json'
QC_GROUP = q2.Q2 / 'qc' / 'e17_group_code_reproduces_v3.json'
STATUS = {'smoke_c16_E10': 'final_smoke_c16_E10', 'dryrun_e17_sl_E10_1w': 'final_dryrun_e17_sl_E10', 'dryrun_e17_sl_E10_4w': 'dryrun4w_e17_sl_E10',
          'dryrun_e17_c8_E10': 'final_dryrun_e17_c8_E10', 'unit_tests': 'final_unittests', 'selftest_groups': 'final_selftest_groups',
          'qc_e17_group_code': 'final_qc_e17_group_code'}
WORKERS = 6


def jl(p):
    return json.loads(Path(p).read_text())


def status(job):
    p = q2.STATUS / f'DONE_{job}.json'
    if not p.exists():
        raise SystemExit(f'missing {p}')
    d = jl(p)
    return dict(status_file=str(p), exit_code=d['exit_code'], wall_s=float(d['wall_s']), max_rss_bytes=int(d['max_rss_bytes']),
                start=d['start'], end=d['end'])


def drop_self(md5s):
    """Code md5 map without this appendix writer (it computes nothing that enters a result)."""
    return {k: v for k, v in md5s.items() if k != 'make_appendix.py'}


def list_schedule(durations, workers):
    """Wall time of xargs -P workers running jobs in the given order (each job starts when a worker frees)."""
    free = [0.0] * workers
    for d in durations:
        k = int(np.argmin(free))
        free[k] += d
    return max(free)


def main():
    cfg = load_config()
    own_code, v3_code = q2.code_md5()
    wins = windows(cfg)
    hd = ml.hypothesis(cfg, 'H1')
    h1 = window_indices_inside(wins, *hd['window_ms'])
    c4w = window_indices_inside(wins, *cfg['source']['c4_window_ms'])
    wA = window_indices_inside(wins, *ml.model_window(cfg, eg.C8_MODEL))
    ch = jl(cs.CHANNELS)
    fus, eegc = cs.cohorts(cfg)

    # ---- pre-gate outputs must come from the code being frozen ----
    pre = {'smoke_c16_E10': SMOKE_C, 'dryrun_e17_sl_E10_1w': DRY_E1, 'dryrun_e17_c8_E10': DRY_C8, 'unit_tests': TESTS,
           'selftest_groups': SELFTEST, 'qc_e17_group_code': QC_GROUP}
    code_match = {}
    for k, p in pre.items():
        pv = jl(p)['provenance']
        code_match[k] = bool(drop_self(pv['q2mod_code_md5']) == drop_self(own_code) and pv['v3_code_md5'] == v3_code)
    if not all(code_match.values()):
        raise SystemExit(f'pre-gate outputs written by another code version: {code_match}')
    dry4_code = drop_self(jl(DRY_E4)['provenance']['q2mod_code_md5'])

    # ---- C pre-gate numbers ----
    sm = jl(SMOKE_C)['meta']
    smoke = dict(file=str(SMOKE_C), md5=q2.md5_file(SMOKE_C), h1=sm['h1'], qc=sm['qc'], timing_s=sm['timing_s'], status=status(STATUS['smoke_c16_E10']))
    # ---- E pre-gate numbers and timing projection ----
    d1, d4, c8d = jl(DRY_E1)['meta'], jl(DRY_E4)['meta'], jl(DRY_C8)
    t1, t4 = d1['timing_s']['searchlight_s'], d4['timing_s']['searchlight_s']
    n1, n4 = d1['timing_s']['searchlight_n_windows'], d4['timing_s']['searchlight_n_windows']
    b = (t4 - t1) / (n4 - n1)
    a_ = t1 - b * n1
    e10_31 = a_ + b * len(wins)
    v3j = {s: jl(q2.REAL / 'results' / 'subjects' / f'{s}_megsource.json') for s in cfg['cohorts']['meg_source']}
    v3t = {s: d.get('meta', d)['timing_s']['searchlight_s'] for s, d in v3j.items()}
    sl_proj = {s: e10_31 * v3t[s] / v3t['E10'] for s in v3t}
    c8_real = c8d['timing_s']['total'] - c8d['check'].get('m2_s', 0.0)
    n_c8 = len(cfg['c8']['hypotheses']) * cfg['c8']['n_realisations']
    order = ['E2', 'E10', 'E17', 'E3', 'E4', 'E9', 'E14', 'E15', 'E18']
    jobs = [sl_proj[s] for s in order] + [c8_real * n_c8] * len(order)
    timing_E = dict(
        e10_searchlight_s=dict(windows_1=t1, windows_4=t4, linear_fit=dict(intercept_s=a_, per_window_s=b), projected_31_windows=e10_31),
        v3_searchlight_s_31_windows_2_distances=v3t,
        projected_searchlight_s_per_listener=sl_proj,
        c8_s_per_realisation=c8_real, c8_realisations_per_listener=n_c8,
        projected_cpu_s=float(sum(jobs)), projected_wall_s_at_6_workers=list_schedule(jobs, WORKERS),
        note='projection = E10 dry-run timing (linear in windows) scaled by the v3 per-listener searchlight times; '
             'the machine load during the dry runs is in the ps snapshots in real/q2mod/logs/',
        dryrun_status=dict(sl_1w=status(STATUS['dryrun_e17_sl_E10_1w']), sl_4w=status(STATUS['dryrun_e17_sl_E10_4w']),
                           c8=status(STATUS['dryrun_e17_c8_E10'])),
        dryrun_4w_code_files_changed_since=sorted(k for k in set(dry4_code) | set(drop_self(own_code)) if dry4_code.get(k) != own_code.get(k)),
        dryrun_4w_note='the 4-window run (E10, windows 10-13) is used for the timing fit only')
    dry_qc = dict(searchlight_1w=dict(file=str(DRY_E1), md5=q2.md5_file(DRY_E1), qc=d1['qc'], n_vertices_without_data=d1['n_vertices_without_data']),
                  searchlight_4w=dict(file=str(DRY_E4), md5=q2.md5_file(DRY_E4), qc=d4['qc'], n_vertices_without_data=d4['n_vertices_without_data']),
                  c8_r0=dict(file=str(DRY_C8), md5=q2.md5_file(DRY_C8), check=c8d['check'], seed_parts=c8d['seed_parts'], seed_int=c8d['seed_int']))
    tr, stj, qg = jl(TESTS), jl(SELFTEST), jl(QC_GROUP)
    cmd_c = f'touch {q2.Q2}/qc/GATE_C_APPROVED && cd {q2.Q2} && nohup {q2.Q2CODE}/run_c16.sh > {q2.Q2}/logs/driver_c16.log 2>&1 < /dev/null &'
    cmd_e = f'touch {q2.Q2}/qc/GATE_E_APPROVED && cd {q2.Q2} && nohup {q2.Q2CODE}/run_e17.sh > {q2.Q2}/logs/driver_e17.log 2>&1 < /dev/null &'

    app = dict(
        id='APPENDIX_DV-C16_C17',
        role='Frozen pre-run appendix of the v4 real-data Experiments C (DV-C16, MEG+EEG fusion on the story data, estimation '
             'only) and E (DV-C17, whole-cortex MEG source searchlight with the Q4 defaults, supplementary). Written before '
             'any full run; the per-listener C and E outputs do not exist when this file is frozen.',
        plan=dict(file_copy=str(PLAN_COPY), md5=q2.md5_file(PLAN_COPY), sections='1.3 (Fig 3d), 1.6 (Q4 defaults), 3 (rows C and E; fusion definition)'),
        code=dict(q2mod_code_md5=own_code, v3_code_md5_read_only=v3_code, v3_code_dir=str(q2.V3CODE),
                  python=str(q2.R / 'venv' / 'bin' / 'python'), invocation='python -B with PYTHONDONTWRITEBYTECODE=1; BLAS/OMP threads = 1; nice -n 10'),
        analysis_plan_pins=dict(
            C_and_E_searchlight=dict(file=str(q2.PIN_V1), md5=q2.md5_file(q2.PIN_V1), why='byte-identical plan-v1 file used by the v3 stage-2 sensor and source jobs (DV-C12)'),
            E_C8=dict(file=str(q2.PLAN_V2), md5=q2.md5_file(q2.PLAN_V2), why='plan v2, as the v3 C8 run (DV-C14; c8_wb requires it)'),
            models_npz=ml.describe(cfg)),
        data_inputs_md5={str(p): q2.md5_file(p) for p in
                         [q2.REAL / 'cache' / f'{s}_epochs.npz' for s in sorted(set(fus + eegc), key=lambda x: int(x[1:]))]
                         + [q2.REAL / 'results' / 'subjects' / f'{s}_sensor.npz' for s in sorted(set(fus + eegc), key=lambda x: int(x[1:]))]
                         + [q2.REAL / 'results' / 'subjects' / f'{s}_megsource.npz' for s in cfg['cohorts']['meg_source']]
                         + [q2.REAL / 'cache' / f'{s}_megsrc_meta.npz' for s in cfg['cohorts']['meg_source']]
                         + [q2.REAL / 'cache' / f'{s}_megsrc_olc.npy' for s in cfg['cohorts']['meg_source']]
                         + [q2.REAL / 'cache' / 'fsaverage_ico4_geometry.npz', q2.REAL / 'results' / 'group' / 'group_c4.json',
                            q2.REAL / 'results' / 'group' / 'group_c8_wb.json', cs.CHANNELS]},
        experiment_C=dict(
            register='DV-C16',
            status='estimation only: no confirmatory test, no verdict attached to any number',
            data='story data, overlap-corrected (olc) single-playback epochs (real/cache/<S>_epochs.npz: X_grad_olc, X_mag_olc, X_eeg_olc '
                 'in physical units, EEG average-referenced), the v3 per-word retained-playback masks mask_meg / mask_eeg',
            cohorts=dict(fusion=fus, fusion_rule='config cohorts meg_sensor intersect eeg_sensor', eeg_subsets=eegc, eeg_rule='config cohort eeg_sensor'),
            model=cs.MODEL, version=cs.VERSION,
            statistic='partial Spearman rho between the crossnobis RDM (2016 word pairs) and model A1, partialling the 5 frozen '
                      'covariates (ml.stat_for, plan v1); per window; H1 value = mean over the windows inside the H1 window',
            h1=dict(definition=hd, window_index=h1, windows_ms=[[wins[k]['start_ms'], wins[k]['stop_ms']] for k in h1]),
            windows=dict(n=len(wins), ms=[[w['start_ms'], w['stop_ms']] for w in wins], samples_per_window=10),
            crossnobis='v3 rsa_core: LW-shrunk residual covariance (residual = epoch minus its word mean; retained epochs of words '
                       'with >= 2 epochs; all samples), symmetric inverse square root (eigenvalue floor 1e-12 x max), applied in float32; '
                       'window pattern = whitened channels x 10 samples; all ordered playback pairs (p != q) under the mask',
            joint_mask='m_J = mask_meg AND mask_eeg (every fusion arm uses the same epochs, so the distance sum is a joint crossnobis)',
            arms=dict(
                G='gradiometers (204), whitened on m_J, raw crossnobis / (204 x 10)',
                E='EEG (64), whitened on m_J, raw crossnobis / (64 x 10)',
                GE='distance-sum fusion: (raw_G + raw_E) / ((204 + 64) x 10); no per-modality normalisation before the sum',
                M='306-channel MEG block: grad and mag each divided by the RMS of their v3 single-playback residuals on m_J, '
                  'concatenated (grad first), whitened jointly with the v3 LW whitener (grad-mag noise cross-covariance kept); / (306 x 10)',
                ME="pre-declared '306-channel MEG + EEG' fusion: (raw_M + raw_E) / ((306 + 64) x 10)",
                G_own='gradiometers on mask_meg = the stored v3 grad value (reference; must reproduce v3 bitwise)',
                E_own='EEG on mask_eeg = the stored v3 EEG value (reference; must reproduce v3 bitwise; also the 64-channel EEG level)',
                GE_own='(raw_G_own + raw_E_own) / 2680 with each modality on its own v3 mask (descriptive sensitivity)'),
            normalisation_constants=dict(GE='(204 + 64) x 10', ME='(306 + 64) x 10', note='global constants: the partial Spearman rho does not depend on them (unit test)'),
            equivalence_checks=dict(
                i='GE and ME vs the v3 crossnobis of the concatenated, separately whitened blocks (production precision)',
                ii='float64 distance sum vs one block-diagonal whitener applied to the concatenated raw data (machine precision)',
                iii='production (float32 whitening, as v3) vs float64 (descriptive)',
                gate=f'i and ii at <= {cs.FUSION_EQ_TOL} relative RDM difference on every fusion listener (enforced in c16_subject.py)'),
            eeg_subsets=dict(
                rule=ch['rule'], positions=ch['positions'], start_channel=ch['start_channel'],
                channels_32=ch['subsets']['32']['names'], channels_16=ch['subsets']['16']['names'],
                frozen_file=str(cs.CHANNELS), frozen_file_md5=q2.md5_file(cs.CHANNELS),
                pipeline='physical (unwhitened) average-referenced data -> select the k channels -> re-reference to the k-channel average at '
                         'every sample -> v3 LW whitening on mask_eeg -> crossnobis / (k x 10) -> A1 partial rho; S64_qc = the same pipeline '
                         'with all 64 channels (QC against E_own)',
                levels=['E_own (64)', 'S32', 'S16']),
            group=dict(
                n_boot=cg.N_BOOT, seeds=dict(fusion=cg.SEED_FUSION, eeg=cg.SEED_EEG),
                bootstrap='percentile 95 % CI over listeners; one resample-index matrix per cohort (np.random.default_rng(seed).integers(0, N, (n_boot, N))), '
                          'shared by every arm and difference',
                signflip_arms='exact one-sided sign-flip p of the mean over all 2^N patterns (stats_real.signflip_one_sided; min 1/64 at N = 6, 1/256 at N = 8); descriptive',
                signflip_differences='exact two-sided sign-flip p (min 2/2^N); descriptive',
                fusion_arms=cg.FUSION_ARMS, fusion_differences=[f'{x}-{y}' for x, y in cg.FUSION_DIFFS],
                eeg_arms=cg.EEG_ARMS, eeg_differences=[f'{x}-{y}' for x, y in cg.EEG_DIFFS],
                outputs=['real/q2mod/results/c16/<S>_c16.npz/.json', 'real/q2mod/results/c16/group_c16.json', 'real/q2mod/results/c16/group_c16_per_listener.npz']),
            fig_3d_proposal='Fig 3d = joint-mask arms G, E, GE (H1 A1 partial rho): per-listener points, group mean and 95 % bootstrap CI, one axis (plan 1.3); '
                            'M and ME, GE_own and the EEG subsets go to the supplement / text',
            run_qc_required=['reproduce_v3_G_own and reproduce_v3_E_own bitwise (rho and float32 RDM) for every listener',
                             f'fusion equivalence i and ii <= {cs.FUSION_EQ_TOL}',
                             'enforced per listener: on failure the outputs are written as <S>_c16_QCFAIL.* and the job exits 1, '
                             'so the group step stops (missing listener) and FAILED_C is written',
                             'S64_qc vs E_own: reported (float32 rounding only)']),
        experiment_E=dict(
            register='DV-C17',
            status='supplementary re-analysis; the v3 C4 (M2) keeps its pre-specified label; run only after the lead\'s go (after the simulation grid)',
            data='v3 C4 data: olc single-playback MNE source estimates (real/cache/<S>_megsrc_olc.npy), morphed to fsaverage ico4 with the v2 morph '
                 'matrices exactly as run_source.py; 20 mm graph-geodesic neighbourhoods; pattern = neighbourhood vertices x 10 samples',
            cohort=list(cfg['cohorts']['meg_source']),
            methods=dict(M1='correlation RSA (Q4 MEG default; primary for E) = the v3 C4 correlation searchlight (reproduced bitwise)',
                         M2d='crossnobis with diagonal noise normalisation: each vertex divided by sigma_v before the v3 crossnobis; '
                             'sigma_v^2 = mean squared single-playback residual over retained epochs of words with >= 2 epochs and all samples '
                             '(the diagonal of the unshrunk residual covariance; simulation DV-B10 definition). fsaverage vertices without data '
                             'from a listener\'s morph (all-zero, sigma_v = 0; asserted to coincide with empty morph rows) contribute nothing',
                         M2e='crossnobis without noise normalisation (Sigma = I)',
                         M2='full LW normalisation = the pre-specified v3 C4 map; not recomputed (read from group_c4.json as reference)'),
            methods_order=list(ec.METHODS),
            windows=dict(n=len(wins), c4_window_ms=cfg['source']['c4_window_ms'], c4_window_index=c4w),
            models_computed=['A1', 'B1', 'A2'], c4_items=list(cfg['source']['c4_models']) + [f'{x}_minus_{y}' for x, y in cfg['source']['c4_contrasts']],
            c4_tests=dict(definition='per-participant map = mean partial rho over the windows inside the C4 window; two-sided exhaustive sign-flip spatial '
                                     'cluster-mass test on the fsaverage ico4 adjacency (stats_real.cluster_test_graph), |t| > t(0.975, N-1); '
                                     'spatiotemporal test (vertices x 31 windows) secondary; each method x item its own family; p_FWER < 0.05',
                          cluster_config=cfg['cluster']),
            c8=dict(model=eg.C8_MODEL, observed_window_index=wA, config=cfg['c8'],
                    seeds='identical to DV-C14: seed parts (wc_c8, meg, S, H, A1, r<k>) per realisation; bootstrap indices '
                          'default_rng(c8.seed).integers(0, N, (n_boot, N)) as group_c8_wb.json A1',
                    statistic='vertex-wise Pearson r between the group-mean observed A1 map (50-200 ms) and each hypothesis\'s group-mean prediction '
                              '(mean of 10 realisations per participant); 95 % participant-bootstrap CI; bootstrap p_best',
                    note='only A1 (the v3 C8 model with W-B realisations); predictions are computed with M1, M2d and M2e on the same realisations'),
            run_qc_required=['per listener: M1 maps bitwise equal to the stored v3 correlation searchlight (A1, B1, A2); enforced '
                             '(on failure <S>_e17_QCFAIL.*, exit 1, group step stops)',
                             'group: M1 C4 window results equal the v3 correlation C4 entries (sign, size, mass, p_FWER)',
                             'C8: simlib md5 unchanged during the run'],
            outputs=['real/q2mod/results/e17/<S>_e17.npz/.json', 'real/q2mod/results/e17/c8/<S>_<H>_A1_r<k>.npz/.json',
                     'real/q2mod/results/e17/group_e17.json', 'real/q2mod/results/e17/e17_maps.npz']),
        pre_gate=dict(
            code_version_match=code_match,
            unit_tests=dict(file=str(TESTS), md5=q2.md5_file(TESTS), n_pass=tr['n_pass'], n_fail=tr['n_fail'],
                            results={k: dict(status=v['status'], result=v.get('result')) for k, v in tr['tests'].items()}),
            group_selftest=dict(file=str(SELFTEST), md5=q2.md5_file(SELFTEST), all_ok=stj['all_ok'], c16=stj['c16'], e17=stj['e17']),
            e17_group_code_reproduces_v3=dict(file=str(QC_GROUP), md5=q2.md5_file(QC_GROUP), all_equal=qg['all_equal'], checks=qg['checks']),
            smoke_C_E10=smoke,
            dryrun_E=dry_qc),
        timing=dict(C=dict(smoke_E10_wall_s=smoke['status']['wall_s'], smoke_E10_max_rss_bytes=smoke['status']['max_rss_bytes'],
                           n_jobs=len(set(fus + eegc)), workers=WORKERS),
                    E=timing_E),
        launch=dict(
            gate_C='the lead creates the gate file only after the independent checker review',
            command_C=cmd_c, master_status_C=[str(q2.STATUS / 'RUNNING_C'), str(q2.STATUS / 'DONE_C'), str(q2.STATUS / 'FAILED_C')],
            per_job_status='real/q2mod/status/{RUNNING,DONE,FAILED}_<job>.json; logs real/q2mod/logs/<job>.log',
            command_E=cmd_e, master_status_E=[str(q2.STATUS / 'RUNNING_E'), str(q2.STATUS / 'DONE_E'), str(q2.STATUS / 'FAILED_E')],
            worker_cap=WORKERS, niceness=10),
        frozen_utc=q2.utc_now())
    app['provenance'] = q2.Prov(__file__, inputs=[PLAN_COPY, cs.CHANNELS, SMOKE_C, DRY_E1, DRY_E4, DRY_C8, TESTS, SELFTEST, QC_GROUP]).finish()
    if OUT.exists():
        raise SystemExit(f'{OUT} exists (frozen); not overwriting')
    q2.write_json(q2.assert_inside_q2(OUT), app)
    md5 = q2.md5_file(OUT)
    (q2.Q2 / 'APPENDIX_DV-C16_C17.json.md5').write_text(f'{md5}  APPENDIX_DV-C16_C17.json\nfrozen_utc {app["frozen_utc"]}\n')
    print(md5, app['frozen_utc'])
    print(json.dumps(dict(timing_E={k: v for k, v in timing_E.items() if k.startswith('projected') or k.startswith('c8')}, code_match=code_match), indent=1))


if __name__ == '__main__':
    main()
