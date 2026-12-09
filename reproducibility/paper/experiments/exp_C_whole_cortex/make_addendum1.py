#!/usr/bin/env python3
"""Freeze addendum 1 to the DV-C16 / DV-C17 pre-run appendix: real/q2mod/APPENDIX_DV-C16_C17_addendum1.json
(+ .md5 with the UTC time). It answers the gate review CHECK_REAL.md (MAJOR-1, MINOR-1 to MINOR-8), lists every
change with the code files it touched (md5 before = as recorded in the appendix, after = now), records the new code
md5s (the reference verify_code.py checks before any launch), the new pins, and the re-run pre-gate checks.
Every number is read from a file; nothing is typed in. Refuses if the appendix md5 differs from its .md5 file, if any
v3 code file changed, if a re-run pre-gate output was written by other code, or if the addendum already exists.
Usage: make_addendum1.py
"""
import sys
sys.dont_write_bytecode = True
import json  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import q2common as q2  # noqa: E402
q2.setup_v3('v1')
from common import load_config  # noqa: E402  (v3)

APP = q2.Q2 / 'APPENDIX_DV-C16_C17.json'
OUT = q2.Q2 / 'APPENDIX_DV-C16_C17_addendum1.json'
SIM = q2.V / 'sim'
SELF = 'make_addendum1.py'
PRE = dict(unit_tests=q2.Q2 / 'qc' / 'tests' / 'test_report.json', selftest_groups=q2.Q2 / 'qc' / 'tests' / 'selftest_groups.json',
           qc_e17_group_code=q2.Q2 / 'qc' / 'e17_group_code_reproduces_v3.json', smoke_c16_E10=q2.RESULTS / 'c16_SMOKE_A1' / 'E10_c16.json',
           dryrun_e17_sl_E10=q2.RESULTS / 'e17_DRYRUN_A1' / 'E10_e17.json', dryrun_e17_c8_E10=q2.RESULTS / 'e17_DRYRUN_A1' / 'c8' / 'E10_H_early_A1_r0.json')
# the appendix's pre-gate files at fixed paths are overwritten by the re-runs; copies taken before (md5 checked below)
APP_COPIES = q2.Q2 / 'logs' / 'superseded' / 'pregate_for_appendix'
STATUS = dict(unit_tests='a1_unittests', selftest_groups='a1_selftest_groups', qc_e17_group_code='a1_qc_e17_group_code',
              smoke_c16_E10='a1_smoke_c16_E10', dryrun_e17_sl_E10='a1_dryrun_e17_sl_E10', dryrun_e17_c8_E10='a1_dryrun_e17_c8_E10')


def jl(p):
    return json.loads(Path(p).read_text())


def drop_self(m):
    return {k: v for k, v in m.items() if k != SELF}


def status(job):
    d = jl(q2.STATUS / f'DONE_{job}.json')
    return dict(status_file=str(q2.STATUS / f'DONE_{job}.json'), exit_code=d['exit_code'], wall_s=float(d['wall_s']),
                max_rss_bytes=int(d['max_rss_bytes']), start=d['start'], end=d['end'])


def list_schedule(durations, workers):
    free = [0.0] * workers
    for d in durations:
        k = int(np.argmin(free))
        free[k] += d
    return max(free)


def main():
    if OUT.exists():
        raise SystemExit(f'{OUT} exists (frozen); not overwriting')
    md5_app = q2.md5_file(APP)
    if (q2.Q2 / 'APPENDIX_DV-C16_C17.json.md5').read_text().split()[0] != md5_app:
        raise SystemExit('appendix md5 differs from its .md5 file')
    app = jl(APP)
    cfg = load_config()
    own, v3 = q2.code_md5()
    if v3 != app['code']['v3_code_md5_read_only']:
        raise SystemExit('a v3 code file changed since the appendix')
    before = app['code']['q2mod_code_md5']
    code_diff = {f: dict(before=before.get(f), after=own.get(f), status='added' if f not in before else ('removed' if f not in own else 'changed'))
                 for f in sorted(set(before) | set(own)) if before.get(f) != own.get(f)}
    # re-run pre-gate outputs must come from this code
    match = {k: bool(drop_self(jl(p)['provenance']['q2mod_code_md5']) == drop_self(own) and jl(p)['provenance']['v3_code_md5'] == v3)
             for k, p in PRE.items()}
    if not all(match.values()):
        raise SystemExit(f'pre-gate outputs written by other code: {match}')
    tr, stj, qg = jl(PRE['unit_tests']), jl(PRE['selftest_groups']), jl(PRE['qc_e17_group_code'])
    pg = app['pre_gate']
    copies = {}
    for key, name in (('unit_tests', 'test_report.json'), ('group_selftest', 'selftest_groups.json'),
                      ('e17_group_code_reproduces_v3', 'e17_group_code_reproduces_v3.json')):
        c = APP_COPIES / name
        copies[key] = dict(appendix_path=pg[key]['file'], copy=str(c), md5=q2.md5_file(c), equals_appendix_md5=q2.md5_file(c) == pg[key]['md5'])
    if not all(v['equals_appendix_md5'] for v in copies.values()):
        raise SystemExit(f'appendix pre-gate copies do not match the appendix md5s: {copies}')
    sm = jl(PRE['smoke_c16_E10'])['meta']
    d1 = jl(PRE['dryrun_e17_sl_E10'])['meta']
    c8d = jl(PRE['dryrun_e17_c8_E10'])
    # ---- MINOR-1: model npz pins, read from the plan files and verified ----
    pins = {}
    for lab, plan in (('plan_v1_pinned_C_and_E_searchlight', q2.PIN_V1), ('plan_v2_E_C8', q2.PLAN_V2)):
        pj = jl(plan)
        npz = Path(pj['models_npz'])
        m = q2.md5_file(npz)
        if m != pj['models_npz_md5']:
            raise SystemExit(f'{npz} md5 differs from {plan}')
        pins[lab] = dict(plan_file=str(plan), plan_md5=q2.md5_file(plan), models_npz=str(npz), models_npz_md5=m)
    # ---- MINOR-2: C8 simulation inputs ----
    subs = list(cfg['cohorts']['meg_source'])
    c8_inputs = [SIM / 'cache' / f'hm_{s}_meg.npz' for s in subs] + [SIM / 'cache' / 'group.npz', SIM / 'cache' / 'fsbase.npz',
                                                                     SIM / 'results' / 'snr_levels.json']
    simlib = {p.name: q2.md5_file(p) for p in sorted((SIM / 'code' / 'simlib').glob('*.py'))}
    snr = jl(SIM / 'results' / 'snr_levels.json')
    v3c8_json = q2.REAL / 'results' / 'c8_wb' / 'E10_H_early_A1_r0.json'
    v3c8 = jl(v3c8_json)
    level = dict(level='E2 (the middle of the frozen levels E1-E3; config c8.source_energy_level "middle")',
                 Q_nAm_E2_from_snr_levels=float(snr['Q_nAm']['E2']), snr_levels_frozen_utc=snr.get('frozen_utc'),
                 Q_nAm_in_v3_c8_E10_H_early_r0=float(v3c8['Q_nAm']), Q_nAm_in_q2mod_dryrun=float(c8d['Q_nAm']),
                 note='the config c8 text "placeholder_snr_db 0.0" / "placeholder until then" is v3 config wording from before '
                      'the SNR freeze; neither c8_wb.py nor e17_c8.py uses it: both take Q = simlib.api.levels()["Q_nAm"]["E2"], '
                      'read from sim/results/snr_levels.json, as DV-C14')
    if not (level['Q_nAm_E2_from_snr_levels'] == level['Q_nAm_in_v3_c8_E10_H_early_r0'] == level['Q_nAm_in_q2mod_dryrun']):
        raise SystemExit(f'source level differs: {level}')
    simlib_c8 = {f: simlib[f] for f in ('api.py', 'generator.py', 'common.py')}
    if simlib_c8 != v3c8['simlib_md5']:
        raise SystemExit('simlib md5 differs from the v3 C8 run')
    # ---- timing update for E (C8 now checks r0 of every S x H against v3) ----
    tE = app['timing']['E']
    c8_real = c8d['timing_s']['total'] - c8d['check'].get('m2_s', 0.0)
    m2_s = c8d['check']['m2_s']
    n_h, n_r = len(cfg['c8']['hypotheses']), cfg['c8']['n_realisations']
    c8_job = c8_real * n_h * n_r + m2_s * n_h
    order = ['E2', 'E10', 'E17', 'E3', 'E4', 'E9', 'E14', 'E15', 'E18']
    jobs = [tE['projected_searchlight_s_per_listener'][s] for s in order] + [c8_job] * len(order)
    timing_E = dict(c8_s_per_realisation=c8_real, m2_check_s=m2_s, c8_s_per_listener=c8_job,
                    projected_cpu_s=float(sum(jobs)), projected_wall_s_at_6_workers=list_schedule(jobs, 6),
                    searchlight_projection='unchanged from the appendix: e17_subject.py and e17_core.py are unchanged since '
                                           'the appendix (not in code_diff), so its per-listener searchlight projection stands')
    changes = [
        dict(id='MAJOR-1', issue='N = 6 / 8 group interval: the percentile bootstrap under-covers at N = 6',
             change='every arm and every paired difference now reports the t-interval mean +/- t(0.975, N-1) SD/sqrt(N) '
                    '(t_ci95; PRIMARY; the Fig 3d interval; = the v3 estimation interval) and d_z = mean/SD with the v3 '
                    'noncentral-t CI (stats_real.dz_ci_noncentral_t called directly; v3 bootstrap fallback, labelled); the '
                    'percentile bootstrap CI (boot_ci95, 10,000 resamples, seeds 20261601 / 20261602) is kept as SECONDARY. '
                    'The group JSON names the primary interval (interval_primary) and the Fig 3d spec (fig_3d). The group '
                    'self-test checks t_ci95 against an independent computation (scipy.special.stdtrit) at 1e-12 and the d_z '
                    'CI by its defining noncentral-t property; a unit test adds a known answer.',
             files=['fusion_core.py', 'c16_group.py', 'tests/selftest_groups.py', 'tests/test_q2mod.py']),
        dict(id='MINOR-1', issue='appendix models_npz pin pointed at the plan JSON', change='both model npz files pinned (pins below)', files=[SELF]),
        dict(id='MINOR-2', issue='C8 simulation inputs not pinned; misleading placeholder text; --check-m2 off in the full run',
             change='C8 inputs and all simlib md5s pinned (below); source level documented from files (below); e17_c8.py now asserts '
                    'for EVERY realisation, before generating, that seed integer, simlib md5s, Q_nAm, n_reps and number of patch '
                    'sources equal the stored v3 C8 JSON; --check-m2 none|first|all, the full run uses "first" (r0 of every '
                    'S x H recomputes the v3 M2 map and must equal the stored v3 C8 map bitwise); any failed check stops the job',
             files=['e17_c8.py', 'run_e17.sh']),
        dict(id='MINOR-3', issue='drivers did not verify code md5s', change='run_c16.sh / run_e17.sh call verify_code.py after the gate '
             'check: current q2mod and v3 code md5s must equal the latest frozen addendum (this file), whose md5 must equal its '
             '.md5 file; otherwise exit 5 before anything is written. They also refuse (exit 6) while any q2mod RUNNING_ status exists',
             files=['verify_code.py', 'run_c16.sh', 'run_e17.sh']),
        dict(id='MINOR-4', issue='fake self-test outputs under results/', change='the self-test now writes only under '
             'real/q2mod/qc/selftest/ (group scripts take --base); the earlier results/c16_SELFTEST and results/e17_SELFTEST '
             'were moved to real/q2mod/logs/superseded/selftest_results_prev/; results/ holds no fake numbers',
             files=['tests/selftest_groups.py', 'c16_group.py', 'e17_group.py']),
        dict(id='MINOR-5', issue='writing: Fig 3d epoch set', change='note below; c16_group also reports per listener the MEG and EEG '
             'epochs excluded by the joint mask (joint_mask_meg_epochs_excluded / _eeg_) for the legend', files=['c16_group.py']),
        dict(id='MINOR-6', issue='writing: 306 arm', change='note below', files=[]),
        dict(id='MINOR-7', issue='writing: EEG subsets', change='note below', files=[]),
        dict(id='MINOR-8', issue='stale per-job DONE files on a re-run', change='before launching, the drivers move the previous run\'s '
             'master status (DONE_/FAILED_<X>) and the DONE_/FAILED_ files of every job about to be launched (and the group job) '
             'to real/q2mod/logs/superseded/status_<X>_<UTC>/', files=['run_c16.sh', 'run_e17.sh']),
    ]
    add = dict(
        id='APPENDIX_DV-C16_C17_addendum1',
        role='Addendum 1 to the frozen DV-C16/DV-C17 appendix, answering the gate review CHECK_REAL.md (FAIL: 0 BLOCKER, 1 MAJOR, '
             '8 MINOR). Written before any full C or E run. Supersedes the appendix only where stated; everything else stands.',
        base_appendix=dict(file=str(APP), md5=md5_app, frozen_utc=app['frozen_utc']),
        changes=changes,
        code=dict(q2mod_code_md5=own, v3_code_md5_read_only=v3, note='reference for verify_code.py (pre-launch check)'),
        code_diff_vs_appendix=code_diff, v3_code_unchanged=True,
        experiment_C_group_supersedes=dict(
            interval_primary='t_ci95 = mean +/- t(0.975, N-1) x SD / sqrt(N) (SD ddof = 1), for every arm and paired difference',
            d_z='mean / SD with the v3 noncentral-t CI (stats_real.dz_ci_noncentral_t); v3 bootstrap-percentile fallback (labelled)',
            interval_secondary='boot_ci95: percentile bootstrap over listeners, 10,000 resamples, seeds unchanged (fusion 20261601, EEG 20261602)',
            signflip='unchanged (arms one-sided, differences two-sided; exact; descriptive)',
            fig_3d='joint-mask arms G, E, GE: per-listener points, group mean and t_ci95, one axis; legend names the epoch set',
            supplementary_table='G, E, GE, M, ME next to G_own, E_own (= v3) and GE_own, each with t_ci95, d_z and boot_ci95'),
        analysis_plan_pins_supersedes=dict(models_npz=pins, note='replaces appendix analysis_plan_pins.models_npz (which held the plan description)'),
        experiment_E_c8_pins=dict(simlib_md5_all=simlib, simlib_md5_c8_files=simlib_c8, simlib_c8_equals_v3_c8_run=True,
                                  inputs_md5={str(p): q2.md5_file(p) for p in c8_inputs}, source_level=level,
                                  per_realisation_checks='seed_int, simlib_md5, Q_nAm, n_reps, n_patch_gen_sources equal the stored v3 C8 JSON (all 360)',
                                  check_m2='first: r0 of every S x H (36) recomputes the v3 M2 map, bitwise equal to the stored v3 C8 map'),
        writing_notes=dict(
            MINOR_5='Fig 3d legend and Methods name the epoch set: "epochs retained under both the MEG and the EEG rejection '
                    'thresholds" (fewer MEG epochs per listener than in Fig 4; the counts come from group_c16.json qc '
                    'joint_mask_meg_epochs_excluded). G_own, E_own and GE_own appear in the supplementary table next to G, E, GE. '
                    'Fig 3d values are not compared with the Fig 4b per-listener values.',
            MINOR_6='The 306-channel arm (M, ME) is described as the pre-declared alignment with the simulation\'s joint readout; '
                    'no claim that magnetometers add information beyond the gradiometers.',
            MINOR_7='The EEG subsets are "32- and 16-channel subsets of the 64-channel recording" (they inherit the 64-channel '
                    'recording\'s SSP and rejection), not 32- or 16-channel systems.'),
        pre_gate_rerun=dict(
            code_version_match=match,
            unit_tests=dict(file=str(PRE['unit_tests']), md5=q2.md5_file(PRE['unit_tests']), n_pass=tr['n_pass'], n_fail=tr['n_fail'],
                            new_test=tr['tests'].get('test_t_interval_and_dz_known_answer')),
            group_selftest=dict(file=str(PRE['selftest_groups']), md5=q2.md5_file(PRE['selftest_groups']), all_ok=stj['all_ok'],
                                c16=stj['c16'], e17_all_ok=stj['e17']['all_ok'], e17_n_checks=len(stj['e17']['checks'])),
            e17_group_code_reproduces_v3=dict(file=str(PRE['qc_e17_group_code']), md5=q2.md5_file(PRE['qc_e17_group_code']), all_equal=qg['all_equal']),
            smoke_c16_E10=dict(file=str(PRE['smoke_c16_E10']), md5=q2.md5_file(PRE['smoke_c16_E10']), gate=sm['qc']['gate'],
                               reproduce_v3={k: dict(rho_bitwise_equal=sm['qc'][k]['rho_bitwise_equal'], rdm_float32_bitwise_equal=sm['qc'][k]['rdm_float32_bitwise_equal'])
                                             for k in ('reproduce_v3_G_own', 'reproduce_v3_E_own')}, h1=sm['h1']),
            dryrun_e17_sl_E10=dict(file=str(PRE['dryrun_e17_sl_E10']), md5=q2.md5_file(PRE['dryrun_e17_sl_E10']), qc=d1['qc']),
            dryrun_e17_c8_E10=dict(file=str(PRE['dryrun_e17_c8_E10']), md5=q2.md5_file(PRE['dryrun_e17_c8_E10']), check=c8d['check']),
            status={k: status(v) for k, v in STATUS.items()}),
        appendix_pregate_file_copies=dict(copies=copies, note='the appendix-time versions of the three pre-gate files at fixed '
                                          'paths (overwritten by the addendum-1 re-runs); the smoke and dry-run outputs of the appendix '
                                          'are untouched (addendum re-runs use the tags _SMOKE_A1 and _DRYRUN_A1)'),
        timing_E_supersedes=timing_E,
        launch=dict(command_C=app['launch']['command_C'], command_E=app['launch']['command_E'],
                    pre_launch='driver order: gate file (exit 3) -> [C: channel file (exit 4)] -> verify_code.py against this addendum (exit 5) '
                               '-> no RUNNING_ status (exit 6) -> archive previous statuses -> run',
                    master_status_C=app['launch']['master_status_C'], master_status_E=app['launch']['master_status_E']),
        frozen_utc=q2.utc_now())
    add['provenance'] = q2.Prov(__file__, inputs=[APP] + list(PRE.values()) + c8_inputs + [q2.PIN_V1, q2.PLAN_V2, v3c8_json]).finish()
    q2.write_json(q2.assert_inside_q2(OUT), add)
    md5 = q2.md5_file(OUT)
    (q2.Q2 / (OUT.name + '.md5')).write_text(f'{md5}  {OUT.name}\nfrozen_utc {add["frozen_utc"]}\n')
    print(md5, add['frozen_utc'])
    print(json.dumps(dict(code_diff=code_diff, match=match, timing_E=timing_E, level=level), indent=1))


if __name__ == '__main__':
    main()
