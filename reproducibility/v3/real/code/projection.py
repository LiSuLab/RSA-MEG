#!/usr/bin/env python3
"""Compute projection (spec §4.6). Reads the measured E9 timings from the smoke result files and status files
and projects CPU time and wall time at config compute.max_workers. Assumptions are stated in the output.
  projection.py        G1 projection -> real/results/g1_projection.json (G1 smoke files)
  projection.py --g2   G2 projection -> real/results/g2_projection.json: stage 1 as run (14 jobs), stages 2-5
                       from the G2 E9 smoke of the fixed, model-layer code (g2ml_* jobs), including the G1-addendum
                       jobs (Fig 3b common metric, sensor extras, source regression map, CTF profile)."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import Provenance, load_config, write_json  # noqa: E402


def wall(status_dir, job):
    """Wall seconds and max RSS bytes of a finished job: from its DONE status file, or (for jobs started before
    launch.sh wrote these fields) from the /usr/bin/time -l lines at the end of logs/<job>.log."""
    d = json.loads((status_dir / f'DONE_{job}.json').read_text())
    if 'wall_s' in d:
        return float(d['wall_s']), int(d['max_rss_bytes'])
    w = rss = None
    for line in (status_dir.parent / 'logs' / f'{job}.log').read_text().splitlines():
        f = line.split()
        if len(f) >= 2 and f[1] == 'real':
            w = float(f[0])
        if line.strip().endswith('maximum resident set size'):
            rss = int(f[0])
    return w, rss


def main():
    cfg = load_config()
    V = Path(cfg['v3'])
    real = Path(cfg['real'])
    st = V / 'status'
    prov = Provenance(__file__)
    coh = cfg['cohorts']
    allp = sorted(set(coh['meg_sensor']) | set(coh['eeg_sensor']), key=lambda s: int(s[1:]))
    smoke = json.loads((real / 'results' / 'smoke_E9.json').read_text())
    sens = json.loads((real / 'results' / 'subjects' / 'E9_sensor_SMOKE.json').read_text())['meta']['timing_s']
    c0 = json.loads((real / 'results' / 'C0_inventory.json').read_text())
    meas = {}
    meas['epochs_E9_s'], meas['epochs_E9_rss'] = wall(st, 'real_smoke_E9_epochs2')
    meas['sensor_E9_s'], meas['sensor_E9_rss'] = wall(st, 'smoke_E9_sensor_final')
    meas['megsource_1window_E9_s'], meas['megsource_rss'] = wall(st, 'smoke_E9_megsource_freeze2')
    meas['eegsource_E9_s'], _ = wall(st, 'smoke_E9_eegsource_freeze2')
    meas['c8_two_realisations_E9_s'], _ = wall(st, 'smoke_E9_c8_freeze2c')
    meas['group_selftest_s'], _ = wall(st, 'group_selftest_final')
    meas['eeg_iso_diag_s'], _ = wall(st, 'eeg_iso_diagnostic')
    meas['example_participant_s'], _ = wall(st, 'example_participant_final')
    meas['sensor_timing_keys'] = sens
    bench = smoke['sl_benchmark']
    meas['searchlight_s_per_centre_31w_both'] = bench['w31_both_s_per_centre']
    c8j = [json.loads(p.read_text()) for p in sorted((real / 'results' / 'c8_smoke').glob('E9_*.json'))]
    meas['c8_s_per_realisation_E9'] = float(np.median([j['elapsed_s'] for j in c8j]))
    # participant-specific scale factors
    # MEG-source playbacks = v3 playbacks of the runs that have a v2 MEG operator
    src_reps = {}
    for s in coh['meg_source']:
        m = c0['members'][s]
        src_reps[s] = int(sum(m['playbacks_per_run'][r] for r in m['v2_meg_source']['runs']))
    e9_reps = src_reps['E9']

    def pair_scale(n):  # ordered cross-validated playback pairs, relative to E9
        return (n * (n - 1)) / (e9_reps * (e9_reps - 1))
    g_null = sens.get('olc/grad/decoding_null_s', 0.0)
    e_null = sens.get('olc/eeg/decoding_null_s', 0.0)
    base = meas['sensor_E9_s'] - g_null - e_null
    cpu = {}
    cpu['stage1_epochs'] = len(allp) * meas['epochs_E9_s']
    per = {}
    for s in allp:
        g = s in coh['meg_sensor']
        e = s in coh['eeg_sensor']
        per[s] = base + (g_null if g else 0.0) + (e_null if e else 0.0)
    cpu['stage2_sensor'] = float(sum(per.values()))
    sl = {s: meas['searchlight_s_per_centre_31w_both'] * bench['n_vertices'] * pair_scale(src_reps[s]) for s in coh['meg_source']}
    cpu['stage2_megsource'] = float(sum(sl.values()) + len(sl) * (meas['megsource_1window_E9_s'] - smoke['source']['timing_s']['searchlight_s']))
    cpu['stage2_eegsource'] = len(coh['eeg_source']) * meas['eegsource_E9_s']
    cpu['stage3_group_example_diag'] = meas['group_selftest_s'] + meas['eeg_iso_diag_s'] + meas['example_participant_s']
    n_c8 = len(coh['meg_source']) * len(cfg['c8']['hypotheses']) * len(cfg['c8']['models']) * cfg['c8']['n_realisations']
    c8 = sum(meas['c8_s_per_realisation_E9'] * (src_reps[s] / e9_reps) for s in coh['meg_source']) * n_c8 / len(coh['meg_source'])
    cpu['stage4_c8'] = float(c8)
    W = cfg['compute']['max_workers']
    longest = {'stage1_epochs': meas['epochs_E9_s'], 'stage2': max(max(per.values()), max(sl.values())),
               'stage3': meas['group_selftest_s'], 'stage4_c8': max(meas['c8_s_per_realisation_E9'] * src_reps[s] / e9_reps for s in coh['meg_source']) * cfg['c8']['n_realisations']}
    wall_s = {'stage1': max(cpu['stage1_epochs'] / W, longest['stage1_epochs']),
              'stage2': max((cpu['stage2_sensor'] + cpu['stage2_megsource'] + cpu['stage2_eegsource']) / W, longest['stage2']),
              'stage3': max(cpu['stage3_group_example_diag'] / W, max(meas['group_selftest_s'], meas['eeg_iso_diag_s'], meas['example_participant_s'])), 'stage4_c8': max(cpu['stage4_c8'] / W, longest['stage4_c8'])}
    tot_cpu_h = sum(cpu.values()) / 3600
    tot_wall_h = sum(wall_s.values()) / 3600
    out = dict(measured_on='E9 (largest data set: 4 runs, 8 playbacks; 4 MEG-source playbacks)', measured=meas,
               source_playbacks_assumed=src_reps,
               assumptions=['epochs: every participant as E9 (upper bound: E9 has the most runs and both source projections)',
                            'sensor: E9 job wall time minus its two decoding nulls, plus the grad null for MEG-sensor members and the EEG null for EEG-sensor members (E9 has 8 playbacks, the maximum)',
                            'searchlight: measured s/centre (31 windows, both distances) x all fsaverage-ico4 centres, scaled by ordered playback pairs n(n-1) relative to E9 (upper bound: the per-centre overhead does not scale)',
                            'C8: measured s/realisation (median of the E9 smoke realisations) scaled linearly by source playbacks relative to E9',
                            'wall = max(CPU / workers, longest single job) per stage, stages sequential'],
               cpu_s=cpu, wall_s=wall_s, total_cpu_h=tot_cpu_h, total_wall_h=tot_wall_h, workers=W,
               budget_h=cfg['compute']['budget_hours'], cut_needed=bool(tot_wall_h > cfg['compute']['budget_hours']),
               peak_rss_gb=dict(epochs=meas['epochs_E9_rss'] / 1e9, sensor=meas['sensor_E9_rss'] / 1e9, megsource=meas['megsource_rss'] / 1e9),
               peak_ram_at_workers_gb=W * meas['epochs_E9_rss'] / 1e9, ram_limit_gb=cfg['compute']['max_ram_gb'])
    out['provenance'] = prov.finish()
    write_json(real / 'results' / 'g1_projection.json', out)
    print(json.dumps({k: out[k] for k in ('cpu_s', 'wall_s', 'total_cpu_h', 'total_wall_h', 'cut_needed', 'peak_rss_gb', 'peak_ram_at_workers_gb', 'source_playbacks_assumed')}, indent=1))


def main_g2():
    cfg = load_config()
    V = Path(cfg['v3'])
    real = Path(cfg['real'])
    st = V / 'status'
    subj = real / 'results' / 'subjects'
    prov = Provenance(__file__)
    coh = cfg['cohorts']
    allp = sorted(set(coh['meg_sensor']) | set(coh['eeg_sensor']), key=lambda s: int(s[1:]))
    c0 = json.loads((real / 'results' / 'C0_inventory.json').read_text())
    prov.add_inputs([real / 'results' / 'C0_inventory.json'])
    meas, cpu, longest = {}, {}, {}
    ep = {p.name[5:-5]: wall(st, p.name[5:-5]) for p in sorted(st.glob('DONE_g2_epochs_*.json'))}
    meas['stage1_epochs_jobs'] = {k: dict(wall_s=v[0], max_rss_gb=v[1] / 1e9) for k, v in ep.items()}
    cpu['stage1_epochs_done'] = float(sum(v[0] for v in ep.values()))
    longest['stage1'] = max(v[0] for v in ep.values())
    for k in ('sensor', 'megsource', 'eegsource', 'sensorextras', 'cm_grad', 'cm_eeg', 'c8'):
        meas[f'{k}_E9_s'], meas[f'{k}_E9_rss'] = wall(st, f'g2ml_E9_{k}')
    sens = json.loads((subj / 'E9_sensor_SMOKE.json').read_text())['meta']['timing_s']
    msrc = json.loads((subj / 'E9_megsource_SMOKE.json').read_text())['meta']['timing_s']
    cmg = json.loads((subj / 'E9_commonmetric_grad_SMOKE.json').read_text())['meta']
    cme = json.loads((subj / 'E9_commonmetric_eeg_SMOKE.json').read_text())['meta']
    c8j = [json.loads(p.read_text()) for p in sorted((real / 'results' / 'c8_smoke_fix7').glob('E9_*.json'))]
    meas.update(sensor_timing_keys=sens, megsource_timing_keys=msrc, cm_grad_s_per_perm=cmg['seconds_per_perm'],
                cm_eeg_s_per_perm=cme['seconds_per_perm'], c8_s_per_realisation_E9=float(np.median([j['elapsed_s'] for j in c8j])))
    src_reps = {}
    for s in coh['meg_source']:
        m = c0['members'][s]
        src_reps[s] = int(sum(m['playbacks_per_run'][r] for r in m['v2_meg_source']['runs']))
    e9 = src_reps['E9']
    g_null = sens.get('olc/grad/decoding_null_s', 0.0)
    e_null = sens.get('olc/eeg/decoding_null_s', 0.0)
    base = meas['sensor_E9_s'] - g_null - e_null
    per = {s: base + (g_null if s in coh['meg_sensor'] else 0.0) + (e_null if s in coh['eeg_sensor'] else 0.0) for s in allp}
    cpu['stage2_sensor'] = float(sum(per.values()))
    n_perm = cfg['fig3b']['n_perm']
    cmj = {**{f'cm_grad_{s}': meas['cm_grad_s_per_perm'] * n_perm + meas['cm_grad_E9_s'] for s in coh['meg_sensor']},
           **{f'cm_eeg_{s}': meas['cm_eeg_s_per_perm'] * n_perm + meas['cm_eeg_E9_s'] for s in coh['eeg_sensor']}}
    cpu['stage2_common_metric'] = float(sum(cmj.values()))
    cpu['stage2_sensorextras'] = len(allp) * meas['sensorextras_E9_s']
    sl_e9 = msrc['searchlight_s']
    rest = meas['megsource_E9_s'] - sl_e9
    ms = {s: sl_e9 * (src_reps[s] * (src_reps[s] - 1)) / (e9 * (e9 - 1)) + rest for s in coh['meg_source']}
    cpu['stage2_megsource'] = float(sum(ms.values()))
    cpu['stage2_eegsource'] = len(coh['eeg_source']) * meas['eegsource_E9_s']
    longest['stage2'] = max(max(per.values()), max(ms.values()), max(cmj.values()))
    g3 = [wall(st, j)[0] for j in ('g2ml_group_selftest', 'eeg_iso_diagnostic', 'example_participant_final') if (st / f'DONE_{j}.json').exists()]
    cpu['stage3_group_example_diag'] = float(sum(g3))
    longest['stage3'] = max(g3) if g3 else 0.0
    n_c8 = len(coh['meg_source']) * len(cfg['c8']['hypotheses']) * len(cfg['c8']['models']) * cfg['c8']['n_realisations']
    cpu['stage4_c8'] = float(sum(meas['c8_s_per_realisation_E9'] * src_reps[s] / e9 for s in coh['meg_source']) * n_c8 / len(coh['meg_source']))
    longest['stage4_c8'] = max(meas['c8_s_per_realisation_E9'] * src_reps[s] / e9 for s in coh['meg_source'])
    W = cfg['compute']['max_workers']
    st2 = sum(v for k, v in cpu.items() if k.startswith('stage2'))
    wall_s = {'stage1_done': max(cpu['stage1_epochs_done'] / W, longest['stage1']), 'stage2': max(st2 / W, longest['stage2']),
              'stage3': max(cpu['stage3_group_example_diag'] / W, longest['stage3']), 'stage4_c8_gated': max(cpu['stage4_c8'] / W, longest['stage4_c8'])}
    rem_cpu = sum(v for k, v in cpu.items() if not k.startswith('stage1'))
    rem_wall = sum(v for k, v in wall_s.items() if not k.startswith('stage1'))
    out = dict(measured_on='E9 smoke of the G2 code (largest data set: 4 runs, 8 playbacks; 4 MEG-source playbacks); stage 1 as run',
               measured=meas, source_playbacks_assumed=src_reps, cpu_s=cpu, wall_s=wall_s, workers=W,
               remaining_cpu_h=rem_cpu / 3600, remaining_wall_h=rem_wall / 3600, stage1_cpu_h=cpu['stage1_epochs_done'] / 3600,
               common_metric_cpu_h=cpu['stage2_common_metric'] / 3600, budget_h=cfg['compute']['budget_hours'],
               assumptions=['sensor: E9 job wall (all types and versions, full repetition curve, split-half, label shuffle, 100-permutation decoding nulls) minus its two decoding nulls, plus the grad null for MEG-sensor members and the EEG null for EEG-sensor members (E9 has 8 playbacks, the maximum: upper bound)',
                            'Fig 3b common metric: measured s/permutation at E9 (20 permutations) x fig3b.n_perm + the observed pass, per cohort member (upper bound)',
                            'MEG source: measured E9 searchlight time scaled by ordered playback pairs n(n-1) relative to E9; the rest of the job (ROI RSA, CTF, CTF profile, morph, source regression map) taken as constant',
                            'sensor extras and EEG source: E9 wall per participant',
                            'C8 (stage 4, gated by FIX-9): measured s/realisation scaled by source playbacks',
                            'wall = max(CPU / workers, longest single job) per stage, stages sequential; stage 5 (C8 group) is part of the group section time'],
               peak_rss_gb={k[:-4]: v / 1e9 for k, v in meas.items() if k.endswith('_rss') and v})
    out['provenance'] = prov.finish()
    write_json(real / 'results' / 'g2_projection.json', out)
    print(json.dumps({k: out[k] for k in ('cpu_s', 'wall_s', 'remaining_cpu_h', 'remaining_wall_h', 'common_metric_cpu_h', 'peak_rss_gb')}, indent=1))


if __name__ == '__main__':
    main_g2() if '--g2' in sys.argv else main()
