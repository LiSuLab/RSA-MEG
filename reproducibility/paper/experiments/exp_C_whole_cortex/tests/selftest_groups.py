#!/usr/bin/env python3
"""Plumbing self-test of the two group scripts on FAKE inputs with known answers (no new RSA result is computed).
All fake inputs and outputs live in real/q2mod/qc/selftest/ (never under results/; addendum 1, MINOR-4).
C16: fake per-listener files (qc/selftest/c16_SELFTEST/) with known H1 values -> c16_group.py --base qc/selftest;
checks means, the primary t-interval (recomputed independently from scipy.special.stdtrit), d_z and its noncentral-t
CI (checked by the defining property nct.cdf(t_obs; N-1, d sqrt(N)) = 0.975 / 0.025 at the bounds), bootstrap CIs, p.
E17: fake per-listener files (qc/selftest/e17_SELFTEST/) built from the STORED v3 searchlight maps (M1 := v3 correlation,
M2d := M2e := v3 crossnobis) and fake C8 realisations (all methods := the stored v3 C8 maps) -> e17_group.py; known
answers: the M1 C4 entries equal the v3 correlation C4, the M2d/M2e C4 entries equal the v3 crossnobis C4, and the
M2d/M2e C8 entries equal the v3 C8 A1 entry. Writes real/q2mod/qc/tests/selftest_groups.json."""
import sys
sys.dont_write_bytecode = True
import json  # noqa: E402
import os  # noqa: E402
import subprocess  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import q2common as q2  # noqa: E402
q2.setup_v3('v1')

PY = str(q2.R / 'venv' / 'bin' / 'python')
BASE = 'qc/selftest'
ENV = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='1', VECLIB_MAXIMUM_THREADS='1')


def run(script, *args):
    r = subprocess.run([PY, '-B', str(q2.Q2CODE / script), *args], env=ENV, capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit(f'{script} failed:\n{r.stdout}\n{r.stderr}')
    return r.stdout


def c16_selftest():
    d = q2.assert_inside_q2(q2.Q2 / BASE / 'c16_SELFTEST')
    d.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    fus, eeg = ['E1', 'E9', 'E10', 'E11', 'E13', 'E18'], ['E1', 'E6', 'E7', 'E9', 'E10', 'E11', 'E13', 'E18']
    truth = {}
    for s in sorted(set(fus + eeg), key=lambda x: int(x[1:])):
        arr = {}
        arms = (['G', 'E', 'GE', 'M', 'ME', 'G_own', 'GE_own'] if s in fus else []) + ['E_own', 'S32', 'S16']
        for k in arms:
            v = float(rng.normal(0.01, 0.01))
            truth[(s, k)] = v
            arr[f'h1__{k}'] = np.array(v)
            arr[f'rho__{k}'] = np.full(31, v)
        qc = {'reproduce_v3_E_own': dict(rho_bitwise_equal=True, rdm_float32_bitwise_equal=True, rho_max_abs_diff=0.0)}
        q2.save_npz(d / f'{s}_c16.npz', dict(meta=dict(qc=qc)), **arr)
    run('c16_group.py', '--tag', '_SELFTEST', '--base', BASE)
    g = json.loads((d / 'group_c16.json').read_text())
    from scipy.special import stdtrit
    from scipy.stats import nct

    def interval_ok(v, x):
        n = x.size
        m, sd = x.mean(), x.std(ddof=1)
        h = stdtrit(n - 1, 0.975) * sd / np.sqrt(n)
        c = [abs(v['t_ci95'][0] - (m - h)) < 1e-12, abs(v['t_ci95'][1] - (m + h)) < 1e-12, v['interval_primary'] == 't_ci95',
             abs(v['d_z'] - m / sd) < 1e-12, v['d_z_ci_method'] == 'noncentral-t inversion',
             v['boot_ci95'][0] <= m <= v['boot_ci95'][1]]
        tobs = m / sd * np.sqrt(n)
        c.append(abs(nct.cdf(tobs, n - 1, v['d_z_ci95'][0] * np.sqrt(n)) - 0.975) < 1e-7)
        c.append(abs(nct.cdf(tobs, n - 1, v['d_z_ci95'][1] * np.sqrt(n)) - 0.025) < 1e-7)
        return c
    ok = []
    for lab, subs in (('fusion', fus), ('eeg_subsets', eeg)):
        for k, v in g[lab]['arms'].items():
            x = np.array([truth[(s, k)] for s in subs])
            ok.append(abs(v['mean'] - x.mean()) < 1e-15 and v['per_listener'] == x.tolist())
            ok.append(v['n_signs'] == 2 ** len(subs))
            ok.extend(interval_ok(v, x))
        for k, v in g[lab]['differences'].items():
            a_, b_ = k.split('-', 1)
            x = np.array([truth[(s, a_)] - truth[(s, b_)] for s in subs])
            ok.append(abs(v['mean'] - x.mean()) < 1e-15)
            ok.extend(interval_ok(v, x))
    ok.append(g['fig_3d']['interval'] == 't_ci95')
    return dict(n_checks=len(ok), all_ok=bool(all(ok)))


def e17_selftest():
    d = q2.assert_inside_q2(q2.Q2 / BASE / 'e17_SELFTEST')
    (d / 'c8').mkdir(parents=True, exist_ok=True)
    subs = ['E2', 'E3', 'E4', 'E9', 'E10', 'E14', 'E15', 'E17', 'E18']
    for s in subs:
        q = np.load(q2.REAL / 'results' / 'subjects' / f'{s}_megsource.npz', allow_pickle=True)
        arr = {}
        for m in ('A1', 'B1', 'A2'):
            arr[f'olc__M1_{m}'] = q[f'olc__searchlight__correlation_{m}']
            arr[f'olc__M2d_{m}'] = q[f'olc__searchlight__crossnobis_{m}']
            arr[f'olc__M2e_{m}'] = q[f'olc__searchlight__crossnobis_{m}']
        q2.save_npz(d / f'{s}_e17.npz', {}, **arr)
        for H in ('H_early', 'H_assoc', 'H_lang', 'H_distr'):
            for k in range(10):
                v = np.load(q2.REAL / 'results' / 'c8_wb' / f'{s}_{H}_A1_r{k}.npy')
                q2.save_npz(d / 'c8' / f'{s}_{H}_A1_r{k}.npz', {}, M1_A1=v, M2d_A1=v, M2e_A1=v)
    run('e17_group.py', '--tag', '_SELFTEST', '--base', BASE)
    g = json.loads((d / 'group_e17.json').read_text())
    v3 = json.loads((q2.REAL / 'results' / 'group' / 'group_c4.json').read_text())
    v3c8 = json.loads((q2.REAL / 'results' / 'group' / 'group_c8_wb.json').read_text())

    def sig(cl):
        return [(c['sign'], c['n_nodes'], round(c['mass'], 9), round(c['p_fwer'], 12)) for c in cl]
    W = '[50, 250]'
    checks = {}
    for name in ('A1', 'B1', 'A1_minus_B1'):
        checks[f'M1_{name}_eq_v3_corr'] = sig(g[f'M1/{name}/window_{W}']['clusters']) == sig(v3[f'correlation/{name}/window_{W}']['clusters'])
        for me in ('M2d', 'M2e'):
            checks[f'{me}_{name}_eq_v3_cn'] = sig(g[f'{me}/{name}/window_{W}']['clusters']) == sig(v3[f'crossnobis/{name}/window_{W}']['clusters'])
            checks[f'{me}_{name}_st_eq_v3_cn'] = sig(g[f'{me}/{name}/spatiotemporal']['clusters'])[:3] == sig(v3[f'crossnobis/{name}/spatiotemporal']['clusters'])[:3]
    checks['group_qc_flags_true'] = all(g['qc'].values())
    for me in ('M2d', 'M2e'):
        checks[f'c8_{me}_eq_v3'] = all(g['c8'][me][h]['r'] == v3c8['A1'][h]['r'] and g['c8'][me][h]['ci95'] == v3c8['A1'][h]['ci95']
                                       and g['c8'][me][h]['p_best_bootstrap'] == v3c8['A1'][h]['p_best_bootstrap']
                                       for h in ('H_early', 'H_assoc', 'H_lang', 'H_distr'))
    return dict(checks=checks, all_ok=bool(all(checks.values())))


if __name__ == '__main__':
    out = dict(time_utc=q2.utc_now(), c16=c16_selftest(), e17=e17_selftest())
    out['all_ok'] = bool(out['c16']['all_ok'] and out['e17']['all_ok'])
    out['provenance'] = q2.Prov(__file__).finish()
    q2.write_json(q2.assert_inside_q2(q2.Q2 / 'qc' / 'tests' / 'selftest_groups.json'), out)
    print(json.dumps({k: v for k, v in out.items() if k != 'provenance'}, indent=1))
    sys.exit(0 if out['all_ok'] else 1)
