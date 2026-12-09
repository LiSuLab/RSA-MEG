#!/usr/bin/env python3
"""DV-C16 (Experiment C), one listener. Story data, overlap-corrected (olc), A1 partial Spearman with the frozen
covariates (v3 plan v1, pinned as in the v3 stage-2 jobs), crossnobis over all ordered playback pairs, the 31 v3
windows; H1 = mean over the 5 windows inside 50-200 ms.

Part F (fusion; listeners with gradiometer MEG and EEG = cohorts meg_sensor & eeg_sensor = E1 E9 E10 E11 E13 E18):
  joint mask m_J = mask_meg & mask_eeg (an epoch enters only if it survives both modalities' rejection, so that every
  arm uses the same epochs and the fusion is a joint crossnobis). Arms on m_J, each block whitened by the v3 LW
  whitener estimated on m_J:
    G    gradiometers (204), normalised by 204 x 10
    E    EEG (64), normalised by 64 x 10
    GE   distance-sum fusion of G and E: (raw_G + raw_E) / ((204 + 64) x 10)
    M    306-channel MEG block (grad and mag, each divided by its residual RMS, whitened jointly), / (306 x 10)
    ME   distance-sum fusion of M and E: (raw_M + raw_E) / ((306 + 64) x 10)   [pre-declared '306 + EEG' arm]
  Reference arms on the v3 own masks (must reproduce the stored v3 values exactly):
    G_own (grad, mask_meg), E_own (EEG, mask_eeg); and GE_own = (raw_G_own + raw_E_own) / 2680 (descriptive).
  Checks: v3 reproduction (RDMs and partial rho vs real/results/subjects/<S>_sensor.npz); fusion equivalence
  (i) GE and ME vs the v3 crossnobis of the concatenated whitened blocks, (ii) float64 distance-sum fusion vs one
  block-diagonal whitener applied to the concatenated raw data; 306 QC (ranks, magnetometer variance explained by
  gradiometers).
Part S (EEG subsets; cohort eeg_sensor = E1 E6 E7 E9 E10 E11 E13 E18): the frozen 32/16-channel lists
  (results/c16/eeg_fps_channels.json); physical data -> select -> re-reference to the subset average -> v3 LW
  whitening on mask_eeg -> crossnobis / (k x 10) -> A1 partial rho. The 64-channel level is E_own (v3); the subset
  pipeline with all 64 channels is a QC check against it.
Writes real/q2mod/results/c16<tag>/<S>_c16.npz + .json.
Usage: c16_subject.py SUBJ [--out-tag _SMOKE] [--force]
"""
import sys
sys.dont_write_bytecode = True
import argparse  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import q2common as q2  # noqa: E402
q2.setup_v3('v1')
from common import load_config, window_indices_inside, windows  # noqa: E402  (v3)
import model_layer as ml  # noqa: E402
import rsa_core as rc  # noqa: E402
from run_subject import load_models  # noqa: E402
import fusion_core as fc  # noqa: E402

EXPECTED_FUSION = ['E1', 'E9', 'E10', 'E11', 'E13', 'E18']
EXPECTED_EEG = ['E1', 'E6', 'E7', 'E9', 'E10', 'E11', 'E13', 'E18']
CHANNELS = q2.RESULTS / 'c16' / 'eeg_fps_channels.json'
MODEL = 'A1'
VERSION = 'olc'
FUSION_EQ_TOL = 1e-12  # gate on the relative RDM difference of equivalence checks i and ii


def cohorts(cfg):
    coh = cfg['cohorts']
    fus = [s for s in coh['meg_sensor'] if s in coh['eeg_sensor']]
    if fus != EXPECTED_FUSION or list(coh['eeg_sensor']) != EXPECTED_EEG:
        raise SystemExit(f'cohort mismatch: fusion {fus}, EEG {coh["eeg_sensor"]}')
    return fus, list(coh['eeg_sensor'])


def arm(X, mask, wins, ps):
    """v3 block: whiten (LW on mask), raw crossnobis, v3 normalisation, A1 partial rho (31 windows)."""
    Xw, W, sh = fc.whiten_block(X, mask)
    raw, nmin = fc.raw_crossnobis(Xw, mask, wins)
    if not nmin > 0:
        raise ValueError('a word pair has no cross-validated fold pair')
    D = fc.normalise(raw, X.shape[2], wins)
    rho = ps(D, names=[MODEL])[MODEL]
    return dict(Xw=Xw, W=W, shrink=sh, raw=raw, D=D, rho=np.asarray(rho, float), nmin=int(nmin), n_ch=int(X.shape[2]))


def rel(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.abs(a - b).max() / max(np.abs(b).max(), 1e-300))


def resid_cov_eig(X, mask):
    Z = rc.residuals(X, mask)
    S = Z.T @ Z / Z.shape[0]
    return np.linalg.eigvalsh(S)[::-1], Z


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('subj')
    ap.add_argument('--out-tag', default='')
    ap.add_argument('--force', action='store_true')
    a = ap.parse_args()
    out_path = q2.assert_inside_q2(q2.RESULTS / f'c16{a.out_tag}' / f'{a.subj}_c16.npz')
    if out_path.exists() and not a.force:
        print('exists, skipping', out_path)
        return
    cfg = load_config()
    fus_coh, eeg_coh = cohorts(cfg)
    if a.subj not in fus_coh and a.subj not in eeg_coh:
        raise SystemExit(f'{a.subj} is in neither the fusion nor the EEG cohort')
    hd = ml.hypothesis(cfg, 'H1')
    if (hd['model'], hd['sensor'], hd['distance'], hd['version']) != (MODEL, 'grad', 'crossnobis', VERSION):
        raise SystemExit(f'H1 definition differs from the expected A1/grad/crossnobis/olc: {hd}')
    wins = windows(cfg)
    h1 = window_indices_inside(wins, *hd['window_ms'])
    if [wins[k]['start_ms'] for k in h1] != [50, 75, 100, 125, 150] or fc.window_n_samples(wins) != 10:
        raise SystemExit('H1 windows / samples per window differ from the frozen definition')
    z, zpath = load_models(cfg)
    ps = ml.stat_for(cfg, z, [MODEL])
    ep_path = q2.REAL / 'cache' / f'{a.subj}_epochs.npz'
    st_path = q2.REAL / 'results' / 'subjects' / f'{a.subj}_sensor.npz'
    prov = q2.Prov(__file__, inputs=[zpath, ep_path, st_path])
    E = np.load(ep_path, allow_pickle=True)
    stored = np.load(st_path, allow_pickle=True)
    res, qc, timing = {}, {}, {}
    mm, me = E['mask_meg'], E['mask_eeg']
    Xe = E[f'X_eeg_{VERSION}']
    t0 = time.time()
    # ---------------- v3 reproduction (own masks) -----------------------------------------------------------------
    own = {}
    for name, X, m, key in (('G_own', E[f'X_grad_{VERSION}'], mm, 'grad'), ('E_own', Xe, me, 'eeg')):
        if key == 'grad' and a.subj not in fus_coh:
            continue
        r = arm(X, m, wins, ps)
        own[name] = r
        s_rho = np.asarray(stored[f'{VERSION}__{key}__prho_crossnobis_{MODEL}'], float)
        s_rdm = np.asarray(stored[f'{VERSION}__{key}__rdm_crossnobis'])
        qc[f'reproduce_v3_{name}'] = dict(
            stored_key=f'{VERSION}__{key}__prho_crossnobis_{MODEL}', rho_bitwise_equal=bool(np.array_equal(r['rho'], s_rho)),
            rho_max_abs_diff=float(np.abs(r['rho'] - s_rho).max()), rdm_float32_bitwise_equal=bool(np.array_equal(r['D'].astype(np.float32), s_rdm)),
            rdm_max_rel_diff=rel(r['D'].astype(np.float32), s_rdm), h1_mine=fc.h_mean(r['rho'], h1), h1_stored=fc.h_mean(s_rho, h1),
            lw_shrinkage=r['shrink'], n_epochs=int(m.sum()))
        res[f'rho__{name}'] = r['rho']
        res[f'rdm__{name}'] = r['D'].astype(np.float32)
        res[f'h1__{name}'] = np.array(fc.h_mean(r['rho'], h1))
    timing['own_s'] = time.time() - t0
    # ---------------- Part F: fusion arms on the joint mask -----------------------------------------------------------
    if a.subj in fus_coh:
        t0 = time.time()
        Xg, Xm = E[f'X_grad_{VERSION}'], E[f'X_mag_{VERSION}']
        nch = dict(grad=Xg.shape[2], mag=Xm.shape[2], eeg=Xe.shape[2])
        if nch != dict(grad=204, mag=102, eeg=64):
            raise SystemExit(f'channel counts {nch} differ from 204/102/64')
        mj = mm & me
        qc['masks'] = dict(n_meg=int(mm.sum()), n_eeg=int(me.sum()), n_joint=int(mj.sum()), eeg_not_in_meg=int((me & ~mm).sum()),
                           min_per_word_joint=int(mj.sum(1).min()), n_playbacks=int(mj.shape[1]))
        G = arm(Xg, mj, wins, ps)
        Ee = arm(Xe, mj, wins, ps)
        X306, sg, sm = fc.meg306_block(Xg, Xm, mj)
        M = arm(X306, mj, wins, ps)
        D_GE = fc.distance_sum([G['raw'], Ee['raw']], [G['n_ch'], Ee['n_ch']], wins)
        D_ME = fc.distance_sum([M['raw'], Ee['raw']], [M['n_ch'], Ee['n_ch']], wins)
        rho_GE = np.asarray(ps(D_GE, names=[MODEL])[MODEL], float)
        rho_ME = np.asarray(ps(D_ME, names=[MODEL])[MODEL], float)
        arms = dict(G=(G['D'], G['rho']), E=(Ee['D'], Ee['rho']), GE=(D_GE, rho_GE), M=(M['D'], M['rho']), ME=(D_ME, rho_ME))
        for k, (D, rho) in arms.items():
            res[f'rho__{k}'] = rho
            res[f'rdm__{k}'] = D.astype(np.float32)
            res[f'h1__{k}'] = np.array(fc.h_mean(rho, h1))
        res['norm_constant__GE'] = np.array((G['n_ch'] + Ee['n_ch']) * 10)
        res['norm_constant__ME'] = np.array((M['n_ch'] + Ee['n_ch']) * 10)
        qc['lw_shrinkage_joint_mask'] = dict(G=G['shrink'], E=Ee['shrink'], M306=M['shrink'])
        qc['meg306_type_scale'] = dict(grad_residual_rms=sg, mag_residual_rms=sm)
        # own-mask distance sum (descriptive sensitivity: each modality on its own v3 mask)
        D_GEo = fc.distance_sum([own['G_own']['raw'], own['E_own']['raw']], [204, 64], wins)
        rho_GEo = np.asarray(ps(D_GEo, names=[MODEL])[MODEL], float)
        res['rho__GE_own'] = rho_GEo
        res['h1__GE_own'] = np.array(fc.h_mean(rho_GEo, h1))
        timing['fusion_arms_s'] = time.time() - t0
        # ---- equivalence checks ----
        t0 = time.time()
        Dj_GE = fc.joint_crossnobis_concat([G['Xw'], Ee['Xw']], mj, wins)
        Dj_ME = fc.joint_crossnobis_concat([M['Xw'], Ee['Xw']], mj, wins)
        rj_GE = np.asarray(ps(Dj_GE, names=[MODEL])[MODEL], float)
        rj_ME = np.asarray(ps(Dj_ME, names=[MODEL])[MODEL], float)
        f64, j64 = fc.equivalence_check([Xg, Xe], mj, wins, [G['W'], Ee['W']])
        r_f64 = np.asarray(ps(f64, names=[MODEL])[MODEL], float)
        r_j64 = np.asarray(ps(j64, names=[MODEL])[MODEL], float)
        qc['fusion_equivalence'] = dict(
            definition='distance-sum fusion = (raw_a + raw_b) / ((F_a + F_b) x 10); joint = v3 crossnobis of the concatenated '
                       'whitened blocks (= joint crossnobis under the block-diagonal whitener)',
            i_GE_vs_concat=dict(rdm_max_rel_diff=rel(D_GE, Dj_GE), rho_max_abs_diff=float(np.abs(rho_GE - rj_GE).max())),
            i_ME_vs_concat=dict(rdm_max_rel_diff=rel(D_ME, Dj_ME), rho_max_abs_diff=float(np.abs(rho_ME - rj_ME).max())),
            ii_float64_fusion_vs_blockdiag_whitener_joint=dict(rdm_max_rel_diff=rel(f64, j64), rho_max_abs_diff=float(np.abs(r_f64 - r_j64).max())),
            iii_production_float32_whitening_vs_float64=dict(rdm_max_rel_diff=rel(D_GE, f64), rho_max_abs_diff=float(np.abs(rho_GE - r_f64).max()),
                                                             note='production applies the whitener in float32 (rc.apply_whitener), as v3'),
            machine_epsilon_float64=float(np.finfo(np.float64).eps))
        timing['equivalence_s'] = time.time() - t0
        # ---- 306 QC: ranks and redundancy after SSS ----
        t0 = time.time()
        eg, Zg = resid_cov_eig(Xg, mj)
        em, Zm = resid_cov_eig(Xm, mj)
        e3, _ = resid_cov_eig(X306, mj)
        ee, _ = resid_cov_eig(Xe, mj)
        coef, *_ = np.linalg.lstsq(Zg, Zm, rcond=None)
        r2 = 1.0 - float(np.sum((Zm - Zg @ coef) ** 2) / np.sum(Zm ** 2))
        rank = lambda e, tol: int(np.sum(e > tol * e[0]))  # noqa: E731
        ncomp = lambda e: int(np.searchsorted(np.cumsum(e) / np.sum(e), 0.999) + 1)  # noqa: E731
        qc['qc_306'] = {'rank_tol_1e-8': dict(grad=rank(eg, 1e-8), mag=rank(em, 1e-8), meg306=rank(e3, 1e-8), eeg=rank(ee, 1e-8)),
                        'rank_tol_1e-12': dict(grad=rank(eg, 1e-12), mag=rank(em, 1e-12), meg306=rank(e3, 1e-12), eeg=rank(ee, 1e-12)),
                        'n_components_99.9pct_variance': dict(grad=ncomp(eg), mag=ncomp(em), meg306=ncomp(e3), eeg=ncomp(ee)),
                        'mag_residual_variance_explained_by_grad_R2': r2,
                        'note': 'residual covariance (unshrunk) of the joint-mask single-playback residuals; descriptive QC'}
        res['eig__grad'], res['eig__mag'], res['eig__meg306'], res['eig__eeg'] = eg, em, e3, ee
        timing['qc306_s'] = time.time() - t0
        del Zg, Zm
    # ---------------- Part S: EEG subsets -----------------------------------------------------------------------------
    if a.subj in eeg_coh:
        t0 = time.time()
        ch = json.loads(CHANNELS.read_text())
        prov.add(CHANNELS)
        names = [str(c) for c in E['ch_eeg']]
        if names != ch['channel_names_all']:
            raise SystemExit('EEG channel order differs from the frozen channel file')
        for k in ('32', '16', '64'):
            idx = ch['subsets'][k]['indices'] if k != '64' else list(range(64))
            Xs = fc.reref_subset(Xe, idx)
            r = arm(Xs, me, wins, ps)
            tag = f'S{k}' if k != '64' else 'S64_qc'
            res[f'rho__{tag}'] = r['rho']
            res[f'h1__{tag}'] = np.array(fc.h_mean(r['rho'], h1))
            res[f'rdm__{tag}'] = r['D'].astype(np.float32)
            qc[f'subset_{k}'] = dict(n_channels=len(idx), lw_shrinkage=r['shrink'], channels=[names[i] for i in idx] if k != '64' else 'all')
        qc['subset_pipeline_64_vs_v3'] = dict(rho_max_abs_diff=float(np.abs(res['rho__S64_qc'] - own['E_own']['rho']).max()),
                                             note='re-referencing 64 average-referenced channels to their own average is a no-op up to float32 rounding')
        timing['subsets_s'] = time.time() - t0
    # ---------------- QC gate: v3 reproduction bitwise; fusion equivalence i and ii at machine precision ----------------
    gate = []
    for name in ('G_own', 'E_own'):
        q = qc.get(f'reproduce_v3_{name}')
        if q is not None and not (q['rho_bitwise_equal'] and q['rdm_float32_bitwise_equal']):
            gate.append(f'{name}: stored v3 values not reproduced bitwise')
    if 'fusion_equivalence' in qc:
        for k in ('i_GE_vs_concat', 'i_ME_vs_concat', 'ii_float64_fusion_vs_blockdiag_whitener_joint'):
            if not qc['fusion_equivalence'][k]['rdm_max_rel_diff'] <= FUSION_EQ_TOL:
                gate.append(f'fusion equivalence {k} above {FUSION_EQ_TOL}')
    qc['gate'] = dict(failures=gate, fusion_eq_tol=FUSION_EQ_TOL)
    if gate:  # keep the outputs for diagnosis under another name; the listener counts as not done
        out_path = out_path.with_name(out_path.stem + '_QCFAIL.npz')
    meta = dict(subject=a.subj, in_fusion_cohort=a.subj in fus_coh, in_eeg_cohort=a.subj in eeg_coh, model=MODEL, version=VERSION,
                h1_windows=[[wins[k]['start_ms'], wins[k]['stop_ms']] for k in h1], h1_window_index=h1,
                windows=[[w['start_ms'], w['stop_ms']] for w in wins], analysis_plan=ml.describe(cfg), timing_s=timing, qc=qc,
                h1={k[4:]: float(v) for k, v in res.items() if k.startswith('h1__')})
    p = prov.finish()
    p['meta'] = meta
    q2.write_json(out_path.with_suffix('.json'), dict(meta=meta, provenance=p))
    q2.save_npz(out_path, p, **res)  # written last: its existence marks a finished listener (re-runs skip it)
    print(json.dumps(dict(subject=a.subj, h1=meta['h1'], timing=timing, gate_failures=gate), indent=1))
    if gate:
        raise SystemExit(f'QC gate failed: {gate}')


if __name__ == '__main__':
    main()
