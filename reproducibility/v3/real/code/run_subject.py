#!/usr/bin/env python3
"""Per-participant sensor-level analyses (spec §4.4, §4.5). One output file per participant
(checkpointed; skipped if it exists unless --force).

For each data version (olc = overlap-corrected [primary], unc = uncorrected) and sensor type:
  * crossnobis (primary) and correlation (secondary) RDMs for the 31 windows (-200..600 ms);
  * the frozen rank statistic (v3 plan: partial Spearman, frozen covariates) for every model, plain
    Spearman, mutual partialling (v3 plan: A1|cov+B1+A2, B1|cov+A1+A2, A2|cov+A1+B1). Model list,
    per-model distances, windows, covariates and statistic: MODELS_FROZEN.json -> analysis_plan;
On the primary version and primary sensor type (MEG: grad; EEG-only participants: eeg) also:
  * Kendall tau_A for B1; stimulus-label shuffle sanity; repetition curve (k = 2, 4, 8; 20 draws);
    independent-split reliability; baselines (U1-real, F, GFP-RDM, model-feature regression);
    decoding (manner LDA, A1-PC ridge).
Usage: run_subject.py SUBJ [--only-meg|--only-eeg] [--force] [--smoke]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import Provenance, load_config, save_npz, set_single_thread_env, window_indices_inside, windows, write_json  # noqa: E402
import baselines as bl  # noqa: E402
import model_layer as ml  # noqa: E402
import rsa_core as rc  # noqa: E402
import stats_real as st  # noqa: E402


def load_models(cfg):
    """The model npz named by the frozen file in force (MODELS_FROZEN.json -> models_npz; DV-C12)."""
    p = Path(json.loads(ml.frozen_path(cfg).read_text())['models_npz'])
    z = np.load(p, allow_pickle=True)
    return z, p


def model_sets(cfg, z):
    """Rank statistic (frozen plan) for every model with the frozen covariates (ps), without covariates for
    the primary and secondary models (plain), and with mutual partialling (plan mutual_partialling)."""
    ps = ml.stat_for(cfg, z, ml.models(cfg))
    plain = ml.stat_for(cfg, z, ml.models(cfg, 'primary') + ml.models(cfg, 'secondary'), covariates=False)
    mutual = {m: ml.stat_for(cfg, z, [m], extra_covariates=others) for m, others in cfg['rsa']['mutual_partialling'].items()}
    return ps, plain, mutual


def model_distances(cfg):
    """model -> neural distances it is evaluated with (plan)."""
    return {m: list(d['neural_distances']) for m, d in ml.get(cfg)['models'].items()}


def rsa_block(X, mask, wins, ps, plain, mutual, dists=None):
    out = {}
    t = time.time()
    Wm, shrink = rc.whitener(X, mask)
    Xw = rc.apply_whitener(X, Wm)
    cn, nmin = rc.crossnobis_windows(Xw, mask, wins)
    out['time_crossnobis_s'] = time.time() - t
    t = time.time()
    co = rc.correlation_windows(X, mask, wins)
    out['time_correlation_s'] = time.time() - t
    out['lw_shrinkage'] = shrink
    if not (nmin is not None and nmin > 0):  # FIX-2
        raise ValueError(f'crossnobis_min_fold_pairs = {nmin}: a word pair has no cross-validated fold pair')
    out['crossnobis_min_fold_pairs'] = nmin
    def use(m, dname):
        return dists is None or dname in dists[m]
    for dname, D in (('crossnobis', cn), ('correlation', co)):
        out[f'rdm_{dname}'] = D.astype(np.float32)
        for m, v in ps(D, names=[m for m in ps.models if use(m, dname)]).items():
            out[f'prho_{dname}_{m}'] = v
        for m, v in plain(D, names=[m for m in plain.models if use(m, dname)]).items():
            out[f'rho_{dname}_{m}'] = v
        for m, P in mutual.items():
            if use(m, dname):
                out[f'mutual_{dname}_{m}'] = P(D)[m]
    return out, Xw


def crossnobis_subset(X, sub_mask, wins):
    """Crossnobis RDMs from a per-word subset of retained playbacks (FIX-1): whitener from the drawn
    epochs only, per-word-subset estimator (only products of different playbacks). Raises on NaN."""
    keep = np.flatnonzero(sub_mask.any(0))
    Xs, ms = X[:, keep], sub_mask[:, keep]
    Wm, _ = rc.whitener(Xs, ms)
    D, _ = rc.crossnobis_windows_perword(rc.apply_whitener(Xs, Wm), ms, wins)
    return D


def repetition_curve(X, mask, wsub, sub_w, hyp, ps, RC, rng):
    """C5 repetition curve (FIX-1). For each nominal k, every draw takes k retained playbacks per word
    (at the largest k: all retained playbacks, if every word has at least k_max_rule.min_retained).
    A participant enters the k point only if every word has enough retained playbacks.
    hyp = [(hypothesis, model, window indices)] from the frozen plan.
    Returns curve (n_k, n_draws, n_hyp) [one column per hypothesis: its model in its windows], k_used (k or
    0 = excluded), n_valid_draws, per-word count range used."""
    nret = mask.sum(1)
    km = RC['k_max_rule']
    curve = np.full((len(RC['k']), RC['n_draws'], len(hyp)), np.nan)
    used_k = np.zeros(len(RC['k']), int)
    n_valid = np.zeros(len(RC['k']), int)
    cnt = np.zeros((len(RC['k']), 2), int)
    cols = [(m, [sub_w.index(k) for k in idx]) for _, m, idx in hyp]
    names = sorted({m for m, _ in cols})
    for ik, kk in enumerate(RC['k']):
        if kk == km['k']:
            if nret.min() < km['min_retained']:
                continue
            per_word = np.minimum(kk, nret)
        else:
            if nret.min() < kk:
                continue
            per_word = np.full(nret.shape, kk)
        used_k[ik] = kk
        cnt[ik] = [per_word.min(), per_word.max()]
        all_used = np.all(per_word == nret)  # every draw identical: compute once
        for d in range(RC['n_draws']):
            if d > 0 and all_used:
                curve[ik, d] = curve[ik, 0]
            else:
                sub = rc.draw_k_per_word(mask, per_word, rng)
                o = ps(crossnobis_subset(X, sub, wsub), names=names)
                curve[ik, d] = [np.mean(o[m][iw]) for m, iw in cols]
            if not np.all(np.isfinite(curve[ik, d])):
                raise FloatingPointError(f'repetition curve: non-finite value at k={kk}, draw {d}')
            n_valid[ik] += 1
    return curve, used_k, n_valid, cnt


def split_half(X, mask, wins, ps, n_splits, rng):
    """Independent-split reliability (FIX-1): disjoint per-word halves of the retained playbacks
    (floor(n_c/2) each). Skipped (NaN rows, flag False) if any word has fewer than 4 retained."""
    rel_raw = np.full((n_splits, len(wins)), np.nan)
    rel_res = np.full((n_splits, len(wins)), np.nan)
    if mask.sum(1).min() < 4:
        return rel_raw, rel_res, False
    for d in range(n_splits):
        ma, mb = rc.split_halves_per_word(mask, rng)
        Da, Db = crossnobis_subset(X, ma, wins), crossnobis_subset(X, mb, wins)
        ra, rb = rc.rank_rows(Da), rc.rank_rows(Db)
        rel_raw[d] = [np.corrcoef(ra[k], rb[k])[0, 1] for k in range(len(wins))]
        ea, eb = ps.resid_data(Da), ps.resid_data(Db)
        rel_res[d] = [np.corrcoef(ea[k], eb[k])[0, 1] for k in range(len(wins))]
    if not (np.all(np.isfinite(rel_raw)) and np.all(np.isfinite(rel_res))):
        raise FloatingPointError('split-half reliability: non-finite value')
    return rel_raw, rel_res, True


def main():
    set_single_thread_env()
    ap = argparse.ArgumentParser()
    ap.add_argument('subj')
    ap.add_argument('--only-meg', action='store_true')
    ap.add_argument('--only-eeg', action='store_true')
    ap.add_argument('--force', action='store_true')
    ap.add_argument('--smoke', action='store_true', help='grad only, primary version only, with timings')
    ap.add_argument('--epochs-tag', default='')
    ap.add_argument('--out-tag', default='')
    a = ap.parse_args()
    cfg = load_config()
    out_path = Path(cfg['real']) / 'results' / 'subjects' / f'{a.subj}_sensor{a.out_tag}.npz'
    if out_path.exists() and not a.force:
        print('exists, skipping', out_path)
        return
    z, zpath = load_models(cfg)
    ep_path = Path(cfg['real']) / 'cache' / f'{a.subj}_epochs{a.epochs_tag}.npz'
    E = np.load(ep_path, allow_pickle=True)
    prov = Provenance(__file__, inputs=[zpath, ep_path])
    wins = windows(cfg)
    ps, plain, mutual = model_sets(cfg, z)
    dists = model_distances(cfg)
    coh = cfg['cohorts']
    types = []
    if a.subj in coh['meg_sensor'] and not a.only_eeg:
        types += cfg['rsa']['sensor_types_meg']
    if a.subj in coh['eeg_sensor'] and not a.only_meg:
        types += cfg['rsa']['sensor_types_eeg']
    versions = [v for v in ('olc', 'unc') if f'X_grad_{v}' in E.files]
    primary_v = versions[0]
    primary_t = 'grad' if 'grad' in types else 'eeg'
    if a.smoke:
        types, versions = [primary_t], [primary_v]
    res = {}
    timing = {}
    for v in versions:
        for t in types:
            X = E[f'X_{t}_{v}']
            mask = E['mask_meg'] if t != 'eeg' else E['mask_eeg']
            tt = time.time()
            blk, Xw = rsa_block(X, mask, wins, ps, plain, mutual, dists)
            timing[f'rsa_{v}_{t}_s'] = time.time() - tt
            for k, val in blk.items():
                res[f'{v}/{t}/{k}'] = val
            if v != primary_v or t not in ('grad', 'eeg'):
                continue
            pre = f'{v}/{t}'
            # --- Kendall tau_A sensitivity (models whose plan entry lists it; v3 plan: B1, H2) ----------
            tt = time.time()
            Rr = ps.resid_data(blk['rdm_crossnobis'])
            for m in ml.with_sensitivity(cfg, 'kendall_tau_a'):
                res[f'{pre}/tauA_crossnobis_{m}'] = rc.kendall_tau_a_rows(Rr, z[f'rdm_{m}'])
            timing[f'{pre}/tauA_s'] = time.time() - tt
            # --- label shuffle sanity -----------------------------------------------------------------
            tt = time.time()
            rng = np.random.default_rng(cfg['label_shuffle']['seed'])
            n_sh = cfg['label_shuffle']['n_shuffles']
            perms = np.stack([rng.permutation(64) for _ in range(n_sh)])
            idx = rc.perm_index_table(perms)
            D = blk['rdm_crossnobis']
            sh = {m: np.zeros((n_sh, len(wins))) for m in cfg['rsa']['primary_models']}
            for k in range(n_sh):
                o = ps(D[:, idx[k]], names=cfg['rsa']['primary_models'])
                for m in sh:
                    sh[m][k] = o[m]
            for m in sh:
                res[f'{pre}/shuffle_crossnobis_{m}'] = sh[m]
            timing[f'{pre}/label_shuffle_s'] = time.time() - tt
            # --- repetition curve ---------------------------------------------------------------------
            tt = time.time()
            RC = cfg['repetition_curve']
            hyp = [(h, m, window_indices_inside(wins, *w)) for h, m, w in ml.hypotheses(cfg)]
            sub_w = sorted(set().union(*[set(idx) for _, _, idx in hyp]))
            wsub = [wins[k] for k in sub_w]
            rng = np.random.default_rng(RC['seed'] + int(a.subj[1:]))
            if a.smoke:
                RCs = dict(RC, k=[])
            else:
                RCs = RC
            curve, used_k, n_valid, cnt = repetition_curve(X, mask, wsub, sub_w, hyp, ps, RCs, rng)
            res[f'{pre}/repcurve_hyp'] = curve if not a.smoke else np.full((len(RC['k']), RC['n_draws'], len(hyp)), np.nan)
            res[f'{pre}/repcurve_columns'] = np.array([f'{h}:{m}' for h, m, _ in hyp])
            res[f'{pre}/repcurve_k_used'] = used_k if not a.smoke else np.zeros(len(RC['k']), int)
            res[f'{pre}/repcurve_n_valid_draws'] = n_valid if not a.smoke else np.zeros(len(RC['k']), int)
            res[f'{pre}/repcurve_per_word_count_range'] = cnt if not a.smoke else np.zeros((len(RC['k']), 2), int)
            timing[f'{pre}/repetition_curve_s'] = time.time() - tt
            # --- independent-split reliability -----------------------------------------------------------
            tt = time.time()
            nsp = 0 if a.smoke else RC['n_splits_reliability']
            rel_raw, rel_res, ok_sh = split_half(X, mask, wins, ps, nsp, rng)
            res[f'{pre}/splithalf_raw'] = rel_raw
            res[f'{pre}/splithalf_covresid'] = rel_res
            res[f'{pre}/splithalf_computed'] = np.array(ok_sh and nsp > 0)
            timing[f'{pre}/split_half_s'] = time.time() - tt
            # --- baselines and decoding ------------------------------------------------------------------
            tt = time.time()
            Xm = bl.window_means(X, wins)
            res[f'{pre}/u1_real'] = bl.u1_real(Xm, mask, cfg['u1']['n_splits'], cfg['u1']['seed'])
            res[f'{pre}/anova_F'] = bl.anova_f(Xm, mask)
            G = bl.gfp_rdms(X, mask, wins)
            for m, val in ps(G, names=ml.get(cfg)['display_models']).items():
                res[f'{pre}/gfp_prho_{m}'] = val
            timing[f'{pre}/baselines_s'] = time.time() - tt
            tt = time.time()
            Mw = np.einsum('cr,crfw->cfw', mask.astype(float), Xm) / np.maximum(mask.sum(1), 1)[:, None, None]
            dec, finfo = ml.decode(cfg, z, Mw)
            for k, val in dec.items():
                res[f'{pre}/{k}'] = val
            for k, val in finfo.items():
                res[f'{pre}/decoding_info_{k}'] = val
            timing[f'{pre}/decoding_and_regression_s'] = time.time() - tt
            tt = time.time()
            # empirical chance: the same procedure with all targets block-permuted at the word-type level
            dn = cfg['decoding']
            n_null = 0 if a.smoke else dn['null_n_perm']
            perms = st.block_permutations(z['word_type_id'], n_null + 1, dn['null_seed'] + int(a.subj[1:]))[1:]
            nulls = {k: [] for k in dec}
            for pm in perms:
                r_, _ = ml.decode(cfg, z, Mw, dn, perm=pm)
                for k in r_:
                    nulls[k].append(r_[k])
            for k in dec:
                if nulls[k]:
                    Nl = np.array(nulls[k])
                    res[f'{pre}/{k}_null'] = Nl
                    res[f'{pre}/{k}_minus_null'] = dec[k] - Nl.mean(0)
            timing[f'{pre}/decoding_null_s'] = time.time() - tt
    meta = dict(subject=a.subj, versions=versions, types=types, primary_version=primary_v, primary_type=primary_t,
                n_repetitions=int(E['mask_meg'].shape[1]), reps_per_word_meg=E['mask_meg'].sum(1).tolist(),
                reps_per_word_eeg=E['mask_eeg'].sum(1).tolist(),
                windows=[[w['start_ms'], w['stop_ms']] for w in wins], timing_s=timing, smoke=a.smoke,
                analysis_plan=ml.describe(cfg))
    p = prov.finish()
    p['meta'] = meta
    save_npz(out_path, p, **{k.replace('/', '__'): np.asarray(v) for k, v in res.items()})
    write_json(out_path.with_suffix('.json'), dict(meta=meta, provenance=p))
    print(json.dumps(dict(subject=a.subj, timing=timing), indent=1))


if __name__ == '__main__':
    main()
