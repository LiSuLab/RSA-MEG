#!/usr/bin/env python3
"""Fig 3b common metric (orchestrator G1 addendum C1; pre-specified before stage 2/3 results exist).

For every method a per-participant null-standardised effect z = (obs - mean_null) / sd_null, from
fig3b.n_perm permutations of the stimulus labels within the participant, blocked by word type (types
permuted within multiplicity class, the tokens of a type move together). The SAME permutations are used
for every method. Because a whole-condition relabelling leaves the model-free statistics (U1-real, F)
unchanged, each permutation relabels the epochs independently within every playback (DV-C7): the epoch
of word pi_r(c) in playback r is labelled c. DV-C13: pi_r also preserves the observed presence mask of
playback r (types are exchanged only among types with the same size AND the same number of retained
tokens in r; retained tokens receive retained epochs), so the relabelled mask is the observed mask and
every fold / pair count of the null equals the observed one. Every method is then recomputed exactly as
in the main analysis (same windows, whitening, folds, seeds).

Methods (from MODELS_FROZEN.json -> analysis_plan, model_layer.common_metric_methods; statistic = mean
over the windows of the method's hypothesis; v3 plan: H1 = 50-200 ms for A1-type, H2 = 100-250 ms for
B1-type; the model-free U1 and F in every hypothesis window):
  u1_H1, u1_H2, F_H1, F_H2 (mean over channels), regr_A1_H1, regr_B1_H2, gfp_A1_H1, gfp_B1_H2,
  rsa_crossnobis_A1_H1, rsa_crossnobis_B1_H2, rsa_correlation_A1_H1, rsa_correlation_B1_H2,
  decoding_a1pc_H1, decoding_manner_H2.
Checkpointed every fig3b.checkpoint_every permutations (resumable).
Writes results/subjects/<S>_commonmetric_<type><tag>.npz/.json.
Usage: common_metric.py SUBJ --type grad|eeg [--n-perm N] [--force] [--out-tag X]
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
from run_subject import load_models, model_sets  # noqa: E402

class Stat:
    """All Fig 3b statistics of one (X, mask); methods and windows from the frozen analysis plan."""

    def __init__(self, cfg, z, wins):
        self.cfg, self.z = cfg, z
        self.spec = ml.common_metric_methods(cfg)
        self.methods = [m[0] for m in self.spec]
        hidx = {h: window_indices_inside(wins, *w) for h, _, w in ml.hypotheses(cfg)}
        self.sub_w = sorted(set().union(*[set(v) for v in hidx.values()]))
        self.wsub = [wins[k] for k in self.sub_w]
        self.iw = {h: [self.sub_w.index(k) for k in v] for h, v in hidx.items()}
        self.windows_ms = {h: w for h, _, w in ml.hypotheses(cfg)}
        self.lo = min(w['i0'] for w in self.wsub)
        self.hi = max(w['i1'] for w in self.wsub)
        self.wloc = [dict(w, i0=w['i0'] - self.lo, i1=w['i1'] - self.lo) for w in self.wsub]
        self.ps, _, _ = model_sets(cfg, z)
        self.hmodels = sorted({m for _, m, _ in ml.hypotheses(cfg)})
        dspec = ml.decoding_spec(cfg)
        self.dec_key = dict(dec_continuous=f"{dspec['continuous']['name']}_ridge_r", dec_classes=f"{dspec['classes']['name']}_bacc_minus_chance")

    def __call__(self, X, mask):
        cfg = self.cfg
        Xm = bl.window_means(X, self.wsub)
        u1 = bl.u1_real(Xm, mask, cfg['u1']['n_splits'], cfg['u1']['seed']).mean(0)
        f = bl.anova_f(Xm, mask).mean(0)
        Wm, _ = rc.whitener(X, mask)  # pooled over the whole analysis epoch, as in the main analysis
        Xw = rc.apply_whitener(np.ascontiguousarray(X[..., self.lo:self.hi]), Wm)
        cn, _ = rc.crossnobis_windows(Xw, mask, self.wloc)
        rsa = dict(rsa_crossnobis=self.ps(cn, names=self.hmodels),
                   rsa_correlation=self.ps(rc.correlation_windows(X, mask, self.wsub), names=self.hmodels),
                   gfp=self.ps(bl.gfp_rdms(X, mask, self.wsub), names=self.hmodels))
        m = mask.astype(float)
        Mw = np.einsum('cr,crfw->cfw', m, Xm) / np.maximum(m.sum(1), 1)[:, None, None]
        dec, _ = ml.decode(cfg, self.z, Mw)
        v = np.empty(len(self.spec))
        for i, (name, kind, target, h) in enumerate(self.spec):
            iw = self.iw[h]
            if kind == 'u1':
                v[i] = u1[iw].mean()
            elif kind == 'F':
                v[i] = f[iw].mean()
            elif kind == 'regr':
                v[i] = dec[f'regr_{target}_r'][iw].mean()
            elif kind in rsa:
                v[i] = rsa[kind][target][iw].mean()
            else:
                v[i] = dec[self.dec_key[kind]][iw].mean()
        if not np.all(np.isfinite(v)):
            raise FloatingPointError(f'common metric: non-finite statistic {[k for k, x in zip(self.methods, v) if not np.isfinite(x)]}')
        return v


SCHEME = 'DV-C13'


def playback_permutations(type_id, n_perm, R, seed, mask=None):
    """(n_perm, R, C): one word-type block permutation per playback and permutation.

    mask=None: the DV-C7 draws (st.block_permutations; kept for the tests and the identity check).
    mask (C, R) bool (DV-C13): the permutation of playback r also preserves the presence mask of r. Within
    each multiplicity class, types are exchanged only among types with the same number of retained tokens
    in r; the retained tokens of the label type receive the retained tokens of the source type (random
    order), the rejected ones the rejected ones. Hence mask[P[k, r], r] == mask[:, r] for every k, r.
    Same generator and call order as st.block_permutations, so on a playback whose epochs are all
    retained the draws are those of DV-C7 (identical permutations on a complete mask)."""
    if mask is None:
        P = st.block_permutations(type_id, n_perm * R + 1, seed)[1:]
        return P.reshape(n_perm, R, -1)
    type_id = np.asarray(type_id)
    mask = np.asarray(mask, bool)
    C = type_id.size
    if mask.shape != (C, R):
        raise ValueError(f'mask shape {mask.shape} != ({C}, {R})')
    rng = np.random.default_rng(seed)
    types = np.unique(type_id)
    members = {t: np.flatnonzero(type_id == t) for t in types}
    by_size = {}
    for t in types:
        by_size.setdefault(len(members[t]), []).append(t)
    out = np.empty((n_perm, R, C), dtype=np.int64)
    for k in range(n_perm):
        for r in range(R):
            pres = mask[:, r]
            p = np.empty(C, dtype=np.int64)
            for size, ts in by_size.items():
                strata = {}
                for t in ts:  # first-appearance order: one stratum (= ts) when every token is retained
                    strata.setdefault(int(pres[members[t]].sum()), []).append(t)
                for n_ret, sts in strata.items():
                    shuffled = rng.permutation(sts)
                    for src, dst in zip(sts, shuffled):
                        ms, md = members[src], members[dst]
                        if n_ret in (0, size):
                            p[ms] = rng.permutation(md)
                        else:
                            p[ms[pres[ms]]] = rng.permutation(md[pres[md]])
                            p[ms[~pres[ms]]] = rng.permutation(md[~pres[md]])
            out[k, r] = p
    return out


def check_presence_preserved(perms, mask):
    """Raise unless every relabelled mask equals the observed mask (DV-C13)."""
    cols = np.arange(mask.shape[1])[None, :]
    bad = [k for k in range(perms.shape[0]) if not np.array_equal(mask[perms[k].T, cols], mask)]
    if bad:
        raise ValueError(f'DV-C13: {len(bad)} permutations change the presence mask (first {bad[0]})')


def relabel(X, mask, P):
    """P (R, C): label c in playback r receives the epoch of word P[r, c] (and its retention flag)."""
    rows = P.T  # (C, R)
    cols = np.broadcast_to(np.arange(P.shape[0]), rows.shape)
    return X[rows, cols], mask[rows, cols]


def main():
    set_single_thread_env()
    ap = argparse.ArgumentParser()
    ap.add_argument('subj')
    ap.add_argument('--type', choices=['grad', 'eeg'], required=True)
    ap.add_argument('--n-perm', type=int, default=None)
    ap.add_argument('--force', action='store_true')
    ap.add_argument('--out-tag', default='')
    ap.add_argument('--epochs-tag', default='')
    a = ap.parse_args()
    cfg = load_config()
    fc = cfg['fig3b']
    n_perm = a.n_perm or fc['n_perm']
    out_path = Path(cfg['real']) / 'results' / 'subjects' / f'{a.subj}_commonmetric_{a.type}{a.out_tag}.npz'
    part = out_path.with_name(out_path.name + '.partial.npz')
    if out_path.exists() and not a.force:
        print('exists, skipping', out_path)
        return
    z, zpath = load_models(cfg)
    ep_path = Path(cfg['real']) / 'cache' / f'{a.subj}_epochs{a.epochs_tag}.npz'
    E = np.load(ep_path, allow_pickle=True)
    prov = Provenance(__file__, inputs=[zpath, ep_path])
    X = np.ascontiguousarray(E[f'X_{a.type}_olc'])
    mask = E['mask_meg'] if a.type != 'eeg' else E['mask_eeg']
    wins = windows(cfg)
    stat = Stat(cfg, z, wins)
    METHODS = stat.methods
    seed = fc['seed'] + int(a.subj[1:])
    perms = playback_permutations(z['word_type_id'], n_perm, X.shape[1], seed, mask=mask)
    check_presence_preserved(perms, np.asarray(mask, bool))
    t0 = time.time()
    obs = stat(X, mask)
    t_obs = time.time() - t0
    null = np.full((n_perm, len(METHODS)), np.nan)
    start = 0
    if part.exists() and not a.force:
        q = np.load(part)
        if 'scheme' not in q.files or str(q['scheme']) != SCHEME:
            raise SystemExit(f'{part}: checkpoint written under another permutation scheme; move it aside (DV-C13)')
        if int(q['seed']) == seed and int(q['n_perm']) == n_perm:
            start = int(q['done'])
            null[:start] = q['null'][:start]
            print('resuming at', start, flush=True)
    t1 = time.time()
    for k in range(start, n_perm):
        Xp, mp = relabel(X, mask, perms[k])
        null[k] = stat(Xp, mp)
        if (k + 1) % fc['checkpoint_every'] == 0 or k + 1 == n_perm:
            np.savez(part, null=null, done=k + 1, seed=seed, n_perm=n_perm, scheme=SCHEME)
            print(f'{k + 1}/{n_perm} {time.time() - t1:.0f}s', flush=True)
    st.require_finite(null, 'common-metric null')
    mu, sd = null.mean(0), null.std(0, ddof=1)
    zval = (obs - mu) / sd
    p_perm = (1 + np.sum(null >= obs[None, :] - 1e-12, 0)) / (n_perm + 1)
    meta = dict(subject=a.subj, type=a.type, methods=METHODS, n_perm=n_perm, seed=seed,
                permutation='per-playback word-type block relabelling of the epochs that preserves the observed presence mask (DV-C13; same permutations for every method)',
                permutation_scheme=SCHEME, n_rejected_cells=int((~np.asarray(mask, bool)).sum()),
                windows=stat.windows_ms, analysis_plan=ml.describe(cfg), seconds_observed=t_obs,
                seconds_per_perm=(time.time() - t1) / max(1, n_perm - start),
                z=dict(zip(METHODS, zval.tolist())), observed=dict(zip(METHODS, obs.tolist())))
    p = prov.finish()
    p['meta'] = meta
    save_npz(out_path, p, observed=obs, null=null, null_mean=mu, null_sd=sd, z=zval, p_perm_one_sided=p_perm, methods=np.array(METHODS))
    write_json(out_path.with_suffix('.json'), dict(meta=meta, provenance=p))
    part.unlink(missing_ok=True)
    print(json.dumps(dict(subject=a.subj, type=a.type, z=meta['z'], s_per_perm=meta['seconds_per_perm']), indent=1))


if __name__ == '__main__':
    main()
