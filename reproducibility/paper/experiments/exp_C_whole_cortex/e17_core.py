"""DV-C17 (Experiment E) core: whole-cortex source searchlight with the Q4 RSA variants, in the v3 C4 frame.

Patterns, neighbourhoods, masks, windows and the rank statistic are those of the v3 C4 searchlight
(real/code/run_source.searchlight): fsaverage ico4 data, 20 mm graph-geodesic neighbourhoods, the neighbourhood's
vertices x the 10 samples of each 50-ms window, per-word retained-playback masks, frozen partial Spearman.
  M1  correlation RSA: 1 - Pearson r between the playback-averaged word patterns (rc.correlation_windows; this is the
      v3 C4 'correlation' searchlight, reproduced bitwise).
  M2d crossnobis, diagonal noise normalisation: every vertex divided by its residual SD sigma_v before the v3
      crossnobis (rc.crossnobis_windows); sigma_v^2 = mean squared single-playback residual (epoch minus its word mean,
      retained epochs of words with >= 2 epochs, all samples) = the diagonal of the unshrunk covariance from which the
      v3 searchlight's Ledoit-Wolf estimate starts (simulation DV-B10 definition: Sigma = diag of the residual covariance).
      The few fsaverage vertices that receive no data from a listener's morph matrix (all-zero, sigma_v = 0) contribute
      nothing to M2d (as to M2e).
  M2e crossnobis without noise normalisation (Sigma = I): the v3 crossnobis on the unwhitened patterns.
  (M2, full LW normalisation per searchlight, is the pre-specified v3 C4 map and is not recomputed here.)
"""
import time

import numpy as np

import rsa_core as rc

METHODS = ('M1', 'M2d', 'M2e')


def residual_sd(F, mask):
    """sigma_v per vertex (float64), computed per word to avoid materialising the residual matrix. The word means and
    residuals are formed in float32 exactly as in run_source.searchlight, then squared and summed in float64."""
    m = mask.astype(np.float32)
    n_c = m.sum(1)
    mean = np.einsum('cr,crvt->cvt', m, F) / np.maximum(n_c, 1)[:, None, None]
    keep = mask & (n_c >= 2)[:, None]
    ss = np.zeros(F.shape[2])
    n = 0
    for c in range(F.shape[0]):
        rr = np.flatnonzero(keep[c])
        if rr.size == 0:
            continue
        Zc = (F[c, rr] - mean[c][None]).astype(np.float64)
        ss += np.einsum('kvt,kvt->v', Zc, Zc)
        n += rr.size * F.shape[3]
    sd = np.sqrt(ss / n)
    if not np.all(np.isfinite(sd)):
        raise FloatingPointError('residual_sd: non-finite residual SD')
    return sd, n


def searchlight_variants(F, mask, wins, nbrs, ps, models, sigma, methods=METHODS, centres=None, log_every=500):
    """F (C, R, V, T) float32 on fsaverage. Returns {f'{method}_{model}': (V, W) float32}; NaN for centres not run."""
    C, R, V, T = F.shape
    centres = np.arange(V) if centres is None else np.asarray(centres)
    out = {f'{me}_{mm}': np.full((V, len(wins)), np.nan, np.float32) for me in methods for mm in models}
    Fd = None
    if 'M2d' in methods:  # vertices without data (sigma_v = 0, all-zero data) contribute 0, as with the simulation's 1/max(var, 1e-300)
        Fd = np.zeros_like(F)
        np.divide(F, sigma.astype(np.float32)[None, None, :, None], out=Fd, where=(sigma > 0)[None, None, :, None])
    t0 = time.time()
    for k, v in enumerate(centres):
        nb = nbrs[v]
        Fv = F[:, :, nb, :]
        if 'M1' in methods:
            co = rc.correlation_windows(Fv, mask, wins)
            for mm, val in ps(co, names=list(models)).items():
                out[f'M1_{mm}'][v] = val
        if 'M2e' in methods:
            cn, _ = rc.crossnobis_windows(Fv, mask, wins)
            for mm, val in ps(cn, names=list(models)).items():
                out[f'M2e_{mm}'][v] = val
        if 'M2d' in methods:
            cn, _ = rc.crossnobis_windows(Fd[:, :, nb, :], mask, wins)
            for mm, val in ps(cn, names=list(models)).items():
                out[f'M2d_{mm}'][v] = val
        if log_every and (k + 1) % log_every == 0:
            print(f'  searchlight {k + 1}/{len(centres)} {time.time() - t0:.1f}s', flush=True)
    return out


# ------------------------------------------------------------------------------------------------ group functions
def c4_item_test(A3, adjacency, c4w, thr, max_exhaustive, spatiotemporal=True):
    """The v3 C4 tests for one item (group_real.c4_section): A3 (N, V, W) per-participant maps (float32 as stored);
    window-mean map over c4w (mean in the stored dtype, as v3) -> two-sided exhaustive sign-flip spatial cluster mass;
    and the spatiotemporal test on (N, V, W) (secondary). Returns (window result, spatiotemporal result or None, Xw)."""
    import stats_real as st
    Xw = A3[:, :, c4w].mean(2)
    r = st.cluster_test_graph(Xw, adjacency, thr, max_exhaustive)
    r2 = None
    if spatiotemporal:
        r2 = st.cluster_test_graph(A3, adjacency, thr, max_exhaustive)
        r2.pop('t')
        r2.pop('null_max_abs_mass')
    return r, r2, Xw


def c8_boot_index(seed, n_subj, n_boot):
    """The v3 C8 bootstrap indices for the first C8 model (A1): default_rng(c8.seed).integers(0, N, (n_boot, N))."""
    return np.random.default_rng(seed).integers(0, n_subj, size=(n_boot, n_subj))


def c8_score(Obs, pred, boot):
    """c8_wb_group statistic: vertex-wise Pearson r between the group-mean observed map and each hypothesis's
    group-mean prediction; percentile 95 % CI over participant resamples `boot`; bootstrap probability of being best."""
    import stats_real as st
    out, rb_all = {}, {}
    for H, P in pred.items():
        st.require_finite(P, f'C8 prediction {H}')
        r_obs = float(np.corrcoef(Obs.mean(0), P.mean(0))[0, 1])
        rb = np.array([np.corrcoef(Obs[b].mean(0), P[b].mean(0))[0, 1] for b in boot])
        rb_all[H] = rb
        out[H] = dict(r=r_obs, ci95=np.percentile(rb, [2.5, 97.5]).tolist(), n_boot=int(boot.shape[0]))
    Rb = np.stack([rb_all[h] for h in pred])
    for i, h in enumerate(pred):
        out[h]['p_best_bootstrap'] = float(np.mean(np.argmax(Rb, 0) == i))
    out['best'] = max(pred, key=lambda h: out[h]['r'])
    return out
