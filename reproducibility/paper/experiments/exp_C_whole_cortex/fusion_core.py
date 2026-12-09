"""DV-C16 core functions (pure; unit-tested on toy data in tests/test_q2mod.py).

Crossnobis conventions are the frozen v3 ones (real/code/rsa_core.py): epochs X (C=64, R playbacks, F channels,
T samples), per-word retained-epoch mask (C, R); Ledoit-Wolf residual covariance pooled over all samples and
playbacks (rc.whitener); whitened per-sample patterns concatenated over the window's samples; all ordered pairs of
different playbacks under the mask (rc.crossnobis_from_gram); v3 divides each window's distance by its feature count
F x n_samples (rc.crossnobis_windows(..., n_feat_norm=True)).

Distance-sum fusion (plan v4 section 3, "C 的融合定义"): each block b is whitened on its own (block-diagonal noise
model: cross-covariance between blocks ignored), its crossnobis distance is computed WITHOUT the per-block feature
normalisation (raw = sum over the block's features), the raw distances are added, and the sum is divided once by the
joint feature count sum_b(F_b) x n_samples. Because the crossnobis distance is linear in the cross-fold Gram matrix and
the Gram matrix of concatenated features is the sum of the blocks' Gram matrices, this equals the crossnobis of the
concatenated whitened blocks, i.e. the joint crossnobis under the block-diagonal whitener blkdiag(W_1, ..., W_B).
"""
import numpy as np

import rsa_core as rc


def window_n_samples(wins):
    n = {w['i1'] - w['i0'] for w in wins}
    if len(n) != 1:
        raise ValueError(f'windows of unequal length: {sorted(n)}')
    return n.pop()


def whiten_block(X, mask):
    """v3 whitening of one block: symmetric inverse square root of the LW residual covariance (rc.whitener),
    applied in float32 (rc.apply_whitener). Returns (whitened X, whitener float64, LW shrinkage)."""
    Wm, shrink = rc.whitener(X, mask)
    return rc.apply_whitener(X, Wm), Wm, float(shrink)


def raw_crossnobis(Xw, mask, wins):
    """Crossnobis RDMs (n_win, 2016) WITHOUT the feature normalisation (sum over the block's features)."""
    D, nmin = rc.crossnobis_windows(Xw, mask, wins, n_feat_norm=False)
    return D, nmin


def normalise(D_raw, n_channels, wins):
    """v3 normalisation of a raw crossnobis RDM: divide by n_channels x n_samples (bitwise as v3 does it)."""
    return D_raw / (n_channels * window_n_samples(wins))


def distance_sum(raw_list, n_channels_list, wins):
    """Distance-sum fusion: (sum of the blocks' raw crossnobis distances) / (sum of channels x n_samples)."""
    S = raw_list[0].copy()
    for D in raw_list[1:]:
        S = S + D
    return S / (int(sum(n_channels_list)) * window_n_samples(wins))


def joint_crossnobis_concat(Xw_list, mask, wins):
    """Joint crossnobis of the concatenated, separately whitened blocks (v3 estimator and normalisation)."""
    Xc = np.concatenate(Xw_list, axis=2)
    D, nmin = rc.crossnobis_windows(Xc, mask, wins, n_feat_norm=True)
    return D


def apply_whitener64(X, Wm):
    """Float64 version of rc.apply_whitener (used only for the machine-precision equivalence check)."""
    return np.einsum('gf,crft->crgt', np.asarray(Wm, np.float64), np.asarray(X, np.float64), optimize=True)


def block_diag(mats):
    n = sum(m.shape[0] for m in mats)
    out = np.zeros((n, n))
    i = 0
    for m in mats:
        k = m.shape[0]
        out[i:i + k, i:i + k] = m
        i += k
    return out


def equivalence_check(X_list, mask, wins, W_list):
    """Distance-sum fusion vs the joint crossnobis under the block-diagonal whitener, all in float64:
    (a) fusion from the float64-whitened blocks; (b) one block-diagonal whitener applied to the concatenated raw data,
    then the v3 crossnobis on the joint array. Returns both RDM arrays."""
    raws = []
    for X, W in zip(X_list, W_list):
        D, _ = rc.crossnobis_windows(apply_whitener64(X, W), mask, wins, n_feat_norm=False)
        raws.append(D)
    fused = distance_sum(raws, [X.shape[2] for X in X_list], wins)
    Xj = np.concatenate([np.asarray(X, np.float64) for X in X_list], axis=2)
    Dj, _ = rc.crossnobis_windows(apply_whitener64(Xj, block_diag(W_list)), mask, wins, n_feat_norm=True)
    return fused, Dj


def type_scale(X, mask):
    """RMS of the v3 single-playback residuals of one sensor type (rc.residuals: epoch minus its word mean, retained
    epochs of words with >= 2 epochs, all samples): sqrt(mean residual variance over channels)."""
    Z = rc.residuals(X, mask)
    return float(np.sqrt(np.mean(Z ** 2)))


def meg306_block(Xg, Xm, mask):
    """306-channel MEG block (pre-declared '306 + EEG' arm): gradiometers and magnetometers, each divided by its
    type's residual RMS (so the LW shrinkage target, an isotropic matrix, is defined in standardised units), then
    concatenated (grad first) and whitened jointly with the v3 LW whitener (grad-mag noise cross-covariance kept)."""
    sg, sm = type_scale(Xg, mask), type_scale(Xm, mask)
    X = np.concatenate([Xg / np.float32(sg), Xm / np.float32(sm)], axis=2).astype(np.float32)
    return X, sg, sm


def fps_order(pos, n, start):
    """Farthest-point sampling: start at index `start`, then repeatedly add the point whose minimum Euclidean
    distance to the selected set is largest (ties -> lowest index, np.argmax). Returns n indices in order."""
    pos = np.asarray(pos, float)
    if not 1 <= n <= pos.shape[0]:
        raise ValueError('fps_order: n out of range')
    sel = [int(start)]
    dmin = np.linalg.norm(pos - pos[start], axis=1)
    dmin[start] = -np.inf
    while len(sel) < n:
        j = int(np.argmax(dmin))
        sel.append(j)
        dmin = np.minimum(dmin, np.linalg.norm(pos - pos[j], axis=1))
        dmin[sel] = -np.inf
    return sel


def reref_subset(X, idx):
    """Select EEG channels idx (physical units) and re-reference them to their own average at every sample.
    Zero-filled (rejected) epochs stay zero."""
    Xs = np.asarray(X[:, :, list(idx), :], np.float64)
    return (Xs - Xs.mean(axis=2, keepdims=True)).astype(np.float32)


def h_mean(prho, idx):
    """Hypothesis-window statistic: mean partial rho over the given window indices (v3 rule)."""
    return float(np.mean(np.asarray(prho, float)[list(idx)]))


# ------------------------------------------------------------------------------------------------ group summaries
def boot_index(n, n_boot, seed):
    """One (n_boot, n) resample index matrix (listeners with replacement), shared by every arm and difference."""
    return np.random.default_rng(seed).integers(0, n, size=(n_boot, n))


def boot_ci(x, idx, level=0.95):
    x = np.asarray(x, float)
    m = x[idx].mean(1)
    a = (1 - level) / 2
    return [float(np.percentile(m, 100 * a)), float(np.percentile(m, 100 * (1 - a)))]


def t_interval(x, level=0.95):
    """Primary group interval (DV-C16 addendum 1, MAJOR-1): mean +/- t(1 - a/2, N - 1) x SD / sqrt(N), SD with ddof = 1
    (the v3 estimation interval, stats_real.estimation 'ci95')."""
    from scipy.stats import t as student_t
    x = np.asarray(x, float).ravel()
    n = x.size
    if n < 2:
        raise ValueError('t_interval: N < 2')
    m, sd = float(x.mean()), float(x.std(ddof=1))
    tc = float(student_t.ppf(1 - (1 - level) / 2, n - 1))
    se = sd / np.sqrt(n)
    return dict(ci95=[m - tc * se, m + tc * se], sd=sd, se=float(se), t_crit=tc, df=int(n - 1))


def dz_summary(x, alpha=0.05, n_boot=10000, boot_seed=0):
    """d_z = mean / SD (ddof = 1) with the v3 CI: noncentral-t inversion (stats_real.dz_ci_noncentral_t, called
    directly), else the labelled v3 bootstrap-percentile fallback (stats_real.dz_ci_bootstrap, n_boot, seed 0), exactly
    as stats_real.estimation does it, without estimation's minimum-detectable-effect step (which fails at N = 6)."""
    import stats_real as st
    x = st.require_finite(x, 'dz_summary').ravel()
    n = x.size
    sd = x.std(ddof=1)
    if not sd > 0:
        return dict(d_z=None, d_z_ci95=None, d_z_ci_method='undefined (zero SD)')
    dz = float(x.mean() / sd)
    ci = st.dz_ci_noncentral_t(dz * np.sqrt(n), n, alpha)
    method = 'noncentral-t inversion'
    if ci is None:
        ci = st.dz_ci_bootstrap(x, alpha, n_boot, boot_seed)
        method = f'bootstrap percentile ({n_boot}, seed {boot_seed}); noncentral-t inversion failed'
    return dict(d_z=dz, d_z_ci95=[float(ci[0]), float(ci[1])], d_z_ci_method=method)


def signflip_two_sided(x, max_exhaustive=13):
    """Two-sided exact sign-flip p of the mean (|null| >= |observed|), all 2^N patterns (stats_real.sign_matrix)."""
    import stats_real as st
    x = st.require_finite(x, 'signflip_two_sided').ravel()
    S, kind = st.sign_matrix(x.size, max_exhaustive)
    null = S @ x / x.size
    obs = null[0]
    p = float(np.mean(np.abs(null) >= abs(obs) - 1e-12 * max(1.0, abs(obs))))
    return dict(mean=float(obs), p_two_sided=p, n=int(x.size), n_signs=int(S.shape[0]), kind=kind,
                min_p=float(2.0 / S.shape[0]) if kind == 'exhaustive' else None)
