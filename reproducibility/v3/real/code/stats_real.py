"""Group statistics for W-C (spec §4.4): exact sign-flip tests, two-sided cluster mass,
Freedman-Lane block permutation, noise ceiling, estimation (d_z, CI, MDE)."""
import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from scipy.stats import nct, t as student_t


def require_finite(x, what):
    """FIX-2: every test refuses non-finite input (no silent p = 0, no silently dropped values)."""
    a = np.asarray(x, float)
    if a.size == 0:
        raise ValueError(f'{what}: empty input')
    if not np.all(np.isfinite(a)):
        raise ValueError(f'{what}: {int(np.sum(~np.isfinite(a)))} non-finite value(s) in input of shape {a.shape}')
    return a


def sign_matrix(n, max_exhaustive=13, n_random=10000, seed=0):
    """All 2^n sign vectors (first row = identity) if n <= max_exhaustive, else random."""
    if n <= max_exhaustive:
        k = np.arange(2 ** n)[:, None]
        bits = (k >> np.arange(n)[None, :]) & 1
        S = np.where(bits == 1, -1.0, 1.0)  # row 0 = all +1
        return S, 'exhaustive'
    rng = np.random.default_rng(seed)
    S = rng.choice([-1.0, 1.0], size=(n_random, n))
    S[0] = 1.0
    return S, f'random ({n_random}, seed {seed})'


def signflip_one_sided(x, max_exhaustive=13):
    """One-sided (greater) exact sign-flip test of the mean of x (N,)."""
    x = require_finite(x, 'signflip_one_sided').ravel()
    S, kind = sign_matrix(x.size, max_exhaustive)
    null = S @ x / x.size
    obs = null[0]  # identity row: the observed mean, computed exactly as the null values
    require_finite(null, 'signflip_one_sided null')
    p = float(np.mean(null >= obs - 1e-12 * max(1.0, abs(obs))))
    if p < 1.0 / S.shape[0]:  # cannot happen: the identity row always counts
        raise AssertionError('sign-flip p below 1/n_signs')
    return dict(mean=float(obs), p_one_sided=p, n=int(x.size), n_signs=int(S.shape[0]), kind=kind,
                min_p=float(1.0 / S.shape[0]), test='one-sided exact sign-flip of the mean' if kind == 'exhaustive' else 'one-sided random sign-flip')


def t_from_signs(X, S):
    """X (N, ...) subject data; S (n_perm, N) signs -> t for each permutation (n_perm, ...)."""
    N = X.shape[0]
    Xf = require_finite(X, 't_from_signs').reshape(N, -1)
    m = (S @ Xf) / N
    ss = np.sum(Xf ** 2, axis=0)
    var = (ss[None, :] - N * m ** 2) / (N - 1)
    t = m / np.sqrt(np.maximum(var, 1e-300) / N)
    return t.reshape((S.shape[0],) + X.shape[1:])


def _clusters_1d(tvec, thr):
    out = []
    for sign in (1, -1):
        supra = sign * tvec > thr
        i, n = 0, len(tvec)
        while i < n:
            if supra[i]:
                j = i
                while j + 1 < n and supra[j + 1]:
                    j += 1
                out.append((sign, i, j, float(np.sum(tvec[i:j + 1]))))
                i = j + 1
            else:
                i += 1
    return out


def cluster_test_1d(X, p_thresh=0.05, max_exhaustive=13):
    """Two-sided sign-flip cluster-mass test over windows. X (N, W).
    Cluster-forming threshold |t| > t_{1-p/2, N-1}; positive and negative clusters; the maximum
    |mass| over clusters of either sign in each permutation forms the FWER null."""
    X = require_finite(X, 'cluster_test_1d')
    N, W = X.shape
    if N < 2:
        raise ValueError('cluster_test_1d: N < 2')
    thr = float(student_t.ppf(1 - p_thresh / 2, N - 1))
    S, kind = sign_matrix(N, max_exhaustive)
    T = t_from_signs(X, S)
    null = np.zeros(S.shape[0])
    for k in range(S.shape[0]):
        cl = _clusters_1d(T[k], thr)
        null[k] = max([abs(c[3]) for c in cl], default=0.0)
    cl_obs = _clusters_1d(T[0], thr)
    clusters = [dict(sign='positive' if s > 0 else 'negative', start_win=i, end_win=j, mass=m,
                     p_fwer=float(np.mean(null >= abs(m) - 1e-9))) for s, i, j, m in cl_obs]
    return dict(t=T[0].tolist(), mean=X.mean(0).tolist(), sem=(X.std(0, ddof=1) / np.sqrt(N)).tolist(),
                threshold_t=thr, clusters=clusters, n=N, n_signs=int(S.shape[0]), kind=kind,
                test='two-sided sign-flip cluster mass (max |mass| over positive and negative clusters)')


def cluster_test_graph(X, adjacency, p_thresh=0.05, max_exhaustive=13, extra_axis_adjacent=False):
    """Two-sided sign-flip cluster-mass test on a graph (vertices) or on vertices x windows.
    X (N, V) or (N, V, W). adjacency: scipy sparse (V x V) without self loops.
    For (N, V, W), clusters connect along the graph within a window and between the same vertex in
    adjacent windows."""
    X = require_finite(X, 'cluster_test_graph')
    N = X.shape[0]
    if N < 2:
        raise ValueError('cluster_test_graph: N < 2')
    thr = float(student_t.ppf(1 - p_thresh / 2, N - 1))
    S, kind = sign_matrix(N, max_exhaustive)
    A = sp.csr_matrix(adjacency)
    if X.ndim == 3:
        V, W = X.shape[1:]
        blocks = sp.kron(sp.eye(W), A)
        time_adj = sp.kron(sp.diags([np.ones(W - 1), np.ones(W - 1)], [-1, 1]), sp.eye(V))
        A = sp.csr_matrix(blocks + time_adj)  # node index = w * V + v
        Xf = X.transpose(0, 2, 1).reshape(N, -1)
    else:
        Xf = X

    def masses(t):
        res = []
        for sign in (1, -1):
            idx = np.flatnonzero(sign * t > thr)
            if idx.size == 0:
                continue
            sub = A[idx][:, idx]
            ncomp, lab = connected_components(sub, directed=False)
            m = np.bincount(lab, weights=t[idx], minlength=ncomp)
            for c in range(ncomp):
                res.append((sign, idx[lab == c], float(m[c])))
        return res

    null = np.zeros(S.shape[0])
    T0 = None
    for k in range(S.shape[0]):
        t = t_from_signs(Xf, S[k:k + 1])[0]
        if k == 0:
            T0 = t
        null[k] = max([abs(c[2]) for c in masses(t)], default=0.0)
    obs = masses(T0)
    clusters = [dict(sign='positive' if s > 0 else 'negative', n_nodes=int(ix.size), nodes=ix.tolist(), mass=m,
                     p_fwer=float(np.mean(null >= abs(m) - 1e-9))) for s, ix, m in obs]
    clusters.sort(key=lambda c: c['p_fwer'])
    return dict(t=T0, clusters=clusters, threshold_t=thr, n=N, n_signs=int(S.shape[0]), kind=kind,
                null_max_abs_mass=null)


def block_permutations(type_id, n_perm, seed):
    """Stimulus-level permutations in which the word type is the block: types are permuted only
    among types with the same number of tokens (singletons, pairs, triples), the tokens of a type
    move together (random internal order). Row 0 = identity."""
    rng = np.random.default_rng(seed)
    type_id = np.asarray(type_id)
    types = np.unique(type_id)
    members = {t: np.flatnonzero(type_id == t) for t in types}
    by_size = {}
    for t in types:
        by_size.setdefault(len(members[t]), []).append(t)
    C = type_id.size
    perms = np.empty((n_perm, C), dtype=np.int64)
    perms[0] = np.arange(C)
    for k in range(1, n_perm):
        p = np.empty(C, dtype=np.int64)
        for size, ts in by_size.items():
            shuffled = rng.permutation(ts)
            for src, dst in zip(ts, shuffled):
                p[members[src]] = rng.permutation(members[dst])
        perms[k] = p
    return perms


def freedman_lane_group(resid_data, model_resid, Z, perm_idx, win_sel):
    """Freedman-Lane stimulus permutation of the group-mean partial rho averaged over windows.
    resid_data: (N, W, NP) covariate-residualised data ranks; model_resid: (NP,) residualised model
    ranks; Z: (NP, k) covariate design; perm_idx: (n_perm, NP) RDM index maps (row 0 identity);
    win_sel: window indices averaged. Returns observed statistic, null and one-sided p."""
    require_finite(resid_data, 'freedman_lane_group data')
    require_finite(model_resid, 'freedman_lane_group model')
    pinv = np.linalg.pinv(Z)
    m0 = model_resid - model_resid.mean()
    m0 = m0 / np.linalg.norm(m0)
    E = resid_data[:, win_sel, :]  # (N, w, NP)
    n_perm = perm_idx.shape[0]
    null = np.zeros(n_perm)
    for k in range(n_perm):
        Ep = E[..., perm_idx[k]]
        Ep = Ep - (Ep @ pinv.T) @ Z.T
        Ep = Ep - Ep.mean(-1, keepdims=True)
        r = (Ep @ m0) / (np.linalg.norm(Ep, axis=-1) + 1e-300)
        null[k] = r.mean()
    p = float(np.mean(null >= null[0] - 1e-12))
    return dict(observed=float(null[0]), p_one_sided=p, n_perm=int(n_perm - 1), null=null)


def noise_ceiling(resid_ranks):
    """Nili et al. 2014 noise ceiling on (covariate-residualised) rank RDMs. resid_ranks (N, W, NP).
    Upper: mean_s r(subject s, group mean incl. s); lower: mean_s r(subject s, group mean excl. s)."""
    require_finite(resid_ranks, 'noise_ceiling')
    N = resid_ranks.shape[0]
    tot = resid_ranks.sum(0)

    def r(a, b):
        a0 = a - a.mean(-1, keepdims=True)
        b0 = b - b.mean(-1, keepdims=True)
        return np.sum(a0 * b0, -1) / (np.linalg.norm(a0, axis=-1) * np.linalg.norm(b0, axis=-1) + 1e-300)

    up = np.array([r(resid_ranks[s], tot / N) for s in range(N)])
    lo = np.array([r(resid_ranks[s], (tot - resid_ranks[s]) / (N - 1)) for s in range(N)])
    return dict(upper=up.mean(0), lower=lo.mean(0), upper_per_subject=up, lower_per_subject=lo)


def dz_ci_noncentral_t(tobs, N, alpha=0.05):
    """95% CI of d_z by inverting the noncentral t cdf (FIX-4). The cdf F(t_obs; N-1, nc) decreases in
    nc; the bracket starts at t_obs and is expanded until both ends are finite and the sign changes
    (scipy 1.16.2 returns NaN for the fixed bracket (-50, 50) used before). Returns (lo, hi) or None."""
    from scipy.optimize import brentq
    df = N - 1
    out = []
    for q in (1 - alpha / 2, alpha / 2):  # lower nc bound solves F = 1 - a/2, upper solves F = a/2
        f = lambda nc: float(nct.cdf(tobs, df, nc)) - q  # noqa: E731
        step = 1.0 + abs(tobs) * 0.25
        lo, hi = tobs - step, tobs + step
        ok = False
        for _ in range(60):
            flo, fhi = f(lo), f(hi)
            if np.isfinite(flo) and np.isfinite(fhi) and flo > 0 > fhi:
                ok = True
                break
            if not np.isfinite(flo) or flo <= 0:
                lo -= step
            if not np.isfinite(fhi) or fhi >= 0:
                hi += step
            step *= 1.5
        if not ok:
            return None
        root = brentq(f, lo, hi, xtol=1e-10, rtol=1e-12, maxiter=500)
        out.append(root / np.sqrt(N))
    lo_, hi_ = out
    if not (np.isfinite(lo_) and np.isfinite(hi_) and lo_ <= hi_):
        return None
    return float(lo_), float(hi_)


def dz_ci_bootstrap(x, alpha=0.05, n_boot=10000, seed=0):
    rng = np.random.default_rng(seed)
    x = np.asarray(x, float)
    b = x[rng.integers(0, x.size, size=(n_boot, x.size))]
    sd = b.std(1, ddof=1)
    dz = np.where(sd > 0, b.mean(1) / np.where(sd > 0, sd, 1.0), np.nan)
    dz = dz[np.isfinite(dz)]
    return float(np.percentile(dz, 100 * alpha / 2)), float(np.percentile(dz, 100 * (1 - alpha / 2)))


def estimation(x, alpha=0.05, power=0.8, alpha_mde=0.05, n_boot=10000, boot_seed=0):
    """Estimation summary for EEG (no confirmatory test): mean, t-based 95% CI, d_z with
    noncentral-t 95% CI (bootstrap percentile fallback, labelled), minimum detectable d_z (one-sided,
    alpha_mde, given power) for this N. Raises on non-finite input or a non-finite result (FIX-2/4)."""
    from scipy.optimize import brentq
    x = require_finite(x, 'estimation').ravel()
    N = x.size
    if N < 3:
        raise ValueError('estimation: N < 3')
    m, sd = x.mean(), x.std(ddof=1)
    if not sd > 0:
        raise ValueError('estimation: zero variance')
    se = sd / np.sqrt(N)
    tc = student_t.ppf(1 - alpha / 2, N - 1)
    dz = m / sd
    ci = dz_ci_noncentral_t(dz * np.sqrt(N), N, alpha)
    method = 'noncentral-t inversion'
    if ci is None:
        ci = dz_ci_bootstrap(x, alpha, n_boot, boot_seed)
        method = f'bootstrap percentile ({n_boot}, seed {boot_seed}); noncentral-t inversion failed'
    crit = student_t.ppf(1 - alpha_mde, N - 1)
    mde = brentq(lambda d: (1 - nct.cdf(crit, N - 1, d * np.sqrt(N))) - power, 1e-6, 20)
    out = dict(n=N, mean=float(m), ci95=[float(m - tc * se), float(m + tc * se)], d_z=float(dz),
               d_z_ci95=[float(ci[0]), float(ci[1])], d_z_ci_method=method,
               mde_d_z=float(mde), mde_definition=f'smallest d_z with power {power} for a one-sided t test at alpha {alpha_mde}, N={N}',
               exact_signflip_min_p_one_sided=float(1.0 / 2 ** N))
    require_finite([out['mean'], out['d_z'], *out['ci95'], *out['d_z_ci95'], out['mde_d_z']], 'estimation result')
    return out


def stelzer_group_test(obs, nulls, n_draw, seed):
    """Group permutation test from per-participant permutation nulls (Stelzer et al. 2013; FIX-10).
    obs (N,) observed per-participant statistics; nulls list of (n_perm_s,) per participant. The group
    null takes one null value per participant at random, n_draw times; one-sided p (greater) with the
    observed group mean counted once."""
    obs = require_finite(obs, 'stelzer obs').ravel()
    nl = [require_finite(n_, 'stelzer null').ravel() for n_ in nulls]
    rng = np.random.default_rng(seed)
    g = np.zeros(n_draw)
    for s, n_ in enumerate(nl):
        g += n_[rng.integers(0, n_.size, n_draw)]
    g /= len(nl)
    m = obs.mean()
    p = float((1 + np.sum(g >= m - 1e-12 * max(1.0, abs(m)))) / (n_draw + 1))
    return dict(mean=float(m), p_one_sided=p, n=int(obs.size), n_draw=int(n_draw), seed=int(seed),
                null_mean=float(g.mean()), null_sd=float(g.std()),
                test='Stelzer-type group permutation: one per-participant permutation-null value per participant, averaged; one-sided')
