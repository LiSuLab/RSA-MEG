"""Core RSA computations for W-C (vectorised; no statistics here).

Conventions
-----------
* Epoch tensors: X with shape (C=64 conditions, R repetitions, F channels/sources, T samples),
  float32; mask with shape (C, R) bool (True = epoch retained). Missing cells are zeros.
* RDM vectors: upper triangle in numpy.triu_indices(64, 1) order (2016 pairs).
* Ranks: average ranks for ties (scipy.stats.rankdata, method='average').
"""
import numpy as np
from scipy.stats import rankdata

C = 64
IU = np.triu_indices(C, 1)
NP = IU[0].size


# ----------------------------------------------------------------------------------------------
# noise covariance and whitening
# ----------------------------------------------------------------------------------------------
def ledoit_wolf(Z):
    """Ledoit-Wolf shrunk covariance of rows of Z (n x p), Z already centred.
    Same estimator as sklearn.covariance.ledoit_wolf (assume_centered=True)."""
    n, p = Z.shape
    S = (Z.T @ Z) / n
    mu = np.trace(S) / p
    d2 = np.sum((S - mu * np.eye(p)) ** 2) / p
    # b2 = (1/n^2) sum_k ||z_k z_k^T - S||_F^2 / p, computed without forming n outer products
    z2 = np.sum(Z ** 2, axis=1)
    b2 = (np.sum(z2 ** 2) / n - np.sum(S ** 2)) / (n * p)
    b2 = min(b2, d2)
    shrink = 0.0 if d2 == 0 else b2 / d2
    return (1.0 - shrink) * S + shrink * mu * np.eye(p), float(shrink)


def residuals(X, mask):
    """Single-epoch residuals (epoch minus its condition mean over retained repetitions).
    Returns array (n_vectors, F) pooled over retained epochs and samples; conditions with <2 epochs skipped."""
    m = mask.astype(X.dtype)
    n_c = m.sum(1)  # (C,)
    mean = np.einsum('cr,crft->cft', m, X) / np.maximum(n_c, 1)[:, None, None]
    keep = (mask & (n_c >= 2)[:, None])
    res = (X - mean[:, None]) [keep]  # (n_epochs, F, T)
    return np.ascontiguousarray(res.transpose(0, 2, 1).reshape(-1, X.shape[2]), dtype=np.float64)


def whitener(X, mask):
    """Symmetric inverse square root of the LW residual covariance (pooled over all samples)."""
    Z = residuals(X, mask)
    S, shrink = ledoit_wolf(Z)
    w, V = np.linalg.eigh(S)
    w = np.maximum(w, w.max() * 1e-12)
    return (V / np.sqrt(w)) @ V.T, shrink


def apply_whitener(X, Wm):
    """X (C,R,F,T) -> whitened (C,R,F,T)."""
    return np.einsum('gf,crft->crgt', Wm.astype(np.float32), X, optimize=True)


# ----------------------------------------------------------------------------------------------
# distances
# ----------------------------------------------------------------------------------------------
def crossnobis_from_gram(G, mask):
    """G: (R, R, C, C) cross-fold inner products G[a,b,i,j] = <x_ia, x_jb>.
    Returns crossnobis RDM vector averaging over ordered fold pairs a != b in which both
    conditions are present in both folds."""
    R = G.shape[0]
    M = mask.T.astype(np.float64)  # (R, C)
    Q = M[:, None, :] * M[None, :, :]  # (R, R, C) q_ab[i] = m_ai m_bi
    Q[np.arange(R), np.arange(R)] = 0.0
    diag = np.einsum('abii->abi', G)
    t1 = np.einsum('abi,abj->ij', Q * diag, Q)
    t3 = np.einsum('abi,abj,abij->ij', Q, Q, G)
    num = t1 + t1.T - t3 - t3.T
    den = np.einsum('abi,abj->ij', Q, Q)
    with np.errstate(invalid='ignore', divide='ignore'):
        D = num / den
    return D[IU], den[IU]


def crossnobis_windows(Xw, mask, wins, n_feat_norm=True):
    """Xw: whitened epochs (C,R,F,T). Returns (n_win, NP) crossnobis RDMs and min pair counts.
    The window pattern is the concatenation of the per-sample whitened patterns (spatiotemporal
    crossnobis with a block-diagonal spatial noise model)."""
    Cn, R, F, T = Xw.shape
    out = np.empty((len(wins), NP))
    nmin = None
    for k, w in enumerate(wins):
        Y = Xw[:, :, :, w['i0']:w['i1']].transpose(1, 0, 2, 3).reshape(R * Cn, -1).astype(np.float64)
        G = (Y @ Y.T).reshape(R, Cn, R, Cn).transpose(0, 2, 1, 3)
        d, den = crossnobis_from_gram(G, mask)
        if n_feat_norm:
            d = d / Y.shape[1]
        out[k] = d
        nmin = int(den.min()) if nmin is None else min(nmin, int(den.min()))
    if nmin is not None and nmin <= 0:  # FIX-2: a word pair without any cross-validated fold pair
        raise ValueError('crossnobis_windows: a word pair has no ordered fold pair with both words present')
    return out, nmin


def crossnobis_from_gram_perword(G, mask):
    """Crossnobis for per-word playback subsets (repetition curve and split-half, FIX-1).
    G: (R, R, C, C) with R = playbacks; mask (C, R): the playbacks drawn for each word.
    D_ij = A_i + A_j - B_ij - B_ji with
      A_i  = mean over ordered playback pairs a != b (both drawn for i) of <x_ia, x_ib>,
      B_ij = mean over ordered playback pairs a != b (a drawn for i, b drawn for j) of <x_ia, x_jb>.
    Only products of different playbacks enter, so the estimate is unbiased whatever the per-word
    subsets are. On a complete mask it equals crossnobis_from_gram exactly. Needs >= 2 playbacks per
    word (then every pair count is > 0). Returns (D vector, min pair count)."""
    R = G.shape[0]
    M = mask.T.astype(np.float64)  # (R, C)
    if np.any(M.sum(0) < 2):
        raise ValueError('crossnobis_from_gram_perword: every word needs >= 2 drawn playbacks')
    O = 1.0 - np.eye(R)
    diag = np.einsum('abii->abi', G)
    numA = np.einsum('ab,ai,bi,abi->i', O, M, M, diag, optimize=True)
    denA = np.einsum('ab,ai,bi->i', O, M, M, optimize=True)
    numB = np.einsum('ab,ai,bj,abij->ij', O, M, M, G, optimize=True)
    denB = np.einsum('ab,ai,bj->ij', O, M, M, optimize=True)
    if denA.min() <= 0 or denB.min() <= 0:
        raise ValueError('crossnobis_from_gram_perword: empty playback-pair set')
    A = numA / denA
    B = numB / denB
    D = A[:, None] + A[None, :] - B - B.T
    return D[IU], float(min(denA.min(), denB[IU].min()))


def crossnobis_windows_perword(Xw, mask, wins, n_feat_norm=True):
    """crossnobis_windows with the per-word-subset estimator; raises on any non-finite value."""
    Cn, R, F, T = Xw.shape
    out = np.empty((len(wins), NP))
    nmin = np.inf
    for k, w in enumerate(wins):
        Y = Xw[:, :, :, w['i0']:w['i1']].transpose(1, 0, 2, 3).reshape(R * Cn, -1).astype(np.float64)
        G = (Y @ Y.T).reshape(R, Cn, R, Cn).transpose(0, 2, 1, 3)
        d, n = crossnobis_from_gram_perword(G, mask)
        out[k] = d / Y.shape[1] if n_feat_norm else d
        nmin = min(nmin, n)
    if not np.all(np.isfinite(out)):
        raise FloatingPointError('crossnobis_windows_perword: non-finite RDM entry')
    return out, nmin


def draw_k_per_word(mask, k, rng):
    """For each word choose k of its retained playbacks at random (FIX-1); k is an int or a per-word
    array. Returns a (C, R) mask with exactly k[c] True in row c. Raises if a word has fewer than k[c]
    retained playbacks or if k < 2."""
    n = mask.sum(1)
    kk = np.broadcast_to(np.asarray(k, int), n.shape)
    if kk.min() < 2:
        raise ValueError('draw_k_per_word: k must be >= 2')
    if np.any(n < kk):
        raise ValueError(f'draw_k_per_word: a word has fewer retained playbacks than requested ({int(n.min())})')
    out = np.zeros_like(mask, dtype=bool)
    for c in range(mask.shape[0]):
        out[c, rng.choice(np.flatnonzero(mask[c]), int(kk[c]), replace=False)] = True
    return out


def split_halves_per_word(mask, rng):
    """Disjoint random halves of each word's retained playbacks, floor(n_c / 2) each (FIX-1).
    Raises if any word has fewer than 4 retained playbacks (each half needs >= 2)."""
    n = mask.sum(1)
    if n.min() < 4:
        raise ValueError(f'split_halves_per_word: a word has {int(n.min())} < 4 retained playbacks')
    a = np.zeros_like(mask, dtype=bool)
    b = np.zeros_like(mask, dtype=bool)
    for c in range(mask.shape[0]):
        r = rng.permutation(np.flatnonzero(mask[c]))
        h = r.size // 2
        a[c, r[:h]] = True
        b[c, r[h:2 * h]] = True
    return a, b


def condition_means(X, mask):
    m = mask.astype(X.dtype)
    return np.einsum('cr,crft->cft', m, X) / np.maximum(m.sum(1), 1)[:, None, None]


def correlation_windows(X, mask, wins):
    """Correlation distance (1 - Pearson r) between condition-mean patterns, channels x samples
    of the window concatenated (v2 convention). Returns (n_win, NP)."""
    Mn = condition_means(X, mask)
    out = np.empty((len(wins), NP))
    for k, w in enumerate(wins):
        Y = Mn[:, :, w['i0']:w['i1']].reshape(Mn.shape[0], -1).astype(np.float64)
        Y = Y - Y.mean(1, keepdims=True)
        Y /= np.linalg.norm(Y, axis=1, keepdims=True) + 1e-30
        out[k] = 1.0 - (Y @ Y.T)[IU]
    return out


def gram_rdm_from_patterns(P):
    """Euclidean-squared RDM of patterns P (C, F)."""
    g = P @ P.T
    d = np.diag(g)
    return (d[:, None] + d[None, :] - 2 * g)[IU]


# ----------------------------------------------------------------------------------------------
# ranks and partial Spearman
# ----------------------------------------------------------------------------------------------
def rank_rows(M):
    M = np.atleast_2d(M)
    if not np.all(np.isfinite(M)):  # FIX-2: rankdata would turn the whole row into NaN
        raise ValueError('rank_rows: non-finite RDM entry')
    return rankdata(M, axis=1, method='average').astype(np.float64)


def design(cov_ranks):
    """[1, covariate ranks] design (NP x (1+k))."""
    if cov_ranks is None or len(cov_ranks) == 0:
        return np.ones((NP, 1))
    return np.column_stack([np.ones(NP)] + [np.asarray(c, float) for c in cov_ranks])


def residualise(Y, Z):
    """Residualise rows of Y (n x NP) on columns of Z (NP x k)."""
    pinv = np.linalg.pinv(Z)  # (k, NP)
    return Y - (Y @ pinv.T) @ Z.T


def corr_rows(A, b):
    """Pearson r of each row of A with vector b."""
    A0 = A - A.mean(1, keepdims=True)
    b0 = b - b.mean()
    return (A0 @ b0) / (np.linalg.norm(A0, axis=1) * np.linalg.norm(b0) + 1e-300)


def _values(v):
    v = np.asarray(v, dtype=np.float64)
    if not np.all(np.isfinite(v)):
        raise ValueError('non-finite RDM entry')
    return v


class PartialSpearman:
    """Partial Spearman between data RDMs and models, with a fixed covariate set (ranks
    regressed out of both data and model ranks; average ranks for ties).
    rank=False gives the partial Pearson variant (raw values instead of ranks); which one is used is
    read from MODELS_FROZEN.json -> analysis_plan.rank_statistic (model_layer.make_stat)."""

    def __init__(self, model_vecs, cov_vecs, rank=True):
        self.rank = bool(rank)
        tr = (lambda v: rankdata(v).astype(float)) if self.rank else _values
        self.Z = design([tr(c) for c in cov_vecs])
        self.pinv = np.linalg.pinv(self.Z)
        self.models = {}
        for name, v in model_vecs.items():
            r = tr(v)
            self.models[name] = r - self.Z @ (self.pinv @ r)

    def resid_data(self, data_rdms):
        Rk = rank_rows(data_rdms) if self.rank else np.atleast_2d(_values(data_rdms))
        return Rk - (Rk @ self.pinv.T) @ self.Z.T

    def __call__(self, data_rdms, names=None):
        Rr = self.resid_data(data_rdms)
        names = names or list(self.models)
        return {n: corr_rows(Rr, self.models[n]) for n in names}


def kendall_tau_a_rows(A, b):
    """tau_A of each row of A (n x P) with b (P,). O(P^2) per row, vectorised in blocks."""
    P = b.size
    sb = np.sign(b[:, None] - b[None, :])
    iu = np.triu_indices(P, 1)
    sbu = sb[iu]
    out = np.empty(A.shape[0])
    for k in range(A.shape[0]):
        a = A[k]
        out[k] = np.sum(np.sign(a[:, None] - a[None, :])[iu] * sbu) / (P * (P - 1) / 2.0)
    return out


def permute_rdm_vec(v, perm):
    """Apply a condition permutation to an RDM vector."""
    M = np.zeros((C, C))
    M[IU] = v
    M = M + M.T
    return M[np.ix_(perm, perm)][IU]


def perm_index_table(perms):
    """For a batch of condition permutations (n_perm, C), the index map on RDM vectors (n_perm, NP)."""
    idx = np.zeros((C, C), dtype=np.int64)
    idx[IU] = np.arange(NP)
    idx = idx + idx.T
    return np.stack([idx[np.ix_(p, p)][IU] for p in perms])
