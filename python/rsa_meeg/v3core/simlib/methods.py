"""Methods (spec 3.3): U1, F, U2, U3, M1, M2 on source estimates; sensor-level U1 and whole-array crossnobis.

All searchlight RSA is batched over centres (centres grouped by neighbourhood size, padded with a dummy
all-zero source) and Spearman correlations use one argsort per data RDM.
"""
import numpy as np
import scipy.sparse as sp

N_PAIRS_CACHE = {}


def upper_idx(C):
    if C not in N_PAIRS_CACHE:
        N_PAIRS_CACHE[C] = np.triu_indices(C, k=1)
    return N_PAIRS_CACHE[C]


# ----------------------------------------------------------------------------- univariate
def univariate(Y):
    """Y (V, R, C). Returns U1 (all-splits CV between-condition variance / pooled within variance),
    classic one-way F, condition means Ym (V, C) and residuals E (V, R*C)."""
    Y64 = Y.astype(np.float64)
    V, R, C = Y64.shape
    Ym = Y64.mean(1)
    E = Y64 - Ym[:, None, :]
    sw2 = np.einsum("vrc,vrc->v", E, E) / (C * (R - 1))
    m = Y64 - Y64.mean(2, keepdims=True)                     # centred over conditions per repetition
    S = m.sum(1)
    cross = (np.einsum("vc,vc->v", S, S) - np.einsum("vrc,vrc->v", m, m)) / (R * (R - 1)) / (C - 1)
    U1 = cross / sw2
    Ymc = Ym - Ym.mean(1, keepdims=True)
    F = R * np.einsum("vc,vc->v", Ymc, Ymc) / (C - 1) / sw2
    return U1, F, Ym, E.reshape(V, R * C)


def u2(Ym, H):
    """Cross-validated correlation between held-out predictions (H @ means) and condition means, per source."""
    P = Ym @ H.T
    a = Ym - Ym.mean(1, keepdims=True)
    b = P - P.mean(1, keepdims=True)
    return np.einsum("vc,vc->v", a, b) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-30)


# ----------------------------------------------------------------------------- searchlight structure
class Searchlight:
    """Neighbourhoods (geodesic <= radius) from the cached sparse distance matrix, grouped by size."""

    def __init__(self, D, radius, target_elems=2.0e7, n_trials=512):
        V = D.shape[0]
        keep = D.data <= radius
        rows = np.repeat(np.arange(V), np.diff(D.indptr))[keep]
        cols = D.indices[keep]
        A = sp.csr_matrix((np.ones(len(rows), np.float32), (rows, cols)), shape=(V, V))
        A.sort_indices()
        self.A = A                                               # binary membership (centre x source)
        self.sizes = np.diff(A.indptr)
        self.V = V
        order = np.argsort(self.sizes, kind="stable")
        self.blocks = []
        i = 0
        while i < V:
            n = self.sizes[order[i]]
            B = int(np.clip(target_elems / (max(n, 1) * n_trials), 16, 1024))
            j = min(V, i + B)
            cent = order[i:j]
            nmax = int(self.sizes[cent].max())
            idx = np.full((len(cent), nmax), V, dtype=np.int64)
            mask = np.zeros((len(cent), nmax), bool)
            for k, c in enumerate(cent):
                nb = A.indices[A.indptr[c]:A.indptr[c + 1]]
                idx[k, :len(nb)] = nb
                mask[k, :len(nb)] = True
            self.blocks.append((cent, idx, mask))
            i = j
        A_mean = sp.diags(1.0 / np.maximum(self.sizes, 1)) @ A
        self.A_mean = A_mean.tocsr()


def sort_order(Dvec):
    """Row-wise stable argsort of finite float32 data via one packed int64 key sort (~2x faster than argsort).
    Key = order-preserving int32 image of the float (negative floats: low 31 bits flipped) << 16 | column."""
    D = np.ascontiguousarray(Dvec, dtype=np.float32)
    B, P = D.shape
    if P >= 65536:
        return np.argsort(D, axis=1, kind="stable")
    if not np.isfinite(D).all():
        raise FloatingPointError("non-finite RDM entries")
    i = D.view(np.int32)
    i = i ^ ((i >> 31) & 0x7FFFFFFF)
    key = (i.astype(np.int64) << 16) | np.arange(P, dtype=np.int64)[None, :]
    key.sort(axis=1)
    return key & 0xFFFF


def spearman_rows(Dvec, mrank_list):
    """Spearman rho of each row of Dvec (B, P) with each centred unit-norm model rank vector.
    rho = sum_k k * m[order_k] / ||centred ranks|| (m centred, so the rank offset cancels)."""
    B, P = Dvec.shape
    order = sort_order(Dvec)
    pos = np.arange(P, dtype=np.float64)
    norm = np.sqrt(P * (P * P - 1) / 12.0)
    return [(np.asarray(m, np.float64)[order] @ pos / norm).astype(np.float32) for m in mrank_list]


def lw_shrunk_inverse(S, q4, p, N, mask):
    """Ledoit-Wolf (sklearn formula, assume_centered, n = N samples) shrunk covariance and its inverse, batched.
    S (B, n, n) sample covariance (X^T X / N) with zero padding; q4 (B,) = sum_i ||x_i||^4; p (B,) true dims."""
    S = S.astype(np.float64)
    trS = np.einsum("bii->b", S)
    mu = trS / p
    S2 = np.einsum("bij,bij->b", S, S)
    beta = (q4 / N - S2) / (p * N)
    delta = (S2 - 2 * mu * trS + p * mu ** 2) / p
    beta = np.minimum(beta, delta)
    shrink = np.where(delta > 0, beta / np.maximum(delta, 1e-300), 0.0)
    n = S.shape[1]
    eye_valid = mask[:, :, None] & np.eye(n, dtype=bool)[None]
    eye_pad = (~mask)[:, :, None] & np.eye(n, dtype=bool)[None]
    Sig = (1 - shrink)[:, None, None] * S + (shrink * mu)[:, None, None] * eye_valid + eye_pad
    return np.linalg.inv(Sig), shrink


def crossnobis_gram(Yb, Q):
    """Yb (B, n, R, C) single-trial patterns; Q (B, n, n) noise precision. Returns the leave-one-repetition-out
    (== all ordered pairs of distinct reps) crossnobis inner-product matrix G (B, C, C) averaged over pairs."""
    B, n, R, C = Yb.shape
    T = np.matmul(Q.astype(np.float32), Yb.reshape(B, n, R * C)).reshape(B, n, R, C)
    Ys, Ts = Yb.sum(2), T.sum(2)
    G_all = np.matmul(Ys.transpose(0, 2, 1), Ts)
    G_diag = np.matmul(Yb.reshape(B, n * R, C).transpose(0, 2, 1), T.reshape(B, n * R, C))
    return (G_all - G_diag) / (R * (R - 1))


def gram_to_dist(G):
    d = np.einsum("bii->bi", G)
    D = d[:, :, None] + d[:, None, :] - G - G.transpose(0, 2, 1)
    iu = upper_idx(G.shape[1])
    return D[:, iu[0], iu[1]]


def searchlight_rsa(Y, Ym, E, F, sl, mranks, do_m1=True, do_m2=True, rdm_centres=()):
    """Y (V,R,C) float32 single trials; Ym (V,C) condition means; E (V, N) residuals; F (V, r) factor with
    F F^T = E E^T / N; sl Searchlight; mranks list of model rank vectors.
    Returns dict: 'M1' -> list (per model) of (V,) maps, 'M2' likewise, plus RDMs at rdm_centres."""
    V, R, C = Y.shape
    N = R * C
    out = {"M1": [np.zeros(V, np.float32) for _ in mranks], "M2": [np.zeros(V, np.float32) for _ in mranks],
           "rdm_M1": {}, "rdm_M2": {}, "shrink": np.zeros(V, np.float32)}
    Ypad = np.concatenate([Y, np.zeros((1, R, C), Y.dtype)], 0)
    Ympad = np.concatenate([Ym.astype(np.float32), np.zeros((1, C), np.float32)], 0)
    Fpad = np.concatenate([F.astype(np.float32), np.zeros((1, F.shape[1]), np.float32)], 0)
    if do_m2:
        sq = (E.astype(np.float64) ** 2)
        blk = sl.A @ sq                                    # (V, N): ||x_i||^2 within each neighbourhood
        q4_all = np.einsum("vn,vn->v", blk, blk)
    rdm_centres = set(int(c) for c in rdm_centres)
    for cent, idx, mask in sl.blocks:
        p = mask.sum(1).astype(np.float64)
        want = [k for k, c in enumerate(cent) if int(c) in rdm_centres]
        if do_m1:
            Pm = Ympad[idx]                                 # (B, n, C)
            mean = Pm.sum(1) / p[:, None].astype(np.float32)
            Pc = (Pm - mean[:, None, :]) * mask[:, :, None]
            Pc /= (np.linalg.norm(Pc, axis=1, keepdims=True) + 1e-20)
            with np.errstate(invalid="ignore", over="ignore", divide="ignore"):   # spurious Accelerate sgemm flags;
                corr = np.matmul(Pc.transpose(0, 2, 1), Pc)                     # finiteness enforced in sort_order
            iu = upper_idx(C)
            Dv = 1.0 - corr[:, iu[0], iu[1]]
            for k_m, rho in enumerate(spearman_rows(Dv, mranks)):
                out["M1"][k_m][cent] = rho
            for k in want:
                out["rdm_M1"][int(cent[k])] = Dv[k].copy()
        if do_m2:
            Fb = Fpad[idx]
            with np.errstate(invalid="ignore", over="ignore", divide="ignore"):   # spurious Accelerate sgemm flags
                S = np.matmul(Fb, Fb.transpose(0, 2, 1))
            if not np.isfinite(S).all():
                raise FloatingPointError("non-finite residual covariance")
            Q, shrink = lw_shrunk_inverse(S, q4_all[cent], p, N, mask)
            out["shrink"][cent] = shrink
            G = crossnobis_gram(Ypad[idx], Q)
            Dv = gram_to_dist(G)
            for k_m, rho in enumerate(spearman_rows(Dv, mranks)):
                out["M2"][k_m][cent] = rho
            for k in want:
                out["rdm_M2"][int(cent[k])] = Dv[k].copy()
    return out


def cv_pair_distances(Y):
    """Per-source cross-validated squared pattern differences (DV-B10). Y (V, R, C) -> (V, P) float32 with
    d_v(i, j) = 1/(R(R-1)) sum_{r != r'} (y_ri - y_rj)(y_r'i - y_r'j), i.e. the M2 crossnobis estimator for one source
    with Sigma = 1. With a diagonal noise model the searchlight distance is the sum of d_v / sigma_v^2 over its sources."""
    V, R, C = Y.shape
    iu = upper_idx(C)
    S = Y.sum(1, dtype=np.float64)
    dS = S[:, iu[0]] - S[:, iu[1]]
    acc = dS * dS
    for r in range(R):
        d = Y[:, r, iu[0]].astype(np.float64) - Y[:, r, iu[1]]
        acc -= d * d
    return (acc / (R * (R - 1))).astype(np.float32)


def searchlight_rsa_diag(Dv, resid_var, sl, mranks, rdm_centres=()):
    """M2e (Sigma = I) and M2d (Sigma = diag of the residual covariance) searchlight RSA from per-source distances.
    Both are linear in the sources, so the searchlight RDM is one sparse product A @ Dv. Returns the same layout as
    searchlight_rsa: {'M2e': [rho per model], 'M2d': [...], 'rdm_M2e': {centre: rdm}, 'rdm_M2d': {...}}."""
    out = {}
    w = (1.0 / np.maximum(resid_var, 1e-300)).astype(np.float32)
    for name, Dsrc in (("M2e", Dv), ("M2d", Dv * w[:, None])):
        D = np.asarray(sl.A @ Dsrc, dtype=np.float32)
        out[name] = spearman_rows(D, mranks)
        out["rdm_" + name] = {int(c): D[int(c)].copy() for c in rdm_centres}
    return out


def residual_factor(Kt, zres):
    """F with F F^T = E E^T / N, E = Kt zres (low-rank: N residual vectors live in the r-dim data subspace)."""
    N = zres.shape[1]
    Cz = (zres.astype(np.float64) @ zres.T.astype(np.float64)) / N
    w, U = np.linalg.eigh(Cz)
    w = np.clip(w, 0, None)
    return (Kt.astype(np.float64) @ (U * np.sqrt(w)[None, :])).astype(np.float32)


# ----------------------------------------------------------------------------- sensor level
def sensor_crossnobis(z, mranks):
    """Whole-array crossnobis RSA on whitened sensor data z (r, R, C); LW residual covariance; Spearman."""
    r, R, C = z.shape
    zz = z.astype(np.float64)
    zm = zz.mean(1)
    E = (zz - zm[:, None, :]).reshape(r, R * C)
    N = R * C
    S = (E @ E.T) / N
    q4 = float(np.sum(np.sum(E ** 2, axis=0) ** 2))
    mask = np.ones((1, r), bool)
    Q, shrink = lw_shrunk_inverse(S[None], np.array([q4]), np.array([float(r)]), N, mask)
    G = crossnobis_gram(zz[None].astype(np.float32), Q)
    Dv = gram_to_dist(G)
    return [float(x[0]) for x in spearman_rows(Dv, mranks)], float(shrink[0])
