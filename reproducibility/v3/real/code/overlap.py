"""§4.3 signal-level overlap correction (C2-step).

Per participant and run, a generic word response for all NON-target narrative words (one regressor:
word-onset impulse train, lags -200..800 ms) is fitted to the cleaned continuous data by ridge-
regularised least squares; the predicted response is subtracted; target epochs are then cut from the
residual. No acoustic-envelope regressor (it would remove the A1 signal of interest).

lambda: chosen per participant and channel type by 5-fold contiguous-block cross-validation on
non-target data (samples inside target windows -200..600 ms are excluded from fit and from scoring;
1-s blocks whose peak-to-peak exceeds the rejection thresholds are excluded), maximising the mean
held-out Pearson r over channels and runs; then fixed and refitted on all non-target data of each run.
All CV quantities are computed from per-fold sufficient statistics (exact).
"""
import numpy as np
import scipy.sparse as sp


def lag_design(n_times, onsets, lag0, nlag):
    """Sparse impulse design X (n_times x nlag): X[e + lag0 + l, l] = 1 for each onset e."""
    rows, cols = [], []
    for l in range(nlag):
        r = np.asarray(onsets) + lag0 + l
        ok = (r >= 0) & (r < n_times)
        rows.append(r[ok])
        cols.append(np.full(ok.sum(), l))
    rows = np.concatenate(rows)
    cols = np.concatenate(cols)
    X = sp.csr_matrix((np.ones(rows.size), (rows, cols)), shape=(n_times, nlag))
    X.sum_duplicates()
    return X


def fit_mask(n_times, spans, target_onsets, excl, artifact_mask):
    m = np.zeros(n_times, bool)
    for a, b in spans:
        m[max(0, a):min(n_times, b)] = True
    for e in target_onsets:
        m[max(0, e + excl[0]):min(n_times, e + excl[1])] = False
    return m & ~artifact_mask


def artifact_blocks(Y, block, thr):
    """Boolean mask of samples in blocks where any channel's peak-to-peak exceeds thr."""
    n = Y.shape[1]
    bad = np.zeros(n, bool)
    for s in range(0, n, block):
        seg = Y[:, s:s + block]
        if seg.shape[1] and np.any(seg.max(1) - seg.min(1) > thr):
            bad[s:s + block] = True
    return bad


class RunStats:
    """Per-fold sufficient statistics of one run for one channel type."""

    def __init__(self, X, Y, mask, n_folds):
        idx = np.flatnonzero(mask)
        self.folds = np.array_split(idx, n_folds)
        self.nlag = X.shape[1]
        self.mu = Y[:, idx].mean(1)
        self.stats = []
        for f in self.folds:
            Xf = X[f]
            Yf = (Y[:, f] - self.mu[:, None]).T  # (n, ch)
            self.stats.append(dict(XtX=(Xf.T @ Xf).toarray(), XtY=np.asarray(Xf.T @ Yf),
                                   X1=np.asarray(Xf.sum(0)).ravel(), Y1=Yf.sum(0), YY=np.sum(Yf ** 2, 0), n=f.size))
        self.XtX = sum(s['XtX'] for s in self.stats)
        self.XtY = sum(s['XtY'] for s in self.stats)

    def cv_score(self, lam):
        """Mean over channels and folds of held-out Pearson r."""
        rs = []
        for s in self.stats:
            A = self.XtX - s['XtX'] + lam * np.eye(self.nlag)
            B = np.linalg.solve(A, self.XtY - s['XtY'])  # (nlag, ch)
            sy = np.sum(B * s['XtY'], 0)  # sum yhat*y
            syy = np.einsum('lc,lk,kc->c', B, s['XtX'], B)  # sum yhat^2
            sh = s['X1'] @ B  # sum yhat
            n = s['n']
            cov = sy - sh * s['Y1'] / n
            vh = syy - sh ** 2 / n
            vy = s['YY'] - s['Y1'] ** 2 / n
            rs.append(cov / np.sqrt(np.maximum(vh * vy, 1e-300)))
        return float(np.mean(rs))

    def fit(self, lam):
        return np.linalg.solve(self.XtX + lam * np.eye(self.nlag), self.XtY)


def choose_lambda(run_stats, alpha_grid):
    """alpha in units of the mean diagonal of X'X (pooled over runs)."""
    scale = np.mean([np.mean(np.diag(r.XtX)) for r in run_stats])
    scores = {}
    for a in alpha_grid:
        scores[a] = float(np.mean([r.cv_score(a * scale) for r in run_stats]))
    best = max(scores, key=scores.get)
    return best, best * scale, scores
