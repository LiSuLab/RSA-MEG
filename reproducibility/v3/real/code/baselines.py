"""§4.5 baselines (C7) and cheap decoding (D5) on word-level sensor data.

All functions take single-playback epochs X (64, R, ch, T) with mask (64, R) and the window list.
Window feature = mean over the samples of the window (per channel).
"""
import warnings

import numpy as np
from scipy.stats import rankdata

import rsa_core as rc


def window_means(X, wins):
    """(64, R, ch, W)."""
    return np.stack([X[..., w['i0']:w['i1']].mean(-1) for w in wins], -1)


def u1_real(Xm, mask, n_splits, seed):
    """Cross-validated between-condition variance per channel (signed), divided by the pooled
    within-condition variance; mean over random half-splits of the repetitions.
    Xm (64, R, ch, W). Returns (ch, W)."""
    rng = np.random.default_rng(seed)
    C, R, F, W = Xm.shape
    m = mask.astype(float)
    n_c = m.sum(1)
    mean = np.einsum('cr,crfw->cfw', m, Xm) / np.maximum(n_c, 1)[:, None, None]
    ss = np.einsum('cr,crfw->fw', m, (Xm - mean[:, None]) ** 2)
    within = ss / max(m.sum() - C, 1)
    acc = np.zeros((F, W))
    for _ in range(n_splits):
        perm = rng.permutation(R)
        h = [perm[:R // 2], perm[R // 2:]]
        ms = []
        ok = np.ones(C, bool)
        for hh in h:
            mh = m[:, hh]
            nh = mh.sum(1)
            ok &= nh > 0
            ms.append(np.einsum('cr,crfw->cfw', mh, Xm[:, hh]) / np.maximum(nh, 1)[:, None, None])
        a, b = ms[0][ok], ms[1][ok]
        a = a - a.mean(0)
        b = b - b.mean(0)
        acc += np.sum(a * b, 0) / (ok.sum() - 1)
    return acc / n_splits / within


def anova_f(Xm, mask):
    """Classic one-way 64-condition F per channel and window (single playbacks). (ch, W)."""
    C, R, F, W = Xm.shape
    m = mask.astype(float)
    n_c = m.sum(1)
    N = m.sum()
    grand = np.einsum('cr,crfw->fw', m, Xm) / N
    mean = np.einsum('cr,crfw->cfw', m, Xm) / np.maximum(n_c, 1)[:, None, None]
    ssb = np.einsum('c,cfw->fw', n_c, (mean - grand) ** 2)
    ssw = np.einsum('cr,crfw->fw', m, (Xm - mean[:, None]) ** 2)
    kc = int((n_c > 0).sum())
    return (ssb / (kc - 1)) / (ssw / (N - kc))


def gfp_rdms(X, mask, wins):
    """Univariate RSA: GFP (RMS over channels of the condition-mean pattern), averaged over the
    window samples; RDM = |GFP_i - GFP_j|. (W, NP)."""
    Mn = rc.condition_means(X, mask)  # (64, ch, T)
    gfp = np.sqrt(np.mean(Mn.astype(np.float64) ** 2, axis=1))  # (64, T)
    out = []
    for w in wins:
        g = gfp[:, w['i0']:w['i1']].mean(1)
        out.append(np.abs(g[:, None] - g[None, :])[rc.IU])
    return np.array(out)


def folds_over_words(manner, type_id, n_folds, seed):
    """Stratified (manner) K-fold over words, grouped by word type so that test words are unseen
    word types. Same folds for every analysis of a participant (and for every participant)."""
    from sklearn.model_selection import StratifiedGroupKFold
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        sgk = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
        return [(tr, te) for tr, te in sgk.split(np.zeros(len(manner)), manner, groups=type_id)]


def decoding_words(manner, type_id, min_types):
    """Words whose manner class has at least min_types word types (a class with one word type can
    never be in training and test at once under word-type-grouped folds)."""
    keep = np.zeros(manner.size, bool)
    for c in np.unique(manner):
        if np.unique(type_id[manner == c]).size >= min_types:
            keep |= manner == c
    return np.flatnonzero(keep)


def cv_r(pred, y, folds):
    """Correlation between held-out predictions and targets after centring both within each test
    fold (removes the training-mean shift that biases pooled cross-validated r negative)."""
    p = np.asarray(pred, float).copy()
    t = np.asarray(y, float).copy()
    for _, te in folds:
        p[te] -= p[te].mean(0)
        t[te] -= t[te].mean(0)
    num = np.sum(p * t, 0)
    den = np.sqrt(np.sum(p ** 2, 0) * np.sum(t ** 2, 0))
    with np.errstate(invalid='ignore', divide='ignore'):
        return num / den


def decode_and_regress(Mw, classes_y, type_id, cont_y, regr_feats, dcfg, names=('classes', 'continuous')):
    """Mw: word-averaged window-mean patterns (64, ch, W). Targets and names come from the frozen
    analysis plan (model_layer.decode); with the v3 plan: classes = manner, continuous = A1 PCs.
    Class decoding: shrinkage LDA (uniform priors) over the words of classes with >= min types,
    word-type-grouped stratified folds; balanced accuracy minus 1/K -> '<classes>_bacc_minus_chance'.
    Continuous ridge (patterns -> continuous target): same words and folds as the class decoding (spec
    §4.5 ii) -> '<continuous>_ridge_r'.
    Model-feature encoding regression (features of every model in regr_feats -> channel patterns, C7):
    all 64 words, word-type-grouped folds stratified by the class labels -> 'regr_<model>_r'.
    Cross-validated r = within-test-fold-centred, pooled (mean over targets / channels).
    Returns (dict of (W,) arrays, fold info)."""
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    from sklearn.linear_model import RidgeCV
    from sklearn.metrics import balanced_accuracy_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    C, F, W = Mw.shape
    cname, rname = names
    alphas = dcfg['ridge_alphas']
    cont_y = np.asarray(cont_y, float)
    if cont_y.ndim == 1:
        cont_y = cont_y[:, None]
    keep = decoding_words(classes_y, type_id, dcfg['min_word_types_per_class'])
    mk, tk = classes_y[keep], type_id[keep]
    classes = np.unique(mk)
    chance = 1.0 / classes.size
    folds_m = folds_over_words(mk, tk, dcfg['n_folds'], dcfg['seed'])
    folds_r = folds_over_words(classes_y, type_id, dcfg['n_folds'], dcfg['seed'])
    kc, kr = f'{cname}_bacc_minus_chance', f'{rname}_ridge_r'
    res = {k: np.zeros(W) for k in [kc, kr] + [f'regr_{m}_r' for m in regr_feats]}
    for w in range(W):
        X = Mw[:, :, w]
        Xk = X[keep]
        yhat = np.empty(keep.size, dtype=classes_y.dtype)
        phat = np.zeros((keep.size, cont_y.shape[1]))
        for tr, te in folds_m:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                ntr = np.unique(mk[tr]).size
                lda = make_pipeline(StandardScaler(), LinearDiscriminantAnalysis(solver='lsqr', shrinkage=dcfg['lda_shrinkage'],
                                                                                 priors=np.full(ntr, 1.0 / ntr)))
                lda.fit(Xk[tr], mk[tr])
                yhat[te] = lda.predict(Xk[te])
                rg = make_pipeline(StandardScaler(), RidgeCV(alphas=alphas))  # (ii): same words and folds as (i)
                rg.fit(Xk[tr], cont_y[keep][tr])
                phat[te] = rg.predict(Xk[te]).reshape(len(te), -1)
        res[kc][w] = balanced_accuracy_score(mk, yhat) - chance
        res[kr][w] = np.nanmean(cv_r(phat, cont_y[keep], folds_m))
        for m, feat in regr_feats.items():
            rM = np.zeros((C, F))
            for tr, te in folds_r:
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore')
                    rM[te] = RidgeCV(alphas=alphas).fit(feat[tr], X[tr]).predict(feat[te])
            res[f'regr_{m}_r'][w] = np.nanmean(cv_r(rM, X, folds_r))
    info = dict(decoding_words=keep, decoding_classes=classes, chance=chance,
                fold_test_sizes_classes=np.array([len(te) for _, te in folds_m]),
                fold_test_sizes_regression=np.array([len(te) for _, te in folds_r]))
    return res, info
