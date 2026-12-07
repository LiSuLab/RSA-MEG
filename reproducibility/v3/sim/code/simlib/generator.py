"""Generator (spec 3.2): conditions, features, encoding codes, trial data in whitened sensor coordinates.

All methods of one realisation are computed from the SAME z returned here.
"""
import numpy as np
from scipy.spatial.distance import pdist
from scipy.stats import rankdata

from .common import CFG, rng_for

C = CFG["design"]["n_conditions"]
NF = CFG["design"]["n_features"]


def features():
    """f_c in R^8 drawn once from N(0, I) (seeded), centred across conditions (RDM-invariant)."""
    rng, seed = rng_for("features")
    f = rng.standard_normal((C, NF))
    if CFG["design"]["features_centred_across_conditions"]:
        f = f - f.mean(0)
    return f, seed


def misspec_independent_draw():
    """The seeded independent feature draw g of the misspecification arm (unchanged since G1)."""
    rng, seed = rng_for("misspec_features")
    g = rng.standard_normal((C, NF))
    return g - g.mean(0), seed


def misspec_combine(f, g, w_true, w_indep):
    fm = w_true * f + w_indep * g
    return (fm - fm.mean(0)) / fm.std(0)


def rdm_spearman(fa, fb):
    from scipy.stats import spearmanr
    return float(spearmanr(model_rdm(fa), model_rdm(fb))[0])


def misspec_features(f):
    """Spec 3.7 with DV-B8: fm = w*f + sqrt(1-w^2)*g (column z-scored); w solved on the realised draw so that the
    RDM Spearman rho with the true RDM is 0.5 (frozen in sim_config.json / results/models.json)."""
    g, seed = misspec_independent_draw()
    a = CFG["arms"]["misspec"]
    fm = misspec_combine(f, g, a["w_true"], a["w_indep"])
    rho = rdm_spearman(fm, f)
    assert abs(rho - a["target_rho"]) <= a["rho_tolerance"], f"misspecified-model rho {rho} outside tolerance"
    return fm, seed


def model_rdm(f):
    return pdist(f, metric="euclidean")          # length C(C-1)/2, pdist order == upper triangle row-major


def model_rank_vector(rdm):
    """Centred, unit-norm average ranks of the model RDM (ties averaged) for fast Spearman."""
    rk = rankdata(rdm)
    rk = rk - rk.mean()
    return rk / np.linalg.norm(rk)


def cv_prediction_matrix(f, n_folds, rng_key="u2_folds"):
    """H (C x C): held-out-condition predictions = H @ condition means (OLS with intercept, 8 folds over conditions)."""
    rng, seed = rng_for(rng_key)
    perm = rng.permutation(C)
    folds = np.array_split(perm, n_folds)
    X = np.c_[np.ones(C), f]
    H = np.zeros((C, C))
    for te in folds:
        tr = np.setdiff1d(np.arange(C), te)
        beta_map = np.linalg.pinv(X[tr])            # (p, ntr)
        H[np.ix_(te, tr)] = X[te] @ beta_map
    return H, seed, [fo.tolist() for fo in folds]


def code_matrix(code, n_patch, rng, f):
    """Loading matrix A (n_patch x 8), normalised so that the total patch power P = mean_c ||A f_c||^2 = 1."""
    def power(A):
        return float(np.mean(np.sum((f @ A.T) ** 2, axis=1)))

    def uniform():
        b = rng.standard_normal(NF)
        return np.ones((n_patch, 1)) * b[None, :]

    def pattern():
        A = rng.standard_normal((n_patch, NF))
        return A - A.mean(0, keepdims=True)          # column-centred within the patch

    if code == "uniform":
        A = uniform()
    elif code == "heterogeneous":
        a = np.abs(rng.normal(CFG["codes"]["hetero_gain_mean"], CFG["codes"]["hetero_gain_sd"], n_patch))
        b = rng.standard_normal(NF)
        A = a[:, None] * b[None, :]
    elif code == "pure_pattern":
        A = pattern()
    elif code == "mixed":
        Au, Ap = uniform(), pattern()
        Au, Ap = Au / np.sqrt(power(Au)), Ap / np.sqrt(power(Ap))
        wu, wp = CFG["codes"]["mixed_energy_fractions"]
        A = np.sqrt(wu) * Au + np.sqrt(wp) * Ap      # orthogonal components: energies add exactly
    else:
        raise ValueError(code)
    return A / np.sqrt(power(A))


def simulate_subject(cache, f, sigma_bg, n_reps, sources, rng, snr_target_db=None):
    """Simulate one subject's trials in whitened sensor coordinates.

    sources: list of dicts {"patch": gen-index array, "code": str, "Q": nAm (sqrt of total patch power)}
             (empty list = null run). If snr_target_db is given, all sources are scaled by one common factor
             so that the single-trial whitened SNR equals the target (secondary convention, S2).
    Returns z (r, n_reps, C) float32 and a metadata dict.
    Draw order (fixed): code matrices, background locations, background amplitudes, sensor noise.
    """
    BGt = cache["BGt"]
    r, n_gen = BGt.shape
    N = n_reps * C
    z_sig = np.zeros((r, C))
    patch_act = []
    for s in sources:
        A = code_matrix(s["code"], len(s["patch"]), rng, f)
        S = (f @ A.T).T                                   # (n_patch, C), unit total power
        patch_act.append(S * s["Q"])
        z_sig += (BGt[:, s["patch"]].astype(np.float64) @ S) * s["Q"]
    nbg = CFG["generation"]["n_background_dipoles"]
    idx_bg = rng.choice(n_gen, nbg, replace=False)
    amps = rng.standard_normal((nbg, N)) * sigma_bg
    Gb = BGt[:, idx_bg].astype(np.float64)
    noise = rng.standard_normal((r, N))
    bg_power = sigma_bg ** 2 * float(np.sum(Gb ** 2))
    noise_power = r + bg_power
    sig_power = float(np.mean(np.sum(z_sig ** 2, axis=0)))
    scale = 1.0
    if snr_target_db is not None and sig_power > 0:
        scale = np.sqrt(10 ** (snr_target_db / 10) * noise_power / sig_power)
        z_sig *= scale
        patch_act = [p * scale for p in patch_act]
        sig_power *= scale ** 2
    z = np.tile(z_sig, (1, n_reps)) + Gb @ amps + noise   # trial t = rep * C + c
    meta = {"snr_db": 10 * np.log10(sig_power / noise_power) if sig_power > 0 else -np.inf,
            "sig_power": sig_power, "noise_power": noise_power, "bg_power": bg_power, "rank": r,
            "Q_effective": [s["Q"] * scale for s in sources], "scale": scale}
    return z.reshape(r, n_reps, C).astype(np.float32), meta, patch_act
