"""Source-space searchlight RSA with the 0.3 defaults (`rsa_meeg.source`).

A thin interface over the byte-identical v3 functions in `rsa_meeg.v3core.simlib.methods`:

- correlation RSA (M1): `methods.searchlight_rsa(..., do_m1=True, do_m2=False)`;
- crossnobis with diagonal normalisation (M2d) and without normalisation (M2e): `methods.cv_pair_distances` +
  `methods.searchlight_rsa_diag`;
- cross-validated ANOVA map (U1): `methods.univariate`;
- neighbourhood ANOVA map (U3): the searchlight mean of U1 (`Searchlight.A_mean @ U1`), as in the v3 runs.

Data conventions (as in v3):

- Y: single-trial source estimates, shape (n_sources, n_repetitions, n_conditions), one trial per condition and
  repetition (balanced design, at least 2 repetitions);
- model RDM: a vector in `scipy.spatial.distance.pdist` order, i.e. the upper triangle in row-major order
  (`numpy.triu_indices(n_conditions, 1)`);
- searchlight: neighbourhoods from a sparse source-by-source distance matrix (geodesic distances in mm, the self
  distance stored as a small positive number) and a radius, built by `make_searchlight`.

Maps are Spearman correlations between each searchlight RDM and the model RDM (model ranks with ties averaged).
"""
from __future__ import annotations

from typing import Dict, Optional, Sequence

import numpy as np
from scipy.stats import rankdata

from . import defaults as _defaults
from .v3core.simlib import methods as _mt


def model_rank_vector(model_rdm) -> np.ndarray:
    """Centred, unit-norm average ranks of a model RDM vector (the form the v3 searchlight functions take)."""
    rk = rankdata(np.asarray(model_rdm, dtype=np.float64))
    rk = rk - rk.mean()
    return rk / np.linalg.norm(rk)


def make_searchlight(distances, radius_mm: float):
    """Neighbourhoods (distance <= radius_mm) from a sparse CSR source-by-source distance matrix.
    Returns the v3 `Searchlight` object (attributes: A membership matrix, A_mean, sizes, blocks)."""
    import scipy.sparse as sp
    D = sp.csr_matrix(distances)
    if D.shape[0] != D.shape[1]:
        raise ValueError("distances must be a square source-by-source matrix")
    if not np.all(D.diagonal() > 0):
        raise ValueError("store each source's self distance as a small positive number (v3: 1e-6 mm) so that every "
                         "neighbourhood contains its centre")
    return _mt.Searchlight(D, float(radius_mm))


def _check_trials(Y) -> np.ndarray:
    Y = np.asarray(Y)
    if Y.ndim != 3:
        raise ValueError("Y must have shape (n_sources, n_repetitions, n_conditions)")
    V, R, C = Y.shape
    if R < 2 or C < 3:
        raise ValueError("Y needs at least 2 repetitions and 3 conditions")
    if not np.issubdtype(Y.dtype, np.floating):
        Y = Y.astype(np.float64)
    if not np.all(np.isfinite(Y)):
        raise ValueError("Y contains non-finite values")
    return np.ascontiguousarray(Y)          # dtype kept: the v3 functions run on the caller's precision


def anova_maps(Y) -> Dict[str, np.ndarray]:
    """Cross-validated ANOVA map (U1) and classic F per source. Y (n_sources, n_repetitions, n_conditions)."""
    Y = _check_trials(Y)
    U1, F, _, _ = _mt.univariate(Y)
    return {"U1": U1, "F": F}


def neighbourhood_anova_map(U1, sl) -> np.ndarray:
    """Neighbourhood ANOVA map (U3): the mean of U1 over each searchlight neighbourhood."""
    U1 = np.asarray(U1)
    if U1.shape != (sl.V,):
        raise ValueError("U1 must have one value per source of the searchlight")
    return sl.A_mean @ U1


def searchlight_rsa(Y, sl, model_rdm, *, modality: str, method: Optional[str] = None, companion: bool = True,
                    rdm_centres: Sequence[int] = ()) -> Dict[str, object]:
    """Searchlight RSA map of one participant in source space, with the 0.3 defaults.

    modality: 'meg' or 'eeg'. method: None (the modality default), 'M1', 'M2d' or 'M2e' (crossnobis without
    normalisation). For EEG, method=None uses the
    EEG default when `rsa_meeg.defaults.EEG_EXPERIMENT_A_OUTCOME` is 'M1' or 'M2d' and raises
    `rsa_meeg.defaults.EEGMethodRequired` for the other values. method='M2' (full normalisation) raises ValueError.

    Returns a dict: 'method', 'method_name', 'map' (Spearman rho per source), 'companion' (U3, when companion=True),
    'companion_name', 'U1', 'rdms' (searchlight RDMs at rdm_centres), 'modality'."""
    m = _defaults.resolve_source_method(modality, method)
    Y = _check_trials(Y)
    V, R, C = Y.shape
    if sl.V != V:
        raise ValueError(f"searchlight has {sl.V} sources, Y has {V}")
    mr = model_rank_vector(model_rdm)
    if mr.size != C * (C - 1) // 2:
        raise ValueError(f"model RDM must have {C * (C - 1) // 2} entries for {C} conditions")
    U1, _, Ym, E = _mt.univariate(Y)
    if m == "M1":
        # do_m2=False: the residual factor F is unused, so a zero column fills the v3 signature.
        res = _mt.searchlight_rsa(Y, Ym, E, np.zeros((V, 1), np.float32), sl, [mr], do_m1=True, do_m2=False,
                                  rdm_centres=rdm_centres)
        rho, rdms = res["M1"][0], res["rdm_M1"]
    else:
        Dv = _mt.cv_pair_distances(Y)
        rvar = np.einsum("vn,vn->v", E, E) / E.shape[1]       # per-source residual variance, as in v3
        res = _mt.searchlight_rsa_diag(Dv, rvar, sl, [mr], rdm_centres=rdm_centres)
        rho, rdms = res[m][0], res["rdm_" + m]                # M2d or M2e
    mod = str(modality).lower()
    out = {"modality": mod, "method": m, "method_name": _defaults.METHOD_NAMES[m], "map": np.asarray(rho),
           "U1": U1, "rdms": rdms}
    if companion:
        cm = _defaults.SOURCE_COMPANION_MAP[mod]
        out["companion"] = neighbourhood_anova_map(U1, sl)
        out["companion_name"] = f"{_defaults.METHOD_NAMES[cm]} ({cm})"
    return out


def residual_variance(Y) -> np.ndarray:
    """Per-source residual variance (diagonal of E E^T / N, N = n_repetitions x n_conditions): the diagonal
    normalisation of M2d."""
    Y = _check_trials(Y)
    _, _, _, E = _mt.univariate(Y)
    return np.einsum("vn,vn->v", E, E) / E.shape[1]
