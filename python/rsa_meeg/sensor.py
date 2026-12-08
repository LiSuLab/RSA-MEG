"""Sensor and ROI RSA with the 0.3 defaults (`rsa_meeg.sensor`).

Default: crossnobis with full normalisation (multivariate noise normalisation with the Ledoit-Wolf shrunk residual
covariance of all channels of one sensor type, or all sources of the ROI), with the correlation distance reported
alongside. A thin interface over the byte-identical v3 functions in `rsa_meeg.v3core.real.rsa_core`
(story-data convention) and `rsa_meeg.v3core.simlib.methods.sensor_crossnobis` (simulation convention).

Story-data convention (rsa_core):

- X: epochs, shape (64 conditions, n_repetitions, n_channels, n_samples); mask (64, n_repetitions) bool, True for a
  retained epoch (missing epochs are zeros in X);
- windows: list of dicts with sample indices 'i0' (inclusive) and 'i1' (exclusive);
- RDM vectors: upper triangle of the 64 x 64 matrix in `numpy.triu_indices(64, 1)` order (2016 pairs).

The rsa_core functions are written for 64 conditions; `sensor_rdms` checks this.
"""
from __future__ import annotations

from typing import Dict, Mapping, Optional, Sequence

import numpy as np

from . import defaults as _defaults
from .v3core.real import rsa_core as _rc
from .v3core.simlib import methods as _mt

N_CONDITIONS = _rc.C


def make_windows(n_samples: int, width: int, step: int, start: int = 0):
    """Sliding windows of `width` samples every `step` samples, as dicts with 'i0' and 'i1'."""
    if width < 1 or step < 1:
        raise ValueError("width and step must be positive")
    return [{"i0": i, "i1": i + width} for i in range(start, n_samples - width + 1, step)]


def _check(X, mask):
    X = np.asarray(X)
    mask = np.asarray(mask, dtype=bool)
    if X.ndim != 4:
        raise ValueError("X must have shape (64 conditions, n_repetitions, n_channels, n_samples)")
    if X.shape[0] != N_CONDITIONS:
        raise ValueError(f"the sensor/ROI functions of rsa_meeg {_defaults.VERSION} take {N_CONDITIONS} conditions; "
                         f"X has {X.shape[0]}")
    if mask.shape != X.shape[:2]:
        raise ValueError("mask must have shape (64, n_repetitions)")
    if not np.all(np.isfinite(X)):
        raise ValueError("X contains non-finite values")
    return X, mask


def whiten(X, mask):
    """Full noise normalisation: symmetric inverse square root of the Ledoit-Wolf residual covariance (pooled over
    retained epochs and samples). Returns (whitened X, whitening matrix, shrinkage)."""
    X, mask = _check(X, mask)
    Wm, shrink = _rc.whitener(X, mask)
    return _rc.apply_whitener(X, Wm), Wm, shrink


def sensor_rdms(X, mask, windows, *, normalisation: str = _defaults.SENSOR_ROI_NORMALISATION,
                also_correlation: bool = True) -> Dict[str, object]:
    """Time-resolved RDMs of one participant for one sensor type or ROI.

    Takes 64 conditions only: X of shape (64, n_repetitions, n_channels, n_samples), the design of the story data the
    v3 functions were written for. For other numbers of conditions use the MATLAB rsa_meeg.sensor_rdms, which accepts
    3 or more.

    normalisation: 'full' (default; crossnobis on Ledoit-Wolf whitened data). The correlation distance between
    condition-mean patterns (channels x samples of each window, not whitened) is returned alongside by default.

    Returns a dict: 'crossnobis' (n_windows, 2016), 'correlation' (n_windows, 2016) when also_correlation,
    'lw_shrinkage', 'crossnobis_min_fold_pairs', 'normalisation'."""
    if normalisation != "full":
        raise ValueError("sensor and ROI crossnobis uses full normalisation (normalisation='full')")
    X, mask = _check(X, mask)
    wins = list(windows)
    if not wins:
        raise ValueError("windows is empty")
    Wm, shrink = _rc.whitener(X, mask)
    Xw = _rc.apply_whitener(X, Wm)
    cn, nmin = _rc.crossnobis_windows(Xw, mask, wins)
    out = {"crossnobis": cn, "crossnobis_min_fold_pairs": nmin, "lw_shrinkage": shrink, "normalisation": "full"}
    if also_correlation:
        out["correlation"] = _rc.correlation_windows(X, mask, wins)
    return out


def compare_models(rdms, models: Mapping[str, np.ndarray], covariates: Sequence[np.ndarray] = (),
                   rank: bool = True) -> Dict[str, np.ndarray]:
    """(Partial) Spearman correlation of each data RDM row with each model RDM, with the covariate RDMs regressed
    out of data and model ranks (v3 `rsa_core.PartialSpearman`; rank=False gives partial Pearson).
    rdms: (n_windows, 2016). Returns model name -> (n_windows,) values."""
    ps = _rc.PartialSpearman(dict(models), list(covariates), rank=rank)
    return ps(np.atleast_2d(np.asarray(rdms, dtype=np.float64)))


def sensor_crossnobis_rho(z, model_rdm) -> Dict[str, float]:
    """Simulation convention: whole-array crossnobis RSA with full normalisation on whitened sensor data
    z (n_channels, n_repetitions, n_conditions), any number of conditions; Spearman rho with the model RDM."""
    from .source import model_rank_vector
    z = np.asarray(z)
    if z.ndim != 3:
        raise ValueError("z must have shape (n_channels, n_repetitions, n_conditions)")
    rho, shrink = _mt.sensor_crossnobis(z, [model_rank_vector(model_rdm)])
    return {"rho": rho[0], "lw_shrinkage": shrink}
