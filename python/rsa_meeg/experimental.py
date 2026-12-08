"""EXPERIMENTAL: MEG+EEG joint readout and fusion helpers (`rsa_meeg.experimental`).

These helpers are experimental in rsa_meeg 0.3: their interface and defaults can change in a later release, and
every call emits `ExperimentalWarning`. The validated defaults of 0.3 are the single-modality analyses in
`rsa_meeg.source` and `rsa_meeg.sensor`.

- joint readout: whitened MEG and EEG data stacked along the channel axis, so that one analysis reads both arrays;
- distance-sum fusion: crossnobis distances of each modality, each on its own whitened data and without per-feature
  normalisation, summed and then divided once by the joint feature count. With the same retained epochs in both
  modalities this equals crossnobis on the stacked block-whitened data (block-diagonal noise model that leaves out
  MEG-EEG noise cross-covariance).
"""
from __future__ import annotations

import warnings
from typing import Sequence

import numpy as np

from .v3core.real import rsa_core as _rc


class ExperimentalWarning(UserWarning):
    """Emitted by every helper of rsa_meeg.experimental."""


def _warn(name):
    warnings.warn(f"rsa_meeg.experimental.{name} is experimental in rsa_meeg 0.3", ExperimentalWarning, stacklevel=3)


def joint_whitened_data(*arrays, axis: int = 0):
    """EXPERIMENTAL. Stack separately whitened arrays (e.g. MEG and EEG) along the channel axis."""
    _warn("joint_whitened_data")
    if len(arrays) < 2:
        raise ValueError("give at least two arrays")
    return np.concatenate([np.asarray(a) for a in arrays], axis=axis)


def distance_sum_fusion(raw_rdms: Sequence[np.ndarray], n_features: Sequence[int]):
    """EXPERIMENTAL. Distance-sum fusion of crossnobis RDMs computed without per-feature normalisation
    (`rsa_core.crossnobis_windows(..., n_feat_norm=False)`): sum(raw_rdms) / sum(n_features), where n_features of a
    modality = n_channels x n_samples per window."""
    _warn("distance_sum_fusion")
    if len(raw_rdms) != len(n_features) or len(raw_rdms) < 2:
        raise ValueError("give at least two RDM arrays and one feature count per array")
    if any(int(n) <= 0 for n in n_features):
        raise ValueError("feature counts must be positive")
    shapes = {np.shape(r) for r in raw_rdms}
    if len(shapes) != 1:
        raise ValueError("the RDM arrays must have the same shape")
    return sum(np.asarray(r, dtype=np.float64) for r in raw_rdms) / float(sum(int(n) for n in n_features))


def fusion_rdms(Xw_list: Sequence[np.ndarray], mask, windows):
    """EXPERIMENTAL. Distance-sum fusion from whitened epochs of each modality (each (64, R, F_m, T)) on one shared
    mask (64, R): per-modality raw crossnobis, then `distance_sum_fusion`. Returns (fused (n_windows, 2016),
    list of raw per-modality RDMs, list of feature counts per window)."""
    _warn("fusion_rdms")
    mask = np.asarray(mask, dtype=bool)
    raws, nfeat = [], []
    for Xw in Xw_list:
        Xw = np.asarray(Xw)
        raw, _ = _rc.crossnobis_windows(Xw, mask, windows, n_feat_norm=False)
        raws.append(raw)
        nfeat.append([Xw.shape[2] * (w["i1"] - w["i0"]) for w in windows])
    nf = np.asarray(nfeat, dtype=np.float64)                 # (n_modalities, n_windows)
    fused = sum(raws) / nf.sum(0)[:, None]
    return fused, raws, nf.tolist()
