"""Group inference and benchmark scoring (`rsa_meeg.inference`).

Thin interface over the byte-identical v3 functions in `rsa_meeg.v3core.real.stats_real` (story data) and
`rsa_meeg.v3core.simlib.stats` (simulation benchmark).
"""
from __future__ import annotations

import numpy as np

from .v3core.real import stats_real as _sr
from .v3core.simlib import stats as _ss

# Largest group size for which the sign-flip tests enumerate every one of the 2**N sign patterns (exact tests).
# The analysis functions of the paper default to 13; the paper's N = 14 sensor analyses pass 14. With the default
# of 16, every group of up to 16 participants gets the exact test. Time (and, for the cluster tests, memory) grows
# with 2**N.
SIGNFLIP_MAX_EXHAUSTIVE = 16


def _check_max_exhaustive(max_exhaustive):
    if isinstance(max_exhaustive, bool) or not isinstance(max_exhaustive, (int, np.integer)) or max_exhaustive < 1:
        raise ValueError(f"max_exhaustive must be a positive integer, got {max_exhaustive!r}")
    return int(max_exhaustive)


def signflip_test(x, max_exhaustive=SIGNFLIP_MAX_EXHAUSTIVE):
    """One-sided (greater) sign-flip test of the group mean of x (one value per participant).

    Every sign pattern is enumerated for up to `max_exhaustive` participants (default 16; exact test); above that,
    10,000 random sign patterns (seed 0) are used. Returns a dict with 'mean', 'p_one_sided', 'n', 'n_signs', 'kind',
    'min_p', 'test'."""
    return _sr.signflip_one_sided(np.asarray(x, dtype=np.float64),
                                  max_exhaustive=_check_max_exhaustive(max_exhaustive))


def cluster_test_windows(X, p_thresh=0.05, max_exhaustive=SIGNFLIP_MAX_EXHAUSTIVE):
    """Two-sided sign-flip cluster-mass test over time windows. X (n_participants, n_windows). Every sign pattern is
    enumerated for up to `max_exhaustive` participants (default 16), random sign patterns above that."""
    return _sr.cluster_test_1d(np.asarray(X, dtype=np.float64), p_thresh=p_thresh,
                               max_exhaustive=_check_max_exhaustive(max_exhaustive))


def cluster_test_graph(X, adjacency, p_thresh=0.05, max_exhaustive=SIGNFLIP_MAX_EXHAUSTIVE):
    """Two-sided sign-flip cluster-mass test on a graph (sources) or on sources x windows.
    X (n_participants, n_sources) or (n_participants, n_sources, n_windows); adjacency: sparse, no self loops.
    Every sign pattern is enumerated for up to `max_exhaustive` participants (default 16), random sign patterns
    above that."""
    return _sr.cluster_test_graph(np.asarray(X, dtype=np.float64), adjacency, p_thresh=p_thresh,
                                  max_exhaustive=_check_max_exhaustive(max_exhaustive))


def estimation(x, alpha=0.05):
    """Mean with t-based CI and d_z with noncentral-t CI (descriptive summary for small groups)."""
    return _sr.estimation(np.asarray(x, dtype=np.float64), alpha=alpha)


def signflip_cluster_test(X, adjacency, alpha=0.05, max_exhaustive=SIGNFLIP_MAX_EXHAUSTIVE):
    """One-sided exhaustive sign-flip cluster-mass test on a mesh (simulation benchmark).
    X (n_participants, n_sources). The test always enumerates all 2**N sign patterns; it runs for up to
    `max_exhaustive` participants (default 16) and raises ValueError above that.
    Returns (significant-source mask, cluster p-values, observed max mass)."""
    X = np.asarray(X)
    m = _check_max_exhaustive(max_exhaustive)
    if X.ndim != 2:
        raise ValueError("X must have shape (n_participants, n_sources)")
    if X.shape[0] > m:
        raise ValueError(
            f"signflip_cluster_test is the exhaustive cluster sign-flip test and supports N <= max_exhaustive = {m} "
            f"participants (got N = {X.shape[0]}); raise max_exhaustive to run it on more participants, or use "
            f"cluster_test_graph (two-sided), which switches to random sign patterns above max_exhaustive")
    return _ss.signflip_cluster_test(X, adjacency, alpha=alpha, max_exact=m)


def maxstat_threshold(null_maxima, quantile=0.95):
    """Max-statistic threshold: the `quantile` of the group-map maxima of null groups (numpy linear
    interpolation, as in the v3 benchmark). A group map is significant where it exceeds the threshold."""
    v = np.asarray(null_maxima, dtype=np.float64)
    if v.ndim != 1 or v.size < 2 or not np.all(np.isfinite(v)):
        raise ValueError("null_maxima must be a finite 1-D array with at least 2 values")
    return float(np.quantile(v, quantile))


def score_clusters(group_map, significant, adjacency, truth_mask):
    """Benchmark outcome of one significance map: clusters are connected components of `significant`; a cluster is
    true when its peak (maximum of group_map in the cluster) lies in truth_mask. Returns (outcome, n_true, n_false),
    outcome in {'none', 'only_true', 'true_plus_false', 'only_false'}."""
    return _ss.classify(np.asarray(group_map), np.asarray(significant, dtype=bool), adjacency,
                        np.asarray(truth_mask, dtype=bool))


def peak_error(group_map, dist_geo, dist_eu, patch_vertices):
    """Peak localisation error of a group map: (geodesic mm, Euclidean mm, peak index), 0 when the peak lies in the
    source patch."""
    return _ss.ple(np.asarray(group_map), dist_geo, dist_eu, np.asarray(patch_vertices))
