"""Pure scoring and test functions for Experiment A (DV-B13). Unit-tested in test_q2.py on toy data with known answers.

Definitions (frozen in APPENDIX_DV-B13_B14.json):
- significant set = vertices whose group statistic exceeds the key's null-calibrated max-statistic threshold (strict >);
  clusters = connected components of the significant set on the fsaverage ico4 adjacency; cluster peak = vertex of the
  maximum group statistic inside the cluster (v3 rule).
- criterion "eu10" (main): true if peak-to-nearest-morphed-patch-vertex Euclidean distance <= 10 mm, false if > 20 mm,
  neutral otherwise; "eu20": true <= 20 mm, false > 20 mm; "geo10": as eu10 with geodesic distance on fsaverage white
  (cross-hemisphere = 10,000 mm); "truth": true if the peak lies in the preset truth region, false otherwise.
- four outcomes: only_true (>=1 true, 0 false; neutral allowed) / true_plus_false / only_false / none
  (0 true and 0 false, neutral clusters or no cluster). detected = >=1 true cluster; clean = only_true.
"""
import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from scipy.stats import binom, wilcoxon

CRITERIA = {
    "eu10": {"field": "d_eu", "true_le": 10.0, "false_gt": 20.0},
    "eu20": {"field": "d_eu", "true_le": 20.0, "false_gt": 20.0},
    "geo10": {"field": "d_geo", "true_le": 10.0, "false_gt": 20.0},
    "truth": {"field": "in_truth"},
}


def clusters(mask, adj):
    idx = np.flatnonzero(mask)
    if idx.size == 0:
        return []
    sub = adj[idx][:, idx]
    n, lab = connected_components(sub, directed=False)
    return [idx[lab == k] for k in range(n)]


def cluster_records(g, sig, adj, dist_eu, dist_geo=None, truth=None):
    """One record per significant cluster: peak vertex, peak value, size, distances and truth-region membership."""
    out = []
    for c in clusters(sig, adj):
        pk = int(c[np.argmax(g[c])])
        rec = {"peak": pk, "peak_value": float(g[pk]), "size": int(c.size), "d_eu": float(dist_eu[pk])}
        if dist_geo is not None:
            rec["d_geo"] = float(dist_geo[pk])
        if truth is not None:
            rec["in_truth"] = bool(truth[pk])
        out.append(rec)
    return out


def classify(recs, criterion):
    """Counts of true / neutral / false clusters and the four-way outcome under one criterion."""
    cr = CRITERIA[criterion]
    nt = nn = nf = 0
    for r in recs:
        if criterion == "truth":
            if r["in_truth"]:
                nt += 1
            else:
                nf += 1
            continue
        d = r[cr["field"]]
        if d <= cr["true_le"]:
            nt += 1
        elif d > cr["false_gt"]:
            nf += 1
        else:
            nn += 1
    return {"n_true": nt, "n_neutral": nn, "n_false": nf, "outcome": four_outcome(nt, nf),
            "detected": nt > 0, "clean": nt > 0 and nf == 0}


def four_outcome(n_true, n_false):
    if n_true and not n_false:
        return "only_true"
    if n_true and n_false:
        return "true_plus_false"
    if n_false:
        return "only_false"
    return "none"


def peak_error_true(recs, criterion="eu10"):
    """Distance (Euclidean) of the true cluster peak closest to the patch; None if no true cluster."""
    cr = CRITERIA[criterion]
    d = [r["d_eu"] for r in recs if r[cr["field"]] <= cr["true_le"]]
    return float(min(d)) if d else None


def spread(g, adj, xyz):
    """P3 spread: RMS Euclidean distance to the map's strongest peak (global argmax) over the half-max region
    (vertices with value >= half the peak value that are connected to the peak). NaN if the peak value is <= 0."""
    pk = int(np.argmax(g))
    gp = float(g[pk])
    if not gp > 0:
        return float("nan"), 0, pk
    mask = g >= 0.5 * gp
    idx = np.flatnonzero(mask)
    sub = adj[idx][:, idx]
    _, lab = connected_components(sub, directed=False)
    reg = idx[lab == lab[np.searchsorted(idx, pk)]]
    d2 = np.sum((xyz[reg] - xyz[pk][None, :]) ** 2, axis=1)
    return float(np.sqrt(d2.mean())), int(reg.size), pk


def mcnemar_one_sided(a, b):
    """Exact one-sided McNemar test of H1: P(a) > P(b) on paired booleans. b_ = #(a & ~b), c_ = #(~a & b);
    p = P(X >= b_), X ~ Binomial(b_ + c_, 1/2); p = 1 if there are no discordant pairs."""
    a = np.asarray(a, bool)
    b = np.asarray(b, bool)
    assert a.shape == b.shape
    n10 = int(np.sum(a & ~b))
    n01 = int(np.sum(~a & b))
    n = n10 + n01
    p = float(binom.sf(n10 - 1, n, 0.5)) if n > 0 else 1.0
    return {"n_pairs": int(a.size), "n_a_only": n10, "n_b_only": n01, "n_both": int(np.sum(a & b)),
            "n_neither": int(np.sum(~a & ~b)), "rate_a": float(a.mean()) if a.size else None,
            "rate_b": float(b.mean()) if b.size else None, "p_one_sided": p}


def holm(pvals):
    """Holm step-down adjusted p-values for a dict name -> p (ties keep input order)."""
    names = list(pvals)
    p = np.array([pvals[n] for n in names], float)
    m = len(p)
    order = np.argsort(p, kind="stable")
    adj = np.empty(m)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (m - rank) * p[i]))
        adj[i] = run
    return {n: float(adj[k]) for k, n in enumerate(names)}


def wilcoxon_greater(x, y):
    """One-sided Wilcoxon signed-rank test of H1: x > y (paired), scipy defaults (method 'auto'), zero_method 'wilcox'
    (zero differences dropped and counted), as in the v3 H_Q1 test."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    d = x - y
    out = {"n_pairs": int(d.size), "n_zero": int(np.sum(d == 0)), "median_diff": float(np.median(d)) if d.size else None,
           "median_x": float(np.median(x)) if d.size else None, "median_y": float(np.median(y)) if d.size else None}
    if np.sum(d != 0) == 0:
        out.update(statistic=None, p_one_sided=1.0)
        return out
    res = wilcoxon(d, alternative="greater", zero_method="wilcox")
    out.update(statistic=float(res.statistic), p_one_sided=float(res.pvalue))
    return out


def stratified_bootstrap_rate_diff(a, b, strata, n_boot, rng):
    """Percentile bootstrap of mean(a) - mean(b) over paired units, resampled with replacement within strata (cells).
    Returns (point, lo2.5, hi97.5, draws)."""
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    strata = np.asarray(strata)
    d = a - b
    groups = [np.flatnonzero(strata == s) for s in np.unique(strata)]
    draws = np.empty(n_boot)
    n = d.size
    for k in range(n_boot):
        tot = 0.0
        for gi in groups:
            tot += d[gi[rng.integers(0, gi.size, gi.size)]].sum()
        draws[k] = tot / n
    return float(d.mean()), float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5)), draws


def threshold(values, q=0.95):
    """Max-statistic threshold = q-quantile of the null group maxima (numpy linear interpolation, as v3)."""
    return float(np.quantile(np.asarray(values, float), q))


def eeg_default_rule(clean_counts, median_peak_error):
    """Q4 EEG default: the RSA variant (M1 or M2d) with more clean detections in the EEG readout (pooled over all cells);
    tie -> smaller median peak error of the clean detections; exact tie on both -> 'tie' (reported, not broken)."""
    a, b = clean_counts["M1"], clean_counts["M2d"]
    if a != b:
        return ("M1" if a > b else "M2d"), "clean_count"
    ea, eb = median_peak_error["M1"], median_peak_error["M2d"]
    if ea is None or eb is None or ea == eb:
        return "tie", "unresolved"
    return ("M1" if ea < eb else "M2d"), "peak_error_tiebreak"
