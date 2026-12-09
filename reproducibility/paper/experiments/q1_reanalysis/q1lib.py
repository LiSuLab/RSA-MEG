"""DV-B15 (v4 plan, Experiment D) helper functions: pure functions, no file I/O.

Definitions are frozen in $V/sim/q1_v4/APPENDIX_DV-B15.json. Functions re-implemented from the frozen v3 code
(not imported, so that nothing is written under $V/sim/code): clopper_pearson (evaluate.py), boot_ci / summarise
(groupb_metrics.py), spatial_dispersion (simlib/stats.py). Equivalence is checked numerically by the driver
(stored Clopper-Pearson intervals, stored PSF SDs, FigS3 medians).
"""
import zlib
from decimal import Decimal, ROUND_HALF_UP

import numpy as np
from scipy.stats import beta as beta_dist, binom, binomtest

MAPS = ["F", "U1", "U2", "U3", "M1", "M2", "M2d", "M2e"]
REP2 = ["U1rep2", "M1rep2", "M2rep2"]
RSA_VARIANTS = ["M1", "M2", "M2d", "M2e"]
CODES = ["uniform", "heterogeneous", "mixed", "pure_pattern"]
SITES = ["HG", "STG", "IFG"]
RADII = [5, 15]
LEVELS = ["E1", "E2", "E3"]
TRUE_OUTCOMES = ("only_true", "true_plus_false")
OUTCOMES = ("only_true", "true_plus_false", "only_false", "none")
CRITERIA = ["preset", "eu10", "eu20", "geo10"]
SENTINEL = 10000.0


# ------------------------------------------------------------------------------------------- per-realisation criteria
def _finite(x):
    return x is not None and np.isfinite(float(x))


def crit(rec, name):
    """True-detection indicator of one realisation record under a named criterion (appendix 'definitions')."""
    if name == "preset":
        return rec["outcome"] in TRUE_OUTCOMES
    if name == "clean":
        return rec["outcome"] == "only_true"
    if name == "any":
        return bool(rec["detected"])
    if name in ("eu10", "eu20"):
        lim = 10.0 if name == "eu10" else 20.0
        return bool(rec["detected"]) and _finite(rec["ple_eu"]) and float(rec["ple_eu"]) <= lim
    if name == "geo10":
        g = rec["ple_geo"]
        return (bool(rec["detected"]) and _finite(g) and float(g) < SENTINEL and not rec.get("contralateral_peak", False)
                and float(g) <= 10.0)
    raise ValueError(name)


def parse_cell(ck):
    """'<mod>_<code>_<site>_<radius>_<level>' -> dict (code may contain an underscore)."""
    mod, rest = ck.split("_", 1)
    code, site, rad, level = rest.rsplit("_", 3)
    return {"modality": mod, "code": code, "site": site, "radius": int(rad), "level": level}


# ------------------------------------------------------------------------------------------- intervals
def clopper_pearson(x, n, conf=0.95):
    """Exact (Clopper-Pearson) interval, as v3 evaluate.clopper_pearson."""
    a = 1 - conf
    lo = 0.0 if x == 0 else float(beta_dist.ppf(a / 2, x, n - x + 1))
    hi = 1.0 if x == n else float(beta_dist.ppf(1 - a / 2, x + 1, n - x))
    return lo, hi


def boot_ci(x, n_boot, rng, stat="median"):
    """95 % percentile bootstrap CI of the median / mean (as v3 groupb_metrics.boot_ci)."""
    x = np.asarray([v for v in x if v is not None and np.isfinite(v)], np.float64)
    if x.size < 2:
        return [None, None]
    idx = rng.integers(0, x.size, size=(n_boot, x.size))
    b = np.median(x[idx], axis=1) if stat == "median" else x[idx].mean(1)
    return [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


def summarise(x, n_boot, rng, stat="median"):
    """As v3 groupb_metrics.summarise."""
    x = [v for v in x if v is not None and np.isfinite(v)]
    if not x:
        return {"n": 0, stat: None, "ci95": [None, None]}
    f = np.median if stat == "median" else np.mean
    return {"n": len(x), stat: float(f(x)), "ci95": boot_ci(x, n_boot, rng, stat)}


def seed_for(*parts):
    s = "|".join(str(p) for p in parts)
    return [20261204, zlib.crc32(s.encode()) & 0x7FFFFFFF]


def spatial_dispersion(w_map, mask, xyz, centroid):
    """As v3 simlib.stats.spatial_dispersion."""
    w = w_map[mask]
    if w.size == 0:
        return float("nan")
    w = np.clip(w, 0, None)
    if w.sum() <= 0:
        return float("nan")
    d2 = np.sum((xyz[mask] - centroid[None, :]) ** 2, axis=1)
    return float(np.sqrt(np.sum(w * d2) / np.sum(w)))


# ------------------------------------------------------------------------------------------- paired tests
def binom_two_sided(b, n):
    """Exact two-sided p for b ~ Binomial(n, 1/2): min(1, 2 min(P[B <= b], P[B >= b]))."""
    if n == 0:
        return 1.0
    lo = float(binom.cdf(b, n, 0.5))
    hi = float(binom.sf(b - 1, n, 0.5))
    return min(1.0, 2.0 * min(lo, hi))


def stratified_exact_mcnemar(strata):
    """strata: list of (b_k, c_k). Exact conditional test (see appendix D5_paired_tests).
    Conditional on the discordant counts n_k, b_k ~ Bin(n_k, 1/2) independently, so B = sum b_k ~ Bin(N, 1/2)."""
    B = int(sum(b for b, c in strata))
    C = int(sum(c for b, c in strata))
    N = B + C
    p = binom_two_sided(B, N)
    p_scipy = float(binomtest(B, N, 0.5, alternative="two-sided").pvalue) if N > 0 else 1.0
    out = {"B_M1_only": B, "C_other_only": C, "N_discordant": N, "net_B_minus_C": B - C,
           "n_strata": len(strata), "n_strata_with_discordant": int(sum(1 for b, c in strata if b + c > 0)),
           "p_two_sided": p, "p_two_sided_scipy_binomtest": p_scipy,
           "log10_p_two_sided": (float(np.log10(p)) if p > 0 else None),
           "p_one_sided_B_greater": float(binom.sf(B - 1, N, 0.5)) if N else 1.0,
           "p_one_sided_B_less": float(binom.cdf(B, N, 0.5)) if N else 1.0}
    if N > 0:
        lo, hi = clopper_pearson(B, N, 0.95)
        out["prop_B_of_discordant"] = B / N
        out["prop_ci95_clopper_pearson"] = [lo, hi]
        out["conditional_odds_ratio_B_over_C"] = (B / C) if C > 0 else None
        out["odds_ratio_ci95_exact"] = [lo / (1 - lo) if lo < 1 else None, (hi / (1 - hi)) if hi < 1 else None]
    return out


def holm(pvals):
    """pvals: dict name -> p. Returns dict name -> adjusted p (Holm step-down)."""
    names = sorted(pvals, key=lambda k: (pvals[k], k))
    m = len(names)
    adj, running = {}, 0.0
    for i, k in enumerate(names):
        running = max(running, min(1.0, (m - i) * pvals[k]))
        adj[k] = running
    return adj


# ------------------------------------------------------------------------------------------- tiers
def tiers(cells, primary, tiebreak=None, n_tiers=3):
    """Sort cells ascending by primary[c] (then tiebreak[c] if given, then by cell name: deterministic; with
    tiebreak=None the order equals Python's stable sort of name-sorted cells), split into n_tiers equal parts."""
    if tiebreak is None:
        order = sorted(sorted(cells), key=lambda c: primary[c])
    else:
        order = sorted(cells, key=lambda c: (primary[c], tiebreak[c], c))
    k = len(order) // n_tiers
    assert k * n_tiers == len(order), "cells not divisible into equal tiers"
    return [order[i * k:(i + 1) * k] for i in range(n_tiers)]


def boundary_ties(cells, primary, parts):
    """For each tier boundary: the primary value on either side and how many cells share it."""
    vals = [primary[c] for c in cells]
    out = []
    for i in range(len(parts) - 1):
        a, b = primary[parts[i][-1]], primary[parts[i + 1][0]]
        out.append({"boundary": f"{i + 1}|{i + 2}", "last_value_lower_tier": a, "first_value_upper_tier": b,
                    "tie_straddles_boundary": bool(a == b), "n_cells_with_lower_value": vals.count(a),
                    "n_cells_with_upper_value": vals.count(b)})
    return out


def round1(x):
    """Round half away from zero to 1 decimal (regression rule)."""
    return float(Decimal(repr(float(x))).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP)) if x >= 0 else \
        -float(Decimal(repr(-float(x))).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


def round4(x):
    return float(Decimal(repr(float(x))).quantize(Decimal("0.0001"), rounding=ROUND_HALF_UP)) if x >= 0 else \
        -float(Decimal(repr(-float(x))).quantize(Decimal("0.0001"), rounding=ROUND_HALF_UP))
