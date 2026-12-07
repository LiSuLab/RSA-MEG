"""Group B (REVIEW_SIM_G1 section 7) evaluation helpers: pure functions, no file I/O.

New file (launch condition L1: evaluate.py and everything the running G2 driver imports stay byte-identical).
Definitions are the ones frozen in sim_config.json (outcomes.overlap_secondary, outcomes.two_source_exclusive_truth,
outcomes.contralateral_peak, outcomes.psf_prediction, fig2d_export.selected_realisation_rule).
"""
import numpy as np

from simlib import stats as st

# two-source exclusive labels
OUTSIDE, STRONG, WEAK, AMBIGUOUS = 0, 1, 2, 3


# ---------------------------------------------------------------- DV-B9 overlap metrics (B5)
def overlap_metrics(sig, truth, patch_vertices):
    """S = suprathreshold set, T = kernel-specific truth region, P = morphed patch union.
    patch_hit: some cluster of S contains a vertex of P. Clusters partition S, so this is S n P != empty."""
    S = np.asarray(sig, bool)
    T = np.asarray(truth, bool)
    P = np.asarray(patch_vertices, np.int64)
    nS, nT, nST = int(S.sum()), int(T.sum()), int((S & T).sum())
    return {"patch_hit": bool(S[P].any()) if P.size else False,
            "dice_T": (2.0 * nST / (nS + nT)) if nS > 0 else 0.0,
            "precision_T": (nST / nS) if nS > 0 else None,
            "recall_T": (nST / nT) if nT > 0 else None,
            "extent": nS, "extent_frac": nS / S.size}


# ---------------------------------------------------------------- contralateral sentinel (B6)
def is_contralateral(ple_geo, sentinel):
    return ple_geo is not None and float(ple_geo) >= float(sentinel)


# ---------------------------------------------------------------- two-source exclusive truth (B2)
def exclusive_labels(T_s, T_w, psf_s, psf_w, ratio):
    """Mutually exclusive truth for the two-source arm, exactly the frozen rule (outcomes.two_source_exclusive_truth):
    q_p = psfmean_p / max(psfmean_p) (the quantity whose half-max defines T_p). Every vertex of T_s u T_w goes to the
    patch with the larger q; vertices of T_s n T_w with max(q)/min(q) <= ratio are AMBIGUOUS (credited to neither);
    exact ties are AMBIGUOUS. Patch-union vertices get no special treatment (T_p already contains them).
    Returns int8 labels (OUTSIDE / STRONG / WEAK / AMBIGUOUS)."""
    T_s, T_w = np.asarray(T_s, bool), np.asarray(T_w, bool)
    q_s = np.asarray(psf_s, np.float64) / float(np.max(psf_s))
    q_w = np.asarray(psf_w, np.float64) / float(np.max(psf_w))
    U = T_s | T_w
    lab = np.full(T_s.size, OUTSIDE, np.int8)
    lab[U & (q_s > q_w)] = STRONG
    lab[U & (q_w > q_s)] = WEAK
    hi, lo = np.maximum(q_s, q_w), np.minimum(q_s, q_w)
    lab[T_s & T_w & (hi <= ratio * lo)] = AMBIGUOUS
    lab[U & (q_s == q_w)] = AMBIGUOUS
    return lab


def patch_label_counts(labels, P_s, P_w):
    """Diagnostic: how the exclusive rule labels the vertices of each morphed patch union."""
    names = {OUTSIDE: "outside", STRONG: "strong", WEAK: "weak", AMBIGUOUS: "ambiguous"}
    out = {}
    for nm, P in (("strong_patch", P_s), ("weak_patch", P_w)):
        lv = labels[np.asarray(P, np.int64)]
        out[nm] = {names[k]: int(np.sum(lv == k)) for k in names}
    return out


def region_counts(labels):
    return {"n_weak_exclusive_vertices": int(np.sum(labels == WEAK)), "n_strong_exclusive_vertices": int(np.sum(labels == STRONG)),
            "n_ambiguous_vertices": int(np.sum(labels == AMBIGUOUS))}


WEAK_FIELD_PREFIXES = ("n_weak_only", "n_both", "rate_weak_only", "rate_both")


def apply_weak_evaluability(s, labels, strong_site, weak_site, mod, kernel):
    """FIX GB-1 (orchestrator decision 1), labelling only: weak-source detection is evaluable only if the weak-exclusive
    region is non-empty. If it is empty, no cluster peak can carry the WEAK label, so every weak / both count and rate is
    structurally 0: those fields become None and a note is added. Strong counts and false-cluster counts are kept."""
    s.update(region_counts(labels))
    s["weak_detection_evaluable"] = s["n_weak_exclusive_vertices"] > 0
    if not s["weak_detection_evaluable"]:
        for k in list(s):
            if k == "n_weak_detected_exclusive" or k.startswith(WEAK_FIELD_PREFIXES):
                s[k] = None
        s["weak_detection_note"] = (f"not evaluable: the {strong_site} and {weak_site} PSF regions do not separate in "
                                    f"{mod.upper()} under {kernel}")
    return s


def classify_two_source(group_map, sig, adj, labels):
    """Each cluster is credited by the label of its peak vertex. Category in {both, strong_only, weak_only, neither}
    x false cluster (peak outside T_s u T_w) yes / no; clusters peaking on AMBIGUOUS vertices are counted separately."""
    cl = st.clusters(np.asarray(sig, bool), adj)
    n = {OUTSIDE: 0, STRONG: 0, WEAK: 0, AMBIGUOUS: 0}
    for c in cl:
        pk = c[np.argmax(group_map[c])]
        n[int(labels[pk])] += 1
    s, w = n[STRONG] > 0, n[WEAK] > 0
    cat = "both" if (s and w) else ("strong_only" if s else ("weak_only" if w else "neither"))
    return {"excl_category": cat, "excl_false_cluster": n[OUTSIDE] > 0, "excl_n_clusters_strong": n[STRONG],
            "excl_n_clusters_weak": n[WEAK], "excl_n_clusters_ambiguous": n[AMBIGUOUS], "excl_n_clusters_false": n[OUTSIDE],
            "n_clusters": len(cl)}


# ---------------------------------------------------------------- bootstrap (vectorised, paired = resample realisations)
def boot_ci(x, n_boot, rng, stat="median"):
    """95 % percentile bootstrap CI of the median / mean of x (realisations resampled with replacement)."""
    x = np.asarray([v for v in x if v is not None and np.isfinite(v)], np.float64)
    if x.size < 2:
        return [None, None]
    idx = rng.integers(0, x.size, size=(n_boot, x.size))
    b = np.median(x[idx], axis=1) if stat == "median" else x[idx].mean(1)
    return [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


def summarise(x, n_boot, rng, stat="median"):
    x = [v for v in x if v is not None and np.isfinite(v)]
    if not x:
        return {"n": 0, stat: None, "ci95": [None, None]}
    f = np.median if stat == "median" else np.mean
    return {"n": len(x), stat: float(f(x)), "ci95": boot_ci(x, n_boot, rng, stat)}


# ---------------------------------------------------------------- PSF prediction band (B8)
def psf_prediction(psfmean, dist_geo, dist_eu, patch_vertices, xyz, centroid, sentinel):
    """Noise-free prediction: PLE of the argmax of the mean PSF map; PSF-weighted SD over its half-max region."""
    pg, pe, pk = st.ple(psfmean, dist_geo, dist_eu, patch_vertices)
    half = psfmean >= 0.5 * psfmean.max()
    return {"peak_vertex": int(pk), "ple_geo_mm": pg, "ple_eu_mm": pe, "peak_contralateral": is_contralateral(pg, sentinel),
            "sd_halfmax_mm": st.spatial_dispersion(psfmean, half, xyz, centroid), "n_halfmax_vertices": int(half.sum())}


# ---------------------------------------------------------------- Fig 2d selection rule (B11)
def select_median_realisation(rs, values):
    """The realisation whose value equals the cell median (lower median if the count is even; ties -> lowest r)."""
    vals = np.asarray(values, np.float64)
    srt = np.sort(vals)
    med = float(srt[(len(srt) - 1) // 2])
    r_sel = min(r for r, v in zip(rs, vals) if v == med)
    return int(r_sel), med
