"""Spec 3.6 H_Q1 verdict, written by code into sim/results/H_Q1_verdict.json.

Primary: MEG, MNE, level E2, mixed code, pooled over 3 sites x 2 sizes (6 cells x R realisations), M2 vs U1 at the
main searchlight radius, max-statistic inference (spec 3.4 primary), on the SAME realisations (paired by file).
(a) geodesic PLE, realisations where both detect: one-sided Wilcoxon signed-rank on (M2 - U1), H1 M2 < U1
    (zero_method 'wilcox': zero differences dropped, as scipy's default; the number of zero pairs is reported).
(b) false-containing rate (true+false or only false) M2 - U1 over all realisations: 95% percentile bootstrap CI,
    10,000 resamples of realisations (paired).
Verdict: Supported if p_a < 0.05 and CI_b upper < +0.05; Reversed if the opposite one-sided p < 0.05; else Not supported.
--test: run on results/g1_test/outcomes_meg.jsonl (any cells) to exercise the code; writes results/g1_test/H_Q1_verdict_TEST.json.
"""
import sys
import json
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from simlib.common import CFG, RESULTS, utcnow, write_json, provenance, log

import numpy as np
import scipy
from scipy.stats import wilcoxon

H = CFG["hq1"]
RAD = int(CFG["methods"]["searchlight_radius_mm"])
ALPHA = CFG["inference"]["alpha"]


def load(path, test):
    pairs = {}
    with open(path) as fh:
        for line in fh:
            r = json.loads(line)
            if r["inference"] != "maxstat" or r["kernel"] != H["inverse"] or int(r["sl_radius"]) != RAD:
                continue
            if r["method"] not in ("U1", "M2") or "ple_geo" not in r:
                continue
            if not test:
                if not (r["modality"] == H["modality"] and r["level"] == H["level"] and r["code"] == H["code"]
                        and r["site"] in H["sites"] and float(r["radius"]) in H["radii_mm"] and r["kind"] == "signal"):
                    continue
            pairs.setdefault(r["file"], {})[r["method"]] = r
    return [v for v in pairs.values() if "U1" in v and "M2" in v]


def p_method(d):
    """S-SIM G3 F2, labelling only: what wilcoxon(d, zero_method="wilcox") with scipy's defaults (method="auto",
    correction=False) computes for these differences (scipy 1.16 method="auto" rule)."""
    d = np.asarray(d, float)
    nz = d[d != 0]
    n0, nt = int(d.size - nz.size), int(np.sum(np.unique(np.abs(nz), return_counts=True)[1] > 1))
    drop = f"zero differences dropped (zero_method='wilcox', {n0} of {d.size}, n = {nz.size})"
    if d.size <= 50 and not (n0 or nt):
        how = f"exact null distribution (scipy method='auto', n = {d.size} <= 50, no zeros or ties)"
    elif d.size <= 13:
        how = f"exact permutation distribution (scipy method='auto', zeros or ties with n = {d.size} <= 13); {drop}"
    else:
        why = f"n = {d.size} > 50" if d.size > 50 else f"zeros or ties with n = {d.size} > 13"
        how = (f"asymptotic normal approximation (scipy method='auto', {why}; {n0} zeros, {nt} tie groups); {drop}; "
               "tie-corrected variance; no continuity correction (correction=False)")
    return f"one-sided Wilcoxon signed-rank; {how}; scipy {scipy.__version__}"


def verdict(pairs, seed_key):
    both = [p for p in pairs if p["U1"]["detected"] and p["M2"]["detected"]]
    d = np.array([p["M2"]["ple_geo"] - p["U1"]["ple_geo"] for p in both])
    res = {"n_pairs": len(pairs), "n_both_detect": len(both), "n_zero_diff": int(np.sum(d == 0)) if d.size else 0}
    nz = d[d != 0] if d.size else d
    if nz.size >= 1:
        res["p_a_M2_less"] = float(wilcoxon(d, alternative="less", zero_method="wilcox").pvalue)
        res["p_a_U1_less"] = float(wilcoxon(d, alternative="greater", zero_method="wilcox").pvalue)
    else:
        res["p_a_M2_less"] = res["p_a_U1_less"] = None
    res["p_method"] = p_method(d) if nz.size >= 1 else None     # S-SIM G3 F2 (label only)
    res["median_diff_mm"] = float(np.median(d)) if d.size else None
    res["mean_diff_mm"] = float(np.mean(d)) if d.size else None
    fc = lambda r: r["outcome"] in ("true_plus_false", "only_false")
    x = np.array([fc(p["M2"]) - fc(p["U1"]) for p in pairs], float)
    res["false_rate_M2"] = float(np.mean([fc(p["M2"]) for p in pairs])) if pairs else None
    res["false_rate_U1"] = float(np.mean([fc(p["U1"]) for p in pairs])) if pairs else None
    res["false_rate_diff"] = float(x.mean()) if x.size else None
    rng = np.random.default_rng([CFG["seed_master"], sum(map(ord, seed_key))])
    if x.size:
        idx = rng.integers(0, x.size, size=(H["n_boot"], x.size))
        bs = x[idx].mean(1)
        res["false_rate_diff_ci95"] = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
    else:
        res["false_rate_diff_ci95"] = [None, None]
    pa, prev, ub = res["p_a_M2_less"], res["p_a_U1_less"], res["false_rate_diff_ci95"][1]
    if pa is not None and ub is not None and pa < ALPHA and ub < 0.05:
        res["verdict"] = "Supported"
    elif prev is not None and prev < ALPHA:
        res["verdict"] = "Reversed"
    else:
        res["verdict"] = "Not supported"
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--test-tag", default="default")
    a = ap.parse_args()
    t0 = utcnow()
    src = ((RESULTS / "g1_test" / a.test_tag) if a.test else RESULTS) / "outcomes_meg.jsonl"
    pairs = load(src, a.test)
    res = verdict(pairs, "hq1")
    res.update({"spec": "V3_EXECUTION_SPEC 3.6", "condition": H, "searchlight_radius_mm": RAD, "inference": "maxstat",
                "test_mode": a.test, "caveat": "RSA maps cannot be sharper than the resolution matrix allows; 'Supported' means the univariate maps of these codes are noisier or more mislocalised, not super-resolution."})
    if not a.test:
        n_exp = len(H["sites"]) * len(H["radii_mm"]) * json.loads((RESULTS / "compute_plan.json").read_text())["R"]
        res["n_expected_pairs"] = n_exp
        res["complete"] = res["n_pairs"] == n_exp
        if not res["complete"]:                                # FIX-A4 / B7: no verdict label on incomplete data
            res["verdict"] = "INCOMPLETE"
    res["provenance"] = provenance(__file__, inputs=[src], start=t0)
    out = (RESULTS / "g1_test" / a.test_tag / "H_Q1_verdict_TEST.json") if a.test else (RESULTS / "H_Q1_verdict.json")
    write_json(out, res)
    log(json.dumps({k: res[k] for k in ("n_pairs", "n_both_detect", "p_a_M2_less", "false_rate_diff_ci95", "verdict")}))


if __name__ == "__main__":
    main()
