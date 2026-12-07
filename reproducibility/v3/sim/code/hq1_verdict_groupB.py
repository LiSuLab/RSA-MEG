"""Spec 3.6 H_Q1 verdict with the Group B fixes (REVIEW_SIM_G1 B5, B6, B7), W-B. NEW file (launch condition L1).

The primary test and the verdict rule are the reviewed ones: hq1_verdict.load and hq1_verdict.verdict are called
unchanged (same pooling, same Wilcoxon, same bootstrap seed "hq1"), so the label is bit-identical to the reviewed code.
Group B changes only what is reported around it:
  B6  mean_diff_mm (corrupted by the 10,000 mm cross-hemisphere sentinel) is removed; mean_diff_mm_ipsilateral is
      computed on pairs where neither peak is contralateral and labelled so; contralateral peaks are counted. The
      pre-specified Wilcoxon keeps them by rank (unchanged).
  B7  verdict "INCOMPLETE" if the pooled cells do not hold every planned realisation (as before); counts n_detected_U1,
      n_detected_M2, n_zero_diff, n_contralateral and a per-cell breakdown.
  B5  secondary companions, labelled added_after_pilot_G1 true, in_verdict false: the identical one-sided Wilcoxon on
      Euclidean PLE and the DV-B9 overlap metrics (patch_hit, Dice_T, precision_T, recall_T, extent).
  Spec 3.4 stop rule (DV-B11a): if MNE|U1|20 or MNE|M2|20 is marked fwer_not_controlled in thresholds_meg.json, the
      matched-FWER comparison is not made: verdict "EXCLUDED (FWER not controlled)" (statistics still reported).
  hq1_verdict_groupB.py [--test --test-tag T]  -> results/H_Q1_verdict.json (test: results/g1_test/T/H_Q1_verdict_TEST.json)
"""
import sys
import json
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from simlib.common import CFG, RESULTS, utcnow, write_json, provenance, log, rng_for, md5_file
import hq1_verdict as hv                       # reviewed (read-only use)
import groupb_metrics as gb

import numpy as np
from scipy.stats import wilcoxon

H = CFG["hq1"]
RAD = hv.RAD
OV = CFG["outcomes"]["overlap_secondary"]
SENT = float(CFG["outcomes"]["ple_cross_hemisphere_geodesic_mm"])
N_BOOT = int(OV["n_boot"])
SECONDARY = {"added_after_pilot_G1": True, "in_verdict": False}
FC = ("true_plus_false", "only_false")


def one_sided(d):
    d = np.asarray(d, float)
    if d.size == 0 or not np.any(d != 0):
        return None, None
    return (float(wilcoxon(d, alternative="less", zero_method="wilcox").pvalue),
            float(wilcoxon(d, alternative="greater", zero_method="wilcox").pvalue))


def counts(pairs):
    both = [p for p in pairs if p["U1"]["detected"] and p["M2"]["detected"]]
    d = np.array([p["M2"]["ple_geo"] - p["U1"]["ple_geo"] for p in both])
    contra = [p for p in both if p["U1"]["contralateral_peak"] or p["M2"]["contralateral_peak"]]
    ipsi = [p for p in both if not (p["U1"]["contralateral_peak"] or p["M2"]["contralateral_peak"])]
    di = np.array([p["M2"]["ple_geo"] - p["U1"]["ple_geo"] for p in ipsi])
    return {"n_pairs": len(pairs), "n_detected_U1": int(sum(p["U1"]["detected"] for p in pairs)),
            "n_detected_M2": int(sum(p["M2"]["detected"] for p in pairs)), "n_both_detect": len(both),
            "n_zero_diff": int(np.sum(d == 0)) if d.size else 0,
            "n_contralateral_U1_detected": int(sum(p["U1"]["detected"] and p["U1"]["contralateral_peak"] for p in pairs)),
            "n_contralateral_M2_detected": int(sum(p["M2"]["detected"] and p["M2"]["contralateral_peak"] for p in pairs)),
            "n_contralateral_both_detected_pairs": len(contra),
            "median_diff_mm_ipsilateral": float(np.median(di)) if di.size else None,
            "mean_diff_mm_ipsilateral": float(np.mean(di)) if di.size else None,
            "n_ipsilateral_pairs": len(ipsi),
            "false_rate_M2": float(np.mean([p["M2"]["outcome"] in FC for p in pairs])) if pairs else None,
            "false_rate_U1": float(np.mean([p["U1"]["outcome"] in FC for p in pairs])) if pairs else None}


def companions(pairs, rng):
    both = [p for p in pairs if p["U1"]["detected"] and p["M2"]["detected"]]
    de = np.array([p["M2"]["ple_eu"] - p["U1"]["ple_eu"] for p in both])
    pl, pg = one_sided(de)
    eu = dict(SECONDARY, label="secondary: Euclidean PLE, identical test to H_Q1(a) (FIX-B5)",
              definition=OV["euclidean_ple_companion"], n_both_detect=len(both), n_zero_diff=int(np.sum(de == 0)) if de.size else 0,
              p_M2_less=pl, p_U1_less=pg, p_method=hv.p_method(de) if pl is not None else None,  # S-SIM G3 F2
              median_diff_mm=float(np.median(de)) if de.size else None)
    dv = dict(SECONDARY, label=OV["label"], definitions={k: OV[k] for k in ("patch_hit", "dice_T", "precision_T", "recall_T", "extent")})
    for m in ("U1", "M2"):
        rs = [p[m] for p in pairs]
        det = [r for r in rs if r["detected"]]
        dv[m] = {"n_patch_hit": int(sum(r["patch_hit"] for r in rs)), "patch_hit_rate": float(np.mean([r["patch_hit"] for r in rs])) if rs else None,
                 "dice_T_mean_all": float(np.mean([r["dice_T"] for r in rs])) if rs else None,
                 "precision_T_median_detected": float(np.median([r["precision_T"] for r in det])) if det else None,
                 "recall_T_median_detected": float(np.median([r["recall_T"] for r in det])) if det else None,
                 "extent_median_detected": float(np.median([r["extent"] for r in det])) if det else None}
    dv["dice_T_diff_M2_minus_U1_all_paired"] = gb.summarise([p["M2"]["dice_T"] - p["U1"]["dice_T"] for p in pairs], N_BOOT, rng, "mean")
    dv["dice_T_diff_M2_minus_U1_both_detected"] = gb.summarise([p["M2"]["dice_T"] - p["U1"]["dice_T"] for p in both], N_BOOT, rng, "mean")
    dv["patch_hit_diff_M2_minus_U1"] = gb.summarise([float(p["M2"]["patch_hit"]) - float(p["U1"]["patch_hit"]) for p in pairs],
                                                    N_BOOT, rng, "mean")
    return {"euclidean_ple_wilcoxon": eu, "dvb9_overlap": dv}


def uncontrolled_primary_keys(base, test):
    p = base / "thresholds_meg.json"
    if not p.exists():
        if test:
            return [], None
        raise SystemExit(f"{p} missing")
    fnc = set(json.loads(p.read_text()).get("fwer_not_controlled", []))
    return sorted(k for k in (f"{H['inverse']}|U1|{RAD}", f"{H['inverse']}|M2|{RAD}") if k in fnc), p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--test-tag", default="default")
    a = ap.parse_args()
    t0 = utcnow()
    base = (RESULTS / "g1_test" / a.test_tag) if a.test else RESULTS
    src = base / "outcomes_meg.jsonl"
    pairs = hv.load(src, a.test)                               # reviewed selection
    res = hv.verdict(pairs, "hq1")                             # reviewed test + rule, unchanged
    res.pop("mean_diff_mm", None)                              # FIX-B6
    res.pop("median_diff_mm", None)                            # S-SIM G3 F1: includes the 10,000 mm sentinels
    res.update(counts(pairs))                                  # FIX-B7 counts (n_pairs, n_both_detect, n_zero_diff identical)
    cells = {}
    for p in pairs:
        cells.setdefault(p["U1"]["cell_key"], []).append(p)
    res["per_cell"] = {ck: counts(v) for ck, v in sorted(cells.items())}
    rng, seed = rng_for("groupB_hq1_companions")
    res["secondary_companions"] = companions(pairs, rng)
    res["secondary_companions"]["seed"] = seed
    res["spec"] = "V3_EXECUTION_SPEC 3.6; Group B (REVIEW_SIM_G1 B5-B7)"
    res.update({"condition": H, "searchlight_radius_mm": RAD, "inference": "maxstat", "test_mode": a.test,
                "contralateral_note": "pairs with a contralateral (10,000 mm sentinel) peak keep their rank in the pre-specified Wilcoxon; they are excluded from the ipsilateral median / mean and counted",
                "caveat": "RSA maps cannot be sharper than the resolution matrix allows; 'Supported' means the univariate maps of these codes are noisier or more mislocalised, not super-resolution."})
    if not a.test:
        n_exp = len(H["sites"]) * len(H["radii_mm"]) * json.loads((RESULTS / "compute_plan.json").read_text())["R"]
        res["n_expected_pairs"] = n_exp
        res["complete"] = res["n_pairs"] == n_exp
    nc, thr_path = uncontrolled_primary_keys(base, a.test)
    res["fwer_not_controlled_primary_keys"] = nc
    if not a.test and not res["complete"]:                     # FIX-A4 / B7
        res["verdict"] = "INCOMPLETE"
    elif nc:                                                   # spec 3.4 stop rule: no matched-FWER comparison
        res["verdict"] = "EXCLUDED (FWER not controlled)"
    inputs = [src] + ([thr_path] if thr_path else [])
    man = base / "manifest_runs_meg.json"
    res["provenance"] = provenance(__file__, inputs=inputs, start=t0,
                                   extra={"hq1_verdict_py_md5": md5_file(Path(hv.__file__)),
                                          "manifests_md5": {man.name: md5_file(man) if man.exists() else None}})
    out = (base / "H_Q1_verdict_TEST.json") if a.test else (RESULTS / "H_Q1_verdict.json")
    write_json(out, res)
    log(json.dumps({k: res[k] for k in ("n_pairs", "n_both_detect", "n_contralateral_both_detected_pairs", "p_a_M2_less",
                                        "false_rate_diff_ci95", "verdict")}))


if __name__ == "__main__":
    main()
