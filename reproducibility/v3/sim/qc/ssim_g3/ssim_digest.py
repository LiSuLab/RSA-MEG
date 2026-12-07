"""S-SIM: number extraction for the G2 writers' digest. Read-only on W-B results; writes G2_DIGEST_NUMBERS.json in qc/ssim_g3."""
import sys, json, hashlib
from pathlib import Path
import numpy as np
sys.path.insert(0, "/Users/mickey/Documents/Codex/rsa-soto-2026-10-03/revision_20261204_v3/sim/qc/ssim_g3")
from ssim_g3 import exact_signed_rank, RES, OUT, SENT

CODES = ["uniform", "heterogeneous", "mixed", "pure_pattern"]
SITES, RADS = ["HG", "STG", "IFG"], [5, 15]
METH = ["U1", "U2", "U3", "M1", "M2", "M2e", "M2d"]
LEVELS = ["E1", "E2", "E3", "S2"]
FC = ("true_plus_false", "only_false")
TRUE = ("only_true", "true_plus_false")
rng = np.random.default_rng(20261207)


def md5(p):
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


def med(x):
    x = [v for v in x if v is not None and np.isfinite(v)]
    return float(np.median(x)) if x else None


def bci(x, stat):
    x = np.asarray([v for v in x if v is not None and np.isfinite(v)], float)
    if x.size < 2:
        return [None, None]
    b = x[rng.integers(0, x.size, size=(10000, x.size))]
    s = np.median(b, 1) if stat == "median" else b.mean(1)
    return [round(float(np.percentile(s, 2.5)), 4), round(float(np.percentile(s, 97.5)), 4)]


def r4(v):
    return None if v is None else round(float(v), 4)


def summ(rs):
    det = [r for r in rs if r["detected"]]
    ipsi = [r["ple_geo"] for r in det if r["ple_geo"] < SENT]
    return {"n": len(rs), "n_detected": len(det), "n_true_detected": sum(r["outcome"] in TRUE for r in rs),
            "n_false_containing": sum(r["outcome"] in FC for r in rs), "n_only_true": sum(r["outcome"] == "only_true" for r in rs),
            "ple_geo_median_det_ipsi": r4(med(ipsi)), "n_ple_ipsi": len(ipsi), "n_contra_det": len(det) - len(ipsi),
            "ple_eu_median_det": r4(med([r["ple_eu"] for r in det])),
            "peak_in_truth_det": sum(r["peak_in_truth"] for r in det),
            "sd_median_det": r4(med([r["sd"] for r in det if r["sd"] is not None])),
            "extent_median_det": r4(med([r["extent"] for r in det])), "dice_mean_all": r4(np.mean([r["dice_T"] for r in rs])),
            "dice_mean_det": r4(np.mean([r["dice_T"] for r in det])) if det else None,
            "precision_median_det": r4(med([r["precision_T"] for r in det])), "recall_median_det": r4(med([r["recall_T"] for r in det])),
            "n_patch_hit": sum(r["patch_hit"] for r in rs)}


def paired(A, B):
    ks = sorted(set(A) & set(B))
    a, b = [A[k] for k in ks], [B[k] for k in ks]
    both = [(x, y) for x, y in zip(a, b) if x["detected"] and y["detected"]]
    ipsi = [(x, y) for x, y in both if x["ple_geo"] < SENT and y["ple_geo"] < SENT]
    d = [x["ple_geo"] - y["ple_geo"] for x, y in both]
    di = [x["ple_geo"] - y["ple_geo"] for x, y in ipsi]
    ex = exact_signed_rank(d, "wilcox") if any(v != 0 for v in d) else None
    fc = [float(x["outcome"] in FC) - float(y["outcome"] in FC) for x, y in zip(a, b)]
    dice = [x["dice_T"] - y["dice_T"] for x, y in zip(a, b)]
    ext = [x["extent"] - y["extent"] for x, y in both]
    return {"n_pairs": len(ks), "n_both": len(both), "n_both_ipsi": len(ipsi),
            "ple_geo_diff_median_ipsi": r4(med(di)), "ple_geo_diff_ci": bci(di, "median"),
            "ple_eu_diff_median": r4(med([x["ple_eu"] - y["ple_eu"] for x, y in both])),
            "n_A_closer": sum(v < 0 for v in d), "n_B_closer": sum(v > 0 for v in d), "n_tie": sum(v == 0 for v in d),
            "wilcoxon_exact_two_sided_p_all_both": None if ex is None else float("%.3g" % min(1.0, 2 * min(ex["p_greater_U1_less"], ex["p_less_M2_less"]))),
            "fc_diff_mean": r4(np.mean(fc)), "fc_diff_ci": bci(fc, "mean"),
            "dice_diff_mean_all": r4(np.mean(dice)), "dice_diff_ci": bci(dice, "mean"),
            "extent_diff_median_both": r4(med(ext)), "extent_diff_ci": bci(ext, "median"),
            "A_det_B_not": sum(x["detected"] and not y["detected"] for x, y in zip(a, b)),
            "B_det_A_not": sum(y["detected"] and not x["detected"] for x, y in zip(a, b)),
            "A_true_B_not_true": sum(x["outcome"] in TRUE and y["outcome"] not in TRUE for x, y in zip(a, b)),
            "B_true_A_not_true": sum(y["outcome"] in TRUE and x["outcome"] not in TRUE for x, y in zip(a, b))}


out = {"provenance": {"script": "ssim_digest.py", "inputs_md5": {}}}
for mod in ("meg", "eeg"):
    src = RES / f"outcomes_{mod}.jsonl"
    out["provenance"]["inputs_md5"][src.name] = md5(src)
    idx = {}
    with open(src) as fh:
        for line in fh:
            r = json.loads(line)
            idx.setdefault((r["cell_key"], r["key"], r["inference"]), {})[(r["cell_key"], r["r"])] = r

    def recs(codes, level, key, sites=SITES, rads=RADS, inf="maxstat"):
        o = {}
        for c in codes:
            for s in sites:
                for rd in rads:
                    o.update(idx.get((f"{mod}_{c}_{s}_{rd}_{level}", key, inf), {}))
        return o
    M = {}
    for grp in CODES + ["all"]:
        cs = CODES if grp == "all" else [grp]
        M[grp] = {m: summ(list(recs(cs, "E2", f"MNE|{m}|20").values())) for m in METH}
    out[f"{mod}_E2_by_code_method"] = M
    P = {}
    for grp in CODES + ["all"]:
        cs = CODES if grp == "all" else [grp]
        P[grp] = {f"{A}-{B}": paired(recs(cs, "E2", f"MNE|{A}|20"), recs(cs, "E2", f"MNE|{B}|20"))
                  for A, B in [("M2", "U1"), ("M1", "U1"), ("M2", "U3"), ("M2e", "M2"), ("M2d", "M2"), ("M2e", "U1"), ("M2d", "U1")]}
    out[f"{mod}_E2_paired"] = P
    out[f"{mod}_levels_det"] = {lv: {m: summ(list(recs(CODES, lv, f"MNE|{m}|20").values()))["n_detected"] for m in METH} for lv in LEVELS}
    out[f"{mod}_levels_det_true"] = {lv: {m: summ(list(recs(CODES, lv, f"MNE|{m}|20").values()))["n_true_detected"] for m in METH} for lv in LEVELS}
    # per patch at E2, all codes (PSF section)
    out[f"{mod}_E2_by_patch"] = {f"{s}_{rd}": {m: summ(list(recs(CODES, "E2", f"MNE|{m}|20", [s], [rd]).values())) for m in METH}
                                 for s in SITES for rd in RADS}
    # dSPM analogue of H_Q1 condition
    out[f"{mod}_dSPM_E2_mixed_M2-U1"] = paired(recs(["mixed"], "E2", "dSPM|M2|20"), recs(["mixed"], "E2", "dSPM|U1|20"))
    # misspecification (HG_15 mixed E2)
    ck = f"{mod}_mixed_HG_15_E2"
    out[f"{mod}_misspec"] = {m: summ(list(idx[(ck, f"MNE|{m}|20", "maxstat")].values())) for m in
                             ["U1", "U2", "U2mis", "M1", "M1mis", "M2", "M2mis", "M2emis", "M2dmis"]}
    # contrasts file: CI counts over the 96 cells x MNE x maxstat
    C = json.loads((RES / f"contrasts_{mod}.json").read_text())["contrasts"]
    cc = {}
    for con in ["M2-U1", "M1-U1", "M2-U3", "M2e-M2", "M2d-M2", "M2e-U1", "M2d-U1"]:
        for lvsel in ("all", "E2"):
            ent = [v for k, v in C.items() if k.endswith(f"|MNE|maxstat|{con}") and (lvsel == "all" or k.split("|")[0].endswith("_E2"))]
            def cnt(field):
                lo = sum(1 for v in ent if v[field]["ci95"][0] is not None and v[field]["ci95"][0] > 0)
                hi = sum(1 for v in ent if v[field]["ci95"][1] is not None and v[field]["ci95"][1] < 0)
                ev = sum(1 for v in ent if v[field]["ci95"][0] is not None)
                return {"n_cells": len(ent), "n_evaluable": ev, "ci_above_0": lo, "ci_below_0": hi}
            cc[f"{con}|{lvsel}"] = {f: cnt(f) for f in ("ple_geo_diff_both_detected_ipsilateral", "false_containing_rate_diff", "dvb9_dice_T_diff_all_paired", "dvb9_patch_hit_diff")}
    out[f"{mod}_contrast_ci_counts"] = cc
    # per-cell M2-U3 and M1-U1 at E2 mixed from the contrasts file
    out[f"{mod}_contrasts_E2_mixed"] = {f"{s}_{rd}|{con}": {k: C[f"{mod}_mixed_{s}_{rd}_E2|MNE|maxstat|{con}"][k] for k in
                                        ("n_both_detected", "ple_geo_diff_both_detected_ipsilateral", "false_containing_rate_diff")}
                                        for s in SITES for rd in RADS for con in ("M2-U3", "M1-U1")}
    # sensor
    S = json.loads((RES / f"sensor_detection_{mod}.json").read_text())
    sens = {}
    for k in ("sensor|U1ch_max", "sensor|CN_true_group"):
        for lv in LEVELS:
            for grp in CODES + ["all"]:
                cs = CODES if grp == "all" else [grp]
                n = nd = 0
                for c in cs:
                    for s in SITES:
                        for rd in RADS:
                            e = S["cells"][f"{mod}_{c}_{s}_{rd}_{lv}|{k}"]
                            n += e["n"]; nd += e["n_detected"]
                sens[f"{k}|{lv}|{grp}"] = [nd, n]
    sens["twosource"] = {k: S["cells"].get(f"{mod}_twosource|{k}") for k in ("sensor|U1ch_max", "sensor|CN_true_group")}
    out[f"{mod}_sensor"] = sens
    # two-source
    CS = json.loads((RES / f"cell_summary_{mod}.json").read_text())["cells"]
    out[f"{mod}_twosource"] = {m: {k: CS[f"{mod}_twosource|MNE|{m}|20|maxstat"].get(k) for k in
                                   ("n_realisations", "n_detected", "weak_detection_evaluable", "n_weak_exclusive_vertices", "n_strong_detected_exclusive",
                                    "n_weak_detected_exclusive", "n_both", "n_strong_only", "n_weak_only", "n_neither", "n_any_false_cluster",
                                    "n_realisations_with_ambiguous_peak")} for m in METH}
    out[f"{mod}_twosource_regions"] = json.loads((RES / f"twosource_overlap_{mod}.json").read_text())["regions_per_kernel"]["MNE"]
    # PSF
    out[f"{mod}_psf"] = {k: v for k, v in json.loads((RES / f"psf_prediction_{mod}.json").read_text())["entries"].items() if k.startswith("MNE|")}
    # Q2
    Q = json.loads((RES / f"q2_pareto_{mod}.json").read_text())["fronts"]
    qq = {}
    for f, v in Q.items():
        rows = v["settings"]
        qq[f] = {"n_settings": len(rows), "n_realisations": v["n_realisations"],
                 "front": [{k: rw[k] for k in ("index", "covariance", "radius_mm", "method", "normalisation", "fidelity_model_mean", "fidelity_model_ci95",
                                               "sd_median_detected", "sd_ci95", "ple_geo_median_detected_ipsilateral", "n_detected", "bootstrap_front_frequency")}
                           for rw in rows if rw["on_front"]],
                 "top_bootstrap": sorted([[rw["bootstrap_front_frequency"], rw["covariance"], rw["radius_mm"], rw["method"]] for rw in rows], reverse=True)[:4],
                 "best_fidelity": max([[rw["fidelity_model_mean"], rw["covariance"], rw["radius_mm"], rw["method"], rw["n_detected"]] for rw in rows]),
                 "main_effects": v["main_effects"]}
    out[f"{mod}_q2"] = qq
(OUT / "G2_DIGEST_NUMBERS.json").write_text(json.dumps(out, indent=1, default=str))
out["provenance"]["script_md5"] = md5(__file__)
(OUT / "G2_DIGEST_NUMBERS.json").write_text(json.dumps(out, indent=1, default=str))
print("ok")
