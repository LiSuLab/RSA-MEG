"""derive_supp.py -- derived numbers and checks for the v3 Supplementary figure legends S1-S7 and Supplementary
Table S-lev (W-E2, update 10, 2026-12-06).

Writes v3/manuscript/supp/derived/supp_derived.json. Uses the Deriver class of manuscript/derived/derive_main.py
(imported, not edited); same value format: value, op (copy | count | sum | min | max), formula, sources.

Why a derived file exists here:
  (a) N of Supplementary Table S-lev: realisations per method and level, summed over the 24 EEG cells
      (4 codes x 6 patches, MNE, 20 mm, maxstat) of cell_summary_eeg.json, whose keys contain '|';
  (b) copies of leaves whose JSON keys contain '|' (FigS5 / q2_pareto facets 'meg|HG', fronts '<site>|crossnobis')
      or '/' (group_theory_c4.json map keys 'crossnobis/C_Lxx/window_[50, 250]');
  (c) a value that stands for many identical leaves (e.g. n = 150 per method and code in FigS4): the copy takes
      one leaf and a check asserts that every leaf it stands for is equal.
"checks" records every fact the legends and the table state about these files (equalities with the G2 digest,
with group_fusion.json and group_theory_c4.json, uniform n, window grids); the script exits 1 if one fails.
Rules: reads only v3 result files (results_remote/, figures/out/ caption facts) and the main/q3 derived files;
counting, sums, min/max and copies only; no typed-in result numbers. The constants below are design labels.

Usage: python3 derive_supp.py [--out PATH]
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, "/Users/jingmin/Downloads/rsa_v2_experiments/v3/manuscript/derived")
sys.path.insert(0, "/Users/jingmin/Downloads/rsa_v2_experiments/v3/local_integrity/code")
import _common as C  # noqa: E402  (W-A helpers; imported, never edited)
from derive_main import Deriver, METHODS, CODES, PATCHES, as_count  # noqa: E402  (imported, never edited)

V3 = C.ROOT / "v3"
OUT = V3 / "manuscript" / "supp" / "derived" / "supp_derived.json"

DN = "results_remote/sim_qc/G2_DIGEST_NUMBERS.json"
CSE = "results_remote/sim/cell_summary_eeg.json"
QP = "results_remote/sim/q2_pareto_{mod}.json"
FUS = "results_remote/real/group/group_fusion.json"
TC4 = "results_remote/real/group/group_theory_c4.json"
GC4 = "results_remote/real/group/group_c4.json"
AP = "results_remote/real/models/analysis_plan_v1.json"
MF = "results_remote/real/models/MODELS_FROZEN.json"
Q3D = "manuscript/derived/q3_derived.json"
MD = "manuscript/derived/main_derived.json"
CF = "figures/out/FigS{n}.caption_facts.json"

# --- design labels (not results) -------------------------------------------------------------------------
LEVELS = ("E1", "E2", "E3", "S2")  # three fixed source energies and the fixed-sensor-SNR level (snr_levels.json)
TABLE_METHODS = ("U1", "M1")  # Table S-lev columns (SYNTHESIS_STORY_v2 Q1.1)
KERNEL, RADIUS_LABEL, INFER = "MNE", "20", "maxstat"  # primary inverse, searchlight radius label, inference (spec 3.3)
SITES_Q2 = ("HG", "STG")  # Q2 sites (spec 3.8)
S7_MULTI = ("C_L04", "C_L05", "C_L08", "C_L11")  # maps listed in FigS7 caption facts as holding >1 significant cluster
ALPHA_KEY = ("stats", "alpha", "value")


def derive(d):
    def cfg(*keys):
        return d.get("local_integrity/config_A.json", *keys)

    alpha = cfg(*ALPHA_KEY)
    # ================= Supplementary Table S-lev: EEG true detections per level =============================
    for lev in LEVELS:
        n_per_method, n_cells = {}, {}
        for m in TABLE_METHODS:
            keys = [f"eeg_{c}_{p}_{lev}|{KERNEL}|{m}|{RADIUS_LABEL}|{INFER}" for c in CODES for p in PATCHES]
            cells = d.get(CSE, "cells")
            missing = [k for k in keys if k not in cells]
            d.check(f"S-lev: all {len(keys)} EEG cells of {m} at level {lev} exist", not missing, missing)
            tru = sum(cells[k]["n_only_true"] + cells[k]["n_true_plus_false"] for k in keys)
            dn = d.get(DN, "eeg_levels_det_true", lev, m)
            d.check(f"S-lev: summed true detections of {m} at level {lev} equal the G2 digest "
                    f"(eeg_levels_det_true/{lev}/{m})", tru == dn, f"cells {tru}, digest {dn}")
            n_per_method[m] = sum(cells[k]["n_realisations"] for k in keys)
            n_cells[m] = len(keys)
            per_cell = {cells[k]["n_realisations"] for k in keys}
            d.check(f"S-lev: every EEG cell of {m} at level {lev} holds the same number of realisations",
                    len(per_cell) == 1, sorted(per_cell))
            d.check(f"S-lev: outcomes of {m} at level {lev} sum to the realisations in every cell",
                    all(cells[k]["n_only_true"] + cells[k]["n_true_plus_false"] + cells[k]["n_only_false"]
                        + cells[k]["n_none"] == cells[k]["n_realisations"] for k in keys))
        d.check(f"S-lev: U1 and M1 have the same N at level {lev}", n_per_method["U1"] == n_per_method["M1"],
                n_per_method)
        srcs = [d.src(CSE, "cells", f"eeg_{c}_{p}_{lev}|{KERNEL}|U1|{RADIUS_LABEL}|{INFER}", "n_realisations")
                for c in CODES for p in PATCHES]
        d.put(f"slev_{lev}_n", n_per_method["U1"], "sum",
              f"realisations per method at level {lev}: sum of n_realisations over the {len(srcs)} EEG cells "
              f"(4 codes x 6 patches, MNE, 20 mm, maxstat); equal for U1 and M1 (checked)", srcs)
    n_lev = {lev: d.vals[f"slev_{lev}_n"]["value"] for lev in LEVELS}
    d.check("S-lev: N is the same at every level", len(set(n_lev.values())) == 1, n_lev)
    k0 = f"eeg_{CODES[0]}_{PATCHES[0]}_E2|{KERNEL}|U1|{RADIUS_LABEL}|{INFER}"
    d.put("slev_n_cells", len(CODES) * len(PATCHES), "count",
          "EEG cells pooled per method and level: 4 codes x 6 patches (keys checked to exist)",
          [d.src(CSE, "cells")])
    d.copy("slev_n_per_cell", CSE, "cells", k0, "n_realisations")
    d.check("S-lev: N = cells x realisations per cell at every level",
            all(n == d.vals["slev_n_cells"]["value"] * d.vals["slev_n_per_cell"]["value"] for n in n_lev.values()),
            n_lev)

    # ================= Supplementary Fig S1 =============================================================
    cf1 = d.get(CF.format(n=1), "panels", "S1")
    ntok = d.get(MF, "n_tokens")
    d.check("S1: manner-class counts sum to the number of target words (MODELS_FROZEN n_tokens)",
            sum(cf1["manner_counts"].values()) == ntok, (cf1["manner_counts"], ntok))
    cont = {k: v["n_distinct_values"] for k, v in cf1["models"].items()}
    d.check("S1: every graded model RDM has one value per word pair (n_tokens x (n_tokens - 1) / 2)",
            all(cont[k] == ntok * (ntok - 1) // 2 for k in ("V2_M1", "V2_M2", "V2_M3", "V2_legacy32")), cont)
    d.check("S1: place and voicing RDMs are binary (same or different)",
            cont["EXP_place"] == 2 and cont["EXP_voicing"] == 2, cont)
    d.check("S1: every RDM drawn is labelled exploratory (supplementary only)",
            all(v["label"] == "exploratory (supplementary only)" for v in cf1["models"].values()))

    # ================= Supplementary Fig S2 =============================================================
    cf2 = d.get(CF.format(n=2), "panels", "S2")
    g = d.get(GC4, "crossnobis/A1/window_[50, 250]")
    d.check("S2: listeners equal the group C4 A1 crossnobis map's listeners (group_c4.json; Fig 6a, main R9)",
            cf2["n"] == g["n"] and cf2["subjects"] == g["subjects"], (cf2["n"], g["n"]))
    d.check("S2: the C4 window of the maps is the analysis-plan C4 window",
            d.get(GC4, "crossnobis/A1/window_[50, 250]") is not None and list(d.get(AP, "c4", "window_ms")) == [50, 250]
            and "window_[50, 250]" in cf2["source"], d.get(AP, "c4", "window_ms"))
    d.check("S2: per-listener maps average to the group map (caption facts assertion)",
            "equals C4_maps.npz crossnobis_A1_mean" in cf2["check"], cf2["check"])
    d.check("S2: colour limits are symmetric", cf2["colour_scale"]["limits"][0] == -cf2["colour_scale"]["limits"][1])

    # ================= Supplementary Fig S3 =============================================================
    pm = d.get(CF.format(n=3), "panels", "S3", "per_modality")
    pts = [(mod, m, i, p) for mod in pm for m in pm[mod] for i, p in enumerate(pm[mod][m]["points"])]
    d.check("S3: 7 methods x 2 modalities x 6 patches drawn, none without an observed value",
            len(pts) == len(METHODS) * 2 * len(PATCHES)
            and all(pm[mod][m]["n_points_without_observed_value"] == 0 for mod in pm for m in pm[mod]), len(pts))
    d.check("S3: every point rests on the same number of realisations", len({p["n"] for *_, p in pts}) == 1,
            sorted({p["n"] for *_, p in pts}))
    d.copy("s3_n_per_point", CF.format(n=3), "panels", "S3", "per_modality", "meg", "U1", "points", 0, "n")
    nple = [p["n_ple_ipsi"] for *_, p in pts]
    srcs = [d.src(CF.format(n=3), "panels", "S3", "per_modality", mod, m, "points", i, "n_ple_ipsi")
            for mod, m, i, _ in pts]
    d.put("s3_n_ple_min", min(nple), "min", "fewest detected realisations with an ipsilateral peak behind a point", srcs)
    d.put("s3_n_ple_max", max(nple), "max", "most detected realisations with an ipsilateral peak behind a point", srcs)
    d.check("S3: realisations behind each median lie within the detected ones",
            all(p["n_ple_ipsi"] <= p["n_detected"] <= p["n"] for *_, p in pts))
    d.check("S3: the S3 realisations equal 4 codes x the realisations per code (Q2 / cell n)",
            d.vals["s3_n_per_point"]["value"] == len(CODES) * d.vals["slev_n_per_cell"]["value"])

    # ================= Supplementary Fig S4 =============================================================
    c4 = d.get(CF.format(n=4), "panels", "S4", "counts")
    ds = [(mod, code, m, v) for mod in c4["dSPM"] for code in c4["dSPM"][mod] for m, v in c4["dSPM"][mod][code].items()]
    d.check("S4: dSPM counts cover 2 modalities x 4 codes x 7 methods", len(ds) == 2 * len(CODES) * len(METHODS), len(ds))
    d.check("S4: every dSPM count has the same n", len({v["n_realisations"] for *_, v in ds}) == 1)
    d.check("S4: dSPM outcomes sum to n", all(v["n_only_true"] + v["n_true_plus_false"] + v["n_only_false"] + v["n_none"]
                                               == v["n_realisations"] for *_, v in ds))
    d.copy("s4_dspm_n", CF.format(n=4), "panels", "S4", "counts", "dSPM", "meg", "uniform", "U1", "n_realisations")
    d.check("S4: dSPM n = 6 patches x the realisations per cell",
            d.vals["s4_dspm_n"]["value"] == len(PATCHES) * d.vals["slev_n_per_cell"]["value"])
    ts = [v for mod in c4["two_source"] for m, v in c4["two_source"][mod].items() if m != "_note"]
    d.check("S4: every two-source count has the same n", len({v["n_realisations"] for v in ts}) == 1)
    d.copy("s4_two_n", CF.format(n=4), "panels", "S4", "counts", "two_source", "meg", "U1", "n_realisations")
    d.check("S4: weak-source detection is evaluable in MEG and not in EEG for every method",
            all(v["weak_detection_evaluable"] for v in c4["two_source"]["meg"].values())
            and not any(v["weak_detection_evaluable"] for m, v in c4["two_source"]["eeg"].items() if m != "_note"))
    ms = [v for mod in c4["misspec"] for v in c4["misspec"][mod].values()]
    d.check("S4: every misspecification count has the same n", len({v["n_realisations"] for v in ms}) == 1)
    d.copy("s4_mis_n", CF.format(n=4), "panels", "S4", "counts", "misspec", "meg", "U2", "n_realisations")
    d.check("S4: misspecification counts match the G2 digest (meg_misspec, true detections and n)",
            all(c4["misspec"]["meg"][m]["n_only_true"] + c4["misspec"]["meg"][m]["n_true_plus_false"]
                == d.get(DN, "meg_misspec", m, "n_true_detected")
                and c4["misspec"]["meg"][m]["n_realisations"] == d.get(DN, "meg_misspec", m, "n")
                for m in ("U2", "U2mis", "M1", "M1mis")))

    # ================= Supplementary Fig S5 =============================================================
    pf = d.get(CF.format(n=5), "panels", "S5", "per_facet")
    nset, nodet = {}, {}
    for mod in ("meg", "eeg"):
        for site in SITES_Q2:
            s = d.get(QP.format(mod=mod), "fronts", f"{site}|crossnobis", "settings")
            nset[(mod, site)] = len(s)
            nodet[(mod, site)] = sum(x["n_detected"] == 0 for x in s)
            f = pf[f"{mod}|{site}"]
            d.check(f"S5: caption facts {mod}|{site} match q2_pareto (settings, settings without a detection)",
                    f["n_settings"] == len(s) and f["n_without_detection"] == nodet[(mod, site)])
            d.check(f"S5: every {mod} {site} setting has the Q2 number of realisations (main_derived q2_n_realisations)",
                    all(x["n"] == d.get(MD, "values", "q2_n_realisations", "value") for x in s))
            rad = sorted({x["radius_mm"] for x in s})
            d.check(f"S5: {mod} {site} radii span the config Q2 radii", rad == [float(r) for r in cfg("schematic", "q2_radii_mm", "value")], rad)
    d.check("S5: every facet holds the same number of settings", len(set(nset.values())) == 1, nset)
    d.put("s5_n_settings", nset[("meg", "HG")], "count", "crossnobis Q2 settings per facet (covariance x radius x "
          "normalisation); equal in all four facets (checked)",
          [d.src(QP.format(mod="meg"), "fronts", "HG|crossnobis", "settings")])
    d.check("S5: settings without a detection occur only in the MEG STG facet",
            all(v == 0 for k, v in nodet.items() if k != ("meg", "STG")), nodet)
    d.put("s5_meg_stg_no_det", nodet[("meg", "STG")], "count",
          "MEG STG crossnobis Q2 settings with n_detected = 0 (not drawn)",
          [d.src(QP.format(mod="meg"), "fronts", "STG|crossnobis", "settings")])

    # ================= Supplementary Fig S6 =============================================================
    p6 = d.get(CF.format(n=6), "panels", "S6")
    fus = d.load(FUS)
    d.check("S6: listeners equal group_fusion.json", p6["n"] == fus["n"] and p6["subjects"] == fus["subjects"])
    for kind in ("partial", "plain"):
        sig = [c for c in fus[kind]["clusters"] if c["p_fwer"] < alpha]
        cs = p6["clusters"][kind]["significant_clusters"]
        d.check(f"S6: {kind}: the caption facts' significant clusters are group_fusion.json's, a single positive one",
                len(sig) == 1 == len(cs) and sig[0]["sign"] == "positive" == cs[0]["sign"]
                and sig[0]["n_nodes"] == cs[0]["n_nodes"] and sig[0]["p_fwer"] == cs[0]["p_fwer"],
                [(c["n_nodes"], c["p_fwer"]) for c in sig])
        d.check(f"S6: {kind}: n_signs = 2^n (exhaustive)", fus[kind]["n_signs"] == 2 ** fus[kind]["n"]
                == p6["clusters"][kind]["n_signs"])
    q3 = d.load(Q3D)["values"]
    w = p6["windows_ms"]
    d.check("S6: the fusion window grid is the sensor window grid (q3_derived window tokens)",
            w[0][0] == q3["win_span_start_ms"]["value"] and w[1][1] == q3["win_span_end_ms"]["value"]
            and w[0][1] - w[0][0] == q3["win_width_ms"]["value"] and p6["window_step_ms"] == q3["win_step_ms"]["value"],
            (w, p6["window_step_ms"]))
    d.check("S6: the fusion grid has the sensor number of windows (q3_derived n_windows)",
            (w[1][0] - w[0][0]) / p6["window_step_ms"] + 1 == q3["n_windows"]["value"], q3["n_windows"]["value"])
    for mod, ev in (("meg", True), ("eeg", False)):
        r = d.get(f"results_remote/sim/twosource_overlap_{mod}.json", "regions_per_kernel", "MNE")
        d.check(f"S4: {mod.upper()} weak-exclusive region under MNE is {'non-empty' if ev else 'empty'} and matches "
                f"weak_detection_evaluable", (r["n_weak_exclusive"] > 0) == ev == r["weak_detection_evaluable"],
                r["n_weak_exclusive"])
    d.check("S6: two-sided test", "two-sided" in fus["test"] and "two-sided" in p6["test"])
    d.load(MD)

    # ================= Supplementary Fig S7 =============================================================
    p7 = d.get(CF.format(n=7), "panels", "S7")
    multi_cf = {k.split("|")[1] for k in p7["maps_with_more_than_one_significant_cluster"]}
    multi_res = set()
    for dist in ("crossnobis", "correlation"):
        for L in range(13):
            key = f"{dist}/C_L{L:02d}/window_[50, 250]"
            e = d.get(TC4, key)
            sig = [c for c in e["clusters"] if c["p_fwer"] < alpha]
            if len(sig) > 1:
                multi_res.add((dist, f"C_L{L:02d}"))
            cm = p7["maps"][f"{dist}|C_L{L:02d}"]
            d.check(f"S7: {dist} C_L{L:02d}: caption-facts significant clusters equal group_theory_c4.json",
                    [(c["n_nodes"], c["p_fwer"]) for c in sig] == [(c["n_nodes"], c["p_fwer"]) for c in cm["significant_clusters"]]
                    and e["n"] == cm["n"] == q3["c_sl_n"]["value"] and e["n_signs"] == cm["n_signs"] == q3["c_sl_n_signs"]["value"]
                    and "two-sided" in e["test"])
    d.check("S7: maps with more than one significant cluster are crossnobis L04, L05, L08, L11 only",
            multi_res == {("crossnobis", L) for L in S7_MULTI} and multi_cf == set(S7_MULTI), sorted(multi_res))
    d.check("S7: layers with a significant cluster match q3_derived (11 crossnobis, 3 correlation keys)",
            p7["layers_with_a_significant_cluster"]["crossnobis"] == q3["c_sl_cn_nlayers"]["value"]
            and p7["layers_with_a_significant_cluster"]["correlation"] == q3["c_sl_corr_nlayers"]["value"])
    for L in S7_MULTI:
        key = f"crossnobis/{L}/window_[50, 250]"
        cl = d.get(TC4, key, "clusters")
        sig = [i for i, c in enumerate(cl) if c["p_fwer"] < alpha]
        i2 = sig[1]
        cfc = p7["maps_with_more_than_one_significant_cluster"][f"crossnobis|{L}"][1]
        d.check(f"S7: second significant cluster of crossnobis {L} equals the caption facts",
                cl[i2]["n_nodes"] == cfc["n_nodes"] and cl[i2]["p_fwer"] == cfc["p_fwer"]
                and cl[i2]["n_nodes"] < cl[sig[0]]["n_nodes"], (cl[i2]["n_nodes"], cl[i2]["p_fwer"]))
        tag = L.replace("C_L", "l")
        d.put(f"s7_cn_{tag}_c2_nodes", cl[i2]["n_nodes"], "copy",
              "copied leaf; the JSON key contains '/', which the token syntax cannot address",
              [d.src(TC4, key, "clusters", i2, "n_nodes")])
        d.put(f"s7_cn_{tag}_c2_p", cl[i2]["p_fwer"], "copy",
              "copied leaf; the JSON key contains '/', which the token syntax cannot address",
              [d.src(TC4, key, "clusters", i2, "p_fwer")])
    d.check("S7: colour limit is symmetric and below the largest |t|",
            p7["colour_scale"]["t"][0] == -p7["colour_scale"]["t"][1] < 0 < p7["colour_scale"]["t"][1] <= p7["colour_scale"]["max_abs_t"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    d = Deriver(__file__)
    derive(d)
    out = {
        "description": "Derived numbers for the v3 Supplementary figure legends S1-S7 and Supplementary Table S-lev "
                       "(W-E2, update 10). Sums, counts, min/max and copies over v3 result files and caption facts. "
                       "Token form: {{num:manuscript/supp/derived/supp_derived.json:values/<key>/value|<fmt>}}.",
        "conventions": {"true_detection": "n_only_true + n_true_plus_false (spec 3.5)",
                        "slev_cells": "4 codes x 6 patches per level, EEG, MNE, 20 mm, maxstat"},
        "n_values": len(d.vals),
        "values": d.vals,
        "checks": d.checks,
        "checks_all_pass": all(c["pass"] for c in d.checks),
    }
    out["provenance"] = d.prov.block()
    C.dump_json(out, a.out)
    bad = [c for c in d.checks if not c["pass"]]
    print(json.dumps({"out": a.out, "n_values": len(d.vals), "n_checks": len(d.checks), "failed_checks": bad},
                     ensure_ascii=False, indent=1))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
