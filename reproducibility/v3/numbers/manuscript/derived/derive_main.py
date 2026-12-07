"""derive_main.py -- derived numbers for the v3 main text (Q1/Q2 simulation, abstract, legends, tables; W-E2, 2026-12-06).

Writes v3/manuscript/derived/main_derived.json. Modelled on derive_q3.py. Every key under "values" holds
  value    one number (int for counts),
  op       copy | count | sum | min | max | arith,
  formula  plain-text rule,
  sources  list of {file (relative to v3/), json_path (list of keys; list indices as strings)}.

Why a derived file exists at all:
  (a) values that are not stored as one JSON leaf: sums over the 24 E2 cells of cell_summary_<mod>.json
      (true = n_only_true + n_true_plus_false, spec 3.5 / SYNTHESIS_STORY_v1 F1), ranges, counts, sign flips
      ("closer by" = minus a paired A - B difference), percentages (100 x a rate), H_Q1 counts;
  (b) "copy" values: single leaves whose JSON key contains '|' (e.g. cell_summary 'cells', REPORT_SIM_G3
      'null_fwer_primary', PANEL_FACTCHECK 'eeg_item6_sensor', q2_pareto 'fronts', psf_prediction 'entries',
      thresholds 'thresholds'). The token syntax of v3_numbers.py forbids '|' inside a key, so such leaves
      cannot be addressed by a token; the copy keeps the exact value and records the unambiguous key list.
      The same holds for group_sensor_sl.json, whose top-level keys contain '/' (e.g. 'grad/A1/H1').
Rules: reads only v3 result files under v3/results_remote/ (sim/, the supervisor-produced sim_qc/, and
real/group/group_sensor_sl.json, whose keys contain '/');
arithmetic, counting, min/max, sums and sign flips only; no new statistics or tests; no typed-in result
numbers. The only constants are the commented design labels below (method codes, codes, sites, patch radii,
level labels). "checks" records the qualitative claims of the main text that rest on these values
(orderings, equalities, signs, "every method except M2"); the script exits 1 if one fails.

Usage: python3 derive_main.py [--out PATH]
"""
import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, "/Users/jingmin/Downloads/rsa_v2_experiments/v3/local_integrity/code")
import _common as C  # noqa: E402  (W-A helpers: Provenance, md5, dump_json; imported, never edited)

V3 = C.ROOT / "v3"
OUT = V3 / "manuscript" / "derived" / "main_derived.json"

DN = "results_remote/sim_qc/G2_DIGEST_NUMBERS.json"
PF = "results_remote/sim_qc/PANEL_FACTCHECK.json"
G3 = "results_remote/sim_qc/REPORT_SIM_G3.json"
HQ = "results_remote/sim/H_Q1_verdict.json"
CS = "results_remote/sim/cell_summary_{mod}.json"
QP = "results_remote/sim/q2_pareto_{mod}.json"
PP = "results_remote/sim/psf_prediction_{mod}.json"
THM1 = "results_remote/sim/thresholds_meg_round1.json"
THM = "results_remote/sim/thresholds_meg.json"

# --- design labels (spec 3.2-3.3, 3.6; not results) ------------------------------------------------------
METHODS = ("U1", "U2", "U3", "M1", "M2", "M2e", "M2d")  # the seven source-space methods (spec 3.3, 3.6)
CODES = ("uniform", "heterogeneous", "mixed", "pure_pattern")  # spec 3.2 encoding codes
SITES = ("HG", "STG", "IFG")  # spec 3.2 sites
PATCHES = ("HG_15", "HG_5", "IFG_15", "IFG_5", "STG_15", "STG_5")  # sites x patch radii 5 / 15 mm (spec 3.2)
MODS = ("meg", "eeg")
LEVEL_MID = "E2"  # middle fixed source-energy level (spec 3.2; snr_levels.json)
SOURCE_LEVELS = ("E1", "E2", "E3")  # the three fixed source-energy levels (S2 = fixed sensor SNR, not a source energy)
KERNEL = "MNE"  # primary inverse (spec 3.2)
PCT = 100  # unit conversion: rate -> percent


class Deriver:
    def __init__(self, script):
        self.prov = C.Provenance(script)
        self.cache = {}
        self.vals = {}
        self.checks = []

    def load(self, rel):
        if rel not in self.cache:
            p = V3 / rel
            self.prov.add_input(p)
            with open(p) as f:
                self.cache[rel] = json.load(f)
        return self.cache[rel]

    def get(self, rel, *keys):
        o = self.load(rel)
        for k in keys:
            o = o[int(k)] if isinstance(o, list) else o[k]
        return o

    @staticmethod
    def src(rel, *keys):
        return {"file": rel, "json_path": [str(k) for k in keys]}

    def put(self, name, value, op, formula, sources, label=None):
        if name in self.vals:
            raise KeyError(f"duplicate derived key {name}")
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"{name}: value {value!r} is not a number")
        e = {"value": value, "op": op, "formula": formula, "sources": sources}
        if label is not None:
            e["label"] = label
        self.vals[name] = e
        return value

    def copy(self, name, rel, *keys, label=None):
        v = self.get(rel, *keys)
        return self.put(name, v, "copy",
                        "copied leaf; a JSON key on its path contains '|', which the token syntax cannot address",
                        [self.src(rel, *keys)], label)

    def check(self, claim, ok, detail=""):
        self.checks.append({"claim": claim, "pass": bool(ok), "detail": str(detail)})


def as_count(x):
    r = round(x)
    if abs(x - r) > 1e-9:
        raise ValueError(f"{x!r} is not integral")
    return int(r)


def cell_key(mod, code, patch, m):
    return f"{mod}_{code}_{patch}_{LEVEL_MID}|{KERNEL}|{m}|20|maxstat"  # 20 = primary searchlight radius label (spec 3.3)


def derive(d):
    # ================= realised family-wise error at the primary thresholds (G3) ==========================
    nf = ("null_fwer_primary",)
    for mod in MODS:
        vals, srcs = [], []
        for m in METHODS:
            if mod == "meg" and m == "U1":
                # MEG U1: stop rule invoked; the realised rate is the one at the final (round-2) threshold over all
                # 1,000 non-calibration nulls (SYNTHESIS_STORY_v1 F2 / v2 R13: U1 66/1000)
                path = (*nf, "meg_U1_round2", "final_thr_fwer_all_1000_noncalibration_nulls", 1)
            else:
                path = (*nf, mod, f"{KERNEL}|{m}|20", 1)
            vals.append(d.get(G3, *path))
            srcs.append(d.src(G3, *path))
        d.put(f"fwer_{mod}_pct_min", PCT * min(vals), "min",
              f"100 x min over the seven methods (MNE, 20 mm) of the realised FWER; {mod.upper()}"
              + ("; U1 at its final threshold over 1,000 non-calibration nulls" if mod == "meg" else ""), srcs)
        d.put(f"fwer_{mod}_pct_max", PCT * max(vals), "max",
              f"100 x max over the seven methods (MNE, 20 mm) of the realised FWER; {mod.upper()}"
              + ("; U1 at its final threshold over 1,000 non-calibration nulls" if mod == "meg" else ""), srcs)
    u1p = (*nf, "meg_U1_round2", "final_thr_fwer_all_1000_noncalibration_nulls")
    d.put("fwer_meg_u1_pct", PCT * d.get(G3, *u1p, 1), "arith", "100 x realised FWER of MEG U1 at its final threshold",
          [d.src(G3, *u1p, 1)])
    d.put("fwer_meg_u1_ci_lo_pct", PCT * d.get(G3, *u1p, 2, 0), "arith", "100 x lower Clopper-Pearson 95% bound",
          [d.src(G3, *u1p, 2, 0)])
    d.put("fwer_meg_u1_ci_hi_pct", PCT * d.get(G3, *u1p, 2, 1), "arith", "100 x upper Clopper-Pearson 95% bound",
          [d.src(G3, *u1p, 2, 1)])
    d.put("fwer_meg_u1_n_exceed_all", d.get(G3, *u1p, 0), "copy",
          "copied leaf (nulls exceeding the final threshold among the 1,000 non-calibration nulls)", [d.src(G3, *u1p, 0)])
    nn = d.get(THM1, "n_validation") + d.get(THM, "n_validation_round2")
    d.put("fwer_meg_u1_n_nulls", nn, "sum", "round-1 validation nulls + round-2 fresh validation nulls (the non-calibration "
          "nulls over which G3 reports the final MEG U1 rate)", [d.src(THM1, "n_validation"), d.src(THM, "n_validation_round2")])
    d.check("G3 final MEG U1 rate equals n_exceed / (round-1 + round-2 validation nulls)",
            abs(d.get(G3, *u1p, 0) / nn - d.get(G3, *u1p, 1)) < 1e-12, (d.get(G3, *u1p, 0), nn, d.get(G3, *u1p, 1)))

    # stop rule (Table 1 footnote): MEG U1 thresholds and validation counts by round
    d.copy("th_meg_u1_round1", THM1, "thresholds", f"{KERNEL}|U1|20")
    d.copy("th_meg_u1_round2", THM, "thresholds", f"{KERNEL}|U1|20")
    d.copy("th_meg_u1_round1_n_exceed", THM1, "fwer_validation", f"{KERNEL}|U1|20", "n_exceed")
    d.copy("th_meg_u1_round2_n_exceed", THM, "fwer_validation", f"{KERNEL}|U1|20", "n_exceed")
    d.check("recalibration made the MEG U1 threshold stricter (round 2 > round 1)",
            d.vals["th_meg_u1_round2"]["value"] > d.vals["th_meg_u1_round1"]["value"])
    d.check("round-1 U1 validation failed and round 2 passed (thresholds files)",
            (not d.get(THM1, "fwer_validation", f"{KERNEL}|U1|20", "gate_pass"))
            and d.get(THM, "fwer_validation", f"{KERNEL}|U1|20", "gate_pass"))

    # ================= sums over the 24 E2 cells of cell_summary (CS) ========================================
    rx = re.compile(r"^(?P<mod>meg|eeg)_(?P<code>" + "|".join(CODES) + r")_(?P<patch>" + "|".join(PATCHES)
                    + r")_" + LEVEL_MID + r"\|" + KERNEL + r"\|(?P<m>[A-Za-z0-9]+)\|20\|maxstat$")
    for mod in MODS:
        rel = CS.format(mod=mod)
        cells = d.get(rel, "cells")
        for m in METHODS:
            keys = [cell_key(mod, c, p, m) for c in CODES for p in PATCHES]
            hits = sorted(k for k in cells if (mm := rx.match(k)) and mm.group("m") == m)
            d.check(f"CS {mod} {m}: exactly the 24 expected E2 cells exist", sorted(keys) == hits and len(keys) == 24,
                    len(hits))
            true = sum(cells[k]["n_only_true"] + cells[k]["n_true_plus_false"] for k in keys)
            fc = sum(cells[k]["n_false_containing"] for k in keys)
            n = sum(cells[k]["n_realisations"] for k in keys)
            det = sum(cells[k]["n_detected"] for k in keys)
            srcT = [d.src(rel, "cells", k, f) for k in keys for f in ("n_only_true", "n_true_plus_false")]
            d.put(f"cs_{mod}_{m}_true", true, "sum", "sum over the 24 E2 cells (4 codes x 6 patches; MNE, 20 mm, maxstat) "
                  "of n_only_true + n_true_plus_false (true detections)", srcT)
            d.put(f"cs_{mod}_{m}_fc", fc, "sum", "sum over the 24 E2 cells of n_false_containing "
                  "(realisations whose outcome contains a false cluster: true + false, or only false)",
                  [d.src(rel, "cells", k, "n_false_containing") for k in keys])
            d.put(f"cs_{mod}_{m}_n", n, "sum", "sum over the 24 E2 cells of n_realisations",
                  [d.src(rel, "cells", k, "n_realisations") for k in keys])
            dn = d.get(DN, f"{mod}_E2_by_code_method", "all", m)
            d.check(f"CS sums equal DN pooled counts ({mod} {m}: true, fc, n, detected)",
                    (true, fc, n, det) == (dn["n_true_detected"], dn["n_false_containing"], dn["n"], dn["n_detected"]),
                    (true, fc, n, det))
            d.check(f"DN levels_det_true E2 equals the CS true sum ({mod} {m})",
                    d.get(DN, f"{mod}_levels_det_true", LEVEL_MID, m) == true)

    # orderings stated in the Q1 detection paragraph (MEG, E2)
    T = {m: d.vals[f"cs_meg_{m}_true"]["value"] for m in METHODS}
    F = {m: d.vals[f"cs_meg_{m}_fc"]["value"] for m in METHODS}
    d.check("MEG: M1 made more true detections than U1 and U3", T["M1"] > T["U1"] and T["M1"] > T["U3"], T)
    d.check("MEG: U2 made the most true detections of the seven methods", T["U2"] == max(T.values()), T)
    d.check("MEG: false-containing M1 > U1, M1 > U3, M1 < U2", F["M1"] > F["U1"] and F["M1"] > F["U3"] and F["M1"] < F["U2"], F)
    d.check("MEG: every crossnobis variant made fewer true detections than U1 (SYNTHESIS_STORY_v2 R1)",
            all(T[m] < T["U1"] for m in ("M2", "M2e", "M2d")), T)
    # EEG source: U1 > M1 at every source energy
    lv = d.get(DN, "eeg_levels_det_true")
    d.check("EEG source: U1 made more true detections than M1 at every source energy (E1, E2, E3)",
            all(lv[L]["U1"] > lv[L]["M1"] for L in SOURCE_LEVELS), {L: (lv[L]["U1"], lv[L]["M1"]) for L in SOURCE_LEVELS})
    # per code (PF) mixed and pure pattern: M1 > U1, margin largest in the pattern codes
    tb = d.get(PF, "meg_item2_true_by_code")
    d.check("MEG per code: M1 > U1 in every code; the ratio M1/U1 is largest for mixed and pure pattern",
            all(tb[c]["M1"] > tb[c]["U1"] for c in CODES)
            and min(tb[c]["M1"] / tb[c]["U1"] for c in ("mixed", "pure_pattern"))
            > max(tb[c]["M1"] / tb[c]["U1"] for c in ("uniform", "heterogeneous")), tb)
    d.check("PF per-code totals equal DN (M1 297, U1 195)",
            tb["all"]["M1"] == T["M1"] and tb["all"]["U1"] == T["U1"])

    # ================= EEG sensor level (PF item 6) ========================================================
    for nm, k in (("s2pp", "S2|pure_pattern"), ("e2all", "E2|all")):
        for meth, mk in (("cn", "CN_true_group"), ("u1ch", "U1ch_max")):
            d.copy(f"eeg_sensor_{nm}_{meth}", PF, "eeg_item6_sensor", f"{k}|sensor|{mk}", "own_n_detected")
        d.copy(f"eeg_sensor_{nm}_n", PF, "eeg_item6_sensor", f"{k}|sensor|CN_true_group", "n")
        d.check(f"EEG sensor {k}: n identical for both sensor methods",
                d.get(PF, "eeg_item6_sensor", f"{k}|sensor|CN_true_group", "n")
                == d.get(PF, "eeg_item6_sensor", f"{k}|sensor|U1ch_max", "n"))
        d.check(f"EEG sensor {k}: whole-array crossnobis detected more often than the best single channel",
                d.vals[f"eeg_sensor_{nm}_cn"]["value"] > d.vals[f"eeg_sensor_{nm}_u1ch"]["value"])
    for meth, mk in (("cn", "CN_true_group"), ("u1ch", "U1ch_max")):
        p = ("eeg_item6_sensor_WB_validation", f"sensor|{mk}", "fwer")
        d.put(f"eeg_sensor_{meth}_fwer_pct", PCT * d.get(PF, *p), "arith", "100 x realised FWER over 500 validation nulls",
              [d.src(PF, *p)])

    # ================= H_Q1 (HQ) ==========================================================================
    nb, nz = d.get(HQ, "n_both_detect"), d.get(HQ, "n_zero_diff")
    n_w = d.put("hq1_n_wilcoxon", nb - nz, "arith", "n_both_detect - n_zero_diff (zero differences dropped)",
                [d.src(HQ, "n_both_detect"), d.src(HQ, "n_zero_diff")])
    d.check("p_method states the same n", f"n = {n_w}" in d.get(HQ, "p_method"), d.get(HQ, "p_method"))
    npairs = d.get(HQ, "n_pairs")
    fcu = as_count(d.get(HQ, "false_rate_U1") * npairs)
    fcm = as_count(d.get(HQ, "false_rate_M2") * npairs)
    d.check("H_Q1: equal false-containing counts for U1 and M2", fcu == fcm, (fcu, fcm))
    d.put("hq1_fc_count_each", fcu, "arith", "false_rate_U1 x n_pairs (= false_rate_M2 x n_pairs; checked)",
          [d.src(HQ, "false_rate_U1"), d.src(HQ, "false_rate_M2"), d.src(HQ, "n_pairs")])
    pc = d.get(HQ, "per_cell")
    d.check("H_Q1 per-cell n_both_detect sums to n_both_detect", sum(v["n_both_detect"] for v in pc.values()) == nb)
    d.check("H_Q1: every cell with an ipsilateral pair has median M2 - U1 > 0 (U1 closer)",
            all(v["median_diff_mm_ipsilateral"] > 0 for v in pc.values() if v["n_ipsilateral_pairs"] > 0))
    d.check("H_Q1 verdict is 'Reversed'", d.get(HQ, "verdict") == "Reversed")
    mixed = d.get(DN, "meg_E2_by_code_method", "mixed")
    d.check("DN mixed-code detections equal HQ n_detected (U1 53, M2 36)",
            mixed["U1"]["n_detected"] == d.get(HQ, "n_detected_U1") and mixed["M2"]["n_detected"] == d.get(HQ, "n_detected_M2"))

    # ================= paired localisation contrasts (DN meg_E2_paired) ====================================
    P = ("meg_E2_paired",)
    for scope in ("mixed", "all"):
        for v in ("M2d", "M2e"):
            k = f"{v}-M2"
            med = d.get(DN, *P, scope, k, "ple_geo_diff_median_ipsi")
            d.check(f"{scope} {k}: median paired difference < 0 (variant closer than M2)", med < 0, med)
            d.put(f"loc_{scope}_{v.lower()}_vs_m2_closer_mm", -med, "arith",
                  f"minus the paired median geodesic peak-error difference {k} (both detected, same hemisphere); "
                  "the distance by which the variant's peak lay closer to the source than M2's",
                  [d.src(DN, *P, scope, k, "ple_geo_diff_median_ipsi")])
    # mixed code: the two variants against M2 and against U1 share their pair counts and medians
    for comp, nm in (("M2", "m2"), ("U1", "u1")):
        a = d.get(DN, *P, "mixed", f"M2d-{comp}", "n_both_ipsi")
        b = d.get(DN, *P, "mixed", f"M2e-{comp}", "n_both_ipsi")
        d.check(f"mixed: M2d-{comp} and M2e-{comp} have the same number of pairs", a == b, (a, b))
        d.put(f"loc_mixed_m2de_vs_{nm}_npairs", a, "copy", f"n_both_ipsi of M2d-{comp} (= that of M2e-{comp}; checked)",
              [d.src(DN, *P, "mixed", f"M2d-{comp}", "n_both_ipsi"), d.src(DN, *P, "mixed", f"M2e-{comp}", "n_both_ipsi")])
    for scope in ("mixed", "all"):
        meds = [d.get(DN, *P, scope, f"{v}-U1", "ple_geo_diff_median_ipsi") for v in ("M2d", "M2e")]
        los = [d.get(DN, *P, scope, f"{v}-U1", "ple_geo_diff_ci", 0) for v in ("M2d", "M2e")]
        his = [d.get(DN, *P, scope, f"{v}-U1", "ple_geo_diff_ci", 1) for v in ("M2d", "M2e")]
        d.check(f"{scope}: M2d-U1 and M2e-U1 have the same paired median", meds[0] == meds[1], meds)
        srcm = [d.src(DN, *P, scope, f"{v}-U1", "ple_geo_diff_median_ipsi") for v in ("M2d", "M2e")]
        d.put(f"loc_{scope}_m2de_vs_u1_median_mm", max(meds), "max",
              "max over M2d-U1 and M2e-U1 of the paired median geodesic peak-error difference (the two are equal; checked)", srcm)
        if scope == "all":
            d.put("loc_all_m2de_vs_u1_ci_lo", min(los), "min", "min over M2d-U1 and M2e-U1 of the lower bootstrap 95% bound",
                  [d.src(DN, *P, scope, f"{v}-U1", "ple_geo_diff_ci", 0) for v in ("M2d", "M2e")])
            d.put("loc_all_m2de_vs_u1_ci_hi", max(his), "max", "max over M2d-U1 and M2e-U1 of the upper bootstrap 95% bound",
                  [d.src(DN, *P, scope, f"{v}-U1", "ple_geo_diff_ci", 1) for v in ("M2d", "M2e")])

    # point-spread floor at the 15-mm patches (PP prediction vs DN observed per patch)
    rel = PP.format(mod="meg")
    pred = {p: d.get(rel, "entries", f"{KERNEL}|{p}", "ple_geo_mm") for p in ("HG_15", "IFG_15", "STG_15")}
    d.put("psf_meg_pred_15mm_max", max(pred.values()), "max",
          "max over the MEG MNE HG-15, IFG-15 and STG-15 entries of the noise-free point-spread peak error (geodesic mm)",
          [d.src(rel, "entries", f"{KERNEL}|{p}", "ple_geo_mm") for p in pred])
    bp = d.get(DN, "meg_E2_by_patch")
    for p in ("HG_15", "IFG_15"):
        ok = all((bp[p][m]["ple_geo_median_det_ipsi"] == 0) == (m != "M2") for m in METHODS)
        d.check(f"MEG {p}: every method except M2 has observed median peak error 0 mm; M2 > 0", ok,
                {m: bp[p][m]["ple_geo_median_det_ipsi"] for m in METHODS})
    obs = [(p, m) for p in ("HG_15", "IFG_15") for m in METHODS if m != "M2"]
    d.put("obs_hg_ifg15_nonm2_ple_max", max(bp[p][m]["ple_geo_median_det_ipsi"] for p, m in obs), "max",
          "max over HG-15 and IFG-15 and over every method except M2 of the observed median geodesic peak error "
          "(detected realisations, same hemisphere; MEG, MNE, E2, all codes)",
          [d.src(DN, "meg_E2_by_patch", p, m, "ple_geo_median_det_ipsi") for p, m in obs])
    d.check("MEG HG-15 and IFG-15: the noise-free point-spread prediction is 0 mm (as the observed medians)",
            all(pred[p] == 0 for p in ("HG_15", "IFG_15")), pred)
    d.check("MEG STG_15: only M1 and U2 have observed median peak error 0 mm",
            {m for m in METHODS if bp["STG_15"][m]["ple_geo_median_det_ipsi"] == 0} == {"M1", "U2"},
            {m: bp["STG_15"][m]["ple_geo_median_det_ipsi"] for m in METHODS})

    # ================= misspecification (DN meg_misspec) ===================================================
    ms = d.get(DN, "meg_misspec")
    d.check("misspecification: true detections fall for M1 and U2", ms["M1mis"]["n_true_detected"] < ms["M1"]["n_true_detected"]
            and ms["U2mis"]["n_true_detected"] < ms["U2"]["n_true_detected"])
    d.check("misspecification: every arm has the same n", len({ms[k]["n"] for k in ("U1", "U2", "U2mis", "M1", "M1mis")}) == 1)

    # ================= Q2 Pareto fronts (QP) ==============================================================
    n_cn_fronts, n_cn_on, nreal, rows = 0, 0, set(), []
    for mod in MODS:
        rel = QP.format(mod=mod)
        fr = d.get(rel, "fronts")
        rad = []
        for site in ("HG", "STG"):
            for sl in ("M1", "crossnobis"):
                fk = f"{site}|{sl}"
                f = fr[fk]
                nreal.add(f["n_realisations"])
                on = [s for s in f["settings"] if s["on_front"]]
                tag = f"q2t_{mod}_{site}_{'cn' if sl == 'crossnobis' else 'm1'}"
                for s in on:
                    i = s["index"]
                    pos = f["settings"].index(s)
                    base = ("fronts", fk, "settings", pos)
                    d.copy(f"{tag}_{i:02d}_radius", rel, *base, "radius_mm")
                    d.copy(f"{tag}_{i:02d}_fid", rel, *base, "fidelity_model_mean")
                    d.copy(f"{tag}_{i:02d}_sd", rel, *base, "sd_median_detected")
                    d.copy(f"{tag}_{i:02d}_bff", rel, *base, "bootstrap_front_frequency")
                    d.copy(f"{tag}_{i:02d}_ndet", rel, *base, "n_detected")
                    rows.append((mod, site, sl, i, s["method"], s["normalisation"], s["covariance"]))
                if sl == "M1":
                    rad += [s["radius_mm"] for s in on]
                else:
                    n_cn_fronts += 1
                    n_cn_on += len(on)
                    d.check(f"{mod} {fk}: every on-front setting uses diagonal or no normalisation",
                            all(s["normalisation"] in ("diagonal", "none") for s in on), [s["normalisation"] for s in on])
                    me = f["main_effects"]["normalisation"]
                    for lev in ("full", "diagonal", "none"):
                        d.copy(f"q2m_{mod}_{site}_{lev}", rel, "fronts", fk, "main_effects", "normalisation", lev,
                               "fidelity_model", "mean")
                    d.check(f"{mod} {fk}: full normalisation has the lowest marginal RDM fidelity",
                            me["full"]["fidelity_model"]["mean"] < min(me["diagonal"]["fidelity_model"]["mean"],
                                                                       me["none"]["fidelity_model"]["mean"]))
        srcr = [d.src(rel, "fronts", f"{site}|M1", "settings", str(j), "radius_mm") for site in ("HG", "STG")
                for j, s in enumerate(fr[f"{site}|M1"]["settings"]) if s["on_front"]]
        d.put(f"q2_m1_{mod}_radius_min", min(rad), "min", f"min searchlight radius (mm) over the on-front settings of the "
              f"{mod.upper()} HG and STG correlation-RSA fronts", srcr)
        d.put(f"q2_m1_{mod}_radius_max", max(rad), "max", f"max searchlight radius (mm) over the on-front settings of the "
              f"{mod.upper()} HG and STG correlation-RSA fronts", srcr)
    cn_src = [d.src(QP.format(mod=mod), "fronts", f"{site}|crossnobis", "settings") for mod in MODS for site in ("HG", "STG")]
    d.put("q2_cn_n_fronts", n_cn_fronts, "count", "crossnobis Pareto fronts (MEG and EEG x HG-15 and STG-15)", cn_src)
    d.put("q2_cn_n_on_front", n_cn_on, "count", "on-front settings summed over the crossnobis fronts", cn_src)
    d.check("every Q2 front has the same number of realisations", len(nreal) == 1, nreal)
    d.put("q2_n_realisations", nreal.pop(), "copy", "n_realisations of the Q2 fronts (identical for all eight; checked)",
          [d.src(QP.format(mod=mod), "fronts", f"{site}|{sl}", "n_realisations") for mod in MODS for site in ("HG", "STG")
           for sl in ("M1", "crossnobis")])
    d.check("no Q2 on-front setting uses full normalisation (the M2 setting)",
            all(r[5] != "full" for r in rows if r[2] == "crossnobis"))
    stg_single = sum(1 for r in rows if r[:3] == ("meg", "STG", "crossnobis")
                     and d.vals[f"q2t_meg_STG_cn_{r[3]:02d}_ndet"]["value"] == 1)
    d.put("q2_meg_stg_cn_n_single_detection", stg_single, "count",
          "MEG STG crossnobis on-front settings whose SD rests on one detected realisation",
          [d.src(QP.format(mod="meg"), "fronts", "STG|crossnobis", "settings")])

    # point-spread half-maximum dispersion per modality (MNE, six patches)
    for mod in MODS:
        rel = PP.format(mod=mod)
        sd = {p: d.get(rel, "entries", f"{KERNEL}|{p}", "sd_halfmax_mm") for p in PATCHES}
        srcs = [d.src(rel, "entries", f"{KERNEL}|{p}", "sd_halfmax_mm") for p in PATCHES]
        d.put(f"psf_{mod}_halfmax_min", min(sd.values()), "min",
              f"min over the six {mod.upper()} MNE patches of the point-spread half-maximum dispersion (mm)", srcs)
        d.put(f"psf_{mod}_halfmax_max", max(sd.values()), "max",
              f"max over the six {mod.upper()} MNE patches of the point-spread half-maximum dispersion (mm)", srcs)
    d.check("correlation-RSA front radii overlap each modality's half-maximum dispersion",
            all(d.vals[f"q2_m1_{m}_radius_min"]["value"] <= d.vals[f"psf_{m}_halfmax_max"]["value"]
                and d.vals[f"psf_{m}_halfmax_min"]["value"] <= d.vals[f"q2_m1_{m}_radius_max"]["value"] for m in MODS))
    d.check("EEG half-maximum dispersion exceeds MEG's (wider EEG point spread)",
            d.vals["psf_eeg_halfmax_min"]["value"] > d.vals["psf_meg_halfmax_min"]["value"]
            and d.vals["psf_eeg_halfmax_max"]["value"] > d.vals["psf_meg_halfmax_max"]["value"])

    # Fig 3a caption rules (SYNTHESIS_STORY_v1 section 3): fidelity range over every setting of the eight fronts;
    # detections behind each on-front crossnobis setting
    fids, fsrc = [], []
    for mod in MODS:
        rel = QP.format(mod=mod)
        for site in ("HG", "STG"):
            for sl in ("M1", "crossnobis"):
                for j, s in enumerate(d.get(rel, "fronts", f"{site}|{sl}", "settings")):
                    fids.append(s["fidelity_model_mean"])
                    fsrc.append(d.src(rel, "fronts", f"{site}|{sl}", "settings", j, "fidelity_model_mean"))
    d.put("q2_fid_all_min", min(fids), "min", "min RDM fidelity (fidelity_model_mean) over every setting of the eight Q2 fronts", fsrc)
    d.put("q2_fid_all_max", max(fids), "max", "max RDM fidelity (fidelity_model_mean) over every setting of the eight Q2 fronts", fsrc)
    # W-E2 update 4 (S-WRITE N3): name the set the fidelity range covers
    n_analyses = sum(1 for mod in MODS for site in ("HG", "STG") for sl in ("M1", "crossnobis"))
    d.check("every Q2 fidelity value is a finite number", all(isinstance(x, (int, float)) and x == x for x in fids),
            len(fids))
    d.put("q2_n_settings_all", len(fids), "count", "settings (on and off the front) summed over the eight Q2 analyses "
          "(MEG and EEG x HG-15 and STG-15 x correlation RSA and crossnobis); the set of q2_fid_all_min/max",
          [d.src(QP.format(mod=mod), "fronts", f"{site}|{sl}", "settings") for mod in MODS for site in ("HG", "STG")
           for sl in ("M1", "crossnobis")])
    d.put("q2_n_analyses", n_analyses, "count", "Q2 analyses with a front: MEG and EEG x HG-15 and STG-15 x correlation "
          "RSA and crossnobis (keys fronts/<site>|<searchlight> of both q2_pareto files)",
          [d.src(QP.format(mod=mod), "fronts", f"{site}|{sl}") for mod in MODS for site in ("HG", "STG")
           for sl in ("M1", "crossnobis")])
    d.check("the Q2 settings grid is 3 covariances x 5 radii (correlation RSA) and x 3 normalisations (crossnobis)",
            all(len(d.get(QP.format(mod=mod), "fronts", f"{site}|{sl}", "settings")) == (15 if sl == "M1" else 45)
                for mod in MODS for site in ("HG", "STG") for sl in ("M1", "crossnobis")), len(fids))
    cn_det = {k: v["value"] for k, v in d.vals.items() if k.startswith("q2t_") and "_cn_" in k and k.endswith("_ndet")}
    det_src = [s for k in sorted(cn_det) for s in d.vals[k]["sources"]]
    d.put("q2_cn_ndet_min", min(cn_det.values()), "min", "min n_detected over the on-front crossnobis settings (of 25)", det_src)
    d.put("q2_cn_ndet_max", max(cn_det.values()), "max", "max n_detected over the on-front crossnobis settings (of 25)", det_src)

    # ================= repetitions (PF item 1) ============================================================
    for mod in MODS:
        a = d.get(PF, f"{mod}_item1_rep2")
        d.check(f"{mod}: M1 true detections fall with two repetitions", a["M1rep2"]["n_true_detected"] < a["M1"]["n_true_detected"])
        d.check(f"{mod}: PF M1 equals the CS sum", a["M1"]["n_true_detected"] == d.vals[f"cs_{mod}_M1_true"]["value"])

    # ================= realised FWER over the maps the abstract reports ====================================
    # MEG source: the seven methods (MNE, 20 mm; U1 at its final threshold); EEG sensors: whole-array crossnobis and
    # the best single channel. EEG source maps are not in the abstract (SYNTHESIS_STORY_v2 section 1 note, section 8).
    vals, srcs = [], []
    for m in METHODS:
        path = (*nf, "meg_U1_round2", "final_thr_fwer_all_1000_noncalibration_nulls", 1) if m == "U1" else \
               (*nf, "meg", f"{KERNEL}|{m}|20", 1)
        vals.append(d.get(G3, *path))
        srcs.append(d.src(G3, *path))
    for mk in ("CN_true_group", "U1ch_max"):
        p = ("eeg_item6_sensor_WB_validation", f"sensor|{mk}", "fwer")
        vals.append(d.get(PF, *p))
        srcs.append(d.src(PF, *p))
    d.put("fwer_abstract_pct_min", PCT * min(vals), "min", "100 x min realised FWER over the maps the abstract reports "
          "(MEG source, seven methods, MNE, 20 mm, U1 at its final threshold; EEG sensor crossnobis and best single channel)", srcs)
    d.put("fwer_abstract_pct_max", PCT * max(vals), "max", "100 x max realised FWER over the same maps", srcs)

    # ================= story data: gradiometer sensor searchlight (Fig 4d) ==================================
    # group_sensor_sl.json keys contain '/', which the token path cannot address
    SL = "results_remote/real/group/group_sensor_sl.json"
    sk = "grad/A1/H1"
    cl = d.get(SL, sk, "clusters")
    big = max(range(len(cl)), key=lambda i: cl[i]["n_nodes"])
    d.check("sensor searchlight grad A1 H1: the largest cluster is the first listed and positive", big == 0 and cl[0]["sign"] == "positive")
    d.check("sensor searchlight grad A1 H1: the largest cluster has the smallest p", all(cl[0]["p_fwer"] <= c["p_fwer"] for c in cl))
    d.copy("sl_grad_a1_nodes", SL, sk, "clusters", 0, "n_nodes")
    d.copy("sl_grad_a1_p", SL, sk, "clusters", 0, "p_fwer")
    d.copy("sl_grad_a1_n", SL, sk, "n")
    d.copy("sl_grad_a1_n_signs", SL, sk, "n_signs")
    d.copy("sl_grad_a1_n_channels", SL, sk, "n_channels")
    d.copy("sl_grad_a1_radius_mm", SL, sk, "radius_mm")
    d.copy("sl_grad_a1_win_start", SL, sk, "window_ms", 0)
    d.copy("sl_grad_a1_win_end", SL, sk, "window_ms", 1)
    d.check("sensor searchlight test is two-sided exhaustive sign-flip", "two-sided exhaustive sign-flip" in d.get(SL, sk, "test"))
    # W-E2 update 7 (Fig 4d legend): sensor sites of the largest cluster. Gradiometer channels are stored as planar
    # pairs with consecutive indices (2k, 2k + 1) that share one searchlight value (Fig 4 caption facts, panel d);
    # a site is index // 2. Checked: the cluster holds both channels of every site it touches, and the channel count
    # is even.
    nodes = d.get(SL, sk, "clusters", 0, "nodes")
    sites = {i // 2 for i in nodes}
    d.check("sensor searchlight grad A1 H1: the largest cluster holds both planar gradiometers of every site",
            all((i ^ 1) in set(nodes) for i in nodes) and len(nodes) == 2 * len(sites), f"{len(nodes)} nodes, {len(sites)} sites")
    d.check("gradiometer channel count is even (planar pairs)", d.get(SL, sk, "n_channels") % 2 == 0)
    d.put("sl_grad_a1_n_sites", len(sites), "count", "sensor sites (planar gradiometer pairs, index // 2) in the largest "
          "grad A1 H1 searchlight cluster", [d.src(SL, sk, "clusters", 0, "nodes")])

    # W-E2 update 7 (Fig 5b legend): number of frozen covariate RDMs ('5 RDMs' in the covariate-set column)
    MFZ = "results_remote/real/models/MODELS_FROZEN.json"
    cov = d.get(MFZ, "analysis_plan", "covariates")
    d.check("frozen covariate list holds distinct RDM names", len(set(cov)) == len(cov), cov)
    d.put("n_covariate_rdms", len(cov), "count", "frozen covariate RDMs partialled in RSA and the GFP-RDM "
          "(MODELS_FROZEN analysis_plan/covariates)", [d.src(MFZ, "analysis_plan", "covariates")])
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    d = Deriver(__file__)
    rows = derive(d)
    out = {
        "description": "Derived numbers for the v3 main text (W-E2). Arithmetic, counting, sums, min/max and sign flips "
                       "over v3 result files only (results_remote/sim and the supervisor-produced results_remote/sim_qc); "
                       "'copy' entries re-expose single leaves whose JSON key contains '|'. Token form: "
                       "{{num:manuscript/derived/main_derived.json:values/<key>/value|<fmt>}}.",
        "conventions": {"true_detection": "n_only_true + n_true_plus_false (spec 3.5; SYNTHESIS_STORY_v1 F1)",
                        "E2_cells": "4 codes x 3 sites x 2 patch radii at the middle source energy, MNE, 20 mm, maxstat",
                        "percent": "100 x rate", "closer_mm": "minus the paired A - B median difference"},
        "table2_rows": [{"modality": r[0], "site": r[1], "searchlight": r[2], "index": r[3], "method": r[4],
                         "normalisation": r[5], "covariance": r[6]} for r in rows],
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
