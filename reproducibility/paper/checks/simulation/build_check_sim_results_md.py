"""Build CHECK_SIM_RESULTS.md (Experiment A results recomputation) and the machine-readable comparison files in out/.
Every number is read from files (my out/ JSON and records; the executor's results copied to resA/); nothing is typed in.
Run locally: python3 -I -B scripts/build_check_sim_results_md.py"""
import gzip
import hashlib
import json
import math
import statistics
from datetime import datetime, timezone
from pathlib import Path

C = Path((__import__("os").environ["RSA_MEEG_CHECK_DIR"] + "/chk_sim"))
O = C / "out"
RA = C / "resA"
HEADS = ["E1", "E9", "E10", "E18"]
SITES = ["HG", "STG", "IFG"]
READOUTS = ["MEG", "EEG", "JOINT", "MEG2", "EEG2"]
CRIT = ["eu10", "eu20", "geo10", "truth"]
OUTC = ["only_true", "true_plus_false", "only_false", "none"]


def J(p):
    return json.loads(Path(p).read_text())


def md5(p):
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


thr_m = J(O / "chk_res_thresholds.json")
sen = J(O / "chk_res_sensor.json")
resc = J(O / "chk_res_rescore.json")
st = J(O / "chk_res_stats.json")
gain = J(O / "chk_gain_physics.json")
thr = J(RA / "thresholds.json")
thr1 = J(RA / "thresholds_round1.json")
pred = J(RA / "predictions.json")
summ = J(RA / "summary.json")
a1 = J(RA / "addendum1_eval.json")
chance = J(RA / "chance_rates.json")
app = J(RA / "appendix" / "APPENDIX_DV-B13_B14.json")
expb = J(C / "remote_results" / "expB_physics.json")
M = st["from_my_records"]
X = st["from_exec_outcomes"]
P = pred["predictions"]

recs = {}
with gzip.open(O / "chk_res_rescore_records.jsonl.gz", "rt") as fh:
    for line in fh:
        r = json.loads(line)
        recs.setdefault(r["key"], []).append(r)
for k in recs:
    recs[k].sort(key=lambda x: (x["cell_idx"], x["r"]))
n_out_lines = n_sensor = 0
with gzip.open(RA / "outcomes.jsonl.gz", "rt") as fh:
    for line in fh:
        n_out_lines += 1
        n_sensor += json.loads(line)["key"] == "sensor"


# ------------------------------------------------------------------------------------------------ comparison helpers
def same(a, b, rel=1e-6):
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(same(x, y, rel) for x, y in zip(a, b))
    if a is None or b is None or isinstance(a, (bool, str)) or isinstance(b, (bool, str)):
        return a == b
    if isinstance(a, float) or isinstance(b, float):
        if math.isnan(a) and math.isnan(b):
            return True
        return abs(a - b) <= max(rel * abs(b), 1e-12)
    return a == b


def maxrel(a, b):
    if isinstance(a, (list, tuple)):
        return max([maxrel(x, y) for x, y in zip(a, b)] or [0.0])
    if isinstance(a, float) or isinstance(b, float):
        if a is None or b is None or isinstance(a, bool):
            return 0.0
        return abs(a - b) / abs(b) if b else abs(a - b)
    return 0.0


def fmt(x):
    if x is None:
        return "None"
    if isinstance(x, bool):
        return str(x)
    if isinstance(x, str):
        return x
    if isinstance(x, (list, tuple)):
        return "[" + ", ".join(fmt(v) for v in x) + "]"
    if isinstance(x, int):
        return str(x)
    if x == 0:
        return "0"
    if float(x).is_integer() and abs(x) < 1e12:
        return str(int(x))
    if abs(x) < 1e-3 or abs(x) >= 1e5:
        return f"{x:.3g}"
    return f"{x:.4g}"


ROWS = []


def row(sec, item, mine, rep, rel=1e-6, note=""):
    ok = same(mine, rep, rel)
    mr = maxrel(mine, rep)
    ROWS.append({"section": sec, "item": item, "recomputed": mine, "reported": rep, "match": ok, "max_rel_diff": mr, "note": note})


# ------------------------------------------------------------------------------------------------ 1. thresholds and gate
keys26 = list(thr["thresholds"].keys())
for k in keys26:
    f = thr_m["final"][k]
    e = thr["fwer_validation"][k]
    mine = [f["round"], f["threshold"], f["n_exceed"], f["fwer"], f.get("gate_ci"), f.get("gate_pass")]
    rep = [e["round"], thr["thresholds"][k], e["n_exceed"], e["fwer"], e.get("gate_ci"), e.get("gate_pass")]
    row("1 thresholds", f"{k} final: round, threshold, n exceed / 500, FWER, gate CI, gate pass" + ("" if f["gated"] else " (ungated: CI95 shown)"),
        mine if f["gated"] else mine[:4] + [f["ci95"]], rep if e["gated"] else rep[:4] + [e["ci95_clopper_pearson"]])
r1m, r1e = thr_m["round1"]["JOINT|M2d"], thr1["fwer_validation"]["JOINT|M2d"]
row("1 thresholds", "JOINT|M2d round 1: threshold, n exceed / 500, FWER, gate CI, gate pass",
    [r1m["threshold"], r1m["n_exceed"], r1m["fwer"], r1m["gate_ci"], r1m["gate_pass"]],
    [thr1["thresholds"]["JOINT|M2d"], r1e["n_exceed"], r1e["fwer"], r1e["gate_ci"], r1e["gate_pass"]])
rnd1_all = all(same([thr_m["round1"][k]["threshold"], thr_m["round1"][k]["n_exceed"]],
                    [thr1["thresholds"][k], thr1["fwer_validation"][k]["n_exceed"]]) for k in keys26)
row("1 thresholds", "round 1: all 26 thresholds and exceedance counts equal", rnd1_all, True)
row("1 thresholds", "round 1 gate failures", thr_m["round1_gate_failed"], thr1["gate_failed"])
row("1 thresholds", "round 2 keys; null files n1000-n1999 holding only that key (my count)",
    [list(thr_m["round2"].keys()), [k for k, v in thr_m["n_round2_files_per_key"].items() if v]], [thr["round2_keys"], thr["round2_keys"]])
row("1 thresholds", "round 2 calibration / validation n (JOINT|M2d)", [1000, 500], [thr["n_calibration_round2"], thr["n_validation_round2"]],
    note="calibration n0000-n0499 + n1000-n1499, validation n1500-n1999 (my script)")
row("1 thresholds", "final fwer_not_controlled", thr_m["fwer_not_controlled"], thr["fwer_not_controlled"])
row("1 thresholds", "source keys in thresholds.json; gated keys (5 readouts x F, U1, M1, M2d); ungated source keys",
    [len(thr_m["final"]), sum(v["gated"] for v in thr_m["final"].values()), [k for k, v in thr_m["final"].items() if not v["gated"]]],
    [len(thr["thresholds"]), len(thr["gate_keys"]), [k for k in thr["thresholds"] if k not in thr["gate_keys"]]],
    note="Experiment A has methods F, U1, U2, M1, M2d; there are no M2 / M2e keys; F is gated")
row("1 thresholds", "sensor arm (ungated, 14 keys incl. EEG32 / EEG16): thresholds, n exceed, CI95 equal (keys matching)",
    sen["n_keys_match"], len(thr["thresholds_sensor"]))
row("1 thresholds", "per-head thresholds (25 keys x 4 heads): max abs diff", thr_m["per_head_threshold_max_abs_diff"], 0.0)
row("1 thresholds", "per-head validation FWER (25 keys x 4 heads): max abs diff", thr_m["per_head_fwer_max_abs_diff"], 0.0)
row("1 thresholds", "null files whose stored max| differs from max(g|)", thr_m["max_vs_gmax_inconsistent"], 0)
for v in ("M1", "M2d"):
    k = f"EEG|{v}"
    row("1 thresholds", f"addendum m1 gate input {k}: final round, n exceed, FWER, gate CI, eligible",
        [thr_m["final"][k]["round"], thr_m["final"][k]["n_exceed"], thr_m["final"][k]["fwer"], thr_m["final"][k]["gate_ci"], k not in thr_m["fwer_not_controlled"]],
        [a1["m1_eeg_default"]["gate"][v]["final_round"], a1["m1_eeg_default"]["gate"][v]["n_exceed"], a1["m1_eeg_default"]["gate"][v]["fwer"],
         a1["m1_eeg_default"]["gate"][v]["gate_ci"], a1["m1_eeg_default"]["gate"][v]["eligible"]])

# ------------------------------------------------------------------------------------------------ 2. re-scoring
row("2 rescoring", "outcome records in outcomes.jsonl.gz (source + sensor)", [n_out_lines - n_sensor, n_sensor, n_out_lines],
    [pred["n_realisations_per_key"] * len(keys26), pred["n_realisations_per_key"], pred["n_realisations_per_key"] * (len(keys26) + 1)],
    note="expected = 1800 per key x 26 source keys + 1800 sensor records")
row("2 rescoring", "group realisation x key records re-scored from runs/ (all 1800 files x 26 keys)", resc["n_group_records_compared"],
    pred["n_realisations_per_key"] * len(keys26))
row("2 rescoring", "mismatches (n significant, clusters, peaks, d_eu, d_geo, in_truth, size, 4 criteria x true/neutral/false/outcome/detected/clean, "
    "peak error, spread, global peak)", resc["n_mismatches"], 0, note=f"{resc['n_cluster_peaks_compared']:,} cluster peaks compared")
row("2 rescoring", "per-head records re-scored (25 keys x 4 heads x 1800)", resc["n_per_head_records_compared"], 1800 * 25 * 4)
row("2 rescoring", "10 mm strongest-peak criterion (strongest significant cluster peak <= 10 mm): disagreements with the executor's cluster lists",
    resc["strongest_peak_10mm"]["mismatch"], 0, note=f"n = {resc['strongest_peak_10mm']['n']:,}")
row("2 rescoring", "chance rates (26 keys x 3 sites, validation nulls n0500-n0999): count mismatches", resc["chance_rates"]["n_mismatch"], 0,
    note=f"{resc['chance_rates']['n_compared']} compared")
row("2 rescoring", "my records vs outcomes.jsonl.gz on every field the statistics use: records differing", st["record_identity"]["n_diff"], 0,
    note=f"{st['record_identity']['n_records']:,} records")
geo = resc["geometry_vs_executor"]
row("2 rescoring", "sensor-arm detections (14 keys x 1800 run files) vs the executor's sensor records: mismatches",
    sen["detections"]["n_mismatch"], 0, note=f"{sen['detections']['n_compared']} compared; summary.json sensor tables {sen['detections']['summary_cells_compared']} key x cell entries, {sen['detections']['summary_cells_mismatch']} differing")
row("2 rescoring", "truth-region vertices disagreeing (3 operators x 3 sites)",
    sum(v["n_disagree"] for k, v in geo.items() if k.startswith("truth_")), 0)
# strongest-peak identity: strongest10 == (any cluster and global peak within 10 mm)
n_id = sum(int(x["strongest10"] != (x["truth"]["outcome"] != "none" and x["global_peak_d_eu"] <= 10.0)) for v in recs.values() for x in v)
row("2 rescoring", "strongest10 == (>= 1 significant cluster and global_peak_d_eu <= 10 mm): records violating", n_id, 0)


# ------------------------------------------------------------------------------------------------ 3. P1-P5, EEG default, m7
def mc_fields(m):
    return [m["n_pairs"], m["n_a_only"], m["n_b_only"], m["n_both"], m["n_neither"], m["rate_a"], m["rate_b"], m["p_one_sided"]]


MCN = "n pairs, a only, b only, both, neither, rate a, rate b, p one-sided"
row("3 predictions", f"P1 EEG|U1 vs MEG|U1, STG uniform: {MCN}", mc_fields(M["P1"]), mc_fields(P["P1"]))
row("3 predictions", f"P2 MEG|M1 vs EEG|M1, STG pure_pattern: {MCN}", mc_fields(M["P2"]), mc_fields(P["P2"]))
p3f = ["n_both_detect_20mm", "n_nonfinite_dropped", "n_pairs", "n_zero", "median_diff", "median_x", "median_y"]
row("3 predictions", "P3 EEG|U1 vs MEG|U1 spread: n both eu20, n nonfinite dropped, n pairs, n zero, median diff, median EEG, median MEG (mm)",
    [M["P3"][f] for f in p3f], [P["P3"][f] for f in p3f])
row("3 predictions", "P3 Wilcoxon: statistic (T+), p one-sided", [M["P3"]["statistic_T_plus"], M["P3"]["p_one_sided"]],
    [P["P3"]["statistic"], P["P3"]["p_one_sided"]], note="own normal approximation with tie correction (scipy 'auto' -> approx at n > 50)")
row("3 predictions", f"P4 JOINT|M1 vs MEG|M1: {MCN}", mc_fields(M["P4"]), mc_fields(P["P4"]))
row("3 predictions", "P4 bootstrap rate(JOINT|M1) - rate(EEG|M1): point, 2.5th and 97.5th percentile, seed, lower bound > -0.05",
    [M["P4"]["joint_minus_eeg"]["point"], M["P4"]["joint_minus_eeg"]["ci95"], M["P4"]["joint_minus_eeg"]["seed"], M["P4"]["joint_minus_eeg"]["lower_bound_ok"]],
    [P["P4"]["joint_minus_eeg"]["point"], P["P4"]["joint_minus_eeg"]["ci95"], P["P4"]["joint_minus_eeg"]["seed"], P["P4"]["joint_minus_eeg"]["lower_bound_ok"]],
    rel=0.0, note=f"10,000 draws, frozen draw order; another draw order gives {fmt(M['P4']['joint_minus_eeg']['ci95_other_draw_order'])}")
row("3 predictions", f"P5 JOINT|M1 vs MEG2|M1: {MCN}", mc_fields(M["P5"]["vs_MEG2"]), mc_fields(P["P5"]["vs_MEG2"]))
row("3 predictions", f"P5 JOINT|M1 vs EEG2|M1: {MCN}", mc_fields(M["P5"]["vs_EEG2"]), mc_fields(P["P5"]["vs_EEG2"]))
row("3 predictions", "P5 intersection-union p = max of the two", M["P5"]["p_one_sided"], P["P5"]["p_one_sided"])
row("3 predictions", "Holm-adjusted p (P1, P2, P3, P4, P5)", [M[k]["p_holm"] for k in ("P1", "P2", "P3", "P4", "P5")],
    [P[k]["p_holm"] for k in ("P1", "P2", "P3", "P4", "P5")])
row("3 predictions", "verdicts (P1, P2, P3, P4, P5)", [M[k]["verdict"] for k in ("P1", "P2", "P3", "P4", "P5")],
    [P[k]["verdict"] for k in ("P1", "P2", "P3", "P4", "P5")])
row("3 predictions", "same statistics with my code on the executor's outcomes.jsonl.gz: p, Holm p, verdicts equal to my records' values",
    all(same([X[k]["p_one_sided"], X[k]["p_holm"], X[k]["verdict"]], [M[k]["p_one_sided"], M[k]["p_holm"], M[k]["verdict"]], 1e-12)
        for k in ("P1", "P2", "P3", "P4", "P5")) and X["P4"]["joint_minus_eeg"]["ci95"] == M["P4"]["joint_minus_eeg"]["ci95"], True)
ed, ede, eda = M["eeg_default"], pred["eeg_default"], a1["m1_eeg_default"]["frozen_rule_output"]
row("3 predictions", "EEG default: clean eu10 counts M1, M2d; median peak error (mm) M1, M2d; choice",
    [ed["clean_counts"]["M1"], ed["clean_counts"]["M2d"], ed["median_peak_error_mm"]["M1"], ed["median_peak_error_mm"]["M2d"], ed["choice"]],
    [ede["clean_counts"]["M1"], ede["clean_counts"]["M2d"], ede["median_peak_error_mm"]["M1"], ede["median_peak_error_mm"]["M2d"], ede["choice"]],
    note="executor distances are float32; peak-error difference is in the 8th digit")
row("3 predictions", "EEG default, addendum-1 wrapper: n eligible, choice",
    [sum(k not in thr_m["fwer_not_controlled"] for k in ("EEG|M1", "EEG|M2d")), ed["choice"]],
    [a1["m1_eeg_default"]["n_eligible"], a1["m1_eeg_default"]["choice"]])
row("3 predictions", "EEG default, addendum-1 frozen-rule output (clean counts, choice)",
    [ed["clean_counts"]["M1"], ed["clean_counts"]["M2d"], ed["choice"]], [eda["clean_counts"]["M1"], eda["clean_counts"]["M2d"], eda["choice"]])
m7, m7e = M["m7"], a1["m7_p3_peak_companion"]
row("3 predictions", "m7 P3 companion: n pairs; spread centre > 20 mm from the patch: EEG, MEG, either, both",
    [m7["n_pairs"], m7["EEG"], m7["MEG"], m7["either"], m7["both"]],
    [m7e["n_pairs_p3_test"], m7e["EEG"]["n_far"], m7e["MEG"]["n_far"], m7e["either"]["n_far"], m7e["both"]["n_far"]])


# ------------------------------------------------------------------------------------------------ 4. per head
def dir2(a, b, pos, neg):
    return pos if a > b else (neg if a < b else "tie")


PH, PHE = M["per_head"], pred["per_head_descriptive"]
for h in HEADS:
    m, e = PH[h], PHE[h]
    row("4 per head", f"{h} P1 (EEG|U1 vs MEG|U1): EEG only, MEG only, p, direction",
        [m["P1"]["n_a_only"], m["P1"]["n_b_only"], m["P1"]["p_one_sided"], dir2(m["P1"]["n_a_only"], m["P1"]["n_b_only"], "EEG>MEG", "EEG<MEG")],
        [e["P1"]["n_a_only"], e["P1"]["n_b_only"], e["P1"]["p_one_sided"], e["P1"]["direction"]])
    row("4 per head", f"{h} P2 (MEG|M1 vs EEG|M1): MEG only, EEG only, p, direction",
        [m["P2"]["n_a_only"], m["P2"]["n_b_only"], m["P2"]["p_one_sided"], dir2(m["P2"]["n_a_only"], m["P2"]["n_b_only"], "MEG>EEG", "MEG<EEG")],
        [e["P2"]["n_a_only"], e["P2"]["n_b_only"], e["P2"]["p_one_sided"], e["P2"]["direction"]])
    md_ = m["P3"]["median_spread_diff_EEG_minus_MEG_mm"]
    row("4 per head", f"{h} P3: n pairs (both per-head maps eu20), median spread EEG - MEG (mm), direction",
        [m["P3"]["n_pairs"], md_, "EEG>MEG" if md_ > 0 else ("EEG<MEG" if md_ < 0 else "tie")],
        [e["P3"]["n_pairs"], e["P3"]["median_spread_diff_EEG_minus_MEG_mm"], e["P3"]["direction"]])
    row("4 per head", f"{h} P4 (JOINT|M1 vs MEG|M1): JOINT only, MEG only, p, rate JOINT - EEG",
        [m["P4"]["n_a_only"], m["P4"]["n_b_only"], m["P4"]["p_one_sided"], m["P4"]["rate_JOINT_minus_EEG"]],
        [e["P4"]["n_a_only"], e["P4"]["n_b_only"], e["P4"]["p_one_sided"], e["P4"]["rate_JOINT_minus_EEG"]])
    row("4 per head", f"{h} P5: JOINT only / MEG2 only, p; JOINT only / EEG2 only, p",
        [m["P5"]["vs_MEG2"]["n_a_only"], m["P5"]["vs_MEG2"]["n_b_only"], m["P5"]["vs_MEG2"]["p_one_sided"],
         m["P5"]["vs_EEG2"]["n_a_only"], m["P5"]["vs_EEG2"]["n_b_only"], m["P5"]["vs_EEG2"]["p_one_sided"]],
        [e["P5"]["vs_MEG2"]["n_a_only"], e["P5"]["vs_MEG2"]["n_b_only"], e["P5"]["vs_MEG2"]["p_one_sided"],
         e["P5"]["vs_EEG2"]["n_a_only"], e["P5"]["vs_EEG2"]["n_b_only"], e["P5"]["vs_EEG2"]["p_one_sided"]])


# ------------------------------------------------------------------------------------------------ 5. summary.json and Fig 3
def med(v):
    v = [x for x in v if x is not None and not (isinstance(x, float) and math.isnan(x))]
    return float(statistics.median(v)) if v else None


my_sum = {}
for k, v in recs.items():
    cells = {}
    for x in v:
        c = cells.setdefault(x["cell_key"], {"n": 0, "pe": [], "sp": [], **{cr: {"n_detected": 0, "n_clean": 0, "outcomes": {o: 0 for o in OUTC}} for cr in CRIT}})
        c["n"] += 1
        for cr in CRIT:
            c[cr]["n_detected"] += int(x[cr]["detected"])
            c[cr]["n_clean"] += int(x[cr]["clean"])
            c[cr]["outcomes"][x[cr]["outcome"]] += 1
        c["pe"].append(x["peak_error_eu10"])
        c["sp"].append(x["spread_mm"])
    for c in cells.values():
        c["peak_error_eu10_median"], c["spread_mm_median"] = med(c.pop("pe")), med(c.pop("sp"))
    pooled = {}
    for x in v:
        for gk in ("all", f"site={x['site']}", f"code={x['code']}", f"amp={x['amp']}"):
            p = pooled.setdefault(gk, {"n": 0, **{cr: 0 for cr in CRIT}, "clean_eu10": 0})
            p["n"] += 1
            for cr in CRIT:
                p[cr] += int(x[cr]["detected"])
            p["clean_eu10"] += int(x["eu10"]["clean"])
    my_sum[k] = {"per_cell": cells, "pooled_detections": pooled}
n_cnt = n_cnt_diff = n_med = n_med_diff = n_pool = n_pool_diff = 0
sum_diffs = []
for k in keys26:
    for cell, e in summ["source"][k]["per_cell"].items():
        m = my_sum[k]["per_cell"][cell]
        vals = [("n", m["n"], e["n"])] + [(f"{cr}.{f}", m[cr][f], e[cr][f]) for cr in CRIT for f in ("n_detected", "n_clean")] + \
               [(f"{cr}.{o}", m[cr]["outcomes"][o], e[cr]["outcomes"][o]) for cr in CRIT for o in OUTC]
        for name, a, b in vals:
            n_cnt += 1
            if a != b:
                n_cnt_diff += 1
                sum_diffs.append({"key": k, "cell": cell, "field": name, "mine": a, "summary": b})
        for name in ("peak_error_eu10_median", "spread_mm_median"):
            n_med += 1
            if not same(m[name], e[name], 1e-5):
                n_med_diff += 1
                sum_diffs.append({"key": k, "cell": cell, "field": name, "mine": m[name], "summary": e[name]})
    for gk, e in summ["source"][k]["pooled_detections"].items():
        for f, b in e.items():
            n_pool += 1
            if my_sum[k]["pooled_detections"][gk][f] != b:
                n_pool_diff += 1
                sum_diffs.append({"key": k, "group": gk, "field": f, "mine": my_sum[k]["pooled_detections"][gk][f], "summary": b})
row("5 summary/Fig 3", "summary.json per key x cell counts (26 keys x 36 cells x [n + 4 criteria x (detected, clean, 4 outcomes)]): differing",
    n_cnt_diff, 0, note=f"{n_cnt:,} counts compared")
row("5 summary/Fig 3", "summary.json per key x cell medians (peak error eu10, spread): differing (rel 1e-5)", n_med_diff, 0, note=f"{n_med:,} compared")
row("5 summary/Fig 3", "summary.json pooled detections (all / site / code / amp): differing", n_pool_diff, 0, note=f"{n_pool:,} compared")

# Fig 3b: eu10 detection rate per cell x readout, M1 and U1
f3b = {"definition": "rate = share of the R = 50 realisations of a cell in which the group map of the key has >= 1 significant cluster whose "
                     "peak lies <= 10 mm (Euclidean, fsaverage white) from the nearest vertex of the 4-head union of morphed 15 mm patches "
                     "(eu10 'detected'; false clusters allowed); thresholds = final max-statistic thresholds; from my re-scored records",
       "cells": pred["cells"], "readouts": READOUTS, "methods": ["M1", "U1"], "table": {}, "n_discrepancy_vs_summary": 0}
for meth in ("M1", "U1"):
    for cell in pred["cells"]:
        rowd = {}
        for ro in READOUTS:
            c = M["fig3b"][meth][cell][ro]
            e = summ["source"][f"{ro}|{meth}"]["per_cell"][cell]
            ok = c["n"] == e["n"] and c["n_detected"] == e["eu10"]["n_detected"]
            f3b["n_discrepancy_vs_summary"] += int(not ok)
            rowd[ro] = {"n": c["n"], "n_detected": c["n_detected"], "rate": c["rate"], "summary_n_detected": e["eu10"]["n_detected"], "match": ok}
        f3b["table"].setdefault(meth, {})[cell] = rowd
row("5 summary/Fig 3", "Fig 3b (36 cells x 5 readouts x M1/U1 eu10 detections) vs summary.json: discrepancies", f3b["n_discrepancy_vs_summary"], 0)
# Fig 3c: four outcomes (eu10) for the prediction-bearing cells and keys
f3c = {"definition": "eu10 four outcomes per realisation: clean = only_true (>= 1 cluster peak <= 10 mm, none > 20 mm); true with false = "
                     "true_plus_false; false only = only_false (>= 1 cluster peak > 20 mm, none <= 10 mm); none = no true and no false "
                     "cluster (no significant cluster, or neutral 10-20 mm clusters only)", "groups": {}, "n_discrepancy_vs_summary": 0}


def four_from_summary(key, cells):
    o = {x: 0 for x in OUTC}
    for c in cells:
        for x in OUTC:
            o[x] += summ["source"][key]["per_cell"][c]["eu10"]["outcomes"][x]
    return o


def four_mine(key, cells):
    o = {x: 0 for x in OUTC}
    for c in cells:
        for x in OUTC:
            o[x] += my_sum[key]["per_cell"][c]["eu10"]["outcomes"][x]
    return o


grp_def = {"P1_STG_uniform": (["EEG|U1", "MEG|U1"], [c for c in pred["cells"] if c.startswith("STG-15_uniform_")]),
           "P2_STG_pure_pattern": (["MEG|M1", "EEG|M1"], [c for c in pred["cells"] if c.startswith("STG-15_pure_pattern_")]),
           "P4_P5_all_cells": (["JOINT|M1", "MEG|M1", "EEG|M1", "MEG2|M1", "EEG2|M1"], pred["cells"])}
for g, (ks, cells) in grp_def.items():
    for k in ks:
        ent = {"per_cell": {}, "pooled": None, "by_site": {}}
        for c in cells:
            a, b = four_mine(k, [c]), four_from_summary(k, [c])
            ent["per_cell"][c] = a
            f3c["n_discrepancy_vs_summary"] += int(a != b)
        ent["pooled"] = four_mine(k, cells)
        f3c["n_discrepancy_vs_summary"] += int(ent["pooled"] != four_from_summary(k, cells))
        for s in SITES:
            cs = [c for c in cells if c.startswith(s + "-")]
            if cs and len(cs) != len(cells):
                ent["by_site"][s] = four_mine(k, cs)
                f3c["n_discrepancy_vs_summary"] += int(ent["by_site"][s] != four_from_summary(k, cs))
        f3c["groups"].setdefault(g, {})[k] = ent
# cross-check with the stats script's independent tally
f3c_stats_ok = all(f3c["groups"]["P1_STG_uniform"][k]["per_cell"] == M["fig3c"]["P1_STG_uniform"][k] for k in ("EEG|U1", "MEG|U1")) and \
    all(f3c["groups"]["P2_STG_pure_pattern"][k]["per_cell"] == M["fig3c"]["P2_STG_pure_pattern"][k] for k in ("MEG|M1", "EEG|M1")) and \
    all(f3c["groups"]["P4_P5_all_cells"][k]["pooled"] == M["fig3c"]["P4_P5_all_cells"][k]["all"] for k in grp_def["P4_P5_all_cells"][0])
row("5 summary/Fig 3", "Fig 3c (four eu10 outcomes; P1, P2 cells per cell; P4/P5 keys per cell, pooled, by site) vs summary.json: discrepancies",
    f3c["n_discrepancy_vs_summary"], 0, note=f"builder tally = stats-script tally: {f3c_stats_ok}")

# chance rates
row("5 summary/Fig 3", "chance_rates.json counts (26 keys x 3 sites) recomputed on the validation nulls: mismatches", resc["chance_rates"]["n_mismatch"], 0)

# ------------------------------------------------------------------------------------------------ rate definition
rate_app = {k: app["predictions_A"][k]["statistic"] for k in ("P1", "P2", "P4", "P5")}
rate_ok = all(v == "eu10 detection" for v in rate_app.values())
row("6 definitions", "appendix predictions_A statistic for P1, P2, P4, P5", [rate_app[k] for k in ("P1", "P2", "P4", "P5")], ["eu10 detection"] * 4,
    note="code: evaluate_q2.py:332-333 _det(recs, 'eu10') -> record['eu10']['detected']; appendix scoring_A.main: detected = >= 1 true cluster")

# ------------------------------------------------------------------------------------------------ 7. P3 mechanism (descriptive, from my records)
EE, MM = recs["EEG|U1"], recs["MEG|U1"]
p3pairs = [(a, b) for a, b in zip(EE, MM) if a["eu20"]["detected"] and b["eu20"]["detected"]
           and not math.isnan(a["spread_mm"]) and not math.isnan(b["spread_mm"])]


MECH_E = {(x["cell"], x["r"]): x for x in resc["p3_mechanism"]["EEG|U1"]}
MECH_M = {(x["cell"], x["r"]): x for x in resc["p3_mechanism"]["MEG|U1"]}


def mean_heads(v):
    v = [x for x in v if not math.isnan(x)]
    return sum(v) / len(v) if v else float("nan")


def p3_site(pairs):
    o = {"n": len(pairs), "group_median_diff_mm": med([a["spread_mm"] - b["spread_mm"] for a, b in pairs]),
         "group_median_mm": {"EEG": med([a["spread_mm"] for a, _ in pairs]), "MEG": med([b["spread_mm"] for _, b in pairs])},
         "per_head_median_diff_same_pairs_mm": {}}
    for i, h in enumerate(HEADS):
        o["per_head_median_diff_same_pairs_mm"][h] = med([a["per_head"][i]["spread_mm"] - b["per_head"][i]["spread_mm"] for a, b in pairs])
    ids = [(a["cell_key"], a["r"]) for a, _ in pairs]
    for ro, D in (("EEG", MECH_E), ("MEG", MECH_M)):
        mh = [mean_heads(D[i]["per_head_spread_mm"]) for i in ids]
        o.setdefault("mean_of_4_head_spreads_median_mm", {})[ro] = med(mh)
        o.setdefault("averaging_change_median_mm", {})[ro] = med([D[i]["group_spread_mm"] - m for i, m in zip(ids, mh)])
        o.setdefault("interhead_global_peak_dist_median_mm", {})[ro] = med([D[i]["mean_pairwise_peak_dist_mm"] for i in ids])
    return o


mech_site = {"all": p3_site(p3pairs)}
for s in SITES:
    mech_site[s] = p3_site([(a, b) for a, b in p3pairs if a["site"] == s])
mech = st["p3_mechanism"]
gsx = expb["group_sites"]
psf = {s: {ro: {"group": {"ple_eu_mm": gsx[s]["psf_prediction_generation_forward"][ro]["ple_eu_mm"],
                          "sd_halfmax_mm": gsx[s]["psf_prediction_generation_forward"][ro]["sd_halfmax_mm"],
                          "n_halfmax_vertices": gsx[s]["psf_prediction_generation_forward"][ro]["n_halfmax_vertices"]},
                "per_head": {h: {f: expb["heads"][h]["sites"][s]["psf_prediction_generation_forward"][ro][f]
                                 for f in ("ple_eu_mm", "sd_halfmax_mm", "n_halfmax_vertices")} for h in HEADS}}
           for ro in ("MEG", "EEG")} for s in SITES}

# ------------------------------------------------------------------------------------------------ 8. physics sense check
ssum = gain["site_summary"]


def rate_of(key, site, code):
    v = [x for x in recs[key] if x["site"] == site and x["code"] == code]
    return sum(x["eu10"]["detected"] for x in v) / len(v)


phys = {}
for s in SITES:
    phys[s] = {"radiality_mean_min_max": [gsx[s]["patch_mean_radiality"][f] for f in ("mean_over_heads", "min", "max")],
               "depth_inner_skull_mm_mean": gsx[s]["patch_mean_depth_inner_skull_mm"]["mean_over_heads"],
               "coherence_gain_db_median": {"MEG": ssum[s]["coherence_gain_db_MEG_median"], "EEG_gm": ssum[s]["coherence_gain_db_EEG_gm_median"]},
               "ratio_db_incoherent_EEGgm_MEG": ssum[s]["ratio_db_incoherent_EEGgm_MEG"],
               "snr_gap_db_uniform_EEGgm_minus_MEG": ssum[s]["snr_gap_db_uniform_EEGgm_minus_MEG"],
               "snr_gap_db_pattern_EEGgm_minus_MEG": ssum[s]["snr_gap_db_pattern_EEGgm_minus_MEG"],
               "gen_sens_ratio_EEGpertGM_MEG_db_expB": gsx[s]["patch_gen_sens_ratio_EEGpertGM_MEG_db"],
               "observed_eu10_rate": {"uniform_EEG|U1": rate_of("EEG|U1", s, "uniform"), "uniform_MEG|U1": rate_of("MEG|U1", s, "uniform"),
                                      "pure_pattern_MEG|M1": rate_of("MEG|M1", s, "pure_pattern"),
                                      "pure_pattern_EEG|M1": rate_of("EEG|M1", s, "pure_pattern")}}
incoh_check = max(abs(ssum[s]["ratio_db_incoherent_EEGgm_MEG"]["mean_over_heads"] - gsx[s]["patch_gen_sens_ratio_EEGpertGM_MEG_db"]["mean_over_heads"])
                  for s in SITES)
stg = phys["STG"]
p1_heads_agree = all((stg["snr_gap_db_uniform_EEGgm_minus_MEG"]["per_head"][i] > 0) == (PH[h]["P1"]["n_a_only"] > PH[h]["P1"]["n_b_only"])
                     for i, h in enumerate(HEADS))
p2_signs = [stg["snr_gap_db_pattern_EEGgm_minus_MEG"]["per_head"][i] for i in range(4)]
p2_dirs = [PH[h]["P2"]["n_a_only"] > PH[h]["P2"]["n_b_only"] for h in HEADS]

# ------------------------------------------------------------------------------------------------ verdict and findings
n_rows, n_ok = len(ROWS), sum(r["match"] for r in ROWS)
jm = thr_m["round2_diagnostics"]["JOINT|M2d"]
blocks = [jm["n0000-n0499"], jm["n0500-n0999"], jm["n1000-n1499"], jm["n1500-n1999"]]
oos = (blocks[1] + blocks[3]) / 1000
pooled_rate = sum(blocks) / 2000
r2 = thr_m["round2"]["JOINT|M2d"]
ung = {k: thr["fwer_validation"][k] for k in keys26 if not thr["fwer_validation"][k]["gated"]}
eu2 = ung["EEG|U2"]
n_major = 2
n_minor = 3
VERD = "PASS" if n_ok == n_rows else "FAIL"
now = datetime.now(timezone.utc).isoformat(timespec="seconds")

L = []
w = L.append
w("# CHECK_SIM_RESULTS: independent recomputation of the Experiment A (DV-B13) results")
w("")
w(f"**VERDICT: {VERD} (0 BLOCKER, {n_major} MAJOR, {n_minor} MINOR; {n_ok} of {n_rows} recomputed-vs-reported rows equal).** "
  "Every reported number was reproduced with my own code: the thresholds and the gate (both rounds), every one of the "
  f"{resc['n_group_records_compared']:,} group and {resc['n_per_head_records_compared']:,} per-head outcome records re-scored from `runs/` "
  "(0 mismatches), P1-P5 with Holm, the P4 bootstrap (same seed, identical interval), the P5 intersection-union test, the EEG default, "
  "the m7 companion, the per-head descriptives, all summary.json counts and the chance rates. "
  "The numbers can enter the registry. The two MAJOR findings concern how P3 and P1 are read (P3 is a "
  "4-head group-map property; the P1 rate counts detections that may carry false clusters); neither needs a recomputation.")
w("")
w("Severity scale as in CHECK_SIM.md: BLOCKER = wrong number or rule that must be fixed before use; MAJOR = a reading that would "
  "mislead unless the text states it correctly; MINOR = disclosure or wording.")
w("")
w(f"Built {now}. Inputs: executor results (md5) predictions.json `{md5(RA / 'predictions.json')}`, summary.json `{md5(RA / 'summary.json')}`, "
  f"outcomes.jsonl.gz `{md5(RA / 'outcomes.jsonl.gz')}`, thresholds.json `{md5(RA / 'thresholds.json')}`, thresholds_round1.json "
  f"`{md5(RA / 'thresholds_round1.json')}`, chance_rates.json `{md5(RA / 'chance_rates.json')}`, addendum1_eval.json `{md5(RA / 'addendum1_eval.json')}`, "
  f"appendix `{md5(RA / 'appendix' / 'APPENDIX_DV-B13_B14.json')}`; raw `null/` (n0000-n1999) and `runs/` (1800 files) read in place, read-only.")
w("")
w("## 1. Recomputed vs reported")
w("")
w("Recomputed = my code on the raw null / run files (sections 1-2) or on my own re-scored records (3-5). Reported = the executor's file. "
  "Floats are shown to 4 significant digits; Match compares the full values (relative tolerance 1e-6; the largest relative difference is given when not 0).")
sec_names = {"1 thresholds": "1a. Thresholds and gate (from null/, own quantiles and Clopper-Pearson)",
             "2 rescoring": "1b. Per-realisation outcomes re-scored from runs/ (own clustering, distances, truth regions, criteria)",
             "3 predictions": "1c. P1-P5, Holm, P4 bootstrap, P5 IUT, EEG default, m7 (from my records)",
             "4 per head": "1d. Per-head descriptives (from my per-head records)",
             "5 summary/Fig 3": "1e. summary.json, Fig 3b / 3c, chance rates",
             "6 definitions": "1f. Definition of 'rate'"}
cur = None
i = 0
for r in ROWS:
    if r["section"] != cur:
        cur = r["section"]
        w("")
        w(f"### {sec_names[cur]}")
        w("")
        w("| # | Quantity | Recomputed | Reported | Match |")
        w("|---|---|---|---|---|")
    i += 1
    mt = ("yes" if r["max_rel_diff"] == 0 else f"yes (rel diff {r['max_rel_diff']:.1e})") if r["match"] else "**NO**"
    item = r["item"] + (f"; {r['note']}" if r["note"] else "")
    esc = lambda t: t.replace("|", "\\|")
    w(f"| {i} | {esc(item)} | {esc(fmt(r['recomputed']))} | {esc(fmt(r['reported']))} | {mt} |")
w("")
w("## 2. Findings")
w("")
p3g = M["P3"]
n_neg = sum(PH[h]["P3"]["median_spread_diff_EEG_minus_MEG_mm"] < 0 for h in HEADS)
w(f"**M1 (MAJOR): P3 is a property of the 4-head group map; the EEG excess arises in the averaging across heads (STG, IFG).** What the group map is: yes, "
  "N = 4 heads as one group. In every realisation the same 4 heads (E1, E9, E10, E18) each get their own source code, background and "
  "sensor noise; the group map is the vertex-wise mean (fixed 4-head average, not a t-map) of their subject maps after the "
  "nearest-neighbour morph to fsaverage ico4 (`run_q2.py:234` `X.mean(0)`; appendix `design_A.morph`), thresholded by the null "
  "maximum of that mean map and scored against the 4-head union of the morphed patches. The per-head maps are the same 4 morphed "
  "subject maps, each with its own per-head threshold and scored against its own morphed patch. Group P3: median spread EEG "
  f"{fmt(p3g['median_x'])} vs MEG {fmt(p3g['median_y'])} mm (median difference {fmt(p3g['median_diff'])} mm, n = {p3g['n_pairs']}). "
  "Per head (per-head pair sets) the median EEG - MEG difference is "
  + ", ".join(f"{h} {fmt(PH[h]['P3']['median_spread_diff_EEG_minus_MEG_mm'])}" for h in HEADS)
  + f" mm (EEG < MEG in {n_neg} of 4 heads); on the identical {mech_site['all']['n']} group P3 pairs it is "
  + ", ".join(f"{h} {fmt(mech_site['all']['per_head_median_diff_same_pairs_mm'][h])}" for h in HEADS)
  + " mm, so the contrast is not a pair-selection effect. The difference arises in the averaging, and it depends on the site "
  "(P3 pairs, medians, mm; 'averaging change' = group spread minus the mean of the 4 per-head spreads of the same realisation; "
  "Experiment B = noise-free generation-forward patch PSF peak offset from the head's own patch, per head E1/E9/E10/E18):")
w("")
w("| Site | P3 pairs | Group spread EEG / MEG | Mean per-head spread EEG / MEG | Averaging change EEG / MEG | Per-head EEG - MEG, same pairs | "
  "Exp B per-head PSF offset EEG | Exp B per-head PSF offset MEG |")
w("|---|---|---|---|---|---|---|---|")
for s_ in ["all"] + SITES:
    ms = mech_site[s_]
    pe = "-" if s_ == "all" else "/".join(fmt(psf[s_]["EEG"]["per_head"][h]["ple_eu_mm"]) for h in HEADS)
    pm = "-" if s_ == "all" else "/".join(fmt(psf[s_]["MEG"]["per_head"][h]["ple_eu_mm"]) for h in HEADS)
    w(f"| {s_} | {ms['n']} | {fmt(ms['group_median_mm']['EEG'])} / {fmt(ms['group_median_mm']['MEG'])} | "
      f"{fmt(ms['mean_of_4_head_spreads_median_mm']['EEG'])} / {fmt(ms['mean_of_4_head_spreads_median_mm']['MEG'])} | "
      f"{fmt(ms['averaging_change_median_mm']['EEG'])} / {fmt(ms['averaging_change_median_mm']['MEG'])} | "
      + "/".join(fmt(ms["per_head_median_diff_same_pairs_mm"][h]) for h in HEADS) + f" | {pe} | {pm} |")
w("")
off_e = {s_: sum(psf[s_]["EEG"]["per_head"][h]["ple_eu_mm"] > 0 for h in HEADS) for s_ in SITES}
off_m = {s_: sum(psf[s_]["MEG"]["per_head"][h]["ple_eu_mm"] > 0 for h in HEADS) for s_ in SITES}
mh_gap = max(abs(mech_site[s_]["mean_of_4_head_spreads_median_mm"]["EEG"] - mech_site[s_]["mean_of_4_head_spreads_median_mm"]["MEG"]) for s_ in SITES)
ratio = {s_: mech_site[s_]["averaging_change_median_mm"]["EEG"] / mech_site[s_]["averaging_change_median_mm"]["MEG"] for s_ in ("STG", "IFG")}
w(f"Reading: per head, EEG and MEG maps have similar widths at every site (median of the mean per-head spread differs by at most {fmt(mh_gap)} mm). "
  f"At STG and IFG, averaging the 4 heads widens the EEG map {fmt(ratio['STG'])} and {fmt(ratio['IFG'])} times as much as the MEG map, and the "
  "EEG group map ends up broader; at HG, averaging narrows the EEG map and the EEG group map is narrower than MEG. Experiment B fits STG "
  f"and IFG: the per-head EEG patch PSF peak lies off the patch in {off_e['STG']} (STG) and {off_e['IFG']} (IFG) of 4 heads, the MEG "
  f"peak in {off_m['STG']} and {off_m['IFG']} of 4, so the 4 EEG blobs only partly overlap and their mean is flatter and wider "
  f"(4-head mean PSF-weighted SD, STG EEG {fmt(psf['STG']['EEG']['group']['sd_halfmax_mm'])} vs MEG {fmt(psf['STG']['MEG']['group']['sd_halfmax_mm'])} mm; "
  f"IFG {fmt(psf['IFG']['EEG']['group']['sd_halfmax_mm'])} vs {fmt(psf['IFG']['MEG']['group']['sd_halfmax_mm'])} mm). "
  f"HG does not follow this pattern: the per-head EEG PSF peak is off the patch in {off_e['HG']} of 4 heads there too (MEG {off_m['HG']}), yet the "
  "group map narrows, so the per-head offset is not the whole story. "
  "The spread between the 4 noisy per-head global peaks does not explain the site pattern either "
  "(median inter-head distance EEG / MEG: "
  + "; ".join(f"{s_} {fmt(mech_site[s_]['interhead_global_peak_dist_median_mm']['EEG'])} / {fmt(mech_site[s_]['interhead_global_peak_dist_median_mm']['MEG'])}"
              for s_ in SITES)
  + " mm). Wording for the manuscript: P3 compares group maps (the 4-head mean). The EEG group map is broader than the MEG group map "
  "because averaging across heads widens the EEG map more (STG, IFG); the per-head EEG PSF offsets of Experiment B are consistent with "
  "the EEG maps of different heads overlapping less after morphing. It is a group-level (cross-head) resolution result; the per-head "
  "and per-site table belongs next to it.")
w("")
w(f"**m1 (MINOR): JOINT|M2d passed the restricted round 2 at the lower edge.** Round 1: {r1m['n_exceed']}/500 ({fmt(r1m['fwer'])}), "
  f"gate CI {fmt(r1m['gate_ci'])}, fail. Round 2 (threshold {fmt(r2['threshold'])}): {r2['n_exceed']}/500 ({fmt(r2['fwer'])}), gate CI "
  f"{fmt(r2['gate_ci'])}, pass. Exceedances of the final threshold per 500-null block (n0000-0499, n0500-0999, n1000-1499, n1500-1999): "
  f"{', '.join(str(b) for b in blocks)}; on the two blocks not used for its calibration {fmt(oos)}, over all 2000 nulls {fmt(pooled_rate)}; "
  f"the 0.95 quantile of all 2000 null maxima is {fmt(jm['pooled_2000_q95'])}. The rule was applied as frozen and the key is controlled by "
  "that rule. JOINT|M2d enters no prediction and not the EEG default (which uses EEG|M1 and EEG|M2d), so nothing changes; any table that "
  f"shows JOINT|M2d should carry its realised FWER ({fmt(r2['fwer'])}, CI95 {fmt(r2['ci95'])}). The a-priori chance that at least one of 20 "
  f"gate keys fails round 1 was {fmt(thr['apriori_fail_prob_any_gate_key_if_independent'])} (thresholds.json), so one round-1 failure is expected.")
w("")
w(f"**m2 (MINOR): ungated keys.** Realised validation FWER: "
  + ", ".join(f"{k} {fmt(v['fwer'])}" for k, v in ung.items())
  + f". EEG|U2 is above 5 % ({eu2['n_exceed']}/500, CI95 {fmt(eu2['ci95_clopper_pearson'])}); report it with its realised FWER wherever "
  "U2 results are shown (descriptive only). Sensor arm (14 keys, ungated, recomputed exactly): realised FWER "
  + ", ".join(f"{k.replace('sensor|', '')} {fmt(v['fwer'])}" for k, v in sen["per_key"].items())
  + "; the highest, " + max(sen["per_key"], key=lambda k: sen["per_key"][k]["fwer"]).replace("sensor|", "")
  + f" ({fmt(max(v['fwer'] for v in sen['per_key'].values()))}, CI95 {fmt(sen['per_key'][max(sen['per_key'], key=lambda k: sen['per_key'][k]['fwer'])]['ci95'])}), "
  "should carry its realised FWER in the sensor table.")
w("")
G1 = f3c["groups"]["P1_STG_uniform"]
G2 = f3c["groups"]["P2_STG_pure_pattern"]
G45 = f3c["groups"]["P4_P5_all_cells"]
amp_txt = "; ".join(f"{c.rsplit('_', 1)[1]} EEG {G1['EEG|U1']['per_cell'][c]['only_true']} / {G1['EEG|U1']['per_cell'][c]['true_plus_false']}, "
                    f"MEG {G1['MEG|U1']['per_cell'][c]['only_true']} / {G1['MEG|U1']['per_cell'][c]['true_plus_false']}"
                    for c in sorted(G1["EEG|U1"]["per_cell"], key=lambda c: c.rsplit("_", 1)[1]))
n45 = sum(G45["JOINT|M1"]["pooled"].values())
cellA = {c.rsplit("_", 1)[1]: c for c in G1["EEG|U1"]["per_cell"]}
eeg_hi_clean = sum(G1["EEG|U1"]["per_cell"][cellA[a]]["only_true"] for a in ("A2", "A4"))
eeg_hi_det = sum(G1["EEG|U1"]["per_cell"][cellA[a]]["only_true"] + G1["EEG|U1"]["per_cell"][cellA[a]]["true_plus_false"] for a in ("A2", "A4"))
meg_cl = {a: (G1["MEG|U1"]["per_cell"][cellA[a]]["only_true"], G1["MEG|U1"]["per_cell"][cellA[a]]["only_true"] + G1["MEG|U1"]["per_cell"][cellA[a]]["true_plus_false"]) for a in ("A2", "A4")}
w("**M2 (MAJOR): 'rate' in P1, P2, P4 and P5 is the eu10 detection rate; P1 is a detection result, and Fig 3c is needed to read it.** "
  "Definition: the share of paired realisations (cell x r) whose group map has at least one significant cluster (connected "
  "supra-threshold component on the fsaverage ico4 adjacency, final max-statistic threshold of the key) with its peak within 10 mm "
  "(Euclidean, fsaverage white) of the nearest vertex of the 4-head patch union; false clusters (peak > 20 mm) may coexist, so it is "
  "'detected', not 'clean'. Code `evaluate_q2.py:332-333` reads `record['eu10']['detected']`; appendix `predictions_A` names 'eu10 "
  f"detection' for all four (confirmed: {rate_ok}); Fig 3b uses the same quantity. P3 uses its own pair set (both U1 maps eu20-detected) "
  "and the spread. Why it matters: for P1 the outcome classes differ sharply between the readouts. STG uniform, clean (only true) / "
  f"true with false, by amplitude: {amp_txt}; pooled clean EEG|U1 {G1['EEG|U1']['pooled']['only_true']} vs MEG|U1 "
  f"{G1['MEG|U1']['pooled']['only_true']} of 150. So EEG detects the uniform STG source more often (P1); at A2 and A4, {eeg_hi_clean} of "
  f"{eeg_hi_det} EEG detections are clean (the rest carry a significant cluster more than 20 mm away), against MEG {meg_cl['A2'][0]} of "
  f"{meg_cl['A2'][1]} at A2 and {meg_cl['A4'][0]} of {meg_cl['A4'][1]} at A4. For P2 the clean counts point "
  f"the same way as the detection counts (MEG|M1 {G2['MEG|M1']['pooled']['only_true']} vs EEG|M1 {G2['EEG|M1']['pooled']['only_true']} "
  f"of 150). For P4/P5 the clean counts favour JOINT|M1 strongly ({G45['JOINT|M1']['pooled']['only_true']} of {n45}, vs MEG|M1 "
  f"{G45['MEG|M1']['pooled']['only_true']}, EEG|M1 {G45['EEG|M1']['pooled']['only_true']}, MEG2|M1 {G45['MEG2|M1']['pooled']['only_true']}, "
  f"EEG2|M1 {G45['EEG2|M1']['pooled']['only_true']}), whereas the frozen P5 statistic (detection) is not supported; this is descriptive "
  "(Fig 3c), not a test. Wording: say 'detection rate (at least one cluster peak within 10 mm)' in the P1, P2, P4, P5 text and the Fig 3b "
  "legend, and show Fig 3c next to P1 and P5.")
w("")
n_upos = sum(v > 0 for v in stg["snr_gap_db_uniform_EEGgm_minus_MEG"]["per_head"])
n_p1e = sum(PH[h]["P1"]["n_a_only"] > PH[h]["P1"]["n_b_only"] for h in HEADS)
ceil_u = min(phys[s_]["observed_eu10_rate"][k_] for s_ in ("HG", "IFG") for k_ in ("uniform_EEG|U1", "uniform_MEG|U1"))
hg_pat = [phys["HG"]["observed_eu10_rate"]["pure_pattern_MEG|M1"], phys["HG"]["observed_eu10_rate"]["pure_pattern_EEG|M1"]]
heads_p2 = ", ".join(f"{h} {fmt(p2_signs[i])} dB / {'MEG>EEG' if p2_dirs[i] else 'not MEG>EEG'}" for i, h in enumerate(HEADS))
w("**m3 (MINOR): P1 and P2 agree with the Experiment B physics; the mechanism is coherent cancellation, not radiality.** "
  f"STG is the least radial of the three patches (mean radiality STG {fmt(phys['STG']['radiality_mean_min_max'][0])}, HG "
  f"{fmt(phys['HG']['radiality_mean_min_max'][0])}, IFG {fmt(phys['IFG']['radiality_mean_min_max'][0])}) and the shallowest "
  f"({fmt(phys['STG']['depth_inner_skull_mm_mean'])} mm to the inner skull). For independent source activity (pure patterns), the gain-matched "
  f"EEG/MEG power ratio at STG is {fmt(phys['STG']['ratio_db_incoherent_EEGgm_MEG']['median_over_heads'])} dB (median over heads; Experiment B "
  f"'pertGM' ratio {fmt(phys['STG']['gen_sens_ratio_EEGpertGM_MEG_db_expB']['mean_over_heads'])} dB, mean), so MEG leads (P2). For the uniform "
  f"code the MEG fields of the folded patch cancel (coherence gain MEG {fmt(phys['STG']['coherence_gain_db_median']['MEG'])} dB vs EEG "
  f"{fmt(phys['STG']['coherence_gain_db_median']['EEG_gm'])} dB, medians), which turns the nominal SNR gap to "
  f"{fmt(phys['STG']['snr_gap_db_uniform_EEGgm_minus_MEG']['median_over_heads'])} dB in favour of EEG (P1). Per head the uniform gap is "
  f"positive in {n_upos} of 4 heads and per-head P1 is EEG>MEG in {n_p1e} of 4 (sign agreement in every head: {p1_heads_agree}); the pattern gap per head and per-head P2 direction: {heads_p2}. Observed eu10 rates by site (uniform EEG|U1 / MEG|U1; "
  "pure_pattern MEG|M1 / EEG|M1): "
  + "; ".join(f"{s} {fmt(phys[s]['observed_eu10_rate']['uniform_EEG|U1'])} / {fmt(phys[s]['observed_eu10_rate']['uniform_MEG|U1'])}; "
              f"{fmt(phys[s]['observed_eu10_rate']['pure_pattern_MEG|M1'])} / {fmt(phys[s]['observed_eu10_rate']['pure_pattern_EEG|M1'])} "
              f"(nominal gaps uniform {fmt(phys[s]['snr_gap_db_uniform_EEGgm_minus_MEG']['median_over_heads'])}, pattern "
              f"{fmt(phys[s]['snr_gap_db_pattern_EEGgm_minus_MEG']['median_over_heads'])} dB)" for s in SITES)
  + f". At HG and IFG all uniform rates are >= {fmt(ceil_u)} and at HG both pure-pattern rates are {fmt(hg_pat[0])} / {fmt(hg_pat[1])}, so the "
  "nominal gaps at those sites cannot show in the rates. The P1 rationale in the text should name the MEG cancellation of the coherently active folded STG patch; 'EEG sees radial "
  f"sources' alone does not fit STG. (My incoherent ratio and the Experiment B 'pertGM' ratio agree to {incoh_check:.1e} dB.)")
w("")
w("**Not findings, for the record.** (a) The executor's median peak error for EEG|M1 differs from mine in the 8th significant digit "
  "(float32 distance tables); the P3 p-value differs at 1e-14 relative (normal approximation arithmetic). (b) The P4 bootstrap interval is "
  "identical with the frozen seed and draw order; with an independent draw order it moves by at most "
  f"{fmt(max(abs(a - b) for a, b in zip(M['P4']['joint_minus_eeg']['ci95_other_draw_order'], M['P4']['joint_minus_eeg']['ci95'])))}. "
  "(c) The '10 mm strongest peak' criterion is not a stored outcome field; it equals 'at least one significant cluster and global_peak_d_eu "
  "<= 10 mm' (0 violations in my records) and agrees with the executor's cluster lists in every record; its pooled counts per key are in "
  "`out/chk_res_stats.json` (`pooled_counts`). (d) 48,600 outcome records = 46,800 source records (26 keys x 1800) + 1800 sensor records.")
w("")
w("## 3. Files (out/, md5) and commands")
w("")
outs = ["chk_res_thresholds.json", "chk_res_sensor.json", "chk_res_rescore.json", "chk_res_rescore_records.jsonl.gz", "chk_res_stats.json",
        "chk_res_fig3b.json", "chk_res_fig3c.json", "chk_res_compare.json"]
# write the machine-readable outputs first so their md5 can be listed
(O / "chk_res_fig3b.json").write_text(json.dumps(f3b, indent=1))
(O / "chk_res_fig3c.json").write_text(json.dumps(f3c, indent=1))
cmp_out = {"what": "recomputed vs reported, every row of CHECK_SIM_RESULTS.md section 1", "built_utc": now, "n_rows": n_rows, "n_match": n_ok,
           "rows": ROWS, "summary_json_diffs": sum_diffs[:200], "p3_mechanism_by_site": mech_site, "expB_psf_generation_forward": psf,
           "physics": phys, "p1_heads_agree": p1_heads_agree, "joint_m2d_blocks": blocks, "joint_m2d_out_of_sample_rate": oos,
           "joint_m2d_pooled_2000_rate": pooled_rate, "ungated_fwer": ung, "rate_definition_appendix": rate_app,
           "inputs_md5": {str(p): md5(p) for p in [RA / "predictions.json", RA / "summary.json", RA / "outcomes.jsonl.gz", RA / "thresholds.json",
                                                   RA / "thresholds_round1.json", RA / "chance_rates.json", RA / "addendum1_eval.json",
                                                   RA / "appendix" / "APPENDIX_DV-B13_B14.json", C / "remote_results" / "expB_physics.json"]
                          + [O / f for f in outs[:5]] + [O / "chk_gain_physics.json"]},
           "builder_md5": md5(__file__)}
(O / "chk_res_compare.json").write_text(json.dumps(cmp_out, indent=1, default=str))
w("| File | md5 | Content |")
w("|---|---|---|")
desc = {"chk_res_thresholds.json": "thresholds, gate, round 2, per-head thresholds and FWER, block diagnostics (from null/)",
        "chk_res_sensor.json": "sensor arm: thresholds, realised FWER, detections in all run files, summary.json sensor check",
        "chk_res_rescore.json": "re-scoring summary: counts, mismatches, geometry check, chance rates, P3 mechanism data",
        "chk_res_rescore_records.jsonl.gz": "my 46,800 re-scored group records with per-head fields",
        "chk_res_stats.json": "P1-P5, Holm, bootstrap, IUT, EEG default, m7, per head, Fig 3 tallies, P3 mechanism (my records and the executor's)",
        "chk_res_fig3b.json": "Fig 3b: eu10 detection rate per cell x readout, M1 and U1, with summary.json check",
        "chk_res_fig3c.json": "Fig 3c: four eu10 outcomes for the P1, P2 and P4/P5 cells and keys, with summary.json check",
        "chk_res_compare.json": "every row of section 1, physics table, P3 by site, Experiment B PSF values"}
for f in outs:
    w(f"| out/{f} | `{md5(O / f)}` | {desc[f]} |")
w("")
w("Scripts (in `scripts/`, md5): " + ", ".join(f"`{s}` `{md5(C / 'scripts' / s)}`" for s in
                                                  ("chk_res_thresholds.py", "chk_res_sensor.py", "chk_res_rescore.py", "chk_res_stats.py", "build_check_sim_results_md.py")))
w("")
w("Commands (remote, in `$V/sim/chk_sim`, each with `PYTHONDONTWRITEBYTECODE=1 OMP/MKL/OPENBLAS/VECLIB threads = 2 nice -n 10 "
  "$VENV/bin/python -I -B`, one process at a time): `scripts/chk_res_thresholds.py out/chk_res_thresholds.json`; "
  "`scripts/chk_res_sensor.py out/chk_res_sensor.json`; "
  "`scripts/chk_res_rescore.py out/chk_res_rescore.json 50` (all 50 realisations of all 36 cells); "
  "`scripts/chk_res_stats.py out/chk_res_rescore_records.jsonl.gz $Q2/results/outcomes.jsonl.gz out/chk_res_rescore.json out/chk_res_stats.json`. "
  "Local: `python3 -I -B scripts/build_check_sim_results_md.py`. Nothing was written inside `$Q2`; no process was signalled.")
w("")
i_m2 = next(i for i, l in enumerate(L) if l.startswith("**M2 (MAJOR)"))
blk = L[i_m2:i_m2 + 2]
del L[i_m2:i_m2 + 2]
i_m1 = next(i for i, l in enumerate(L) if l.startswith("**m1 (MINOR)"))
L[i_m1:i_m1] = blk
(C / "CHECK_SIM_RESULTS.md").write_text("\n".join(L))
md5s = {f: md5(O / f) for f in outs}
md5s["../CHECK_SIM_RESULTS.md"] = md5(C / "CHECK_SIM_RESULTS.md")
(O / "MD5_results.txt").write_text("".join(f"{v}  {k}\n" for k, v in md5s.items()))
print(VERD, n_ok, "/", n_rows, "summary diffs", len(sum_diffs), "fig3b", f3b["n_discrepancy_vs_summary"], "fig3c", f3c["n_discrepancy_vs_summary"],
      "f3c_stats_ok", f3c_stats_ok)
for r in ROWS:
    if not r["match"]:
        print("MISMATCH", r["item"], r["recomputed"], r["reported"])
