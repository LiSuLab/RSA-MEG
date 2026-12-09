"""CHK-SIM results check 3-5: P1-P5, Holm, P4 bootstrap (frozen seed and draw order), P5 IUT, EEG default, m7 companion,
per-head descriptives, Fig 3b / 3c tables, from MY OWN re-scored records (chk_res_rescore_records.jsonl.gz), with the same
statistics also run on the executor's outcomes.jsonl.gz as a cross-check. Own implementations: exact McNemar (integer
binomial tail), Wilcoxon signed-rank normal approximation with tie correction (scipy 'approx' convention, no continuity
correction), Holm, stratified percentile bootstrap. No import of executor or v3 code. argv: records.jsonl.gz outcomes.jsonl.gz rescore.json out.json
"""
import gzip
import hashlib
import json
import math
import sys
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path

import numpy as np

HEADS = ["E1", "E9", "E10", "E18"]
SITES = ["HG", "STG", "IFG"]
READOUTS = ["MEG", "EEG", "JOINT", "MEG2", "EEG2"]
SEED = [20261204, 1678817216]        # v3 rng_for('q2mod', 'P4_bootstrap') = [seed_master, crc32('q2mod|P4_bootstrap') & 0x7FFFFFFF]


def md5(p):
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


def load(path):
    by = {}
    with gzip.open(path, "rt") as fh:
        for line in fh:
            r = json.loads(line)
            if r["key"] == "sensor":
                continue
            by.setdefault(r["key"], []).append(r)
    for k in by:
        by[k].sort(key=lambda x: (x["cell_idx"], x["r"]))
    return by


def sel(recs, site=None, code=None):
    return [x for x in recs if (site is None or x["site"] == site) and (code is None or x["code"] == code)]


def det(recs, crit="eu10"):
    return np.array([x[crit]["detected"] for x in recs], bool)


def mcnemar(a, b):
    n10, n01 = int(np.sum(a & ~b)), int(np.sum(~a & b))
    n = n10 + n01
    p = 1.0 if n == 0 else float(Fraction(sum(math.comb(n, k) for k in range(n10, n + 1)), 2 ** n))
    return {"n_pairs": int(a.size), "n_a_only": n10, "n_b_only": n01, "n_both": int(np.sum(a & b)), "n_neither": int(np.sum(~a & ~b)),
            "rate_a": float(a.mean()), "rate_b": float(b.mean()), "p_one_sided": p}


def wilcoxon_greater(x, y):
    d = np.asarray(x, float) - np.asarray(y, float)
    nz = d[d != 0]
    n = nz.size
    a = np.abs(nz)
    order = np.argsort(a, kind="mergesort")
    ranks = np.empty(n)
    sa = a[order]
    i = 0
    tie_term = 0.0
    while i < n:
        j = i
        while j + 1 < n and sa[j + 1] == sa[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        t = j - i + 1
        tie_term += t ** 3 - t
        i = j + 1
    tplus = float(ranks[nz > 0].sum())
    mean = n * (n + 1) / 4
    var = n * (n + 1) * (2 * n + 1) / 24 - tie_term / 48
    z = (tplus - mean) / math.sqrt(var)
    p = 0.5 * math.erfc(z / math.sqrt(2))
    return {"n_pairs": int(d.size), "n_zero": int(np.sum(d == 0)), "median_diff": float(np.median(d)), "median_x": float(np.median(x)),
            "median_y": float(np.median(y)), "statistic_T_plus": tplus, "z": z, "p_one_sided": p}


def holm(p):
    names = list(p)
    order = sorted(range(len(names)), key=lambda i: p[names[i]])
    out, run, m = {}, 0.0, len(names)
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (m - rank) * p[names[i]]))
        out[names[i]] = run
    return out


def boot_frozen_order(a, b, strata, n_boot, seed):
    """Stratified percentile bootstrap of mean(a) - mean(b); groups in ascending stratum order, one integers() call per group
    per draw (the frozen draw order)."""
    rng = np.random.default_rng(seed)
    d = a.astype(float) - b.astype(float)
    strata = np.asarray(strata)
    groups = [np.flatnonzero(strata == s) for s in sorted(set(strata.tolist()))]
    draws = np.empty(n_boot)
    for k in range(n_boot):
        tot = 0.0
        for g in groups:
            tot += d[g[rng.integers(0, g.size, g.size)]].sum()
        draws[k] = tot / d.size
    return float(d.mean()), float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))


def boot_other_order(a, b, strata, n_boot, seed=777):
    rng = np.random.default_rng(seed)
    d = a.astype(float) - b.astype(float)
    strata = np.asarray(strata)
    draws = np.zeros(n_boot)
    for s in sorted(set(strata.tolist())):
        g = np.flatnonzero(strata == s)
        draws += d[g][rng.integers(0, g.size, (n_boot, g.size))].sum(1)
    draws /= d.size
    return float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))


def analyse(by, with_boot=True):
    res = {}
    res["P1"] = mcnemar(det(sel(by["EEG|U1"], "STG", "uniform")), det(sel(by["MEG|U1"], "STG", "uniform")))
    res["P2"] = mcnemar(det(sel(by["MEG|M1"], "STG", "pure_pattern")), det(sel(by["EEG|M1"], "STG", "pure_pattern")))
    A, B = by["EEG|U1"], by["MEG|U1"]
    assert [(x["cell_idx"], x["r"]) for x in A] == [(x["cell_idx"], x["r"]) for x in B]
    both = [(a, b) for a, b in zip(A, B) if a["eu20"]["detected"] and b["eu20"]["detected"]]
    fin = [(a, b) for a, b in both if np.isfinite(a["spread_mm"]) and np.isfinite(b["spread_mm"])]
    res["P3"] = {"n_both_detect_20mm": len(both), "n_nonfinite_dropped": len(both) - len(fin),
                 **wilcoxon_greater([a["spread_mm"] for a, _ in fin], [b["spread_mm"] for _, b in fin])}
    J, M, E = det(by["JOINT|M1"]), det(by["MEG|M1"]), det(by["EEG|M1"])
    res["P4"] = mcnemar(J, M)
    if with_boot:
        pt, lo, hi = boot_frozen_order(J, E, [x["cell_idx"] for x in by["JOINT|M1"]], 10000, SEED)
        lo2, hi2 = boot_other_order(J, E, [x["cell_idx"] for x in by["JOINT|M1"]], 10000)
        res["P4"]["joint_minus_eeg"] = {"point": pt, "ci95": [lo, hi], "seed": SEED, "lower_bound_ok": lo > -0.05,
                                        "ci95_other_draw_order": [lo2, hi2]}
    a5, b5 = mcnemar(J, det(by["MEG2|M1"])), mcnemar(J, det(by["EEG2|M1"]))
    res["P5"] = {"vs_MEG2": a5, "vs_EEG2": b5, "p_one_sided": max(a5["p_one_sided"], b5["p_one_sided"])}
    adj = holm({k: res[k]["p_one_sided"] for k in ("P1", "P2", "P3", "P4", "P5")})
    for k in adj:
        res[k]["p_holm"] = adj[k]
        ok = adj[k] < 0.05 and (k != "P4" or not with_boot or res["P4"]["joint_minus_eeg"]["lower_bound_ok"])
        res[k]["verdict"] = "Supported" if ok else "Not supported"
    # EEG default
    cc, pe = {}, {}
    for m in ("M1", "M2d"):
        cl = [x for x in by[f"EEG|{m}"] if x["eu10"]["clean"]]
        cc[m] = len(cl)
        pe[m] = float(np.median([x["peak_error_eu10"] for x in cl])) if cl else None
    choice = ("M1" if cc["M1"] > cc["M2d"] else "M2d") if cc["M1"] != cc["M2d"] else (
        "tie" if pe["M1"] == pe["M2d"] else ("M1" if pe["M1"] < pe["M2d"] else "M2d"))
    res["eeg_default"] = {"clean_counts": cc, "median_peak_error_mm": pe, "choice": choice}
    # m7
    far_e = [a["global_peak_d_eu"] > 20.0 for a, _ in fin]
    far_m = [b["global_peak_d_eu"] > 20.0 for _, b in fin]
    res["m7"] = {"n_pairs": len(fin), "EEG": int(sum(far_e)), "MEG": int(sum(far_m)),
                 "either": int(sum(x or y for x, y in zip(far_e, far_m))), "both": int(sum(x and y for x, y in zip(far_e, far_m)))}
    # per head
    ph = {}
    for i, h in enumerate(HEADS):
        def dh(key, site=None, code=None):
            return np.array([x["per_head"][i]["eu10_detected"] for x in sel(by[key], site, code)], bool)
        o = {"P1": mcnemar(dh("EEG|U1", "STG", "uniform"), dh("MEG|U1", "STG", "uniform")),
             "P2": mcnemar(dh("MEG|M1", "STG", "pure_pattern"), dh("EEG|M1", "STG", "pure_pattern"))}
        dd = [a["per_head"][i]["spread_mm"] - b["per_head"][i]["spread_mm"] for a, b in zip(A, B)
              if a["per_head"][i]["eu20_detected"] and b["per_head"][i]["eu20_detected"]]
        dd = [x for x in dd if np.isfinite(x)]
        o["P3"] = {"n_pairs": len(dd), "median_spread_diff_EEG_minus_MEG_mm": float(np.median(dd)) if dd else None}
        o["P4"] = mcnemar(dh("JOINT|M1"), dh("MEG|M1"))
        o["P4"]["rate_JOINT_minus_EEG"] = float(dh("JOINT|M1").mean() - dh("EEG|M1").mean())
        o["P5"] = {"vs_MEG2": mcnemar(dh("JOINT|M1"), dh("MEG2|M1")), "vs_EEG2": mcnemar(dh("JOINT|M1"), dh("EEG2|M1"))}
        ph[h] = o
    res["per_head"] = ph
    # Fig 3b: eu10 true-detection rate per cell x readout, M1 and U1; Fig 3c: four outcomes
    f3b = {}
    for meth in ("M1", "U1"):
        for ro in READOUTS:
            for x in by[f"{ro}|{meth}"]:
                c = f3b.setdefault(meth, {}).setdefault(x["cell_key"], {}).setdefault(ro, {"n": 0, "n_detected": 0})
                c["n"] += 1
                c["n_detected"] += int(x["eu10"]["detected"])
    for meth in f3b:
        for cell in f3b[meth]:
            for ro in f3b[meth][cell]:
                c = f3b[meth][cell][ro]
                c["rate"] = c["n_detected"] / c["n"]
    f3c = {}

    def four(recs):
        o = {"only_true": 0, "true_plus_false": 0, "only_false": 0, "none": 0}
        for x in recs:
            o[x["eu10"]["outcome"]] += 1
        return o
    for key in ("EEG|U1", "MEG|U1"):
        f3c.setdefault("P1_STG_uniform", {})[key] = {cell: four([x for x in by[key] if x["cell_key"] == cell])
                                                     for cell in sorted({x["cell_key"] for x in sel(by[key], "STG", "uniform")})}
    for key in ("MEG|M1", "EEG|M1"):
        f3c.setdefault("P2_STG_pure_pattern", {})[key] = {cell: four([x for x in by[key] if x["cell_key"] == cell])
                                                          for cell in sorted({x["cell_key"] for x in sel(by[key], "STG", "pure_pattern")})}
    for key in ("JOINT|M1", "MEG|M1", "EEG|M1", "MEG2|M1", "EEG2|M1"):
        f3c.setdefault("P4_P5_all_cells", {})[key] = {"all": four(by[key]), **{s: four(sel(by[key], s)) for s in SITES}}
    res["fig3b"], res["fig3c"] = f3b, f3c
    # criteria pooled (strongest-peak 10 mm only in my records)
    res["pooled_counts"] = {k: {c: int(det(v, c).sum()) for c in ("eu10", "eu20", "geo10", "truth")} | {"n": len(v)} for k, v in by.items()}
    if "strongest10" in by["EEG|M1"][0]:
        for k, v in by.items():
            res["pooled_counts"][k]["strongest10"] = int(sum(x["strongest10"] for x in v))
    return res


t0 = datetime.now(timezone.utc).isoformat(timespec="seconds")
mine_by = load(sys.argv[1])
ex_by = load(sys.argv[2])
# record-level identity of the fields the statistics use
fields_cmp = {"n_records": 0, "n_diff": 0, "examples": []}
for k in ex_by:
    for a, b in zip(mine_by[k], ex_by[k]):
        fields_cmp["n_records"] += 1
        diff = []
        for c in ("eu10", "eu20", "geo10", "truth"):
            for f in ("outcome", "detected", "clean"):
                if a[c][f] != b[c][f]:
                    diff.append(f"{c}.{f}")
        for f in ("peak_error_eu10", "spread_mm", "global_peak_d_eu"):
            x, y = a[f], b[f]
            if not ((x is None and y is None) or (x is not None and y is not None and ((np.isnan(x) and np.isnan(y)) or abs(x - y) <= 1e-3))):
                diff.append(f)
        for i in range(4) if a["per_head"] else []:
            for f in ("eu10_detected", "eu10_clean", "eu10_outcome", "eu20_detected"):
                if a["per_head"][i][f] != b["per_head"][i][f]:
                    diff.append(f"head{i}.{f}")
            x, y = a["per_head"][i]["spread_mm"], b["per_head"][i]["spread_mm"]
            if not ((np.isnan(x) and np.isnan(y)) or abs(x - y) <= 1e-3):
                diff.append(f"head{i}.spread_mm")
        if (a["cell_idx"], a["r"]) != (b["cell_idx"], b["r"]):
            diff.append("order")
        if diff:
            fields_cmp["n_diff"] += 1
            if len(fields_cmp["examples"]) < 20:
                fields_cmp["examples"].append({"key": k, "cell": b["cell_key"], "r": b["r"], "fields": diff})
res_mine = analyse(mine_by)
res_exec = analyse(ex_by)

# P3 mechanism: group map = mean of the 4 heads' morphed subject maps; compare EEG and MEG on inter-head peak dispersion,
# group vs per-head spread, and the per-head spread difference restricted to the group P3 pairs (same pair set as the group test)
mech_in = json.loads(Path(sys.argv[3]).read_text())["p3_mechanism"]
E_ = {(x["cell"], x["r"]): x for x in mech_in["EEG|U1"]}
M_ = {(x["cell"], x["r"]): x for x in mech_in["MEG|U1"]}
A, B = mine_by["EEG|U1"], mine_by["MEG|U1"]
p3_ids = [(a["cell_key"], a["r"]) for a, b in zip(A, B) if a["eu20"]["detected"] and b["eu20"]["detected"]
          and np.isfinite(a["spread_mm"]) and np.isfinite(b["spread_mm"])]


def summ(ids):
    e = [E_[i] for i in ids]
    m = [M_[i] for i in ids]
    disp_e = np.array([x["mean_pairwise_peak_dist_mm"] for x in e])
    disp_m = np.array([x["mean_pairwise_peak_dist_mm"] for x in m])
    gs_e = np.array([x["group_spread_mm"] for x in e])
    gs_m = np.array([x["group_spread_mm"] for x in m])
    hs_e = np.array([x["per_head_spread_mm"] for x in e], float)
    hs_m = np.array([x["per_head_spread_mm"] for x in m], float)
    pk_e = np.array([x["per_head_peak_d_eu_own_patch"] for x in e], float)
    pk_m = np.array([x["per_head_peak_d_eu_own_patch"] for x in m], float)
    o = {"n": len(ids),
         "median_interhead_peak_dist_mm": {"EEG": float(np.median(disp_e)), "MEG": float(np.median(disp_m))},
         "share_EEG_dispersion_gt_MEG": float(np.mean(disp_e > disp_m)),
         "median_group_spread_mm": {"EEG": float(np.nanmedian(gs_e)), "MEG": float(np.nanmedian(gs_m))},
         "median_group_spread_diff_EEG_minus_MEG_mm": float(np.nanmedian(gs_e - gs_m)),
         "median_per_head_spread_mm": {"EEG": [float(v) for v in np.nanmedian(hs_e, 0)], "MEG": [float(v) for v in np.nanmedian(hs_m, 0)]},
         "median_per_head_spread_diff_EEG_minus_MEG_mm": [float(v) for v in np.nanmedian(hs_e - hs_m, 0)],
         "median_group_minus_mean_head_spread_mm": {"EEG": float(np.nanmedian(gs_e - np.nanmean(hs_e, 1))),
                                                    "MEG": float(np.nanmedian(gs_m - np.nanmean(hs_m, 1)))},
         "median_per_head_peak_d_eu_own_patch_mm": {"EEG": [float(v) for v in np.median(pk_e, 0)], "MEG": [float(v) for v in np.median(pk_m, 0)]}}
    de, dm = disp_e - disp_m, gs_e - gs_m
    ok = np.isfinite(de) & np.isfinite(dm)
    rk = lambda v: np.argsort(np.argsort(v)).astype(float)
    o["spearman_dispersion_diff_vs_group_spread_diff"] = float(np.corrcoef(rk(de[ok]), rk(dm[ok]))[0, 1])
    return o


all_ids = sorted(set(E_) & set(M_))
mech = {"definition": "group map = mean over the 4 heads' subject maps morphed to fsaverage ico4 (run_q2.py:234); "
                      "inter-head dispersion = mean pairwise Euclidean distance between the 4 per-head global peaks (fsaverage white)",
        "all_realisations": summ(all_ids), "group_P3_pairs": summ(p3_ids)}
out_p3 = mech
out = {"what": "P1-P5, Holm, P4 bootstrap, P5 IUT, EEG default, m7, per-head, Fig 3b/3c from my own records (and the executor's for cross-check)",
       "record_identity": fields_cmp, "n_keys": len(mine_by), "n_per_key": {k: len(v) for k, v in mine_by.items()},
       "from_my_records": res_mine, "from_exec_outcomes": res_exec, "p3_mechanism": out_p3,
       "provenance": {"script": __file__, "script_md5": md5(__file__), "start_utc": t0,
                      "end_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                      "inputs_md5": {a: md5(a) for a in sys.argv[1:4]}, "numpy": np.__version__}}
json.dump(out, open(sys.argv[4], "w"), indent=1)
for k in ("P1", "P2", "P3", "P4", "P5"):
    print(k, res_mine[k]["p_one_sided"], res_mine[k]["p_holm"], res_mine[k]["verdict"])
print("P4 boot", res_mine["P4"].get("joint_minus_eeg"))
print("EEG default", res_mine["eeg_default"], "m7", res_mine["m7"], "record diffs", fields_cmp["n_diff"], "/", fields_cmp["n_records"])
