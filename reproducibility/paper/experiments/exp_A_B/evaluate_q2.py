"""Experiment A (DV-B13) evaluation: thresholds (+ restricted round 2), outcomes, chance rates, P1-P5, EEG default.

  evaluate_q2.py thresholds            round 1: calibration n0000-0499, validation n0500-0999; exit 3 if a gate key fails
  evaluate_q2.py thresholds2           restricted round 2 for the round-1 failing gate keys (n0000-0499 + n1000-1499 / n1500-1999)
  evaluate_q2.py outcomes              per realisation x source key (+ per head) and sensor detections -> results/outcomes.jsonl(.gz)
  evaluate_q2.py chance                chance rates per readout x method x site from the validation nulls
  evaluate_q2.py tests                 P1-P5 (Holm), EEG-default rule, per-head directions, descriptive summaries
  evaluate_q2.py all                   outcomes -> chance -> tests
  --root DIR / --results DIR           test mode on toy or smoke data (unit tests); default: the experiment folders
Definitions: q2stats.py and APPENDIX_DV-B13_B14.json.
"""
import re
import sys
import gzip
import json
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import q2common as Q
from q2common import (HEADS, READOUTS, SOURCE_METHODS, GATE_KEYS, OPERATOR_OF, SITES, PATCH_RADIUS, utcnow, write_json, log)
import q2stats as S

import numpy as np
import scipy.sparse as sp

NULL_RE = re.compile(r"^n(\d{4})\.npz$")
RUN_RE = re.compile(r"^r(\d{3})\.npz$")
N_BOOT = 10000
P4_MARGIN = -0.05
ALPHA = 0.05


class Paths:
    def __init__(self, root=None, results=None):
        self.null = Path(root) / "null" if root else Q.NULLDIR
        self.runs = Path(root) / "runs" if root else Q.RUNDIR
        self.results = Path(results) if results else Q.RESULTS
        self.results.mkdir(parents=True, exist_ok=True)


def _indexed(d, rx):
    out = {}
    for f in Path(d).glob("*.npz"):
        m = rx.match(f.name)
        if m:
            out[int(m.group(1))] = f
    return out


def source_keys():
    return [f"{ro}|{m}" for ro in READOUTS for m in SOURCE_METHODS] + list(Q.LATE_FUSION_KEYS)


def sensor_keys():
    return [f"sensor|{ro}|{s}" for ro in Q.SENSOR_READOUTS for s in Q.SENSOR_STATS]


def _v3eval():
    import evaluate as v3eval            # v3, read-only: clopper_pearson, apriori_fail_prob
    return v3eval


# ------------------------------------------------------------------------------------------------------------ thresholds
def thresholds(P, n_cal=Q.N_NULL_CAL, n_val=Q.N_NULL_VAL, test=False):
    t0 = utcnow()
    v3e = _v3eval()
    idx = _indexed(P.null, NULL_RE)
    want_c, want_v = list(range(n_cal)), list(range(n_cal, n_cal + n_val))
    miss = [i for i in want_c + want_v if i not in idx]
    if miss:
        raise SystemExit(f"{len(miss)} null files missing (first n{miss[0]:04d})")
    cal, val = [idx[i] for i in want_c], [idx[i] for i in want_v]
    keys_src = source_keys()
    keys_sen = sensor_keys()

    def load(files):
        mx = {k: [] for k in keys_src}
        sm = {k: [] for k in keys_src}
        se = {k: [] for k in keys_sen}
        for f in files:
            d = np.load(f)
            for k in keys_src:
                mx[k].append(float(d[f"max|{k}"][0]))
                sm[k].append(d[f"smax|{k}"].astype(float))
            for k in keys_sen:
                se[k].append(float(d[k][0]))
        return mx, sm, se
    mc, smc, sec = load(cal)
    mv, smv, sev = load(val)
    thr = {k: S.threshold(v) for k, v in mc.items()}
    thr_sensor = {k: S.threshold(v) for k, v in sec.items()}
    thr_head = {k: {h: S.threshold(np.array(smc[k])[:, i]) for i, h in enumerate(HEADS)} for k in keys_src}
    conf_gate = 1 - Q.GATE_ALPHA / len(GATE_KEYS)
    target = 1 - Q.THRESHOLD_QUANTILE
    out = {"round": 1, "n_calibration": len(cal), "n_validation": len(val), "calibration_files": [f.name for f in cal],
           "validation_files": [f.name for f in val], "quantile": Q.THRESHOLD_QUANTILE, "quantile_method": "numpy linear",
           "thresholds": thr, "thresholds_sensor": thr_sensor, "thresholds_per_head": thr_head, "gate_keys": GATE_KEYS,
           "gate_rule": f"pass if the Clopper-Pearson interval at confidence 1 - 0.05/{len(GATE_KEYS)} of the realised validation "
                        f"FWER contains 5 %", "gate_confidence": conf_gate, "fwer_validation": {}, "fwer_validation_sensor": {},
           "fwer_validation_per_head": {}, "test_mode": test}
    p1 = v3e.apriori_fail_prob(len(cal), len(val), conf_gate, target, 20000, f"q2mod_fwer_apriori_{len(cal)}_{len(val)}")
    out["apriori_fail_prob_per_calibrated_key"] = p1
    out["apriori_fail_prob_any_gate_key_if_independent"] = 1 - (1 - p1) ** len(GATE_KEYS)
    for k in keys_src:
        x = int(np.sum(np.array(mv[k]) > thr[k]))
        rec = {"round": 1, "n_exceed": x, "fwer": x / len(val), "ci95_clopper_pearson": list(v3e.clopper_pearson(x, len(val), 0.95)),
               "gated": k in GATE_KEYS}
        if k in GATE_KEYS:
            gci = v3e.clopper_pearson(x, len(val), conf_gate)
            rec["gate_ci"] = list(gci)
            rec["gate_pass"] = bool(gci[0] <= target <= gci[1])
        out["fwer_validation"][k] = rec
        out["fwer_validation_per_head"][k] = {h: int(np.sum(np.array(smv[k])[:, i] > thr_head[k][h])) / len(val)
                                              for i, h in enumerate(HEADS)}
    for k in keys_sen:
        x = int(np.sum(np.array(sev[k]) > thr_sensor[k]))
        out["fwer_validation_sensor"][k] = {"n_exceed": x, "fwer": x / len(val),
                                            "ci95_clopper_pearson": list(v3e.clopper_pearson(x, len(val), 0.95)), "gated": False}
    failed = [k for k in GATE_KEYS if not out["fwer_validation"][k]["gate_pass"]]
    out["gate_failed"] = failed
    out["gate_pass"] = not failed
    out["fwer_not_controlled"] = []
    out["provenance"] = Q.provenance(__file__, start=t0, inputs=cal[:1] + val[:1],
                                     extra={"note": "md5 of the first calibration / validation file; lists in calibration_files / validation_files"})
    write_json(P.results / "thresholds_round1.json", out)
    write_json(P.results / "thresholds.json", out)
    log(f"thresholds round 1: gate {'PASS' if not failed else 'FAIL ' + str(failed)}")
    return out


def thresholds_round2(P, n_cal=Q.N_NULL_CAL, n_val=Q.N_NULL_VAL, n_extra=Q.N_NULL_CAL_EXTRA, n_val2=Q.N_NULL_VAL_R2):
    """Restricted round 2 (v3 DV-B11a rule): only the round-1 failing gate keys are recalibrated on n0000-0499 +
    n1000-1499 and re-validated on n1500-1999; every other key keeps its round-1 threshold and record."""
    t0 = utcnow()
    v3e = _v3eval()
    r1 = json.loads((P.results / "thresholds_round1.json").read_text())
    keys2 = list(r1["gate_failed"])
    if not keys2:
        raise SystemExit("round 2 not needed")
    idx = _indexed(P.null, NULL_RE)
    want_c = list(range(n_cal)) + list(range(n_cal + n_val, n_cal + n_val + n_extra))
    want_v = list(range(n_cal + n_val + n_extra, n_cal + n_val + n_extra + n_val2))
    miss = [i for i in want_c + want_v if i not in idx]
    if miss:
        raise SystemExit(f"{len(miss)} null files missing for round 2 (first n{miss[0]:04d})")

    def mx(files):
        v = {k: [] for k in keys2}
        for f in files:
            d = np.load(f)
            for k in keys2:
                v[k].append(float(d[f"max|{k}"][0]))
        return v
    mc, mv = mx([idx[i] for i in want_c]), mx([idx[i] for i in want_v])
    conf_gate = 1 - Q.GATE_ALPHA / len(GATE_KEYS)
    target = 1 - Q.THRESHOLD_QUANTILE
    out = json.loads(json.dumps(r1))
    out.update({"round": 2, "round2_keys": keys2, "n_calibration_round2": len(want_c), "n_validation_round2": len(want_v),
                "thresholds_round1_for_round2_keys": {k: r1["thresholds"][k] for k in keys2}})
    out["apriori_fail_prob_per_calibrated_key_round2"] = v3e.apriori_fail_prob(len(want_c), len(want_v), conf_gate, target, 20000,
                                                                               f"q2mod_fwer_apriori_{len(want_c)}_{len(want_v)}")
    for k in keys2:
        t = S.threshold(mc[k])
        out["thresholds"][k] = t
        x = int(np.sum(np.array(mv[k]) > t))
        gci = v3e.clopper_pearson(x, len(want_v), conf_gate)
        out["fwer_validation"][k] = {"round": 2, "n_exceed": x, "fwer": x / len(want_v),
                                     "ci95_clopper_pearson": list(v3e.clopper_pearson(x, len(want_v), 0.95)), "gated": True,
                                     "gate_ci": list(gci), "gate_pass": bool(gci[0] <= target <= gci[1])}
    failed = [k for k in keys2 if not out["fwer_validation"][k]["gate_pass"]]
    out["gate_failed"] = failed
    out["fwer_not_controlled"] = failed
    out["gate_pass"] = not failed
    out["provenance"] = Q.provenance(__file__, start=t0, inputs=[P.results / "thresholds_round1.json"])
    write_json(P.results / "thresholds.json", out)
    log(f"thresholds round 2: not controlled {failed}")
    return out


# ------------------------------------------------------------------------------------------------------------ outcomes
def _fs():
    d = np.load(Q.V3_CACHE / "fsbase.npz")
    adj = sp.csr_matrix((d["adj_data"], d["adj_indices"], d["adj_indptr"]), shape=tuple(d["adj_shape"]))
    return adj, d["xyz"]


def _group(gpath=None):
    d = np.load(gpath or (Q.CACHE / "q2_group.npz"))
    return {k: d[k] for k in d.files}


def truth_for(G, key, pk):
    ro = key.split("|")[0]
    if ro == "LF":
        return G[f"truth_MEG_{pk}"] | G[f"truth_EEG_{pk}"]
    return G[f"truth_{OPERATOR_OF[ro]}_{pk}"]


def complete_rounds(P, cell_list):
    have = {cl["cell_key"]: set(_indexed(P.runs / cl["cell_key"], RUN_RE)) for cl in cell_list}
    k = 0
    while k < Q.R_MAX and all(k in have[c] for c in have):
        k += 1
    return k


def evaluate_file(f, cl, thr_all, G, adj, xyz, uncontrolled):
    d = np.load(f)
    pk = f"{cl['site']}_{PATCH_RADIUS}"
    th, thh, ths = thr_all["thresholds"], thr_all["thresholds_per_head"], thr_all["thresholds_sensor"]
    base = {"cell_key": cl["cell_key"], "cell_idx": cl["cell_idx"], "site": cl["site"], "code": cl["code"], "amp": cl["amp"],
            "r": int(RUN_RE.match(f.name).group(1)), "file": f.name}
    snr = d["meta|snr_db"]
    base["snr_db_median"] = {c: float(np.median(snr[:, i])) for i, c in enumerate(d["meta|snr_db_columns"].tolist())}
    recs = []
    for key in source_keys():
        g = d[f"g|{key}"].astype(np.float64)
        sig = g > th[key]
        cr = S.cluster_records(g, sig, adj, G[f"dist_eu_{pk}"], G[f"dist_geo_{pk}"], truth_for(G, key, pk))
        rec = dict(base, key=key, readout=key.split("|")[0], method=key.split("|")[1], threshold=th[key], gmax=float(g.max()),
                   any_significant=bool(sig.any()), n_significant=int(sig.sum()), clusters=cr,
                   fwer_not_controlled=key in uncontrolled)
        for c in S.CRITERIA:
            rec[c] = S.classify(cr, c)
        rec["peak_error_eu10"] = S.peak_error_true(cr, "eu10")
        sp_, n_reg, gpk = S.spread(g, adj, xyz)
        rec.update(spread_mm=sp_, spread_n_vertices=n_reg, global_peak=gpk, global_peak_d_eu=float(G[f"dist_eu_{pk}"][gpk]))
        heads = []
        if f"s|{key}" in d.files:
            X = d[f"s|{key}"].astype(np.float64)
            for i, h in enumerate(HEADS):
                gh = X[i]
                sh = gh > thh[key][h]
                crh = S.cluster_records(gh, sh, adj, G[f"dist_eu_{h}_{pk}"])
                c10, c20 = S.classify(crh, "eu10"), S.classify(crh, "eu20")
                sph, _, _ = S.spread(gh, adj, xyz)
                heads.append({"head": h, "eu10_detected": c10["detected"], "eu10_clean": c10["clean"], "eu10_outcome": c10["outcome"],
                              "eu20_detected": c20["detected"], "spread_mm": sph})
        elif key.startswith("LF|"):
            heads = None
        rec["per_head"] = heads
        recs.append(rec)
    sens = dict(base, key="sensor", detections={k: bool(float(d[k][0]) > ths[k]) for k in sensor_keys()},
                values={k: float(d[k][0]) for k in sensor_keys()})
    return recs, sens


def outcomes(P, gpath=None, cell_list=None):
    t0 = utcnow()
    cell_list = cell_list or Q.cells()
    thr_all = json.loads((P.results / "thresholds.json").read_text())
    unc = set(thr_all.get("fwer_not_controlled", []))
    G = _group(gpath)
    adj, xyz = _fs()
    R = complete_rounds(P, cell_list)
    n = 0
    tmp = P.results / ".tmp_outcomes.jsonl.gz"
    with gzip.open(tmp, "wt") as fh:
        for cl in cell_list:
            for r in range(R):
                f = P.runs / cl["cell_key"] / f"r{r:03d}.npz"
                recs, sens = evaluate_file(f, cl, thr_all, G, adj, xyz, unc)
                for rec in recs + [sens]:
                    fh.write(json.dumps(rec, default=Q._json_default) + "\n")
                    n += 1
    tmp.replace(P.results / "outcomes.jsonl.gz")
    write_json(P.results / "outcomes.provenance.json",
               Q.provenance(__file__, start=t0, inputs=[P.results / "thresholds.json", gpath or (Q.CACHE / "q2_group.npz")],
                            extra={"R_complete_rounds": R, "n_records": n, "n_cells": len(cell_list),
                                   "cells": [c["cell_key"] for c in cell_list]}))
    log(f"outcomes: R = {R} complete rounds, {n} records")
    return R


def load_outcomes(P):
    src, sen = [], []
    with gzip.open(P.results / "outcomes.jsonl.gz", "rt") as fh:
        for line in fh:
            rec = json.loads(line)
            (sen if rec["key"] == "sensor" else src).append(rec)
    return src, sen


# ------------------------------------------------------------------------------------------------------------ chance
def chance(P, gpath=None):
    """Chance rate per source key x site: share of validation nulls (n0500-0999) with >= 1 significant cluster whose peak lies
    within 10 mm (Euclidean) of the site's morphed patch union, under the key's final threshold."""
    t0 = utcnow()
    v3e = _v3eval()
    thr = json.loads((P.results / "thresholds.json").read_text())["thresholds"]
    G = _group(gpath)
    adj, _ = _fs()
    idx = _indexed(P.null, NULL_RE)
    val = [idx[i] for i in range(Q.N_NULL_CAL, Q.N_NULL_CAL + Q.N_NULL_VAL) if i in idx]
    hits = {k: {s: 0 for s in SITES} for k in source_keys()}
    for f in val:
        d = np.load(f)
        for k in source_keys():
            g = d[f"g|{k}"].astype(np.float64)
            sig = g > thr[k]
            if not sig.any():
                continue
            for s in SITES:
                cr = S.cluster_records(g, sig, adj, G[f"dist_eu_{s}_{PATCH_RADIUS}"])
                hits[k][s] += any(r["d_eu"] <= Q.TRUE_MM for r in cr)
    out = {"definition": "share of validation null realisations (n0500-n0999) with >= 1 significant cluster peak within 10 mm "
                         "(Euclidean, fsaverage white) of the site's morphed 15 mm patch union, under the key's final max-statistic threshold",
           "n_null": len(val), "rates": {k: {s: {"n": hits[k][s], "rate": hits[k][s] / max(len(val), 1),
                                                 "ci95_clopper_pearson": list(v3e.clopper_pearson(hits[k][s], len(val), 0.95))}
                                             for s in SITES} for k in source_keys()}}
    out["provenance"] = Q.provenance(__file__, start=t0, inputs=[P.results / "thresholds.json"])
    write_json(P.results / "chance_rates.json", out)
    return out


# ------------------------------------------------------------------------------------------------------------ tests
def _table(src):
    """(key) -> dict of arrays over realisations ordered by (cell_idx, r)."""
    by = {}
    for rec in src:
        by.setdefault(rec["key"], []).append(rec)
    for k in by:
        by[k].sort(key=lambda x: (x["cell_idx"], x["r"]))
    return by


def _sel(recs, site=None, code=None):
    return [x for x in recs if (site is None or x["site"] == site) and (code is None or x["code"] == code)]


def _det(recs, crit="eu10"):
    return np.array([x[crit]["detected"] for x in recs], bool)


def _check_paired(a, b):
    assert [(x["cell_idx"], x["r"]) for x in a] == [(x["cell_idx"], x["r"]) for x in b]


def predictions(by, unc, R, rng_seed_parts=("q2mod", "P4_bootstrap")):
    res = {}

    def mc(ka, kb, site=None, code=None):
        A, B = _sel(by[ka], site, code), _sel(by[kb], site, code)
        _check_paired(A, B)
        return S.mcnemar_one_sided(_det(A), _det(B))
    res["P1"] = {"cells": "STG-15 uniform, all amplitudes", "method": "U1", "test": "exact McNemar one-sided, EEG > MEG",
                 "keys": ["EEG|U1", "MEG|U1"], **mc("EEG|U1", "MEG|U1", "STG", "uniform")}
    res["P2"] = {"cells": "STG-15 pure_pattern, all amplitudes", "method": "M1", "test": "exact McNemar one-sided, MEG > EEG",
                 "keys": ["MEG|M1", "EEG|M1"], **mc("MEG|M1", "EEG|M1", "STG", "pure_pattern")}
    A, B = by["EEG|U1"], by["MEG|U1"]
    _check_paired(A, B)
    both = [(a["spread_mm"], b["spread_mm"]) for a, b in zip(A, B) if a["eu20"]["detected"] and b["eu20"]["detected"]]
    fin = [(x, y) for x, y in both if np.isfinite(x) and np.isfinite(y)]
    w = S.wilcoxon_greater([x for x, _ in fin], [y for _, y in fin])
    res["P3"] = {"cells": "all 36 cells; pairs where MEG and EEG U1 both detect within 20 mm (eu20)", "method": "U1 spread",
                 "test": "Wilcoxon signed-rank one-sided, spread EEG > MEG", "keys": ["EEG|U1", "MEG|U1"],
                 "n_both_detect_20mm": len(both), "n_nonfinite_dropped": len(both) - len(fin), **w}
    m4 = mc("JOINT|M1", "MEG|M1")
    J, E = by["JOINT|M1"], by["EEG|M1"]
    _check_paired(J, E)
    from simlib.common import rng_for
    rng, seed = rng_for(*rng_seed_parts)
    pt, lo, hi, _ = S.stratified_bootstrap_rate_diff(_det(J), _det(E), [x["cell_idx"] for x in J], N_BOOT, rng)
    res["P4"] = {"cells": "all 36 cells", "method": "M1", "test": "exact McNemar one-sided JOINT > MEG, and the lower bound of the two-sided 95 % "
                 "bootstrap interval (stratified by cell, percentile; = 2.5th percentile) of rate(JOINT) - rate(EEG) > -0.05",
                 "keys": ["JOINT|M1", "MEG|M1", "EEG|M1"], **m4,
                 "joint_minus_eeg": {"point": pt, "ci95": [lo, hi], "n_boot": N_BOOT, "seed": seed, "margin": P4_MARGIN,
                                     "lower_bound_ok": bool(lo > P4_MARGIN)}}
    a5, b5 = mc("JOINT|M1", "MEG2|M1"), mc("JOINT|M1", "EEG2|M1")
    res["P5"] = {"cells": "all 36 cells", "method": "M1", "test": "intersection-union: exact McNemar one-sided JOINT > MEG2 and "
                 "JOINT > EEG2; p = max of the two", "keys": ["JOINT|M1", "MEG2|M1", "EEG2|M1"],
                 "vs_MEG2": a5, "vs_EEG2": b5, "p_one_sided": max(a5["p_one_sided"], b5["p_one_sided"])}
    adj = S.holm({k: res[k]["p_one_sided"] for k in ("P1", "P2", "P3", "P4", "P5")})
    for k in adj:
        res[k]["p_holm"] = adj[k]
        sup = adj[k] < ALPHA and (k != "P4" or res["P4"]["joint_minus_eeg"]["lower_bound_ok"])
        label = "Supported" if sup else "Not supported"
        if any(kk in unc for kk in res[k]["keys"]):
            label = "EXCLUDED (FWER not controlled)"
        if R < Q.R_MIN:
            label = "INCOMPLETE"
        res[k]["verdict"] = label
    return res


def per_head(by):
    """Descriptive per-head directions: the same comparisons on each head's own subject map (per-head null thresholds,
    distances to the head's own morphed patch)."""
    out = {}
    for i, h in enumerate(HEADS):
        def dh(key, site=None, code=None, crit="eu10_detected"):
            return np.array([x["per_head"][i][crit] for x in _sel(by[key], site, code)], bool)
        o = {}
        m = S.mcnemar_one_sided(dh("EEG|U1", "STG", "uniform"), dh("MEG|U1", "STG", "uniform"))
        o["P1"] = {**m, "direction": "EEG>MEG" if m["n_a_only"] > m["n_b_only"] else ("EEG<MEG" if m["n_a_only"] < m["n_b_only"] else "tie")}
        m = S.mcnemar_one_sided(dh("MEG|M1", "STG", "pure_pattern"), dh("EEG|M1", "STG", "pure_pattern"))
        o["P2"] = {**m, "direction": "MEG>EEG" if m["n_a_only"] > m["n_b_only"] else ("MEG<EEG" if m["n_a_only"] < m["n_b_only"] else "tie")}
        A, B = by["EEG|U1"], by["MEG|U1"]
        dd = [a["per_head"][i]["spread_mm"] - b["per_head"][i]["spread_mm"] for a, b in zip(A, B)
              if a["per_head"][i]["eu20_detected"] and b["per_head"][i]["eu20_detected"]]
        dd = [x for x in dd if np.isfinite(x)]
        o["P3"] = {"n_pairs": len(dd), "median_spread_diff_EEG_minus_MEG_mm": float(np.median(dd)) if dd else None,
                   "direction": (None if not dd else ("EEG>MEG" if np.median(dd) > 0 else ("EEG<MEG" if np.median(dd) < 0 else "tie")))}
        m = S.mcnemar_one_sided(dh("JOINT|M1"), dh("MEG|M1"))
        de = float(dh("JOINT|M1").mean() - dh("EEG|M1").mean())
        o["P4"] = {**m, "direction_vs_MEG": "JOINT>MEG" if m["n_a_only"] > m["n_b_only"] else ("JOINT<MEG" if m["n_a_only"] < m["n_b_only"] else "tie"),
                   "rate_JOINT_minus_EEG": de}
        a5 = S.mcnemar_one_sided(dh("JOINT|M1"), dh("MEG2|M1"))
        b5 = S.mcnemar_one_sided(dh("JOINT|M1"), dh("EEG2|M1"))
        o["P5"] = {"vs_MEG2": a5, "vs_EEG2": b5,
                   "direction": "JOINT>both" if (a5["n_a_only"] > a5["n_b_only"] and b5["n_a_only"] > b5["n_b_only"]) else "not JOINT>both"}
        out[h] = o
    return out


def eeg_default(by):
    clean, pe = {}, {}
    for m in ("M1", "M2d"):
        recs = by[f"EEG|{m}"]
        cl = [x for x in recs if x["eu10"]["clean"]]
        clean[m] = len(cl)
        errs = [x["peak_error_eu10"] for x in cl]
        pe[m] = float(np.median(errs)) if errs else None
    choice, how = S.eeg_default_rule(clean, pe)
    return {"rule": "EEG readout, all cells pooled (three amplitudes): RSA variant (M1 or M2d) with more clean detections "
                    "(10 mm per-cluster: >= 1 cluster peak within 10 mm of the patch, none beyond 20 mm); tie -> smaller median "
                    "peak error (Euclidean distance of the true cluster peak closest to the patch, over the clean detections)",
            "clean_counts": clean, "median_peak_error_mm": pe, "n_realisations": len(by["EEG|M1"]), "choice": choice, "decided_by": how}


def describe(by, sen):
    """Descriptive tables: per key x cell counts under every criterion and four outcomes; per key pooled, by site / code / amp;
    secondary analyses (F / U1 / M1 per readout, site x readout, late fusion); sensor arm."""
    tab = {}
    for k, recs in by.items():
        cells_ = {}
        for x in recs:
            c = cells_.setdefault(x["cell_key"], {"n": 0, "site": x["site"], "code": x["code"], "amp": x["amp"],
                                                  **{cr: {"n_detected": 0, "n_clean": 0, "outcomes": {o: 0 for o in ("only_true", "true_plus_false", "only_false", "none")}}
                                                     for cr in S.CRITERIA}, "peak_error_eu10": [], "spread_mm": [], "snr_db": []})
            c["n"] += 1
            for cr in S.CRITERIA:
                c[cr]["n_detected"] += x[cr]["detected"]
                c[cr]["n_clean"] += x[cr]["clean"]
                c[cr]["outcomes"][x[cr]["outcome"]] += 1
            if x["peak_error_eu10"] is not None:
                c["peak_error_eu10"].append(x["peak_error_eu10"])
            if np.isfinite(x["spread_mm"]):
                c["spread_mm"].append(x["spread_mm"])
            ro = x["readout"]
            if ro in x["snr_db_median"]:
                c["snr_db"].append(x["snr_db_median"][ro])
        for c in cells_.values():
            c["peak_error_eu10_median"] = float(np.median(c["peak_error_eu10"])) if c["peak_error_eu10"] else None
            c["spread_mm_median"] = float(np.median(c["spread_mm"])) if c["spread_mm"] else None
            c["snr_db_median"] = float(np.median(c["snr_db"])) if c["snr_db"] else None
            del c["peak_error_eu10"], c["spread_mm"], c["snr_db"]
        pooled = {}
        for grp in ("all", "site", "code", "amp"):
            for x in recs:
                gk = "all" if grp == "all" else f"{grp}={x[grp]}"
                p = pooled.setdefault(gk, {"n": 0, **{cr: 0 for cr in S.CRITERIA}, "clean_eu10": 0})
                p["n"] += 1
                for cr in S.CRITERIA:
                    p[cr] += x[cr]["detected"]
                p["clean_eu10"] += x["eu10"]["clean"]
        tab[k] = {"per_cell": cells_, "pooled_detections": pooled}
    sens = {}
    for x in sen:
        for k, v in x["detections"].items():
            s = sens.setdefault(k, {})
            c = s.setdefault(x["cell_key"], {"n": 0, "n_detected": 0})
            c["n"] += 1
            c["n_detected"] += v
    return {"source": tab, "sensor": sens}


def tests(P):
    t0 = utcnow()
    src, sen = load_outcomes(P)
    thr_all = json.loads((P.results / "thresholds.json").read_text())
    unc = set(thr_all.get("fwer_not_controlled", []))
    by = _table(src)
    oprov = json.loads((P.results / "outcomes.provenance.json").read_text())
    R = int(oprov["R_complete_rounds"])
    out = {"R_complete_rounds": R, "R_min": Q.R_MIN, "n_realisations_per_key": len(by["MEG|U1"]),
           "n_cells": oprov["n_cells"], "cells": oprov["cells"], "cut_order": Q.CUT_ORDER,
           "fwer_not_controlled": sorted(unc), "family": "P1-P5, Holm, alpha 0.05 (one-sided p-values)",
           "verdict_rule": "Holm-adjusted one-sided p < 0.05 -> Supported (P4 additionally needs the lower bound of the two-sided 95 % "
                           "bootstrap interval of rate(JOINT) - rate(EEG) > -0.05); otherwise Not supported; a prediction whose key is FWER-not-controlled "
                           "-> EXCLUDED; fewer than 25 complete rounds -> INCOMPLETE",
           "predictions": predictions(by, unc, R), "eeg_default": eeg_default(by), "per_head_descriptive": per_head(by)}
    write_json(P.results / "predictions.json", dict(out, provenance=Q.provenance(__file__, start=t0, inputs=[P.results / "outcomes.jsonl.gz",
                                                                                                          P.results / "thresholds.json"])))
    desc = describe(by, sen)
    write_json(P.results / "summary.json", dict(desc, R_complete_rounds=R, provenance=Q.provenance(__file__, start=t0,
                                                                                                 inputs=[P.results / "outcomes.jsonl.gz"])))
    log("tests: " + ", ".join(f"{k} {v['verdict']} (p_holm {v['p_holm']:.3g})" for k, v in out["predictions"].items()))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["thresholds", "thresholds2", "outcomes", "chance", "tests", "all"])
    ap.add_argument("--root", default=None)
    ap.add_argument("--results", default=None)
    ap.add_argument("--group", default=None)
    ap.add_argument("--drop-sites", default="", help="cut-order step 2 (e.g. IFG): evaluate the remaining cells")
    ap.add_argument("--drop-amps", default="", help="cut-order step 3 (e.g. A1)")
    a = ap.parse_args()
    if a.root is None:
        Q.check_freeze()                  # production evaluation only with the frozen code and inputs
    P = Paths(a.root, a.results)
    cell_list = Q.cells_subset(Q.parse_drop(a.drop_sites), Q.parse_drop(a.drop_amps))
    if a.what == "thresholds":
        out = thresholds(P)
        sys.exit(0 if out["gate_pass"] else 3)
    if a.what == "thresholds2":
        thresholds_round2(P)
        return
    if a.what in ("outcomes", "all"):
        outcomes(P, a.group, cell_list)
    if a.what in ("chance", "all"):
        chance(P, a.group)
    if a.what in ("tests", "all"):
        tests(P)


if __name__ == "__main__":
    main()
