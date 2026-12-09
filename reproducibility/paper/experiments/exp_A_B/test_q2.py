"""Unit tests for Experiment A (DV-B13) code on toy data with known answers. Run on the Mac Studio:
    nice -n 10 $R/venv/bin/python -B code/test_q2.py      -> results/unit_tests.json (exit 1 on any failure)
Writes only under $V/sim/q2mod/unit_tests/.
"""
import sys
import json
import shutil
import traceback
from math import comb
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import q2common as Q
import q2stats as S
import q2gen
import evaluate_q2 as EV
from build_q2cache import fps_order, subset_transform

import numpy as np
import scipy.sparse as sp

TMP = Q.Q2 / "unit_tests"
RESULTS = []


def check(name, cond, detail=""):
    RESULTS.append({"test": name, "pass": bool(cond), "detail": str(detail)[:500]})
    if not cond:
        print("FAIL", name, detail)


def chain_adj(n):
    i = np.arange(n - 1)
    a = sp.coo_matrix((np.ones(n - 1), (i, i + 1)), shape=(n, n))
    return (a + a.T).tocsr()


# ---------------------------------------------------------------------------------------------- scoring
def t_classify():
    recs = [{"d_eu": 5.0, "d_geo": 30.0, "in_truth": True}, {"d_eu": 15.0, "d_geo": 15.0, "in_truth": True},
            {"d_eu": 25.0, "d_geo": 5.0, "in_truth": False}]
    c = S.classify(recs, "eu10")
    check("classify eu10 counts", (c["n_true"], c["n_neutral"], c["n_false"]) == (1, 1, 1), c)
    check("classify eu10 outcome", c["outcome"] == "true_plus_false" and c["detected"] and not c["clean"], c)
    c = S.classify(recs[:2], "eu10")
    check("classify neutral does not change outcome (only_true, clean)", c["outcome"] == "only_true" and c["clean"], c)
    c = S.classify(recs[1:2], "eu10")
    check("classify only neutral -> none", c["outcome"] == "none" and not c["detected"], c)
    c = S.classify(recs[2:], "eu10")
    check("classify only false", c["outcome"] == "only_false", c)
    c = S.classify(recs, "eu20")
    check("classify eu20", (c["n_true"], c["n_neutral"], c["n_false"]) == (2, 0, 1), c)
    c = S.classify(recs, "geo10")
    check("classify geo10 uses geodesic distance", (c["n_true"], c["n_neutral"], c["n_false"]) == (1, 1, 1) and c["outcome"] == "true_plus_false", c)
    c = S.classify(recs, "truth")
    check("classify truth region", (c["n_true"], c["n_false"]) == (2, 1), c)
    check("classify empty", S.classify([], "eu10")["outcome"] == "none")
    check("peak error of closest true cluster", S.peak_error_true(recs + [{"d_eu": 2.0, "d_geo": 0, "in_truth": True}]) == 2.0)
    check("peak error none", S.peak_error_true(recs[1:]) is None)


def t_clusters():
    adj = chain_adj(10)
    g = np.array([0, 3, 5, 2, 0, 0, 1, 4, 0, 0], float)
    sig = g > 1.5
    de = np.arange(10, dtype=float) * 3
    cr = S.cluster_records(g, sig, adj, de, de + 1, np.arange(10) < 5)
    check("cluster count", len(cr) == 2, cr)
    pk = sorted(r["peak"] for r in cr)
    check("cluster peaks", pk == [2, 7], cr)
    r2 = [r for r in cr if r["peak"] == 2][0]
    check("cluster record fields", r2["size"] == 3 and r2["d_eu"] == 6.0 and r2["d_geo"] == 7.0 and r2["in_truth"], r2)


def t_spread():
    adj = chain_adj(10)
    xyz = np.c_[np.arange(10, dtype=float), np.zeros(10), np.zeros(10)]
    g = np.array([0, 1, 2, 3, 10, 6, 4, 0, 0, 7], float)
    s, n, pk = S.spread(g, adj, xyz)
    check("spread known value", abs(s - np.sqrt(0.5)) < 1e-12 and n == 2 and pk == 4, (s, n, pk))
    s, n, pk = S.spread(-np.ones(10), adj, xyz)
    check("spread non-positive peak -> nan", np.isnan(s))


# ---------------------------------------------------------------------------------------------- tests
def t_mcnemar():
    a = np.array([1] * 7 + [0] * 2 + [1] * 5 + [0] * 6, bool)
    b = np.array([0] * 7 + [1] * 2 + [1] * 5 + [0] * 6, bool)
    m = S.mcnemar_one_sided(a, b)
    exp = (comb(9, 7) + comb(9, 8) + comb(9, 9)) / 2 ** 9
    check("mcnemar exact p", abs(m["p_one_sided"] - exp) < 1e-15 and m["n_a_only"] == 7 and m["n_b_only"] == 2, (m, exp))
    check("mcnemar counts", m["n_both"] == 5 and m["n_neither"] == 6 and m["n_pairs"] == 20, m)
    check("mcnemar no discordant -> 1", S.mcnemar_one_sided(a, a)["p_one_sided"] == 1.0)
    m2 = S.mcnemar_one_sided(b, a)
    exp2 = sum(comb(9, k) for k in range(2, 10)) / 2 ** 9
    check("mcnemar reversed direction", abs(m2["p_one_sided"] - exp2) < 1e-15, (m2, exp2))


def t_holm():
    adj = S.holm({"a": 0.01, "b": 0.04, "c": 0.03, "d": 0.005, "e": 0.5})
    exp = {"a": 0.04, "b": 0.09, "c": 0.09, "d": 0.025, "e": 0.5}
    check("holm adjusted", all(abs(adj[k] - exp[k]) < 1e-12 for k in exp), adj)
    adj = S.holm({"x": 0.4, "y": 0.6})
    check("holm capped at 1 and monotone", abs(adj["x"] - 0.8) < 1e-12 and abs(adj["y"] - 0.8) < 1e-12, adj)


def t_wilcoxon():
    w = S.wilcoxon_greater([2, 3, 4, 5, 6], [1, 1, 1, 1, 1])
    check("wilcoxon exact one-sided (all 5 positive)", abs(w["p_one_sided"] - 1 / 32) < 1e-12, w)
    w = S.wilcoxon_greater([1, 2, 3, 4, 5, 6], [1, 1, 1, 1, 1, 1])
    check("wilcoxon zero differences dropped and counted", w["n_zero"] == 1 and abs(w["p_one_sided"] - 1 / 32) < 1e-12, w)
    w = S.wilcoxon_greater([1, 1], [1, 1])
    check("wilcoxon all zero -> p 1", w["p_one_sided"] == 1.0)


def t_bootstrap():
    rng0 = np.random.default_rng(5)
    a = rng0.random(60) < 0.6
    b = rng0.random(60) < 0.4
    strata = np.repeat(np.arange(3), 20)
    pt, lo, hi, draws = S.stratified_bootstrap_rate_diff(a, b, strata, 500, np.random.default_rng(11))
    rng = np.random.default_rng(11)
    d = a.astype(float) - b.astype(float)
    ref = []
    for _ in range(500):
        tot = 0.0
        for s in range(3):
            gi = np.flatnonzero(strata == s)
            tot += d[gi[rng.integers(0, gi.size, gi.size)]].sum()
        ref.append(tot / 60)
    check("stratified bootstrap == explicit loop", np.allclose(draws, ref, rtol=0, atol=1e-15), (draws[:3], ref[:3]))
    check("bootstrap point estimate", abs(pt - d.mean()) < 1e-15)
    check("bootstrap percentile CI", abs(lo - np.percentile(ref, 2.5)) < 1e-15 and abs(hi - np.percentile(ref, 97.5)) < 1e-15)
    pt, lo, hi, _ = S.stratified_bootstrap_rate_diff(np.ones(30), np.zeros(30), np.repeat([0, 1], 15), 100, np.random.default_rng(0))
    check("bootstrap degenerate", pt == lo == hi == 1.0)


def t_threshold_and_rule():
    check("threshold numpy linear quantile", abs(S.threshold(np.arange(1, 101)) - 95.05) < 1e-12)
    check("eeg rule by count", S.eeg_default_rule({"M1": 10, "M2d": 8}, {"M1": 9.0, "M2d": 1.0}) == ("M1", "clean_count"))
    check("eeg rule tie-break", S.eeg_default_rule({"M1": 8, "M2d": 8}, {"M1": 9.0, "M2d": 1.0}) == ("M2d", "peak_error_tiebreak"))
    check("eeg rule double tie", S.eeg_default_rule({"M1": 8, "M2d": 8}, {"M1": 1.0, "M2d": 1.0})[0] == "tie")


# ---------------------------------------------------------------------------------------------- cache helpers
def t_fps_subset():
    pos = np.array([[0, 0, 1.0], [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0.1, 0, 0.99]])
    o = fps_order(pos, 0)
    check("fps first two", o[0] == 0 and o[1] in (1, 2, 3, 4), o)
    check("fps permutation", sorted(o) == list(range(6)), o)
    check("fps near-duplicate last", o[-1] == 5, o)
    rng = np.random.default_rng(3)
    Bp = rng.standard_normal((10, 8))
    sel = [0, 2, 3, 5, 7, 9]
    T, H, rk, lam = subset_transform(Bp, sel)
    C = Bp @ Bp.T
    I = T @ C[np.ix_(sel, sel)] @ T.T
    check("subset whitening identity", np.abs(I - np.eye(rk)).max() < 1e-10 and rk == 5, (rk, np.abs(I - np.eye(rk)).max()))
    check("subset re-reference kills constant", np.abs(T @ np.ones(len(sel))).max() < 1e-10)


# ---------------------------------------------------------------------------------------------- generator
def t_generator():
    from simlib import generator as gen
    rng0 = np.random.default_rng(1)
    BG = {"MEG": rng0.standard_normal((7, 900)).astype(np.float32), "EEG": rng0.standard_normal((5, 900)).astype(np.float32)}
    f, _ = gen.features()
    src = [{"patch": np.arange(10, 40), "code": "mixed", "Q": 3.0}]
    for order, first in ((q2gen.PROD_ORDER, "MEG"), (("EEG1", "MEG1", "MEG2", "EEG2"), "EEG")):
        z, zavg, meta, pa = q2gen.simulate_multi(BG, f, 4.0, 8, src, np.random.default_rng(42), noise_order=order)
        zv3, mv3, pav3 = gen.simulate_subject({"BGt": BG[first]}, f, 4.0, 8, src, np.random.default_rng(42))
        check(f"generator {first}-first readout bit-identical to v3 simulate_subject", np.array_equal(z[f"{first}1"], zv3))
        check(f"generator {first}-first snr equals v3", abs(meta[first]["snr_db"] - mv3["snr_db"]) < 1e-12)
        check(f"generator patch activity equals v3 ({first})", np.array_equal(pa[0], pav3[0]))
    z, zavg, meta, _ = q2gen.simulate_multi(BG, f, 4.0, 8, src, np.random.default_rng(42))
    for mod in ("MEG", "EEG"):
        ref = 0.5 * (z[f"{mod}1"].astype(float) + z[f"{mod}2"].astype(float))
        rel = np.abs(zavg[f"{mod}2"].astype(float) - ref).max() / np.abs(ref).max()
        check(f"x2 readout = average of the two readouts ({mod}; float32 rounding only)", rel < 2 * np.finfo(np.float32).eps, rel)
    check("readout noise draws differ", not np.array_equal(z["MEG1"], z["MEG2"]) and not np.array_equal(z["EEG1"], z["EEG2"]))
    z0, _, _, _ = q2gen.simulate_multi(BG, f, 0.0, 8, [], np.random.default_rng(7))
    d = 0.5 * (z0["MEG1"].astype(float) - z0["MEG2"].astype(float))
    check("null without background: readouts are pure N(0,1) noise", abs(z0["MEG1"].var() - 1) < 0.05 and abs(d.var() - 0.5) < 0.03, (z0["MEG1"].var(), d.var()))
    # shared source: signal-only data (no noise) equal in both readouts -> subtract and compare
    big = {"MEG": BG["MEG"] * 1e3, "EEG": BG["EEG"] * 1e3}
    z1, _, _, _ = q2gen.simulate_multi(big, f, 4.0, 8, src, np.random.default_rng(9))
    corr = np.corrcoef(z1["MEG1"].ravel(), z1["MEG2"].ravel())[0, 1]
    check("shared source + background across readouts (high-SNR correlation ~1)", corr > 0.999, corr)
    s1, s2 = q2_seed_pair()
    check("seed words unique per (kind, cell, r, head)", s1 != s2)


def q2_seed_pair():
    return Q.q2_seed("signal", 3, 7, "E1"), Q.q2_seed("signal", 3, 7, "E9")


def t_seed_uniqueness():
    seeds = set()
    for kind, nc, nr in (("null", 1, 2000), ("signal", 36, 50)):
        for ci in range(nc):
            for r in range(nr):
                for h in Q.HEADS:
                    seeds.add(tuple(Q.q2_seed(kind, ci, r, h)))
    n_exp = (2000 + 36 * 50) * 4
    check("all planned seed vectors distinct", len(seeds) == n_exp, (len(seeds), n_exp))
    states = set()
    for s in list(seeds)[:3000]:
        states.add(tuple(np.random.SeedSequence(list(s)).generate_state(4)))
    check("SeedSequence states distinct (3000 sampled)", len(states) == 3000)


# ---------------------------------------------------------------------------------------------- evaluator wiring
def _toy_by(det, spread=None):
    """Synthetic outcome records: det[key] = function(cell, r) -> bool."""
    recs = []
    for cl in Q.cells():
        for r in range(2):
            for key in EV.source_keys():
                d = det.get(key, lambda c, r: False)(cl, r)
                e = {"detected": d, "clean": d, "outcome": "only_true" if d else "none", "n_true": int(d), "n_false": 0, "n_neutral": 0}
                sp_ = spread(key, cl, r) if spread else 10.0
                recs.append({"key": key, "readout": key.split("|")[0], "cell_idx": cl["cell_idx"], "cell_key": cl["cell_key"],
                             "site": cl["site"], "code": cl["code"], "amp": cl["amp"], "r": r, "eu10": e, "eu20": e,
                             "geo10": e, "truth": e, "spread_mm": sp_, "peak_error_eu10": 3.0 if d else None,
                             "snr_db_median": {}, "per_head": [{"eu10_detected": d, "eu10_clean": d, "eu20_detected": d,
                                                                "spread_mm": sp_} for _ in Q.HEADS]})
    return EV._table(recs)


def t_predictions():
    stg_u = lambda c, r: c["site"] == "STG" and c["code"] == "uniform"
    det = {"EEG|U1": lambda c, r: stg_u(c, r) or c["site"] == "HG", "MEG|U1": lambda c, r: c["site"] == "HG",
           "MEG|M1": lambda c, r: c["site"] == "STG" and c["code"] == "pure_pattern" and r == 0,
           "EEG|M1": lambda c, r: False, "JOINT|M1": lambda c, r: True, "MEG2|M1": lambda c, r: c["code"] == "mixed",
           "EEG2|M1": lambda c, r: False, "EEG|M2d": lambda c, r: c["site"] == "IFG"}
    spread = lambda k, c, r: (20.0 + c["cell_idx"] + 0.1 * r if k.startswith("EEG") else 10.0)
    by = _toy_by(det, spread)
    res = EV.predictions(by, set(), 50)
    # P1: STG uniform cells (3 amps x 2 r = 6 pairs): EEG detects all, MEG none -> b = 6, c = 0, p = 1/64
    check("P1 wiring", res["P1"]["n_a_only"] == 6 and res["P1"]["n_b_only"] == 0 and abs(res["P1"]["p_one_sided"] - 1 / 64) < 1e-15, res["P1"])
    # P2: STG pure_pattern, MEG detects r == 0 only (3 pairs), EEG none -> p = 1/8
    check("P2 wiring", res["P2"]["n_a_only"] == 3 and abs(res["P2"]["p_one_sided"] - 1 / 8) < 1e-15, res["P2"])
    # P3: pairs where both U1 detect within 20 mm = HG cells (12 cells x 2 = 24); EEG spread > MEG in all -> exact p = 2^-24
    check("P3 wiring", res["P3"]["n_pairs"] == 24 and abs(res["P3"]["p_one_sided"] - 2.0 ** -24) < 1e-12, res["P3"])
    # P4: JOINT all 72, MEG 3 -> b = 69, c = 0; JOINT - EEG = 1 -> LB 1 > -0.05
    check("P4 wiring", res["P4"]["n_a_only"] == 69 and res["P4"]["joint_minus_eeg"]["ci95"][0] == 1.0, res["P4"])
    # P5: vs MEG2 (mixed cells: 9 x 2 = 18 detect) -> b = 54; vs EEG2 -> b = 72; p = max
    check("P5 wiring (IUT max)", res["P5"]["vs_MEG2"]["n_a_only"] == 54 and res["P5"]["vs_EEG2"]["n_a_only"] == 72 and
          res["P5"]["p_one_sided"] == max(res["P5"]["vs_MEG2"]["p_one_sided"], res["P5"]["vs_EEG2"]["p_one_sided"]), res["P5"])
    hol = S.holm({k: res[k]["p_one_sided"] for k in ("P1", "P2", "P3", "P4", "P5")})
    check("Holm applied", all(abs(res[k]["p_holm"] - hol[k]) < 1e-15 for k in hol))
    check("verdicts", res["P1"]["verdict"] == "Supported" and res["P2"]["verdict"] == "Not supported" and
          res["P4"]["verdict"] == "Supported", {k: (res[k]["p_holm"], res[k]["verdict"]) for k in res})
    res2 = EV.predictions(by, {"EEG|M1"}, 50)
    check("FWER-not-controlled key -> EXCLUDED", res2["P2"]["verdict"].startswith("EXCLUDED") and res2["P4"]["verdict"].startswith("EXCLUDED"))
    res3 = EV.predictions(by, set(), 24)
    check("R < 25 -> INCOMPLETE", all(res3[k]["verdict"] == "INCOMPLETE" for k in res3))
    ed = EV.eeg_default(by)
    check("EEG default wiring (M2d detects IFG, M1 none)", ed["choice"] == "M2d" and ed["clean_counts"] == {"M1": 0, "M2d": 24}, ed)
    ph = EV.per_head(by)
    check("per-head directions", ph["E1"]["P1"]["direction"] == "EEG>MEG" and ph["E9"]["P2"]["direction"] == "MEG>EEG", ph["E1"]["P1"])


def t_thresholds():
    """Toy null directory: known maxima; one gate key forced to fail; restricted round 2 recalibrates only that key."""
    root = TMP / "thr"
    if root.exists():
        shutil.rmtree(root)
    (root / "null").mkdir(parents=True)
    rng = np.random.default_rng(0)
    keys = EV.source_keys()
    # stratified toy maxima: each block of 500 nulls holds exactly one value per 1/500 bin (key-specific permutation), so
    # every calibration set gives a threshold near 0.95 and every validation set an exceedance rate near 5% (no chance
    # gate failures); EEG|F validation maxima are shifted to force a round-1 failure
    def strat(i, k):
        return (((i % 500) * 7919 + Q.stable_int(k)) % 500 + rng.random()) / 500.0
    for i in range(2000):
        arr = {}
        restricted = i >= 1000
        for k in keys:
            v = strat(i, k)
            if k == "EEG|F" and 500 <= i < 1000:
                v = v + 1.0                       # validation maxima all exceed -> gate fails in round 1
            if restricted and k != "EEG|F":
                continue
            arr[f"max|{k}"] = np.array([v], np.float32)
            if not restricted:
                arr[f"smax|{k}"] = rng.random(4).astype(np.float32)
        if not restricted:
            for k in EV.sensor_keys():
                arr[k] = np.array([rng.random()])
        np.savez(root / "null" / f"n{i:04d}.npz", **arr)
    P = EV.Paths(root, root / "results")
    out = EV.thresholds(P)
    mx = [float(np.load(root / "null" / f"n{i:04d}.npz")["max|MEG|U1"][0]) for i in range(500)]
    check("threshold = 95th pct of calibration maxima", abs(out["thresholds"]["MEG|U1"] - np.quantile(mx, 0.95)) < 1e-12)
    check("round-1 gate fails only for the forced key", out["gate_failed"] == ["EEG|F"], out["gate_failed"])
    check("gate confidence 1 - 0.05/20", abs(out["gate_confidence"] - (1 - 0.05 / 20)) < 1e-15)
    check("sensor thresholds present", set(out["thresholds_sensor"]) == set(EV.sensor_keys()))
    out2 = EV.thresholds_round2(P)
    cal = [float(np.load(root / "null" / f"n{i:04d}.npz")["max|EEG|F"][0]) for i in list(range(500)) + list(range(1000, 1500))]
    check("round 2 recalibrates on n0000-0499 + n1000-1499", abs(out2["thresholds"]["EEG|F"] - np.quantile(cal, 0.95)) < 1e-12)
    check("round 2 keeps other keys", out2["thresholds"]["MEG|U1"] == out["thresholds"]["MEG|U1"])
    check("round 2 passes for a now-calibrated key", out2["fwer_not_controlled"] == [] and out2["gate_pass"], out2["fwer_validation"]["EEG|F"])
    shutil.rmtree(root)


def t_evaluate_file():
    """Synthetic group / subject maps on the real fsaverage ico4 mesh and the real q2_group cache: a bump centred on a
    patch-union vertex (true, 0 mm) and a bump in the right hemisphere (false)."""
    G = EV._group()
    adj, xyz = EV._fs()
    pk = f"STG_{Q.PATCH_RADIUS}"
    v0 = int(G[f"patchfs_{pk}"][0])
    far = int(np.flatnonzero(np.asarray(G[f"dist_eu_{pk}"]) > 80)[-1])
    def bump(c, amp):
        # mesh bump: amp at c, 0.8 amp at its fsaverage neighbours (one connected cluster at threshold 0.5)
        out = np.zeros(xyz.shape[0])
        out[adj[c].indices] = 0.8 * amp
        out[c] = amp
        return out
    g = bump(v0, 1.0) + bump(far, 0.9)
    root = TMP / "ev"
    if root.exists():
        shutil.rmtree(root)
    cl = [c for c in Q.cells() if c["site"] == "STG"][0]
    (root / "runs" / cl["cell_key"]).mkdir(parents=True)
    arr = {}
    for k in EV.source_keys():
        arr[f"g|{k}"] = g.astype(np.float32)
        if not k.startswith("LF"):
            arr[f"s|{k}"] = np.stack([bump(int(np.argmin(G[f"dist_eu_{h}_{pk}"])), 1.0) for h in Q.HEADS]).astype(np.float32)
    for k in EV.sensor_keys():
        arr[k] = np.array([1.0])
    arr["meta|snr_db"] = np.zeros((4, 5))
    arr["meta|snr_db_columns"] = np.array(["MEG", "EEG", "JOINT", "MEG2", "EEG2"])
    f = root / "runs" / cl["cell_key"] / "r000.npz"
    np.savez(f, **arr)
    thr = {"thresholds": {k: 0.5 for k in EV.source_keys()},
           "thresholds_per_head": {k: {h: 0.5 for h in Q.HEADS} for k in EV.source_keys()},
           "thresholds_sensor": {k: 0.5 for k in EV.sensor_keys()}}
    recs, sens = EV.evaluate_file(f, cl, thr, G, adj, xyz, set())
    r = recs[0]
    check("evaluate_file: two clusters", len(r["clusters"]) == 2, r["clusters"])
    check("evaluate_file: true + false (eu10)", r["eu10"]["outcome"] == "true_plus_false" and r["eu10"]["detected"], r["eu10"])
    check("evaluate_file: peak error 0 at a patch vertex", r["peak_error_eu10"] == 0.0, r["peak_error_eu10"])
    check("evaluate_file: spread finite and small", np.isfinite(r["spread_mm"]) and r["spread_mm"] < 15, r["spread_mm"])
    check("evaluate_file: per-head detection", all(h["eu10_detected"] and h["eu10_clean"] for h in r["per_head"]), r["per_head"])
    check("evaluate_file: sensor detections", all(sens["detections"].values()))
    shutil.rmtree(root)


# ---------------------------------------------------------------------------------------------- Experiment B geometry
def t_expB_geometry():
    import expB
    rng = np.random.default_rng(7)
    # sphere fit recovers a known sphere
    v = rng.standard_normal((500, 3))
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    c0, r0 = np.array([0.01, -0.02, 0.04]), 0.085
    c, r = expB.fit_sphere(c0 + r0 * v)
    check("expB: sphere fit", np.allclose(c, c0, atol=1e-12) and abs(r - r0) < 1e-12, (c, r))
    # closest point on a triangle: equals the dense-sampling minimum to within the sampling resolution, never larger
    a, b, cc = np.array([0.0, 0, 0]), np.array([1.0, 0, 0]), np.array([0.2, 0.9, 0])
    n = 400
    i, j = np.meshgrid(np.arange(n + 1), np.arange(n + 1))
    m = (i + j) <= n
    bary = np.c_[i[m], j[m]] / n
    samp = a + bary[:, :1] * (b - a) + bary[:, 1:] * (cc - a)
    P = rng.uniform(-1, 2, (300, 3))
    q = expB.closest_point_on_triangles(P, np.tile(a, (300, 1)), np.tile(b, (300, 1)), np.tile(cc, (300, 1)))
    d_ex = np.linalg.norm(P - q, axis=1)
    d_s = np.min(np.linalg.norm(P[:, None] - samp[None], axis=2), axis=1)
    check("expB: closest point exact <= sampled and within 5e-3", np.all(d_ex <= d_s + 1e-12) and np.max(d_s - d_ex) < 5e-3,
          float(np.max(d_s - d_ex)))
    # point-mesh distance: a cube's two triangles per face; points inside -> distance to the nearest face
    V = np.array([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)], float)
    T = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4],
                  [1, 5, 7], [1, 7, 3]])
    Pin = rng.uniform(0.05, 0.95, (200, 3))
    d = expB.point_mesh_distance(Pin, V, T, chunk=7)
    check("expB: point-mesh distance inside a cube", np.allclose(d, np.minimum(Pin, 1 - Pin).min(1), atol=1e-12))
    # per-vertex PSF on a line of 50 sources with a known symmetric triangular PSF of half-width 3 sources
    xyz = np.c_[np.arange(50.0), np.zeros(50), np.zeros(50)]
    R = np.maximum(0, 1 - np.abs(np.arange(50)[:, None] - np.arange(50)[None, :]) / 4.0)
    R[:, 10] = np.roll(R[:, 10], 5)              # source 10: peak displaced by 5 sources
    pk, pe, sd, nhm = expB.per_vertex_psf(R, xyz, np.arange(50), chunk=9)
    w = np.array([0.5, 0.75, 1.0, 0.75, 0.5])
    sd_exp = np.sqrt(np.sum(w * np.array([4, 1, 0, 1, 4])) / w.sum())
    check("expB: per-vertex PSF peak error", pe[20] == 0 and pe[10] == 5.0 and pk[10] == 15, (pe[10], pk[10]))
    check("expB: per-vertex PSF half-max SD and size", abs(sd[20] - sd_exp) < 1e-12 and nhm[20] == 5, (sd[20], sd_exp, nhm[20]))


def t_gain_match():
    rng = np.random.default_rng(11)
    d = rng.standard_normal((6, 40)).astype(np.float32)
    pz = (2.5 * d + 0.3 * rng.standard_normal((6, 40))).astype(np.float32)
    s_ = Q.eeg_gain_match_scale(pz, d)
    matched = pz.astype(np.float64) * s_
    check("gain match: total power equals the default", abs(np.sum(matched ** 2) / np.sum(d.astype(np.float64) ** 2) - 1) < 1e-12, s_)
    pc = Q.gain_pattern_correlation(pz, d)
    pc2 = Q.gain_pattern_correlation(matched, d)
    col = [np.corrcoef(pz[:, j], d[:, j])[0, 1] for j in range(40)]
    check("gain pattern correlation: per-column Pearson, invariant to the scalar",
          abs(pc["column_corr_median"] - np.median(col)) < 1e-12 and abs(pc["column_corr_median"] - pc2["column_corr_median"]) < 1e-12
          and abs(pc["matrix_corr"] - pc2["matrix_corr"]) < 1e-12, pc)


def main():
    TMP.mkdir(parents=True, exist_ok=True)
    tests = [t_classify, t_clusters, t_spread, t_mcnemar, t_holm, t_wilcoxon, t_bootstrap, t_threshold_and_rule, t_fps_subset,
             t_generator, t_seed_uniqueness, t_predictions, t_thresholds, t_evaluate_file, t_expB_geometry, t_gain_match]
    for t in tests:
        try:
            t()
        except Exception:
            check(t.__name__ + " raised", False, traceback.format_exc())
    n_fail = sum(not r["pass"] for r in RESULTS)
    out = {"n_tests": len(RESULTS), "n_fail": n_fail, "results": RESULTS,
           "provenance": Q.provenance(__file__, start=None)}
    Q.write_json(Q.RESULTS / "unit_tests.json", out)
    print(f"{len(RESULTS) - n_fail}/{len(RESULTS)} pass")
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
