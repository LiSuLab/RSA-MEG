"""Unit tests for code_a1/q2_addendum1_eval.py (addendum 1: m1 EEG-default eligibility, m7 P3 peak companion) with known answers.

  cd $Q2 && PYTHONDONTWRITEBYTECODE=1 nice -n 10 $PY -B code_a1/test_addendum1.py   -> addendum1/unit_tests.json (exit 1 on failure)

Synthetic outcome records: (a) hand-built cases with exact expected answers; (b) the five synthetic scenarios of the CHK-SIM
differential test (seeds 1-5 and the same effect sets), here with global_peak_d_eu added and with the expected answers computed
by an independent loop keyed by (cell_idx, r); (c) a cross-check of the P3 pair set against the frozen evaluate_q2.predictions;
(d) an end-to-end run of the command line in test mode on files; (e) the production preconditions (addendum md5 record and
pinned wrapper md5). Writes only under $Q2/addendum1/.
"""
import os
import sys

sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import gzip
import json
import shutil
import traceback
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import q2_addendum1_eval as A          # noqa: E402
Q, E = A.Q, A.E

OUT = Q.Q2 / "addendum1"
TMP = OUT / "unit_tests_tmp"
RESULTS = []


def check(name, cond, detail=""):
    RESULTS.append({"test": name, "pass": bool(cond), "detail": str(detail)[:600]})
    if not cond:
        print("FAIL", name, detail)


def raises_exit(f, *a):
    try:
        f(*a)
    except SystemExit as e:
        return str(e)
    return None


def thr_record(round_, unc=(), failed_r1=()):
    """Minimal thresholds.json for the gate-status logic: round-1 record, or a round-2 record where failed_r1 were recalibrated
    and unc stayed uncontrolled."""
    fv = {k: {"round": 1, "n_exceed": 25, "fwer": 0.05, "gate_ci": [0.02, 0.09], "gate_pass": True} for k in Q.GATE_KEYS}
    if round_ == 1:
        for k in failed_r1:
            fv[k].update(n_exceed=60, fwer=0.12, gate_ci=[0.08, 0.17], gate_pass=False)
        return {"round": 1, "gate_keys": Q.GATE_KEYS, "fwer_validation": fv, "gate_failed": list(failed_r1),
                "gate_pass": not failed_r1, "fwer_not_controlled": []}
    for k in failed_r1:
        ok = k not in unc
        fv[k] = {"round": 2, "n_exceed": 25 if ok else 60, "fwer": 0.05 if ok else 0.12,
                 "gate_ci": [0.02, 0.09] if ok else [0.08, 0.17], "gate_pass": ok}
    return {"round": 2, "gate_keys": Q.GATE_KEYS, "fwer_validation": fv, "round2_keys": list(failed_r1),
            "gate_failed": sorted(unc), "gate_pass": not unc, "fwer_not_controlled": sorted(unc)}


def rec(cl, r, key, det10=False, clean=False, det20=False, pe=None, spread=10.0, gpd=0.0):
    return {"cell_key": cl["cell_key"], "cell_idx": cl["cell_idx"], "site": cl["site"], "code": cl["code"], "amp": cl["amp"],
            "r": r, "key": key, "eu10": {"detected": det10, "clean": clean}, "eu20": {"detected": det20},
            "peak_error_eu10": pe, "spread_mm": spread, "global_peak_d_eu": gpd}


# ---------------------------------------------------------------------------------------------- (a) hand-built, exact answers
def by_counts(n_m1, n_m2d, pe_m1=3.0, pe_m2d=3.0):
    cells = Q.cells()
    out = []
    for i in range(12):
        cl = cells[i]
        out.append(rec(cl, 0, "EEG|M1", det10=i < n_m1, clean=i < n_m1, pe=pe_m1 if i < n_m1 else None))
        out.append(rec(cl, 0, "EEG|M2d", det10=i < n_m2d, clean=i < n_m2d, pe=pe_m2d if i < n_m2d else None))
    return E._table(out)


def t_m1_exact():
    by = by_counts(5, 3)
    r = A.eeg_default_a1(by, thr_record(1))
    check("m1: both pass round 1 -> frozen rule (M1, clean_count)", r["choice"] == "M1" and r["decided_by"] == "clean_count"
          and r["n_eligible"] == 2 and r["frozen_rule_output"]["clean_counts"] == {"M1": 5, "M2d": 3}, r)
    r = A.eeg_default_a1(by, thr_record(2, unc={"EEG|M1"}, failed_r1={"EEG|M1"}))
    check("m1: EEG|M1 uncontrolled after round 2 -> M2d although M1 has more clean detections",
          r["choice"] == "M2d" and r["decided_by"] == "only_eligible_variant" and r["frozen_rule_output"]["choice"] == "M1"
          and r["gate"]["M1"]["final_round"] == 2 and not r["gate"]["M1"]["eligible"], r)
    by2 = by_counts(2, 6)
    r = A.eeg_default_a1(by2, thr_record(2, unc={"EEG|M2d"}, failed_r1={"EEG|M2d", "MEG|F"}))
    check("m1: EEG|M2d uncontrolled -> M1 although M2d has more clean detections",
          r["choice"] == "M1" and r["decided_by"] == "only_eligible_variant" and r["frozen_rule_output"]["choice"] == "M2d", r)
    r = A.eeg_default_a1(by, thr_record(2, unc={"EEG|M1", "EEG|M2d"}, failed_r1={"EEG|M1", "EEG|M2d"}))
    check("m1: neither eligible -> undetermined, no default named, toolbox needs an explicit choice",
          r["choice"] == "undetermined" and r["decided_by"] == "no_eligible_variant" and r["n_eligible"] == 0
          and not r["default_named"] and r["toolbox_v0_3_requires_explicit_eeg_variant"], r)
    r = A.eeg_default_a1(by, thr_record(2, unc=set(), failed_r1={"EEG|M1"}))
    check("m1: EEG|M1 fails round 1 but passes the restricted round 2 -> eligible, frozen rule applies",
          r["choice"] == "M1" and r["decided_by"] == "clean_count" and r["gate"]["M1"]["final_round"] == 2
          and r["gate"]["M1"]["eligible"] and r["gate"]["M1"]["gate_pass"], r)
    r = A.eeg_default_a1(by, thr_record(2, unc={"MEG|M1"}, failed_r1={"MEG|M1"}))
    check("m1: an uncontrolled non-EEG key does not affect eligibility", r["choice"] == "M1" and r["n_eligible"] == 2, r)
    r = A.eeg_default_a1(by_counts(4, 4, pe_m1=4.0, pe_m2d=2.0), thr_record(1))
    check("m1: equal clean counts -> frozen tie-break (smaller median peak error, M2d)",
          r["choice"] == "M2d" and r["decided_by"] == "peak_error_tiebreak", r)
    r = A.eeg_default_a1(by_counts(4, 4, pe_m1=2.5, pe_m2d=2.5), thr_record(1))
    check("m1: exact tie on both -> frozen 'tie' (unchanged)", r["choice"] == "tie" and r["decided_by"] == "unresolved"
          and not r["default_named"] and not r["toolbox_v0_3_requires_explicit_eeg_variant"], r)
    r = A.eeg_default_a1(by_counts(4, 4, pe_m1=2.5, pe_m2d=2.5), thr_record(2, unc={"EEG|M2d"}, failed_r1={"EEG|M2d"}))
    check("m1: exact tie but only M1 eligible -> M1", r["choice"] == "M1" and r["decided_by"] == "only_eligible_variant", r)
    msg = raises_exit(A.eeg_default_a1, by, thr_record(1, failed_r1={"EEG|M1"}))
    check("m1: round 1 with failing gate keys (round 2 pending) -> refuses", msg is not None and "round 2 pending" in msg, msg)


def t_m7_exact():
    cells = Q.cells()
    nan = float("nan")
    #            EEG det20, MEG det20, EEG spread, MEG spread, EEG gpd, MEG gpd
    rows = [(True, True, 12.0, 10.0, 25.0, 5.0),     # P3 pair: EEG far
            (True, True, 12.0, 10.0, 20.0, 20.0),    # P3 pair: exactly 20 mm -> not far (strict >)
            (True, True, 12.0, 10.0, 5.0, 31.0),     # P3 pair: MEG far
            (True, True, 12.0, 10.0, 22.0, 21.0),    # P3 pair: both far
            (True, True, 12.0, 10.0, 1.0, 0.0),      # P3 pair: none far
            (True, True, nan, 10.0, 40.0, 40.0),     # eu20 pair, EEG spread NaN -> dropped from the P3 test pairs
            (True, False, 12.0, 10.0, 50.0, 50.0),   # MEG not eu20-detected -> not a pair
            (False, True, 12.0, 10.0, 50.0, 50.0)]   # EEG not eu20-detected -> not a pair
    recs = []
    for i, (de, dm, se, sm, ge, gm) in enumerate(rows):
        cl = cells[i]
        recs.append(rec(cl, 0, "EEG|U1", det20=de, spread=se, gpd=ge))
        recs.append(rec(cl, 0, "MEG|U1", det20=dm, spread=sm, gpd=gm))
    recs.reverse()                                   # input order must not matter (_table sorts by (cell_idx, r))
    r = A.p3_peak_companion(E._table(recs))
    check("m7: exact counts (5 P3 pairs; EEG 2/5, MEG 2/5, either 3/5, both 1/5; 20.0 mm is not far)",
          r["n_pairs_p3_test"] == 5 and r["n_pairs_both_eu20"] == 6 and r["n_nonfinite_dropped"] == 1
          and r["EEG"] == {"n_far": 2, "fraction": 0.4} and r["MEG"] == {"n_far": 2, "fraction": 0.4}
          and r["either"] == {"n_far": 3, "fraction": 0.6} and r["both"] == {"n_far": 1, "fraction": 0.2}
          and r["threshold_mm"] == 20.0, r)
    recs0 = [rec(cells[0], 0, "EEG|U1", det20=False, gpd=30.0), rec(cells[0], 0, "MEG|U1", det20=True, gpd=30.0)]
    r = A.p3_peak_companion(E._table(recs0))
    check("m7: no P3 pairs -> n 0, fractions None", r["n_pairs_p3_test"] == 0 and r["EEG"]["fraction"] is None
          and r["both"]["n_far"] == 0, r)
    bad = [rec(cells[0], 0, "EEG|U1"), rec(cells[1], 0, "MEG|U1")]
    try:
        A.p3_peak_companion(E._table(bad))
        ok = False
    except AssertionError:
        ok = True
    check("m7: unpaired records are refused (frozen pairing check)", ok)


# ---------------------------------------------------------------------------------------------- (b) CHK-SIM's five scenarios
SCEN = [(1, {"JOINT|M1": 0.08, "MEG2|M1": 0.02}, set(), 50), (2, {"MEG|M1": 0.1}, set(), 50),
        (3, {"JOINT|M1": 0.15}, {"EEG2|M1"}, 50), (4, {}, set(), 24), (5, {"EEG|M2d": 0.0}, set(), 50)]
KEYS = ["MEG|U1", "EEG|U1", "MEG|M1", "EEG|M1", "JOINT|M1", "MEG2|M1", "EEG2|M1", "EEG|M2d", "MEG|F", "EEG|F"]


def synth(seed, R, eff):
    """CHK-SIM chk_tests_differential.synth structure (paired latent, detections, clean, eu20, peak error, spread with 2 % NaN),
    plus global_peak_d_eu: near the patch for detected maps, else uniform 0-60 mm."""
    rng = np.random.default_rng(seed)
    src = []
    for c in Q.cells():
        base = rng.uniform(0.1, 0.8)
        for r in range(R):
            z = rng.standard_normal()
            for k in KEYS:
                p = np.clip(base + eff.get(k, 0.0) + (0.15 if (k == "EEG|U1" and c["site"] == "STG" and c["code"] == "uniform") else 0),
                            0.01, 0.99)
                det = bool(rng.random() < 1 / (1 + np.exp(-(np.log(p / (1 - p)) + 1.5 * z))))
                det20 = det or bool(rng.random() < 0.3)
                fal = bool(rng.random() < 0.3)
                pe = float(rng.uniform(0, 10)) if det else None
                spread = float(rng.normal(20 + (3 if k.startswith("EEG") else 0), 5))
                if rng.random() < 0.02:
                    spread = float("nan")
                gpd = float(rng.uniform(0, 12) if (det and rng.random() < 0.8) else rng.uniform(0, 60))
                x = rec(c, r, k, det10=det, clean=det and not fal, det20=det20, pe=pe, spread=spread, gpd=gpd)
                x["eu10"]["outcome"] = "only_true" if det and not fal else ("true_plus_false" if det else "none")
                src.append(x)
    rng.shuffle(src)
    return src


def expected_m1(src, unc):
    """Independent implementation of the addendum rule (plain loops over the unsorted records)."""
    cc, pes = {"M1": 0, "M2d": 0}, {"M1": [], "M2d": []}
    for x in src:
        for m in ("M1", "M2d"):
            if x["key"] == f"EEG|{m}" and x["eu10"]["clean"]:
                cc[m] += 1
                pes[m].append(x["peak_error_eu10"])
    el = [m for m in ("M1", "M2d") if f"EEG|{m}" not in unc]
    if len(el) == 0:
        return "undetermined"
    if len(el) == 1:
        return el[0]
    if cc["M1"] != cc["M2d"]:
        return "M1" if cc["M1"] > cc["M2d"] else "M2d"
    a, b = (float(np.median(pes[m])) if pes[m] else None for m in ("M1", "M2d"))
    if a is None or b is None or a == b:
        return "tie"
    return "M1" if a < b else "M2d"


def expected_m7(src):
    d = {}
    for x in src:
        if x["key"] in ("EEG|U1", "MEG|U1"):
            d.setdefault((x["cell_idx"], x["r"]), {})[x["key"]] = x
    n = ne = nm = nei = nbo = nboth20 = 0
    for pair in d.values():
        e, m = pair["EEG|U1"], pair["MEG|U1"]
        if not (e["eu20"]["detected"] and m["eu20"]["detected"]):
            continue
        nboth20 += 1
        if not (np.isfinite(e["spread_mm"]) and np.isfinite(m["spread_mm"])):
            continue
        n += 1
        fe, fm = e["global_peak_d_eu"] > 20.0, m["global_peak_d_eu"] > 20.0
        ne += fe
        nm += fm
        nei += fe or fm
        nbo += fe and fm
    return n, nboth20, ne, nm, nei, nbo


def t_scenarios():
    gate_variants = [("round 1 all pass", thr_record(1), set()),
                     ("round 2, EEG|M1 uncontrolled", thr_record(2, {"EEG|M1"}, {"EEG|M1", "EEG2|M1"}), {"EEG|M1"}),
                     ("round 2, EEG|M2d uncontrolled", thr_record(2, {"EEG|M2d"}, {"EEG|M2d"}), {"EEG|M2d"}),
                     ("round 2, both uncontrolled", thr_record(2, {"EEG|M1", "EEG|M2d"}, {"EEG|M1", "EEG|M2d"}), {"EEG|M1", "EEG|M2d"}),
                     ("round 2, EEG|M1 recovered", thr_record(2, set(), {"EEG|M1"}), set())]
    for seed, eff, unc_s, R in SCEN:
        src = synth(seed, R, eff)
        by = E._table(src)
        for name, thr, unc in gate_variants:
            r = A.eeg_default_a1(by, thr)
            exp = expected_m1(src, unc)
            check(f"scenario {seed}: m1 {name} -> {exp}", r["choice"] == exp, (r["choice"], r["decided_by"], r["frozen_rule_output"]))
        m7 = A.p3_peak_companion(by)
        n, nb, ne, nm, nei, nbo = expected_m7(src)
        check(f"scenario {seed}: m7 counts match the independent loop",
              (m7["n_pairs_p3_test"], m7["n_pairs_both_eu20"], m7["EEG"]["n_far"], m7["MEG"]["n_far"], m7["either"]["n_far"],
               m7["both"]["n_far"]) == (n, nb, ne, nm, nei, nbo) and n > 0
              and abs(m7["EEG"]["fraction"] - ne / n) < 1e-15 and abs(m7["MEG"]["fraction"] - nm / n) < 1e-15,
              (m7, (n, nb, ne, nm, nei, nbo)))
        # (c) the P3 pair set equals the frozen P3 test's pair set
        p = E.predictions(by, unc_s, R)
        check(f"scenario {seed}: m7 pair set = frozen P3 pair set",
              m7["n_pairs_both_eu20"] == p["P3"]["n_both_detect_20mm"]
              and m7["n_pairs_p3_test"] == p["P3"]["n_both_detect_20mm"] - p["P3"]["n_nonfinite_dropped"]
              and m7["n_nonfinite_dropped"] == p["P3"]["n_nonfinite_dropped"], (m7["n_pairs_p3_test"], p["P3"]))


# ---------------------------------------------------------------------------------------------- (d) end to end, (e) preconditions
def t_end_to_end():
    d = TMP / "e2e"
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    src = synth(3, 26, {"JOINT|M1": 0.15})
    thr = thr_record(2, {"EEG|M1"}, {"EEG|M1"})
    (d / "thresholds.json").write_text(json.dumps(thr))
    with gzip.open(d / "outcomes.jsonl.gz", "wt") as fh:
        for x in src:
            fh.write(json.dumps(x) + "\n")
        fh.write(json.dumps({"key": "sensor", "cell_idx": 0, "r": 0}) + "\n")
    (d / "outcomes.provenance.json").write_text(json.dumps({"R_complete_rounds": 26, "n_cells": 36}))
    A.main(["--results", str(d)])
    out = json.loads((d / "addendum1_eval.json").read_text())
    n, nb, ne, nm, nei, nbo = expected_m7(src)
    check("end to end (test mode): output written with the expected m1 / m7 answers and provenance",
          out["m1_eeg_default"]["choice"] == expected_m1(src, {"EEG|M1"}) == "M2d" and out["test_mode"]
          and out["m7_p3_peak_companion"]["EEG"]["n_far"] == ne and out["m7_p3_peak_companion"]["n_pairs_p3_test"] == n
          and out["R_complete_rounds"] == 26 and out["provenance"]["script_md5"] == Q.md5_file(A.__file__)
          and len(out["provenance"]["inputs_md5"]) == 3, {k: out[k] for k in ("R_complete_rounds", "test_mode")})


def t_check_addendum():
    d = TMP / "pre"
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    w = Path(A.__file__)
    ad = d / "APPENDIX_test_addendum.json"
    check("precondition: missing addendum -> refuse", raises_exit(A.check_addendum, ad, w) is not None)

    def write(pin, md5_ok=True):
        ad.write_text(json.dumps({"code_a1": {"files": {w.name: {"md5": pin}}}}))
        m = Q.md5_file(ad) if md5_ok else "0" * 32
        ad.with_name(ad.name + ".md5").write_text(f"{m}  {ad.name}  2026-01-01T00:00:00+00:00\n")
    write(Q.md5_file(w))
    check("precondition: correct record and pin -> pass", A.check_addendum(ad, w) == Q.md5_file(ad))
    write(Q.md5_file(w), md5_ok=False)
    check("precondition: addendum md5 differs from its record -> refuse", "differs from its .md5" in (raises_exit(A.check_addendum, ad, w) or ""))
    write("f" * 32)
    check("precondition: wrapper md5 differs from the pinned md5 -> refuse", "pinned" in (raises_exit(A.check_addendum, ad, w) or ""))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for t in (t_m1_exact, t_m7_exact, t_scenarios, t_end_to_end, t_check_addendum):
        try:
            t()
        except BaseException:
            check(t.__name__ + " raised", False, traceback.format_exc())
    n_fail = sum(not r["pass"] for r in RESULTS)
    out = {"n_tests": len(RESULTS), "n_fail": n_fail, "results": RESULTS,
           "files_tested": {Path(A.__file__).name: Q.md5_file(A.__file__)},
           "provenance": Q.provenance(__file__, start=None)}
    Q.write_json(OUT / "unit_tests.json", out)
    print(f"{len(RESULTS) - n_fail}/{len(RESULTS)} pass")
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
