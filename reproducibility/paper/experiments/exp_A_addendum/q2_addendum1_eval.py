"""Addendum 1 to APPENDIX_DV-B13_B14 (DV-B13): evaluation wrapper for m1 (EEG-default eligibility) and m7 (P3 peak companion).

The launch (code/launch_q2.sh) never runs this file. It runs after `evaluate_q2.py all` and reads that evaluator's files
read-only; it imports the frozen code in $Q2/code read-only and changes none of it.
  inputs   results/thresholds.json (final gate record: round 1, or the restricted round 2 when it ran),
           results/outcomes.jsonl.gz, results/outcomes.provenance.json
  output   results/addendum1_eval.json

  cd $Q2 && PYTHONDONTWRITEBYTECODE=1 nice -n 10 $PY -B code_a1/q2_addendum1_eval.py
      production: refuses unless the base freeze check passes, the addendum md5 matches its .md5 record and this file's
      md5 equals the md5 pinned in the addendum
  ... q2_addendum1_eval.py --results DIR        test mode on synthetic files (unit tests; no freeze or addendum check)

Rules (APPENDIX_DV-B13_B14_addendum1.json):
  m1  an EEG RSA variant (M1, M2d) is eligible for the EEG default only if its EEG-readout key (EEG|M1, EEG|M2d) passes the
      error-rate gate as frozen (round 1, or the restricted round 2), i.e. it is not in fwer_not_controlled of the final
      thresholds.json. Both eligible -> the frozen rule (more clean eu10 detections; tie -> smaller median peak error;
      exact tie -> 'tie'). Exactly one eligible -> that variant. Neither -> 'undetermined'.
  m7  P3 companion (descriptive): over the P3 test pairs (EEG|U1 and MEG|U1 both eu20-detected, both spreads finite), the
      share of realisations whose spread centre (the map's global maximum) lies more than 20 mm (Euclidean, strict >)
      from the site's morphed patch union, from the recorded global_peak_d_eu; per readout, either, both.
"""
import os
import sys

sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import json
import argparse
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code"))
import q2common as Q          # noqa: E402  (frozen, read-only)
import evaluate_q2 as E       # noqa: E402  (frozen, read-only)

ADDENDUM = Q.Q2 / "APPENDIX_DV-B13_B14_addendum1.json"
VARIANTS = ("M1", "M2d")
P3_PEAK_FAR_MM = Q.FALSE_MM          # 20 mm
M1_RULE = ("a variant (M1, M2d) is eligible for the EEG default only if its EEG-readout key (EEG|M1, EEG|M2d) passes the "
           "error-rate gate as frozen (round 1, or the restricted round 2 when it ran), i.e. it is not in fwer_not_controlled of "
           "the final results/thresholds.json; both eligible -> the frozen rule (appendix rules_A.eeg_default: more clean eu10 "
           "detections; tie -> smaller median peak error; exact tie on both -> 'tie'; unchanged); exactly one eligible -> that "
           "variant is the default; neither eligible -> 'undetermined': the manuscript reports both variants' EEG results "
           "without naming a default, and toolbox v0.3 requires an explicit EEG variant choice")
M7_DEFINITION = ("P3 companion (descriptive, reported alongside P3): over the P3 test pairs (EEG|U1 and MEG|U1 both detect "
                 "within 20 mm (eu20), both spreads finite), the number and share of realisations whose spread centre (the "
                 "global maximum of the U1 group map, the vertex the P3 spread is centred on) lies more than 20 mm (Euclidean, "
                 "strict >) from the site's morphed 15 mm patch union (outcome field global_peak_d_eu); per readout (EEG, MEG), "
                 "either and both")


# ------------------------------------------------------------------------------------------------------------ m1
def gate_status(thr_all):
    """Final gate status as frozen. Round 1 with failing gate keys means the restricted round 2 is still pending."""
    rnd = int(thr_all["round"])
    if rnd == 1 and thr_all["gate_failed"]:
        raise SystemExit(f"thresholds.json is round 1 with failing gate keys {thr_all['gate_failed']}: "
                         "restricted round 2 pending, gate status not final")
    if rnd not in (1, 2):
        raise SystemExit(f"thresholds.json round {rnd} unknown")
    return rnd, set(thr_all.get("fwer_not_controlled", []))


def eeg_default_a1(by, thr_all):
    rnd, unc = gate_status(thr_all)
    keys = {m: f"EEG|{m}" for m in VARIANTS}
    assert all(k in Q.GATE_KEYS for k in keys.values())
    base = E.eeg_default(by)                       # frozen counts, peak errors and choice (rule and tie-break unchanged)
    elig = {m: keys[m] not in unc for m in VARIANTS}
    n_el = sum(elig.values())
    if n_el == 2:
        choice, how = base["choice"], base["decided_by"]
    elif n_el == 1:
        choice, how = next(m for m in VARIANTS if elig[m]), "only_eligible_variant"
    else:
        choice, how = "undetermined", "no_eligible_variant"
    gate = {}
    for m in VARIANTS:
        fv = thr_all["fwer_validation"][keys[m]]
        gate[m] = {"key": keys[m], "final_round": int(fv.get("round", 1)), "n_exceed": fv["n_exceed"], "fwer": fv["fwer"],
                   "gate_ci": fv.get("gate_ci"), "gate_pass": bool(fv["gate_pass"]), "eligible": elig[m]}
    return {"rule": M1_RULE, "thresholds_round": rnd, "gate": gate, "n_eligible": n_el,
            "frozen_rule_output": base, "choice": choice, "decided_by": how,
            "default_named": choice in VARIANTS,
            "toolbox_v0_3_requires_explicit_eeg_variant": choice == "undetermined"}


# ------------------------------------------------------------------------------------------------------------ m7
def p3_peak_companion(by):
    A, B = by["EEG|U1"], by["MEG|U1"]
    E._check_paired(A, B)
    both = [(a, b) for a, b in zip(A, B) if a["eu20"]["detected"] and b["eu20"]["detected"]]
    fin = [(a, b) for a, b in both if np.isfinite(a["spread_mm"]) and np.isfinite(b["spread_mm"])]
    n = len(fin)
    far_e = [float(a["global_peak_d_eu"]) > P3_PEAK_FAR_MM for a, _ in fin]
    far_m = [float(b["global_peak_d_eu"]) > P3_PEAK_FAR_MM for _, b in fin]

    def rate(flags):
        k = int(sum(flags))
        return {"n_far": k, "fraction": (k / n) if n else None}
    return {"definition": M7_DEFINITION, "threshold_mm": P3_PEAK_FAR_MM, "n_pairs_p3_test": n, "n_pairs_both_eu20": len(both),
            "n_nonfinite_dropped": len(both) - n,
            "EEG": rate(far_e), "MEG": rate(far_m),
            "either": rate([x or y for x, y in zip(far_e, far_m)]), "both": rate([x and y for x, y in zip(far_e, far_m)])}


# ------------------------------------------------------------------------------------------------------------ checks + main
def check_addendum(addendum=ADDENDUM, wrapper=Path(__file__)):
    """Production precondition: the addendum exists, matches its .md5 record, and pins this file's md5."""
    addendum, wrapper = Path(addendum), Path(wrapper)
    if not addendum.exists():
        raise SystemExit(f"{addendum.name} missing")
    rec = addendum.with_name(addendum.name + ".md5")
    if not rec.exists() or Q.md5_file(addendum) != rec.read_text().split()[0]:
        raise SystemExit("addendum md5 differs from its .md5 record")
    pinned = json.loads(addendum.read_text())["code_a1"]["files"][wrapper.name]["md5"]
    if Q.md5_file(wrapper) != pinned:
        raise SystemExit(f"{wrapper.name} md5 differs from the md5 pinned in the addendum")
    return Q.md5_file(addendum)


def run(results, production):
    t0 = Q.utcnow()
    results = Path(results)
    thr_all = json.loads((results / "thresholds.json").read_text())
    P = E.Paths(root=str(results), results=str(results))
    src, _ = E.load_outcomes(P)
    by = E._table(src)
    oprov = json.loads((results / "outcomes.provenance.json").read_text())
    out = {"addendum": "APPENDIX_DV-B13_B14_addendum1.json", "R_complete_rounds": int(oprov["R_complete_rounds"]),
           "n_realisations_per_key": len(by["EEG|U1"]),
           "m1_eeg_default": eeg_default_a1(by, thr_all), "m7_p3_peak_companion": p3_peak_companion(by), "test_mode": not production}
    inputs = [results / "thresholds.json", results / "outcomes.jsonl.gz", results / "outcomes.provenance.json"]
    extra = {}
    if production:
        inputs.append(ADDENDUM)
        extra["addendum1_md5"] = Q.md5_file(ADDENDUM)
    out["provenance"] = Q.provenance(__file__, start=t0, inputs=inputs, extra=extra)
    Q.write_json(results / "addendum1_eval.json", out)
    Q.log(f"addendum 1: EEG default {out['m1_eeg_default']['choice']} ({out['m1_eeg_default']['decided_by']}); "
          f"P3 pairs {out['m7_p3_peak_companion']['n_pairs_p3_test']}")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=None, help="test mode: folder with thresholds.json and outcomes files")
    a = ap.parse_args(argv)
    if a.results is None:
        Q.check_freeze()
        check_addendum()
        return run(Q.RESULTS, production=True)
    return run(a.results, production=False)


if __name__ == "__main__":
    main()
