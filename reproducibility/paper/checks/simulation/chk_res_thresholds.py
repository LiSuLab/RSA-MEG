"""CHK-SIM results check 1: thresholds, gate and round 2 recomputed from the null files with my own code
(no import of executor or v3 code). Reads $Q2/null read-only; writes one JSON (argv[1]).

Round 1: calibration n0000-n0499, validation n0500-n0999; threshold = numpy linear 0.95 quantile of the group-map maxima;
realised FWER = share of validation maxima > threshold; Clopper-Pearson (own, scipy.stats.beta) at 95 % and at 1 - 0.05/20;
gate pass if the 1 - 0.05/20 interval contains 0.05. Round 2 for failing gate keys: calibration n0000-0499 + n1000-1499,
validation n1500-1999. Per-head thresholds from smax. Consistency: max|key == max(g|key) for every round-1 null file.
"""
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.stats import beta

V = Path((__import__("os").environ["RSA_MEEG_ROOT"] + "/revision_20261204_v3"))
Q2 = V / "sim" / "q2mod"
NULL = Q2 / "null"
HEADS = ["E1", "E9", "E10", "E18"]
READOUTS = ["MEG", "EEG", "JOINT", "MEG2", "EEG2"]
METHODS = ["F", "U1", "U2", "M1", "M2d"]
KEYS = [f"{r}|{m}" for r in READOUTS for m in METHODS] + ["LF|M1"]
GATE = [f"{r}|{m}" for r in READOUTS for m in ("F", "U1", "M1", "M2d")]
CONF_GATE = 1 - 0.05 / len(GATE)


def cp(x, n, conf):
    a = 1 - conf
    lo = 0.0 if x == 0 else float(beta.ppf(a / 2, x, n - x + 1))
    hi = 1.0 if x == n else float(beta.ppf(1 - a / 2, x + 1, n - x))
    return [lo, hi]


def md5(p):
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


t0 = datetime.now(timezone.utc).isoformat(timespec="seconds")
mx = {k: np.full(2000, np.nan) for k in KEYS}
smx = {k: np.full((1000, 4), np.nan) for k in KEYS}
cons_bad = 0
for i in range(2000):
    d = np.load(NULL / f"n{i:04d}.npz")
    if i < 1000:
        for k in KEYS:
            mx[k][i] = float(d[f"max|{k}"][0])
            smx[k][i] = d[f"smax|{k}"].astype(float)
            if float(d[f"g|{k}"].max()) != float(d[f"max|{k}"][0]):
                cons_bad += 1
    else:
        for f in d.files:
            if f.startswith("max|"):
                mx[f[4:]][i] = float(d[f][0])
n_r2_files = {k: int(np.isfinite(mx[k][1000:]).sum()) for k in KEYS}
cal, val = np.arange(500), np.arange(500, 1000)


def gate_rec(k, c_idx, v_idx, rnd):
    thr = float(np.quantile(mx[k][c_idx], 0.95))
    x = int(np.sum(mx[k][v_idx] > thr))
    n = len(v_idx)
    r = {"round": rnd, "threshold": thr, "n_exceed": x, "fwer": x / n, "ci95": cp(x, n, 0.95), "gated": k in GATE}
    if k in GATE:
        r["gate_ci"] = cp(x, n, CONF_GATE)
        r["gate_pass"] = bool(r["gate_ci"][0] <= 0.05 <= r["gate_ci"][1])
    return r


r1 = {k: gate_rec(k, cal, val, 1) for k in KEYS}
failed1 = [k for k in GATE if not r1[k]["gate_pass"]]
final = dict(r1)
r2 = {}
for k in failed1:
    c2 = np.r_[np.arange(500), np.arange(1000, 1500)]
    v2 = np.arange(1500, 2000)
    assert np.isfinite(mx[k][c2]).all() and np.isfinite(mx[k][v2]).all()
    r2[k] = gate_rec(k, c2, v2, 2)
    final[k] = r2[k]
unc = [k for k in failed1 if not r2[k]["gate_pass"]]
thr_head = {k: {h: float(np.quantile(smx[k][cal, i], 0.95)) for i, h in enumerate(HEADS)} for k in KEYS}
fwer_head = {k: {h: float(np.mean(smx[k][val, i] > thr_head[k][h])) for i, h in enumerate(HEADS)} for k in KEYS}

# diagnostics for round-2 keys: exceedance of the final threshold in each block of 500 nulls
diag = {}
for k in failed1:
    t = final[k]["threshold"]
    diag[k] = {f"n{b * 500:04d}-n{b * 500 + 499:04d}": int(np.sum(mx[k][b * 500:(b + 1) * 500] > t)) for b in range(4)}
    allq = float(np.quantile(mx[k], 0.95))
    diag[k]["pooled_2000_q95"] = allq
    diag[k]["round1_threshold"] = r1[k]["threshold"]
    diag[k]["block_q95"] = {f"block{b}": float(np.quantile(mx[k][b * 500:(b + 1) * 500], 0.95)) for b in range(4)}

# compare with the executor's files
ex1 = json.loads((Q2 / "results" / "thresholds_round1.json").read_text())
exf = json.loads((Q2 / "results" / "thresholds.json").read_text())
cmp = {"round1": {}, "final": {}}
for tag, mine, ex in (("round1", r1, ex1), ("final", final, exf)):
    for k in KEYS:
        e = ex["fwer_validation"][k]
        m = mine[k]
        c = {"threshold_abs_diff": abs(m["threshold"] - ex["thresholds"][k]), "n_exceed_equal": m["n_exceed"] == e["n_exceed"],
             "round_equal": m["round"] == e.get("round", 1),
             "ci95_max_abs_diff": max(abs(a - b) for a, b in zip(m["ci95"], e["ci95_clopper_pearson"]))}
        if k in GATE:
            c["gate_ci_max_abs_diff"] = max(abs(a - b) for a, b in zip(m["gate_ci"], e["gate_ci"]))
            c["gate_pass_equal"] = m["gate_pass"] == e["gate_pass"]
        cmp[tag][k] = c
head_thr_diff = max(abs(thr_head[k][h] - exf["thresholds_per_head"][k][h]) for k in KEYS for h in HEADS)
head_fwer_diff = max(abs(fwer_head[k][h] - exf["fwer_validation_per_head"][k][h]) for k in KEYS for h in HEADS)


def worst(tag, field):
    vals = [v[field] for v in cmp[tag].values() if field in v]
    return max(vals) if isinstance(vals[0], float) else all(vals)


summary = {t: {f: worst(t, f) for f in ("threshold_abs_diff", "n_exceed_equal", "round_equal", "ci95_max_abs_diff",
                                        "gate_ci_max_abs_diff", "gate_pass_equal")} for t in cmp}
out = {"what": "thresholds, gate, round 2, per-head thresholds recomputed from the null files (own code)",
       "n_null_round1_files": 1000, "n_round2_files_per_key": n_r2_files, "max_vs_gmax_inconsistent": cons_bad,
       "gate_keys": GATE, "gate_confidence": CONF_GATE,
       "round1": r1, "round1_gate_failed": failed1, "round2": r2, "final": final, "fwer_not_controlled": unc,
       "thresholds_per_head": thr_head, "fwer_validation_per_head": fwer_head, "round2_diagnostics": diag,
       "compare_summary": summary, "compare_per_key": cmp,
       "per_head_threshold_max_abs_diff": head_thr_diff, "per_head_fwer_max_abs_diff": head_fwer_diff,
       "exec_round1_gate_failed": ex1["gate_failed"], "exec_final_fwer_not_controlled": exf["fwer_not_controlled"],
       "provenance": {"script": __file__, "script_md5": md5(__file__), "start_utc": t0,
                      "end_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                      "inputs_md5": {str(Q2 / "results/thresholds.json"): md5(Q2 / "results/thresholds.json"),
                                     str(Q2 / "results/thresholds_round1.json"): md5(Q2 / "results/thresholds_round1.json")},
                      "null_files": "n0000-n1999 (2000 files, read-only)", "numpy": np.__version__}}
json.dump(out, open(sys.argv[1], "w"), indent=1)
print(json.dumps(summary), "failed1", failed1, "unc", unc, "cons_bad", cons_bad, "head", head_thr_diff, head_fwer_diff)
print(json.dumps(diag))
