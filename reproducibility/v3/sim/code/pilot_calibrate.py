"""Spec 3.2 amplitude calibration (pilot) and freezing of sim/results/snr_levels.json.

Inputs: pilot null groups (sim/pilot/null/meg/n*.npz; MEG, MNE, U1 and M2 at 20 mm) and the pilot signal sweep
(sim/pilot/signal/pilot_meg_mixed_HG_15_Q*/r*.npz).
1. Pilot thresholds = 95th percentile of the group max over the pilot null groups (per method).
2. Detection per realisation = group max > threshold. Per method a logistic curve in log Q is fitted by maximum
   likelihood; the target is the AVERAGE of the U1 and M2 curves; Q for 25/50/80 % solved by root finding.
3. S2 (secondary convention): target single-trial whitened SNR per modality = median over head models and 200
   generator draws of the SNR of the mixed HG-15 code at Q_E2 (signal power / (rank + background power)).
Writes sim/results/pilot_calibration.json and (with --freeze) sim/results/snr_levels.json.
"""
import sys
import json
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from simlib.common import CFG, PILOT, RESULTS, CACHE, utcnow, write_json, provenance, log, rng_for
from simlib import generator as gen

import numpy as np
from scipy.optimize import minimize, brentq

AM = CFG["amplitude"]
PC = AM["pilot_cell"]
KEYS = {"U1": "max|MNE|U1|20", "M2": "max|MNE|M2|20"}
Q_QUANT = CFG["inference"]["threshold_quantile"]
N_SNR_DRAWS = 200


def pilot_thresholds():
    files = sorted((PILOT / "null" / "meg").glob("n*.npz"))
    mx = {m: [] for m in KEYS}
    for f in files:
        d = np.load(f)
        for m, k in KEYS.items():
            mx[m].append(float(d[k][0]))
    thr = {m: float(np.quantile(v, Q_QUANT)) for m, v in mx.items()}
    return thr, len(files), [str(f) for f in files]


def sweep(thr):
    rows = []
    for dct in sorted((PILOT / "signal").glob(f"pilot_{PC['modality']}_{PC['code']}_{PC['site']}_{int(PC['radius_mm'])}_Q*")):
        q = float(dct.name.split("_Q")[-1])
        det = {m: [] for m in KEYS}
        snr = []
        for f in sorted(dct.glob("r*.npz")):
            d = np.load(f)
            for m, k in KEYS.items():
                det[m].append(float(d[k][0]) > thr[m])
            snr.extend(d["meta|snr_db"].tolist())
        rows.append({"Q_nAm": q, "n": len(det["U1"]), "det_U1": int(np.sum(det["U1"])), "det_M2": int(np.sum(det["M2"])),
                     "rate_U1": float(np.mean(det["U1"])), "rate_M2": float(np.mean(det["M2"])),
                     "rate_mean": float((np.mean(det["U1"]) + np.mean(det["M2"])) / 2),
                     "snr_db_median": float(np.median(snr)), "snr_db_iqr": [float(np.percentile(snr, 25)), float(np.percentile(snr, 75))]})
    return sorted(rows, key=lambda r: r["Q_nAm"])


def fit_logistic(logq, k, n):
    def nll(p):
        a, b = p
        eta = a + b * logq
        return float(np.sum(n * np.logaddexp(0, eta) - k * eta))
    b0 = 2.0
    a0 = -b0 * float(np.median(logq))
    res = minimize(nll, [a0, b0], method="Nelder-Mead", options={"xatol": 1e-8, "fatol": 1e-10, "maxiter": 20000})
    return res.x, bool(res.success)


def s2_targets(Q_E2):
    f, _ = gen.features()
    sigma = float(np.load(CACHE / "group.npz")["sigma_bg_nAm"][0])
    groups = json.loads((RESULTS / "B0_inventory.json").read_text())["virtual_groups"]
    out = {}
    for mod in ("meg", "eeg"):
        subs = groups[mod]
        allv, per = [], {}
        for sub in subs:
            c = np.load(CACHE / f"hm_{sub}_{mod}.npz")
            BGt = c["BGt"].astype(np.float64)
            r, n_gen = BGt.shape
            patch = c[f"patch_{PC['site']}_{int(PC['radius_mm'])}_gen"]
            rng, _ = rng_for("s2_snr_target", mod, sub)
            v = []
            for _ in range(N_SNR_DRAWS):
                A = gen.code_matrix(PC["code"], len(patch), rng, f)
                S = (f @ A.T).T * Q_E2
                sig = float(np.mean(np.sum((BGt[:, patch] @ S) ** 2, axis=0)))
                idx = rng.choice(n_gen, CFG["generation"]["n_background_dipoles"], replace=False)
                bgp = sigma ** 2 * float(np.sum(BGt[:, idx] ** 2))
                v.append(10 * np.log10(sig / (r + bgp)))
            per[sub] = float(np.median(v))
            allv.extend(v)
        out[mod] = {"target_db": float(np.median(allv)), "per_subject_median_db": per}
    return out


def verify(t0):
    """Descriptive verification at the frozen levels (DV-B7): detection rates with the same pilot thresholds."""
    lv = json.loads((RESULTS / "snr_levels.json").read_text())
    thr = json.loads((RESULTS / "pilot_calibration.json").read_text())["pilot_thresholds"]
    out = {"levels": {}, "pilot_thresholds": thr, "note": "descriptive only; not used to refit (DV-B7)"}
    for lev in AM["levels_primary"]:
        dct = PILOT / "verify" / f"verify_{PC['modality']}_{PC['code']}_{PC['site']}_{int(PC['radius_mm'])}_{lev}"
        det = {m: [] for m in KEYS}
        snr = []
        for f in sorted(dct.glob("r*.npz")):
            d = np.load(f)
            for m, k in KEYS.items():
                det[m].append(float(d[k][0]) > thr[m])
            snr.extend(d["meta|snr_db"].tolist())
        n = len(det["U1"])
        ru, rm = float(np.mean(det["U1"])), float(np.mean(det["M2"]))
        out["levels"][lev] = {"Q_nAm": lv["Q_nAm"][lev], "target": lv["target_rates"][lev], "n": n, "rate_U1": ru,
                              "rate_M2": rm, "rate_mean": (ru + rm) / 2, "snr_db_median": float(np.median(snr))}
    out["provenance"] = provenance(__file__, inputs=[RESULTS / "snr_levels.json", RESULTS / "pilot_calibration.json"], start=t0)
    write_json(RESULTS / "pilot_verification.json", out)
    log(json.dumps({k: (v["rate_U1"], v["rate_M2"], v["rate_mean"]) for k, v in out["levels"].items()}))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--freeze", action="store_true")
    ap.add_argument("--verify", action="store_true")
    a = ap.parse_args()
    t0 = utcnow()
    if a.verify:
        return verify(t0)
    thr, n_null, null_files = pilot_thresholds()
    rows = sweep(thr)
    logq = np.log([r["Q_nAm"] for r in rows])
    n = np.array([r["n"] for r in rows], float)
    fits = {}
    for m in KEYS:
        k = np.array([r[f"det_{m}"] for r in rows], float)
        (a_, b_), ok = fit_logistic(logq, k, n)
        fits[m] = {"a": float(a_), "b_per_logQ": float(b_), "converged": ok}

    def pbar(q):
        return float(np.mean([1 / (1 + np.exp(-(fits[m]["a"] + fits[m]["b_per_logQ"] * np.log(q)))) for m in KEYS]))
    lo, hi = float(min(r["Q_nAm"] for r in rows)), float(max(r["Q_nAm"] for r in rows))
    Qs = {}
    for lev, target in zip(AM["levels_primary"], AM["pilot_target_rates"]):
        if (pbar(lo) - target) * (pbar(hi) - target) > 0:
            Qs[lev] = None
        else:
            Qs[lev] = float(brentq(lambda q: pbar(q) - target, lo, hi, xtol=1e-6))
    rec = {"pilot_cell": PC, "pilot_thresholds": thr, "n_pilot_null": n_null, "threshold_quantile": Q_QUANT,
           "sweep": rows, "logistic_fits": fits, "mean_curve_at_frozen_Q": {k: (pbar(v) if v else None) for k, v in Qs.items()},
           "Q_nAm": Qs, "target_rates": dict(zip(AM["levels_primary"], AM["pilot_target_rates"]))}
    if all(v is not None for v in Qs.values()):
        rec["S2"] = s2_targets(Qs["E2"])
    inputs = null_files[:1] + sorted(str(p) for p in (PILOT / "signal").glob("*/r000.npz"))
    rec["provenance"] = provenance(__file__, inputs=inputs, start=t0,
                                   extra={"note": "pilot inputs: md5 listed for the first null file and r000 of every Q; all files under sim/pilot"})
    write_json(RESULTS / "pilot_calibration.json", rec)
    log(json.dumps({"thr": thr, "Q": Qs, "rows": [(r["Q_nAm"], r["rate_U1"], r["rate_M2"]) for r in rows]}))
    if a.freeze:
        if any(v is None for v in Qs.values()):
            raise SystemExit("target rate not bracketed by the pilot Q grid: extend the grid, do not freeze")
        p = RESULTS / "snr_levels.json"
        if p.exists():
            raise SystemExit("snr_levels.json already frozen; refusing to overwrite")
        lv = {"frozen_utc": utcnow(), "frozen_before_any_main_run": True,
              "Q_nAm": Qs, "target_rates": rec["target_rates"], "mean_curve_at_frozen_Q": rec["mean_curve_at_frozen_Q"],
              "S2_snr_db": {m: rec["S2"][m]["target_db"] for m in rec["S2"]},
              "S2_definition": "per-subject common scale so that the single-trial whitened SNR equals the modality target; target = median SNR of mixed HG-15 at Q_E2 over head models x 200 draws",
              "source": str(RESULTS / "pilot_calibration.json"),
              "provenance": provenance(__file__, inputs=[RESULTS / "pilot_calibration.json"], start=t0)}
        write_json(p, lv)
        log("FROZEN " + json.dumps(lv["Q_nAm"]) + " S2 " + json.dumps(lv["S2_snr_db"]))


if __name__ == "__main__":
    main()
