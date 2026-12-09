"""Smoke evaluation + timing projection (not part of the experiment; kind 'smoke' seeds, separate folder $Q2/smoke).

Runs the unchanged evaluator chain (thresholds in test mode -> outcomes -> chance -> tests) on the smoke outputs written by
`run_q2.py smoke` (null/nNNNN.npz, runs/<cell_key>/r000.npz), checks the record structure, and projects the wall time of the
nulls, the restricted round-2 nulls (upper bound), the grid and the evaluation at 8 workers (and 4 after halving).

Usage: smoke_eval.py [--root $Q2/smoke]
"""
import sys
import json
import time
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import q2common as Q
import evaluate_q2 as EV

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(Q.Q2 / "smoke"))
    a = ap.parse_args()
    t0u = Q.utcnow()
    root = Path(a.root)
    P = EV.Paths(root, root / "results")
    nulls = sorted((root / "null").glob("n*.npz"))
    runs = sorted((root / "runs").glob("*/r000.npz"))
    keys = {c["cell_key"]: c for c in Q.cells()}
    cell_list = [keys[f.parent.name] for f in runs]
    cell_list.sort(key=lambda c: c["cell_idx"])
    out = {"n_null": len(nulls), "n_signal": len(runs), "cells": [c["cell_key"] for c in cell_list], "checks": {}, "eval_timing_s": {}}

    # ---------------- evaluator chain on the smoke outputs ----------------
    n_cal = len(nulls) // 2
    t = time.perf_counter()
    thr = EV.thresholds(P, n_cal=n_cal, n_val=len(nulls) - n_cal, test=True)
    out["eval_timing_s"]["thresholds"] = time.perf_counter() - t
    t = time.perf_counter()
    R = EV.outcomes(P, cell_list=cell_list)
    out["eval_timing_s"]["outcomes"] = time.perf_counter() - t
    out["eval_timing_s"]["outcomes_per_file"] = out["eval_timing_s"]["outcomes"] / max(len(runs), 1)
    t = time.perf_counter()
    EV.chance(P)
    out["eval_timing_s"]["chance"] = time.perf_counter() - t
    t = time.perf_counter()
    res = EV.tests(P)
    out["eval_timing_s"]["tests"] = time.perf_counter() - t
    src, sen = EV.load_outcomes(P)
    by = EV._table(src)
    ck = out["checks"]
    ck["thresholds_all_source_keys"] = sorted(thr["thresholds"]) == sorted(EV.source_keys())
    ck["thresholds_all_sensor_keys"] = sorted(thr["thresholds_sensor"]) == sorted(EV.sensor_keys())
    ck["per_head_thresholds_4_heads"] = all(len(v) == 4 for v in thr["thresholds_per_head"].values())
    ck["R_complete_rounds_1"] = R == 1
    ck["records_per_source_key_equal_n_signal"] = all(len(by[k]) == len(runs) for k in EV.source_keys())
    ck["per_head_records_4"] = all(len(x["per_head"]) == 4 for k in EV.source_keys() if not k.startswith("LF") for x in by[k])
    ck["sensor_records"] = len(sen) == len(runs) and all(set(x["detections"]) == set(EV.sensor_keys()) for x in sen)
    ck["predictions_P1_P5_present"] = sorted(res["predictions"]) == ["P1", "P2", "P3", "P4", "P5"]
    ck["verdicts_incomplete_at_R1"] = all(v["verdict"] == "INCOMPLETE" for v in res["predictions"].values())
    ck["snr_columns"] = all(set(x["snr_db_median"]) == {"MEG", "EEG", "JOINT", "MEG2", "EEG2"} for x in by["MEG|U1"])
    out["all_checks_pass"] = all(ck.values())

    # ---------------- x2 readouts: measured whitened-SNR gain over the single readout (design fact, plan D3) ----------------
    gains = {"MEG": [], "EEG": []}
    snr_by_cell = {}
    for f in runs:
        d = np.load(f)
        cols = d["meta|snr_db_columns"].tolist()
        snr = d["meta|snr_db"]
        for m in ("MEG", "EEG"):
            gains[m] += list(snr[:, cols.index(m + "2")] - snr[:, cols.index(m)])
        snr_by_cell[f.parent.name] = {c: float(np.median(snr[:, i])) for i, c in enumerate(cols)}
    out["x2_snr_gain_db"] = {"definition": "single-trial whitened SNR (v3 definition; signal / (sensor noise + brain background)) of the "
                                           "x2 readout minus the single readout, per head and smoke signal file; the shared brain "
                                           "background is not reduced by averaging two readouts, so the gain is below 3 dB",
                             **{m: {"median": float(np.median(v)), "min": float(np.min(v)), "max": float(np.max(v)), "n": len(v)}
                                for m, v in gains.items()}}
    out["snr_db_median_by_cell"] = snr_by_cell

    # ---------------- generation timing -> projection ----------------
    def timers(files):
        return [json.loads(str(np.load(f)["meta|timers"])) for f in files]
    tn, ts = timers(nulls), timers(runs)
    wall = json.loads((root / "smoke_wall.json").read_text())
    prov = json.loads(str(np.load(runs[0])["meta|provenance"]))
    nw = int(prov["n_workers"])
    mean_null = float(np.mean([x["total"] for x in tn]))
    mean_sig = float(np.mean([x["total"] for x in ts]))
    comp = {k: float(np.mean([x.get(k, 0.0) for x in ts])) for k in ts[0] if k not in ("total", "maxrss_gb")}
    n_null, n_r2, n_grid = Q.N_NULL_CAL + Q.N_NULL_VAL, Q.N_NULL_CAL_EXTRA + Q.N_NULL_VAL_R2, len(Q.cells()) * Q.R_MAX
    proj = {}
    for w in (8, 4):
        h_null = n_null * mean_null / w / 3600
        h_r2 = n_r2 * mean_null / w / 3600
        h_grid = n_grid * mean_sig / w / 3600
        h_eval = (n_grid * out["eval_timing_s"]["outcomes_per_file"] + 500 * out["eval_timing_s"]["outcomes_per_file"]) / 3600
        proj[f"{w}_workers"] = {"nulls_h": h_null, "round2_nulls_upper_bound_h": h_r2, "grid_R50_h": h_grid,
                                "grid_R25_h": h_grid / 2, "evaluation_serial_h": h_eval, "sleeps_h": 4 * 180 / 3600,
                                "total_without_round2_h": h_null + h_grid + h_eval + 4 * 180 / 3600,
                                "total_with_round2_upper_bound_h": h_null + h_r2 + h_grid + h_eval + 5 * 180 / 3600}
    out["timing"] = {"smoke_workers_used": nw, "smoke_wall_s": wall["wall_s"], "smoke_n_tasks": wall["n_tasks"],
                     "mean_task_s_null": mean_null, "mean_task_s_signal": mean_sig,
                     "mean_task_components_signal_s": comp, "max_rss_gb": max(x["maxrss_gb"] for x in tn + ts),
                     "load_note": "per-task times measured with the smoke tasks running in parallel under the machine's current load",
                     "n_tasks": {"nulls": n_null, "round2_nulls": n_r2, "grid_R50": n_grid},
                     "round2_note": "restricted round-2 nulls compute only the failing keys and no sensor arm: the full-null time is an upper bound",
                     "projection": proj}
    import os
    out["timing"]["loadavg_at_end"] = os.getloadavg()
    out["provenance"] = Q.provenance(__file__, start=t0u, inputs=[root / "smoke_wall.json"])
    Q.write_json(Q.RESULTS / "smoke_eval_timing.json", out)
    Q.log(f"smoke eval: checks {'PASS' if out['all_checks_pass'] else 'FAIL'}; null {mean_null:.1f} s, signal {mean_sig:.1f} s per task")
    sys.exit(0 if out["all_checks_pass"] else 3)


if __name__ == "__main__":
    main()
