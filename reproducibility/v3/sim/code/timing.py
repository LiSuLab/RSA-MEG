"""Spec 3.9 compute rule: project the G2 total at 12 workers from the measured G1 timings, apply the cut order if the
projection exceeds the budget (stop as soon as <= budget), and write results/compute_plan.json + timing_projection.json.

Cost model (seconds per virtual-group realisation, single worker, measured in timing_runs.py phase A):
  main(kernels)  = t_mne_only + (n_kernels - 1) * (t_plain - t_mne_only)
  q2 extra       = sum over Q2 radii and Q2 kernels of the per-kernel searchlight time s(rad) (from the Q2 timing run),
                   excluding the (MNE, main radius) map that the main analysis already computes
  rep2 extra     = (t_rep2 - t_plain) * n_main_kernels / 2
  null           = t_null_plain + q2 extra (+ rep2 extra) ; nulls always carry MNE and dSPM (thresholds for both)
Wall time = sum(single-worker seconds) * contention / n_workers, contention = mean per-task time with n parallel
workers (phase B) / single-worker time of the same task (phase A).
"""
import sys
import json
import copy
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from simlib.common import CFG, RESULTS, utcnow, write_json, provenance, log

import numpy as np

MAIN = int(CFG["methods"]["searchlight_radius_mm"])
NQ2K = len(CFG["q2"]["covariances"])


def per_kernel_radius(tm, q2_radii_all, n_main):
    s = {}
    for rad in q2_radii_all:
        t = tm.get(f"searchlight_{int(rad)}", 0.0) + tm.get(f"m2_variants_{int(rad)}", 0.0)
        nk = NQ2K + (n_main - 1 if int(rad) == MAIN else 0)
        s[int(rad)] = t / nk
    return s


def project(plan, M):
    g = CFG["grid"]
    tot = {}
    detail = {}
    for mod in ("meg", "eeg"):
        A = M["phase_a"]
        t_plain, t_one = A[f"{mod}_signal_plain"]["wall_s"], A[f"{mod}_signal_mne_only"]["wall_s"]
        c_k = t_plain - t_one
        s_rad = per_kernel_radius(A[f"{mod}_signal_q2_misspec"]["timers"], CFG["q2"]["searchlight_radii_mm"], 2)
        n_q2cov = len(plan["q2_covs"][mod])
        # measured extra cost of the Q2 + misspecification outputs, scaled to the planned radii / covariances
        q2_full = A[f"{mod}_signal_q2_misspec"]["wall_s"] - t_plain
        w_all = sum(s_rad[int(r)] * NQ2K for r in CFG["q2"]["searchlight_radii_mm"]) - s_rad[MAIN]
        w_plan = sum(s_rad[int(r)] * n_q2cov for r in plan["q2_radii"]) - (s_rad[MAIN] if MAIN in [int(r) for r in plan["q2_radii"]] else 0.0)
        q2_extra = q2_full * w_plan / w_all
        rep2_extra_2k = A[f"{mod}_signal_rep2"]["wall_s"] - t_plain
        n_cells = n_hq1 = 0
        sec = 0.0
        for code in g["codes"]:
            for site in g["sites"]:
                for rad in g["radii_mm"]:
                    if plan["drop_IFG_5mm"] and site == "IFG" and rad == 5.0:
                        continue
                    for level in g["levels"]:
                        hq1 = (mod == CFG["hq1"]["modality"] and code == CFG["hq1"]["code"] and level == CFG["hq1"]["level"])
                        nk = 2 if (not plan["dspm_only_hq1_primary"] or hq1) else 1
                        is_q2 = (code == CFG["q2"]["code"] and level == CFG["q2"]["level"] and site in CFG["q2"]["sites"]
                                 and rad == CFG["q2"]["radius_mm"])
                        t = t_one + (nk - 1) * c_k + (q2_extra if is_q2 else 0.0) + (rep2_extra_2k * nk / 2 if plan["rep2"] else 0.0)
                        sec += t * plan["R"]
                        n_cells += 1
                        n_hq1 += hq1
        two = t_one * plan["R"]
        if plan.get("eeg_arms_mne_only") is False and mod == "eeg":
            two = (t_one + c_k) * plan["R"]
        n_null = CFG["inference"]["n_null_calib"] + CFG["inference"]["n_null_valid"]
        t_null = A[f"{mod}_null_plain"]["wall_s"] + q2_extra + (rep2_extra_2k if plan["rep2"] else 0.0)
        nul = n_null * t_null
        # DV-B11a: round-2 nulls carry only the failing gate keys; upper bound = all 7 gate keys fail = a plain MNE + dSPM
        # null (which additionally includes sign-flip and sensor statistics)
        cont_r2 = (CFG["inference"]["n_null_calib_extra"] + CFG["inference"]["n_null_valid_round2"]) * A[f"{mod}_null_plain"]["wall_s"] / 3600
        detail[mod] = {"contingency_round2_nulls_single_h": cont_r2, "grid_cells": n_cells, "grid_groups": n_cells * plan["R"], "grid_single_h": sec / 3600,
                       "two_source_single_h": two / 3600, "null_groups": n_null, "null_single_h": nul / 3600,
                       "per_group_s": {"main_2k": t_plain, "main_1k": t_one, "q2_extra": q2_extra, "rep2_extra_2k": rep2_extra_2k, "null": t_null}}
        tot[mod] = (sec + two + nul) / 3600
    B = M["phase_b"]
    cont = float(np.mean(B["per_task_s"]) / M["phase_a"]["meg_signal_plain"]["wall_s"])
    nw = CFG["compute"]["max_workers"]
    single = sum(tot.values())
    wall = single * cont / nw
    cont_r2 = sum(detail[m]["contingency_round2_nulls_single_h"] for m in detail) * cont / nw
    return {"single_worker_h": single, "contention_factor": cont, "n_workers": nw, "wall_h_at_n_workers": wall,
            "contingency_if_stop_rule_triggers_in_both_modalities_wall_h": cont_r2,
            "contingency_note": "upper bound: restricted round-2 nulls (DV-B11a) with all 7 gate keys failing, timed as a plain null",
            "per_modality_single_h": tot, "detail": detail}


def main():
    t0 = utcnow()
    M = json.loads((RESULTS / "timing_measured.json").read_text())
    emp = json.loads((RESULTS / "empirical_cov_build.json").read_text())
    covs = {mod: [c for c in CFG["q2"]["covariances"] if c != "empirical" or emp[f"{mod}_all_reproduced"]] for mod in ("meg", "eeg")}
    plan = {"R": CFG["grid"]["R"], "dspm_only_hq1_primary": False, "rep2": bool(CFG["grid"]["include_2rep_variant"]), "drop_IFG_5mm": False,
            "q2_radii": list(CFG["q2"]["searchlight_radii_mm"]), "eeg_arms_mne_only": True, "q2_covs": covs,
            "cuts_applied": []}
    budget = CFG["compute"]["budget_hours"]
    steps = [("before cuts", copy.deepcopy(plan), project(plan, M))]
    cuts = {"dspm_only_hq1_primary": lambda p: p.update(dspm_only_hq1_primary=True),
            "R_25_to_15": lambda p: p.update(R=15),
            "drop_2rep_variant": lambda p: p.update(rep2=False),
            "drop_IFG_5mm": lambda p: p.update(drop_IFG_5mm=True),
            "q2_radii_10_20_35": lambda p: p.update(q2_radii=[10.0, 20.0, 35.0]),
            "eeg_arms_mne_only": lambda p: p.update(eeg_arms_mne_only=True)}
    for c in CFG["compute"]["cut_order"]:
        if steps[-1][2]["wall_h_at_n_workers"] <= budget:
            break
        cuts[c](plan)
        plan["cuts_applied"].append(c)
        steps.append((c, copy.deepcopy(plan), project(plan, M)))
    final = steps[-1][2]
    plan["projected_wall_h"] = final["wall_h_at_n_workers"]
    plan["within_budget"] = final["wall_h_at_n_workers"] <= budget
    plan["budget_h"] = budget
    plan["note"] = ("rep2 (2-repetition variant) is included unless removed by the spec 3.9 cut order; arms are MNE only "
                    "by spec 3.7, so cut 6 is a no-op; empirical covariance kept only where reproducible (spec 3.8)")
    plan["provenance"] = provenance(__file__, inputs=[RESULTS / "timing_measured.json", RESULTS / "empirical_cov_build.json"], start=t0)
    write_json(RESULTS / "compute_plan.json", plan)
    write_json(RESULTS / "timing_projection.json", {"budget_h": budget, "steps": [{"after": s[0], "plan": s[1], "projection": s[2]} for s in steps],
                                                    "provenance": plan["provenance"]})
    log(json.dumps({"cuts": plan["cuts_applied"], "wall_h": final["wall_h_at_n_workers"], "per_mod_single_h": final["per_modality_single_h"]}))


if __name__ == "__main__":
    main()
