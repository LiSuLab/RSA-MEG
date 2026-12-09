"""Freeze the DV-B13 (Experiment A) / DV-B14 (Experiment B) appendix: every design choice, seed, definition, planned test,
verdict rule, cut order, QC / test / smoke result (with md5) and the exact launch command, plus the md5 of all code, of the
read-only v3 code and of every input. Writes $Q2/APPENDIX_DV-B13_B14.json and $Q2/APPENDIX_DV-B13_B14.json.md5
("<md5>  APPENDIX_DV-B13_B14.json  <UTC>"). Refuses to freeze if a QC gate, the unit tests, the bit-identity QC or the smoke
checks fail, if they were not produced by the current code, or if any null / grid output already exists.

Usage: freeze_q2.py --plan-md5 <md5 of PLAN_v4_update.md> [--plan-path <path>]
"""
import sys
import json
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import q2common as Q
from q2common import (HEADS, SITES, PATCH_RADIUS, CODES, AMP_FACTORS, READOUTS, SOURCE_METHODS, GATE_METHODS, GATE_KEYS,
                      LATE_FUSION_KEYS, SENSOR_READOUTS, SENSOR_STATS, EEG_SUBSETS, OPERATOR_OF, CACHE, RESULTS, V3_CACHE,
                      V3_RESULTS, V3_CODE, Q2, md5_file, utcnow, write_json)
import q2stats as S
import evaluate_q2 as EV
import expB

import numpy as np

LAUNCH = ("cd $RSA_MEEG_ROOT/revision_20261204_v3/sim/q2mod && "
          "nohup sh code/launch_q2.sh > logs/launch_q2.log 2>&1 &")


def _load(p):
    return json.loads(Path(p).read_text())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan-md5", required=True)
    ap.add_argument("--plan-path", default="~/Downloads/rsa_v2_experiments/v3/plan_v4/PLAN_v4_update.md (local Mac; PI-approved v4 plan)")
    a = ap.parse_args()
    t0 = utcnow()
    code_now = Q.code_md5()

    # ---------------- preconditions ----------------
    problems = []
    if Q.APPENDIX.exists():
        problems.append("appendix already exists (freeze once; move it aside only with the lead's approval)")
    if Q.NULLDIR.exists() and any(Q.NULLDIR.glob("*.npz")):
        problems.append("null outputs already exist")
    if Q.RUNDIR.exists() and any(Q.RUNDIR.rglob("*.npz")):
        problems.append("grid outputs already exist")
    qc_cache = _load(RESULTS / "QC_cache_gates.json")
    qc_id = _load(RESULTS / "QC_identity.json")
    ut = _load(RESULTS / "unit_tests.json")
    eb = _load(RESULTS / "expB_physics.json")
    eb3 = _load(RESULTS / "expB_check_v3_psf_prediction.json")
    sm = _load(RESULTS / "smoke_eval_timing.json")
    if not qc_cache["all_cache_gates_pass"]:
        problems.append("cache QC gates fail")
    if qc_cache["provenance"]["script_md5"] != md5_file(Q.CODE / "build_q2cache.py"):
        problems.append("cache QC not produced by the current build_q2cache.py")
    if not qc_id["all_pass"]:
        problems.append("bit-identity QC fails")
    if not ut["n_fail"] == 0:
        problems.append("unit tests fail")
    if not eb["qc"]["gates"]["all_pass"] or not eb3["all_identical"]:
        problems.append("Experiment B QC fails")
    if eb["provenance"]["script_md5"] != md5_file(Q.CODE / "expB.py"):
        problems.append("Experiment B outputs not produced by the current expB.py")
    if not sm["all_checks_pass"]:
        problems.append("smoke evaluation checks fail")
    for name, rec in (("QC_identity", qc_id), ("unit_tests", ut), ("smoke_eval_timing", sm)):
        if rec["provenance"]["code_md5"] != code_now:
            problems.append(f"{name} was produced by a different code version (re-run it)")
    gm = qc_id["checks"].get("eeg_generation_gain_match", {})
    if not Q.EEG_GEN_GAIN_MATCH or sorted(gm) != sorted(HEADS):
        problems.append("EEG gain-match QC missing (D1)")
    else:
        for h in HEADS:
            if gm[h]["scale"] != eb["heads"][h]["eeg_gain_match_scale"]:
                problems.append(f"gain-match scale differs between QC_identity and Experiment B ({h})")
    if problems:
        raise SystemExit("freeze refused: " + "; ".join(problems))

    grp = _load(CACHE / "q2_group.json")
    snr = _load(V3_RESULTS / "snr_levels.json")
    sigma_bg = float(np.load(V3_CACHE / "group.npz")["sigma_bg_nAm"][0])
    from simlib.common import CFG
    amps = Q.amplitudes_nAm()

    design = {
        "heads": HEADS, "heads_rule": "all head models with both an MEG and an EEG v3 cache (same geometry, asserted)",
        "sites": SITES, "hemisphere": "left", "patch_radius_mm": PATCH_RADIUS,
        "patch_definition": "v3 cached 15 mm patches (generation sources within 15 mm geodesic distance of the site centre on the subject's white surface; v3 build_cache.py)",
        "codes": CODES,
        "amplitudes_nAm": amps,
        "amplitude_rule": f"Q_rms = Q_E2 x {AMP_FACTORS} (source power x1, x4, x16); Q_E2 = v3 results/snr_levels.json Q_nAm.E2",
        "Q_E2_nAm": snr["Q_nAm"]["E2"],
        "cells": Q.cells(), "n_cells": len(Q.cells()),
        "R_max": Q.R_MAX, "R_min": Q.R_MIN,
        "grid_order": "realisation-major: round r runs all 36 cells before round r+1; the analysis uses the largest R such that every cell has rounds 0..R-1",
        "n_reps": Q.N_REPS, "n_conditions": Q.N_COND,
        "generation": {
            "per_task": "one virtual group = the 4 heads; per head the source current (code matrices) and the brain background (500 dipole locations and per-trial amplitudes) are drawn once and shared by all readouts; each readout gets its own sensor-noise draw",
            "draw_order_per_head": "code matrices -> background locations -> background amplitudes -> sensor noise MEG#1, EEG#1, MEG#2, EEG#2",
            "v3_identity": "MEG#1 data are bit-identical to the frozen v3 single-modality generator simlib.generator.simulate_subject called with the same rng (QC_identity.json)",
            "n_background_dipoles": CFG["generation"]["n_background_dipoles"],
            "sigma_bg_nAm": sigma_bg, "sigma_bg_source": "v3 cache group.npz sigma_bg_nAm (single physical sigma, also used for EEG, as v3)",
            "sensor_noise": "N(0, I) in the whitened rank-r data space of each modality (v3)",
            "generation_forward": "v3 ico5 generation sources with the jittered head transform (v3 cache BGt); MEG unchanged",
            "eeg_generation_conductivity_S_per_m": {"brain_skull_scalp": list(Q.SIGMA_PERTURBED), "reference": Q.CONDUCTIVITY_REFERENCE,
                                                    "inverse_conductivity": list(Q.SIGMA_DEFAULT),
                                                    "rule": "brain and scalp kept at the MNE defaults; skull = brain / 15 (published ratio)",
                                                    "role": "defines the EEG field PATTERN of the generation forward (forward-model mismatch between generation and inversion)"},
            "eeg_generation_gain_match": {
                "switch_EEG_GEN_GAIN_MATCH": Q.EEG_GEN_GAIN_MATCH,
                "decision": "lead decision D1 (2026-12-08, before any null or grid output): the perturbed conductivity is meant as a forward-model mismatch, not as a change of EEG signal power; without matching, the perturbed skull raised the EEG generation power per source by about 4 dB (median by head; Experiment B) and would have decided P1/P2/P4 by the conductivity choice",
                "rule": "per head, the perturbed EEG generation gain matrix (whitened, per nAm; all 64 channels x all generation sources) is multiplied by one scalar s so that its total power (sum of squares) equals that of the default-conductivity generation forward; the same matrix generates the patch source and the brain background",
                "per_head": {h: {"scale": gm[h]["scale"], "scale_db": float(20 * np.log10(gm[h]["scale"])),
                                 "total_power_rel_diff_vs_default_after_matching": gm[h]["total_power_rel_diff_vs_default"],
                                 "pattern_correlation_perturbed_vs_default": gm[h]["pattern"]} for h in HEADS},
                "pattern_correlation_definition": "Pearson correlation across the whitened EEG channels between the perturbed and the default gain column of each generation source (median, 5th percentile, minimum over sources) and of the vectorised matrices; invariant to s",
                "qc": "QC_identity.json eeg_generation_gain_match: the runner's EEG generation matrix equals float32(s x perturbed) and its total power equals the default to <= 1e-6 (relative)",
            },
            "eeg_generation_qc": "the stored BEM solution reproduces the v3 EEG cache bit-identically; the re-solved default-conductivity forward matches it to <= 1e-4; the EEG readout path with the default-conductivity generator is bit-identical to the v3 single-modality path (QC_identity.json) before the switch to the perturbed generator",
        },
        "readouts": {
            "MEG": "306-channel MEG #1, v3 MNE kernel (shrunk covariance)",
            "EEG": "64-channel EEG #1, v3 MNE kernel",
            "JOINT": "[MEG #1; EEG #1] (block-whitened, concatenated), joint MNE operator",
            "MEG2": "average of MEG #1 and MEG #2 (same source and background, independent sensor noise; computed in float64, stored float32), v3 MEG kernel",
            "EEG2": "average of EEG #1 and EEG #2, v3 EEG kernel",
        },
        "operator_of_readout": OPERATOR_OF,
        "joint_whitening": ("block-diagonal across modalities: MEG block = the v3 MEG whitener (shrunk measured covariance of the 306 "
                            "channels, gradiometers and magnetometers whitened jointly as one MEG block of rank r_MEG), EEG block = the v3 "
                            "EEG whitener (rank 62); the MEG-EEG cross-covariance is ignored. In the simulation the sensor noise of the two "
                            "modalities is independent, so this whitening is exact for the sensor noise; the shared brain background "
                            "induces MEG-EEG covariance that the whitener ignores, as in real data. Relation to the story-data '306 + EEG' "
                            "arm (DV-C16): both ignore the MEG-EEG cross-covariance (block-diagonal across modalities) and whiten "
                            "gradiometers and magnetometers jointly within MEG; they differ only in the within-block covariance estimate "
                            "(simulation: the v3 shrunk measured noise covariance, exact for the simulated noise; story data: Ledoit-Wolf "
                            "on residuals after scaling grad and mag by their residual RMS)."),
        "joint_operator": "mne.minimum_norm.make_inverse_operator(merged stored MEG+EEG forwards, block-diagonal noise covariance [C_MEG, 0; 0, C_EEG] from the two v3 inverse files, projs = MEG projs + EEG projs, loose 0.2, depth 0.8 (depth_mne defaults), fixed normal via use_cps, rank {'meg': r_MEG, 'eeg': r_EEG}); lambda2 = 1/9, MNE; kernel in whitened data coordinates Kt = K blockdiag(pinv(B_MEG), pinv(B_EEG)) scaled to median row norm 1 (v3 recipe)",
        "source_methods": SOURCE_METHODS, "gated_methods": GATE_METHODS, "descriptive_methods": ["U2"],
        "late_fusion": {"keys": LATE_FUSION_KEYS, "definition": "per head the mean of the MEG and EEG M1 subject maps; group map = mean over heads; descriptive (thresholded by its own null max statistic, not gated)"},
        "searchlight": "v3: 20 mm geodesic on the subject white surface, within hemisphere",
        "morph": "v3 nearest-neighbour morph to fsaverage ico4 (5124 vertices); group map = mean of the 4 subject maps",
        "sensor_arm": {"readouts": SENSOR_READOUTS, "statistics": SENSOR_STATS,
                       "U1ch_max": "group mean (over heads) of the per-channel U1 map in physical channel space (pinv(B) z, v3 recipe); statistic = its maximum over channels",
                       "CN_group": "mean over heads of the whole-array crossnobis RSA (v3 simlib.methods.sensor_crossnobis on the whitened data)",
                       "JOINT_channels": "MEG and EEG channels concatenated (U1ch); whitened concatenation (CN)",
                       "thresholds": "95th percentile of the null statistic over the same 500 calibration nulls; realised FWER on the 500 validation nulls reported; descriptive"},
        "eeg_subsets": grp["eeg_subsets"],
        "eeg_subsets_shared_with_story_data": {"file": str(Q.STORY_SUBSETS_FILE), "md5": md5_file(Q.STORY_SUBSETS_FILE),
                                               "note": "same 64 channel names (EEG001-EEG064, asserted); the DV-C16 frozen lists are used unchanged so that simulation and story data share the 32/16 montages"},
        "eeg_subset_pipeline": "unwhiten x = pinv(B_EEG) z -> select the subset channels -> re-reference to the subset average (H = I - 11^T/n) -> re-whiten with W from the eigendecomposition of C_s = H (Bp Bp^T)[sel, sel] H (eigenvalues > 1e-10 x max kept: rank n-1); U1ch on H x_sel, crossnobis on W H x_sel; channel lists fixed in cache/q2_group.json",
    }
    inference = {
        "nulls": {"round1": "n0000-n0999: calibration n0000-n0499, validation n0500-n0999; paired (all readouts, all methods, sensor arm from the same null realisations)",
                  "round2_restricted": "only if a gate key fails in round 1: n1000-n1999 computed for the failing keys only; calibration n0000-n0499 + n1000-n1499, validation n1500-n1999; a key failing again is 'FWER not controlled' and its predictions are EXCLUDED (v3 DV-B11a rule)",
                  "n": {"calibration": Q.N_NULL_CAL, "validation": Q.N_NULL_VAL, "round2_calibration_extra": Q.N_NULL_CAL_EXTRA, "round2_validation": Q.N_NULL_VAL_R2}},
        "threshold": f"max statistic: per key, the {Q.THRESHOLD_QUANTILE} quantile (numpy linear) of the null group-map maxima; significant = group statistic > threshold",
        "per_head_thresholds": "per key and head, the 0.95 quantile of that head's subject-map maxima over the calibration nulls (per-head descriptive analyses)",
        "gate": {"keys": GATE_KEYS, "n_keys": len(GATE_KEYS), "rule": f"pass if the Clopper-Pearson interval at confidence 1 - {Q.GATE_ALPHA}/{len(GATE_KEYS)} of the realised validation FWER contains 5 %",
                 "not_gated": "U2, LF|M1 and the sensor arm: realised FWER with 95 % Clopper-Pearson CI reported"},
    }
    scoring = {
        "clusters": "connected components of the significant set on the fsaverage ico4 adjacency; cluster peak = vertex of the maximum group statistic in the cluster",
        "criteria": S.CRITERIA,
        "distance": "Euclidean (fsaverage white surface, mm) from the cluster peak to the nearest vertex of the 4-head union of the morphed patches; geodesic companion on the fsaverage white mesh (cross-hemisphere = 10,000 mm)",
        "main": "eu10 (10 mm per cluster): true <= 10 mm, false > 20 mm, neutral otherwise (never changes an outcome); detected = >= 1 true cluster; clean = >= 1 true and 0 false",
        "companions": ["eu20 (true <= 20 mm, false > 20 mm)", "geo10 (eu10 with geodesic distance)", "truth (preset: peak inside the truth region = true, else false)"],
        "truth_region": "regions of the preset companion criterion ('truth'; the main criterion is the 10 mm per-cluster rule): per operator (MEG, EEG, JOINT) and site, the half-max region of the 4-head mean of the max-normalised patch PSF envelopes (inversion forward, R = K G_inv, v3 recipe) united with the patch union, computed on the 4 Experiment-A heads (they therefore differ from the v3 regions of the 11-head MEG / 5-head EEG groups); MEG2/EEG2 use the MEG/EEG region; LF uses MEG union EEG (lead decision D4)",
        "four_outcomes": ["only_true", "true_plus_false", "only_false", "none"],
        "per_head": "each head's own subject map, own per-head threshold, distances to the head's own morphed patch (eu10 / eu20)",
        "peak_error": "Euclidean distance of the true-cluster peak closest to the patch (eu10), per realisation",
    }
    predictions = {
        "unit": "paired realisations (cell x r); amplitudes pooled within each test; P1-P5 one Holm family, alpha 0.05, one-sided p-values",
        "P1": {"name": "orientation", "cells": "STG-15 uniform (3 amplitudes x R)", "method": "U1", "statistic": "eu10 detection",
               "test": "exact McNemar one-sided, EEG > MEG (p = P(X >= n_EEG_only), X ~ Bin(n_discordant, 1/2); p = 1 without discordant pairs)"},
        "P2": {"name": "pattern", "cells": "STG-15 pure_pattern", "method": "M1", "statistic": "eu10 detection", "test": "exact McNemar one-sided, MEG > EEG"},
        "P3": {"name": "resolution", "cells": "all cells; realisations where both the MEG and the EEG U1 group maps detect within 20 mm (eu20)",
               "method": "U1 map spread", "spread": "RMS Euclidean distance to the map's strongest vertex (global argmax) over the half-max region (vertices >= half the peak value connected to the peak on the fsaverage adjacency); NaN if the peak value <= 0 (dropped, counted)",
               "test": "Wilcoxon signed-rank one-sided, spread EEG > MEG (scipy, zero_method 'wilcox', method 'auto')"},
        "P4": {"name": "practical gain", "cells": "all 36 cells", "method": "M1", "statistic": "eu10 detection",
               "test": "exact McNemar one-sided JOINT > MEG, and the lower bound of the two-sided 95 % bootstrap interval (percentile method: the 2.5th percentile) of rate(JOINT) - rate(EEG) > -0.05 (lead decision D2)",
               "bootstrap": {"n_boot": EV.N_BOOT, "resampling": "paired realisations with replacement within each cell (stratified by cell)",
                             "seed": "v3 simlib.common.rng_for('q2mod', 'P4_bootstrap')", "margin": EV.P4_MARGIN}},
        "P5": {"name": "complementarity", "cells": "all 36 cells", "method": "M1", "statistic": "eu10 detection",
               "test": "intersection-union: exact McNemar one-sided JOINT > MEG2 and JOINT > EEG2; p = max of the two",
               "rationale_with_shared_background": (
                   "Per head, in whitened coordinates, readout k carries d_k = A_k x + e_k, where x = (source current, brain background) "
                   "is common to every readout and e_k ~ N(0, I) is that readout's sensor noise. MEG2 = A_M x + e with Cov(e) = I/2; "
                   "EEG2 = A_E x + e with Cov(e) = I/2; JOINT = [A_M x + e_M; A_E x + e_E]. No-complementarity case: EEG's lead field is a "
                   "scaled copy of MEG's, A_E = sqrt(c) Q A_M for some c > 0 and a matrix Q with orthonormal columns (same spatial "
                   "sensitivity to source and background). Then JOINT is equivalent (sufficient statistic) to A_M x + e' with Cov(e') = I/(1+c), MEG2 to A_M x + e with "
                   "Cov(e) = I/2, and EEG2 to A_M x + e with Cov(e) = I/(2c). Because 1 + c <= 2 max(1, c), the JOINT sensor-noise term is "
                   "never smaller than that of the better x2 readout (equal only at c = 1), and the background term A_M x is identical in "
                   "all three. Hence, for a fixed source and background geometry, JOINT cannot exceed both MEG2 and EEG2 unless A_E is not a "
                   "scaled copy of A_M, i.e. unless the two modalities have different spatial sensitivity. The shared background does not "
                   "weaken this argument; it only lowers the x2 gain itself (design fact below). The argument concerns the information in "
                   "the data; the frozen test compares the realised detections of the three readouts."),
               "x2_snr_gain_measured_db": sm["x2_snr_gain_db"]},
        "verdict": "Holm-adjusted p < 0.05 -> Supported (P4 additionally needs the lower bound of the two-sided 95 % bootstrap interval > -0.05); otherwise Not supported; a prediction using a key that is FWER-not-controlled after round 2 -> EXCLUDED; fewer than R_min = 25 complete rounds -> INCOMPLETE",
        "cut_order_effect": "if cells are dropped by the cut order, P3-P5 use all remaining cells and P1/P2 the remaining STG amplitudes; recorded in predictions.json (cells)",
    }
    rules = {
        "eeg_default": "EEG readout, all cells pooled: the RSA variant (M1 or M2d) with more clean eu10 detections; tie -> smaller median peak error over its clean detections; exact tie on both -> reported as 'tie'",
        "per_head_directions": "descriptive: the P1-P5 comparisons on each head's own subject maps (direction = sign of the discordant-pair difference; P3 median paired spread difference; P4 also rate(JOINT) - rate(EEG))",
        "chance_rates": "per source key x site: share of validation nulls (n0500-n0999) with >= 1 significant cluster peak within 10 mm (Euclidean) of the site's patch union under the key's final threshold, with 95 % Clopper-Pearson CI",
        "secondary_descriptive": "F / U1 / M1 per readout; site x readout; late fusion (LF|M1); U2; sensor arm incl. EEG 32/16; every criterion and four-outcome table per key x cell (summary.json)",
    }
    seeds = {
        "production": "numpy default_rng(SeedSequence([20261204, crc32('q2mod') & 0x7FFFFFFF, kind, cell_idx, r, head_number])); kind: null 0, signal 1, smoke 2, timing 3; null cell_idx 0, r = null index; head_number = digits of the head id (E1 -> 1)",
        "uniqueness": "fixed-length entropy words: distinct for every (kind, cell, r, head) (unit-tested)",
        "qc": "bit-identity QC uses the v3 seeds simlib.common.rng_for('signal', modality, cell_key, r, head)",
        "p4_bootstrap": "v3 simlib.common.rng_for('q2mod', 'P4_bootstrap')",
        "example_E1_signal_cell0_r0": Q.q2_seed("signal", 0, 0, "E1"),
    }
    expb = {
        "definitions": expB.__doc__,
        "outputs": {str(p): md5_file(p) for p in [RESULTS / "expB_physics.json", RESULTS / "expB_maps.npz",
                                                  RESULTS / "expB_check_v3_psf_prediction.json"] + [CACHE / f"expB_head_{s}.npz" for s in HEADS]},
        "qc_gates": eb["qc"]["gates"], "check_v3_psf_prediction_identical": eb3["all_identical"],
        "note": "deterministic, descriptive; computed after its own QC (no nulls)",
    }
    qc = {
        "cache_gates": {"file": str(RESULTS / "QC_cache_gates.json"), "md5": md5_file(RESULTS / "QC_cache_gates.json"),
                        "all_pass": qc_cache["all_cache_gates_pass"], "per_head": qc_cache["heads"]},
        "bit_identity": {"file": str(RESULTS / "QC_identity.json"), "md5": md5_file(RESULTS / "QC_identity.json"),
                         "n_checks": qc_id["n_checks"], "failed": qc_id["failed"], "all_pass": qc_id["all_pass"]},
        "unit_tests": {"file": str(RESULTS / "unit_tests.json"), "md5": md5_file(RESULTS / "unit_tests.json"),
                       "n_tests": ut["n_tests"], "n_fail": ut["n_fail"]},
        "smoke": {"file": str(RESULTS / "smoke_eval_timing.json"), "md5": md5_file(RESULTS / "smoke_eval_timing.json"),
                  "checks": sm["checks"], "all_pass": sm["all_checks_pass"]},
    }
    run = {
        "launch_command": LAUNCH,
        "driver": "code/launch_q2.sh: nulls -> thresholds (exit 3 -> restricted round-2 nulls + thresholds2) -> grid in blocks of 10 rounds -> evaluate_q2.py all; sleep 180 s between steps; every compute step under nice -n 10; worker cap 8 (halved by the v3 rule when the 1-min load > 26 or free memory < 40 %)",
        "status_files": "status/RUNNING_<step> at start, status/DONE_<step> ('exit <code> end <UTC>'); master status/DONE_ALL ('exit <code> end <UTC> <message>'); status/RUNNING_ALL while the driver runs",
        "logs": "logs/<step>.log (joblib progress lines), logs/launch_q2.log",
        "graceful_stop": "touch status/STOP_AFTER_BLOCK -> the driver stops after the current grid block and evaluates the complete rounds (cut order step 1)",
        "cut_order_options": "Q2_R_HI (last round), Q2_DROP_SITES=IFG, Q2_DROP_AMPS=A1 (environment of the driver)",
        "every_step_checks_freeze": "run_q2.py null/grid and evaluate_q2.py (production) refuse to run if any code, v3 code or input md5 differs from this appendix or a code file is added",
        "monitor_suggestion": "alert on DONE_* with a non-zero exit, on no new file in null/ or runs/ for 30 min while RUNNING_* exists, and on 'WORKERS HALVED' in logs/*.log",
        "launch_order": "Experiment A may launch before the story-data Experiment C (lead decision D5; C takes about 1 min and is scheduled around A)",
    }
    inputs = [CACHE / f"q2_head_{s}.npz" for s in HEADS] + [CACHE / "q2_group.npz", CACHE / "q2_group.json", Q.STORY_SUBSETS_FILE] + \
             [V3_CACHE / f"hm_{s}_{m}.npz" for s in HEADS for m in ("meg", "eeg")] + \
             [V3_CACHE / "group.npz", V3_CACHE / "fsbase.npz", V3_RESULTS / "snr_levels.json", V3_CODE / "groupb_metrics.py"]
    appendix = {
        "id": "DV-B13 (Experiment A: paired MEG / EEG / joint / MEG x2 / EEG x2 simulation) + DV-B14 (Experiment B: noise-free physics maps)",
        "frozen_utc": utcnow(),
        "frozen_before": "any null or grid realisation (checked: null/ and runs/ hold no output)",
        "plan": {"path": a.plan_path, "md5": a.plan_md5, "sections": "0, 1.3, 1.6, 1.7, 3 (Experiment A design, frozen content)"},
        "folder": str(Q2),
        "design_A": design, "inference_A": inference, "scoring_A": scoring, "predictions_A": predictions, "rules_A": rules,
        "lead_decisions_before_freeze": {
            "D1": "EEG generation gain matched to the default-conductivity total power (EEG_GEN_GAIN_MATCH on)",
            "D2": "P4 bound = the lower bound of the two-sided 95 % bootstrap interval (2.5th percentile)",
            "D3": "x2 readouts as defined in the plan (shared source and background, independent sensor noise); P5 rationale and the measured x2 SNR gain recorded",
            "D4": "4-head truth regions are the preset companion's regions; the main criterion is the 10 mm per-cluster rule",
            "D5": "A may launch before C",
            "superseded_appendix": "logs/superseded/appendix_c37f7faa/ (md5 c37f7faa46c29400974e15312ff4666c, frozen 2026-12-07T22:17:32Z with EEG_GEN_GAIN_MATCH off; archived before any null or grid output)"},
        "cut_order": Q.CUT_ORDER, "seeds": seeds, "experiment_B": expb, "qc_before_freeze": qc,
        "timing_projection": sm["timing"], "run": run,
        "freeze": {"code_md5": code_now, "v3_code_md5_read_only": Q.v3_md5(), "inputs_md5": {str(p): md5_file(p) for p in inputs}},
    }
    appendix["provenance"] = Q.provenance(__file__, start=t0, inputs=[RESULTS / "QC_cache_gates.json", RESULTS / "QC_identity.json",
                                                                       RESULTS / "unit_tests.json", RESULTS / "smoke_eval_timing.json",
                                                                       RESULTS / "expB_physics.json"])
    write_json(Q.APPENDIX, appendix)
    m = md5_file(Q.APPENDIX)
    stamp = utcnow()
    Q.APPENDIX.with_name(Q.APPENDIX.name + ".md5").write_text(f"{m}  {Q.APPENDIX.name}  {stamp}\n")
    Q.check_freeze()
    Q.log(f"appendix frozen: md5 {m} at {stamp}")


if __name__ == "__main__":
    main()
