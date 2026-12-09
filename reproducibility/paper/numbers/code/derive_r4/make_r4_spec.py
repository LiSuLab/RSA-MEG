"""Registry batch R4 with R6-m1 (coordinator 2026-12-09): writes local_integrity/code/r4_spec_v4.json, the entry list
layer_R4 of v4_numbers.py builds from. The spec holds key names, source paths, json paths, ops, format hints,
descriptions and a verified_by record per entry, and the R6-m1 annotations: no value. Every value is read later by the
builder from the file named (alias) or recomputed by its op (computation). This script reads the source files only to
find and check the paths (a path must exist; each cross-check pair must agree; the structural facts named in need()
must hold); it types no value.

Families (the coordinator's R4 list): main (within-map rates, Fig 3c range, HuBERT extent); Methods (Q1 MEG U1
blocks, Exp A round-1 block, STG band); span ruling (9 last-window stops); Supplementary (SSS rank, sensor intervals,
Exp C seeds, JOINT|M2d rate and intervals, sign-flip counts, Q1 block cells, G3 interval, Table S3 peak regions, Q1
20 mm criterion); annotations (R6-m1 head lists).

Usage: python3 -I -B make_r4_spec.py          (writes the spec; prints its md5 and the entry count)"""
import hashlib
import json
import re
import sys
import time
from collections import OrderedDict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
OUT = HERE.parent / "r4_spec_v4.json"
sys.path.insert(0, str(HERE.parent))
import v4_numbers as N  # noqa: E402  (ops for the cross-check agreement test; no registry is read or written)

Q2 = "v4/results_remote/v4/sim/q2mod/results"
SUMM, THR_A = f"{Q2}/summary.json", f"{Q2}/thresholds.json"
CHK3C = "v4/results_remote/v4/sim/chk_sim/out/chk_res_fig3c.json"
CMP = "v4/results_remote/v4/checkers_local/CHK-SIM/chk_res_compare.json"
APPX_A = "v4/results_remote/v4/sim/q2mod/APPENDIX_DV-B13_B14.json"
B15 = "v4/results_remote/v4/sim/q1_v4/APPENDIX_DV-B15.json"
THR = {"meg": "v3/results_remote/sim/thresholds_meg.json", "eeg": "v3/results_remote/sim/thresholds_eeg.json"}
THR_M1 = "v3/results_remote/sim/thresholds_meg_round1.json"
G3REP = "v3/results_remote/sim_qc/REPORT_SIM_G3.json"
HUB = "v3/results_remote/real/models/d8/C_hubert_features.json"
SIMCFG = "v3/repo_release/v3/sim/code/sim_config.json"
HMF = "v3/results_remote/sim_qc/METHODS_FACTS_HM.json"
B0 = "v3/results_remote/sim/B0_inventory.json"
SENS = "v3/results_remote/sim/sensor_detection_{}.json"
C16 = "v4/results_remote/v4/real/q2mod/results/c16/group_c16.json"
APPX_C = "v4/results_remote/v4/real/q2mod/APPENDIX_DV-C16_C17.json"
CHKR1 = "v4/results_remote/v4/checkers_local/CHK-REAL/chkR1_c16_recompute.json"
CHKR2B = "v4/results_remote/v4/checkers_local/CHK-REAL/chkR2b_e17_clusters_all_st.json"
DER = "v4/local_integrity/derived_r4"
DK, HSEG = f"{DER}/dk_regions_en.json", f"{DER}/hubert_segment.json"
DLOC = "v4/local_integrity/code/derive_r4/derive_r4_local.py"
CHECK_SIM_MD = "CHECK_SIM.md 0a47dd86"
FILE_PAT = {"pattern": r"^n(\d+)\.npz$", "part": "text", "width": 4}

# verified_by records (one per family; each names the check, not a value)
VB_EXPA = ("expA rule: summary.json / predictions.json / thresholds.json are CHK-SIM recomputed files (lead "
           "2026-12-08, " + CHECK_SIM_MD + "), build --A-verified")
VB_CP = ("op clopper_pearson: exact interval, equal to the scipy intervals stored in the v3 / v4 threshold and "
         "sensor files within 1e-9 (test_v4_numbers TestR4Ops)")


def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def absp(r):
    return ROOT / r


INPUTS = OrderedDict()
_cache = {}


def J(r):
    if r not in _cache:
        INPUTS[r] = md5(absp(r))
        _cache[r] = json.load(open(absp(r), encoding="utf-8"))
    return _cache[r]


def at(r, jp):
    o = J(r)
    for x in jp:
        o = o[x]
    return o


def need(c, msg):
    if not c:
        raise SystemExit("make_r4_spec: " + msg)


def comp_value(op, inputs, param=None):
    c = {"op": op, "inputs": [{"file": str(absp(f)), "json_path": list(p)} for f, p in inputs]}
    if param is not None:
        c["param"] = param
    return N.compute_value(c)


ENTRIES, KEYS = [], set()


def ent(key, layer, kind, item, desc, vby, file=None, jp=None, op=None, inputs=None, param=None, hint=None, xc=None,
        v3_original=None, derived_by=None):
    need(key not in KEYS, f"duplicate key {key}")
    KEYS.add(key)
    e = OrderedDict(key=key, layer=layer, kind=kind)
    if file is not None:
        v = at(file, jp)
        e["file"], e["json_path"] = file, list(jp)
    else:
        v = comp_value(op, inputs, param)
        e["op"], e["inputs"] = op, [[f, list(p)] for f, p in inputs]
        if param is not None:
            e["param"] = param
    if hint is not None:
        e["hint"] = hint
    e["description"] = desc
    e["item"] = item
    e["verified_by"] = vby
    if xc is not None:  # (file, json_path, role[, rel_tol]) or {"op", "inputs", "param", "role"[, "rel_tol"]}
        if isinstance(xc, dict):
            w = comp_value(xc["op"], xc["inputs"], xc.get("param"))
            x = OrderedDict(op=xc["op"], inputs=[[f, list(p)] for f, p in xc["inputs"]])
            if xc.get("param") is not None:
                x["param"] = xc["param"]
            x["role"] = xc["role"]
            tol = xc.get("rel_tol")
        else:
            w = at(xc[0], xc[1])
            x = OrderedDict(file=xc[0], json_path=list(xc[1]), role=xc[2])
            tol = xc[3] if len(xc) > 3 else None
        if tol:
            x["rel_tol"] = tol
        same = abs(w - v) <= tol * max(abs(w), abs(v)) if tol else w == v
        need(same, f"{key}: cross-check differs ({v!r} vs {w!r})")
        e["crosscheck"] = x
    if v3_original:
        e["v3_original"] = v3_original
    if derived_by:
        e["derived_by"] = derived_by
    ENTRIES.append(e)
    return key


# ============================================================================================ main text
def section_main():
    rows = J(CMP)["rows"]
    for R, M, code in (("MEG", "U1", "pure_pattern"), ("EEG", "U1", "pure_pattern"), ("EEG", "M1", "uniform"),
                       ("MEG", "M1", "uniform")):
        cells = [(SUMM, ["source", f"{R}|{M}", "per_cell", f"STG-15_{code}_A{a}", "eu10", "n_detected"])
                 for a in (1, 2, 4)]
        # CHK-PIPE r7 R7-m2: the denominator is the realisations of the same three cells (summary.json per_cell n)
        sizes = [(SUMM, ["source", f"{R}|{M}", "per_cell", f"STG-15_{code}_A{a}", "n"]) for a in (1, 2, 4)]
        xc = None
        if M == "M1":  # CHK-SIM's recount of the M1 cells (chk_res_fig3c P4_P5_all_cells): detected = true +/- false
            pc = ["groups", "P4_P5_all_cells", f"{R}|M1", "per_cell"]
            outs = ("only_true", "true_plus_false", "only_false", "none")
            for a, sz in zip((1, 2, 4), sizes):
                need(sum(at(CHK3C, pc + [f"STG-15_{code}_A{a}", o]) for o in outs) == at(*sz),
                     f"{R}|M1 STG-15_{code}_A{a}: the recount's four outcomes do not sum to summary.json n")
            xc = {"op": "sum_ratio", "param": {"n_num": 6}, "role": "CHK-SIM chk_res_fig3c.json recount of the same "
                  "cells (only_true + true_plus_false per amplitude) over the recount's realisations of the same "
                  "cells (all four outcomes)",
                  "inputs": [(CHK3C, pc + [f"STG-15_{code}_A{a}", o]) for a in (1, 2, 4)
                             for o in ("only_true", "true_plus_false")] +
                            [(CHK3C, pc + [f"STG-15_{code}_A{a}", o]) for a in (1, 2, 4) for o in outs]}
        ent(f"expA.derived.STG15.{R}~{M}.{code}.rate_eu10", "expA_r4", "result", "R4 main Q2-02",
            f"Exp A within-map eu10 detection rate of the STG-15 {code} cells, {R} {M} map: detected realisations "
            f"summed over amplitudes A1, A2, A4 / the realisations of the same three cells (summary.json per_cell n) "
            f"(MAIN_RULING_r4 Q2-02)",
            VB_EXPA + ("; cross-checked against CHK-SIM's recount" if xc else ""),
            op="sum_ratio", inputs=cells + sizes, param={"n_num": 3}, hint=".1%", xc=xc)
    maps = [(r, m) for r in ("MEG", "EEG", "JOINT", "MEG2", "EEG2") for m in ("M1", "M2d") if (r, m) != ("JOINT", "M2d")]
    ins = [(THR_A, ["fwer_validation", f"{r}|{m}", "fwer"]) for r, m in maps]
    xins = []
    for r, m in maps:
        idx = [i for i, row in enumerate(rows) if row["item"].startswith(f"{r}|{m} final:")]
        need(len(idx) == 1, f"CHK-SIM row for {r}|{m}")
        xins.append((CMP, ["rows", idx[0], "recomputed", 3]))
    for b in ("min", "max"):
        ent(f"expA.fig3c.fwer.excl_JOINT~M2d.{b}", "expA_r4", "result", "R4 main Fig 3c legend",
            f"{b} of the realised family-wise error of the Fig 3c maps (MEG, EEG, JOINT, MEG2, EEG2 x M1, M2d) except "
            "JOINT M2d (its own sentence): thresholds.json fwer_validation", VB_EXPA + "; cross-checked against "
            "CHK-SIM's recomputed FWER of the same nine maps", op=b, inputs=ins, hint=".1%",
            xc={"op": b, "inputs": xins, "role": "CHK-SIM chk_res_compare.json rows (recomputed FWER per map)"})
    ent("v3ref.models.hubert.segment_post_onset_s", "v3ref_r4", "design", "R4 main R8-03",
        "HuBERT input extent past each onset (s): the frozen v3 feature record's segment text 'onset-8 s .. onset+4 s'",
        "v3 frozen record (read-only); cross-checked against the extraction code line (derived_r4/hubert_segment.json, "
        "code md5 = the record's script_md5)", op="regex", inputs=[(HUB, ["segment"])],
        param={"pattern": r"onset\+(\d+) s", "group": 1, "type": "int"}, hint="d",
        xc=(HSEG, ["values", "post_onset_s"], "the v3 extraction code d8_extract_hubert.py, segment-end line "
            "(derive_r4_local.py)"))


# ============================================================================================ Methods
def section_methods():
    t1, tm = J(THR_M1), J(THR["meg"])
    need("MNE|U1|20" in tm["round2_keys"], "MNE|U1|20 is not a round-2 key")
    need(tm["fwer_validation"]["MNE|U1|20"]["round"] == 2, "MNE|U1|20 final round is not 2")
    ent("q1v4.fwer.meg.MNE.U1.20.round1_block", "q1v4_r4", "design", "R4 Methods METH-07; S7",
        "Q1 MEG MNE U1 (20 mm): round-1 validation block (the round-1 threshold file's validation_files)",
        "the round-1 threshold file's own file list (v3, read-only), op file_block as for the q1v4.fwer.*.block keys; "
        "cross-checked against the G3 report's block name for the same round-1 validation",
        op="file_block", inputs=[(THR_M1, ["validation_files"])], param=FILE_PAT, hint="range",
        xc={"op": "regex", "inputs": [(G3REP, ["null_fwer_primary", "meg_U1_round2", "final_thr_exceed_on_n0500_0999"])],
            "param": {"pattern": r"n(\d{4})_(\d{4})$", "type": "template", "template": "n{0}-n{1}", "on": "key"},
            "role": "v3 G3 report (REPORT_SIM_G3.json): the round-1 validation block named in its key"})
    for i in (0, 1):
        ent(f"q1v4.fwer.meg.MNE.U1.20.round2_calibration_block{i + 1}", "q1v4_r4", "design", "R4 Methods; SM4-01; S7-03",
            f"Q1 MEG MNE U1 (20 mm), recalibrated in round 2: calibration block {i + 1} of 2 (thresholds_meg.json "
            "calibration_files_round2, split into its runs of consecutive null files)",
            "the threshold file's own round-2 calibration list (v3, read-only), op file_run; cross-checked against the "
            "round-2 rule text of the same file", op="file_run", inputs=[(THR["meg"], ["calibration_files_round2"])],
            param={"pattern": r"^n(\d+)\.npz$", "run": i, "part": "text", "width": 4}, hint="range",
            xc={"op": "regex", "inputs": [(THR["meg"], ["round2_rule"])],
                "param": {"pattern": r"calibration = (n\d{4})-(n\d{4}) \+ (n\d{4})-(n\d{4})\)", "type": "template",
                          "template": "{0}-{1}" if i == 0 else "{2}-{3}"},
                "role": "thresholds_meg.json round2_rule text"})
    need(comp_value("file_run", [(THR["meg"], ["calibration_files_round2"])],
                    {"pattern": r"^n(\d+)\.npz$", "run": 0, "part": "n_runs"}) == 2, "round-2 calibration runs != 2")
    ent("expA.design.nulls.round1.validation_block", "expA_r4", "design", "R4 Methods METH-09 (JOINT|M2d round 1, "
        "Table S12 chance rates)",
        "Exp A round-1 validation null block (frozen appendix inference_A.nulls.round1)",
        "frozen appendix APPENDIX_DV-B13_B14.json, same source and pattern as the expA.fwer.*.block keys; cross-checked "
        "against the Exp A run's own validation_files (thresholds.json)", op="regex",
        inputs=[(APPX_A, ["inference_A", "nulls", "round1"])],
        param={"pattern": r"validation (n\d{4}-n\d{4})", "group": 1, "type": "text"}, hint="range",
        xc={"op": "file_block", "inputs": [(THR_A, ["validation_files"])], "param": FILE_PAT,
            "role": "Exp A thresholds.json validation_files"})
    need("np.abs(gen_xyz[cand, 1] - ymid) <= sc[\"ap_band_mm\"]" in
         (ROOT / "v3/repo_release/v3/sim/code/build_cache.py").read_text(encoding="utf-8"),
         "build_cache.py no longer uses ap_band_mm as a half-width")
    ent("v3ref.sim.sites.STG.ap_band_halfwidth_mm", "v3ref_r4", "design", "R4 Methods METH-02",
        "STG site band: half-width (mm) about the label's anterior-posterior midpoint (v3 sim_config.json "
        "sites.STG.ap_band_mm; build_cache.py keeps |y - y_mid| <= ap_band_mm)",
        "v3 simulation config (read-only); the half-width reading is the v3 code line build_cache.py "
        "'np.abs(gen_xyz[cand, 1] - ymid) <= sc[\"ap_band_mm\"]' (asserted by make_r4_spec)",
        file=SIMCFG, jp=["sites", "STG", "ap_band_mm"], hint=".0f")


# ============================================================================================ span ruling
def section_span():
    for M in ("M1", "M2d", "M2e"):
        for it in ("A1", "B1", "A1_minus_B1"):
            t = f"{M}/{it}/spatiotemporal"
            need(len(at(CHKR2B, ["tests", t, "top", 0, "windows_ms"])) == 2, f"{t} windows_ms is not [start, stop]")
            ent(f"expE.c4.{M}.{it}.spatiotemporal.cluster0.t_last_window_stop_ms", "expE_r4", "result",
                "R4 span ruling (SPAN_RULING.md r2 b8bdc707)",
                f"Table S3: end (ms) of the last window of the smallest-p spatiotemporal cluster ({t}); the span runs "
                "from cluster0.t_first_window_start_ms to this value",
                "CHK-REAL chkR2b recomputation (md5-checked local copy), build --E-verified; same path as the "
                "misnamed t_last_window_start_ms key (deny-list)", file=CHKR2B,
                jp=["tests", t, "top", 0, "windows_ms", 1], hint="d")


# ============================================================================================ Supplementary
def section_supp():
    hm = J(HMF)["per_head"]
    heads = sorted(k[:-4] for k in hm if k.endswith("_meg"))
    subj = J(B0)["subjects"]
    for h in heads:
        need(hm[h + "_meg"]["rank"] == subj[h]["meg"]["maxfilter"][0]["sss_nfree"], f"{h}: rank != sss_nfree")
    need(sorted(s for s, v in subj.items() if (v.get("meg") or {}).get("maxfilter")) == heads, "MEG head sets differ")
    for b in ("min", "max"):
        ent(f"v3ref.hm.meg.noise_cov_rank.{b}", "v3ref_r4", "result", "R4 SM1-01",
            f"{b} over the {len(heads)} MEG head models of the noise-covariance rank (METHODS_FACTS_HM per_head *_meg); "
            "equals the number of internal SSS components each recording kept (B0_inventory maxfilter sss_nfree)",
            "cross-checked against the SSS components retained per recording (B0_inventory.json, the same heads; "
            "per-head equality asserted by make_r4_spec)", op=b,
            inputs=[(HMF, ["per_head", h + "_meg", "rank"]) for h in heads], hint="d",
            xc={"op": b, "inputs": [(B0, ["subjects", h, "meg", "maxfilter", 0, "sss_nfree"]) for h in heads],
                "role": "B0_inventory.json maxfilter sss_nfree of the same heads"})
    for mod, arm in (("meg", "U1ch_max"), ("eeg", "U1ch_max"), ("eeg", "CN_true_group")):
        f = SENS.format(mod)
        rec = ["validation", f"sensor|{arm}"]
        for j, b in enumerate(("lo", "hi")):
            ent(f"v3ref.sensor.{mod}.{arm}.ci_{b}", "v3ref_r4", "result", "R4 SM4-06",
                f"Q1 sensor-level realised FWER, {mod.upper()} sensor|{arm}: {b} end of the 95% Clopper-Pearson "
                "interval (v3 sensor_detection file)",
                "v3 result file (read-only); cross-checked by the stdlib Clopper-Pearson recomputation from the same "
                "record's n_exceed and n_validation (rel. tol 1e-9)", file=f, jp=rec + ["ci95_clopper_pearson", j],
                hint=".1%", v3_original=f"num:results_remote/sim/sensor_detection_{mod}.json:validation/sensor|{arm}/"
                                        f"ci95_clopper_pearson/{j}",
                xc={"op": "clopper_pearson", "inputs": [(f, rec + ["n_exceed"]), (f, rec + ["n_validation"])],
                    "param": {"bound": b}, "role": "stdlib Clopper-Pearson from the record's counts", "rel_tol": 1e-9})
    for arm in ("fusion", "eeg"):
        ent(f"expC.group.seeds.{arm}", "expC_r4", "design", "R4 SM18-01",
            f"Exp C percentile-bootstrap seed of the {arm} group analysis (group_c16.json seeds)",
            "build --C-verified; cross-checked against the frozen appendix APPENDIX_DV-C16_C17.json "
            "experiment_C.group.seeds", file=C16, jp=["seeds", arm], hint="d",
            xc=(APPX_C, ["experiment_C", "group", "seeds", arm], "frozen appendix seed"))
    blocks = J(CMP)["joint_m2d_blocks"]
    need(len(blocks) == 4, "joint_m2d_blocks")
    need(at(THR_A, ["validation_files"])[0] == "n0500.npz" and len(at(THR_A, ["validation_files"])) ==
         at(THR_A, ["n_validation"]), "Exp A round-1 validation block is not n0500 + n_validation files")
    k2, n_val, n_val2 = (CMP, ["joint_m2d_blocks", 1]), (THR_A, ["n_validation"]), (THR_A, ["n_validation_round2"])
    k4 = (CMP, ["joint_m2d_blocks", 3])
    ent("chk.sim.joint_m2d.final_thr.block2.n", "chk_r4", "checker", "R4 S5-04",
        "JOINT|M2d under the final threshold: size of block 2 (n0500-n0999, the Exp A round-1 validation block)",
        "Exp A run record (thresholds.json n_validation; the block is its validation_files, asserted)",
        file=THR_A, jp=["n_validation"], hint="d")
    ent("chk.sim.joint_m2d.final_thr.block2.fwer", "chk_r4", "checker", "R4 S5-04",
        "JOINT|M2d under the final threshold: exceedance rate on block 2 (n0500-n0999), CHK-SIM count / block size",
        "CHK-SIM count (chk_res_compare.json joint_m2d_blocks) over the Exp A block size", op="div",
        inputs=[k2, n_val], hint=".1%")
    for b in ("lo", "hi"):
        ent(f"chk.sim.joint_m2d.final_thr.block2.ci_{b}", "chk_r4", "checker", "R4 S5-04",
            f"JOINT|M2d under the final threshold on block 2 (n0500-n0999): {b} end of the 95% Clopper-Pearson interval",
            VB_CP + "; counts from CHK-SIM chk_res_compare.json and thresholds.json", op="clopper_pearson",
            inputs=[k2, n_val], param={"bound": b}, hint=".1%")
    for b in ("lo", "hi"):
        ent(f"chk.sim.joint_m2d.final_thr.noncalibration_1000.ci_{b}", "chk_r4", "checker", "R4 S5-04",
            f"JOINT|M2d under the final threshold on both validation blocks (n0500-n0999 and n1500-n1999): {b} end of "
            "the 95% Clopper-Pearson interval of the pooled count", VB_CP + "; counts from CHK-SIM chk_res_compare.json "
            "(blocks 2 and 4) and thresholds.json (n_validation + n_validation_round2)", op="clopper_pearson",
            inputs=[k2, k4, n_val, n_val2], param={"bound": b, "n_num": 2}, hint=".1%")
    c16 = J(C16)
    for fam, part, chk_part in (("fusion", "arms", "arms"), ("fusion", "differences", "differences"),
                                ("eeg_subsets", "arms", "arms"), ("eeg_subsets", "differences", "differences")):
        for name, rec in c16[fam][part].items():
            pk = [k for k in rec if k.startswith("signflip_p_")]
            need(len(pk) == 1, f"{fam}/{part}/{name}: one sign-flip p")
            kname = name.replace("-", "_minus_")
            ent(f"expC.{fam}.{kname}.signflip_k", "expC_r4", "result", "R4 S6-02",
                f"Exp C {fam} {name}: exact sign-flip count k of the descriptive p = k / n_signs (p x n_signs)",
                "op mul_int (whole-number check) on the recorded p and n_signs, build --C-verified; cross-checked "
                "against CHK-REAL's independent recomputation (chkR1_c16_recompute.json)", op="mul_int",
                inputs=[(C16, [fam, part, name, pk[0]]), (C16, [fam, part, name, "n_signs"])], hint="d",
                xc={"op": "mul_int", "inputs": [(CHKR1, ["group", fam, chk_part, name, "signflip_p"]),
                                                (CHKR1, ["group", fam, chk_part, name, "n_signs"])],
                    "role": "CHK-REAL chkR1_c16_recompute.json signflip_p x n_signs"})
    for mod in ("meg", "eeg"):
        t = J(THR[mod])
        vf = t["validation_files"]
        for inv, cells in (("MNE", ("U1rep2", "M2rep2", "U2mis", "M1mis", "M2mis", "M2dmis", "M2emis")),
                           ("dSPM", ("U1rep2", "M1rep2"))):
            for c in cells:
                rec = t["fwer_validation"][f"{inv}|{c}|20"]
                need(rec["round"] == 1, f"{mod} {inv}|{c}|20 is not a round-1 key")
                xc = ({"op": "regex", "inputs": [(G3REP, ["null_fwer_primary",
                                                          "meg_dSPM_U1_threshold_round1_fwer_n0500_0999"])],
                       "param": {"pattern": r"n(\d{4})_(\d{4})$", "type": "template", "template": "n{0}-n{1}",
                                 "on": "key"}, "role": "v3 G3 report: the MEG round-1 validation block"}
                      if mod == "meg" else
                      ("v4/results_remote/v4/checkers_local/CHK-PIPE/eeg_block_confirm.json", ["block"],
                       "CHK-PIPE eeg_block_confirm.json (EEG validation block, shared by every EEG map)"))
                ent(f"q1v4.fwer.{mod}.{inv}.{c}.20.block", "q1v4_r4", "design", "R4 S7-02",
                    f"Q1 {mod.upper()} {inv} {c} (20 mm, round 1): final validation null block (thresholds_{mod}.json "
                    "validation_files)", "the threshold file's own file list (v3, read-only), op file_block as for the "
                    "existing q1v4.fwer.*.block keys (round 1 asserted); cross-checked as the M1rep2 block keys",
                    op="file_block", inputs=[(THR[mod], ["validation_files"])], param=FILE_PAT, hint="range", xc=xc)
        need(vf[0] == "n0500.npz", f"{mod} validation_files start")
    g3k = (G3REP, ["null_fwer_primary", "meg_U1_round2", "block_exceed_final_thr", "n0500-0999"])
    need(at(THR["meg"], ["validation_files"])[0] == "n0500.npz" and at(THR["meg"], ["validation_files"])[-1] ==
         "n0999.npz" and len(at(THR["meg"], ["validation_files"])) == at(THR["meg"], ["n_validation"]),
         "thresholds_meg.json n_validation is not the size of block n0500-n0999")
    for b in ("lo", "hi"):
        ent(f"v3ref.g3.meg_U1_round2.final_thr_noncalibration.block1.ci_{b}", "v3ref_r4", "result", "R4 S7-04",
            f"v3 G3: MEG MNE U1 under the final threshold on block n0500-n0999: {b} end of the 95% Clopper-Pearson "
            "interval (count from REPORT_SIM_G3.json; block size = thresholds_meg.json n_validation, the same block)",
            VB_CP + "; cross-checked from the report's second record of the same count and the round-1 block size",
            op="clopper_pearson", inputs=[g3k, (THR["meg"], ["n_validation"])], param={"bound": b}, hint=".1%",
            xc={"op": "clopper_pearson", "param": {"bound": b}, "rel_tol": 1e-12,
                "inputs": [(G3REP, ["null_fwer_primary", "meg_U1_round2", "final_thr_exceed_on_n0500_0999"]),
                           (THR_M1, ["n_validation"])],
                "role": "REPORT_SIM_G3.json final_thr_exceed_on_n0500_0999 over thresholds_meg_round1.json "
                        "n_validation"})
    dk = J(DK)
    need(dk["twin_of"]["regions_equal"] is True and len(dk["table"]["regions"]) == 34, "dk_regions_en.json table")
    for M in ("M1", "M2d", "M2e"):
        for it in ("A1", "B1", "A1_minus_B1"):
            wins = [t for t in J(CHKR2B)["tests"] if t.startswith(f"{M}/{it}/window_")]
            need(len(wins) == 1, f"{M}/{it}: one window test")
            for test, tk in (("window", wins[0]), ("spatiotemporal", f"{M}/{it}/spatiotemporal")):
                ent(f"expE.c4.{M}.{it}.{test}.cluster0.peak_region", "expE_r4", "result", "R4 S3",
                    f"Table S3: the peak vertex's Desikan-Killiany region and hemisphere in words ({tk}; the label "
                    "of cluster0.peak_label through derived_r4/dk_regions_en.json)",
                    "label from CHK-REAL chkR2b (md5-checked local copy), build --E-verified; words from the English "
                    "Desikan-Killiany table (twin of explainer DK_REGIONS, same 34 regions); English names reviewed by "
                    "CHK-PIPE r7 (CHECK_PIPE_r7.md)",
                    op="label_lookup", inputs=[(CHKR2B, ["tests", tk, "top", 0, "peak", "label"]), (DK, ["table"])],
                    hint="s", derived_by=DLOC)
    ent("q1v4.design.criteria.eu20.true_le_mm", "q1v4_r4", "design", "R4 Table S11 (CHECK_SUPP_TEXT_r1 B8)",
        "Q1 strongest-peak criterion eu20: true when the strongest peak lies at most this many mm (Euclidean) from the "
        "patch (APPENDIX_DV-B15.json definitions.eu20_strongest_peak)",
        "frozen Q1 appendix (read-only), op regex on its definition text; cross-checked against the Exp A appendix's "
        "eu20 criterion (same radius)", op="regex", inputs=[(B15, ["definitions", "eu20_strongest_peak"])],
        param={"pattern": r"ple_eu <= (\d+)(?:\.0+)? mm", "group": 1, "type": "int"}, hint="d",
        xc=(APPX_A, ["scoring_A", "criteria", "eu20", "true_le"], "Exp A appendix eu20 true_le (mm)"))


ANNOT = [OrderedDict(key=f"expA.perhead.direction.{k}.heads", verified_by="CHK-PIPE r6 recompute (CHECK_PIPE_r6.md "
                     "71ba5dd4)", item="R6-m1")
         for k in ("P3.EEG_lt_MEG", "P3.EEG_gt_MEG", "P5.JOINT_gt_both", "P5.not_JOINT_gt_both")]


def main():
    section_main()
    section_methods()
    section_span()
    section_supp()
    me = Path(__file__).resolve()
    spec = OrderedDict(schema="v4-r4-spec-1",
                       description="Registry batch R4 with R6-m1 (coordinator 2026-12-09): entries and annotations for "
                                   "layer_R4 of v4_numbers.py. Written by make_r4_spec.py; values are read or "
                                   "recomputed by the builder.",
                       provenance=OrderedDict(script=str(me.relative_to(ROOT)), script_md5=md5(me),
                                              inputs_md5=INPUTS,
                                              utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())),
                       entries=ENTRIES, annotations=ANNOT)
    tmp = OUT.with_suffix(".part")
    tmp.write_text(json.dumps(spec, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(OUT)
    print("r4_spec_v4.json", md5(OUT), len(ENTRIES), "entries,", len(ANNOT), "annotations")


if __name__ == "__main__":
    sys.exit(main())
