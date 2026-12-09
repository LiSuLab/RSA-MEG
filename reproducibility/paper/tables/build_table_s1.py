"""build_table_s1.py -- Supplementary Table S1 (participant inclusion, E1-E20) for the v3 Methods (W-M, 2026-12-06).

Implements SYNTHESIS_METHODS_v3.md section 7C. Standard library only. Every cell is read from a registered result file
(v3/results_remote/**/*.json or .csv); no number is typed in. A cell the records do not hold says "not built",
"not reached" or an em dash, never 0. Writes supp_table_S1.md and supp_table_S1.json (every cell with its sources).

Usage: python3 build_table_s1.py [--outdir DIR]
"""
import argparse
import csv
import glob
import hashlib
import json
import sys
from pathlib import Path

V3 = Path((__import__("os").environ["RSA_MEEG_NUMBERS_ROOT"] + "/v3"))
OUTDIR = V3 / "manuscript" / "methods"
R = "results_remote/"
CU = R + "cohort_upstream/"
F20 = CU + "full20_modality_diagnostic_readonly_summary.json"
CPB = CU + "cohort_playbacks.json"
PID = CU + "participant_inclusion_documentary.json"
MAN = CU + "stage1_cohort_operators_manifest.csv"
E1B = CU + "E1_bem_nesting_diagnostic.json"
MDF = CU + "cohort_md_facts.json"
PREP = CU + "cohort_preproc_settings.json"
AUD = CU + "operator_audits/*.json"
GS = R + "real/group/group_sensor.json"
GSRC = R + "real/group/group_source.json"
COH = R + "sim_qc/METHODS_FACTS_COHORT.json"
REPS = R + "sim_qc/METHODS_FACTS_REPS.json"
EX = R + "sim_qc/METHODS_FACTS_EXTRA.json"
HM = R + "sim_qc/METHODS_FACTS_HM.json"
B0 = R + "sim/B0_inventory.json"
DASH = "—"
NOT_BUILT = "not built"
NOT_REACHED = "not reached"

_cache, _md5 = {}, {}


def load(rel):
    if rel not in _cache:
        p = V3 / rel
        _md5[rel] = hashlib.md5(p.read_bytes()).hexdigest()
        if rel.endswith(".csv"):
            with open(p, newline="") as f:
                _cache[rel] = list(csv.DictReader(f))
        else:
            with open(p) as f:
                _cache[rel] = json.load(f)
    return _cache[rel]


def src(rel, *path):
    return {"file": rel, "path": "/".join(str(k) for k in path)}


def runs_str(pairs):
    """'run1:54;run2:14' -> list of (run, int)"""
    out = []
    for item in [x for x in pairs.split(";") if x]:
        run, v = item.split(":")
        out.append((run, int(v)))
    return out


def fmt_sci(v):
    s = f"{v:.1e}"
    mant, exp = s.split("e")
    sup = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")
    return f"{mant} × 10{str(int(exp)).translate(sup)}"


def build():
    checks = []
    f20 = load(F20)
    subjects = sorted({r["subject"] for r in f20["run_rows"]}, key=lambda s: int(s[1:]))
    checks.append(("20 participants in full20 run_rows", len(subjects) == f20["subjects"]))
    cpb = load(CPB)["per_subject"]
    pid = load(PID)
    meg_rec = {r["subject"]: (i, r) for i, r in enumerate(pid["MEG_records_exact"])}
    eeg_rows = {(r["subject"], r["mode"]): (i, r) for i, r in enumerate(pid["EEG_all20_mask_diagnostic_rows"])}
    man = {r["subject"]: (i, r) for i, r in enumerate(load(MAN))}
    bg_min = load(PREP)["common"][1]
    checks.append(("background minimum identical in all configs", load(PREP)["all_identical_reject_and_bg_minimum"] is True))
    e1b = load(E1B)
    mdf = load(MDF)
    auds = sorted(glob.glob(str(V3 / AUD)))
    aud_by = {}
    for a in auds:
        rel = str(Path(a).relative_to(V3))
        d = load(rel)
        aud_by.setdefault(d["subject"], []).append(rel)
    gs = load(GS)
    meg_sens, eeg_sens = set(gs["meg_subjects"]), set(gs["eeg_subjects"])
    coh = load(COH)
    meg_src = set(coh["summary"]["meg_source_listeners"])
    eeg_src_key = "shrunk/HG/A1"
    eeg_src = set(load(GSRC)["eeg_source_estimation"][eeg_src_key]["subjects"])
    hm_keys = set(load(HM)["per_head"])
    vg = load(B0)["virtual_groups"]
    checks.append(("HM per_head keys = B0 virtual groups",
                   hm_keys == {f"{s}_meg" for s in vg["meg"]} | {f"{s}_eeg" for s in vg["eeg"]}))
    reps = load(REPS)["members"]
    story = set(load(EX)["story_cohort"]["members"])
    checks.append(("story cohort = union of the screens", story == meg_src | eeg_sens))

    rows = []
    for s in subjects:
        cells = {}
        # runs and valid playbacks
        rr = {m: [r for r in f20["run_rows"] if r["subject"] == s and r["mode"] == m] for m in ("shared", "MEG_only")}
        idx = {m: [i for i, r in enumerate(f20["run_rows"]) if r["subject"] == s and r["mode"] == m] for m in ("shared", "MEG_only")}
        cells["runs"] = (str(len(rr["shared"])), [src(F20, "run_rows", i, "run") for i in idx["shared"]])
        checks.append((f"{s}: run count agrees with cohort_playbacks", len(rr["shared"]) == cpb[s]["n_runs"]))
        pr = cpb[s]["runs"]
        per_run = [len(pr[r["run"]]["included_repeat_indices"]) for r in rr["shared"]]
        checks.append((f"{s}: valid playbacks = sum over runs", sum(per_run) == cpb[s]["n_valid_playbacks"]))
        cells["valid_playbacks"] = (f"{cpb[s]['n_valid_playbacks']} ({'/'.join(map(str, per_run))})",
                                    [src(CPB, "per_subject", s, "n_valid_playbacks")]
                                    + [src(CPB, "per_subject", s, "runs", r["run"], "included_repeat_indices") for r in rr["shared"]])
        # sensor screen (joint rejection, mode 'shared')
        cells["sensor_epochs"] = ("/".join(str(r["retained_epochs"]) for r in rr["shared"]),
                                  [src(F20, "run_rows", i, "retained_epochs") for i in idx["shared"]])
        i_e, er = eeg_rows[(s, "shared")]
        cells["sensor_complete"] = (str(int(er["complete_acquired_run_folds"])),
                                    [src(PID, "EEG_all20_mask_diagnostic_rows", i_e, "complete_acquired_run_folds")])
        checks.append((f"{s}: shared complete runs agree", int(er["complete_acquired_run_folds"]) == sum(r["complete64"] for r in rr["shared"])))
        # MEG source screen: complete runs under the MEG thresholds
        cells["meg_complete"] = (str(sum(r["complete64"] for r in rr["MEG_only"])),
                                 [src(F20, "run_rows", i, "complete64") for i in idx["MEG_only"]])
        i_m, mr = meg_rec[s]
        hist = dict(runs_str(mr["historical_MEG_diagnostic_epochs_by_raw_run"]))
        checks.append((f"{s}: MEG_only retained epochs = PID historical epochs",
                       all(hist[r["run"]] == r["retained_epochs"] for r in rr["MEG_only"])))
        # MEG background and verified runs
        bg = runs_str(mr["original_MEG_background_seconds_by_raw_run"])
        cells["meg_bg"] = ("/".join(str(v) for _, v in bg) if bg else DASH,
                           [src(PID, "MEG_records_exact", i_m, "original_MEG_background_seconds_by_raw_run")])
        ver = [x for x in mr["original_verified_64condition_ge20s_run_ids"].split(";") if x]
        if ver:
            vtxt = ", ".join(ver)
        elif bg and all(v < bg_min for _, v in bg):
            vtxt = "none"
        else:
            vtxt = DASH
        cells["meg_verified"] = (vtxt, [src(PID, "MEG_records_exact", i_m, "original_verified_64condition_ge20s_run_ids"),
                                        src(PREP, "common", 1)])
        # EEG background
        if s == "E1":
            e = mdf["E1_eeg_background_seconds"]
            cells["eeg_bg"] = (f"run1 {e['run1']}, run2 {e['run2']}",
                               [src(MDF, "E1_eeg_background_seconds", "run1"), src(MDF, "E1_eeg_background_seconds", "run2")])
        elif s in pid["EEG_completed"]:
            rec = pid["EEG_completed"][s]["run_records"]
            txt = "; ".join(f"{r['run']} {r['target_background_seconds']:.0f} (training {r['training_seconds']:.0f})" for r in rec)
            cells["eeg_bg"] = (txt, [src(PID, "EEG_completed", s, "run_records", j, k) for j in range(len(rec))
                                     for k in ("target_background_seconds", "training_seconds")])
        else:
            cells["eeg_bg"] = (DASH, [])
        # BEM
        i_b, mb = man[s]
        note = mb["bem_status_note"]
        ico4, dense = mb["ico4_inner_in_outer_skull_outside_vertices"], mb["dense_inner_in_outer_skull_outside_vertices"]
        bsrc = [src(MAN, i_b, "bem_valid"), src(MAN, i_b, "bem_status_note"),
                src(MAN, i_b, "ico4_inner_in_outer_skull_outside_vertices"), src(MAN, i_b, "dense_inner_in_outer_skull_outside_vertices")]
        if note == "mri_available_watershed_not_prebuilt":
            btxt = NOT_BUILT
        elif s == "E1":
            res = {(r["density"], r["inside"]): (j, r) for j, r in enumerate(e1b["results"])}
            jd, rd = res[("dense", "inner_skull")]
            ji, ri = res[("ico4", "inner_skull")]
            btxt = (f"own model failed ({ri['outside_count']} / {rd['outside_count']}); "
                    f"atlas-based model {'passed' if mb['bem_valid'] == 'True' else 'failed'}")
            bsrc += [src(E1B, "results", ji, "outside_count"), src(E1B, "results", jd, "outside_count")]
            checks.append(("E1 note: repaired with atlas watershed", "repaired_with_atlas_watershed" in note))
        elif s == "E13":
            btxt = f"own and atlas-based models failed (atlas: {ico4} / {dense})"
        else:
            status = "passed" if mb["bem_valid"] == "True" else "failed"
            btxt = f"{status} ({ico4} / {dense})"
        cells["bem"] = (btxt, bsrc)
        # numerical audit
        if s in aud_by:
            files = aud_by[s]
            res = [load(f)["saved_gain_inverse_diagnostics"]["relative_Frobenius_residuals"] for f in files]
            mx = max(v for d in res for v in d.values())
            ok = all(load(f)["saved_gain_inverse_diagnostics"]["consistency_closed"] is True for f in files)
            cells["audit"] = (f"{'passed' if ok else 'failed'}, {len(files)} runs (max residual {fmt_sci(mx)})",
                              [src(f, "saved_gain_inverse_diagnostics") for f in files])
        elif s == "E5":
            e = mdf["E5_run1_error_budget"]
            cells["audit"] = (f"run1: budget ratio {e['source_covariance_error_budget_ratio']:.5f} against cap {e['fixed_cap']}; held out",
                              [src(MDF, "E5_run1_error_budget", "source_covariance_error_budget_ratio"),
                               src(MDF, "E5_run1_error_budget", "fixed_cap"), src(MDF, "E5_run1_error_budget", "outcome")])
        else:
            cells["audit"] = (NOT_REACHED, [])
        # membership
        mem = [lab for lab, ok in (("MEG sensor", s in meg_sens), ("EEG sensor", s in eeg_sens),
                                   ("MEG source", s in meg_src), ("EEG source", s in eeg_src)) if ok]
        cells["cohorts"] = (", ".join(mem) if mem else DASH,
                            [src(GS, "meg_subjects"), src(GS, "eeg_subjects"), src(COH, "summary", "meg_source_listeners"),
                             src(GSRC, "eeg_source_estimation", eeg_src_key, "subjects")])
        hm = [m.upper() for m in ("meg", "eeg") if f"{s}_{m}" in hm_keys]
        cells["sim_head"] = (", ".join(hm) if hm else DASH, [src(HM, "per_head")])
        # v3 repetitions per word (min) and source playbacks
        if s in reps:
            rm, re_ = reps[s]["reps_per_word_meg"]["min"], reps[s]["reps_per_word_eeg"]["min"]
            parts = []
            if s in meg_sens:
                parts.append(f"MEG {rm}")
            if s in eeg_sens:
                parts.append(f"EEG {re_}")
            cells["reps_min"] = (", ".join(parts) if parts else DASH,
                                 [src(REPS, "members", s, "reps_per_word_meg", "min"), src(REPS, "members", s, "reps_per_word_eeg", "min")])
        else:
            cells["reps_min"] = (DASH, [])
        sp = coh["members"].get(s, {}).get("source_playbacks")
        cells["source_pb"] = (str(sp) if sp is not None else DASH, [src(COH, "members", s, "source_playbacks")] if s in coh["members"] else [])
        rows.append({"participant": s, "story_cohort": s in story, "cells": cells})
    return rows, checks


CFG = "local_integrity/config_A.json"


def columns():
    nw = load(CFG)["schematic"]["n_conditions"]["value"]      # target words (spec 3.2 / 4.1)
    bmin = load(PREP)["common"][1]                             # background minimum (s), identical in every config
    return [
        ("runs", "Acquired runs"),
        ("valid_playbacks", "Valid playbacks (per run)"),
        ("sensor_epochs", "Sensor screen: retained epochs per run (joint rejection)"),
        ("sensor_complete", f"Sensor screen: complete {nw}-word runs"),
        ("meg_complete", f"MEG thresholds: complete {nw}-word runs"),
        ("meg_bg", "MEG background per run (s)"),
        ("meg_verified", f"Verified complete runs with ≥ {bmin} s MEG background"),
        ("eeg_bg", "EEG background per run (s)"),
        ("bem", "BEM nesting check (inner-skull vertices outside the outer skull: ico4 / full resolution)"),
        ("audit", "Saved-operator audit"),
        ("cohorts", "Story analyses"),
        ("sim_head", "Simulation head model"),
        ("reps_min", "v3 repetitions per word, minimum (sensor)"),
        ("source_pb", "v3 MEG source playbacks"),
    ]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default=str(OUTDIR))
    a = ap.parse_args()
    rows, checks = build()
    COLUMNS = columns()
    out = Path(a.outdir)
    head = "| Participant | " + " | ".join(c[1] for c in COLUMNS) + " |"
    sep = "|---" * (len(COLUMNS) + 1) + "|"
    lines = [
        "### Supplementary Table S1. Participant inclusion",
        "",
        "One row per participant of the dataset. Runs are listed in acquisition order. The sensor screen uses "
        "the retained epochs under joint EEG–MEG rejection; the MEG source screen uses the MEG thresholds. EEG background "
        "per run (s); in parentheses, the background of the listener's other runs that trained the noise covariance when that "
        "run was the target. \"not built\": no BEM was built; \"not reached\": the screen stopped before the audit; "
        "—: not applicable or no record.",
        "",
        head, sep,
    ]
    for r in rows:
        lines.append("| " + r["participant"] + " | " + " | ".join(r["cells"][k][0] for k, _ in COLUMNS) + " |")
    lines.append("")
    (out / "supp_table_S1.md").write_text("\n".join(lines))
    js = {
        "description": "Supplementary Table S1 (SYNTHESIS_METHODS_v3 section 7C), built by build_table_s1.py from registered files; "
                       "each cell lists its text and its sources (file relative to v3/, path of keys or row indices).",
        "columns": [{"key": k, "label": lab} for k, lab in COLUMNS],
        "rows": [{"participant": r["participant"], "story_cohort": r["story_cohort"],
                  "cells": {k: {"text": v[0], "sources": v[1]} for k, v in r["cells"].items()}} for r in rows],
        "checks": [{"claim": c, "pass": bool(ok)} for c, ok in checks],
        "checks_all_pass": all(ok for _, ok in checks),
        "inputs_md5": dict(sorted(_md5.items())),
        "script": "manuscript/methods/build_table_s1.py",
        "script_md5": hashlib.md5(Path(__file__).read_bytes()).hexdigest(),
    }
    (out / "supp_table_S1.json").write_text(json.dumps(js, ensure_ascii=False, indent=1))
    bad = [c for c, ok in checks if not ok]
    print(json.dumps({"rows": len(rows), "checks": len(checks), "failed": bad}, ensure_ascii=False))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
