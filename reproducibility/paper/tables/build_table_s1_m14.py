#!/usr/bin/env python3
"""build_table_s1_m14.py -- EXEC-PIPE 2026-12-09 (E6/E7 MEG extension, W-SUPP follow-up 3). Supplementary Table S1 with
the N = 14 MEG sensor cohort: runs the frozen v3 builder (v3/manuscript/methods/build_table_s1.py, md5 asserted, never
edited) with one input swapped, the sensor group file GS -> the N = 14 group_sensor.json (local mirror of the Mac Studio
run; its meg_subjects list now holds E6 and E7). Every other input, rule and check of the builder is unchanged; the
repetitions-per-word facts it reads (METHODS_FACTS_REPS.json, from the frozen C0 inventory) equal the N = 14 epoch counts
for every listener (QC part A, equals_C0_reps_per_word_meg). Paths in the cell file stay relative to v3/ (the swapped
file as ../v4/...), so the export and assembly check (v4common.generated_table_errors) works unchanged.
Writes OUTDIR/supp_table_S1.md and OUTDIR/supp_table_S1.json, then adds the wrapper record to the JSON.
Usage: python3 -I -B build_table_s1_m14.py"""
import hashlib
import importlib.util
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]   # the tree holding this file (lead item 30: no fixed roots)
L4, L3 = ROOT / "v4", ROOT / "v3"
FROZEN = ROOT / "v3" / "manuscript" / "methods" / "build_table_s1.py"
FROZEN_MD5 = "4631430b90d88d3a1c9fec1311a80970"   # the builder named in src/supp_table_S1.provenance.json
GS_M14 = "../v4/results_remote/v4/real_meg14/results/group/group_sensor.json"   # relative to v3/, as the builder reads
QC_A = ROOT / "v4" / "results_remote" / "v4" / "real_meg14" / "qc" / "QC_A.json"
OUTDIR = ROOT / "v4" / "manuscript" / "supp_table_S1_m14"


def md5(p):
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


def main():
    t0 = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    if md5(FROZEN) != FROZEN_MD5:
        raise SystemExit(f"{FROZEN} changed")
    qa = json.loads(QC_A.read_text())["listeners"]
    if not all(v.get("equals_C0_reps_per_word_meg") is True for v in qa.values()):
        raise SystemExit("QC part A: MEG repetitions per word differ from the C0 inventory")
    OUTDIR.mkdir(parents=True, exist_ok=True)
    spec = importlib.util.spec_from_file_location("build_table_s1", FROZEN)
    mod = importlib.util.module_from_spec(spec)
    sys.dont_write_bytecode = True
    spec.loader.exec_module(mod)
    old_gs = mod.GS
    mod.GS = GS_M14
    sys.argv = [str(FROZEN), "--outdir", str(OUTDIR)]
    code = 0
    try:
        mod.main()
    except SystemExit as e:
        code = 0 if e.code in (None, 0) else e.code
    if code:
        raise SystemExit(f"frozen builder exit {code}")
    jp = OUTDIR / "supp_table_S1.json"
    J = json.loads(jp.read_text())
    me = Path(__file__).resolve()
    J["wrapper"] = {"script": str(me), "script_md5": md5(me), "frozen_builder": str(FROZEN),
                    "frozen_builder_md5": FROZEN_MD5, "swapped_input": {"GS": [old_gs, GS_M14]},
                    "qc_a": str(QC_A), "qc_a_md5": md5(QC_A), "start_utc": t0,
                    "end_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    jp.write_text(json.dumps(J, ensure_ascii=False, indent=1))
    print(json.dumps({"md": md5(OUTDIR / "supp_table_S1.md"), "json": md5(jp), "checks_all_pass": J["checks_all_pass"]}))


if __name__ == "__main__":
    main()
