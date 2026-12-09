"""Generate $Q2/APPENDIX_DV-B13_B14_addendum1.json and its .md5 record (md5 + UTC). Nothing is typed by hand: every number is
read from a file (CHK-SIM outputs, Experiment B, the q2 caches, the smoke evaluation, the appendices), every quoted code string
is verified against the frozen code, and the exit-code table is parsed from code/launch_q2.sh.

  cd $Q2 && PYTHONDONTWRITEBYTECODE=1 nice -n 10 $PY -B code_a1/make_addendum1.py

Refuses if the addendum exists, if the base appendix or any frozen file differs (q2common.check_freeze), if any null or grid
output exists, or if the addendum unit tests (addendum1/unit_tests.json) did not all pass on the current wrapper.
The base appendix (APPENDIX_DV-B13_B14.json) is not touched. Writes only under $Q2 (the addendum, its .md5, addendum1/).
"""
import os
import sys

sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import re
import json
import math
import shutil
import inspect
from pathlib import Path
from datetime import datetime, timezone

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code"))
sys.path.insert(0, str(HERE))
import q2common as Q                      # noqa: E402  (frozen, read-only)
import evaluate_q2 as E                   # noqa: E402  (frozen, read-only)
import q2_addendum1_eval as A             # noqa: E402

Q2 = Q.Q2
BASE = Q.APPENDIX
ADD = Q2 / "APPENDIX_DV-B13_B14_addendum1.json"
OUTDIR = Q2 / "addendum1"
CHK = Q.V / "sim" / "chk_sim"
# md5 identifiers of the CHK-SIM files as reported in CHECK_SIM.md / the CHK-SIM hand-back (asserted, not results)
CHK_FILES = {"CHECK_SIM.md": "a65521ee72b25a2cb3f95f9d71c48aec",
             "out/chk_p5_derivation.json": "6138046ae8aaa0b37edb8699294885c7",
             "scripts/chk_p5_counterexample.txt": "f2e2ae15703f874d0efb4f894341c8a2",
             "out/chk_gain_physics.json": "e2f193a5e100b33023f4bcd63e79bdd7",
             "scripts/chk_p5_derivation.py": "a4c846e2171ad6ca941d160178138344",
             "scripts/chk_p5_counterexample.py": "403313a26962bbeced5222391778ec7f",
             "scripts/chk_gain_physics.py": "24e0456c714ff1da5a9bf7c4a722ef66"}
BASE_MD5 = "687667ca44e933d9affcffb7cb178202"
SUPERSEDED = Q2 / "logs" / "superseded" / "appendix_c37f7faa" / "APPENDIX_DV-B13_B14.json"
SUPERSEDED_MD5 = "c37f7faa46c29400974e15312ff4666c"
VERIFIED = []                             # code strings quoted below, each verified in the frozen file


def need(cond, msg):
    if not cond:
        raise SystemExit(f"make_addendum1: {msg}")


def quote(fname, s):
    p = Q.CODE / fname
    need(s in p.read_text(), f"string not found in {fname}: {s!r}")
    VERIFIED.append({"file": f"code/{fname}", "md5": Q.md5_file(p), "string": s})
    return s


def fmt(x, nd):
    return f"{x:.{nd}f}"


def main():
    t0 = Q.utcnow()
    # ------------------------------------------------------------------ preconditions
    need(not ADD.exists(), f"{ADD.name} exists: refusing to overwrite")
    need(Q.md5_file(BASE) == BASE_MD5, "base appendix md5 differs from 687667ca")
    rec_line = BASE.with_name(BASE.name + ".md5").read_text().strip()
    need(rec_line.split()[0] == BASE_MD5, "base appendix .md5 record differs")
    Q.check_freeze()
    for d in (Q.NULLDIR, Q.RUNDIR):
        need(not d.exists() or not any(d.rglob("*.npz")), f"{d} holds output: the addendum must precede any null or grid output")
    base = json.loads(BASE.read_text())
    ut_p = OUTDIR / "unit_tests.json"
    need(ut_p.exists(), "addendum1/unit_tests.json missing: run code_a1/test_addendum1.py first")
    ut = json.loads(ut_p.read_text())
    wrapper, tests, me = Path(A.__file__).resolve(), HERE / "test_addendum1.py", Path(__file__).resolve()
    need(ut["n_fail"] == 0 and ut["n_tests"] > 0, "addendum unit tests did not all pass")
    need(ut["files_tested"][wrapper.name] == Q.md5_file(wrapper), "unit tests ran on another wrapper version")
    need(ut["provenance"]["script_md5"] == Q.md5_file(tests), "unit tests ran from another test file version")

    # ------------------------------------------------------------------ CHK-SIM inputs: verify, copy into addendum1/chk_sim_inputs
    cdir = OUTDIR / "chk_sim_inputs"
    chk = {}
    for rel, m in CHK_FILES.items():
        src = CHK / rel
        need(Q.md5_file(src) == m, f"CHK-SIM file {rel} md5 differs from the reported {m}")
        dst = cdir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        need(Q.md5_file(dst) == m, f"copy of {rel} differs")
        chk[rel] = {"original": str(src), "copy": str(dst), "md5": m}

    # ------------------------------------------------------------------ design ranks and sizes from the q2 caches
    ranks = {}
    for h in Q.HEADS:
        d = np.load(Q.CACHE / f"q2_head_{h}.npz")
        ranks[h] = {"rank_MEG": int(d["B_MEG"].shape[0]), "n_ch_MEG": int(d["B_MEG"].shape[1]),
                    "rank_EEG": int(d["B_EEG"].shape[0]), "n_ch_EEG": int(d["B_EEG"].shape[1]),
                    "n_generation_sources": int(d["BGt_EEG_pert"].shape[1])}
    rE = sorted({v["rank_EEG"] for v in ranks.values()})
    nchE = sorted({v["n_ch_EEG"] for v in ranks.values()})
    ngen = sorted({v["n_generation_sources"] for v in ranks.values()})
    rM = [ranks[h]["rank_MEG"] for h in Q.HEADS]
    need(len(rE) == 1 and len(nchE) == 1 and len(ngen) == 1, f"EEG rank / channels / sources differ across heads: {ranks}")
    rE, nchE, ngen = rE[0], nchE[0], ngen[0]
    need(all(rE < x for x in rM), "EEG whitened rank not below the MEG rank in every head")
    rM_txt = ", ".join(f"{h} {r_}" for h, r_ in zip(Q.HEADS, rM))

    # ------------------------------------------------------------------ M1 numbers (CHK-SIM chk_p5_derivation + counterexample)
    der = json.loads((CHK / "out/chk_p5_derivation.json").read_text())
    rx = re.compile(r"^model_([abc])_rM(\d+)_rE(\d+)_bg([0-9.]+)$")
    ent = []
    for k, v in der.items():
        m = rx.match(k)
        need(m is not None, f"unexpected key {k}")
        ent.append(dict(model=m.group(1), rM=int(m.group(2)), rE=int(m.group(3)), bg=float(m.group(4)), key=k, **v))
    a_ = [e for e in ent if e["model"] == "a"]
    b0 = [e for e in ent if e["model"] == "b" and e["bg"] == 0.0]
    bbg = [e for e in ent if e["model"] == "b" and e["bg"] > 0 and not (e["rM"] == max(rM) and e["rE"] == rE)]
    bd = [e for e in ent if e["model"] == "b" and e["rM"] == max(rM) and e["rE"] == rE]
    c_ = [e for e in ent if e["model"] == "c"]
    need(len(bd) == 1 and a_ and b0 and bbg and c_, "CHK-SIM derivation entries incomplete")
    bd = bd[0]
    a_w, a_n = sum(e["n_JOINT_beats_both_x2"] for e in a_), sum(e["n"] for e in a_)
    b0_w, b0_n = sum(e["n_JOINT_beats_both_x2"] for e in b0), sum(e["n"] for e in b0)
    need(a_w == 0 and b0_w == 0, "CHK-SIM: JOINT beat both under the exact or no-background models (unexpected)")
    ratio = bd["max_ratio_JOINT_over_best_x2"]
    pct, dbv = 100 * (ratio - 1), 10 * math.log10(ratio)
    cmax = max(e["max_ratio_JOINT_over_best_x2"] for e in c_)
    cx = (CHK / "scripts/chk_p5_counterexample.txt").read_text()
    crx = re.compile(r"background var dir2 = ([0-9.]+): SNR JOINT ([0-9.]+)\s+MEG2 ([0-9.]+)\s+EEG2 ([0-9.]+)\s+JOINT>both (True|False)")
    cex = {float(m.group(1)): {"JOINT": m.group(2), "MEG2": m.group(3), "EEG2": m.group(4), "JOINT_beats_both": m.group(5) == "True"}
           for m in crx.finditer(cx)}
    need(len(cex) == 2 and 0.0 in cex, "counterexample lines not parsed")
    bgv = max(cex)
    cw, c0 = cex[bgv], cex[0.0]
    need(cw["JOINT_beats_both"] and not c0["JOINT_beats_both"], "counterexample does not show the expected pattern")
    bbg_txt = ", ".join(f"{e['n_JOINT_beats_both_x2']}/{e['n']} at background scale {e['bg']:g}" for e in sorted(bbg, key=lambda e: e["bg"]))
    c_txt = ", ".join(f"{e['n_JOINT_beats_both_x2']}/{e['n']}" for e in c_)
    p5_old = base["predictions_A"]["P5"]["rationale_with_shared_background"]
    need("The shared background does not weaken this argument" in p5_old, "base P5 rationale text not as expected")
    p5_new = (
        "Per head, in whitened coordinates, readout k carries d_k = A_k x + e_k, where x = (source current, brain background) is "
        "common to every readout and e_k ~ N(0, I) is that readout's sensor noise; MEG2 and EEG2 average two independent noise "
        "draws (Cov I/2); JOINT = [A_M x + e_M; A_E x + e_E]. "
        "(i) Exact scaled-copy model, A_E = sqrt(c) Q A_M with Q having orthonormal columns: JOINT cannot beat both MEG2 and "
        "EEG2, with or without the shared background (the frozen derivation; CHK-SIM optimal-detector check: JOINT above both in "
        f"{a_w} of {a_n} random instances). This model needs r_EEG >= r_MEG; in this design the whitened ranks are MEG "
        f"{rM_txt} and EEG {rE} in every head (q2 caches), so the relevant case is (ii). "
        "(ii) EEG sees only part of what MEG sees, A_E = sqrt(c) P A_M with P having orthonormal rows (a scaled projection: no "
        "source information that MEG lacks). Without background JOINT never beats both (CHK-SIM: "
        f"{b0_w}/{b0_n}); with the shared background JOINT can beat both by a small margin, because the two arrays "
        f"sample the shared background differently (CHK-SIM: {bbg_txt}; at the design ranks {max(rM)}/{rE}: "
        f"{bd['n_JOINT_beats_both_x2']}/{bd['n']} instances, largest advantage over these instances {fmt(pct, 1)} % in "
        f"optimal-detector SNR ({fmt(dbv, 2)} dB); exact two-direction example with the background only in the direction EEG does not see: "
        f"SNR JOINT {cw['JOINT']}, MEG2 {cw['MEG2']}, EEG2 {cw['EEG2']}; with the background removed JOINT {c0['JOINT']} "
        f"< MEG2 {c0['MEG2']}). "
        f"(iii) Distinct lead fields: JOINT above both in {c_txt} instances, by up to x{fmt(cmax, 1)} in SNR. "
        "Reading of 'P5 Supported' (name 'complementarity'): the MEG and EEG spatial sensitivity profiles (to the signal and to "
        "the background) differ in a way the joint readout exploits. It is not proof that EEG carries signal information MEG "
        "lacks. The argument concerns the information in the data; the frozen test (intersection-union of exact one-sided "
        "McNemar tests JOINT > MEG2 and JOINT > EEG2 on the realised M1 eu10 detections; p = max of the two) is unchanged.")

    # ------------------------------------------------------------------ m6 numbers and replaced phrases
    rule_old = base["design_A"]["generation"]["eeg_generation_gain_match"]["rule"]
    ph_old = "whitened, per nAm; all 64 channels x all generation sources"
    need(ph_old in rule_old, "gain-match rule phrase not found")
    ph_new = f"per nAm, in the rank-{rE} whitened space of the {nchE}-channel recording; all {ngen} generation sources"
    rule_new = rule_old.replace(ph_old, ph_new)
    eeg_ro_old = base["design_A"]["readouts"]["EEG"]
    need(eeg_ro_old.startswith("64-channel EEG #1"), "readout EEG text not as expected")
    eeg_ro_new = eeg_ro_old.replace("64-channel EEG #1", f"EEG #1 in the rank-{rE} whitened space of the {nchE}-channel recording")
    sm_p = Q.RESULTS / "smoke_eval_timing.json"
    sm = json.loads(sm_p.read_text())
    x2 = sm["x2_snr_gain_db"]
    x2_base = base["predictions_A"]["P5"]["x2_snr_gain_measured_db"]
    need({k: x2[k] for k in ("MEG", "EEG")} == {k: x2_base[k] for k in ("MEG", "EEG")}, "x2 gain values differ from the base appendix")
    q_snr = quote("q2gen.py", '"snr_db": 10 * np.log10(sig_power / (r[m] + bg_power))')
    q_snr2 = quote("q2gen.py", '"snr_db_x2": 10 * np.log10(sig_power / (0.5 * r[m] + bg_power))')
    x2_def = ("per head and smoke signal file, single-trial whitened SNR of the x2 readout minus that of the single readout (dB), "
              "computed from the generation model: the realised signal power and brain-background power of the simulated data "
              "with the nominal whitened sensor-noise power (rank r for one array, r/2 for the average of two arrays; "
              f"q2gen.py: {q_snr}; {q_snr2}); the gain stays below 3 dB because the shared brain background is not reduced by "
              "a second array")

    # ------------------------------------------------------------------ m7: code facts
    q_gpd = quote("evaluate_q2.py", 'global_peak_d_eu=float(G[f"dist_eu_{pk}"][gpk])')
    quote("q2stats.py", "def spread(")

    # ------------------------------------------------------------------ m2 / m3: code facts
    q_holm = quote("evaluate_q2.py", 'adj = S.holm({k: res[k]["p_one_sided"] for k in ("P1", "P2", "P3", "P4", "P5")})')
    quote("evaluate_q2.py", 'label = "EXCLUDED (FWER not controlled)"')
    src_r2 = inspect.getsource(E.thresholds_round2)
    need("out = json.loads(json.dumps(r1))" in src_r2 and "thresholds_per_head" not in src_r2,
         "thresholds_round2 does not copy the round-1 per-head thresholds unchanged")
    VERIFIED.append({"file": "code/evaluate_q2.py", "md5": Q.md5_file(Q.CODE / "evaluate_q2.py"),
                     "string": "thresholds_round2: copies the round-1 record (out = json.loads(json.dumps(r1))) and never assigns "
                               "thresholds_per_head (checked on the function source)"})

    # ------------------------------------------------------------------ m4 / m5: exit codes, status strings, monitor, restart
    sh = (Q.CODE / "launch_q2.sh").read_text()
    fin = [(int(c), msg) for c, msg in re.findall(r'finish (\d+) "([^"]*)"', sh)]
    need(sorted(c for c, _ in fin) == [0, 11, 12, 13, 14, 15, 16], f"unexpected finish codes {fin}")
    steps = re.findall(r'run_step "?([A-Za-z0-9_${}-]+)"? \$PY', sh)
    need(steps == ["nulls", "thresholds", "nulls_round2", "thresholds_round2", "grid_r${lo}-${hi}", "evaluate"], f"steps {steps}")
    q_done = quote("launch_q2.sh", 'echo "exit $ec end $(utc)" > "status/DONE_$name"')
    q_run = quote("launch_q2.sh", 'echo "start $(utc) pid $$ cmd: $*" > "status/RUNNING_$name"')
    q_all = quote("launch_q2.sh", 'echo "exit $1 end $(utc) $2" > status/DONE_ALL')
    q_refuse = quote("launch_q2.sh", 'status/DONE_ALL exists: refusing to start')
    q_drv = quote("launch_q2.sh", 'echo "driver pid $$ start $(utc)')
    quote("launch_q2.sh", "if [ $ec -eq 3 ]; then")
    quote("launch_q2.sh", 'echo "graceful stop after rounds 0-$hi $(utc)" > status/STOPPED')
    quote("launch_q2.sh", "if [ -e status/STOP_AFTER_BLOCK ]; then")
    quote("launch_q2.sh", "rm -f status/RUNNING_ALL")
    sleep = int(re.search(r"^SLEEP=(\d+)$", sh, re.M).group(1))
    q_thr3 = quote("evaluate_q2.py", 'sys.exit(0 if out["gate_pass"] else 3)')
    q_failed = quote("run_q2.py", 'log(f"FAILED: {n_err} task errors, {n_miss} missing outputs")')
    q_err = quote("run_q2.py", 'return task.get("out"), "ERROR " + traceback.format_exc(), 0.0')
    q_halved = quote("run_q2.py", 'log(f"WORKERS HALVED: 1-min load {la}, free memory {fm} %")')
    q_r2n = quote("run_q2.py", 'raise SystemExit("round 2 not needed: no gate key failed in round 1")')
    q_todo = quote("run_q2.py", 'todo = [t for t in tasks if not Path(t["out"]).exists()]')
    quote("run_q2.py", 'for stale in d.glob(".tmp_*"):')
    quote("run_q2.py", "save_npz_atomic(out, **arr)")
    quote("q2common.py", "os.replace(tmp, path)")
    q_fz1 = quote("q2common.py", 'raise SystemExit("APPENDIX_DV-B13_B14.json missing: freeze first")')
    q_fz2 = quote("q2common.py", 'raise SystemExit("appendix md5 differs from its .md5 record")')
    q_fz3 = quote("q2common.py", 'raise SystemExit(f"frozen files differ: {bad}")')
    q_miss = quote("evaluate_q2.py", 'null files missing')
    q_glob = quote("q2common.py", 'return {p.name: md5_file(p) for p in sorted(CODE.glob("*.py")) + sorted(CODE.glob("*.sh"))}')
    log_strings = ["Traceback", "FAILED:", "ERROR ", "frozen files differ", "appendix md5 differs", "freeze first",
                   "null files missing", "round 2 not needed", "refusing to start"]
    code_text = "".join((Q.CODE / f).read_text() for f in ("launch_q2.sh", "run_q2.py", "evaluate_q2.py", "q2common.py"))
    need(all(s in code_text for s in log_strings[1:]), "a monitor string does not occur in the frozen code")
    tim = sm["timing"]["projection"]
    thr_min = sm["eval_timing_s"]["thresholds"] / sm["n_null"] * (Q.N_NULL_CAL + Q.N_NULL_VAL) / 60.0

    def step_rows():
        rows = []
        for st in ("nulls", "nulls_round2", "grid_r<lo>-<hi>"):
            r2 = f"; {q_r2n}" if st == "nulls_round2" else ""
            rows.append({"status_file": f"status/DONE_{st}", "writer": "code/run_q2.py " + ("grid" if st.startswith("grid") else "null"),
                         "codes": {"0": "all tasks done and every output present",
                                   "2": f"task errors or missing outputs (log: {q_failed}; each task error is logged with 'ERROR ' and its traceback)",
                                   "1": f"Python exception or SystemExit with a message (freeze check: {q_fz1} / {q_fz2} / {q_fz3}{r2})",
                                   "128+N": "killed by signal N"}})
        rows.append({"status_file": "status/DONE_thresholds", "writer": "code/evaluate_q2.py thresholds",
                     "codes": {"0": "all 20 gate keys pass round 1",
                               "3": f"expected, not a failure: at least one gate key fails round 1 ({q_thr3}); the driver sleeps "
                                    f"{sleep} s and starts the restricted round 2 (status/RUNNING_nulls_round2)",
                               "1": "Python exception or SystemExit with a message (freeze check; 'null files missing')",
                               "128+N": "killed by signal N"}})
        rows.append({"status_file": "status/DONE_thresholds_round2", "writer": "code/evaluate_q2.py thresholds2",
                     "codes": {"0": "round 2 done; keys that still fail are listed in results/thresholds.json fwer_not_controlled "
                                    "(predictions using them read EXCLUDED; the run continues)",
                               "1": "Python exception or SystemExit with a message (freeze check; 'null files missing for round 2'; "
                                    "'round 2 not needed')", "128+N": "killed by signal N"}})
        rows.append({"status_file": "status/DONE_evaluate", "writer": "code/evaluate_q2.py all",
                     "codes": {"0": "outcomes, chance rates, P1-P5, EEG default, per-head and descriptive summaries written",
                               "1": "Python exception or SystemExit with a message (freeze check)", "128+N": "killed by signal N"}})
        return rows

    done_all = [{"code": c, "line_starts": f"exit {c} end <UTC> {msg}", "meaning": ("success" if c == 0 else "failure")}
                for c, msg in sorted(fin)]
    ops = {
        "status_line_formats": {"RUNNING_<step>": q_run, "DONE_<step>": q_done, "DONE_ALL": q_all, "RUNNING_ALL": q_drv + " ...",
                                "steps_in_order": steps, "sleep_between_steps_s": sleep},
        "exit_codes_DONE_step": step_rows(),
        "exit_codes_DONE_ALL": done_all,
        "driver_refusal": f"if status/DONE_ALL exists the driver prints '{q_refuse}' to logs/launch_q2.log, exits 1 and writes no status file",
        "monitor": {
            "supersedes": "run.monitor_suggestion",
            "failure": [
                "status/DONE_ALL exists and its line does not start with 'exit 0 ' (codes and messages: exit_codes_DONE_ALL)",
                "a status/DONE_<step> line starting 'exit N' with N != 0, except status/DONE_thresholds 'exit 3' (expected round-2 "
                f"trigger; status/RUNNING_nulls_round2 follows after the {sleep} s sleep); status/DONE_prefreeze is the "
                "pre-freeze record (line starts 'end') and is ignored",
                "any of these strings in logs/launch_q2.log or logs/<step>.log (case-sensitive): " + " | ".join(f"'{s}'" for s in log_strings),
                "status/RUNNING_ALL exists, status/DONE_ALL does not, and the driver pid on the first line of status/RUNNING_ALL "
                "('driver pid <pid> start ...') is no longer alive (check with ps -p <pid>; never signal it)",
                "stall: while status/RUNNING_nulls, status/RUNNING_nulls_round2 or a status/RUNNING_grid_* file exists, no new file "
                "in null/ or runs/*/ for 30 min",
                "overrun: status/RUNNING_thresholds, status/RUNNING_thresholds_round2 or status/RUNNING_evaluate older than 2 h "
                f"(projections from the smoke timing: thresholds {fmt(thr_min, 1)} min, evaluation "
                f"{fmt(60 * tim['8_workers']['evaluation_serial_h'], 1)} min)"],
            "information_not_failure": [
                f"'WORKERS HALVED' in logs/<step>.log ({q_halved}): the v3 load / memory rule halved the workers; the step runs slower",
                "status/DONE_thresholds 'exit 3' followed by status/RUNNING_nulls_round2: restricted round 2 started",
                "status/STOPPED: graceful stop after status/STOP_AFTER_BLOCK; DONE_ALL then reads 'exit 0 ... complete' for the "
                "complete rounds"],
            "success": "status/DONE_ALL line starts with 'exit 0 ' and ends with 'complete'; status/RUNNING_ALL removed"},
        "restart_after_failure": [
            "1. Confirm the driver has ended: status/DONE_ALL exists and the driver pid in status/RUNNING_ALL is not alive (ps -p <pid>). "
            "Never signal any process.",
            "2. Read the failing step from the DONE_ALL message and its log logs/<step>.log.",
            "3. Move aside, do not delete: ts=$(date -u +%Y%m%dT%H%M%SZ); mkdir -p status/failed_$ts logs/failed_$ts; "
            "mv status/DONE_ALL status/RUNNING_ALL status/DONE_<step> status/failed_$ts/; mv logs/launch_q2.log logs/<step>.log logs/failed_$ts/. "
            "To continue after a graceful stop, also mv status/STOPPED status/STOP_AFTER_BLOCK status/failed_$ts/ (otherwise the "
            "restarted driver stops after its first block).",
            "4. Remove the cause without changing any frozen file; a change to a frozen file, the base appendix or this addendum "
            "is a deviation for the lead, not a restart.",
            "5. Relaunch with the unchanged launch command (and the same Q2_* environment, if any was set). Completed outputs are kept and skipped: run_q2 runs only tasks whose "
            f"output does not exist ({q_todo}); outputs are written atomically (.tmp_ file, then os.replace) and stale .tmp_ files "
            "are removed first. Thresholds (and the restricted round 2) are recomputed from the same null files (deterministic); "
            f"the status files of completed steps are rewritten; each completed step still costs its {sleep} s sleep."],
    }

    # ------------------------------------------------------------------ register notes (facts only)
    gp = json.loads((CHK / "out/chk_gain_physics.json").read_text())
    eb_p = Q.RESULTS / "expB_physics.json"
    eb = json.loads(eb_p.read_text())
    m8 = {}
    for s in Q.SITES:
        c_val = gp["site_summary"][s]["gm_vs_default_patch_db"]["mean_over_heads"]
        own = (eb["group_sites"][s]["patch_gen_sens_EEGpertGM_db"]["mean_over_heads"]
               - eb["group_sites"][s]["patch_gen_sens_EEGdefault_db"]["mean_over_heads"])
        need(abs(c_val - own) < 1e-6, f"m8 {s}: CHK-SIM {c_val} vs expB {own}")
        m8[s] = own
    gap = gp["site_summary"]["STG"]["snr_gap_db_pattern_EEGgm_minus_MEG"]["median_over_heads"]
    part = gp["site_summary"]["STG"]["gm_vs_default_patch_db"]["median_over_heads"]
    m8_txt = ("Gain match leaves a site-level EEG power change: patch generation sensitivity (mean whitened power per (1 nAm)^2 over "
              "the site's generation sources) of the Experiment-A EEG generator (perturbed conductivity, gain-matched) relative to "
              "the default-conductivity EEG generation forward, mean over the 4 heads: "
              + ", ".join(f"{s} {fmt(m8[s], 2)} dB" for s in Q.SITES)
              + f" (results/expB_physics.json; identical in CHK-SIM chk_gain_physics.json). Of the {fmt(abs(gap), 2)} dB STG "
              f"pure-pattern SNR gap that P2 tests (EEG - MEG, expected single-trial SNR at amplitude A4, median over heads), "
              f"{fmt(abs(part), 2)} dB (median over heads) comes from this change (CHK-SIM chk_gain_physics.json). The total EEG "
              "generation power equals the default (lead decision D1).")
    m9 = {s: {"generation_forward_ple_eu_mm": eb["group_sites"][s]["psf_prediction_generation_forward"]["EEG"]["ple_eu_mm"],
              "generation_forward_ple_geo_mm": eb["group_sites"][s]["psf_prediction_generation_forward"]["EEG"]["ple_geo_mm"],
              "inversion_forward_ple_eu_mm": eb["group_sites"][s]["psf_prediction_inversion_forward"]["EEG"]["ple_eu_mm"]}
          for s in Q.SITES}
    lo_, hi_ = Q.TRUE_MM, Q.FALSE_MM
    band = [s for s in Q.SITES if lo_ < m9[s]["generation_forward_ple_eu_mm"] <= hi_]
    m9_txt = ("Noise-free EEG group map of the Experiment-A EEG generator (Experiment B, v3 FIX-B8 psf_prediction, Euclidean peak "
              "distance to the patch): " + ", ".join(f"{s} {fmt(m9[s]['generation_forward_ple_eu_mm'], 1)} mm" for s in Q.SITES)
              + " (inversion forward: " + ", ".join(f"{s} {fmt(m9[s]['inversion_forward_ple_eu_mm'], 1)} mm" for s in Q.SITES)
              + f"). Under eu10 a cluster peak {fmt(lo_, 0)}-{fmt(hi_, 0)} mm from the patch is neutral; the main noise-free "
              "EEG peak lies in that band at " + (", ".join(band) if band else "no site") + f", so an EEG eu10 detection there "
              f"needs another cluster peak within {fmt(lo_, 0)} mm; this enters P4, P5 and the EEG default.")
    need(Q.md5_file(SUPERSEDED) == SUPERSEDED_MD5, "superseded appendix md5 differs")
    sup = json.loads(SUPERSEDED.read_text())
    sup_rec = SUPERSEDED.with_name(SUPERSEDED.name + ".md5").read_text().strip()
    need(sup_rec.split()[0] == SUPERSEDED_MD5, "superseded .md5 record differs")
    need("eeg_generation_gain_match" not in sup["design_A"]["generation"] and "experiment_B" in sup
         and sup["qc_before_freeze"]["smoke"]["all_pass"], "superseded appendix does not show B + smoke with the unmatched generator")
    m10_txt = ("D1 (EEG generation gain match on) was decided after Experiment B and one smoke pass with the unmatched generator, "
               f"both recorded in the superseded appendix {SUPERSEDED_MD5} (frozen {sup['frozen_utc']}; smoke record "
               f"{sup['qc_before_freeze']['smoke']['md5']}, all checks pass; no gain-match entry), and before any null or grid output.")
    pyc = sorted((Q.CODE / "__pycache__").glob("*.pyc")) if (Q.CODE / "__pycache__").exists() else []
    m11 = [{"path": str(p), "md5": Q.md5_file(p), "bytes": p.stat().st_size,
            "mtime_utc": datetime.fromtimestamp(p.stat().st_mtime, timezone.utc).isoformat(timespec="seconds")} for p in pyc]
    m11_txt = (f"{len(m11)} bytecode file(s) in code/__pycache__ "
               + "; ".join(f"{Path(x['path']).name} ({x['mtime_utc']})" for x in m11)
               + f" from one import without -B before the freeze. The freeze check counts only code/*.py and code/*.sh ({q_glob}); "
               "the driver exports PYTHONDONTWRITEBYTECODE=1 and runs every step with -B. Left in place.")

    # ------------------------------------------------------------------ compose
    files_a1 = {wrapper.name: {"md5": Q.md5_file(wrapper), "role": "m1 / m7 evaluation wrapper; run after evaluate_q2.py all; "
                                                                    "never run by code/launch_q2.sh",
                               "command": "cd $Q2 && PYTHONDONTWRITEBYTECODE=1 nice -n 10 $PY -B code_a1/q2_addendum1_eval.py",
                               "output": "results/addendum1_eval.json"},
                tests.name: {"md5": Q.md5_file(tests), "role": "unit tests of the wrapper (known answers)"},
                me.name: {"md5": Q.md5_file(me), "role": "generator of this addendum"}}
    add = {
        "id": "APPENDIX_DV-B13_B14 addendum 1 (DV-B13 Experiment A; DV-B14 Experiment B unchanged)",
        "frozen_utc": None,
        "frozen_before": "any null or grid realisation (checked: null/ and runs/ hold no output)",
        "base_appendix": {"path": str(BASE), "md5": BASE_MD5, "md5_record": rec_line, "frozen_utc": base["frozen_utc"],
                          "status": "untouched; stands except where this addendum supersedes it"},
        "source_review": {"name": "CHK-SIM (PASS: 0 blocker, 1 major, 11 minor)", "path": str(CHK / "CHECK_SIM.md"),
                          "md5": CHK_FILES["CHECK_SIM.md"], "findings_handled": ["M1", "m1", "m2", "m3", "m4", "m5", "m6", "m7",
                                                                                "m8", "m9", "m10", "m11"]},
        "supersedes": {
            "predictions_A.P5.rationale_with_shared_background": p5_new,
            "predictions_A.P5.x2_snr_gain_measured_db": {"read_as": "x2_snr_gain_db (computed from the generation model)",
                                                         "definition": x2_def, "MEG": x2["MEG"], "EEG": x2["EEG"],
                                                         "source": {"path": str(sm_p), "md5": Q.md5_file(sm_p)}},
            "design_A.generation.eeg_generation_gain_match.rule": rule_new,
            "design_A.readouts.EEG": eeg_ro_new,
            "run.monitor_suggestion": "m4_m5_operations.monitor (this addendum)",
            "rules_A.eeg_default": "extended by m1_eeg_default_eligibility (the frozen rule and tie-break stand for eligible variants)"},
        "M1_P5": {"test_unchanged": base["predictions_A"]["P5"]["test"],
                  "numbers": {"isometric_model_a": {"n_JOINT_beats_both": a_w, "n": a_n},
                              "projection_model_b_no_background": {"n_JOINT_beats_both": b0_w, "n": b0_n},
                              "projection_model_b_shared_background": [{"key": e["key"], "n_JOINT_beats_both": e["n_JOINT_beats_both_x2"],
                                                                        "n": e["n"], "max_snr_ratio": e["max_ratio_JOINT_over_best_x2"]} for e in bbg],
                              "projection_model_b_design_ranks": {"key": bd["key"], "n_JOINT_beats_both": bd["n_JOINT_beats_both_x2"],
                                                                  "n": bd["n"], "max_snr_ratio": ratio, "max_snr_advantage_pct": pct,
                                                                  "max_snr_advantage_db": dbv},
                              "distinct_lead_fields_model_c": [{"key": e["key"], "n_JOINT_beats_both": e["n_JOINT_beats_both_x2"],
                                                                "n": e["n"], "max_snr_ratio": e["max_ratio_JOINT_over_best_x2"]} for e in c_],
                              "two_direction_example": {f"background_var_{k:g}": v for k, v in cex.items()},
                              "snr_definition": "optimal-detector (deflection) SNR s^T Sigma^-1 s of the planted signal against "
                                                "shared background + sensor noise (chk_p5_derivation.py)",
                              "whitened_ranks_per_head": ranks},
                  "sources": {k: chk[k] for k in ("out/chk_p5_derivation.json", "scripts/chk_p5_derivation.py",
                                                  "scripts/chk_p5_counterexample.txt", "scripts/chk_p5_counterexample.py")}},
        "m1_eeg_default_eligibility": {"rule": A.M1_RULE, "evaluated_by": f"code_a1/{wrapper.name} (results/addendum1_eval.json "
                                                                         "m1_eeg_default)",
                                       "tie_break": base["rules_A"]["eeg_default"]},
        "m2_holm_family": ("Holm over all five predictions P1-P5 (m = 5), including any prediction whose verdict reads EXCLUDED "
                           f"(FWER not controlled): its p-value stays in the family (conservative for the others). Code: {q_holm}"),
        "m3_per_head": ("Per-head analyses (rules_A.per_head_directions; per-head records in outcomes) are descriptive. For keys "
                        "recalibrated in the restricted round 2 the per-head thresholds keep their round-1 values (calibration "
                        "nulls n0000-n0499); they are not recalibrated in round 2."),
        "m7_p3_peak_companion": {"definition": A.M7_DEFINITION, "threshold_mm": A.P3_PEAK_FAR_MM,
                                 "field": q_gpd, "evaluated_by": f"code_a1/{wrapper.name} (results/addendum1_eval.json "
                                                                 "m7_p3_peak_companion)"},
        "m6_wording": {"EEG": f"the rank-{rE} whitened space of the {nchE}-channel recording",
                       "x2_gain": "computed from the generation model (not measured): see supersedes.predictions_A.P5.x2_snr_gain_measured_db",
                       "x2": "a second, independent sensor array recording the same brain activity (same source current and brain "
                             "background, independent sensor noise); the readout definitions in design_A.readouts stand"},
        "m4_m5_operations": ops,
        "register_notes_DV-B13": {"m8_gain_match_site_power": {"text": m8_txt, "mean_over_heads_db": m8,
                                                               "STG_pattern_gap_db_median": gap, "STG_gain_match_part_db_median": part,
                                                               "sources": [str(eb_p), chk["out/chk_gain_physics.json"]]},
                                  "m9_eeg_ifg_localisation": {"text": m9_txt, "values": m9, "source": str(eb_p)},
                                  "m10_d1_provenance": {"text": m10_txt, "superseded_appendix": str(SUPERSEDED),
                                                        "superseded_md5_record": sup_rec},
                                  "m11_bytecode": {"text": m11_txt, "files": m11}},
        "code_a1": {"folder": str(HERE), "run_by_launch": False,
                    "why_not_in_code": "q2common.check_freeze rejects any *.py / *.sh in code/ that the base appendix does not list",
                    "files": files_a1,
                    "unit_tests": {"path": str(ut_p), "md5": Q.md5_file(ut_p), "n_tests": ut["n_tests"], "n_fail": ut["n_fail"]}},
        "launch": {"command": base["run"]["launch_command"], "changed": False,
                   "freeze_check": "code/launch_q2.sh and every compute step run q2common.check_freeze: base appendix md5 record, "
                                   "frozen code md5, no unfrozen *.py / *.sh in code/, v3 code md5, input md5; the addendum files "
                                   "are outside code/ (APPENDIX_DV-B13_B14_addendum1.json, code_a1/, addendum1/)"},
        "verified_code_strings": VERIFIED,
    }
    now = Q.utcnow()
    add["frozen_utc"] = now
    add["provenance"] = Q.provenance(__file__, start=t0, inputs=[BASE, SUPERSEDED, sm_p, eb_p, ut_p, wrapper, tests]
                                     + [CHK / k for k in CHK_FILES] + [Q.CACHE / f"q2_head_{h}.npz" for h in Q.HEADS])
    Q.check_freeze()
    need(not ADD.exists(), f"{ADD.name} appeared during generation")
    ADD.write_text(json.dumps(add, indent=1, default=Q._json_default))
    m = Q.md5_file(ADD)
    ADD.with_name(ADD.name + ".md5").write_text(f"{m}  {ADD.name}  {now}\n")
    A.check_addendum(ADD, wrapper)                       # the wrapper's production precondition holds on the written addendum
    Q.check_freeze()                                     # the launch's freeze check still passes with the addendum present
    Q.log(f"addendum written: {ADD} md5 {m}; wrapper precondition PASS; check_freeze PASS")


if __name__ == "__main__":
    main()
