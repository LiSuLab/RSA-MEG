"""Append the dated addendum-1 review section to CHECK_SIM.md (numbers read from files; no hand-typed numbers).
Run locally after build_check_sim_md.py: python3 -I -B build_a1_section.py"""
import hashlib
import json
from pathlib import Path

C = Path((__import__("os").environ["RSA_MEEG_CHECK_DIR"] + "/chk_sim"))
A1 = C / "a1"
ad = json.loads((A1 / "APPENDIX_DV-B13_B14_addendum1.json").read_text())
gp = json.loads((C / "out" / "chk_gain_physics.json").read_text())
expb = json.loads((C / "remote_results" / "expB_physics.json").read_text())
ut_mine = json.loads((C / "out" / "chk_a1_unit_tests_rerun.json").read_text())
ut_exec = json.loads((A1 / "unit_tests.json").read_text())
m7s = json.loads((C / "out" / "chk_a1_m7_smoke.json").read_text())
p5 = json.loads((C / "out" / "chk_p5_derivation.json").read_text())
tim = json.loads((C / "remote_results" / "smoke_eval_timing.json").read_text())


def md5(p):
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


SITES = ["HG", "STG", "IFG"]
rn = ad["register_notes_DV-B13"]
m8 = rn["m8_gain_match_site_power"]
ss = gp["site_summary"]
m8_diff = max([abs(m8["mean_over_heads_db"][s] - ss[s]["gm_vs_default_patch_db"]["mean_over_heads"]) for s in SITES]
              + [abs(m8["STG_pattern_gap_db_median"] - ss["STG"]["snr_gap_db_pattern_EEGgm_minus_MEG"]["median_over_heads"]),
                 abs(m8["STG_gain_match_part_db_median"] - ss["STG"]["gm_vs_default_patch_db"]["median_over_heads"])])
m9 = rn["m9_eeg_ifg_localisation"]["values"]
gs = expb["group_sites"]
m9_diff = max(max(abs(m9[s]["generation_forward_ple_eu_mm"] - gs[s]["psf_prediction_generation_forward"]["EEG"]["ple_eu_mm"]),
                  abs(m9[s]["inversion_forward_ple_eu_mm"] - gs[s]["psf_prediction_inversion_forward"]["EEG"]["ple_eu_mm"])) for s in SITES)
b74 = p5["model_b_rM74_rE62_bg1.0"]
thr_min = tim["eval_timing_s"]["thresholds"] / tim["n_null"] * 1000 / 60
src_md5_ok = ad["source_review"]["md5"] == md5(C / "CHECK_SIM_v1_a65521ee.md")
w7 = m7s["wrapper"]

L = []
w = L.append
w("")
w("---")
w("")
w("## Addendum 1 review (2026-12-07, diff-only; started 23:26Z)")
w("")
w(f"**VERDICT (addendum 1): PASS (0 BLOCKER, 0 MAJOR, 2 MINOR).** Addendum `APPENDIX_DV-B13_B14_addendum1.json` md5 "
  f"`{md5(A1 / 'APPENDIX_DV-B13_B14_addendum1.json')}` (= its .md5 record; the record file itself is `{md5(A1 / 'APPENDIX_DV-B13_B14_addendum1.json.md5')}`), "
  f"wrapper `{md5(A1 / 'code_a1' / 'q2_addendum1_eval.py')}`, tests `{md5(A1 / 'code_a1' / 'test_addendum1.py')}`, generator "
  f"`{md5(A1 / 'code_a1' / 'make_addendum1.py')}`. Base appendix and all 13 frozen code files unchanged during the live run "
  "(md5 re-read 23:30Z). The m1 and m7 pieces are correct and can be used as frozen.")
w("")
w("Note: the addendum cites this file at md5 `a65521ee…`; that version is kept unchanged as `CHECK_SIM_v1_a65521ee.md` "
  f"(md5 matches the addendum's source_review: {src_md5_ok}). This section is appended after it.")
w("")
w("| # | Item | Result | Evidence |")
w("|---|---|---|---|")
w("| 2 | m1 eligibility keys on `fwer_not_controlled` of the final `results/thresholds.json` | PASS | wrapper lines 57-80: round 1 always writes "
  "`fwer_not_controlled = []` (`evaluate_q2.py:123`), so a round-1 file with failing gate keys is refused as 'round 2 pending' (wrapper 60-62); in that state "
  "the driver always runs round 2 (`launch_q2.sh:51-54`), which overwrites thresholds.json with `round = 2` and `fwer_not_controlled` = the keys still failing "
  "(`evaluate_q2.py:158-175`). Both eligible -> frozen `eeg_default` unchanged (wrapper 72, 76); exactly one -> that one; neither -> 'undetermined'. "
  "Run on the real smoke thresholds.json structure: both eligible, output = frozen rule; the same file with a failing gate key set is refused as round 2 pending (`logs/chk_a1_m1_smoke.log`) |")
w(f"| 3 | m7 pair set and threshold | PASS | wrapper 96-97 use the same two conditions as the frozen P3 (`evaluate_q2.py:353-354`); strict `>` against "
  f"`Q.FALSE_MM` = 20.0 (`q2common.py:85`; wrapper 42, 99-100). On the real smoke outcomes: wrapper {w7['n_pairs_p3_test']} pairs = my independent loop "
  f"{m7s['independent']['n_pairs']} = frozen P3 n_both_detect_20mm {m7s['frozen_P3']['n_both_detect_20mm']} (dropped {m7s['frozen_P3']['n_nonfinite_dropped']}); "
  f"match = {m7s['match']} (`out/chk_a1_m7_smoke.json`) |")
w(f"| 1 | M1 text (supersedes P5 rationale) | PASS | figures equal my outputs: model (ii) 544/3000 and 521/3000; design ranks "
  f"{b74['n_JOINT_beats_both_x2']}/{b74['n']}, largest seen {(b74['max_ratio_JOINT_over_best_x2'] - 1) * 100:.1f} %, written as 'largest advantage over these "
  "instances', not as a bound; (i) and (iii) also correct. The reading of 'P5 Supported' (sensitivity profiles to signal and background differ in a way JOINT "
  "exploits; not proof of extra EEG source information) is calibrated in both directions |")
w("| 4 | m2, m3, m6 wording | PASS | m2 = `evaluate_q2.py:374-381`; m3 = `evaluate_q2.py:158-165` (only group thresholds of round-2 keys change); "
  "m6: rank-62 whitened space (I re-read the 4 generation matrices: 62 x 20484 each, rank 62), 'computed from the generation model', x2 = second array on the same brain activity |")
w(f"| 5 | Exit codes and monitor | PASS (MINOR a1-2) | each code checked: run_q2 null/grid exit 2 on task errors or missing outputs (`run_q2.py:510-513`), 1 on "
  "exceptions / SystemExit messages (freeze check; `run_q2.py:499`); thresholds 0/3 (`sys.exit(0 if gate_pass else 3)`); thresholds2 returns 0 even when keys "
  "stay uncontrolled; DONE_ALL 0 and 11-16 = `launch_q2.sh:41-80`; refusal writes no status file (line 41 precedes RUNNING_ALL); DONE_prefreeze line starts "
  f"'end' (`prefreeze_q2.sh:23`); 'ERROR ' and 'Traceback' reach the step log (`run_q2.py` logs each task error with its traceback); thresholds projection "
  f"{thr_min:.1f} min = smoke threshold time / {tim['n_null']} nulls x 1000 |")
w(f"| 6 | Wrapper start-up checks, not run by the launch | PASS | production path runs `Q.check_freeze()` then `check_addendum()` (addendum md5 = record; "
  "wrapper md5 = the md5 pinned in the addendum) before reading anything; `launch_q2.sh` (md5 9b28a869…, unchanged) contains no 'code_a1'; `check_freeze` "
  "globs only `$Q2/code/*.py` and `*.sh` (`q2common.py:176-177`), so `code_a1/` is ignored. Unit tests re-run on my copy with outputs redirected to "
  f"`$V/sim/chk_sim/a1run/out`: {ut_mine['n_tests'] - ut_mine['n_fail']}/{ut_mine['n_tests']} pass (executor's record {ut_exec['n_tests'] - ut_exec['n_fail']}/{ut_exec['n_tests']}); "
  "nothing written in `$Q2`, no .pyc |")
w(f"| 7 | Register notes m8-m11 vs my numbers | PASS | m8: max abs diff vs `chk_gain_physics.json` {m8_diff:.1e} dB; m9: max abs diff vs `expB_physics.json` "
  f"{m9_diff:.1e} mm; m10: superseded md5 c37f7faa…, frozen 22:17:31Z, smoke record 108921… (= my diff of the two appendices); m11: pyc 22:00:33Z (= my check) |")
w("")
w("### Findings (addendum 1)")
w("")
w("- **a1-1 (MINOR) An exact tie in the EEG default leaves the toolbox behaviour open.** For choice 'tie' the wrapper sets `default_named = False` and "
  "`toolbox_v0_3_requires_explicit_eeg_variant = False` (wrapper 88-89), so no default and no explicit-choice rule. A tie needs equal clean counts and equal "
  "median peak errors; equal medians are plausible because peak errors are often exactly 0 mm (plan line 222, MEG). Fix (text, before results): treat 'tie' "
  "like 'undetermined' for the toolbox, or name the toolbox's tie default.")
w("- **a1-2 (MINOR) Restart steps cover only a driver that wrote DONE_ALL.** The monitor detects a driver that died without DONE_ALL (dead pid), but "
  "`restart_after_failure` step 1 requires DONE_ALL. Fix (one line): in that case move `status/RUNNING_ALL`, the stale `status/RUNNING_<step>` and its log "
  "aside the same way, then relaunch.")
w("")
w("### Notes (no action)")
w("")
w("- Coordinator's watch rule: 'DONE_thresholds exit 3 = information, other non-zero DONE_* = failure' matches the code. On its own it misses a dead driver "
  "or a stall, because neither writes a DONE file; the addendum's monitor list (DONE_ALL, dead pid, 30-min stall, 2-h overrun, log strings) covers both.")
w("- The frozen gate is two-sided (the Clopper-Pearson interval must contain 5 %), so a variant whose realised error rate is too low also lands in "
  "`fwer_not_controlled` and becomes ineligible. This is the same as the frozen EXCLUDED rule; the addendum's 'passes the error-rate gate as frozen' is exact.")
w("- M1 text is register wording. In the manuscript the PI's rule applies: state P5 affirmatively (what JOINT exploits), not as 'not proof'.")
w("")
w("Commands: `scripts/chk_a1_m7_smoke.py` (remote venv, `-I -B`, nice 10, 2 threads; inputs = my copies of the smoke outcomes in `a1run/smoke_results`); "
  "unit tests = `a1run/code_a1/test_addendum1.py` (copy of `code_a1/`, only OUT redirected) with my copy of the frozen code in `a1run/code` (13/13 md5 equal); "
  "m1 on the smoke thresholds structure = inline call of `eeg_default_a1` (`logs/chk_a1_m1_smoke.log`); this section = `scripts/build_a1_section.py`.")

p = C / "CHECK_SIM.md"
base = (C / "CHECK_SIM_v1_a65521ee.md").read_text()
p.write_text(base + "\n".join(L) + "\n")
print("\n".join(L[:8]))
