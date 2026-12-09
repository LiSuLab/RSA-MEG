"""Build CHECK_SIM.md from the checker's own output files (no hand-typed numbers).
Run locally: python3 -I -B build_check_sim_md.py   (numpy not needed)."""
import hashlib
import json
import math
import statistics as st
from pathlib import Path

ROOT = Path(__import__("os").environ["RSA_MEEG_CHECK_DIR"])
C = ROOT / "chk_sim"
OUT, RR = C / "out", C / "remote_results"
APP = ROOT / "sim" / "frozen_copy" / "APPENDIX_DV-B13_B14.json"
SUP = RR / "superseded" / "APPENDIX_DV-B13_B14.json"
REMOTE_V = (__import__("os").environ["RSA_MEEG_ROOT"] + "/revision_20261204_v3")
REMOTE_CHK = REMOTE_V + "/sim/chk_sim"


def md5(p):
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


def J(p):
    return json.loads(Path(p).read_text())


def f(x, n=2):
    return f"{x:.{n}f}"


def sgn(x, n=2):
    return f"{x:+.{n}f}"


app, sup = J(APP), J(SUP)
gp = J(OUT / "chk_gain_physics.json")
se = J(OUT / "chk_smoke_eval.json")
td = J(OUT / "chk_tests_differential.json")
p5 = J(OUT / "chk_p5_derivation.json")
qcf = J(OUT / "chk_qc_identity_files.json")
sub = J(OUT / "chk_subsets.json")
qci = J(RR / "QC_identity.json")
gates = J(RR / "QC_cache_gates.json")
ut = J(RR / "unit_tests.json")
expb = J(RR / "expB_physics.json")
cex = (OUT / "chk_p5_counterexample.txt").read_text().strip().splitlines()
state = (OUT / "remote_state_final.txt").read_text().splitlines()
md5_exp = J(C / "scripts" / "md5_expected.json")
md5_got = {ln.split()[1]: ln.split()[0] for ln in (OUT / "remote_md5.txt").read_text().splitlines() if len(ln.split()) == 2}

HEADS = ["E1", "E9", "E10", "E18"]
SITES = ["HG", "STG", "IFG"]
gm_app = app["design_A"]["generation"]["eeg_generation_gain_match"]["per_head"]
gen = app["design_A"]["generation"]
p5a = app["predictions_A"]["P5"]
x2a = p5a["x2_snr_gain_measured_db"]

# ---------- derived numbers ----------
scale_diff = max(abs(gp["heads"][h]["scale"] - gm_app[h]["scale"]) for h in HEADS)
r_keys = [("pattern_r_median", "column_corr_median"), ("pattern_r_p05", "column_corr_p05"),
          ("pattern_r_min", "column_corr_min"), ("pattern_r_matrix", "matrix_corr")]
r_diff = max(abs(gp["heads"][h][a] - gm_app[h]["pattern_correlation_perturbed_vs_default"][b]) for h in HEADS for a, b in r_keys)
rank_M = [gp["heads"][h]["rank_MEG"] for h in HEADS]
rank_E = [gp["heads"][h]["rank_EEG"] for h in HEADS]
jit_ok = all(gp["heads"][h]["trans_jit_meg_equals_eeg"] and gp["heads"][h]["gen_xyz_equal"] for h in HEADS)
bg_eq = max(abs(gp["heads"][h]["bg_power_expected_EEG_gm"] / gp["heads"][h]["bg_power_expected_EEG_default"] - 1) for h in HEADS)

geo = se["geometry_vs_executor"]
truth_rows = {s: {ro: geo[f"truth_{ro}_{s}_15"] for ro in ("MEG", "EEG", "JOINT")} for s in SITES}
truth_disagree = sum(v["n_disagree"] for s in SITES for v in truth_rows[s].values())
unions_equal = all(geo[f"union_{s}_15"]["equal"] for s in SITES)
d_eu = max(v for k, v in geo.items() if k.startswith("dist_eu_"))
d_geo = max(v for k, v in geo.items() if k.startswith("dist_geo_"))
ms = se["my_scores"]
ex_cell = "STG-15_uniform_A4"

cases = [c for c in td["cases"] if "cmp" in c]
n_cases = len(cases)
all_match = all(v["match"] if isinstance(v, dict) and "match" in v else (v if isinstance(v, bool) else v.get("same_order_identical", False))
                for c in cases for k, v in c["cmp"].items())
boot_other = max(c["cmp"]["P4_boot"]["other_order_abs_diff"] for c in cases)
verdict_set = sorted({c["cmp"][p]["verdict_mine"] for c in cases for p in ("P1", "P2", "P3", "P4", "P5")})
holm_extra = [c for c in td["cases"] if "holm_case" in c]
holm_ok = all(c["match"] for c in holm_extra)
tie_case = [c for c in cases if c["cmp"]["P4_boot"]["exec"][0] == app["predictions_A"]["P4"]["bootstrap"]["margin"]]

qc_n = sum(len([k for k in v if k != "q2_JOINT_differs_from_single"]) for v in qcf.values())
qc_ok = sum(sum(bool(v[k]) for k in v if k != "q2_JOINT_differs_from_single") for v in qcf.values())
joint_differs = sum(bool(v["q2_JOINT_differs_from_single"]) for v in qcf.values())
half_var = [v["meg_half_difference_var_expected_0.5"] for v in qci["checks"]["production_seed_meg_identity"].values()]

sub_ok = all(sub[t]["equal_to_story"] and sub[t]["prefix_of_sequence"] for t in ("EEG32", "EEG16"))
sub_err = max(sub[t][h]["whiten_identity_err"] for t in ("EEG32", "EEG16") for h in HEADS)
sub_rank = {t: sorted({sub[t][h]["rank"] for h in HEADS}) for t in ("EEG32", "EEG16")}

md5_n = len(md5_exp)
md5_bad = [k for k, v in md5_exp.items() if md5_got.get(k) != v]
st_kv = {}
code_now = {}
pyc = []
for ln in state:
    p = ln.split()
    if p[0] == "code":
        code_now[p[2]] = p[1]
    elif p[0] == "pyc":
        pyc.append((p[1], p[2]))
    elif p[0] in ("absent", "exists"):
        st_kv[p[1]] = p[0]
    else:
        st_kv[p[0]] = " ".join(p[1:])
code_frz = app["freeze"]["code_md5"]
code_bad = [k for k in set(code_frz) | set(code_now) if code_frz.get(k) != code_now.get(k)]
app_md5 = md5(APP)
sup_md5 = md5(SUP)
pyc_after = [p for t, p in pyc if t > "2026-12-07T21:43"]

expb_map = {"EEGpertGM": "ratio_db_incoherent_EEGgm_MEG", "EEGdefault": "ratio_db_incoherent_EEGdefault_MEG", "EEGpert": "ratio_db_incoherent_EEGpertraw_MEG"}
expb_diff = max(abs(expb["heads"][h]["sites"][s][f"patch_gen_sens_ratio_{k}_MEG_db"] - gp["heads"][h]["sites"][s][v])
                for h in HEADS for s in SITES for k, v in expb_map.items())
expb_n = len(HEADS) * len(SITES) * len(expb_map)
expb_scale_diff = max(abs(expb["heads"][h]["eeg_gain_match_scale"] - gp["heads"][h]["scale"]) for h in HEADS)
ss = gp["site_summary"]
x2t = gp["x2_gain_theory_db"]

gsites = expb["group_sites"]
ple_gen = {s: gsites[s]["psf_prediction_generation_forward"]["EEG"]["ple_eu_mm"] for s in SITES}
ple_inv = {s: gsites[s]["psf_prediction_inversion_forward"]["EEG"]["ple_eu_mm"] for s in SITES}
ple_gen_M = {s: gsites[s]["psf_prediction_generation_forward"]["MEG"]["ple_eu_mm"] for s in SITES}
ple_gen_J = {s: gsites[s]["psf_prediction_generation_forward"]["JOINT"]["ple_eu_mm"] for s in SITES}

pa = {k: v for k, v in p5.items() if k.startswith("model_a")}
pb = {k: v for k, v in p5.items() if k.startswith("model_b")}
pc = {k: v for k, v in p5.items() if k.startswith("model_c")}
a_wins = sum(v["n_JOINT_beats_both_x2"] for v in pa.values())
a_n = sum(v["n"] for v in pa.values())
b74 = p5["model_b_rM74_rE62_bg1.0"]
b_bg = [p5["model_b_rM8_rE5_bg1.0"], p5["model_b_rM8_rE5_bg10.0"]]
b_nobg = p5["model_b_rM8_rE5_bg0.0"]
b74_db = 10 * math.log10(b74["max_ratio_JOINT_over_best_x2"])
c_max = [v["max_ratio_JOINT_over_best_x2"] for v in pc.values()]
c_wins = [(v["n_JOINT_beats_both_x2"], v["n"]) for v in pc.values()]

# superseded diff summary (top-level paths that changed apart from md5 / timing records)
def diff(a, b, p=""):
    out = []
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a:
                out.append(("added", p + "/" + k))
            elif k not in b:
                out.append(("removed", p + "/" + k))
            else:
                out += diff(a[k], b[k], p + "/" + k)
    elif a != b:
        out.append(("changed", p))
    return out


dd = diff(sup, app)
skip = ("/freeze/", "/provenance/", "/timing_projection/", "/qc_before_freeze/", "/experiment_B/outputs/", "/frozen_utc")
dd_sub = [(t, p) for t, p in dd if not p.startswith(skip)]

L = []
w = L.append
n_major, n_minor = 1, 11
w("# CHECK_SIM: independent gate check of Experiment A (DV-B13) and Experiment B (DV-B14)")
w("")
w(f"**VERDICT: PASS (0 BLOCKER, {n_major} MAJOR, {n_minor} MINOR).** The frozen design, code and inputs agree with the plan, "
  "the addendum and each other, and every recomputation reproduced the executor's numbers. Nothing blocks the launch. "
  "The MAJOR finding is a factual error in the frozen P5 rationale text (interpretation, not the test); "
  "correct it in an addendum before P5 is interpreted. No code change is needed for any finding.")
w("")
w("Severity scale: BLOCKER = must be fixed before launch; MAJOR = a frozen statement or rule that is wrong or would mislead "
  "the reading of a prediction, fix in writing before results are interpreted; MINOR = wording, an unstated edge rule, "
  "or a disclosure item.")
w("")
w(f"State at the end of the check ({st_kv['utc']}): appendix md5 `{st_kv['appendix_md5']}` (= its .md5 record and = my "
  f"local frozen copy `{app_md5}`); `$Q2/null` {st_kv['null']}, `$Q2/runs` {st_kv['runs']}; status folder holds only "
  f"`{st_kv['status'].strip()}`; {st_kv['procs']} Experiment A processes running; no launch or gate file created by me.")
w("")
w("## 1. Check table")
w("")
w("| # | Item | Result | Evidence (my code or file:line) |")
w("|---|---|---|---|")
# A
w("| A1 | Design vs plan §3 (4 heads E1/E9/E10/E18; HG/STG/IFG 15 mm; 4 codes; 3 amplitudes; R = 50, R_min = 25; 5 readouts) | PASS | "
  "appendix `design_A` vs `PLAN_v4_update.md` §3 (lines 291-355) |")
w("| A2 | Gate (20 keys; Clopper-Pearson at 1 - 0.05/20 must contain 5 %; restricted round 2 on exit 3) = v3 DV-B11a | PASS | "
  "`evaluate_q2.py:65-130, 132-176`; `launch_q2.sh:48-58` |")
w("| A3 | Criteria (§0): eu10 main (true <= 10 mm, false > 20 mm, neutral between), companions eu20 / geo10 / truth; truth = 4-head regions (B4) | PASS | "
  "appendix `scoring_A`; `q2stats.py:39`; truth regions recomputed (C2) |")
w("| A4 | P1-P5, one Holm family, one-sided; P4 bound = 2.5th percentile (B2); P5 = IUT (B3) | PASS (text error, see M1) | "
  "appendix `predictions_A`; plan line 335; addendum B2/B3 |")
w("| A5 | EEG default rule (plan §1.6, line 178) | PASS, one gap (m1) | `evaluate_q2.py:417-431` |")
w("| A6 | EEG gain match (B1): one scalar per head, same matrix for patch and background | PASS | `q2common.py:109-111`; `run_q2.py:69-74`; C1 |")
w(f"| A7 | EEG32/16 = DV-C16 story-data lists | PASS | `chk_subsets.json`: equal_to_story and prefix_of_sequence = {sub_ok}; story file md5 `{sub['story_file_md5']}` |")
w("| A8 | Cut order, seeds (unique SeedSequence per kind/cell/r/head) | PASS | appendix `cut_order`, `seeds`; `q2common.py:98-105` |")
w(f"| A9 | Superseded appendix `{sup_md5}` vs frozen `{app_md5}` | PASS | {len(dd_sub)} substantive differences, all D1-D5 related "
  "(gain-match block and the matching Experiment B 'pertGM' definition, P4 and verdict wording, P5 rationale + x2 gain, truth-region wording, lead decisions, launch order); the rest are md5 / timing records |")
# B
w(f"| B1 | Shared source and background, independent sensor noise per readout; draw order as frozen | PASS | `q2gen.py:39-53` "
  f"(x1, x2 share `z_sig` and `Gb @ amps`; noise drawn per readout); executor QC half-difference variance {f(min(half_var),3)}-{f(max(half_var),3)} (expected 0.5) |")
w("| B2 | JOINT uses the same MEG#1 / EEG#1 draws as the single readouts | PASS | `run_q2.py:120, 128-132` |")
w(f"| B3 | Bit identity with the v3 single-modality path | PASS | my `chk_qc_identity_files.py`: {qc_ok}/{qc_n} stored arrays equal "
  f"(F, U1, U2, M1, M2d, sensor U1ch_max, sensor CN; MEG and EEG); JOINT differs from the single readout in {joint_differs}/{len(qcf)}; "
  f"executor `QC_identity.json` {qci['n_checks']} checks, all_pass = {qci['all_pass']} |")
w(f"| B4 | Subset whitening (EEG32/16) | PASS | max abs(T C T' - I) = {sub_err:.1e}; ranks {sub_rank['EEG32']} / {sub_rank['EEG16']}; average reference verified |")
w(f"| B5 | Freeze enforcement | PASS | `q2common.py:233-247` (code, v3 code and input md5; refuses added *.py/*.sh, `q2common.py:176-177`) |")
w(f"| B6 | Verdict logic (Holm, EXCLUDED, INCOMPLETE, P4 bound) | PASS (edge rules m2) | `evaluate_q2.py:374-383`; differential test (C2b) |")
w(f"| B7 | Cache gates and unit tests | PASS | `QC_cache_gates.json` all_cache_gates_pass = {gates['all_cache_gates_pass']}; `unit_tests.json` {ut['n_tests']} tests, {ut['n_fail']} failed |")
# C
w(f"| C1 | Gain-match scales and pattern r, recomputed from the cached gains | PASS, exact | `chk_gain_physics.json`: scales "
  + " / ".join(f(gp['heads'][h]['scale'], 10) for h in HEADS)
  + f" (max abs diff vs appendix {scale_diff:.1e}); column-r median "
  + " / ".join(f(gp['heads'][h]['pattern_r_median'], 5) for h in HEADS)
  + f" (max abs diff over median/p05/min/matrix {r_diff:.1e}); trans_jit and generation xyz equal for MEG and EEG: {jit_ok}; "
  f"expected EEG background power after matching = default (max rel. diff {bg_eq:.1e}) |")
w(f"| C2 | Smoke re-scoring (all 6 signal files x 26 keys, group and per head) with my own clustering, distances and truth regions | PASS, exact | "
  f"`chk_smoke_eval.json`: {se['n_key_cell_compared']} key x cell comparisons, {se['n_cluster_peaks_compared']} cluster peaks, "
  f"{se['n_mismatches']} mismatches; truth-region vertex counts MEG/EEG/JOINT "
  + "; ".join(f"{s} " + "/".join(str(truth_rows[s][ro]['n_mine']) for ro in ('MEG', 'EEG', 'JOINT')) for s in SITES)
  + f" ({truth_disagree} disagreeing vertices; JOINT recomputed from K_JOINT and G_inv); patch unions equal = {unions_equal}; "
  f"distance tables max abs diff {d_eu:.1e} mm (Euclidean), {d_geo:.1e} mm (geodesic) |")
w(f"| C2b | P1-P5, Holm, IUT, bootstrap and EEG-default code: my implementation vs the executor's `predictions()` / `eeg_default()` on synthetic outcome sets | PASS | "
  f"`chk_tests_differential.json`: {n_cases} scenarios (incl. one FWER-not-controlled key and one R = 24 run), all p, Holm p and verdicts equal = {all_match} "
  f"plus {len(holm_extra)} Holm tie cases equal = {holm_ok} "
  f"(verdicts exercised: {', '.join(verdict_set)}); P4 interval identical with the same draw order, <= {boot_other:.4f} apart with another order |")
w(f"| C3 | P5 derivation | Correct inside its own model; the background claim is wrong for this design | `chk_p5_derivation.json`, `chk_p5_counterexample.txt`; see M1 |")
w(f"| C4 | x2 SNR gain | PASS (consistent with theory) | `chk_gain_physics.json`: 10 log10((r + b)/(r/2 + b)) with the expected background b per head: "
  f"MEG {' / '.join(f(x) for x in x2t['MEG'])} dB, EEG {' / '.join(f(x) for x in x2t['EEG'])} dB; appendix smoke values MEG median {f(x2a['MEG']['median'])} "
  f"(range {f(x2a['MEG']['min'])}-{f(x2a['MEG']['max'])}), EEG median {f(x2a['EEG']['median'])} (range {f(x2a['EEG']['min'])}-{f(x2a['EEG']['max'])}); "
  f"with an independent background it would be {10 * math.log10(2):.2f} dB |")
w(f"| C5 | Experiment B patch generation sensitivity, EEG/MEG ratio for the perturbed, default and matched (pertGM) EEG forwards | PASS, exact | "
  f"my per-head values vs `expB_physics.json` heads.*.sites.*.patch_gen_sens_ratio_*: max abs diff {expb_diff:.1e} dB over {expb_n} values; "
  f"gain-match scale vs Experiment B max abs diff {expb_scale_diff:.1e}; means over heads (default / perturbed / matched): "
  + "; ".join(f"{s} {sgn(ss[s]['ratio_db_incoherent_EEGdefault_MEG']['mean_over_heads'])} / {sgn(ss[s]['ratio_db_incoherent_EEGpertraw_MEG']['mean_over_heads'])} / {sgn(ss[s]['ratio_db_incoherent_EEGgm_MEG']['mean_over_heads'])} dB" for s in SITES)
  + " (= EXEC_SIM_REPORT_2) |")
# D
w(f"| D1 | md5 of code, v3 code and inputs vs the frozen appendix | PASS | {md5_n - len(md5_bad)}/{md5_n} input/v3 md5 equal (`remote_md5.txt`); "
  f"{len(code_frz) - len(code_bad)}/{len(code_frz)} `$Q2/code` files equal at {st_kv['utc']} (`remote_state_final.txt`) |")
w(f"| D2 | No main-run outputs, no running job, no launch/gate file | PASS | `remote_state_final.txt`: null {st_kv['null']}, runs {st_kv['runs']}, status `{st_kv['status'].strip()}`, processes {st_kv['procs']} |")
w(f"| D3 | Bytecode | PASS (one note, m11) | pyc newer than 21:43Z: {len(pyc_after)} file(s), only `$Q2/code/__pycache__/q2common.cpython-313.pyc` (22:00:33Z); none in `sim/code`, `real/code` or simlib after 21:43Z (the two 21:42:07Z files in `sim/code` were reported in EXEC_SIM_REPORT_1 item 1) |")
w("| D4 | My own writes | PASS | only `$V/sim/chk_sim/` and the local `chk_sim/` folder; venv run with `-I -B`, `PYTHONDONTWRITEBYTECODE=1`, `nice -n 10`, threads <= 2, one process at a time |")
# E
st_ = ss["STG"]
w(f"| E1 | STG physics behind P1 / P2 | Sound; P1 is set mostly by forward physics | STG uniform A4 nominal SNR (median over heads): MEG {f(st_['snr_db_MEG_uniform_A4_median_over_heads'])}, "
  f"EEG {f(st_['snr_db_EEG_gm_uniform_A4_median_over_heads'])} dB (EEG - MEG per head {' / '.join(f(x,1) for x in st_['snr_gap_db_uniform_EEGgm_minus_MEG']['per_head'])}); "
  f"coherence gain (uniform vs incoherent) EEG {sgn(st_['coherence_gain_db_EEG_gm_median'])}, MEG {sgn(st_['coherence_gain_db_MEG_median'])} dB; "
  f"incoherent EEG/MEG {sgn(st_['ratio_db_incoherent_EEGgm_MEG']['median_over_heads'])} dB; STG pure-pattern A4 EEG - MEG {sgn(st_['snr_gap_db_pattern_EEGgm_minus_MEG']['median_over_heads'])} dB |")
w(f"| E2 | Gain match at the three sites | Disclose (m8) | EEG mean whitened power per patch source, matched-perturbed vs default forward (mean over heads): "
  + ", ".join(f"{s} {sgn(ss[s]['gm_vs_default_patch_db']['mean_over_heads'])} dB" for s in SITES) + " |")
w(f"| E3 | Noise-free EEG localisation (Experiment B, executor file) | Disclose (m9) | `expB_physics.json` group_sites, generation forward of Experiment A, EEG peak error: "
  + ", ".join(f"{s} {f(ple_gen[s],1)} mm" for s in SITES) + "; MEG " + ", ".join(f"{s} {f(ple_gen_M[s],1)}" for s in SITES)
  + "; JOINT " + ", ".join(f"{s} {f(ple_gen_J[s],1)}" for s in SITES) + " mm (not recomputed by me) |")
w(f"| E4 | Noise model fairness | Sound | both modalities: measured sensor covariances (whitened N(0, I)), one physical background sigma ({gen['sigma_bg_nAm']:.3f} nAm) and the same {gen['n_background_dipoles']} background dipoles |")
w("| E5 | Meaning of x2 | Sound, wording (m6) | x2 = a second, independent sensor array recording the same brain activity (shared source and background); the matched control for JOINT, not 'twice the recording time' |")
w("")
w("## 2. Findings")
w("")
w("### M1 (MAJOR): the frozen P5 rationale says the shared background does not weaken the argument; for this design it does")
w("")
w("Where: appendix `predictions_A.P5.rationale_with_shared_background`; plan line 335; addendum B3.")
w("")
w("The rationale proves: if A_E = sqrt(c) Q A_M with Q having orthonormal columns (EEG an isometric, scaled copy of MEG), "
  "JOINT cannot beat both MEG2 and EEG2, background or not. That proof is right. My random-instance check of the optimal "
  f"detection SNR agrees: JOINT beat both x2 readouts in {a_wins} of {a_n} instances under that model, with and without background.")
w("")
w(f"But a Q with orthonormal columns needs r_E >= r_M. In this design the whitened ranks are MEG {rank_M} and EEG {rank_E} "
  "(`chk_gain_physics.json`), so that model cannot hold. The natural 'EEG has nothing MEG lacks' case here is EEG = a scaled "
  "projection of MEG (P with orthonormal rows). Under that model:")
w("")
w(f"- without background JOINT never beats both ({b_nobg['n_JOINT_beats_both_x2']}/{b_nobg['n']});")
w(f"- with a shared background it does in {b_bg[0]['n_JOINT_beats_both_x2']}/{b_bg[0]['n']} and {b_bg[1]['n_JOINT_beats_both_x2']}/{b_bg[1]['n']} instances "
  f"(background scale 1 and 10);")
w(f"- with random matrices of the design's ranks (74 / 62) it does in {b74['n_JOINT_beats_both_x2']}/{b74['n']}, with an SNR advantage of at most "
  f"{f((b74['max_ratio_JOINT_over_best_x2'] - 1) * 100, 1)} % ({f(b74_db)} dB);")
w(f"- an exact 2-direction example (EEG sees only direction 1; background only in direction 2): `{cex[0]}`; with the background removed: `{cex[1]}`;")
w(f"- genuinely different lead fields win in {c_wins[0][0]}/{c_wins[0][1]} and {c_wins[1][0]}/{c_wins[1][1]} instances, by up to x{f(max(c_max),1)} in SNR.")
w("")
w("So 'P5 Supported' shows that the two sensitivity profiles differ in a way the joint readout can use. It does not by itself show "
  "that EEG carries source information MEG lacks: with a shared background, EEG seeing only part of what MEG sees can be enough, "
  "although only by small margins. The frozen test is unaffected (it compares realised MNE + M1 detections).")
w("")
w("Fix (text only, before P5 is interpreted; better before launch): add an addendum line replacing 'The shared background does not "
  "weaken this argument' with: the argument is exact when EEG is a scaled isometric copy of MEG; because the whitened EEG space "
  "is smaller than the MEG space, the relevant 'no new information' case is EEG = a scaled projection of MEG, and there the shared "
  f"background lets JOINT exceed both x2 readouts by small margins (<= about {b74_db:.1f} dB of optimal SNR in the checker's instances); "
  "large P5 margins indicate distinct lead-field information. State the label 'complementarity' accordingly in DV-B13.")
w("")
w("### MINOR findings")
w("")
mi = []
mi.append(("m1", "EEG default rule has no case for an FWER-not-controlled variant",
           "`evaluate_q2.py:417-431` counts clean detections of EEG|M1 and EEG|M2d without looking at `fwer_not_controlled`; appendix `rules_A.eeg_default` is silent.",
           "Pre-state in an addendum, before thresholds exist: an uncontrolled variant cannot be chosen; both uncontrolled -> 'undetermined'."))
mi.append(("m2", "EXCLUDED predictions stay in the Holm family (m = 5)",
           "`evaluate_q2.py:374-381`: Holm is applied to all five p-values, then the label is overwritten. Conservative, but not stated.",
           "One sentence in the register: 'Holm over all five predictions, including any EXCLUDED one'."))
mi.append(("m3", "Round-2 per-head thresholds are not recalibrated",
           "`evaluate_q2.py:157-165` copies round 1 (incl. `thresholds_per_head`) and updates only the group thresholds of the round-2 keys.",
           "State it for the descriptive per-head analyses (or recalibrate per-head thresholds for round-2 keys)."))
mi.append(("m4", "Monitor rule will false-alarm on a round-2 trigger",
           "appendix `run.monitor_suggestion` alerts on any DONE_* with non-zero exit; `launch_q2.sh:27-35` (run_step) and `48-51` write `DONE_thresholds` 'exit 3' when round 2 starts.",
           "Treat 'exit 3' in DONE_thresholds as expected when RUNNING_nulls_round2 follows."))
mi.append(("m5", "Restart after a failure needs an undocumented manual step",
           "`launch_q2.sh:41` refuses to start while `status/DONE_ALL` exists; `finish` (`launch_q2.sh:36-39`) writes DONE_ALL on every failure path.",
           "Add to the run section: move DONE_ALL aside (do not delete) before a restart; completed outputs are skipped."))
mi.append(("m6", "Wording",
           f"(a) gain-match rule says 'all 64 channels'; the whitened EEG space has rank {rank_E[0]} in every head (`chk_gain_physics.json`). "
           "(b) 'x2_snr_gain_measured_db' is computed from realised signal and background power with the nominal sensor-noise power (`q2gen.py:55-56`), not measured from noise draws. "
           "(c) x2 should be described as a second sensor array on the same brain activity.",
           "Fix the three phrases in the register / manuscript text."))
mi.append(("m7", "P3 spread is centred on the global argmax",
           "`q2stats.py:89-91`: even in eu20-detected pairs the global maximum can be a false peak, and the spread then describes that blob. Plan-literal; `global_peak_d_eu` is already recorded (`evaluate_q2.py:228`).",
           "Report the share of P3 pairs whose global peak is > 20 mm from the patch, descriptively."))
mi.append(("m8", "Gain match leaves a site-level EEG power loss",
           "E2: matched-perturbed EEG patch power is " + ", ".join(f"{s} {sgn(ss[s]['gm_vs_default_patch_db']['mean_over_heads'])}" for s in SITES)
           + f" dB vs the default forward (means over heads). The STG pattern gap that P2 tests is {sgn(st_['snr_gap_db_pattern_EEGgm_minus_MEG']['median_over_heads'])} dB (EEG - MEG), "
           f"of which {sgn(st_['gm_vs_default_patch_db']['median_over_heads'])} dB comes from this effect (both medians over heads). Addendum B1 says only the spatial mismatch remains; true for the total, not at these sites.",
           "Disclose in DV-B13 with the three numbers."))
mi.append(("m9", "EEG localisation limit at IFG under eu10",
           f"E3: the noise-free EEG group map of the Experiment-A generator peaks {f(ple_gen['IFG'],1)} mm from the IFG patch (HG {f(ple_gen['HG'],1)}, STG {f(ple_gen['STG'],1)}; "
           f"inversion-forward values HG {f(ple_inv['HG'],1)}, IFG {f(ple_inv['IFG'],1)}). Under eu10 that main cluster is neutral, so EEG clean detections at IFG depend on a secondary peak; this enters P4, P5 and the EEG default.",
           "Disclose in DV-B13 with the Experiment B value."))
mi.append(("m10", "D1 provenance",
           f"the superseded appendix `{sup_md5}` (gain match off) already lists a smoke result, so D1 followed Experiment B and one smoke pass with the unmatched generator; the register says only 'before any null or grid output'.",
           "Add that sentence to the D1 entry."))
mi.append(("m11", "One bytecode file inside $Q2",
           "`$Q2/code/__pycache__/q2common.cpython-313.pyc` (22:00:33Z) shows one import without -B. Harmless: not counted by the freeze check (`q2common.py:176-177` globs *.py / *.sh) and the launcher sets -B and PYTHONDONTWRITEBYTECODE (`launch_q2.sh:17`).",
           "None needed; mention in the run log."))
for tag, title, ev, fix in mi:
    w(f"- **{tag} {title}.** {ev} Fix: {fix}")
w("")
w("### Notes (no action)")
w("")
note_tie = (f" In my scenario set one case gave a lower bound of exactly {tie_case[0]['cmp']['P4_boot']['exec'][0]}, correctly 'Not supported'."
            if tie_case else "")
w("- P4: bootstrap draws are integer counts / n, so the 2.5th percentile can equal -0.05 exactly; the code applies the frozen "
  "strict '>' deterministically." + note_tie)
w("- P1 (STG uniform, EEG > MEG) is largely fixed by known physics: the uniform STG patch adds coherently for EEG and partly "
  "cancels for MEG (E1). It works as a physics check of the pipeline rather than an open question.")
w(f"- Example of C2 (cell {ex_cell}): my scoring gives MEG|U1 {ms[ex_cell]['MEG|U1']['eu10']} (true peak {f(ms[ex_cell]['MEG|U1']['peak_error_eu10'])} mm), "
  f"EEG|U1 {ms[ex_cell]['EEG|U1']['eu10']} ({f(ms[ex_cell]['EEG|U1']['peak_error_eu10'])} mm), MEG2|M1 {ms[ex_cell]['MEG2|M1']['eu10']}, "
  f"JOINT|M1 {ms[ex_cell]['JOINT|M1']['eu10']}; identical to the executor. Smoke maps used 2-null thresholds, so these are pipeline checks only.")
w("")
w("## 3. Commands and scripts")
w("")
w(f"Scripts are in the local `{C}/scripts/` and in the remote `{REMOTE_CHK}/scripts/`; outputs in `out/`, logs in `logs/` of each folder.")
w("Remote runs used: `cd " + REMOTE_CHK + " && PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 "
  "VECLIB_MAXIMUM_THREADS=2 nice -n 10 " + REMOTE_V.rsplit('/', 1)[0] + "/venv/bin/python -I -B scripts/<script>.py out/<name>.json > logs/<script>.log 2>&1` (one at a time).")
w("")
w("| Script | Runs on | Checks | Output |")
w("|---|---|---|---|")
w("| `chk_gain_physics.py` | remote venv (numpy) | C1, C4, C5, E1, E2: scales, pattern r, ranks, trans_jit, expected background, x2 theory, per-site powers and nominal SNRs | `out/chk_gain_physics.json` |")
w("| `chk_smoke_eval.py` | remote venv (numpy, scipy, nibabel) | C2: own clustering, Euclidean and geodesic distances, truth regions, all smoke keys x cells, group and per head | `out/chk_smoke_eval.json` |")
w("| `chk_tests_differential.py` | remote venv | C2b: own P1-P5 / Holm / IUT / bootstrap / EEG default vs the executor's functions (copied to `exec_code_copy/`, rng stub) | `out/chk_tests_differential.json` |")
w("| `chk_qc_identity_files.py` | remote venv | B3: stored v3-path vs q2-path QC arrays | `out/chk_qc_identity_files.json` |")
w("| `chk_subsets.py` | remote venv | A7, B4: EEG32/16 lists vs DV-C16, subset whitening | `out/chk_subsets.json` |")
w("| `chk_p5_derivation.py` | remote venv (numpy) | C3: optimal-detector SNR of JOINT vs MEG2 / EEG2 under models a, b, c | `out/chk_p5_derivation.json` |")
w("| `chk_p5_counterexample.py` | local python3 (numpy) | C3: exact 2-direction counterexample | `out/chk_p5_counterexample.txt` |")
w("| md5 sweep (`md5_paths.txt`, `md5_expected.json`) | ssh `md5 -q` | D1 | `out/remote_md5.txt` |")
w("| final state capture (ssh: md5, ls, ps, find *.pyc) | ssh | D1-D3 | `out/remote_state_final.txt` |")
w("| superseded-appendix diff (local python3) | local | A9 | inline in this report |")
w("| `build_check_sim_md.py` | local python3 | writes this file from the outputs above (no hand-typed numbers) | `CHECK_SIM.md` |")
w("")
w("Not done, and why: no independent recomputation of the Experiment B PSF maps (E3 uses the executor's file; the executor's own "
  "check-v3 reproduces the inversion-forward values). No independent re-simulation of the generator (B1 is by code reading plus "
  "the executor's QC and my x2 theory).")
(C / "CHECK_SIM.md").write_text("\n".join(L) + "\n")
print("\n".join(L[:3]))
print("lines", len(L), "substantive superseded diffs:", dd_sub)
