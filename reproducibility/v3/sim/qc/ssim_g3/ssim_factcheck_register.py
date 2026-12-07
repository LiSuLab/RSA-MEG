"""Adds W-B-file cross-checks and a register block (panel claim -> value -> field path -> verdict) to PANEL_FACTCHECK.json."""
import sys, json, hashlib
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from ssim_g3 import RES, OUT
P = OUT / "PANEL_FACTCHECK.json"
F = json.loads(P.read_text())
CODES = ["uniform", "heterogeneous", "mixed", "pure_pattern"]
cfg = json.loads((Path(str(RES).replace("results", "code")) / "sim_config.json").read_text())
for mod in ("meg", "eeg"):
    cs = json.loads((RES / f"cell_summary_{mod}.json").read_text())["cells"]
    def csum(lv, m, codes=CODES):
        ks = [f"{mod}_{c}_{s}_{r}_{lv}|MNE|{m}|20|maxstat" for c in codes for s in ("HG", "STG", "IFG") for r in (5, 15)]
        return {"n_cells": len(ks), "n": sum(cs[k]["n_realisations"] for k in ks), "n_detected": sum(cs[k]["n_detected"] for k in ks),
                "n_true": sum(cs[k]["n_only_true"] + cs[k]["n_true_plus_false"] for k in ks)}
    F[f"{mod}_CS_sums"] = {f"{lv}|{m}|{g}": csum(lv, m, CODES if g == "all" else [g])
                           for lv in ("E2", "S2") for m in ("M1", "M1rep2", "U1", "U1rep2") for g in ["all"] + CODES}
F["definitions"] = {
    "sd": "config outcomes.sd: " + cfg["outcomes"]["sd"] + ". Spread around the TRUE patch centroid in mm: grows with both map width and displacement, false clusters included.",
    "extent": "groupb_metrics: |S| = number of suprathreshold vertices (of 5124), all clusters; size only, no location.",
    "S2": "config amplitude.convention_secondary: " + cfg["amplitude"]["convention_secondary"],
    "rep2": "config grid tag: 2-rep variant = first 2 of the 8 repetitions of the same trials; rep2 keys are not gate keys (thresholds_<mod>.json gate_keys)"}
PF = "PANEL_FACTCHECK.json"
F["register"] = [
 {"item": 1, "claim": "MEG M1 392->92 all, 297->40 true (of 600)", "value": [392, 92, 297, 40], "path": PF + ":meg_item1_rep2.{M1,M1rep2}.{n_detected,n_true_detected}", "verdict": "CONFIRMED"},
 {"item": 1, "claim": "EEG M1 338->87 all, 109->22 true", "value": [338, 87, 109, 22], "path": PF + ":eeg_item1_rep2.{M1,M1rep2}.{n_detected,n_true_detected}", "verdict": "CONFIRMED"},
 {"item": 1, "claim": "M1rep2 realised FWER (not given by panel)", "value": {"meg": "19/500=3.8% [2.3,5.9]", "eeg": "30/500=6.0% [4.1,8.5]"}, "path": PF + ":<mod>_item1_null_fwer.MNE|M1rep2|20", "verdict": "NEW"},
 {"item": 1, "claim": "U1rep2 FWER 7.8% MEG, 9.4% EEG", "value": {"meg": "39/500 [5.6,10.5]", "eeg": "47/500 [7.0,12.3]"}, "path": PF + ":<mod>_item1_null_fwer.MNE|U1rep2|20", "verdict": "CONFIRMED (not gated; CI excludes 5%)"},
 {"item": 2, "claim": "MEG true M1/U1 by code 86/70, 90/72, 85/43, 36/10", "value": [[86, 70], [90, 72], [85, 43], [36, 10]], "path": PF + ":meg_item2_true_by_code", "verdict": "CONFIRMED"},
 {"item": 2, "claim": "EEG true U1 157 vs M1 109", "value": [157, 109], "path": PF + ":eeg_item2_true_by_code.all", "verdict": "CONFIRMED"},
 {"item": 3, "claim": "EEG M1 led at fixed sensor SNR (176 vs 110)", "value": {"true": [176, 110], "all_detections": [465, 246], "fc": [412, 211], "n": 600}, "path": PF + ":eeg_item3_levels.S2.{M1,U1}.n_true_detected; = G2_DIGEST_NUMBERS.json:eeg_levels_det_true.S2", "verdict": "CONFIRMED as TRUE detections at level S2"},
 {"item": "4a", "claim": "MEG SD median M2 29.0 vs 14.5-17.7", "value": "M2 29.0 (n=146); U1 14.5, U2 16.1, U3 16.1, M1 17.7, M2e 16.5, M2d 16.7", "path": PF + ":meg_item4a_sd_median_detected_mm", "verdict": "CONFIRMED"},
 {"item": "4b", "claim": "MEG IFG-15 mixed extent M1 177, M2 55, U1 7; HQ U1 3 vs M2 17", "value": "177 (n=25), 55 (n=18), 7 (n=25); 3 (n=53) vs 17 (n=36)", "path": PF + ":meg_item4b_extent_IFG15_mixed / meg_item4b_extent_mixed_all6cells; CS dvb9.extent_detected_median; HQ secondary_companions.dvb9_overlap.<m>.extent_median_detected", "verdict": "CONFIRMED"},
 {"item": 5, "claim": "all codes: M2d-U1 -.067 [-.107,-.027], M2e-U1 -.090 [-.128,-.052]", "value": {"M2e-U1": "-.067 [-.107,-.027]", "M2d-U1": "-.090 [-.128,-.052]"}, "path": PF + ":meg_item5_fc_diff.all|<m>-U1", "verdict": "CORRECTED if attributed in that order: labels are swapped (MEG)"},
 {"item": 5, "claim": "mixed: -.10 [-.18,-.02]", "value": {"M2d-U1": "-.100 [-.180,-.020]", "M2e-U1": "-.060 [-.147,.027]"}, "path": PF + ":meg_item5_fc_diff.mixed|<m>-U1", "verdict": "CONFIRMED for M2d-U1 only"},
 {"item": 6, "claim": "MEG sensor CN_true_group FWER 7.2%", "value": "36/500 [5.1,9.8]", "path": PF + ":meg_item1_null_fwer.sensor|CN_true_group", "verdict": "CONFIRMED"},
 {"item": 6, "claim": "EEG S2 pure_pattern CN 31 vs U1ch_max 13 of 150; FWER 5.2/4.0%", "value": {"detections": [31, 13], "fwer": ["26/500", "20/500"]}, "path": PF + ":eeg_item6_sensor.S2|pure_pattern|*; eeg_item1_null_fwer.sensor|*", "verdict": "CONFIRMED"}]
P.write_text(json.dumps(F, indent=1, default=float))
for mod in ("meg", "eeg"):
    print(mod, {k: v for k, v in F[f"{mod}_CS_sums"].items() if k.endswith("|all") or k.startswith("E2|M1|") or k.startswith("E2|U1|")})
print(F["definitions"])
print(hashlib.md5(P.read_bytes()).hexdigest())
