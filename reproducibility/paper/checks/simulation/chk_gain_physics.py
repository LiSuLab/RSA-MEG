"""CHK-SIM independent check C1 + C4 + E (no import of executor or v3 code; numpy only).

C1: EEG gain-match scale per head  s = sqrt(sum(G_default^2) / sum(G_pert^2))  on the whitened generation gains,
    and per-source pattern correlation (Pearson across whitened channels) of perturbed vs default.
C4: x2 SNR gain theory 10log10((r + b) / (0.5 r + b)) with b = expected whitened background power.
E : decomposition of the EEG-vs-MEG single-trial SNR at each site for the uniform and pure-pattern codes:
    incoherent patch sensitivity (mean ||g_j||^2), coherence (uniform: ||sum g_j||^2 / n), noise denominators r + b.
Also: trans_jit equality MEG vs EEG cache per head (same jittered head pose for both modalities?).
Reads only; writes one JSON to $V/sim/chk_sim/out/.
"""
import json
import sys
import hashlib
from datetime import datetime, timezone
import numpy as np

V = (__import__("os").environ["RSA_MEEG_ROOT"] + "/revision_20261204_v3")
HEADS = ["E1", "E9", "E10", "E18"]
SITES = ["HG", "STG", "IFG"]
OUT = V + "/sim/chk_sim/out/chk_gain_physics.json"


def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def db(x):
    return float(10 * np.log10(x))


t0 = datetime.now(timezone.utc).isoformat(timespec="seconds")
sigma_bg = float(np.load(V + "/sim/cache/group.npz")["sigma_bg_nAm"][0])
snr_levels = json.load(open(V + "/sim/results/snr_levels.json"))
QE2 = float(snr_levels["Q_nAm"]["E2"])
res = {"sigma_bg_nAm": sigma_bg, "Q_E2_nAm": QE2, "heads": {}}
inputs = {}
for s in HEADS:
    fm, fe, fq = (V + f"/sim/cache/hm_{s}_meg.npz", V + f"/sim/cache/hm_{s}_eeg.npz", V + f"/sim/q2mod/cache/q2_head_{s}.npz")
    for p in (fm, fe, fq):
        inputs[p] = md5(p)
    cm, ce, qh = np.load(fm), np.load(fe), np.load(fq)
    GM = cm["BGt"].astype(np.float64)
    GD = ce["BGt"].astype(np.float64)
    GP = qh["BGt_EEG_pert"].astype(np.float64)
    rM, rE = GM.shape[0], GD.shape[0]
    # C1: scale
    sc = np.sqrt(np.sum(GD ** 2) / np.sum(GP ** 2))
    GPm = GP * sc
    # pattern correlation per column (my own implementation)
    a = GP - GP.mean(0)
    b = GD - GD.mean(0)
    col = (a * b).sum(0) / np.sqrt((a * a).sum(0) * (b * b).sum(0))
    av, bv = GP.ravel() - GP.mean(), GD.ravel() - GD.mean()
    mat = float((av @ bv) / np.sqrt((av @ av) * (bv @ bv)))
    h = {"rank_MEG": rM, "rank_EEG": rE, "scale": float(sc), "scale_db": float(20 * np.log10(sc)),
         "pattern_r_median": float(np.median(col)), "pattern_r_p05": float(np.percentile(col, 5)),
         "pattern_r_min": float(col.min()), "pattern_r_matrix": mat,
         "trans_jit_meg_equals_eeg": bool(np.array_equal(cm["trans_jit"], ce["trans_jit"])),
         "trans_jit_max_abs_diff_meg_vs_eeg": float(np.abs(cm["trans_jit"] - ce["trans_jit"]).max()),
         "gen_xyz_equal": bool(np.array_equal(cm["gen_xyz"], ce["gen_xyz"])), "sites": {}}
    # background: expected whitened bg power = sigma^2 * 500 * mean column power
    for name, G in (("MEG", GM), ("EEG_default", GD), ("EEG_pert_raw", GP), ("EEG_gm", GPm)):
        h[f"bg_power_expected_{name}"] = float(sigma_bg ** 2 * 500 * np.mean(np.sum(G ** 2, 0)))
    h["bg_over_rank_MEG"] = h["bg_power_expected_MEG"] / rM
    h["bg_over_rank_EEG_gm"] = h["bg_power_expected_EEG_gm"] / rE
    h["x2_gain_theory_db_MEG"] = db((rM + h["bg_power_expected_MEG"]) / (0.5 * rM + h["bg_power_expected_MEG"]))
    h["x2_gain_theory_db_EEG"] = db((rE + h["bg_power_expected_EEG_gm"]) / (0.5 * rE + h["bg_power_expected_EEG_gm"]))
    for site in SITES:
        pg = cm[f"patch_{site}_15_gen"]
        assert np.array_equal(pg, ce[f"patch_{site}_15_gen"])
        n = len(pg)
        st = {"n_gen_sources": int(n)}
        for name, G, r_, bgp in (("MEG", GM, rM, h["bg_power_expected_MEG"]), ("EEG_default", GD, rE, h["bg_power_expected_EEG_default"]),
                                 ("EEG_pert_raw", GP, rE, h["bg_power_expected_EEG_pert_raw"]), ("EEG_gm", GPm, rE, h["bg_power_expected_EEG_gm"])):
            Gp = G[:, pg]
            inc = float(np.mean(np.sum(Gp ** 2, 0)))                     # mean per-source power (Exp B 'patch sensitivity')
            coh = float(np.sum(Gp.sum(1) ** 2) / n)                     # uniform code: Q^2 ||sum g_j||^2 / n per nAm^2
            cen = Gp - Gp.mean(1, keepdims=True)
            pat = float(np.sum(cen ** 2) / (n - 1))                     # pure pattern code (expected, centred weights)
            st[name] = {"incoherent_mean_power": inc, "uniform_power": coh, "pattern_power_expected": pat,
                        "coherence_gain_db": db(coh / inc), "noise_denominator": r_ + bgp}
            for code, pw in (("uniform", coh), ("pure_pattern", pat)):
                for k in (1, 2, 4):
                    st[name][f"snr_db_{code}_A{k}"] = db((k * QE2) ** 2 * pw / (r_ + bgp))
        st["ratio_db_incoherent_EEGgm_MEG"] = db(st["EEG_gm"]["incoherent_mean_power"] / st["MEG"]["incoherent_mean_power"])
        st["ratio_db_incoherent_EEGdefault_MEG"] = db(st["EEG_default"]["incoherent_mean_power"] / st["MEG"]["incoherent_mean_power"])
        st["ratio_db_incoherent_EEGpertraw_MEG"] = db(st["EEG_pert_raw"]["incoherent_mean_power"] / st["MEG"]["incoherent_mean_power"])
        st["ratio_db_uniform_EEGgm_MEG"] = db(st["EEG_gm"]["uniform_power"] / st["MEG"]["uniform_power"])
        st["ratio_db_pattern_EEGgm_MEG"] = db(st["EEG_gm"]["pattern_power_expected"] / st["MEG"]["pattern_power_expected"])
        st["noise_denominator_db_EEGgm_minus_MEG"] = db(st["EEG_gm"]["noise_denominator"] / st["MEG"]["noise_denominator"])
        st["snr_gap_db_uniform_EEGgm_minus_MEG"] = st["EEG_gm"]["snr_db_uniform_A4"] - st["MEG"]["snr_db_uniform_A4"]
        st["snr_gap_db_pattern_EEGgm_minus_MEG"] = st["EEG_gm"]["snr_db_pure_pattern_A4"] - st["MEG"]["snr_db_pure_pattern_A4"]
        st["gm_vs_default_patch_db"] = db(st["EEG_gm"]["incoherent_mean_power"] / st["EEG_default"]["incoherent_mean_power"])
        h["sites"][site] = st
    res["heads"][s] = h
    print(s, "scale", round(sc, 4), "r_med", round(float(np.median(col)), 4), "jit equal", h["trans_jit_meg_equals_eeg"], flush=True)

# group summaries (mean over heads of dB values and median over heads)
summ = {}
for site in SITES:
    d = {}
    for key in ("ratio_db_incoherent_EEGgm_MEG", "ratio_db_incoherent_EEGdefault_MEG", "ratio_db_incoherent_EEGpertraw_MEG",
                "ratio_db_uniform_EEGgm_MEG", "ratio_db_pattern_EEGgm_MEG", "noise_denominator_db_EEGgm_minus_MEG",
                "snr_gap_db_uniform_EEGgm_minus_MEG", "snr_gap_db_pattern_EEGgm_minus_MEG", "gm_vs_default_patch_db"):
        v = [res["heads"][s]["sites"][site][key] for s in HEADS]
        d[key] = {"mean_over_heads": float(np.mean(v)), "median_over_heads": float(np.median(v)), "per_head": v}
    for mod in ("MEG", "EEG_gm"):
        for code in ("uniform", "pure_pattern"):
            v = [res["heads"][s]["sites"][site][mod][f"snr_db_{code}_A4"] for s in HEADS]
            d[f"snr_db_{mod}_{code}_A4_median_over_heads"] = float(np.median(v))
        v = [res["heads"][s]["sites"][site][mod]["coherence_gain_db"] for s in HEADS]
        d[f"coherence_gain_db_{mod}_median"] = float(np.median(v))
    summ[site] = d
res["site_summary"] = summ
res["x2_gain_theory_db"] = {m: [res["heads"][s][f"x2_gain_theory_db_{m}"] for s in HEADS] for m in ("MEG", "EEG")}
res["provenance"] = {"script": __file__, "script_md5": md5(__file__), "inputs_md5": inputs, "start_utc": t0,
                     "end_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "numpy": np.__version__,
                     "python": sys.version.split()[0]}
json.dump(res, open(OUT, "w"), indent=1)
print("wrote", OUT)
