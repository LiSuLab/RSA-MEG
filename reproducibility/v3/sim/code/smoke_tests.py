"""G1 smoke tests (W-B). Writes sim/results/smoke_tests.json and QC figures in sim/figures_qc/.

 1 codes      : pure-pattern patch-mean current constant (zero) across conditions; unit total power for every code;
                mixed code energy split 0.5/0.5; heterogeneous gains positive. Every head model x site x size.
 2 models     : feature centring, RDM length, achieved Spearman rho of the misspecified model RDM, U2 fold sizes.
 3 methods    : every method / kernel / radius / arm key present and finite in the timing realisations.
 4 high_snr   : one MEG and one EEG group, mixed HG-15 and pure-pattern STG-15 at Q = 2 x the largest pilot Q;
                group-map peaks inside the PSF truth region; sign-flip and (MEG) pilot max-stat detections.
 5 null       : pilot null groups (MEG MNE U1/M2): mean null map ~ 0, no systematic peak location (largest share of
                null peaks at one vertex; share of null peaks inside each truth region vs its area share).
 7 api        : simlib.api determinism, equality with the generator, S2 target, shapes (consumer contract for W-C).
 6 psf_truth  : truth-region sizes / extents / hemisphere / connectivity per modality x kernel x patch; figures.
"""
import sys
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from simlib.common import CFG, CACHE, RESULTS, PILOT, FIGQC, utcnow, write_json, provenance, log, rng_for
from simlib import generator as gen
from simlib import stats as st
import run_sim

import numpy as np
import scipy.sparse as sp
from scipy.stats import spearmanr, binom
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

FIGQC.mkdir(parents=True, exist_ok=True)
SMOKE = PILOT / "smoke"
RADII = CFG["patch_radii_mm"]
RAD = int(CFG["methods"]["searchlight_radius_mm"])
G = np.load(CACHE / "group.npz")
FS = np.load(CACHE / "fsbase.npz")
ADJ = sp.csr_matrix((FS["adj_data"], FS["adj_indices"], FS["adj_indptr"]), shape=tuple(FS["adj_shape"]))
XYZ, HEMI = FS["xyz"], FS["hemi"]
GROUPS = json.loads((RESULTS / "B0_inventory.json").read_text())["virtual_groups"]


def site_names():
    return list(CFG["grid"]["sites"])


def t_codes():
    f, _ = gen.features()
    worst = {"pure_pattern_patchmean_rel": 0.0, "power_err": 0.0, "mixed_uniform_share_err": 0.0, "hetero_min_gain": np.inf}
    n = 0
    for mod in ("meg", "eeg"):
        subs = GROUPS[mod]
        for sub in subs:
            c = np.load(CACHE / f"hm_{sub}_{mod}.npz")
            for site in site_names():
                for rad in RADII:
                    npch = len(c[f"patch_{site}_{int(rad)}_gen"])
                    rng, _ = rng_for("smoke_codes", mod, sub, site, rad)
                    for code in CFG["codes"]["list"]:
                        A = gen.code_matrix(code, npch, rng, f)
                        S = (f @ A.T).T
                        P = float(np.mean(np.sum(S ** 2, axis=0)))
                        worst["power_err"] = max(worst["power_err"], abs(P - 1))
                        pm = S.mean(0)
                        if code == "pure_pattern":
                            worst["pure_pattern_patchmean_rel"] = max(worst["pure_pattern_patchmean_rel"],
                                                                      float(np.max(np.abs(pm)) / np.sqrt(P / npch)))
                        if code == "mixed":
                            share = npch * float(np.mean(pm ** 2))
                            worst["mixed_uniform_share_err"] = max(worst["mixed_uniform_share_err"],
                                                                   abs(share - CFG["codes"]["mixed_energy_fractions"][0]))
                        if code == "heterogeneous":
                            gains = np.linalg.norm(A, axis=1)
                            worst["hetero_min_gain"] = min(worst["hetero_min_gain"], float(gains.min()))
                        n += 1
    ok = worst["pure_pattern_patchmean_rel"] < 1e-10 and worst["power_err"] < 1e-10 and worst["mixed_uniform_share_err"] < 1e-10 and worst["hetero_min_gain"] > 0
    return {"pass": bool(ok), "n_code_draws": n, **worst}


def t_models():
    f, _ = gen.features()
    fm, _ = gen.misspec_features(f)
    rdm, rdm_m = gen.model_rdm(f), gen.model_rdm(fm)
    H, _, folds = gen.cv_prediction_matrix(f, CFG["methods"]["U2_n_folds"])
    rho = float(spearmanr(rdm, rdm_m)[0])
    col_mean = float(np.abs(f.mean(0)).max())
    a = CFG["arms"]["misspec"]
    return {"pass": bool(col_mean < 1e-12 and len(rdm) == 2016 and all(len(x) == 8 for x in folds)
                         and abs(rho - a["target_rho"]) <= a["rho_tolerance"]),
            "misspec_weights": [a["w_true"], a["w_indep"]],
            "feature_column_mean_max": col_mean, "rdm_length": len(rdm), "misspec_rdm_spearman_rho_achieved": rho,
            "misspec_target_rho": a["target_rho"], "u2_fold_sizes": [len(x) for x in folds],
            "u2_insample_check_max_abs_H_rowsum_minus1": float(np.abs(H.sum(1) - 1).max())}


def t_methods():
    td = PILOT / "timing"
    res, ok = {}, True
    for f in sorted(td.glob("*.npz")):
        d = np.load(f)
        keys = [k for k in d.files if k.startswith("g|")]
        # a null group has zero signal power, so its SNR is -inf dB by definition; anything else non-finite is an error
        nonfinite = [k for k in d.files if d[k].dtype.kind == "f" and not np.isfinite(d[k]).all()
                     and not (k == "meta|snr_db" and np.all(d[k] == -np.inf) and "null" in f.stem)]
        meths = sorted(set(k.split("|")[2] for k in keys))
        kern = sorted(set(k.split("|")[1] for k in keys))
        rads = sorted(set(int(k.split("|")[3]) for k in keys))
        res[f.stem] = {"methods": meths, "kernels": kern, "radii": rads, "n_maps": len(keys),
                       "signflip_maps": sorted(k[3:] for k in d.files if k.startswith("sf|")),
                       "sensor_keys": sorted(k for k in d.files if k.startswith("sensor|")),
                       "fidelity_keys": len([k for k in d.files if k.startswith("fid|")]), "nonfinite": nonfinite}
        ok &= not nonfinite
    need = {"meg_signal_q2_misspec": {"U1", "F", "U2", "U3", "M1", "M2", "M1mis", "M2mis", "U2mis",
                                      "M2e", "M2d", "M2emis", "M2dmis"},
            "eeg_signal_q2_misspec": {"U1", "F", "U2", "U3", "M1", "M2", "M1mis", "M2mis", "U2mis",
                                      "M2e", "M2d", "M2emis", "M2dmis"},
            "meg_null_full": {"M2e", "M2d", "M2emis", "M2dmis"},
            "meg_signal_rep2": {"U1rep2", "M1rep2", "M2rep2"}}
    for k, s in need.items():
        if k in res:
            miss = sorted(s - set(res[k]["methods"]))
            res[k]["missing_required"] = miss
            ok &= not miss
    for k in need:
        if k not in res:
            res.setdefault("_missing_files", []).append(k)
            ok = False
    if "meg_signal_q2_misspec" in res:
        ok &= set(res["meg_signal_q2_misspec"]["kernels"]) >= {"MNE", "dSPM", "MNE_iso", "MNE_emp"}
        ok &= set(res["meg_signal_q2_misspec"]["radii"]) >= {10, 15, 20, 25, 35}
        d = np.load(PILOT / "timing" / "meg_signal_q2_misspec.npz")
        q2v = [f"g|{kn}|{m}|{r}" for kn in ("MNE", "MNE_iso", "MNE_emp") for m in ("M2", "M2e", "M2d") for r in (10, 15, 20, 25, 35)]
        res["q2_normalisation_maps_missing"] = [k for k in q2v if k not in d.files]
        ok &= not res["q2_normalisation_maps_missing"]
        sfk = [f"sf|{kn}|{m}|{RAD}" for kn in ("MNE", "dSPM") for m in CFG["inference"]["signflip_methods"]]
        res["signflip_maps_missing"] = [k for k in sfk if k not in d.files]
        ok &= not res["signflip_maps_missing"]
    return {"pass": bool(ok), "files": res}


def lateral(ax, vals, truth=None, title="", cmap="viridis", vmin=None, vmax=None):
    lh = np.flatnonzero(HEMI == 0)
    o = lh[np.argsort(-XYZ[lh, 0])]          # most lateral (most negative x) drawn last
    sc = ax.scatter(XYZ[o, 1], XYZ[o, 2], c=vals[o], s=3, cmap=cmap, vmin=vmin, vmax=vmax, linewidths=0)
    if truth is not None:
        t = o[truth[o]]
        ax.scatter(XYZ[t, 1], XYZ[t, 2], s=4, facecolors="none", edgecolors="r", linewidths=0.3)
    ax.set_title(title, fontsize=7)
    ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    return sc


def t_high_snr():
    pthr = None
    p = RESULTS / "pilot_calibration.json"
    if p.exists():
        pthr = json.loads(p.read_text())["pilot_thresholds"]
    Qh = CFG["smoke"]["high_snr_Q_factor_of_max_pilot_Q"] * max(CFG["amplitude"]["pilot_Q_grid_nAm"])
    PF = CFG["smoke"]["plateau_fraction_of_max"]
    res, ok = {}, True
    SMOKE.mkdir(parents=True, exist_ok=True)
    for mod in ("meg", "eeg"):
        for code, site in (("mixed", "HG"), ("pure_pattern", "STG")):
            name = f"{mod}_highsnr_{code}_{site}15"
            t = {"kind": "signal", "modality": mod, "code": code, "site": site, "radius": 15.0, "Q": Qh, "r": 0,
                 "cell_key": f"smoke_{name}", "kernels": ["MNE"], "signflip": True, "out": str(SMOKE / f"{name}.npz")}
            run_sim.run_group(t)
            d = np.load(t["out"])
            truth = G[f"truth_{mod}_MNE_{site}_15"].astype(bool)
            pf = G[f"patchfs_{mod}_{site}_15"]
            r = {"Q_nAm": Qh, "snr_db_median": float(np.median(d["meta|snr_db"])), "maps": {}}
            fig, axs = plt.subplots(1, 8, figsize=(18, 2.6))
            for i, meth in enumerate(["U1", "F", "U2", "U3", "M1", "M2", "M2e", "M2d"]):
                g = d[f"g|MNE|{meth}|{RAD}"].astype(float)
                pk = int(np.argmax(g))
                m = {"peak_in_truth": bool(truth[pk]), "ple_geo_mm": float(G[f"dist_geo_{mod}_{site}_15"][pk]),
                     "gmax": float(g.max()), "patch_mean": float(g[pf].mean()),
                     "plateau_frac_cortex_above": float(np.mean(g > PF * g.max()))}
                sigs = {}
                if f"sf|MNE|{meth}|{RAD}" in d.files:
                    sigs["signflip"] = d[f"sf|MNE|{meth}|{RAD}"].astype(bool)
                if pthr and mod == "meg" and meth in pthr:
                    sigs["pilot_maxstat"] = g > pthr[meth]
                for inf, sig in sigs.items():
                    m[f"{inf}_outcome"] = st.classify(g, sig, ADJ, truth)[0]
                    m[f"{inf}_patch_covered_frac"] = float(sig[pf].mean())
                    m[f"{inf}_n_suprathreshold"] = int(sig.sum())
                r["maps"][meth] = m
                lateral(axs[i], g, truth, f"{meth} peak_in_truth={m['peak_in_truth']}")
            fig.suptitle(f"{name}: group maps (MNE, {RAD} mm), truth region outlined red; Q={Qh:g} nAm, SNR {r['snr_db_median']:.1f} dB", fontsize=8)
            fig.savefig(FIGQC / f"high_snr_{name}.png", dpi=150, bbox_inches="tight")
            plt.close(fig)
            if code == "mixed":
                crit = [r["maps"][mm]["peak_in_truth"] for mm in ("U1", "U3")]
                crit += [r["maps"][mm].get("signflip_patch_covered_frac", 0) >= 0.5 for mm in ("U1", "M1", "M2")]
                if mod == "meg" and pthr:
                    crit += [r["maps"][mm].get("pilot_maxstat_patch_covered_frac", 0) >= 0.5 for mm in ("U1", "M2")]
                r["pass_criteria"] = ("mixed: U1/U3 group peak inside the truth region; the significant set (sign-flip U1/M1/M2; MEG pilot "
                                      "max-stat U1/M2) covers >= 50 % of the true patch. Diagnostic, not a criterion: peak-in-truth of the "
                                      "scale-free M1/M2 maps (plateau at very high SNR, see snr_ladder)")
                r["original_criterion_all_peaks_in_truth"] = bool(all(r["maps"][mm]["peak_in_truth"] for mm in ("U1", "U3", "M1", "M2")))
                r["pass"] = bool(all(crit))
                ok &= r["pass"]
            else:
                r["pass_criteria"] = "pure pattern: descriptive only (M2 expected to detect)"
            res[name] = r
    return {"pass": bool(ok), "runs": res}


def t_snr_ladder():
    """Peak localisation of each method as SNR grows (mixed HG-15, MNE): Q = factor x Q_E3, R realisations each."""
    lv = json.loads((RESULTS / "snr_levels.json").read_text())
    sm = CFG["smoke"]
    PF = sm["plateau_fraction_of_max"]
    tasks = []
    for mod in ("meg", "eeg"):
        for fac in sm["snr_ladder_factors_of_Q_E3"]:
            q = fac * lv["Q_nAm"]["E3"]
            for r in range(sm["snr_ladder_R"]):
                tasks.append({"kind": "signal", "modality": mod, "code": "mixed", "site": "HG", "radius": 15.0, "Q": q, "r": r,
                              "cell_key": f"smoke_ladder_{mod}_x{fac:g}", "kernels": ["MNE"], "signflip": True,
                              "out": str(SMOKE / "ladder" / f"{mod}_x{fac:g}_r{r:03d}.npz")})
    _, n_err, n_miss = run_sim.run_tasks(tasks, CFG["compute"]["max_workers"], "snr_ladder")
    if n_err or n_miss:
        raise RuntimeError(f"snr_ladder: {n_err} errors, {n_miss} missing outputs")
    res = {}
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.5))
    for mi, mod in enumerate(("meg", "eeg")):
        truth = G[f"truth_{mod}_MNE_HG_15"].astype(bool)
        pf = G[f"patchfs_{mod}_HG_15"]
        dg = G[f"dist_geo_{mod}_HG_15"]
        for meth in ("U1", "U3", "M1", "M2", "M2e", "M2d"):
            xs, ys = [], []
            for fac in sm["snr_ladder_factors_of_Q_E3"]:
                rows = []
                for t in [t for t in tasks if t["modality"] == mod and t["cell_key"].endswith(f"x{fac:g}")]:
                    d = np.load(t["out"])
                    g = d[f"g|MNE|{meth}|{RAD}"].astype(float)
                    pk = int(np.argmax(g))
                    row = {"peak_in_truth": bool(truth[pk]), "ple_geo": float(dg[pk]), "plateau": float(np.mean(g > PF * g.max())),
                           "snr_db": float(np.median(d["meta|snr_db"]))}
                    if f"sf|MNE|{meth}|{RAD}" in d.files:
                        sig = d[f"sf|MNE|{meth}|{RAD}"].astype(bool)
                        row["sf_outcome"] = st.classify(g, sig, ADJ, truth)[0]
                        row["sf_patch_covered"] = float(sig[pf].mean())
                    rows.append(row)
                res[f"{mod}|{meth}|x{fac:g}"] = {"Q_nAm": fac * lv["Q_nAm"]["E3"], "n": len(rows),
                                                  "snr_db_median": float(np.median([x["snr_db"] for x in rows])),
                                                  "peak_in_truth_rate": float(np.mean([x["peak_in_truth"] for x in rows])),
                                                  "ple_geo_median": float(np.median([x["ple_geo"] for x in rows])),
                                                  "plateau_frac_median": float(np.median([x["plateau"] for x in rows])),
                                                  "signflip_outcomes": [x.get("sf_outcome") for x in rows],
                                                  "signflip_patch_covered_median": float(np.median([x.get("sf_patch_covered", np.nan) for x in rows]))}
                xs.append(fac)
                ys.append(res[f"{mod}|{meth}|x{fac:g}"]["ple_geo_median"])
            axs[mi].plot(xs, ys, "o-", label=meth)
        axs[mi].set_xscale("log"); axs[mi].set_xlabel("Q / Q_E3"); axs[mi].set_ylabel("median geodesic PLE (mm)")
        axs[mi].set_title(f"{mod.upper()} mixed HG-15, MNE, R={sm['snr_ladder_R']}", fontsize=8); axs[mi].legend(fontsize=7)
    fig.savefig(FIGQC / "snr_ladder_ple.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    return {"pass": True, "note": "descriptive (no criterion): localisation of the group-map peak vs SNR", "cells": res}


def t_reference():
    """Fast batched implementations vs direct reference implementations (explicit loops, sklearn), one MEG head model."""
    import itertools
    from sklearn.covariance import ledoit_wolf
    from sklearn.linear_model import LinearRegression
    from scipy.spatial.distance import pdist
    from simlib import methods as mt
    sub = GROUPS["meg"][1]
    c = run_sim._subject_cache(sub, "meg")
    M = run_sim._models()
    sl = run_sim._searchlight(c, float(RAD))
    lv = json.loads((RESULTS / "snr_levels.json").read_text())
    rng, _ = rng_for("smoke_reference", sub)
    src = [{"patch": c["patch_HG_15_gen"], "code": "mixed", "Q": 3 * lv["Q_nAm"]["E3"]}]
    z, meta, _ = gen.simulate_subject(c, M["f"], run_sim._sigma_bg(), CFG["design"]["n_reps_main"], src, rng)
    r_, R_, C_ = z.shape
    Kt = c["Kt_MNE"]
    Y = (Kt @ z.reshape(r_, R_ * C_)).reshape(-1, R_, C_)
    U1, F, Ym, E = mt.univariate(Y)
    Fz = mt.residual_factor(Kt, (z - z.mean(1, keepdims=True)).reshape(r_, R_ * C_))
    centres = [int(c["site_HG_centre_src"][0])] + [int(x) for x in rng.choice(Y.shape[0], 2, replace=False)]
    res = mt.searchlight_rsa(Y, Ym, E, Fz, sl, [M["mr"]], rdm_centres=centres)
    rvar = np.einsum("vn,vn->v", E, E) / E.shape[1]
    res.update(mt.searchlight_rsa_diag(mt.cv_pair_distances(Y), rvar, sl, [M["mr"]], rdm_centres=centres))
    u2 = mt.u2(Ym, M["H"])
    out = {"subject": sub, "centres": centres, "M1_rdm_relerr": [], "M2_rdm_relerr": [], "M1_rho_err": [], "M2_rho_err": [],
           "U1_err": [], "U2_err": [], "M2_shrinkage_vs_sklearn": [], "M2e_rdm_relerr": [], "M2d_rdm_relerr": [],
           "M2e_rho_err": [], "M2d_rho_err": []}
    _, _, folds = gen.cv_prediction_matrix(M["f"], CFG["methods"]["U2_n_folds"])
    rdm_model = gen.model_rdm(M["f"])
    for cen in centres:
        nb = sl.A.indices[sl.A.indptr[cen]:sl.A.indptr[cen + 1]]
        X = Y[nb].astype(np.float64)                                   # (n, R, C)
        # M1: 1 - Pearson correlation between condition-mean patterns across the searchlight sources
        d1 = pdist(X.mean(1).T, metric="correlation")
        out["M1_rdm_relerr"].append(float(np.abs(d1 - res["rdm_M1"][cen]).max() / np.abs(d1).max()))
        out["M1_rho_err"].append(abs(float(spearmanr(d1, rdm_model)[0]) - float(res["M1"][0][cen])))
        # M2: Ledoit-Wolf (sklearn) residual covariance, explicit leave-one-repetition-out crossnobis
        Eres = (X - X.mean(1, keepdims=True)).reshape(len(nb), R_ * C_).T
        S_lw, shr = ledoit_wolf(Eres, assume_centered=True)
        P = np.linalg.inv(S_lw)
        iu = np.triu_indices(C_, 1)
        d2 = np.zeros(len(iu[0]))
        for k in range(R_):
            train = X[:, [l for l in range(R_) if l != k], :].mean(1)  # (n, C)
            test = X[:, k, :]
            dtr = train[:, iu[0]] - train[:, iu[1]]
            dte = test[:, iu[0]] - test[:, iu[1]]
            d2 += np.einsum("np,nm,mp->p", dtr, P, dte)
        d2 /= R_
        out["M2_rdm_relerr"].append(float(np.abs(d2 - res["rdm_M2"][cen]).max() / np.abs(d2).max()))
        # M2e (Sigma = I) and M2d (Sigma = diag of the residual covariance): same explicit loop
        var_v = (Eres ** 2).mean(0)
        for name, Pv in (("M2e", np.eye(len(nb))), ("M2d", np.diag(1.0 / var_v))):
            dv = np.zeros(len(iu[0]))
            for k in range(R_):
                train = X[:, [l for l in range(R_) if l != k], :].mean(1)
                test = X[:, k, :]
                dv += np.einsum("np,nm,mp->p", train[:, iu[0]] - train[:, iu[1]], Pv, test[:, iu[0]] - test[:, iu[1]])
            dv /= R_
            out[f"{name}_rdm_relerr"].append(float(np.abs(dv - res[f"rdm_{name}"][cen]).max() / np.abs(dv).max()))
            out[f"{name}_rho_err"].append(abs(float(spearmanr(dv, rdm_model)[0]) - float(res[name][0][cen])))
        out["M2_rho_err"].append(abs(float(spearmanr(d2, rdm_model)[0]) - float(res["M2"][0][cen])))
        out["M2_shrinkage_vs_sklearn"].append([float(shr), float(res["shrink"][cen])])
        # U1: explicit average over the 35 balanced half-splits
        x = X[0]                                                       # (R, C) of the centre's first neighbour
        v = int(nb[0])
        vals = []
        for h1 in itertools.combinations(range(R_), R_ // 2):
            if 0 not in h1:
                continue
            h2 = [l for l in range(R_) if l not in h1]
            m1, m2 = x[list(h1)].mean(0), x[h2].mean(0)
            vals.append(np.sum((m1 - m1.mean()) * (m2 - m2.mean())) / (C_ - 1))
        sw2 = np.sum((x - x.mean(0)) ** 2) / (C_ * (R_ - 1))
        out["U1_err"].append(abs(float(np.mean(vals) / sw2) - float(U1[v])) / abs(float(U1[v])))
        # U2: explicit 8-fold OLS with intercept
        pred = np.zeros(C_)
        for te in folds:
            tr_ = np.setdiff1d(np.arange(C_), te)
            pred[te] = LinearRegression().fit(M["f"][tr_], Ym[v, tr_]).predict(M["f"][te])
        out["U2_err"].append(abs(float(np.corrcoef(pred, Ym[v])[0, 1]) - float(u2[v])))
    out["n_halfsplits"] = len(vals)
    tol = 1e-4
    out["pass"] = bool(max(out["M1_rdm_relerr"] + out["M2_rdm_relerr"] + out["M2e_rdm_relerr"] + out["M2d_rdm_relerr"]
                           + out["U1_err"]) < tol
                       and max(out["M1_rho_err"] + out["M2_rho_err"] + out["M2e_rho_err"] + out["M2d_rho_err"] + out["U2_err"]) < tol
                       and all(abs(a - b) < tol for a, b in out["M2_shrinkage_vs_sklearn"]))
    out["tolerance"] = tol
    return out


def t_null():
    files = sorted((PILOT / "null" / "meg").glob("n*.npz"))
    if not files:
        return {"pass": None, "note": "no pilot null files"}
    res, ok = {"n_null": len(files)}, True
    fig, axs = plt.subplots(2, 3, figsize=(12, 6))
    for i, meth in enumerate(["U1", "M2"]):
        X = np.stack([np.load(f)[f"g|MNE|{meth}|{RAD}"].astype(float) for f in files])
        mean, sd = X.mean(0), X.std(0, ddof=1)
        z = mean / (sd / np.sqrt(len(files)))
        peaks = X.argmax(1)
        cnt = np.bincount(peaks, minlength=X.shape[1])
        share_inside = {}
        for site in site_names():
            for rad in RADII:
                tr = G[f"truth_meg_MNE_{site}_{int(rad)}"].astype(bool)
                k = int(tr[peaks].sum())
                area = tr.mean()
                pval = float(binom.sf(k - 1, len(files), area))
                share_inside[f"{site}_{int(rad)}"] = {"n_peaks_inside": k, "area_share": float(area),
                                                     "expected": float(area * len(files)), "binom_p_upper": pval}
        hot = float(cnt.max() / len(files))
        m = {"mean_over_sd_ratio_median": float(np.median(np.abs(mean) / sd)), "z_abs_max": float(np.abs(z).max()),
             "frac_abs_z_gt_4": float(np.mean(np.abs(z) > 4)), "grand_mean": float(mean.mean()),
             "largest_share_of_null_peaks_at_one_vertex": hot, "n_distinct_peak_vertices": int((cnt > 0).sum()),
             "peaks_inside_truth_regions": share_inside, "peak_frac_lh": float(np.mean(HEMI[peaks] == 0))}
        m["pass"] = bool(hot < 0.10 and all(v["binom_p_upper"] > 1e-3 for v in share_inside.values()))
        ok &= m["pass"]
        res[meth] = m
        axs[i, 0].hist(X.max(1), bins=30)
        axs[i, 0].set_title(f"{meth}: null group max (n={len(files)})", fontsize=8)
        lateral(axs[i, 1], z, None, f"{meth}: z of mean null map (lh)", cmap="RdBu_r", vmin=-4, vmax=4)
        lateral(axs[i, 2], np.log1p(cnt.astype(float)), None, f"{meth}: log(1+#null peaks) (lh)", cmap="magma")
    fig.savefig(FIGQC / "null_pilot_meg.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    res["pass_criteria"] = "no vertex is the null peak in >=10% of null groups; no truth region attracts null peaks beyond its area share (binomial p > 1e-3)"
    return {"pass": bool(ok), **res}


def t_psf():
    gj = json.loads((CACHE / "group.json").read_text())["truth"]
    res, ok = {}, True
    for mod in ("meg", "eeg"):
        fig, axs = plt.subplots(len(RADII), len(site_names()), figsize=(10, 5.5))
        for i, rad in enumerate(RADII):
            for j, site in enumerate(site_names()):
                pk = f"{site}_{int(rad)}"
                lateral(axs[i, j], G[f"psfmean_{mod}_MNE_{pk}"].astype(float), G[f"truth_{mod}_MNE_{pk}"].astype(bool),
                        f"{mod} MNE {pk}: n={int(G[f'truth_{mod}_MNE_{pk}'].sum())}")
        fig.suptitle(f"{mod.upper()}: mean max-normalised PSF envelope (MNE), half-max truth region in red", fontsize=9)
        fig.savefig(FIGQC / f"psf_truth_{mod}.png", dpi=150, bbox_inches="tight")
        plt.close(fig)
        for kn in gj[mod]["kernels"]:
            for site in site_names():
                for rad in RADII:
                    pk = f"{site}_{int(rad)}"
                    tr = G[f"truth_{mod}_{kn}_{pk}"].astype(bool)
                    patch = G[f"patchfs_{mod}_{pk}"]
                    ncl = len(st.clusters(tr, ADJ))
                    e = {"n_vertices": int(tr.sum()), "extent_mm": gj[mod][f"{kn}_{pk}"]["truth_max_eu_extent_mm"],
                         "frac_lh": float(np.mean(HEMI[tr] == 0)), "n_components": ncl,
                         "contains_patch_union": bool(tr[patch].all())}
                    e["sane"] = bool(e["contains_patch_union"] and e["frac_lh"] >= 0.95 and 0 < e["extent_mm"] < 80 and tr.sum() < 0.1 * tr.size)
                    ok &= e["sane"]
                    res[f"{mod}|{kn}|{pk}"] = e
    return {"pass": bool(ok), "criteria": "truth contains the patch union, >=95% left hemisphere, extent < 80 mm, < 10% of fsaverage", "regions": res}


def t_api():
    """Generator API for external consumers (simlib.api): same seed_parts -> bit-identical data; equals a direct
    generator.simulate_subject call with the same rng; S2 meets the frozen SNR target; output shapes."""
    from simlib import api
    out = {"api_version": api.API_VERSION, "cases": []}
    ok = True
    for mod in ("meg", "eeg"):
        sub = api.subjects(mod)[0]
        hm = api.load_head_model(sub, mod)
        lv = api.levels()
        site, rad = CFG["grid"]["sites"][0], RADII[0]
        parts = ("smoke_api", mod, sub)
        z1, m1, _ = api.simulate(hm, mod, site, rad, "mixed", level="E2", n_reps=4, seed_parts=parts)
        z2, _, _ = api.simulate(hm, mod, site, rad, "mixed", level="E2", n_reps=4, seed_parts=parts)
        rng, _ = rng_for(*parts)
        f, _ = gen.features()
        z3, _, _ = gen.simulate_subject(hm, f, api.sigma_bg(), 4,
                                        [{"patch": hm[f"patch_{site}_{int(rad)}_gen"], "code": "mixed",
                                          "Q": float(lv["Q_nAm"]["E2"])}], rng)
        zs, ms, _ = api.simulate(hm, mod, site, rad, "mixed", level="S2", n_reps=4, seed_parts=parts)
        x = api.sensor_data(hm, z1)
        y = api.source_data(hm, z1, "MNE")
        yp = api.source_data(hm, z1, "MNE", physical=True)
        case = {"modality": mod, "subject": sub, "deterministic": bool(np.array_equal(z1, z2)),
                "equals_generator": bool(np.array_equal(z1, z3)), "seed": m1["seed"],
                "S2_snr_err_db": float(abs(ms["snr_db"] - lv["S2_snr_db"][mod])),
                "z_shape": list(z1.shape), "sensor_shape": list(x.shape), "n_channels": int(len(hm["ch_names"])),
                "source_shape": list(y.shape), "physical_ratio": float(np.linalg.norm(yp) / np.linalg.norm(y))}
        case["pass"] = bool(case["deterministic"] and case["equals_generator"] and case["S2_snr_err_db"] < 1e-6
                            and x.shape[0] == case["n_channels"] and z1.shape[1:] == (4, 64)
                            and abs(case["physical_ratio"] / hm["kernel_scale"]["MNE"] - 1) < 1e-6)
        ok &= case["pass"]
        out["cases"].append(case)
    out["pass"] = bool(ok)
    return out


def main():
    t0 = utcnow()
    out = {}
    for name, fn in (("codes", t_codes), ("models", t_models), ("reference", t_reference), ("methods", t_methods), ("psf_truth", t_psf),
                     ("null", t_null), ("high_snr", t_high_snr), ("snr_ladder", t_snr_ladder), ("api", t_api)):
        log(f"smoke: {name}")
        try:
            out[name] = fn()
        except Exception:
            import traceback
            out[name] = {"pass": False, "error": traceback.format_exc()[-3000:]}
        log(f"  pass={out[name].get('pass')}")
    out["all_pass"] = bool(all(v.get("pass") for v in out.values() if isinstance(v, dict)))
    out["provenance"] = provenance(__file__, inputs=[CACHE / "group.npz", CACHE / "fsbase.npz"], start=t0)
    write_json(RESULTS / "smoke_tests.json", out)
    log(f"smoke all_pass={out['all_pass']}")


if __name__ == "__main__":
    main()
