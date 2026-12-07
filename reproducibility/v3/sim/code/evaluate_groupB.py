"""Group B evaluation (REVIEW_SIM_G1 section 7: B1-B11), W-B. NEW file: evaluate.py stays byte-identical while G2 runs
(launch condition L1); this module imports it read-only and reuses the reviewed primary code unchanged.

Subcommands (each writes results/<name> with provenance citing the B10 manifests; --test writes to results/g1_test/<tag>):
  manifest  -> manifest_null_<mod>.json, manifest_runs_<mod>.json   md5 of every null / realisation npz (B10)
  outcomes  -> outcomes_<mod>.jsonl   primary fields from the reviewed evaluate.evaluate_file, plus DV-B9 overlap
               metrics (B5), contralateral flag (B6), two-source exclusive categories (B2), fwer_not_controlled flag
  summary   -> cell_summary_<mod>.json   per cell x map x inference: counts next to rates (B3), censored geodesic PLE
               (B6), DV-B9 metrics, two-source exclusive category counts (B2)
  contrasts -> contrasts_<mod>.json   paired M2-U1, M1-U1, M2-U3 (+ DV-B10 variants) per cell x kernel (B4, DV-B9)
  sensor    -> sensor_detection_<mod>.json   null-calibrated sensor thresholds, validation FWER, per-cell detection (B1)
  psf       -> psf_prediction_<mod>.json   noise-free PSF PLE / SD band (B8)
  twosource -> twosource_overlap_<mod>.json   truth / patch overlap, exclusive-region sizes, per head model (B2)
  fig2c     -> fig2c_ple_<mod>.json   per-realisation PLE with contralateral peaks censored (B6)
  fig2d     -> fig2d_maps_<mod>.npz + fig2d_maps_<mod>.json   map export for Fig 2d (B11)
"""
import sys
import json
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from simlib.common import CFG, CACHE, RESULTS, NULLDIR, RUNS, utcnow, write_json, provenance, log, rng_for, md5_file
from simlib import stats as st
import evaluate as ev                       # frozen, reviewed (read-only use)
import groupb_metrics as gb

import numpy as np

OUT = CFG["outcomes"]
OV = OUT["overlap_secondary"]
EX = OUT["two_source_exclusive_truth"]
SENT = float(OUT["ple_cross_hemisphere_geodesic_mm"])
MAIN_RAD = int(CFG["methods"]["searchlight_radius_mm"])
N_BOOT = int(OV["n_boot"])
FC = ("true_plus_false", "only_false")


# ------------------------------------------------------------------------------------------------ helpers
def outdir_of(a):
    d = (RESULTS / "g1_test" / a.test_tag) if a.test else RESULTS
    d.mkdir(parents=True, exist_ok=True)
    return d


def thresholds_of(outdir, mod):
    th = json.loads((outdir / f"thresholds_{mod}.json").read_text())
    return th, set(th.get("fwer_not_controlled", []))


def manifest_md5s(outdir, mod):
    """B10: md5 of the manifests, cited in every result's provenance (absent in test mode unless written)."""
    out = {}
    for n in (f"manifest_null_{mod}.json", f"manifest_runs_{mod}.json"):
        p = outdir / n
        out[n] = md5_file(p) if p.exists() else None
    return out


def prov(outdir, mod, t0, inputs, extra=None):
    e = {"manifests_md5": manifest_md5s(outdir, mod), "evaluate_py_md5": md5_file(Path(ev.__file__))}
    e.update(extra or {})
    return provenance(__file__, inputs=inputs, start=t0, extra=e)


def run_files(mod, a):
    if a.files:
        return [Path(x) for x in a.files]
    files = ev.expected_run_files(mod)
    miss = [f for f in files if not f.exists()]
    if miss:                                                    # FIX-A4
        raise SystemExit(f"{mod}: {len(miss)} of {len(files)} planned realisation files missing (first {miss[0]})")
    return files


def read_outcomes(outdir, mod):
    with open(outdir / f"outcomes_{mod}.jsonl") as fh:
        return [json.loads(line) for line in fh]


def two_source_patches():
    a = CFG["arms"]["two_source"]
    return (a["strong"]["site"], a["strong"]["radius_mm"]), (a["weak"]["site"], a["weak"]["radius_mm"])


def excl_labels(G, mod, kn):
    (ss, sr), (ws, wr) = two_source_patches()
    pks, pkw = f"{ss}_{int(sr)}", f"{ws}_{int(wr)}"
    return gb.exclusive_labels(G[f"truth_{mod}_{kn}_{pks}"], G[f"truth_{mod}_{kn}_{pkw}"],
                               G[f"psfmean_{mod}_{kn}_{pks}"], G[f"psfmean_{mod}_{kn}_{pkw}"], float(EX["ambiguous_psf_ratio"]))


# ------------------------------------------------------------------------------------------------ B10 manifests
def cmd_manifest(mod, a, outdir):
    t0 = utcnow()
    if a.test:
        nul = sorted(Path(a.null_dir or (ev.PILOT / "null")).joinpath(mod).glob("n*.npz"))
        nul = [f for f in nul if ev.NULL_RE.match(f.name)]
    else:
        nul = [f for _, f in sorted(ev._indexed(NULLDIR / mod, ev.NULL_RE).items())]
    runs = run_files(mod, a)
    for name, fl in ((f"manifest_null_{mod}.json", nul), (f"manifest_runs_{mod}.json", runs)):
        write_json(outdir / name, {"modality": mod, "n_files": len(fl), "md5": {str(f): md5_file(f) for f in fl},
                                   "provenance": provenance(__file__, start=t0)})
    log(f"manifest {mod}: {len(nul)} null files, {len(runs)} realisation files")


# ------------------------------------------------------------------------------------------------ outcomes (B2, B5, B6)
def evaluate_file_B(f, thr, fnc, G, adj, xyz, labels_cache):
    recs = ev.evaluate_file(f, thr, G, adj, xyz)              # primary fields: the reviewed code, unchanged
    d = np.load(f)
    task = json.loads(str(d["meta|task"]))
    mod = task["modality"]
    for rec in recs:
        key, kn = rec["key"], rec["kernel"]
        g = d[f"g|{key}"].astype(np.float64)
        sig = (g > thr[key]) if rec["inference"] == "maxstat" else d[f"sf|{key}"].astype(bool)
        rec["fwer_not_controlled"] = bool(rec["inference"] == "maxstat" and key in fnc)
        if rec["kind"] == "two_source":
            if (mod, kn) not in labels_cache:
                labels_cache[(mod, kn)] = excl_labels(G, mod, kn)
            rec["nonexclusive_detected_strong"] = rec.pop("detected_strong")   # overlapping truths (FIX-B2: not used)
            rec["nonexclusive_detected_weak"] = rec.pop("detected_weak")
            rec["nonexclusive_outcome"] = rec.pop("outcome")
            rec.update(gb.classify_two_source(g, sig, adj, labels_cache[(mod, kn)]))
        else:
            pk = f"{task['site']}_{int(task['radius'])}"
            truth = ev._truth(G, mod, kn, task["site"], task["radius"])
            rec.update(gb.overlap_metrics(sig, truth, G[f"patchfs_{mod}_{pk}"]))
            rec["contralateral_peak"] = gb.is_contralateral(rec["ple_geo"], SENT)
    return recs


def cmd_outcomes(mod, a, outdir):
    t0 = utcnow()
    th, fnc = thresholds_of(outdir, mod)
    G = np.load(CACHE / "group.npz")
    adj, xyz = ev.fsbase()
    files = run_files(mod, a)
    n, cache = 0, {}
    tmp = outdir / f".tmp_outcomes_{mod}.jsonl"
    with open(tmp, "w") as fh:
        for f in files:
            for rec in evaluate_file_B(f, th["thresholds"], fnc, G, adj, xyz, cache):
                fh.write(json.dumps(rec) + "\n")
                n += 1
    tmp.replace(outdir / f"outcomes_{mod}.jsonl")
    write_json(outdir / f"outcomes_{mod}.provenance.json",
               prov(outdir, mod, t0, [outdir / f"thresholds_{mod}.json", CACHE / "group.npz"],
                    {"n_files": len(files), "n_records": n, "fwer_not_controlled": sorted(fnc)}))
    log(f"outcomes(B) {mod}: {len(files)} files, {n} records")


# ------------------------------------------------------------------------------------------------ summary (B2, B3, B6)
def cmd_summary(mod, a, outdir):
    t0 = utcnow()
    rng, seed = rng_for("groupB_summary", mod)
    cells = {}
    for r in read_outcomes(outdir, mod):
        cells.setdefault((r["cell_key"], r["key"], r["inference"]), []).append(r)
    if not a.test:                                              # FIX-A4
        import run_sim
        R_plan = run_sim.load_plan()["R"]
        bad = [(k, len(v)) for k, v in cells.items() if len(v) != R_plan]
        if bad:
            raise SystemExit(f"summary {mod}: {len(bad)} cell x map entries without R = {R_plan}, e.g. {bad[0]}")
    G = np.load(CACHE / "group.npz")
    (ss, _), (ws, _) = two_source_patches()
    labels = {}
    out = {}
    for (ck, key, inf), rs in sorted(cells.items()):
        det = [r for r in rs if r["detected"]]
        s = {"n_realisations": len(rs), "n_detected": len(det), "detection_rate": len(det) / len(rs),
             "snr_db_median": float(np.median([r["snr_db_median"] for r in rs])),
             "fwer_not_controlled": bool(rs[0].get("fwer_not_controlled", False))}
        if rs[0]["kind"] != "two_source":
            for o in ("only_true", "true_plus_false", "only_false", "none"):
                k = sum(r["outcome"] == o for r in rs)
                s[f"n_{o}"], s[f"rate_{o}"] = int(k), k / len(rs)
            s["n_false_containing"] = s["n_true_plus_false"] + s["n_only_false"]
            s["rate_false_containing"] = s["n_false_containing"] / len(rs)
            ipsi = [r for r in det if not r["contralateral_peak"]]
            s["n_contralateral_peak"] = len(det) - len(ipsi)                       # B6: censored, counted
            s["n_contralateral_peak_all_realisations"] = int(sum(r["contralateral_peak"] for r in rs))
            g_ = gb.summarise([r["ple_geo"] for r in ipsi], N_BOOT, rng)
            s["ple_geo_median_detected_ipsilateral"], s["ple_geo_ci_ipsilateral"], s["n_ple_geo_ipsilateral"] = g_["median"], g_["ci95"], g_["n"]
            s["ple_geo_frac_zero_detected"] = (float(np.mean([r["ple_geo"] == 0 for r in det])) if det else None)
            e_ = gb.summarise([r["ple_eu"] for r in det], N_BOOT, rng)
            s["ple_eu_median_detected"], s["ple_eu_ci"] = e_["median"], e_["ci95"]
            sd = [r["sd"] for r in det if r["sd"] is not None and np.isfinite(r["sd"])]
            s["sd_median_detected"] = float(np.median(sd)) if sd else None
            for ref in ("model", "noisefree"):
                fv = [r[f"fidelity_{ref}"] for r in rs if f"fidelity_{ref}" in r]
                if fv:
                    s[f"fidelity_{ref}_mean"] = float(np.mean(fv))
            # DV-B9 (secondary, in_verdict false)
            s["dvb9"] = {"label": OV["label"], "n_patch_hit": int(sum(r["patch_hit"] for r in rs)),
                         "patch_hit_rate": float(np.mean([r["patch_hit"] for r in rs])),
                         "dice_T_all": gb.summarise([r["dice_T"] for r in rs], N_BOOT, rng, "mean"),
                         "dice_T_detected": gb.summarise([r["dice_T"] for r in det], N_BOOT, rng, "mean"),
                         "precision_T_detected_median": (float(np.median([r["precision_T"] for r in det])) if det else None),
                         "recall_T_detected_median": (float(np.median([r["recall_T"] for r in det])) if det else None),
                         "extent_detected_median": (float(np.median([r["extent"] for r in det])) if det else None)}
        else:
            for cat in EX["categories"]:
                for fl in (False, True):
                    k = sum(r["excl_category"] == cat and r["excl_false_cluster"] == fl for r in rs)
                    s[f"n_{cat}_{'with' if fl else 'no'}_false_cluster"] = int(k)
            for cat in EX["categories"]:
                s[f"n_{cat}"] = int(sum(r["excl_category"] == cat for r in rs))
                s[f"rate_{cat}"] = s[f"n_{cat}"] / len(rs)
            s["n_weak_detected_exclusive"] = int(sum(r["excl_category"] in ("both", "weak_only") for r in rs))
            s["n_strong_detected_exclusive"] = int(sum(r["excl_category"] in ("both", "strong_only") for r in rs))
            s["n_any_false_cluster"] = int(sum(r["excl_false_cluster"] for r in rs))
            s["n_realisations_with_ambiguous_peak"] = int(sum(r["excl_n_clusters_ambiguous"] > 0 for r in rs))
            s["nonexclusive_for_reference"] = {"n_weak": int(sum(r["nonexclusive_detected_weak"] for r in rs)),
                                               "n_strong": int(sum(r["nonexclusive_detected_strong"] for r in rs)),
                                               "note": "overlapping truth regions (G1 definition), superseded by FIX-B2"}
            kn = rs[0]["kernel"]                                # FIX GB-1: region sizes + weak_detection_evaluable
            if kn not in labels:
                labels[kn] = excl_labels(G, mod, kn)
            gb.apply_weak_evaluability(s, labels[kn], ss, ws, mod, kn)
        out[f"{ck}|{key}|{inf}"] = s
    write_json(outdir / f"cell_summary_{mod}.json", {"cells": out, "seed": seed, "n_boot": N_BOOT,
                                                     "provenance": prov(outdir, mod, t0, [outdir / f"outcomes_{mod}.jsonl"])})
    log(f"summary(B) {mod}: {len(out)} entries")


# ------------------------------------------------------------------------------------------------ contrasts (B4, DV-B9)
def paired_contrast(A, B, rng):
    """A, B: dicts file -> record (same realisations). Paired differences A - B."""
    files = sorted(set(A) & set(B))
    if not files:
        return None
    pa, pb = [A[f] for f in files], [B[f] for f in files]
    both = [(x, y) for x, y in zip(pa, pb) if x["detected"] and y["detected"]]
    ipsi = [(x, y) for x, y in both if not (x["contralateral_peak"] or y["contralateral_peak"])]
    res = {"n_pairs": len(files), "n_detected_A": int(sum(x["detected"] for x in pa)),
           "n_detected_B": int(sum(y["detected"] for y in pb)), "n_both_detected": len(both),
           "n_both_detected_censored_contralateral": len(both) - len(ipsi)}
    res["ple_geo_diff_both_detected_ipsilateral"] = gb.summarise([x["ple_geo"] - y["ple_geo"] for x, y in ipsi], N_BOOT, rng)
    res["ple_eu_diff_both_detected"] = gb.summarise([x["ple_eu"] - y["ple_eu"] for x, y in both], N_BOOT, rng)
    fc = [float(x["outcome"] in FC) - float(y["outcome"] in FC) for x, y in zip(pa, pb)]
    res["false_containing_rate_A"] = float(np.mean([x["outcome"] in FC for x in pa]))
    res["false_containing_rate_B"] = float(np.mean([y["outcome"] in FC for y in pb]))
    res["false_containing_rate_diff"] = gb.summarise(fc, N_BOOT, rng, "mean")
    res["dvb9_dice_T_diff_all_paired"] = gb.summarise([x["dice_T"] - y["dice_T"] for x, y in zip(pa, pb)], N_BOOT, rng, "mean")
    res["dvb9_dice_T_diff_both_detected"] = gb.summarise([x["dice_T"] - y["dice_T"] for x, y in both], N_BOOT, rng, "mean")
    res["dvb9_patch_hit_diff"] = gb.summarise([float(x["patch_hit"]) - float(y["patch_hit"]) for x, y in zip(pa, pb)],
                                              N_BOOT, rng, "mean")
    return res


def cmd_contrasts(mod, a, outdir):
    t0 = utcnow()
    rng, seed = rng_for("groupB_contrasts", mod)
    idx = {}
    for r in read_outcomes(outdir, mod):
        if r["kind"] == "two_source" or int(r["sl_radius"]) != MAIN_RAD:
            continue
        idx.setdefault((r["cell_key"], r["kernel"], r["inference"]), {}).setdefault(r["method"], {})[r["file"]] = r
    contrasts = [tuple(c) for c in OV["paired_contrasts"]] + [tuple(c) for c in OV["paired_contrasts_variants"]]
    out = {}
    for (ck, kn, inf), by_m in sorted(idx.items()):
        for A, B in contrasts:
            if A not in by_m or B not in by_m:
                continue
            k = f"{ck}|{kn}|{inf}|{A}-{B}"
            nc = [f"{kn}|{m}|{MAIN_RAD}" for m in (A, B) if any(r["fwer_not_controlled"] for r in by_m[m].values())]
            if nc:                                              # spec 3.4 stop rule: excluded from matched-FWER comparisons
                out[k] = {"excluded_fwer_not_controlled": nc, "n_pairs": len(set(by_m[A]) & set(by_m[B]))}
                continue
            res = paired_contrast(by_m[A], by_m[B], rng)
            if res is not None:
                res["headline"] = [A, B] in OV["paired_contrasts_headline"]
                res["variant_dvb10"] = (A, B) in [tuple(c) for c in OV["paired_contrasts_variants"]]
                out[k] = res
    write_json(outdir / f"contrasts_{mod}.json", {"contrasts": out, "seed": seed, "n_boot": N_BOOT,
                                                  "definitions": {"ple": "median of paired differences A - B among both-detected realisations; geodesic excludes pairs with a contralateral (sentinel) peak, counted",
                                                                  "rates": "mean paired difference, 95 % percentile bootstrap over realisations",
                                                                  "dvb9": OV["label"]},
                                                  "provenance": prov(outdir, mod, t0, [outdir / f"outcomes_{mod}.jsonl"])})
    log(f"contrasts(B) {mod}: {len(out)} entries")


# ------------------------------------------------------------------------------------------------ sensor (B1)
SENSOR_STATS = ["sensor|U1ch_max", "sensor|CN_true_group"]            # the two statistics named in outcomes.sensor_detection


def cmd_sensor(mod, a, outdir):
    t0 = utcnow()
    cal, val = ev.null_files(mod, a.test, a.null_dir if a.test else None, 1)
    q = CFG["inference"]["threshold_quantile"]
    stats = [k for k in SENSOR_STATS if k in np.load(cal[0]).files]
    thr, valid = {}, {}
    def maxima(fl):
        out = {k: [] for k in stats}
        for f in fl:
            d = np.load(f)
            for k in stats:
                out[k].append(float(d[k][0]))
        return {k: np.array(v) for k, v in out.items()}
    mc, mv = maxima(cal), maxima(val)
    for k in stats:
        c, v = mc[k], mv[k]
        thr[k] = float(np.quantile(c, q))                       # numpy linear interpolation, as evaluate.thresholds
        x = int(np.sum(v > thr[k]))
        valid[k] = {"n_exceed": x, "n_validation": len(v), "fwer": x / max(len(v), 1),
                    "ci95_clopper_pearson": list(ev.clopper_pearson(x, len(v), CFG["inference"]["fwer_descriptive_ci"])) if len(v) else None}
    cells = {}
    for f in run_files(mod, a):
        d = np.load(f)
        task = json.loads(str(d["meta|task"]))
        for k in stats:
            if k in d.files:
                c = cells.setdefault(f"{task['cell_key']}|{k}", {"n": 0, "n_detected": 0})
                c["n"] += 1
                c["n_detected"] += int(float(d[k][0]) > thr[k])
    for c in cells.values():
        c["detection_rate"] = c["n_detected"] / c["n"]
    write_json(outdir / f"sensor_detection_{mod}.json",
               {"modality": mod, "thresholds": thr, "quantile": q, "n_calibration": len(cal), "n_validation": len(val),
                "validation": valid, "cells": cells, "definition": OUT["sensor_detection"],
                "provenance": prov(outdir, mod, t0, cal[:1] + val[:1])})
    log(f"sensor(B) {mod}: thresholds {thr}")


# ------------------------------------------------------------------------------------------------ PSF prediction (B8)
def cmd_psf(mod, a, outdir):
    t0 = utcnow()
    G = np.load(CACHE / "group.npz")
    _, xyz = ev.fsbase()
    out = {}
    for k in sorted(G.files):
        if not k.startswith(f"psfmean_{mod}_"):
            continue
        rest = k[len(f"psfmean_{mod}_"):]                       # <kernel>_<site>_<radius>
        parts = rest.split("_")
        kn, pk = "_".join(parts[:-2]), "_".join(parts[-2:])
        out[f"{kn}|{pk}"] = gb.psf_prediction(G[k].astype(np.float64), G[f"dist_geo_{mod}_{pk}"], G[f"dist_eu_{mod}_{pk}"],
                                              G[f"patchfs_{mod}_{pk}"], xyz, G[f"centroid_{mod}_{pk}"], SENT)
    write_json(outdir / f"psf_prediction_{mod}.json", {"modality": mod, "definition": OUT["psf_prediction"], "entries": out,
                                                       "provenance": prov(outdir, mod, t0, [CACHE / "group.npz"])})
    log(f"psf(B) {mod}: {len(out)} kernel x patch entries")


# ------------------------------------------------------------------------------------------------ two-source overlap report (B2)
def cmd_twosource(mod, a, outdir):
    t0 = utcnow()
    G = np.load(CACHE / "group.npz")
    (ss, sr), (ws, wr) = two_source_patches()
    pks, pkw = f"{ss}_{int(sr)}", f"{ws}_{int(wr)}"
    kernels = sorted({k.split("_", 2)[2].rsplit("_", 2)[0] for k in G.files if k.startswith(f"truth_{mod}_")})
    regions = {}
    for kn in kernels:
        Ts, Tw = G[f"truth_{mod}_{kn}_{pks}"].astype(bool), G[f"truth_{mod}_{kn}_{pkw}"].astype(bool)
        lab = excl_labels(G, mod, kn)
        regions[kn] = {"n_T_strong": int(Ts.sum()), "n_T_weak": int(Tw.sum()), "n_overlap": int((Ts & Tw).sum()),
                       "frac_T_weak_inside_T_strong": float((Ts & Tw).sum() / Tw.sum()),
                       "n_strong_exclusive": int((lab == gb.STRONG).sum()), "n_weak_exclusive": int((lab == gb.WEAK).sum()),
                       "n_ambiguous": int((lab == gb.AMBIGUOUS).sum()),
                       "weak_detection_evaluable": bool((lab == gb.WEAK).any()),        # FIX GB-1
                       "patch_union_vertex_labels": gb.patch_label_counts(lab, G[f"patchfs_{mod}_{pks}"], G[f"patchfs_{mod}_{pkw}"])}
    Ps, Pw = set(G[f"patchfs_{mod}_{pks}"].tolist()), set(G[f"patchfs_{mod}_{pkw}"].tolist())
    groups = json.loads((RESULTS / "B0_inventory.json").read_text())["virtual_groups"][mod]
    per_hm = {}
    for sub in groups:
        p = CACHE / f"hm_{sub}_{mod}.npz"
        if not p.exists():
            if a.test:
                continue
            raise SystemExit(f"missing head-model cache {p}")
        c = np.load(p)
        gs, gw = set(c[f"patch_{pks}_gen"].tolist()), set(c[f"patch_{pkw}_gen"].tolist())
        fs_s, fs_w = set(c[f"patch_{pks}_fs"].tolist()), set(c[f"patch_{pkw}_fs"].tolist())
        per_hm[sub] = {"n_gen_strong": len(gs), "n_gen_weak": len(gw), "n_gen_shared": len(gs & gw),
                       "n_fs_strong": len(fs_s), "n_fs_weak": len(fs_w), "n_fs_shared": len(fs_s & fs_w)}
    write_json(outdir / f"twosource_overlap_{mod}.json",
               {"modality": mod, "strong": pks, "weak": pkw, "rule": EX["rule"], "ambiguous_psf_ratio": EX["ambiguous_psf_ratio"],
                "regions_per_kernel": regions, "patch_union_fs": {"n_strong": len(Ps), "n_weak": len(Pw), "n_shared": len(Ps & Pw)},
                "per_head_model": per_hm, "n_head_models_reported": len(per_hm),
                "provenance": prov(outdir, mod, t0, [CACHE / "group.npz"])})
    log(f"twosource(B) {mod}: {regions}")


# ------------------------------------------------------------------------------------------------ Fig 2c export (B6)
def cmd_fig2c(mod, a, outdir):
    t0 = utcnow()
    out = {}
    for r in read_outcomes(outdir, mod):
        if r["kind"] == "two_source" or int(r["sl_radius"]) != MAIN_RAD or r["inference"] != "maxstat":
            continue
        e = out.setdefault(f"{r['cell_key']}|{r['key']}", {"r": [], "detected": [], "ple_geo": [], "ple_eu": [],
                                                            "contralateral_censored": [], "fwer_not_controlled": r["fwer_not_controlled"]})
        e["r"].append(r["r"])
        e["detected"].append(r["detected"])
        e["ple_geo"].append(None if r["contralateral_peak"] else r["ple_geo"])
        e["ple_eu"].append(r["ple_eu"])
        e["contralateral_censored"].append(r["contralateral_peak"])
    write_json(outdir / f"fig2c_ple_{mod}.json",
               {"modality": mod, "inference": "maxstat", "note": "geodesic PLE of contralateral peaks is censored (None, "
                "flag true); in the pre-specified Wilcoxon they keep their rank (10,000 mm sentinel)", "entries": out,
                "psf_prediction_file": f"psf_prediction_{mod}.json",
                "provenance": prov(outdir, mod, t0, [outdir / f"outcomes_{mod}.jsonl"])})
    log(f"fig2c(B) {mod}: {len(out)} entries")


# ------------------------------------------------------------------------------------------------ Fig 2d export (B11)
def cmd_fig2d(mod, a, outdir):
    t0 = utcnow()
    F = CFG["fig2d_export"]
    th, fnc = thresholds_of(outdir, mod)
    thr = th["thresholds"]
    G = np.load(CACHE / "group.npz")
    kn = F["kernel"]
    import run_sim
    if a.test:                                                   # test: cells taken from the given files
        cells = {}
        for f in [Path(x) for x in a.files]:
            t = json.loads(str(np.load(f)["meta|task"]))
            if t["kind"] == "two_source":
                continue
            cells.setdefault((t["site"], float(t["radius"]), t["code"], t.get("level") or "test"), []).append(f)
    else:
        R = run_sim.load_plan()["R"]
        cells = {}
        for site, rad in F["sites_radius_mm"]:
            for code in F["codes"]:
                ck = run_sim.cell_key(mod, code, site, rad, F["level"])
                fl = [RUNS / mod / ck / f"r{r:03d}.npz" for r in range(R)]
                miss = [f for f in fl if not f.exists()]
                if miss:
                    raise SystemExit(f"fig2d: {len(miss)} files missing in {ck}")
                cells[(site, float(rad), code, F["level"])] = fl
    arrays, meta = {}, {"cells": {}, "maps": F["maps"], "kernel": kn, "rule": F["selected_realisation_rule"],
                        "fwer_not_controlled": sorted(fnc)}
    for (site, rad, code, level), fl in sorted(cells.items()):
        pk = f"{site}_{int(rad)}"
        tag = f"{pk}|{code}|{level}"
        loaded = [np.load(f) for f in fl]
        rs = [int(json.loads(str(d["meta|task"]))["r"]) for d in loaded]
        m2 = f"{kn}|M2|{MAIN_RAD}"
        ples = [st.ple(d[f"g|{m2}"].astype(np.float64), G[f"dist_geo_{mod}_{pk}"], G[f"dist_eu_{mod}_{pk}"],
                       G[f"patchfs_{mod}_{pk}"])[0] for d in loaded]
        r_sel, med = gb.select_median_realisation(rs, ples)
        d_sel = loaded[rs.index(r_sel)]
        for meth in F["maps"]:
            key = f"{kn}|{meth}|{MAIN_RAD}"
            if f"g|{key}" not in loaded[0].files:
                continue
            mean = np.mean([d[f"g|{key}"].astype(np.float64) for d in loaded], axis=0)
            arrays[f"{tag}|mean|{meth}"] = mean.astype(np.float32)
            if key in thr:
                arrays[f"{tag}|mean_over_threshold|{meth}"] = (mean / thr[key]).astype(np.float32)
            arrays[f"{tag}|selected|{meth}"] = d_sel[f"g|{key}"].astype(np.float32)
        arrays[f"{tag}|psfmean"] = G[f"psfmean_{mod}_{kn}_{pk}"]
        arrays[f"{tag}|truth"] = G[f"truth_{mod}_{kn}_{pk}"]
        meta["cells"][tag] = {"n_realisations": len(fl), "files": [str(f) for f in fl], "selected_r": r_sel,
                              "selected_M2_ple_geo_mm": med, "M2_ple_geo_mm_all": ples,
                              "thresholds": {m: thr.get(f"{kn}|{m}|{MAIN_RAD}") for m in F["maps"]}}
    np.savez_compressed(outdir / f".tmp_fig2d_maps_{mod}.npz", **arrays)
    (outdir / f".tmp_fig2d_maps_{mod}.npz").replace(outdir / f"fig2d_maps_{mod}.npz")
    meta["npz_md5"] = md5_file(outdir / f"fig2d_maps_{mod}.npz")
    meta["provenance"] = prov(outdir, mod, t0, [outdir / f"thresholds_{mod}.json", CACHE / "group.npz"])
    write_json(outdir / f"fig2d_maps_{mod}.json", meta)
    log(f"fig2d(B) {mod}: {len(meta['cells'])} cells, {len(arrays)} arrays")


CMDS = {"manifest": cmd_manifest, "outcomes": cmd_outcomes, "summary": cmd_summary, "contrasts": cmd_contrasts,
        "sensor": cmd_sensor, "psf": cmd_psf, "twosource": cmd_twosource, "fig2c": cmd_fig2c, "fig2d": cmd_fig2d}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=list(CMDS))
    ap.add_argument("--modality", default="meg")
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--test-tag", default="default")
    ap.add_argument("--files", nargs="*", default=None, help="test mode: realisation files instead of the plan")
    ap.add_argument("--null-dir", default=None, help="test mode: directory with <mod>/n*.npz")
    a = ap.parse_args()
    if a.files and not a.test:
        raise SystemExit("--files is for test mode only")
    CMDS[a.what](a.modality, a, outdir_of(a))


if __name__ == "__main__":
    main()
