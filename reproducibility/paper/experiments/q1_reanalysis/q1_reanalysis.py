#!/usr/bin/env python
"""DV-B15 (v4 plan, Experiment D): Q1 reanalysis of the stored v3 simulation outputs.

Frozen definitions: $V/sim/q1_v4/APPENDIX_DV-B15.json (md5 in APPENDIX_DV-B15.md5.json; verified at start).
Reads only stored v3 outputs (read-only); writes only under $V/sim/q1_v4/results/.

Outputs (results/):
  D1_fourway.json  D2_criteria.json  D3_crossover_cells.json  D4_tiers.json  D5_paired_tests.json
  D6_classic_F.json  D7_ple_per_site.json  D8_q4_pooled.json  D9_psf.json
  D0_crosschecks.json (input consistency)  D_regression_checks.json (PASS/FAIL vs plan sections 0, 1.2, 1.6 + extras)
  D_manifest.json (md5 of every output)
Run: OMP_NUM_THREADS=1 nice -n 10 $R/venv/bin/python -B q1_reanalysis.py
"""
import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import hashlib
import json
import math
import socket
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import scipy

sys.path.insert(0, str(Path(__file__).resolve().parent))
import q1lib as q  # noqa: E402

V = Path((__import__("os").environ["RSA_MEEG_ROOT"] + "/revision_20261204_v3"))
SIMRES = V / "sim" / "results"
NULLDIR = V / "sim" / "null"
CACHE = V / "sim" / "cache"
HERE = V / "sim" / "q1_v4"
OUT = HERE / "results"
CODE = HERE / "code"
APPX = HERE / "APPENDIX_DV-B15.json"
APPX_MD5 = HERE / "APPENDIX_DV-B15.md5.json"
FIGS3 = HERE / "inputs" / "FigS3.caption_facts.json"
MODS = ["meg", "eeg"]
LEVELS_ALL = ["E1", "E2", "E3", "S2"]
CRITS_ALL = ["preset", "clean", "any", "eu10", "eu20", "geo10"]
N_BOOT = 10000
START = None


def utcnow():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def md5_file(p, chunk=1 << 20):
    h = hashlib.md5()
    with open(p, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def clean_nan(o):
    if isinstance(o, float):
        return None if not math.isfinite(o) else o
    if isinstance(o, dict):
        return {str(k): clean_nan(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean_nan(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return clean_nan(float(o))
    if isinstance(o, np.bool_):
        return bool(o)
    return o


INPUTS = {}


def provenance(extra=None):
    p = {"script": str(Path(__file__).resolve()), "script_md5": md5_file(Path(__file__).resolve()),
         "code_md5": {f.name: md5_file(f) for f in sorted(CODE.glob("*.py")) + sorted(CODE.glob("*.sh"))},
         "appendix": str(APPX), "appendix_md5": md5_file(APPX), "inputs_md5": INPUTS, "start_utc": START,
         "end_utc": utcnow(), "host": socket.gethostname(), "n_workers": 1, "niceness": os.nice(0),
         "python": sys.version.split()[0], "numpy": np.__version__, "scipy": scipy.__version__,
         "command": " ".join([sys.executable] + sys.argv)}
    if extra:
        p.update(extra)
    return p


def write(name, obj):
    obj = dict(obj)
    obj["appendix"] = {"path": str(APPX), "md5": md5_file(APPX)}
    obj["provenance"] = provenance()
    tmp = OUT / f".tmp_{name}"
    tmp.write_text(json.dumps(clean_nan(obj), indent=1, allow_nan=False))
    tmp.replace(OUT / name)
    return OUT / name


# ============================================================================================ loading
def load_records(mod):
    """(cell_key, map) -> list of 25 records ordered by r (MNE, 20 mm, maxstat, signal cells, maps + rep2)."""
    idx = {}
    with open(SIMRES / f"outcomes_{mod}.jsonl") as fh:
        for line in fh:
            r = json.loads(line)
            if r["kind"] != "signal" or r["kernel"] != "MNE" or int(round(r["sl_radius"])) != 20 or r["inference"] != "maxstat":
                continue
            if r["method"] not in q.MAPS + q.REP2:
                continue
            d = idx.setdefault((r["cell_key"], r["method"]), {})
            if r["r"] in d:
                raise SystemExit(f"duplicate record {r['cell_key']} {r['method']} r{r['r']}")
            d[r["r"]] = r
    out = {}
    for k, d in idx.items():
        if sorted(d) != list(range(25)):
            raise SystemExit(f"{mod} {k}: realisations {sorted(d)}")
        out[k] = [d[i] for i in range(25)]
    return out


def main():
    global START
    START = utcnow()
    OUT.mkdir(parents=True, exist_ok=True)
    # ---- frozen appendix
    side = json.loads(APPX_MD5.read_text())
    if md5_file(APPX) != side["md5"]:
        raise SystemExit("appendix md5 differs from the frozen sidecar")
    APP = json.loads(APPX.read_text())
    EXP = APP["regression_expected"]
    # ---- input md5
    files = [SIMRES / f"{n}_{m}.{e}" for m in MODS for n, e in
             [("outcomes", "jsonl"), ("cell_summary", "json"), ("fig2c_ple", "json"), ("thresholds", "json"),
              ("psf_prediction", "json"), ("sensor_detection", "json"), ("manifest_null", "json")]]
    files += [SIMRES / "H_Q1_verdict.json", CACHE / "group.npz", CACHE / "fsbase.npz", FIGS3, APPX_MD5]
    for f in files:
        INPUTS[str(f)] = md5_file(f)
    print(utcnow(), "inputs hashed", flush=True)

    xc = {}            # cross-check results (D0)
    REC, CS, F2C, SNR, CELLS, S2CELLS = {}, {}, {}, {}, {}, {}
    for mod in MODS:
        REC[mod] = load_records(mod)
        CS[mod] = json.loads((SIMRES / f"cell_summary_{mod}.json").read_text())["cells"]
        F2C[mod] = json.loads((SIMRES / f"fig2c_ple_{mod}.json").read_text())["entries"]
        cells = sorted({ck for ck, m in REC[mod]})
        CELLS[mod] = [c for c in cells if q.parse_cell(c)["level"] in q.LEVELS]
        S2CELLS[mod] = [c for c in cells if q.parse_cell(c)["level"] == "S2"]
        x = {"n_cells_E1_E3": len(CELLS[mod]), "n_cells_S2": len(S2CELLS[mod]),
             "maps_per_cell_ok": all(all((c, m) in REC[mod] for m in q.MAPS + q.REP2) for c in cells)}
        # parse vs record fields; fwer flags; pairing by file
        bad_parse = bad_file = fnc = 0
        for c in cells:
            pc = q.parse_cell(c)
            for m in q.MAPS + q.REP2:
                for r in REC[mod][(c, m)]:
                    if (r["code"], r["site"], int(round(r["radius"])), r["level"], r["modality"]) != \
                            (pc["code"], pc["site"], pc["radius"], pc["level"], mod):
                        bad_parse += 1
                    fnc += bool(r.get("fwer_not_controlled", False))
            for i in range(25):
                fl = {REC[mod][(c, m)][i]["file"] for m in q.MAPS + q.REP2}
                bad_file += len(fl) != 1
        x.update({"records_with_cell_fields_mismatch": bad_parse, "realisations_with_unpaired_files": bad_file,
                  "records_fwer_not_controlled": fnc})
        th = json.loads((SIMRES / f"thresholds_{mod}.json").read_text())
        x["thresholds_fwer_not_controlled"] = th.get("fwer_not_controlled", [])
        # vs cell_summary (counts, detected, snr)
        mism, nchk, snr_mism = [], 0, 0
        for c in cells:
            snrs = set()
            for m in q.MAPS + q.REP2:
                s = CS[mod][f"{c}|MNE|{m}|20|maxstat"]
                rs = REC[mod][(c, m)]
                got = {f"n_{o}": sum(r["outcome"] == o for r in rs) for o in q.OUTCOMES}
                got["n_detected"] = sum(bool(r["detected"]) for r in rs)
                got["n_realisations"] = len(rs)
                for k, v in got.items():
                    nchk += 1
                    if s[k] != v:
                        mism.append([c, m, k, s[k], v])
                snr_rec = float(np.median([r["snr_db_median"] for r in rs]))
                if snr_rec != s["snr_db_median"]:
                    snr_mism += 1
                snrs.add(s["snr_db_median"])
            if len(snrs) != 1:
                raise SystemExit(f"{mod} {c}: snr_db_median differs between maps {snrs}")
            SNR[(mod, c)] = CS[mod][f"{c}|MNE|U1|20|maxstat"]["snr_db_median"]
        x.update({"cell_summary_fields_checked": nchk, "cell_summary_mismatches": mism,
                  "snr_from_records_mismatches": snr_mism, "snr_identical_across_maps_in_every_cell": True})
        # vs fig2c_ple (detected, ple_eu, ple_geo censored)
        n2, m2 = 0, []
        for c in cells:
            for m in q.MAPS + q.REP2:
                e = F2C[mod].get(f"{c}|MNE|{m}|20")
                if e is None:
                    m2.append([c, m, "missing"]); continue
                rs = REC[mod][(c, m)]
                for i, r in enumerate(rs):
                    n2 += 1
                    geo = None if r["contralateral_peak"] else r["ple_geo"]
                    if (e["r"][i], e["detected"][i], e["ple_eu"][i], e["ple_geo"][i], e["contralateral_censored"][i]) != \
                            (r["r"], r["detected"], r["ple_eu"], geo, r["contralateral_peak"]):
                        m2.append([c, m, i])
        x.update({"fig2c_realisations_checked": n2, "fig2c_mismatches": m2})
        xc[mod] = x
        print(utcnow(), mod, "loaded", len(REC[mod]), "cell x map", flush=True)
    for mod in MODS:
        x = xc[mod]
        if x["cell_summary_mismatches"] or x["fig2c_mismatches"] or x["realisations_with_unpaired_files"] or \
                x["records_with_cell_fields_mismatch"] or x["n_cells_E1_E3"] != 72 or x["n_cells_S2"] != 24:
            write("D0_crosschecks.json", {"crosschecks": xc, "status": "FAIL"})
            raise SystemExit(f"{mod}: input cross-check failed")

    # ============================================================================ per-cell vectors and counts
    VEC = {}       # (mod, cell, map, crit) -> np.array(25, bool) ordered by r
    for mod in MODS:
        for c in CELLS[mod] + S2CELLS[mod]:
            for m in q.MAPS + q.REP2:
                rs = REC[mod][(c, m)]
                for cr in CRITS_ALL:
                    VEC[(mod, c, m, cr)] = np.array([q.crit(r, cr) for r in rs], bool)

    def cnt(mod, cells, m, cr):
        return int(sum(int(VEC[(mod, c, m, cr)].sum()) for c in cells))

    def cells_of(mod, level=None, code=None, site=None, radius=None):
        pool = S2CELLS[mod] if level == "S2" else CELLS[mod]
        out = []
        for c in pool:
            p = q.parse_cell(c)
            if level not in (None, "E1-E3") and p["level"] != level:
                continue
            if code and p["code"] != code:
                continue
            if site and p["site"] != site:
                continue
            if radius and p["radius"] != radius:
                continue
            out.append(c)
        return out

    # ---------------------------------------------------------------- D1 four-way outcomes
    d1 = {}
    for mod in MODS:
        for lv in LEVELS_ALL:
            for m in q.MAPS + q.REP2:
                for code in q.CODES + ["all"]:
                    cs = cells_of(mod, lv, None if code == "all" else code)
                    rs = [r for c in cs for r in REC[mod][(c, m)]]
                    e = {o: sum(r["outcome"] == o for r in rs) for o in q.OUTCOMES}
                    e["true"] = e["only_true"] + e["true_plus_false"]
                    e["n"] = len(rs)
                    d1.setdefault(mod, {}).setdefault(lv, {}).setdefault(m, {})[code] = e
    write("D1_fourway.json", {"description": "Four-way outcomes (preset criterion) per modality x level x map x code; "
                              "'all' = 4 codes pooled (n = 600 per level); true = only_true + true_plus_false. MNE, 20 mm, "
                              "maxstat; two-source and misspecified-model maps excluded; S2 reported separately. *rep2 = "
                              "two-repetition variant (first 2 of 8 repetitions).", "table": d1})

    # ---------------------------------------------------------------- D2 criteria
    d2 = {}
    for mod in MODS:
        for lv in LEVELS_ALL + ["E1-E3"]:
            cs = cells_of(mod, lv)
            for m in q.MAPS + q.REP2:
                e = {cr: cnt(mod, cs, m, cr) for cr in CRITS_ALL}
                e["n"] = 25 * len(cs)
                d2.setdefault(mod, {}).setdefault(lv, {})[m] = e
    write("D2_criteria.json", {"description": "True detections per modality x level x map under preset (truth-region peak), "
                               "eu10 / eu20 (strongest peak within 10 / 20 mm Euclidean of the patch), geo10 (geodesic, "
                               "same hemisphere); clean = only_true; any = any suprathreshold cluster. E1-E3 pooled over 72 "
                               "cells (n = 1800); S2 separate.", "table": d2})

    # ---------------------------------------------------------------- D4 tiers (needed by D3/D5)
    d4 = {}
    TIERS = {}
    names = ["weak", "mid", "strong"]
    for mod in MODS:
        cs = CELLS[mod]
        snr = {c: SNR[(mod, c)] for c in cs}
        fprim = {c: int(VEC[(mod, c, "F", "preset")].sum()) for c in cs}
        vals = sorted(snr.values())
        n_distinct = len(set(vals))
        if n_distinct != len(vals):
            raise SystemExit(f"{mod}: tied snr_db_median values")
        gaps = np.diff(vals)
        parts = {"snr": q.tiers(cs, snr), "F_snr_tiebreak": q.tiers(cs, fprim, snr), "F_name_tiebreak": q.tiers(cs, fprim)}
        TIERS[mod] = parts
        e = {"n_cells": len(cs), "n_distinct_snr": n_distinct, "min_gap_between_sorted_snr_dB": float(gaps.min()),
             "boundary_gaps_dB": [float(snr[parts["snr"][1][0]] - snr[parts["snr"][0][-1]]),
                                  float(snr[parts["snr"][2][0]] - snr[parts["snr"][1][-1]])]}
        for tname, pr in parts.items():
            rows = {}
            for ti, cl in enumerate(pr):
                row = {"cells": cl, "n_cells": len(cl), "n": 25 * len(cl),
                       "snr_range_dB": [min(snr[c] for c in cl), max(snr[c] for c in cl)],
                       "snr_range_dB_1dp": [q.round1(min(snr[c] for c in cl)), q.round1(max(snr[c] for c in cl))],
                       "F_preset_range": [min(fprim[c] for c in cl), max(fprim[c] for c in cl)]}
                for cr in ("preset", "eu10"):
                    u = {c: int(VEC[(mod, c, "U1", cr)].sum()) for c in cl}
                    mm = {c: int(VEC[(mod, c, "M1", cr)].sum()) for c in cl}
                    row[cr] = {"U1": sum(u.values()), "M1": sum(mm.values()), "F": cnt(mod, cl, "F", cr),
                               "cells_M1_gt_U1": sum(mm[c] > u[c] for c in cl), "cells_M1_lt_U1": sum(mm[c] < u[c] for c in cl),
                               "cells_M1_eq_U1": sum(mm[c] == u[c] for c in cl)}
                rows[names[ti]] = row
            if tname != "snr":
                rows["boundary_ties"] = q.boundary_ties(cs, fprim, pr)
            e[tname] = rows
        d4[mod] = e
    write("D4_tiers.json", {"description": "Difficulty tiers of the 72 E1-E3 cells. 'snr': by stored per-cell "
                            "snr_db_median (method-independent), ascending, 24 cells per tier. 'F_snr_tiebreak' (companion, "
                            "primary F version): by the classic F map's preset true-detection count, ties broken by "
                            "snr_db_median. 'F_name_tiebreak': same, ties broken by alphabetical cell name (hand-script "
                            "CHECK_PLAN_v3 rule). Counts /600 per tier.", "table": d4})

    def tier_of(mod, c, tname):
        for ti, cl in enumerate(TIERS[mod][tname]):
            if c in cl:
                return names[ti]

    # ---------------------------------------------------------------- D3 crossover cells
    d3 = {}
    for mod in MODS:
        rows = []
        for c in CELLS[mod] + S2CELLS[mod]:
            p = q.parse_cell(c)
            row = {"cell": c, "site": p["site"], "radius_mm": p["radius"], "code": p["code"], "level": p["level"],
                   "snr_db_median": SNR[(mod, c)], "n": 25}
            if p["level"] != "S2":
                row["snr_tier"] = tier_of(mod, c, "snr")
                row["F_tier"] = tier_of(mod, c, "F_snr_tiebreak")
            for cr in ("preset", "eu10", "eu20", "geo10", "clean"):
                row[cr] = {m: int(VEC[(mod, c, m, cr)].sum()) for m in ("U1", "M1", "F")}
            rows.append(row)
        d3[mod] = rows
    write("D3_crossover_cells.json", {"description": "Per-cell crossover data for Fig 2c (two facets: preset, eu10): true "
                                      "detections (/25) of U1 (x), M1 (y) and the classic F map; 72 E1-E3 cells per "
                                      "modality, then the 24 S2 cells (not tiered).", "table": d3})

    # ---------------------------------------------------------------- D5 paired tests
    def strata(mod, cl, a, b, cr):
        out = []
        for c in cl:
            x, y = VEC[(mod, c, a, cr)], VEC[(mod, c, b, cr)]
            out.append((int(np.sum(x & ~y)), int(np.sum(~x & y))))
        return out

    def two_by_two(mod, cl, a, b, cr):
        x = np.concatenate([VEC[(mod, c, a, cr)] for c in cl])
        y = np.concatenate([VEC[(mod, c, b, cr)] for c in cl])
        return {"both_true": int(np.sum(x & y)), f"{a}_only": int(np.sum(x & ~y)), f"{b}_only": int(np.sum(~x & y)),
                "neither": int(np.sum(~x & ~y)), "n_pairs": int(x.size), f"{a}_true": int(x.sum()), f"{b}_true": int(y.sum())}

    primary, pv = {}, {}
    for mod in MODS:
        for cr in ("preset", "eu10"):
            st = strata(mod, CELLS[mod], "M1", "U1", cr)
            res = q.stratified_exact_mcnemar(st)
            res["table_2x2"] = two_by_two(mod, CELLS[mod], "M1", "U1", cr)
            res["per_stratum_b_c"] = {c: list(s) for c, s in zip(CELLS[mod], st)}
            name = f"{mod}|{cr}|M1_vs_U1"
            primary[name] = res
            pv[name] = res["p_two_sided"]
    adj = q.holm(pv)
    for k in primary:
        primary[k]["p_holm"] = adj[k]
        primary[k]["reject_holm_0.05"] = bool(adj[k] < 0.05)
    desc = {}
    for mod in MODS:
        for cr in ("preset", "eu10"):
            d = {}
            for tname in ("snr", "F_snr_tiebreak"):
                for ti, cl in enumerate(TIERS[mod][tname]):
                    r_ = q.stratified_exact_mcnemar(strata(mod, cl, "M1", "U1", cr))
                    d[f"M1_vs_U1|{tname}_tier|{names[ti]}"] = {k: r_[k] for k in ("B_M1_only", "C_other_only", "N_discordant", "net_B_minus_C", "p_two_sided")}
            r_ = q.stratified_exact_mcnemar(strata(mod, CELLS[mod], "M1", "F", cr))
            r_["table_2x2"] = two_by_two(mod, CELLS[mod], "M1", "F", cr)
            d["M1_vs_F|all_E1_E3"] = r_
            for ti, cl in enumerate(TIERS[mod]["snr"]):
                r2 = q.stratified_exact_mcnemar(strata(mod, cl, "M1", "F", cr))
                d[f"M1_vs_F|snr_tier|{names[ti]}"] = {k: r2[k] for k in ("B_M1_only", "C_other_only", "N_discordant", "net_B_minus_C", "p_two_sided")}
            for site in q.SITES:
                cl = cells_of(mod, None, None, site)
                r_ = q.stratified_exact_mcnemar(strata(mod, cl, "M1", "U1", cr))
                d[f"M1_vs_U1|site|{site}"] = {k: r_[k] for k in ("B_M1_only", "C_other_only", "N_discordant", "net_B_minus_C", "p_two_sided")}
                for rad in q.RADII:
                    cl = cells_of(mod, None, None, site, rad)
                    r_ = q.stratified_exact_mcnemar(strata(mod, cl, "M1", "U1", cr))
                    d[f"M1_vs_U1|patch|{site}_{rad}"] = {k: r_[k] for k in ("B_M1_only", "C_other_only", "N_discordant", "net_B_minus_C", "p_two_sided")}
            for lv in q.LEVELS:
                cl = cells_of(mod, lv)
                r_ = q.stratified_exact_mcnemar(strata(mod, cl, "M1", "U1", cr))
                d[f"M1_vs_U1|level|{lv}"] = {k: r_[k] for k in ("B_M1_only", "C_other_only", "N_discordant", "net_B_minus_C", "p_two_sided")}
            desc[f"{mod}|{cr}"] = d
    write("D5_paired_tests.json", {
        "description": "Paired tests of true detections. Primary (DV-B15): per modality, stratified exact McNemar of M1 vs U1 "
                       "(72 cell strata, E1-E3 pooled, 1800 paired realisations, two-sided) under the preset and eu10 "
                       "criteria; 4 tests, Holm. Descriptive (uncorrected): by SNR / F tier, M1 vs classic F, per site, "
                       "per patch, per level. B = M1-only pairs, C = other-map-only pairs.",
        "method": APP["tables"]["D5_paired_tests"],
        "primary": primary, "holm_family": sorted(pv), "descriptive": desc})

    # ---------------------------------------------------------------- D6 classic F
    d6 = {"definition": APP["tables"]["D6_classic_F"]["definition"], "fwer": {}}
    for mod in MODS:
        th = json.loads((SIMRES / f"thresholds_{mod}.json").read_text())
        man = json.loads((SIMRES / f"manifest_null_{mod}.json").read_text())["md5"]
        cal = [NULLDIR / mod / f"n{i:04d}.npz" for i in range(500)]
        val = [NULLDIR / mod / f"n{i:04d}.npz" for i in range(500, 1000)]
        md5_ok = sum(md5_file(f) == man.get(str(f)) for f in cal + val)
        mc = [float(np.load(f)["max|MNE|F|20"][0]) for f in cal]
        mv = [float(np.load(f)["max|MNE|F|20"][0]) for f in val]
        thr = float(np.quantile(mc, 0.95))
        x = int(np.sum(np.array(mv) > thr))
        lo, hi = q.clopper_pearson(x, 500)
        stored = th["fwer_validation"]["MNE|F|20"]
        d6["fwer"][mod] = {"threshold_recomputed": thr, "threshold_stored": th["thresholds"]["MNE|F|20"],
                           "threshold_equal": thr == th["thresholds"]["MNE|F|20"], "n_validation": 500, "n_exceed": x,
                           "fwer": x / 500, "ci95_clopper_pearson": [lo, hi], "stored_record": stored,
                           "stored_equal": (x == stored["n_exceed"] and abs(lo - stored["ci95_clopper_pearson"][0]) < 1e-12
                                            and abs(hi - stored["ci95_clopper_pearson"][1]) < 1e-12),
                           "in_gate_keys": "MNE|F|20" in th["gate_keys"], "gate_keys": th["gate_keys"],
                           "null_files_md5_matching_manifest": md5_ok, "n_null_files": len(cal) + len(val),
                           "calibration": "n0000-n0499", "validation": "n0500-n0999",
                           "max_F_validation_quantiles": [float(v) for v in np.quantile(mv, [0.5, 0.95, 0.99])]}
        d6.setdefault("counts", {})[mod] = {lv: {"fourway_all_codes": d1[mod][lv]["F"]["all"], "criteria": d2[mod][lv]["F"]}
                                            for lv in LEVELS_ALL}
        d6["counts"][mod]["E1-E3"] = {"criteria": d2[mod]["E1-E3"]["F"]}
        print(utcnow(), mod, "F nulls done", x, flush=True)
    write("D6_classic_F.json", d6)

    # ---------------------------------------------------------------- D7 per-site unpaired PLE (E2)
    d7, s3chk = {}, []
    patches = [(s, r) for s in q.SITES for r in q.RADII] + [(s, None) for s in q.SITES]
    for mod in MODS:
        for m in q.MAPS:
            for site, rad in patches:
                pk = f"{site}_{rad}" if rad else f"{site}_all"
                cl = cells_of(mod, "E2", None, site, rad)
                rs = [r for c in cl for r in REC[mod][(c, m)]]
                det = [r for r in rs if r["detected"]]
                ipsi = [r for r in det if not r["contralateral_peak"]]
                rng = np.random.default_rng(q.seed_for("DV-B15", "ple", mod, m, pk))
                geo = q.summarise([r["ple_geo"] for r in ipsi], N_BOOT, rng)
                eu = q.summarise([r["ple_eu"] for r in det], N_BOOT, rng)
                d7.setdefault(mod, {}).setdefault(m, {})[pk] = {
                    "n": len(rs), "n_detected": len(det), "n_contralateral_detected": len(det) - len(ipsi),
                    "geo_median_mm": geo["median"], "geo_ci95": geo["ci95"], "n_geo": geo["n"],
                    "eu_median_mm": eu["median"], "eu_ci95": eu["ci95"], "n_eu": eu["n"],
                    "seed": q.seed_for("DV-B15", "ple", mod, m, pk)}
    write("D7_ple_per_site.json", {"description": "Unpaired peak localisation error per modality x map x patch (and per "
                                   "site, radii pooled: '<site>_all'), level E2, 4 codes pooled, MNE, maxstat. geo: geodesic "
                                   "PLE median over detected realisations with a same-hemisphere peak; eu: Euclidean PLE "
                                   "median over detected realisations; 95 % percentile bootstrap CI, 10,000 resamples.",
                                   "table": d7})

    # ---------------------------------------------------------------- D8 Q4 pooled
    d8 = {}
    for mod in MODS:
        e = {"maps": {m: {"clean": d2[mod]["E1-E3"][m]["clean"], "true": d2[mod]["E1-E3"][m]["preset"],
                          "eu10": d2[mod]["E1-E3"][m]["eu10"], "n": 1800} for m in q.MAPS}}
        rk = {}
        for k in ("clean", "true", "eu10"):
            lst = sorted(q.RSA_VARIANTS, key=lambda m: (-e["maps"][m][k], m))
            rk[k] = {"order": lst, "counts": [e["maps"][m][k] for m in lst],
                     "ties": [[a, b] for a, b in zip(lst, lst[1:]) if e["maps"][a][k] == e["maps"][b][k]]}
            allo = sorted(q.MAPS, key=lambda m: (-e["maps"][m][k], m))
            rk[k + "_all_maps_order"] = allo
        e["rsa_only_ranking"] = rk
        d8[mod] = e
    write("D8_q4_pooled.json", {"description": "Q4 rule inputs: E1-E3 pooled (/1800) clean (preset only_true), true "
                                "(preset), eu10 (strongest peak <= 10 mm) for every map; RSA-only ranking among M1, M2, M2d, "
                                "M2e (descending; ties listed); all-map order given for reference.", "table": d8})

    # ---------------------------------------------------------------- D9 PSF + E2 changes
    G = np.load(CACHE / "group.npz")
    xyz = np.load(CACHE / "fsbase.npz")["xyz"].astype(np.float64)
    d9 = {"psf": {}, "e2_preset_to_eu10": {}}
    for mod in MODS:
        pp = json.loads((SIMRES / f"psf_prediction_{mod}.json").read_text())["entries"]
        for site in q.SITES:
            for rad in q.RADII:
                pk = f"{site}_{rad}"
                st = pp[f"MNE|{pk}"]
                psf = G[f"psfmean_{mod}_MNE_{pk}"].astype(np.float64)
                half = psf >= 0.5 * psf.max()
                patch = G[f"patchfs_{mod}_{pk}"]
                truth = G[f"truth_{mod}_MNE_{pk}"].astype(bool)
                union = half.copy()
                union[patch] = True
                sd = q.spatial_dispersion(psf, half, xyz, G[f"centroid_{mod}_{pk}"].astype(np.float64))
                d9["psf"].setdefault(mod, {})[pk] = {
                    "n_halfmax_vertices": st["n_halfmax_vertices"], "n_halfmax_recomputed": int(half.sum()),
                    "sd_halfmax_mm": st["sd_halfmax_mm"], "sd_halfmax_recomputed_mm": sd,
                    "sd_equal_1e-9": abs(sd - st["sd_halfmax_mm"]) < 1e-9,
                    "n_truth_vertices": int(truth.sum()), "n_patch_vertices_fs": int(np.unique(patch).size),
                    "truth_equals_patch_union_halfmax": bool(np.array_equal(union, truth)),
                    "psf_peak_ple_geo_mm": st["ple_geo_mm"], "psf_peak_ple_eu_mm": st["ple_eu_mm"]}
        d9["e2_preset_to_eu10"][mod] = {m: {"preset": d2[mod]["E2"][m]["preset"], "eu10": d2[mod]["E2"][m]["eu10"],
                                            "change": d2[mod]["E2"][m]["eu10"] - d2[mod]["E2"][m]["preset"],
                                            "eu20": d2[mod]["E2"][m]["eu20"], "geo10": d2[mod]["E2"][m]["geo10"]}
                                        for m in q.MAPS + q.REP2}
    write("D9_psf.json", {"description": "Point-spread half-max region (MNE; psfmean >= 0.5 max) vertex count and "
                          "PSF-weighted SD (mm) per modality x patch, stored and recomputed; truth-region size; and the "
                          "per-map E2 change from the preset to the eu10 criterion (/600).", "table": d9})

    # ---------------------------------------------------------------- extra quantities for regression
    def paired_geo(mod, cl, a, b):
        diffs = []
        for c in cl:
            for ra, rb in zip(REC[mod][(c, a)], REC[mod][(c, b)]):
                if ra["detected"] and rb["detected"] and not (ra["contralateral_peak"] or rb["contralateral_peak"]):
                    diffs.append(ra["ple_geo"] - rb["ple_geo"])
        return (float(np.median(diffs)) if diffs else None), len(diffs)

    hq1_med, hq1_n = paired_geo("meg", cells_of("meg", "E2", "mixed"), "M2", "U1")
    hq1_stored = json.loads((SIMRES / "H_Q1_verdict.json").read_text())
    sens = {mod: json.loads((SIMRES / f"sensor_detection_{mod}.json").read_text()) for mod in MODS}
    s3 = json.loads(FIGS3.read_text())["panels"]["S3"]["per_modality"]

    # ============================================================================ regression checks
    checks = []

    def chk(cid, section, item, expected, computed, mode="exact"):
        if mode == "exact":
            ok = expected == computed
        elif mode == "round1":
            ok = computed is not None and q.round1(computed) == expected
        elif mode == "round1pct":
            ok = computed is not None and q.round1(100 * computed) == expected
        elif mode == "bool":
            ok = bool(computed) is True and expected is True
        else:
            raise ValueError(mode)
        checks.append({"id": cid, "section": section, "item": item, "expected": expected, "computed": computed,
                       "compare": mode, "result": "PASS" if ok else "FAIL"})

    E = EXP["S0_T1_E2_table"]
    for mod in MODS:
        for cr in ("preset", "eu10"):
            for m in ("U1", "M1"):
                chk("S0_T1_E2_table", "0", f"{mod} E2 {cr} {m} /600", E[mod][cr][m], d2[mod]["E2"][m][cr])
    E = EXP["S0_E2_changes"]
    for m, (a, b) in E["eeg"].items():
        chk("S0_E2_changes", "0", f"eeg E2 {m} preset", a, d2["eeg"]["E2"][m]["preset"])
        chk("S0_E2_changes", "0", f"eeg E2 {m} eu10", b, d2["eeg"]["E2"][m]["eu10"])
    for m, (a, b) in E["meg"].items():
        chk("S0_E2_changes", "0", f"meg E2 {m} preset", a, d2["meg"]["E2"][m]["preset"])
        chk("S0_E2_changes", "0", f"meg E2 {m} eu10", b, d2["meg"]["E2"][m]["eu10"])
    chk("S0_E2_changes", "0", "eeg U1 change", E["deltas"]["eeg_U1"], d9["e2_preset_to_eu10"]["eeg"]["U1"]["change"])
    chk("S0_E2_changes", "0", "eeg M1 change", E["deltas"]["eeg_M1"], d9["e2_preset_to_eu10"]["eeg"]["M1"]["change"])
    for mod in EXP["S0_E2_directions"]["modalities"]:
        ch = {m: d9["e2_preset_to_eu10"][mod][m]["change"] for m in q.MAPS}
        ok = all(ch[m] >= 0 for m in ("U3", "M1", "M2d", "M2e")) and ch["M2"] < 0 and all(ch[m] < 0 for m in ("F", "U1", "U2"))
        chk("S0_E2_directions", "0", f"{mod}: searchlight maps U3/M1/M2d/M2e hold or rise, M2 drops, F/U1/U2 drop "
            f"(changes {ch})", True, ok, "bool")
    E = EXP["S0_PSF_halfmax_vertices"]["MNE"]
    for pk, v in E.items():
        for mod in MODS:
            chk("S0_PSF_halfmax_vertices", "0", f"{mod} MNE {pk} half-max vertices", v[mod], d9["psf"][mod][pk]["n_halfmax_vertices"])
            chk("S0_PSF_halfmax_vertices", "0", f"{mod} MNE {pk} half-max vertices (recomputed)", v[mod], d9["psf"][mod][pk]["n_halfmax_recomputed"])
    E = EXP["S01_any_vs_true"]["meg_E2_M1"]
    chk("S01_any_vs_true", "0.1", "meg E2 M1 any significant cluster", E["any"], d2["meg"]["E2"]["M1"]["any"])
    chk("S01_any_vs_true", "0.1", "meg E2 M1 true (preset)", E["true"], d2["meg"]["E2"]["M1"]["preset"])
    for code, (u, m_) in EXP["S01_STG15_codes"]["meg_E2_STG_15_preset_per_code"].items():
        c = f"meg_{code}_STG_15_E2"
        chk("S01_STG15_codes", "0.1", f"meg STG-15 E2 {code} U1 /25", u, int(VEC[("meg", c, "U1", "preset")].sum()))
        chk("S01_STG15_codes", "0.1", f"meg STG-15 E2 {code} M1 /25", m_, int(VEC[("meg", c, "M1", "preset")].sum()))
    for mod in MODS:
        for stat in ("CN_true_group", "U1ch_max"):
            tot = sum(v["n_detected"] for k, v in sens[mod]["cells"].items()
                      if k.endswith(f"|sensor|{stat}") and "_pure_pattern_" in k and k.split("|")[0].endswith("_S2"))
            n = sum(v["n"] for k, v in sens[mod]["cells"].items()
                    if k.endswith(f"|sensor|{stat}") and "_pure_pattern_" in k and k.split("|")[0].endswith("_S2"))
            chk("S01_sensor_S2_pure", "0.1", f"{mod} sensor {stat} S2 pure pattern /150 (n = {n})",
                EXP["S01_sensor_S2_pure"][mod][stat], tot)
    E = EXP["S01_sensor_fwer"]["meg_CN_true_group"]
    vv = sens["meg"]["validation"]["sensor|CN_true_group"]
    chk("S01_sensor_fwer", "0.1", "meg sensor crossnobis n_exceed", E["n_exceed"], vv["n_exceed"])
    chk("S01_sensor_fwer", "0.1", "meg sensor crossnobis FWER %", E["pct"], vv["fwer"], "round1pct")
    lo, hi = q.clopper_pearson(vv["n_exceed"], vv["n_validation"])
    chk("S01_sensor_fwer", "0.1", "meg sensor crossnobis CI low %", E["ci_pct"][0], lo, "round1pct")
    chk("S01_sensor_fwer", "0.1", "meg sensor crossnobis CI high %", E["ci_pct"][1], hi, "round1pct")
    checks.append({"id": "S01_story_numbers", "section": "0.1", "item": EXP["S01_story_numbers"]["note"],
                   "expected": None, "computed": None, "compare": "n/a", "result": "N/A"})
    # 1.2
    E = EXP["S12_F_fwer"]
    chk("S12_F_fwer", "1.2", "meg F n_exceed /500", E["meg"]["n_exceed"], d6["fwer"]["meg"]["n_exceed"])
    for mod in MODS:
        f = d6["fwer"][mod]
        chk("S12_F_fwer", "1.2", f"{mod} F realised FWER %", E[mod]["pct"], f["fwer"], "round1pct")
        chk("S12_F_fwer", "1.2", f"{mod} F CI low %", E[mod]["ci_pct"][0], f["ci95_clopper_pearson"][0], "round1pct")
        chk("S12_F_fwer", "1.2", f"{mod} F CI high %", E[mod]["ci_pct"][1], f["ci95_clopper_pearson"][1], "round1pct")
        chk("S12_F_fwer", "1.2", f"{mod} F not among the 7 screened keys", True, not f["in_gate_keys"], "bool")
    for m, v in EXP["S12_E2_F_U1_M1"]["meg_preset"].items():
        chk("S12_E2_F_U1_M1", "1.2", f"meg E2 preset {m} /600", v, d2["meg"]["E2"][m]["preset"])
    E = EXP["S12_core_facts"]
    for mod in MODS:
        for cr in ("preset", "eu10"):
            for m, vals in E[mod][cr].items():
                for lv, v in zip(E["levels"], vals):
                    chk("S12_core_facts", "1.2", f"{mod} {cr} {m} {lv} /600", v, d2[mod][lv][m][cr])
    for m, v in E["meg_E2_clean_preset"].items():
        chk("S12_core_facts", "1.2", f"meg E2 clean (preset) {m}", v, d2["meg"]["E2"][m]["clean"])
    for mod in MODS:
        chk("S12_snr_no_ties", "1.2", f"{mod} distinct snr_db_median among 72 cells", EXP["S12_snr_no_ties"]["n_distinct"],
            d4[mod]["n_distinct_snr"])
        chk("S12_snr_no_ties", "1.2", f"{mod} cells per SNR tier", [24, 24, 24],
            [d4[mod]["snr"][t]["n_cells"] for t in names])
        for t in names:
            rng_ = d4[mod]["snr"][t]["snr_range_dB"]
            chk("S12_tier_ranges_dB", "1.2", f"{mod} {t} tier SNR min (dB)", EXP["S12_tier_ranges_dB"][mod][t][0], rng_[0], "round1")
            chk("S12_tier_ranges_dB", "1.2", f"{mod} {t} tier SNR max (dB)", EXP["S12_tier_ranges_dB"][mod][t][1], rng_[1], "round1")
            for cr in ("preset", "eu10"):
                u, m_ = EXP["S12_tier_counts"][mod][cr][t]
                chk("S12_tier_counts", "1.2", f"{mod} {t} tier {cr} U1", u, d4[mod]["snr"][t][cr]["U1"])
                chk("S12_tier_counts", "1.2", f"{mod} {t} tier {cr} M1", m_, d4[mod]["snr"][t][cr]["M1"])
    for mod in MODS:
        cl = cells_of(mod, "E2", None, "STG", 15)
        chk("S12_STG15_E2_eu10", "1.2", f"{mod} STG-15 E2 eu10 U1 /100", EXP["S12_STG15_E2_eu10"][mod][0], cnt(mod, cl, "U1", "eu10"))
        chk("S12_STG15_E2_eu10", "1.2", f"{mod} STG-15 E2 eu10 M1 /100", EXP["S12_STG15_E2_eu10"][mod][1], cnt(mod, cl, "M1", "eu10"))
    chk("S12_HQ1_median", "1.2", f"H_Q1 median M2 - U1 geodesic (mm), n = {hq1_n} same-hemisphere pairs",
        EXP["S12_HQ1_median"]["median_diff_mm"], hq1_med, "round1")
    chk("S12_HQ1_median", "1.2", "H_Q1 median equals stored H_Q1_verdict.json median_diff_mm_ipsilateral", True,
        hq1_med == hq1_stored["median_diff_mm_ipsilateral"] and hq1_n == hq1_stored["n_ipsilateral_pairs"], "bool")
    dirs_ok, dirs = True, {}
    for mod in MODS:
        for cr in ("preset", "eu10"):
            for t in names:
                a = np.sign(d4[mod]["snr"][t][cr]["M1"] - d4[mod]["snr"][t][cr]["U1"])
                b = np.sign(d4[mod]["F_snr_tiebreak"][t][cr]["M1"] - d4[mod]["F_snr_tiebreak"][t][cr]["U1"])
                dirs[f"{mod}|{cr}|{t}"] = [int(a), int(b)]
                dirs_ok &= bool(a == b)
    chk("S12_Ftier_same_direction", "1.2", f"sign(M1-U1) SNR tiers vs F tiers {dirs}", True, dirs_ok, "bool")
    # 1.6
    for mod in MODS:
        for m, v in EXP["S16_rep2"]["E2_preset_true"][mod].items():
            chk("S16_rep2", "1.6", f"{mod} E2 preset {m} /600", v, d2[mod]["E2"][m]["preset"])
    for mod, key in (("meg", "S16_meg"), ("eeg", "S16_eeg")):
        E = EXP[key]
        for k in ("clean", "true", "eu10"):
            for m, v in E[k].items():
                chk(key, "1.6", f"{mod} E1-E3 {k} {m} /1800", v, d8[mod]["maps"][m][k])
    rk = d8["meg"]["rsa_only_ranking"]
    chk("S16_meg", "1.6", "meg: M1 first among RSA variants in clean, true, eu10", True,
        all(rk[k]["order"][0] == "M1" and not any("M1" in t for t in rk[k]["ties"]) for k in ("clean", "true", "eu10")), "bool")
    chk("S16_meg", "1.6", "meg clean order top 3", ["M1", "M2d", "M2e"], rk["clean"]["order"][:3])
    rk = d8["eeg"]["rsa_only_ranking"]
    chk("S16_eeg", "1.6", "eeg clean order top 3", ["M2d", "M2e", "M1"], rk["clean"]["order"][:3])
    chk("S16_eeg", "1.6", "eeg true order top 2", ["M1", "M2d"], rk["true"]["order"][:2])
    chk("S16_eeg", "1.6", "eeg eu10 order top 2", ["M1", "M2d"], rk["eu10"]["order"][:2])
    chk("S16_U3_clean", "1.6", "meg U3 clean /1800", EXP["S16_U3_clean"]["meg"], d8["meg"]["maps"]["U3"]["clean"])
    chk("S16_U3_clean", "1.6", "eeg U3 clean /1800", EXP["S16_U3_clean"]["eeg"], d8["eeg"]["maps"]["U3"]["clean"])
    cl_eeg = {m: d8["eeg"]["maps"][m]["clean"] for m in q.MAPS}
    chk("S16_U3_clean", "1.6", f"eeg U3 clean is the largest of all maps {cl_eeg}", True,
        all(cl_eeg["U3"] > v for m, v in cl_eeg.items() if m != "U3"), "bool")
    # extras
    for m, v in EXP["X13_S2"]["eeg_S2_preset"].items():
        chk("X13_S2", "1.3 (extra)", f"eeg S2 preset {m} /600", v, d2["eeg"]["S2"][m]["preset"])
    for pk, v in EXP["X13_psf_sd_15mm"]["meg"].items():
        chk("X13_psf_sd_15mm", "1.3 (extra)", f"meg MNE {pk} PSF SD (mm)", v, d9["psf"]["meg"][pk]["sd_halfmax_mm"], "round1")
    e15 = [d9["psf"]["eeg"][f"{s}_15"]["sd_halfmax_mm"] for s in q.SITES]
    chk("X13_psf_sd_15mm", "1.3 (extra)", "eeg MNE 15-mm PSF SD min (mm)", EXP["X13_psf_sd_15mm"]["eeg_range_15mm"][0], min(e15), "round1")
    chk("X13_psf_sd_15mm", "1.3 (extra)", "eeg MNE 15-mm PSF SD max (mm)", EXP["X13_psf_sd_15mm"]["eeg_range_15mm"][1], max(e15), "round1")
    for mod in MODS:
        a6 = [d9["psf"][mod][f"{s}_{r}"]["sd_halfmax_mm"] for s in q.SITES for r in q.RADII]
        chk("X18_psf_sd_6patch", "1.8 (extra)", f"{mod} MNE 6-patch PSF SD min", EXP["X18_psf_sd_6patch"][f"{mod}_range"][0], min(a6), "round1")
        chk("X18_psf_sd_6patch", "1.8 (extra)", f"{mod} MNE 6-patch PSF SD max", EXP["X18_psf_sd_6patch"][f"{mod}_range"][1], max(a6), "round1")
    E = EXP["X18_fig2b"]["meg_E2"]
    chk("X18_fig2b", "1.8 (extra)", "meg E2 U2 true", E["U2"]["true"], d1["meg"]["E2"]["U2"]["all"]["true"])
    chk("X18_fig2b", "1.8 (extra)", "meg E2 U2 true_plus_false", E["U2"]["true_plus_false"], d1["meg"]["E2"]["U2"]["all"]["true_plus_false"])
    for m in ("M1", "U1"):
        chk("X18_fig2b", "1.8 (extra)", f"meg E2 {m} true", E[m]["true"], d1["meg"]["E2"][m]["all"]["true"])
        chk("X18_fig2b", "1.8 (extra)", f"meg E2 {m} clean", E[m]["clean"], d1["meg"]["E2"][m]["all"]["only_true"])
    for m in ("M1", "M2d", "M2e", "M2"):
        med, n = paired_geo("meg", cells_of("meg", "E2"), m, "U1")
        ev, en = EXP["X18_fig2d_paired_ple"][m]
        chk("X18_fig2d_paired_ple", "1.8 (extra)", f"meg E2 {m}-U1 paired geodesic median (mm)", ev, med, "round1")
        chk("X18_fig2d_paired_ple", "1.8 (extra)", f"meg E2 {m}-U1 same-hemisphere both-detected pairs", en, n)
    for mod in MODS:
        for t in names:
            row = d4[mod]["F_name_tiebreak"][t]
            got = [row["preset"]["U1"], row["preset"]["M1"], row["eu10"]["U1"], row["eu10"]["M1"]]
            chk("X_handscript_Ftiers", "CHECK_PLAN_v3 (extra)", f"{mod} F tier (name tie-break) {t} [pU1, pM1, eU1, eM1]",
                EXP["X_handscript_Ftiers"][mod][t], got)
    for mod in MODS:
        for m, v in EXP["X_lead_clean_E2"][mod].items():
            chk("X_lead_clean_E2", "LEAD_SPOTCHECKS (extra)", f"{mod} E2 clean {m}", v, d2[mod]["E2"][m]["clean"])
    r_ = q.stratified_exact_mcnemar(strata("meg", cells_of("meg", "E2"), "M1", "U1", "preset"))
    chk("X_referee_discordant_E2", "REFEREE (extra)", "meg E2 preset M1-only, U1-only pairs",
        EXP["X_referee_discordant_E2"]["meg_E2_preset_M1_vs_U1"], [r_["B_M1_only"], r_["C_other_only"]])
    E = EXP["X_referee_snr_tiers_worse"]
    chk("X_referee_snr_tiers_worse", "R2_REFEREE (extra)", "meg preset cells M1 < U1, weak + mid SNR tiers",
        E["meg_preset_M1_worse_cells"]["weak_plus_mid"],
        d4["meg"]["snr"]["weak"]["preset"]["cells_M1_lt_U1"] + d4["meg"]["snr"]["mid"]["preset"]["cells_M1_lt_U1"])
    chk("X_referee_snr_tiers_worse", "R2_REFEREE (extra)", "meg preset cells M1 < U1, strong SNR tier",
        E["meg_preset_M1_worse_cells"]["strong"], d4["meg"]["snr"]["strong"]["preset"]["cells_M1_lt_U1"])
    chk("X_referee_snr_tiers_worse", "R2_REFEREE (extra)", "eeg preset cells M1 < U1, strong SNR tier",
        E["eeg_preset_M1_worse_cells"]["strong"], d4["eeg"]["snr"]["strong"]["preset"]["cells_M1_lt_U1"])
    n_s3, bad_s3 = 0, []
    for mod in MODS:
        for m, blk in s3[mod].items():
            for pt in blk["points"]:
                mine = d7[mod][m][pt["patch"]]
                n_s3 += 1
                ok = (pt["n_ple_ipsi"] == mine["n_geo"] and pt["n_detected"] == mine["n_detected"] and pt["n"] == mine["n"]
                      and ((pt["y"] is None and mine["geo_median_mm"] is None) or
                           (pt["y"] is not None and mine["geo_median_mm"] is not None and abs(pt["y"] - mine["geo_median_mm"]) <= 5.0001e-5)))
                if not ok:
                    bad_s3.append([mod, m, pt["patch"], pt["y"], mine["geo_median_mm"], pt["n_ple_ipsi"], mine["n_geo"]])
    checks.append({"id": "X_figS3_medians", "section": "v3 Supp Fig S3 (extra)", "item": f"{n_s3} per-patch E2 geodesic "
                   "medians and n vs FigS3 caption facts", "expected": 0, "computed": len(bad_s3), "mismatches": bad_s3,
                   "compare": "exact (number of mismatches)", "result": "PASS" if not bad_s3 and n_s3 == 84 else "FAIL"})
    # input-consistency checks as checks too
    for mod in MODS:
        x = xc[mod]
        checks.append({"id": "C_inputs", "section": "input consistency", "item": f"{mod}: outcomes.jsonl vs cell_summary "
                       f"({x['cell_summary_fields_checked']} fields), fig2c_ple ({x['fig2c_realisations_checked']} realisations), "
                       "pairing by file, snr per cell", "expected": 0,
                       "computed": len(x["cell_summary_mismatches"]) + len(x["fig2c_mismatches"]) + x["snr_from_records_mismatches"]
                       + x["realisations_with_unpaired_files"] + x["records_with_cell_fields_mismatch"],
                       "compare": "exact", "result": "PASS" if (len(x["cell_summary_mismatches"]) + len(x["fig2c_mismatches"])
                                                               + x["snr_from_records_mismatches"] + x["realisations_with_unpaired_files"]
                                                               + x["records_with_cell_fields_mismatch"]) == 0 else "FAIL"})
        f = d6["fwer"][mod]
        checks.append({"id": "C_F_threshold", "section": "input consistency", "item": f"{mod}: F threshold and validation "
                       "exceedances recomputed from the null files equal thresholds_<mod>.json; null md5 vs manifest",
                       "expected": [True, True, 1000], "computed": [f["threshold_equal"], f["stored_equal"], f["null_files_md5_matching_manifest"]],
                       "compare": "exact", "result": "PASS" if (f["threshold_equal"] and f["stored_equal"] and f["null_files_md5_matching_manifest"] == 1000) else "FAIL"})
        for pk, e in d9["psf"][mod].items():
            ok = e["n_halfmax_vertices"] == e["n_halfmax_recomputed"] and e["sd_equal_1e-9"] and e["truth_equals_patch_union_halfmax"]
            checks.append({"id": "C_psf", "section": "input consistency", "item": f"{mod} {pk}: half-max count, SD recomputed; "
                           "truth mask = patch union half-max", "expected": True, "computed": ok, "compare": "bool",
                           "result": "PASS" if ok else "FAIL"})
    for k, v in primary.items():
        ok = abs(v["p_two_sided"] - v["p_two_sided_scipy_binomtest"]) <= 1e-12 * max(1.0, v["p_two_sided"]) or \
            (v["p_two_sided"] > 0 and abs(v["p_two_sided"] / v["p_two_sided_scipy_binomtest"] - 1) < 1e-9)
        checks.append({"id": "C_mcnemar_scipy", "section": "method check", "item": f"{k}: own exact p vs scipy binomtest",
                       "expected": True, "computed": ok, "compare": "bool", "result": "PASS" if ok else "FAIL"})

    n_pass = sum(c["result"] == "PASS" for c in checks)
    n_fail = sum(c["result"] == "FAIL" for c in checks)
    write("D0_crosschecks.json", {"crosschecks": xc, "status": "PASS"})
    write("D_regression_checks.json", {"n_checks": len(checks), "n_pass": n_pass, "n_fail": n_fail,
                                       "n_na": sum(c["result"] == "N/A" for c in checks), "checks": checks})
    outs = sorted(OUT.glob("D*.json"))
    man = {"files": {p.name: md5_file(p) for p in outs if p.name != "D_manifest.json"}}
    write("D_manifest.json", man)
    print(utcnow(), f"done: {len(checks)} checks, {n_pass} PASS, {n_fail} FAIL", flush=True)
    return 0 if n_fail == 0 else 2


if __name__ == "__main__":
    sys.exit(main())
