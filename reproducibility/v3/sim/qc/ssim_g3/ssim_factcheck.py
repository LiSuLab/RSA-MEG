"""S-SIM panel fact-check (2026-12-06). Own code; reads W-B outputs read-only; writes only PANEL_FACTCHECK.json here.
Run: nice -n 10 venv/bin/python -I ssim_factcheck.py"""
import sys, json, glob, hashlib
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from ssim_g3 import RES, OUT, RUNS, NULL, SENT, q7, cp

FC = ("true_plus_false", "only_false")
TRUE = ("only_true", "true_plus_false")
CODES = ["uniform", "heterogeneous", "mixed", "pure_pattern"]
rng = np.random.default_rng(20261208)
md5 = lambda p: hashlib.md5(Path(p).read_bytes()).hexdigest()
DN = json.loads((OUT / "G2_DIGEST_NUMBERS.json").read_text())


def load(mod):
    R = {}
    with open(RES / f"outcomes_{mod}.jsonl") as fh:
        for line in fh:
            r = json.loads(line)
            if r["kind"] == "signal" and r["inference"] == "maxstat" and r["kernel"] == "MNE" and int(r["sl_radius"]) == 20:
                R.setdefault((r["level"], r["method"]), {})[(r["cell_key"], r["r"])] = r
    return R


def counts(rs):
    rs = list(rs)
    return {"n": len(rs), "n_detected": sum(r["detected"] for r in rs), "n_true_detected": sum(r["outcome"] in TRUE for r in rs),
            "n_false_containing": sum(r["outcome"] in FC for r in rs)}


def sel(d, codes):
    return {k: v for k, v in d.items() if v["code"] in codes}


def fcdiff(A, B):
    ks = sorted(set(A) & set(B))
    x = np.array([float(A[k]["outcome"] in FC) - float(B[k]["outcome"] in FC) for k in ks])
    b = x[rng.integers(0, x.size, size=(10000, x.size))].mean(1)
    return {"n_pairs": len(ks), "mean": round(float(x.mean()), 4), "ci95_check_seed20261208": [round(float(np.percentile(b, 2.5)), 4), round(float(np.percentile(b, 97.5)), 4)]}


def nullmax(mod, keys):
    out = {}
    for f in sorted(glob.glob(str(NULL / mod / "n*.npz"))):
        i = int(Path(f).name[1:5])
        if i >= 1000:
            continue
        d = np.load(f)
        for k in keys:
            kk = k if k.startswith("sensor|") else "max|" + k
            if kk in d.files:
                out.setdefault(k, {})[i] = float(d[kk][0])
    res = {}
    for k, v in out.items():
        c = [v[i] for i in range(500)]
        va = np.array([v[i] for i in range(500, 1000)])
        t = q7(c, 0.95)
        x = int((va > t).sum())
        res[k] = {"thr_own": t, "n_exceed": x, "n_validation": 500, "fwer": x / 500, "ci95_cp": cp(x, 500)}
    return res


F = {"provenance": {"script": "ssim_factcheck.py", "script_md5": md5(__file__),
                    "inputs_md5": {f"outcomes_{m}.jsonl": md5(RES / f"outcomes_{m}.jsonl") for m in ("meg", "eeg")},
                    "scope": "MNE, maxstat, searchlight 20 mm; true = only_true + true_plus_false; fc = true_plus_false + only_false"}}
for mod in ("meg", "eeg"):
    R = load(mod)
    E2 = lambda m, codes=CODES: sel(R[("E2", m)], codes)
    W = json.loads((RES / f"thresholds_{mod}.json").read_text())
    # 1. rep2
    keys = ["MNE|M1|20", "MNE|M1rep2|20", "MNE|U1rep2|20", "MNE|M2rep2|20", "sensor|CN_true_group", "sensor|U1ch_max"]
    nm = nullmax(mod, keys)
    for k in nm:
        if not k.startswith("sensor|"):
            nm[k]["WB_thr"] = W["thresholds"].get(k)
            nm[k]["WB_fwer_validation"] = W["fwer_validation"].get(k)
            used = {r["threshold"] for r in R[("E2", k.split("|")[1])].values()}
            nm[k]["threshold_used_in_outcomes"] = sorted(used)
            nm[k]["gated"] = k in W["gate_keys"]
    F[f"{mod}_item1_rep2"] = {m: counts(E2(m).values()) for m in ("M1", "M1rep2", "U1", "U1rep2", "M2", "M2rep2")}
    F[f"{mod}_item1_null_fwer"] = nm
    # 2. true per code
    F[f"{mod}_item2_true_by_code"] = {c: {m: counts(E2(m, [c]).values())["n_true_detected"] for m in ("M1", "U1")} for c in CODES}
    F[f"{mod}_item2_true_by_code"]["all"] = {m: counts(E2(m).values())["n_true_detected"] for m in ("M1", "U1")}
    # 3. levels: detections and true detections per level
    F[f"{mod}_item3_levels"] = {lv: {m: counts(sel(R[(lv, m)], CODES).values()) for m in ("M1", "U1")} for lv in ("E1", "E2", "E3", "S2")}
    # 4a. sd median over detected (finite), E2 all codes
    F[f"{mod}_item4a_sd_median_detected_mm"] = {}
    for m in ("U1", "U2", "U3", "M1", "M2", "M2e", "M2d"):
        s = [r["sd"] for r in E2(m).values() if r["detected"] and r["sd"] is not None and np.isfinite(r["sd"])]
        F[f"{mod}_item4a_sd_median_detected_mm"][m] = {"median": round(float(np.median(s)), 2), "n": len(s),
                                                        "DN": DN[f"{mod}_E2_by_code_method"]["all"][m]["sd_median_det"]}
    # 4b. extent medians
    cs = json.loads((RES / f"cell_summary_{mod}.json").read_text())["cells"]
    ck = f"{mod}_mixed_IFG_15_E2"
    F[f"{mod}_item4b_extent_IFG15_mixed"] = {m: {"own_median_detected": float(np.median([r["extent"] for k, r in R[("E2", m)].items() if k[0] == ck and r["detected"]])),
                                                 "n_detected": sum(r["detected"] for k, r in R[("E2", m)].items() if k[0] == ck),
                                                 "CS": cs[f"{ck}|MNE|{m}|20|maxstat"]["dvb9"]["extent_detected_median"]} for m in ("U1", "M1", "M2")}
    F[f"{mod}_item4b_extent_mixed_all6cells"] = {m: {"own_median_detected": float(np.median([r["extent"] for r in E2(m, ["mixed"]).values() if r["detected"]])),
                                                     "n_detected": counts(E2(m, ["mixed"]).values())["n_detected"]} for m in ("U1", "M2")}
    # 5. fc differences
    F[f"{mod}_item5_fc_diff"] = {}
    for grp, codes in (("all", CODES), ("mixed", ["mixed"])):
        for a in ("M2e", "M2d"):
            o = fcdiff(E2(a, codes), E2("U1", codes))
            dn = DN[f"{mod}_E2_paired"][grp][f"{a}-U1"]
            o["DN_mean"], o["DN_ci95"] = dn["fc_diff_mean"], dn["fc_diff_ci"]
            o["DN_path"] = f"G2_DIGEST_NUMBERS.json:{mod}_E2_paired.{grp}.{a}-U1.fc_diff_mean/fc_diff_ci"
            F[f"{mod}_item5_fc_diff"][f"{grp}|{a}-U1"] = o
    # 6. sensor S2 pure_pattern and E2 counts from run npz with own thresholds
    S = json.loads((RES / f"sensor_detection_{mod}.json").read_text())
    so = {}
    for lv, code in (("S2", "pure_pattern"), ("E2", "all")):
        codes = CODES if code == "all" else [code]
        for k in ("sensor|U1ch_max", "sensor|CN_true_group"):
            nd = n = 0
            wb = 0
            for c in codes:
                for site in ("HG", "STG", "IFG"):
                    for rad in (5, 15):
                        cell = f"{mod}_{c}_{site}_{rad}_{lv}"
                        wb += S["cells"][f"{cell}|{k}"]["n_detected"]
                        for r_ in range(25):
                            d = np.load(RUNS / mod / cell / f"r{r_:03d}.npz")
                            nd += int(float(d[k][0]) > nm[k]["thr_own"]); n += 1
            so[f"{lv}|{code}|{k}"] = {"own_n_detected": nd, "n": n, "WB_sum_of_cells": wb}
    F[f"{mod}_item6_sensor"] = so
    F[f"{mod}_item6_sensor_WB_validation"] = S["validation"]
(OUT / "PANEL_FACTCHECK.json").write_text(json.dumps(F, indent=1, default=float))
print(json.dumps(F, indent=0, default=float)[:20000])
