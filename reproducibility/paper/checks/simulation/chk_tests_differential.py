"""CHK-SIM differential test of the frozen P1-P5 / Holm / IUT / bootstrap / EEG-default logic (local, synthetic data).

My own implementation (below, numpy + math only; scipy.stats.wilcoxon because the frozen test names scipy) is compared
with the executor's evaluate_q2.predictions() and eeg_default() on synthetic outcome records with known structure.
The executor modules are imported from a local copy of $Q2/code (md5-checked); v3 simlib.common is NOT imported
(its import creates directories): a stub provides rng_for with the v3 recipe SeedSequence([20261204, crc32(parts)]).
Writes only to the local chk_sim/out folder.
"""
import sys
import json
import math
import types
import zlib
import hashlib
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

HERE = Path(__file__).resolve().parent
CODE = HERE.parent / ("remote_code" if (HERE.parent / "remote_code").exists() else "exec_code_copy")
OUT = HERE.parent / "out" / "chk_tests_differential.json"
FROZEN = {"evaluate_q2.py": "0f077fa72c4d4cc057c7a34d3275e174", "q2stats.py": "3419babe79e8077395aaacddc6591b34",
          "q2common.py": "dcf3ea50454e450fd0e9ec345d551548"}
for k, v in FROZEN.items():
    assert hashlib.md5((CODE / k).read_bytes()).hexdigest() == v, k


def v3_rng_for(*parts):
    seed = [20261204, zlib.crc32("|".join(str(p) for p in parts).encode()) & 0x7FFFFFFF]
    return np.random.default_rng(seed), seed


stub_pkg = types.ModuleType("simlib")
stub_common = types.ModuleType("simlib.common")
stub_common.rng_for = v3_rng_for
stub_pkg.common = stub_common
sys.modules["simlib"] = stub_pkg
sys.modules["simlib.common"] = stub_common
sys.dont_write_bytecode = True
sys.path.insert(0, str(CODE))
import evaluate_q2 as EV  # noqa: E402

# ------------------------------------------------------------------ my implementation
def mcnemar_p(a, b):
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    n10, n01 = int(np.sum(a & ~b)), int(np.sum(~a & b))
    n = n10 + n01
    if n == 0:
        return 1.0, n10, n01
    return float(sum(math.comb(n, k) for k in range(n10, n + 1)) / 2 ** n), n10, n01


def holm(p):
    names = sorted(p, key=lambda k: p[k])
    m = len(names)
    out, run = {}, 0.0
    for i, k in enumerate(names):
        run = max(run, min(1.0, (m - i) * p[k]))
        out[k] = run
    return out


def boot_same_order(dJ, dE, strata, n_boot, rng):
    d = dJ.astype(float) - dE.astype(float)
    groups = [np.flatnonzero(strata == s) for s in np.unique(strata)]
    draws = np.empty(n_boot)
    for k in range(n_boot):
        draws[k] = sum(d[g[rng.integers(0, g.size, g.size)]].sum() for g in groups) / d.size
    return float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))


def boot_other_order(dJ, dE, strata, n_boot, seed=12345):
    rng = np.random.default_rng(seed)
    d = dJ.astype(float) - dE.astype(float)
    us = np.unique(strata)
    idx = {s: np.flatnonzero(strata == s) for s in us}
    draws = np.zeros(n_boot)
    for s in us[::-1]:
        g = idx[s]
        draws += d[g][rng.integers(0, g.size, (n_boot, g.size))].sum(1)
    draws /= d.size
    return float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))


def mine(by, unc, R):
    def det(key, site=None, code=None, crit="eu10"):
        recs = [x for x in by[key] if (site is None or x["site"] == site) and (code is None or x["code"] == code)]
        return np.array([x[crit]["detected"] for x in recs]), recs
    res = {}
    a, _ = det("EEG|U1", "STG", "uniform"); b, _ = det("MEG|U1", "STG", "uniform")
    res["P1"] = mcnemar_p(a, b)[0]
    a, _ = det("MEG|M1", "STG", "pure_pattern"); b, _ = det("EEG|M1", "STG", "pure_pattern")
    res["P2"] = mcnemar_p(a, b)[0]
    e20, E = det("EEG|U1", crit="eu20"); m20, M = det("MEG|U1", crit="eu20")
    pairs = [(x["spread_mm"], y["spread_mm"]) for x, y, ok1, ok2 in zip(E, M, e20, m20) if ok1 and ok2]
    pairs = [(x, y) for x, y in pairs if np.isfinite(x) and np.isfinite(y)]
    dd = np.array([x - y for x, y in pairs])
    res["P3"] = 1.0 if np.sum(dd != 0) == 0 else float(wilcoxon(dd, alternative="greater", zero_method="wilcox").pvalue)
    j, J = det("JOINT|M1"); m, _ = det("MEG|M1"); e, _ = det("EEG|M1")
    res["P4"] = mcnemar_p(j, m)[0]
    rng, _ = v3_rng_for("q2mod", "P4_bootstrap")
    strata = np.array([x["cell_idx"] for x in J])
    lo, hi = boot_same_order(j, e, strata, 10000, rng)
    lo2, hi2 = boot_other_order(j, e, strata, 10000)
    m2, _ = det("MEG2|M1"); e2, _ = det("EEG2|M1")
    res["P5"] = max(mcnemar_p(j, m2)[0], mcnemar_p(j, e2)[0])
    adj = holm({k: res[k] for k in ("P1", "P2", "P3", "P4", "P5")})
    keys = {"P1": ["EEG|U1", "MEG|U1"], "P2": ["MEG|M1", "EEG|M1"], "P3": ["EEG|U1", "MEG|U1"], "P4": ["JOINT|M1", "MEG|M1", "EEG|M1"],
            "P5": ["JOINT|M1", "MEG2|M1", "EEG2|M1"]}
    verd = {}
    for k in adj:
        v = "Supported" if adj[k] < 0.05 and (k != "P4" or lo > -0.05) else "Not supported"
        if any(kk in unc for kk in keys[k]):
            v = "EXCLUDED (FWER not controlled)"
        if R < 25:
            v = "INCOMPLETE"
        verd[k] = v
    # EEG default
    cc, pe = {}, {}
    for mth in ("M1", "M2d"):
        cl = [x for x in by[f"EEG|{mth}"] if x["eu10"]["clean"]]
        cc[mth] = len(cl)
        pe[mth] = float(np.median([x["peak_error_eu10"] for x in cl])) if cl else None
    if cc["M1"] != cc["M2d"]:
        ch = "M1" if cc["M1"] > cc["M2d"] else "M2d"
    elif pe["M1"] is None or pe["M2d"] is None or pe["M1"] == pe["M2d"]:
        ch = "tie"
    else:
        ch = "M1" if pe["M1"] < pe["M2d"] else "M2d"
    return {"p": res, "holm": adj, "verdict": verd, "boot_same": (lo, hi), "boot_other": (lo2, hi2), "eeg_default": ch,
            "clean": cc, "pe": pe}


# ------------------------------------------------------------------ synthetic outcomes
def synth(seed, R=50, eff=None):
    rng = np.random.default_rng(seed)
    cells = EV.Q.cells()
    keys = ["MEG|U1", "EEG|U1", "MEG|M1", "EEG|M1", "JOINT|M1", "MEG2|M1", "EEG2|M1", "EEG|M2d", "MEG|F", "EEG|F"]
    eff = eff or {}
    src = []
    for c in cells:
        base = rng.uniform(0.1, 0.8)
        for r in range(R):
            z = rng.standard_normal()                          # shared latent per realisation -> paired correlation
            for k in keys:
                p = np.clip(base + eff.get(k, 0.0) + (0.15 if (k == "EEG|U1" and c["site"] == "STG" and c["code"] == "uniform") else 0), 0.01, 0.99)
                det = bool(rng.random() < 1 / (1 + np.exp(-(np.log(p / (1 - p)) + 1.5 * z))))
                det20 = det or bool(rng.random() < 0.3)
                fal = bool(rng.random() < 0.3)
                pe = float(rng.uniform(0, 10)) if det else None
                spread = float(rng.normal(20 + (3 if k.startswith("EEG") else 0), 5))
                if rng.random() < 0.02:
                    spread = float("nan")
                src.append({"cell_key": c["cell_key"], "cell_idx": c["cell_idx"], "site": c["site"], "code": c["code"], "amp": c["amp"],
                            "r": r, "key": k, "eu10": {"detected": det, "clean": det and not fal}, "eu20": {"detected": det20},
                            "peak_error_eu10": pe, "spread_mm": spread})
    rng.shuffle(src)                                             # order must not matter
    return src


cases = []
for seed, eff, unc, R in [(1, {"JOINT|M1": 0.08, "MEG2|M1": 0.02}, set(), 50), (2, {"MEG|M1": 0.1}, set(), 50),
                          (3, {"JOINT|M1": 0.15}, {"EEG2|M1"}, 50), (4, {}, set(), 24), (5, {"EEG|M2d": 0.0}, set(), 50)]:
    src = synth(seed, R, eff)
    by = EV._table(src)
    ex = EV.predictions(by, unc, R)
    exd = EV.eeg_default(by)
    my = mine(by, unc, R)
    cmp = {}
    for k in ("P1", "P2", "P3", "P4", "P5"):
        cmp[k] = {"p_exec": ex[k]["p_one_sided"], "p_mine": my["p"][k], "holm_exec": ex[k]["p_holm"], "holm_mine": my["holm"][k],
                  "verdict_exec": ex[k]["verdict"], "verdict_mine": my["verdict"][k],
                  "match": bool(abs(ex[k]["p_one_sided"] - my["p"][k]) <= 1e-12 * max(1, my["p"][k]) + 1e-15
                                and abs(ex[k]["p_holm"] - my["holm"][k]) <= 1e-12 and ex[k]["verdict"] == my["verdict"][k])}
    b = ex["P4"]["joint_minus_eeg"]["ci95"]
    cmp["P4_boot"] = {"exec": b, "mine_same_order": my["boot_same"], "mine_other_order": my["boot_other"],
                      "same_order_identical": bool(np.allclose(b, my["boot_same"], atol=0, rtol=0)),
                      "other_order_abs_diff": float(max(abs(b[0] - my["boot_other"][0]), abs(b[1] - my["boot_other"][1])))}
    cmp["eeg_default"] = {"exec": exd["choice"], "mine": my["eeg_default"], "clean_exec": exd["clean_counts"], "clean_mine": my["clean"],
                          "match": exd["choice"] == my["eeg_default"] and exd["clean_counts"] == my["clean"]}
    cases.append({"seed": seed, "eff": eff, "unc": sorted(unc), "R": R, "cmp": cmp})
    print(seed, {k: (v["match"] if "match" in v else v.get("same_order_identical")) for k, v in cmp.items()})

# Holm edge case vs mine
for pv in ({"a": 0.01, "b": 0.04, "c": 0.03, "d": 0.5, "e": 0.012}, {"a": 0.2, "b": 0.2, "c": 0.01, "d": 0.01, "e": 0.9}):
    from q2stats import holm as exholm  # noqa: E402
    ea, ma = exholm(pv), holm(pv)
    cases.append({"holm_case": pv, "exec": ea, "mine": ma, "match": all(abs(ea[k] - ma[k]) < 1e-15 for k in pv)})
    print("holm", all(abs(ea[k] - ma[k]) < 1e-15 for k in pv))
json.dump({"cases": cases, "code_md5": FROZEN}, open(OUT, "w"), indent=1, default=str)
print("wrote", OUT)
