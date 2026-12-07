"""S-SIM G3 independent verification of the W-B G2 simulation (2026-12-06).

Own minimal code (numpy/scipy only); imports nothing from W-B's code. Reads W-B outputs read-only; writes only to
$V/sim/qc/ssim_g3/. Run:  nice -n 10 venv/bin/python -I ssim_g3.py <part> ...   parts: freeze hq1 npz nulls spot consist
"""
import sys, os, json, hashlib, re, glob, time, datetime as dt
from pathlib import Path
import numpy as np

V = Path("/Users/mickey/Documents/Codex/rsa-soto-2026-10-03/revision_20261204_v3")
RES, CODE, CACHE, NULL, RUNS = V / "sim/results", V / "sim/code", V / "sim/cache", V / "sim/null", V / "sim/runs"
OUT = V / "sim/qc/ssim_g3"
SENT = 10000.0


def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def ts(s):
    return dt.datetime.fromisoformat(s.replace("Z", "+00:00"))


def save(name, obj):
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / name, "w") as fh:
        json.dump(obj, fh, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))


def read_jsonl(mod):
    with open(RES / f"outcomes_{mod}.jsonl") as fh:
        return [json.loads(l) for l in fh]


# ----------------------------------------------------------------------------- statistics, own implementations
def avg_ranks(a):
    a = np.asarray(a, float)
    o = np.argsort(a, kind="mergesort")
    r = np.empty(a.size)
    i = 0
    s = a[o]
    while i < a.size:
        j = i
        while j + 1 < a.size and s[j + 1] == s[i]:
            j += 1
        r[o[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return r


def exact_signed_rank(d, zero="wilcox"):
    """Exact sign-flip (conditional) distribution of T+ given the ranks. zero='wilcox': drop zeros, rank the rest;
    'pratt': rank with zeros, then drop zeros (zsplit gives the same exact conditional p: zeros add a constant)."""
    d = np.asarray(d, float)
    if zero == "wilcox":
        dd = d[d != 0]
        r = avg_ranks(np.abs(dd))
    else:
        r_all = avg_ranks(np.abs(d))
        dd, r = d[d != 0], r_all[d != 0]
    r2 = np.rint(2 * r).astype(int)
    T2 = int(r2[dd > 0].sum())
    dist = np.zeros(int(r2.sum()) + 1)
    dist[0] = 1.0
    for v in r2:
        new = dist.copy()
        new[v:] += dist[:-v] if v > 0 else 0
        dist = new
    p = dist / dist.sum()
    return {"n_nonzero": int(dd.size), "T_plus": T2 / 2.0, "p_greater_U1_less": float(p[T2:].sum()),
            "p_less_M2_less": float(p[:T2 + 1].sum())}


def normal_signed_rank(d):
    """Normal approximation, zeros dropped (wilcox), tie-corrected variance, no continuity correction."""
    from scipy.stats import norm
    d = np.asarray(d, float)
    dd = d[d != 0]
    n = dd.size
    r = avg_ranks(np.abs(dd))
    T = r[dd > 0].sum()
    mu = n * (n + 1) / 4.0
    _, cnt = np.unique(np.abs(dd), return_counts=True)
    var = n * (n + 1) * (2 * n + 1) / 24.0 - np.sum(cnt ** 3 - cnt) / 48.0
    z = (T - mu) / np.sqrt(var)
    return {"n_nonzero": n, "T_plus": float(T), "z": float(z), "p_greater_U1_less": float(norm.sf(z)),
            "p_less_M2_less": float(norm.cdf(z))}


def sign_test(d):
    from scipy.stats import binom
    d = np.asarray(d, float)
    k, n = int(np.sum(d > 0)), int(np.sum(d != 0))
    return {"n_pos": k, "n_nonzero": n, "p_greater_U1_less": float(binom.sf(k - 1, n, 0.5)),
            "p_less_M2_less": float(binom.cdf(k, n, 0.5))}


def q7(x, q):
    """Quantile, Hyndman-Fan type 7 (linear interpolation), own implementation."""
    s = np.sort(np.asarray(x, float))
    h = (s.size - 1) * q
    lo = int(np.floor(h))
    hi = min(lo + 1, s.size - 1)
    return float(s[lo] + (h - lo) * (s[hi] - s[lo]))


def cp(x, n, conf=0.95):
    from scipy.stats import beta
    a = 1 - conf
    lo = 0.0 if x == 0 else float(beta.ppf(a / 2, x, n - x + 1))
    hi = 1.0 if x == n else float(beta.ppf(1 - a / 2, x + 1, n - x))
    return [lo, hi]


# ----------------------------------------------------------------------------- mesh helpers, own implementations
def fsmesh():
    F = np.load(CACHE / "fsbase.npz")
    indptr, indices = F["adj_indptr"], F["adj_indices"]
    nbr = [indices[indptr[i]:indptr[i + 1]] for i in range(len(indptr) - 1)]
    return F, nbr


def own_clusters(mask, nbr):
    lab = -np.ones(mask.size, int)
    out = []
    for s in np.flatnonzero(mask):
        if lab[s] >= 0:
            continue
        k = len(out)
        stack, comp = [s], []
        lab[s] = k
        while stack:
            v = stack.pop()
            comp.append(v)
            for w in nbr[v]:
                if w != v and mask[w] and lab[w] < 0:
                    lab[w] = k
                    stack.append(w)
        out.append(np.array(comp))
    return out


# ============================================================================= PART freeze / provenance / C1-C3
def part_freeze():
    res = {}
    FZ = json.loads((RES / "G2_FREEZE.json").read_text())
    fz_t = ts(FZ["frozen_utc"])
    res["G2_FREEZE_md5"] = md5(RES / "G2_FREEZE.json")
    res["G2_FREEZE_md5_expected"] = "abe910457e651dab59cac4637f4bdb39"
    res["frozen_utc"] = FZ["frozen_utc"]
    res["code_now_vs_freeze"] = {f: (md5(CODE / f) == m) for f, m in FZ["code_md5"].items()}
    res["config_now_vs_freeze"] = md5(CODE / "sim_config.json") == FZ["config_md5"]
    res["inputs_now_vs_freeze"] = {Path(p).name: (md5(p) == m) for p, m in FZ["inputs_md5"].items()}
    res["frozen_code_mtime_before_freeze"] = {f: dt.datetime.fromtimestamp(os.path.getmtime(CODE / f), dt.timezone.utc) < fz_t
                                              for f in FZ["code_md5"]}
    reviewed = {"evaluate_groupB.py": "cd757ca0957bcc3008b770101846f016", "groupb_metrics.py": "3ca205cbcdc5f40cf42015adb578fe50",
                "groupb_tests.py": "f03e66446d921658f9daf154ad0005f0", "hq1_verdict_groupB.py": "f4429c44b82419cb3b4d4dfd1ba6ef25",
                "q2_pareto_groupB.py": "c9b69818d6b5b7889d42b7ca0f572116", "g2_evaluate_groupB.sh": "962de982839095e759e5e8411e7cf0ea",
                "evaluate.py": "a20aeb5378db07cae4b29f01348a3024", "hq1_verdict.py": "705f6d08dbf9ba7f7d0227de90642b5d",
                "q2_pareto.py": "f47c76f2d8a2d02196eb1c1925144baa", "g2_evaluate.sh": "0688e0cc119439373268be3e6aec088e"}
    res["eval_code_now_vs_SSIM_reviewed"] = {f: (md5(CODE / f) == m) for f, m in reviewed.items()}
    # every npz: run-time provenance vs freeze, start after freeze, mtime after freeze; manifests
    simlib_fz = {k.split("/")[1]: v for k, v in FZ["code_md5"].items() if k.startswith("simlib/")}
    fz_inputs = FZ["inputs_md5"]
    for mod in ("meg", "eeg"):
        for kind, files in (("runs", sorted(glob.glob(str(RUNS / mod / "*" / "r*.npz")))),
                            ("null", sorted(glob.glob(str(NULL / mod / "n*.npz"))))):
            bad, n, tmin, tmax, mt_bad = [], 0, None, None, 0
            for f in files:
                d = np.load(f)
                p = json.loads(str(d["meta|provenance"]))
                n += 1
                ok = (p["script_md5"] == FZ["code_md5"]["run_sim.py"] and p["config_md5"] == FZ["config_md5"]
                      and all(p["simlib_md5"].get(k) == v for k, v in simlib_fz.items())
                      and all(fz_inputs.get(k) == v for k, v in p["inputs_md5"].items()))
                t = ts(p["start_utc"])
                tmin = t if tmin is None or t < tmin else tmin
                tmax = t if tmax is None or t > tmax else tmax
                if not ok or t < fz_t:
                    bad.append(Path(f).name)
                if dt.datetime.fromtimestamp(os.path.getmtime(f), dt.timezone.utc) < fz_t:
                    mt_bad += 1
            res[f"npz_{kind}_{mod}"] = {"n": n, "n_bad_provenance_or_prefreeze": len(bad), "first_bad": bad[:5],
                                        "start_min": str(tmin), "start_max": str(tmax), "n_mtime_before_freeze": mt_bad}
            man = json.loads((RES / f"manifest_{'runs' if kind == 'runs' else 'null'}_{mod}.json").read_text())["md5"]
            mism = [k for k, v in man.items() if md5(k) != v]
            res[f"manifest_{kind}_{mod}"] = {"n_listed": len(man), "n_on_disk": len(files),
                                             "listed_eq_disk": sorted(man) == sorted(files), "n_md5_mismatch": len(mism)}
    # result files: provenance script md5 = reviewed; start after driver end; recorded input md5 = file now
    driver_end = ts(json.loads((V / "status/DONE_sim_G2_driver.json").read_text())["end_utc"])
    rr = {}
    for f in sorted(RES.glob("*.json")):
        try:
            j = json.loads(f.read_text())
        except Exception as e:
            rr[f.name] = {"error": str(e)}
            continue
        p = j.get("provenance") if isinstance(j, dict) else None
        if not p or "script" not in p:
            continue
        mtime = dt.datetime.fromtimestamp(os.path.getmtime(f), dt.timezone.utc)
        sname = Path(p["script"]).name
        e = {"script": sname, "script_md5_ok": reviewed.get(sname, FZ["code_md5"].get(sname)) in (p["script_md5"], None),
             "start": p.get("start_utc"), "after_freeze": mtime > fz_t,
             "after_driver_end": (ts(p["start_utc"]) >= driver_end) if p.get("start_utc") else None,
             "config_md5_ok": p.get("config_md5") == FZ["config_md5"]}
        ins = p.get("inputs_md5", {})
        e["inputs_md5_match_now"] = all((not Path(k).exists()) or md5(k) == v for k, v in ins.items())
        rr[f.name] = e
    res["result_provenance"] = rr
    # C1: only g2_evaluate_groupB.sh ran
    logs = sorted(os.listdir(V / "logs"))
    st_ = sorted(os.listdir(V / "status"))
    old = [x for x in logs + st_ if re.search(r"sim_G2_(outcomes|summary|q2|hq1)", x)]
    res["C1_old_g2_evaluate_artifacts"] = old
    res["C1_g2b_logs"] = [x for x in logs if x.startswith("sim_G2B_")]
    res["C3_RUNNING_files"] = [x for x in st_ if x.startswith("RUNNING")]
    res["status_sim_G2"] = {x: json.loads((V / "status" / x).read_text()).get("exit_code") for x in st_
                            if x.startswith("DONE_sim_G2") or x.startswith("DONE_g2b")}
    save("part_freeze.json", res)
    print(json.dumps({k: v for k, v in res.items() if k != "result_provenance"}, indent=1, default=str))
    print("result provenance:", json.dumps(rr, indent=0, default=str))


# ============================================================================= PART hq1 (from outcomes_meg.jsonl)
def hq1_select(recs):
    sel = {}
    for r in recs:
        if (r["modality"] == "meg" and r["kind"] == "signal" and r["code"] == "mixed" and r["level"] == "E2"
                and r["site"] in ("HG", "STG", "IFG") and float(r["radius"]) in (5.0, 15.0) and r["kernel"] == "MNE"
                and r["inference"] == "maxstat" and r["method"] in ("U1", "M2") and int(r["sl_radius"]) == 20):
            k = (r["cell_key"], int(r["r"]))
            assert r["method"] not in sel.setdefault(k, {}), k
            sel[k][r["method"]] = r
    for k, v in sel.items():
        assert v["U1"]["file"] == v["M2"]["file"], k
    return sel


def hq1_stats(pairs, thr_u1=None):
    det = lambda p, m: (p[m]["gmax"] > thr_u1) if (m == "U1" and thr_u1 is not None) else p[m]["detected"]
    both = [p for p in pairs if det(p, "U1") and det(p, "M2")]
    d = np.array([p["M2"]["ple_geo"] - p["U1"]["ple_geo"] for p in both])
    contra = lambda r: r["ple_geo"] >= SENT
    ipsi = [p for p in both if not (contra(p["U1"]) or contra(p["M2"]))]
    di = np.array([p["M2"]["ple_geo"] - p["U1"]["ple_geo"] for p in ipsi])
    fc = lambda r: r["outcome"] in ("true_plus_false", "only_false")
    o = {"n_pairs": len(pairs), "n_detected_U1": int(sum(det(p, "U1") for p in pairs)),
         "n_detected_M2": int(sum(det(p, "M2") for p in pairs)), "n_both_detect": len(both),
         "n_zero_diff": int(np.sum(d == 0)), "n_contralateral_U1_detected": int(sum(det(p, "U1") and contra(p["U1"]) for p in pairs)),
         "n_contralateral_M2_detected": int(sum(det(p, "M2") and contra(p["M2"]) for p in pairs)),
         "n_contralateral_both_detected_pairs": len(both) - len(ipsi), "n_ipsilateral_pairs": len(ipsi),
         "median_diff_mm_all_incl_sentinel": float(np.median(d)) if d.size else None,
         "median_diff_mm_ipsilateral": float(np.median(di)) if di.size else None,
         "mean_diff_mm_ipsilateral": float(np.mean(di)) if di.size else None,
         "false_rate_M2": float(np.mean([fc(p["M2"]) for p in pairs])), "false_rate_U1": float(np.mean([fc(p["U1"]) for p in pairs]))}
    return o, d, di, both


def part_hq1():
    recs = read_jsonl("meg")
    sel = hq1_select(recs)
    keys = sorted(sel)
    pairs = [sel[k] for k in keys]
    res = {"n_cells": len({k[0] for k in keys}), "cells": sorted({k[0] for k in keys})}
    o, d, di, both = hq1_stats(pairs)
    res["pooled"] = o
    # (a) tests
    res["a_exact_wilcox_zero_dropped"] = exact_signed_rank(d, "wilcox")
    res["a_normal_wilcox_zero_dropped"] = normal_signed_rank(d)
    res["a_exact_pratt_eq_zsplit"] = exact_signed_rank(d, "pratt")
    res["a_sign_test"] = sign_test(d)
    res["a_ipsilateral_only_exact"] = exact_signed_rank(di, "wilcox")
    res["a_ipsilateral_only_normal"] = normal_signed_rank(di)
    from scipy.stats import wilcoxon
    sc = {}
    for zm in ("wilcox", "pratt", "zsplit"):
        for meth in ("auto", "exact", "asymptotic"):
            try:
                sc[f"{zm}|{meth}"] = [float(wilcoxon(d, alternative="greater", zero_method=zm, method=meth).pvalue),
                                      float(wilcoxon(d, alternative="less", zero_method=zm, method=meth).pvalue)]
            except Exception as e:
                sc[f"{zm}|{meth}"] = str(e)[:120]
    res["a_scipy_crosscheck_[p_U1_less,p_M2_less]"] = sc
    res["diffs_sorted_mm"] = sorted(float(x) for x in d)
    # (b) bootstrap, own seed, and W-B's seed replicated (pairs in jsonl order)
    fc = lambda r: float(r["outcome"] in ("true_plus_false", "only_false"))
    x = np.array([fc(p["M2"]) - fc(p["U1"]) for p in pairs])
    rng = np.random.default_rng(20261206)
    bs = x[rng.integers(0, x.size, size=(10000, x.size))].mean(1)
    res["b_own_seed"] = {"diff": float(x.mean()), "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]}
    order = []
    seen = set()
    for r in recs:
        k = (r["cell_key"], int(r["r"]))
        if k in sel and k not in seen:
            seen.add(k)
            order.append(k)
    x2 = np.array([fc(sel[k]["M2"]) - fc(sel[k]["U1"]) for k in order])
    rng2 = np.random.default_rng([20261204, sum(map(ord, "hq1"))])
    bs2 = x2[rng2.integers(0, x2.size, size=(10000, x2.size))].mean(1)
    res["b_WB_seed_replicated"] = [float(np.percentile(bs2, 2.5)), float(np.percentile(bs2, 97.5))]
    # verdict rule
    pa, prev = res["a_exact_wilcox_zero_dropped"]["p_less_M2_less"], res["a_exact_wilcox_zero_dropped"]["p_greater_U1_less"]
    ub = res["b_own_seed"]["ci95"][1]
    res["verdict_own"] = "Supported" if (pa < 0.05 and ub < 0.05) else ("Reversed" if prev < 0.05 else "Not supported")
    # per cell
    pc = {}
    for ck in res["cells"]:
        cp_ = [sel[k] for k in keys if k[0] == ck]
        pc[ck] = hq1_stats(cp_)[0]
    res["per_cell"] = pc
    # contralateral detail
    res["contralateral_records"] = [{"cell": p["U1"]["cell_key"], "r": p["U1"]["r"], "method": m, "detected": p[m]["detected"],
                                     "ple_geo": p[m]["ple_geo"], "ple_eu": p[m]["ple_eu"], "peak": p[m]["peak"]}
                                    for p in pairs for m in ("U1", "M2") if p[m]["ple_geo"] >= SENT]
    # threshold sensitivity for U1 (detection = gmax > thr; PLE does not depend on the threshold)
    th = json.loads((RES / "thresholds_meg.json").read_text())
    alt = {"round2_used": th["thresholds"]["MNE|U1|20"], "round1": th["thresholds_round1_for_round2_keys"]["MNE|U1|20"]}
    u1all = []
    for f in sorted(glob.glob(str(NULL / "meg" / "n*.npz"))):
        u1all.append(float(np.load(f)["max|MNE|U1|20"][0]))
    alt["q95_all_2000_nulls"] = q7(u1all, 0.95)
    sens = {}
    for nm, t in alt.items():
        oo, dd, ddi, _ = hq1_stats(pairs, thr_u1=t)
        sens[nm] = {"thr": t, "n_detected_U1": oo["n_detected_U1"], "n_both": oo["n_both_detect"],
                    "exact": exact_signed_rank(dd, "wilcox"), "median_ipsi": oo["median_diff_mm_ipsilateral"]}
    res["u1_threshold_sensitivity"] = sens
    # compare with W-B
    W = json.loads((RES / "H_Q1_verdict.json").read_text())
    cmpk = ["n_pairs", "n_both_detect", "n_zero_diff", "n_detected_U1", "n_detected_M2", "n_contralateral_U1_detected",
            "n_contralateral_M2_detected", "n_contralateral_both_detected_pairs", "n_ipsilateral_pairs",
            "median_diff_mm_ipsilateral", "mean_diff_mm_ipsilateral", "false_rate_M2", "false_rate_U1"]
    res["compare_WB"] = {k: [W.get(k), o.get(k), W.get(k) == o.get(k) or (isinstance(W.get(k), float) and abs(W[k] - o[k]) < 1e-9)] for k in cmpk}
    res["compare_WB"]["median_diff_mm"] = [W["median_diff_mm"], o["median_diff_mm_all_incl_sentinel"]]
    res["compare_WB"]["p_a_U1_less"] = [W["p_a_U1_less"], res["a_exact_wilcox_zero_dropped"]["p_greater_U1_less"], res["a_normal_wilcox_zero_dropped"]["p_greater_U1_less"]]
    res["compare_WB"]["p_a_M2_less"] = [W["p_a_M2_less"], res["a_exact_wilcox_zero_dropped"]["p_less_M2_less"], res["a_normal_wilcox_zero_dropped"]["p_less_M2_less"]]
    res["compare_WB"]["false_rate_diff_ci95"] = [W["false_rate_diff_ci95"], res["b_own_seed"]["ci95"], res["b_WB_seed_replicated"]]
    res["compare_WB"]["verdict"] = [W["verdict"], res["verdict_own"]]
    def _eq(a, b):
        if isinstance(a, float) and isinstance(b, float):
            return abs(a - b) < 1e-9
        return a == b
    res["compare_WB_per_cell_mismatches"] = {ck: {k: [W["per_cell"][ck].get(k), v.get(k)] for k in cmpk
                                                  if not _eq(W["per_cell"][ck].get(k), v.get(k))} for ck, v in pc.items()}
    eu = W["secondary_companions"]["euclidean_ple_wilcoxon"]
    de = np.array([p["M2"]["ple_eu"] - p["U1"]["ple_eu"] for p in both])
    res["euclid_companion"] = {"WB": [eu["p_U1_less"], eu["median_diff_mm"]], "own_exact": exact_signed_rank(de, "wilcox"),
                               "own_normal": normal_signed_rank(de), "own_median": float(np.median(de))}
    save("part_hq1.json", res)
    print(json.dumps(res, indent=1, default=str)[:12000])


# ============================================================================= PART npz: recompute the 300 H_Q1 records from the maps
def part_npz():
    recs = read_jsonl("meg")
    sel = hq1_select(recs)
    G = np.load(CACHE / "group.npz")
    F, nbr = fsmesh()
    hemi = F["hemi"]
    th = json.loads((RES / "thresholds_meg.json").read_text())["thresholds"]
    mism = []
    n = 0
    contra_check = []
    for (ck, r), pr in sorted(sel.items()):
        f = pr["U1"]["file"]
        d = np.load(f)
        task = json.loads(str(d["meta|task"]))
        assert task["cell_key"] == ck and task["r"] == r
        site, rad = task["site"], int(task["radius"])
        pk = f"{site}_{rad}"
        patch = G[f"patchfs_meg_{pk}"]
        truth = G[f"truth_meg_MNE_{pk}"].astype(bool)
        for m in ("U1", "M2"):
            key = f"MNE|{m}|20"
            g = d[f"g|{key}"].astype(np.float64)
            t = th[key]
            sig = g > t
            peak = int(np.argmax(g))
            inside = peak in set(patch.tolist())
            pg = 0.0 if inside else float(G[f"dist_geo_meg_{pk}"][peak])
            pe = 0.0 if inside else float(G[f"dist_eu_meg_{pk}"][peak])
            cl = own_clusters(sig, nbr)
            nt = sum(bool(truth[c[np.argmax(g[c])]]) for c in cl)
            nf = len(cl) - nt
            out = "none" if not cl else ("only_true" if nf == 0 else ("true_plus_false" if nt else "only_false"))
            rec = pr[m]
            mine = {"gmax": float(g.max()), "detected": bool(sig.any()), "n_suprathreshold": int(sig.sum()), "peak": peak,
                    "ple_geo": pg, "ple_eu": pe, "outcome": out, "n_true": nt, "n_false": nf, "threshold": t}
            for k, v in mine.items():
                w = rec[k]
                if (isinstance(v, float) and abs(v - w) > 1e-6 * max(1, abs(v))) or (not isinstance(v, float) and v != w):
                    mism.append([ck, r, m, k, w, v])
            n += 1
            patch_hemi = set(hemi[patch].tolist())
            is_contra = hemi[peak] not in patch_hemi
            if is_contra != (pg >= SENT):
                contra_check.append([ck, r, m, int(hemi[peak]), sorted(patch_hemi), pg])
    # truth rule: truth == (psfmean >= 0.5 max) u patch, every kernel x patch x modality
    tr_bad = []
    for k in G.files:
        if k.startswith("truth_"):
            rest = k[len("truth_"):]
            mod, rest2 = rest.split("_", 1)
            parts = rest2.split("_")
            pk = "_".join(parts[-2:])
            psf = G[f"psfmean_{rest}"]
            own = psf >= 0.5 * psf.max()
            own[G[f"patchfs_{mod}_{pk}"]] = True
            if not np.array_equal(own, G[k].astype(bool)):
                tr_bad.append([k, int((own != G[k].astype(bool)).sum())])
    # geodesic sanity: own Dijkstra along fsaverage ico4 edges (upper bound of the surface geodesic) vs dist_geo
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import dijkstra
    xyz = F["xyz"].astype(float)
    rows = np.repeat(np.arange(len(nbr)), [len(x) for x in nbr])
    cols = np.concatenate(nbr)
    w = np.linalg.norm(xyz[rows] - xyz[cols], axis=1)
    A = csr_matrix((w, (rows, cols)), shape=(len(nbr), len(nbr)))
    geo = {}
    for pk in ("HG_5", "HG_15", "STG_5", "STG_15", "IFG_5", "IFG_15"):
        patch = G[f"patchfs_meg_{pk}"]
        D = dijkstra(A, directed=False, indices=patch, min_only=True)
        ref = G[f"dist_geo_meg_{pk}"].astype(float)
        ok = np.isfinite(D) & (ref < SENT) & (ref > 0)
        ratio = D[ok] / ref[ok]
        same_inf = bool(np.all((ref >= SENT) == ~np.isfinite(D)))
        geo[pk] = {"n": int(ok.sum()), "ratio_median": float(np.median(ratio)), "ratio_p5": float(np.percentile(ratio, 5)),
                   "ratio_p95": float(np.percentile(ratio, 95)), "sentinel_iff_other_hemisphere": same_inf,
                   "ref_zero_iff_patch": bool(np.array_equal(np.flatnonzero(ref == 0), np.sort(patch)))}
    res = {"n_records_checked": n, "n_field_mismatches": len(mism), "mismatches": mism[:50],
           "contralateral_flag_vs_hemisphere_mismatches": contra_check, "truth_rule_mismatches": tr_bad, "geodesic_check": geo}
    save("part_npz.json", res)
    print(json.dumps(res, indent=1, default=str))


# ============================================================================= PART nulls: thresholds + realised FWER
def part_nulls():
    res = {}
    for mod in ("meg", "eeg"):
        files = sorted(glob.glob(str(NULL / mod / "n*.npz")))
        idx = [int(Path(f).name[1:5]) for f in files]
        mx, sens, sf, seeds, keysets = {}, {}, {}, [], {}
        for i, f in zip(idx, files):
            d = np.load(f)
            ks = tuple(sorted(k for k in d.files if k.startswith("max|")))
            keysets.setdefault(ks, []).append(i)
            for k in ks:
                mx.setdefault(k[4:], {})[i] = float(d[k][0])
            for k in ("sensor|U1ch_max", "sensor|CN_true_group"):
                if k in d.files:
                    sens.setdefault(k, {})[i] = float(d[k][0])
            for k in d.files:
                if k.startswith("sf|"):
                    sf.setdefault(k[3:], {})[i] = bool(d[k].any())
            seeds += [tuple(np.ravel(s).tolist()) for s in d["meta|seeds"]]
        res[f"{mod}_keysets"] = {str(len(k)) + " keys": [min(v), max(v), len(v)] for k, v in keysets.items()}
        res[f"{mod}_seeds"] = {"n": len(seeds), "n_unique": len(set(seeds))}
        W = json.loads((RES / f"thresholds_{mod}.json").read_text())
        cal1, val1 = range(0, 500), range(500, 1000)
        out = {}
        maxdiff = 0.0
        for key, v in sorted(mx.items()):
            c = [v[i] for i in cal1 if i in v]
            va = [v[i] for i in val1 if i in v]
            if len(c) != 500 or len(va) != 500:
                out[key] = {"incomplete": [len(c), len(va)]}
                continue
            t = q7(c, 0.95)
            x = int(np.sum(np.array(va) > t))
            out[key] = {"thr": t, "n_exceed": x, "fwer": x / 500, "ci95": cp(x, 500)}
            wt = W["thresholds"].get(key)
            wr = W["fwer_validation"].get(key, {})
            if wr.get("round", 1) == 1 and wt is not None:
                maxdiff = max(maxdiff, abs(wt - t))
                out[key]["WB_match"] = (abs(wt - t) < 1e-12 and wr.get("n_exceed") == x)
        res[f"{mod}_round1"] = out
        res[f"{mod}_round1_max_abs_thr_diff_vs_WB"] = maxdiff
        res[f"{mod}_round1_all_match_WB"] = all(o.get("WB_match", True) for o in out.values())
        lo = [k for k, o in out.items() if "fwer" in o and not (o["ci95"][0] <= 0.05 <= o["ci95"][1])]
        res[f"{mod}_keys_CI_excludes_5pct"] = {k: out[k]["n_exceed"] for k in lo}
        res[f"{mod}_n_keys"] = len(out)
        allf = np.array([o["fwer"] for o in out.values() if "fwer" in o])
        res[f"{mod}_fwer_all_keys_summary"] = {"mean": float(allf.mean()), "min": float(allf.min()), "max": float(allf.max())}
        # primary methods at 20 mm, MNE and dSPM
        res[f"{mod}_primary_table"] = {k: [out[k]["n_exceed"], out[k]["fwer"]] for k in
                                       [f"{kn}|{m}|20" for kn in ("MNE", "dSPM") for m in ("U1", "U2", "U3", "M1", "M2", "M2e", "M2d", "F")] if k in out}
        # sign-flip FWER (validation nulls)
        res[f"{mod}_signflip_fwer"] = {k: [int(sum(v[i] for i in val1 if i in v)), sum(1 for i in val1 if i in v)] for k, v in sf.items()}
        # sensor thresholds
        so = {}
        for k, v in sens.items():
            t = q7([v[i] for i in cal1], 0.95)
            x = int(np.sum(np.array([v[i] for i in val1]) > t))
            S = json.loads((RES / f"sensor_detection_{mod}.json").read_text())
            so[k] = {"thr": t, "n_exceed": x, "WB_thr": S["thresholds"].get(k), "WB_n_exceed": S["validation"][k]["n_exceed"]}
        res[f"{mod}_sensor"] = so
        # round 2 (MEG U1)
        if mod == "meg":
            u = mx["MNE|U1|20"]
            blocks = {f"n{a:04d}-{a + 499:04d}": np.array([u[i] for i in range(a, a + 500)]) for a in (0, 500, 1000, 1500)}
            cal2 = np.concatenate([blocks["n0000-0499"], blocks["n1000-1499"]])
            t2 = q7(cal2, 0.95)
            x2 = int(np.sum(blocks["n1500-1999"] > t2))
            x2b = int(np.sum(blocks["n0500-0999"] > t2))
            from scipy.stats import ks_2samp, kruskal
            res["meg_round2_U1"] = {"thr2_own": t2, "thr2_WB": W["thresholds"]["MNE|U1|20"], "n_exceed_n1500_1999": x2,
                                    "WB_n_exceed": W["fwer_validation"]["MNE|U1|20"]["n_exceed"],
                                    "final_thr_exceed_on_n0500_0999": x2b,
                                    "final_thr_fwer_all_1000_noncalibration_nulls": [x2 + x2b, (x2 + x2b) / 1000, cp(x2 + x2b, 1000)],
                                    "block_q95": {k: q7(v, 0.95) for k, v in blocks.items()},
                                    "block_median": {k: float(np.median(v)) for k, v in blocks.items()},
                                    "block_exceed_final_thr": {k: int(np.sum(v > t2)) for k, v in blocks.items()},
                                    "kruskal_4_blocks_p": float(kruskal(*blocks.values()).pvalue),
                                    "ks_0_vs_500_p": float(ks_2samp(blocks["n0000-0499"], blocks["n0500-0999"]).pvalue),
                                    "q95_all_2000": q7(np.concatenate(list(blocks.values())), 0.95),
                                    "exceed_q95all_by_block": None}
            qa = res["meg_round2_U1"]["q95_all_2000"]
            res["meg_round2_U1"]["exceed_q95all_by_block"] = {k: int(np.sum(v > qa)) for k, v in blocks.items()}
            # are the round-1-file maxima for U1 identical in full vs restricted nulls? (not testable: different indices)
            # dSPM|U1|20 == MNE|U1|20 maxima in round-1 nulls?
            du = mx.get("dSPM|U1|20", {})
            res["meg_dSPM_U1_equals_MNE_U1_in_round1"] = bool(all(abs(du[i] - u[i]) < 1e-12 for i in range(1000)))
            res["meg_dSPM_U1_threshold_used"] = W["thresholds"].get("dSPM|U1|20")
            res["meg_dSPM_U1_final_fwer_n0500_0999"] = int(np.sum(np.array([du[i] for i in range(500, 1000)]) > W["thresholds"]["dSPM|U1|20"]))
    save("part_nulls.json", res)
    print(json.dumps(res, indent=1, default=str)[:15000])


# ============================================================================= PART spot
def part_spot():
    res = {}
    rng = np.random.default_rng(6122026)
    for mod in ("meg", "eeg"):
        recs = read_jsonl(mod)
        cells = {}
        for r in recs:
            cells.setdefault((r["cell_key"], r["key"], r["inference"]), []).append(r)
        CS = json.loads((RES / f"cell_summary_{mod}.json").read_text())["cells"]
        sig_keys = sorted(k for k in cells if cells[k][0]["kind"] == "signal")
        pick = [sig_keys[i] for i in rng.choice(len(sig_keys), 4, replace=False)]
        pick.append((f"{mod}_mixed_HG_15_E2", "MNE|U1|20", "maxstat"))
        pick.append((f"{mod}_mixed_STG_15_E2", "MNE|M2|20", "maxstat"))
        cs_out = {}
        for ck, key, inf in pick:
            rs = cells[(ck, key, inf)]
            det = [r for r in rs if r["detected"]]
            ipsi = [r["ple_geo"] for r in det if r["ple_geo"] < SENT]
            fc = sum(r["outcome"] in ("true_plus_false", "only_false") for r in rs)
            mine = {"n_realisations": len(rs), "n_detected": len(det), "detection_rate": len(det) / len(rs),
                    "n_false_containing": fc, "rate_only_true": sum(r["outcome"] == "only_true" for r in rs) / len(rs),
                    "n_contralateral_peak": len(det) - len(ipsi),
                    "ple_geo_median_detected_ipsilateral": float(np.median(ipsi)) if ipsi else None,
                    "ple_eu_median_detected": float(np.median([r["ple_eu"] for r in det])) if det else None,
                    "sd_median_detected": float(np.median([r["sd"] for r in det if r["sd"] is not None and np.isfinite(r["sd"])])) if det else None}
            w = CS[f"{ck}|{key}|{inf}"]
            cs_out[f"{ck}|{key}|{inf}"] = {k: [w.get(k), v, (w.get(k) == v) or (v is not None and w.get(k) is not None and abs(w[k] - v) < 1e-9)] for k, v in mine.items()}
        res[f"{mod}_cell_summary"] = cs_out
        # two-source cell summary
        ts_ = {k: v for k, v in CS.items() if "twosource" in k and "|MNE|" in k and "maxstat" in k}
        res[f"{mod}_twosource_cell_summary_sample"] = {k: {x: v.get(x) for x in ("weak_detection_evaluable", "n_weak_exclusive_vertices",
                                                         "n_weak_detected_exclusive", "n_strong_detected_exclusive", "n_any_false_cluster",
                                                         "n_realisations")} for k, v in sorted(ts_.items()) if "|M2|20|" in k or "|U1|20|" in k}
        # own two-source recount for M2 and U1
        for meth in ("U1", "M2"):
            rs = cells[(f"{mod}_twosource", f"MNE|{meth}|20", "maxstat")]
            res[f"{mod}_twosource_{meth}_own"] = {"n_strong_detected_exclusive": sum(r["excl_category"] in ("both", "strong_only") for r in rs),
                                                  "n_weak_detected_exclusive": sum(r["excl_category"] in ("both", "weak_only") for r in rs),
                                                  "n_any_false_cluster": sum(r["excl_false_cluster"] for r in rs)}
        # contrasts
        C = json.loads((RES / f"contrasts_{mod}.json").read_text())["contrasts"]
        byf = {}
        for r in recs:
            if r["kind"] == "signal" and int(r["sl_radius"]) == 20:
                byf.setdefault((r["cell_key"], r["kernel"], r["inference"]), {}).setdefault(r["method"], {})[r["file"]] = r
        cpk = [(f"{mod}_mixed_HG_15_E2", "MNE", "maxstat", "M1", "U1"), (f"{mod}_mixed_STG_15_E2", "MNE", "maxstat", "M2d", "M2"),
               (f"{mod}_mixed_IFG_15_E2", "MNE", "maxstat", "M2e", "U1"), (f"{mod}_uniform_HG_15_E3", "dSPM", "maxstat", "M1", "U1")]
        co = {}
        for ck, kn, inf, A, B in cpk:
            a, b = byf[(ck, kn, inf)][A], byf[(ck, kn, inf)][B]
            fl = sorted(set(a) & set(b))
            both = [(a[f], b[f]) for f in fl if a[f]["detected"] and b[f]["detected"]]
            ipsi = [(x, y) for x, y in both if x["ple_geo"] < SENT and y["ple_geo"] < SENT]
            fcv = [float(a[f]["outcome"] in ("true_plus_false", "only_false")) - float(b[f]["outcome"] in ("true_plus_false", "only_false")) for f in fl]
            mine = {"n_pairs": len(fl), "n_detected_A": sum(a[f]["detected"] for f in fl), "n_detected_B": sum(b[f]["detected"] for f in fl),
                    "n_both_detected": len(both), "n_both_detected_censored_contralateral": len(both) - len(ipsi),
                    "ple_geo_diff_median": float(np.median([x["ple_geo"] - y["ple_geo"] for x, y in ipsi])) if ipsi else None,
                    "ple_eu_diff_median": float(np.median([x["ple_eu"] - y["ple_eu"] for x, y in both])) if both else None,
                    "fc_diff_mean": float(np.mean(fcv))}
            w = C[f"{ck}|{kn}|{inf}|{A}-{B}"]
            wv = {"n_pairs": w["n_pairs"], "n_detected_A": w["n_detected_A"], "n_detected_B": w["n_detected_B"],
                  "n_both_detected": w["n_both_detected"], "n_both_detected_censored_contralateral": w["n_both_detected_censored_contralateral"],
                  "ple_geo_diff_median": w["ple_geo_diff_both_detected_ipsilateral"]["median"],
                  "ple_eu_diff_median": w["ple_eu_diff_both_detected"]["median"], "fc_diff_mean": w["false_containing_rate_diff"]["mean"]}
            co[f"{ck}|{kn}|{inf}|{A}-{B}"] = {k: [wv[k], v, wv[k] == v or (v is not None and wv[k] is not None and abs(wv[k] - v) < 1e-9)] for k, v in mine.items()}
        res[f"{mod}_contrasts"] = co
        # C4: maxstat contrasts present for every signal cell x {MNE, dSPM}
        sig_cells = sorted({r["cell_key"] for r in recs if r["kind"] == "signal"})
        need = [("M1", "U1"), ("M2", "U1"), ("M2", "U3"), ("M2e", "U1"), ("M2d", "U1"), ("M2e", "M2"), ("M2d", "M2")]
        miss, excl = [], []
        for ck in sig_cells:
            for kn in ("MNE", "dSPM"):
                for A, B in need:
                    k = f"{ck}|{kn}|maxstat|{A}-{B}"
                    if k not in C:
                        miss.append(k)
                    elif "excluded_fwer_not_controlled" in C[k]:
                        excl.append(k)
        res[f"{mod}_C4_contrasts"] = {"n_signal_cells": len(sig_cells), "n_missing": len(miss), "missing_first": miss[:5], "n_excluded": len(excl),
                                      "n_contrasts_total": len(C)}
        # q2: own per-setting metrics and own Pareto front, one site x family
        Q = json.loads((RES / f"q2_pareto_{mod}.json").read_text())["fronts"]
        qo = {}
        for site, fam, meths in (("HG", "crossnobis", ("M2", "M2e", "M2d")), ("STG", "M1", ("M1",))):
            st = {}
            for r in recs:
                if (r["inference"] == "maxstat" and r["kind"] == "signal" and r["code"] == "mixed" and r["level"] == "E2" and r["site"] == site
                        and float(r["radius"]) == 15.0 and r["kernel"] in ("MNE", "MNE_iso", "MNE_emp") and r["method"] in meths):
                    st.setdefault((r["kernel"], r["sl_radius"], r["method"]), []).append(r)
            keys = sorted(st)
            fid = np.array([np.mean([r.get("fidelity_model", np.nan) for r in st[k]]) for k in keys])
            sd = np.array([np.median([r["sd"] for r in st[k] if r["detected"]]) if any(r["detected"] for r in st[k]) else np.nan for k in keys])
            ple = [np.median([r["ple_geo"] for r in st[k] if r["detected"] and r["ple_geo"] < SENT]) if any(r["detected"] and r["ple_geo"] < SENT for r in st[k]) else None for k in keys]
            front = [i for i in range(len(keys)) if np.isfinite(fid[i]) and np.isfinite(sd[i]) and not any(
                np.isfinite(fid[j]) and np.isfinite(sd[j]) and fid[j] >= fid[i] and sd[j] <= sd[i] and (fid[j] > fid[i] or sd[j] < sd[i]) for j in range(len(keys)) if j != i)]
            rows = Q[f"{site}|{fam}"]["settings"]
            wfront = [i for i, rw in enumerate(rows) if rw["on_front"]]
            agree = all(abs(rows[i]["fidelity_model_mean"] - fid[i]) < 1e-12 and ((np.isnan(sd[i]) and np.isnan(rows[i]["sd_median_detected"])) or abs(rows[i]["sd_median_detected"] - sd[i]) < 1e-9)
                        and (rows[i]["kernel"], rows[i]["radius_mm"], rows[i]["method"]) == keys[i] for i in range(len(keys)))
            fp = front[0] if front else None
            qo[f"{site}|{fam}"] = {"n_settings": len(keys), "own_front": front, "WB_front": wfront, "all_setting_metrics_agree": agree,
                                   "example_front_point": None if fp is None else {"setting": keys[fp], "own": [float(fid[fp]), float(sd[fp]), ple[fp]],
                                                                                   "WB": [rows[fp]["fidelity_model_mean"], rows[fp]["sd_median_detected"], rows[fp]["ple_geo_median_detected_ipsilateral"]]},
                                   "n_realisations": [len(st[keys[0]]), Q[f"{site}|{fam}"]["n_realisations"]]}
        res[f"{mod}_q2"] = qo
        # two-source overlap regions: own exclusive labels
        G = np.load(CACHE / "group.npz")
        T = json.loads((RES / f"twosource_overlap_{mod}.json").read_text())
        to = {}
        for kn in ("MNE", "dSPM"):
            Ts, Tw = G[f"truth_{mod}_{kn}_HG_15"].astype(bool), G[f"truth_{mod}_{kn}_STG_15"].astype(bool)
            qs = G[f"psfmean_{mod}_{kn}_HG_15"].astype(float); qs = qs / qs.max()
            qw = G[f"psfmean_{mod}_{kn}_STG_15"].astype(float); qw = qw / qw.max()
            U = Ts | Tw
            lab = np.zeros(Ts.size, int)
            lab[U & (qs > qw)] = 1
            lab[U & (qw > qs)] = 2
            amb = (Ts & Tw & (np.maximum(qs, qw) <= 1.25 * np.minimum(qs, qw))) | (U & (qs == qw))
            lab[amb] = 3
            mine = {"n_T_strong": int(Ts.sum()), "n_T_weak": int(Tw.sum()), "n_overlap": int((Ts & Tw).sum()),
                    "n_strong_exclusive": int((lab == 1).sum()), "n_weak_exclusive": int((lab == 2).sum()), "n_ambiguous": int((lab == 3).sum()),
                    "weak_detection_evaluable": bool((lab == 2).any())}
            w = T["regions_per_kernel"][kn]
            to[kn] = {k: [w[k], v] for k, v in mine.items()}
        res[f"{mod}_twosource_overlap"] = to
        # sensor detection: own per-cell count for 2 cells
        S = json.loads((RES / f"sensor_detection_{mod}.json").read_text())
        so = {}
        for ck in (f"{mod}_mixed_HG_15_E2", f"{mod}_uniform_IFG_5_E1"):
            for k in ("sensor|U1ch_max", "sensor|CN_true_group"):
                nd = 0
                for r_ in range(25):
                    d = np.load(RUNS / mod / ck / f"r{r_:03d}.npz")
                    nd += int(float(d[k][0]) > S["thresholds"][k])
                so[f"{ck}|{k}"] = [S["cells"][f"{ck}|{k}"]["n_detected"], nd, S["cells"][f"{ck}|{k}"]["n"]]
        res[f"{mod}_sensor_cells"] = so
    save("part_spot.json", res)
    print(json.dumps(res, indent=1, default=str)[:20000])


# ============================================================================= PART consist
def part_consist():
    res = {}
    for mod in ("meg", "eeg"):
        recs = read_jsonl(mod)
        cnt = {}
        for r in recs:
            cnt.setdefault(r["cell_key"], set()).add(r["file"])
        res[f"{mod}_n_cells"] = len(cnt)
        res[f"{mod}_files_per_cell"] = sorted({len(v) for v in cnt.values()})
        res[f"{mod}_n_records"] = len(recs)
        keys_per = {}
        for r in recs:
            keys_per.setdefault(r["cell_key"], set()).add((r["key"], r["inference"]))
        res[f"{mod}_records_per_realisation_range"] = [min(len(v) for v in keys_per.values()), max(len(v) for v in keys_per.values())]
        subs = set()
        for f in sorted(glob.glob(str(RUNS / mod / "*" / "r000.npz")))[:5]:
            subs.add(tuple(np.load(f)["meta|subjects"].tolist()))
        res[f"{mod}_subjects"] = [list(s) for s in subs]
        # M2 / M2e / M2d on the same data: same file, maps differ, positively related
        f = RUNS / mod / f"{mod}_mixed_HG_15_E2" / "r000.npz"
        d = np.load(f)
        m2, m2e, m2d = (d[f"g|MNE|{m}|20"].astype(float) for m in ("M2", "M2e", "M2d"))
        res[f"{mod}_M2_variants_same_file"] = {"corr_M2_M2e": float(np.corrcoef(m2, m2e)[0, 1]), "corr_M2_M2d": float(np.corrcoef(m2, m2d)[0, 1]),
                                               "identical_M2_M2e": bool(np.array_equal(m2, m2e)), "identical_M2_M2d": bool(np.array_equal(m2, m2d))}
        byfile = {}
        for r in recs:
            if r["kernel"] == "MNE" and int(r["sl_radius"]) == 20 and r["inference"] == "maxstat" and r["method"] in ("M2", "M2e", "M2d"):
                byfile.setdefault(r["file"], set()).add(r["method"])
        res[f"{mod}_files_with_all_three_M2_variants"] = [sum(len(v) == 3 for v in byfile.values()), len(byfile)]
        # NaN scan of result JSONs
    nan = {}
    for f in sorted(RES.glob("*.json")):
        txt = f.read_text()
        n_nan = len(re.findall(r"\bNaN\b", txt))
        n_inf = len(re.findall(r"-?Infinity", txt))
        n_null = len(re.findall(r"\bnull\b", txt))
        if n_nan or n_inf:
            nan[f.name] = {"NaN": n_nan, "Inf": n_inf, "null": n_null}
    res["nan_scan"] = nan
    # where NaNs sit in the biggest tables
    for name in ("cell_summary_meg.json", "cell_summary_eeg.json", "contrasts_meg.json", "q2_pareto_meg.json", "q2_pareto_eeg.json"):
        j = json.loads((RES / name).read_text())
        paths = {}

        def walk(o, p):
            if isinstance(o, dict):
                for k, v in o.items():
                    walk(v, p + (k if not re.match(r".*\|.*", k) else "<entry>",))
            elif isinstance(o, list):
                for v in o:
                    walk(v, p + ("[]",))
            elif isinstance(o, float) and not np.isfinite(o):
                key = "/".join(p[-3:])
                paths[key] = paths.get(key, 0) + 1
        walk(j, ())
        res[f"nan_fields_{name}"] = paths
    save("part_consist.json", res)
    print(json.dumps(res, indent=1, default=str)[:8000])


if __name__ == "__main__":
    t0 = time.time()
    for p in sys.argv[1:]:
        globals()[f"part_{p}"]()
        print(f"## part {p} done at {time.time() - t0:.1f}s", flush=True)
