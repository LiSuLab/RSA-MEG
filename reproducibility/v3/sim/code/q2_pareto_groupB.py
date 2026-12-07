"""Spec 3.8 Q2 trade-off with the Group B outputs (REVIEW_SIM_G1 FIX-B9, FIX-B6), W-B. NEW file (launch condition L1).

Selection, settings, the Pareto rule and the bootstrap of the reviewed q2_pareto.py are reused unchanged: the same
records, the same generator ([seed_master, 38]) and the same resampling calls in the same order, so the point front
and bootstrap_front_frequency are identical to the reviewed script. Added (FIX-B9):
  - per setting, 95 % percentile CIs of fidelity, SD and geodesic PLE over the same n_boot_front resamples;
  - the first n_stored_bootstrap_fronts bootstrap fronts (settings on the front with their fidelity and SD), for Fig 4a;
  - main effects per factor (covariance; searchlight radius; for the crossnobis family also noise normalisation,
    DV-B10): per level, the mean over the settings with that level (= marginal mean over the other factors) of the
    per-setting fidelity, SD and PLE, with 95 % percentile CIs from the same resamples (Fig 4b).
FIX-B6: geodesic PLE per setting is the median over detected realisations whose peak is ipsilateral (the 10,000 mm
contralateral sentinel is censored and counted). The front uses fidelity and SD only, so this does not change it.
  q2_pareto_groupB.py --modality meg [--test --test-tag T]  -> results/q2_pareto_<mod>.json (test: ..._TEST.json)
"""
import sys
import json
import warnings
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from simlib.common import CFG, RESULTS, utcnow, write_json, provenance, log, md5_file
import q2_pareto as qp                          # reviewed (read-only use)

import numpy as np

Q = CFG["q2"]
COV_OF, NORM_OF, FAMILY = qp.COV_OF, qp.NORM_OF, qp.FAMILY
SENT = float(CFG["outcomes"]["ple_cross_hemisphere_geodesic_mm"])


def load(src, test):
    data = {}
    with open(src) as fh:
        for line in fh:
            r = json.loads(line)
            if r["inference"] != "maxstat" or r["kernel"] not in COV_OF or r["method"] not in FAMILY or "ple_geo" not in r:
                continue
            if not test and not (r["kind"] == "signal" and r["code"] == Q["code"] and r["level"] == Q["level"]
                                 and r["site"] in Q["sites"] and float(r["radius"]) == Q["radius_mm"]):
                continue
            data.setdefault((r["site"], FAMILY[r["method"]]), {}).setdefault((r["kernel"], r["sl_radius"], r["method"]), {})[r["file"]] = r
    return data


def arrays(settings, keys, files):
    """Per setting x realisation arrays (same values the reviewed metrics() reads)."""
    K, F = len(keys), len(files)
    A = {n: np.full((K, F), np.nan) for n in ("fid", "fidnf", "sd", "ple")}
    A["det"] = np.zeros((K, F), bool)
    A["contra"] = np.zeros((K, F), bool)
    for i, k in enumerate(keys):
        for j, f in enumerate(files):
            r = settings[k][f]
            A["fid"][i, j] = r.get("fidelity_model", np.nan)
            A["fidnf"][i, j] = r.get("fidelity_noisefree", np.nan)
            A["det"][i, j] = r["detected"]
            A["sd"][i, j] = np.nan if r["sd"] is None else r["sd"]
            A["ple"][i, j] = r["ple_geo"]
            A["contra"][i, j] = r["ple_geo"] >= SENT
    return A


def metrics(A, idx):
    """fidelity = mean over realisations (NaN propagates, as reviewed); SD = median over detected (as reviewed);
    PLE = median over detected ipsilateral (FIX-B6)."""
    K = A["fid"].shape[0]
    fid = np.array([np.mean(A["fid"][i, idx]) for i in range(K)])   # 1-D means: bit-identical to the reviewed np.mean(list)
    sd, ple = np.full(K, np.nan), np.full(K, np.nan)
    for i in range(K):
        d = A["det"][i, idx]
        if d.any():
            sd[i] = np.median(A["sd"][i, idx][d])
            ok = d & ~A["contra"][i, idx]
            if ok.any():
                ple[i] = np.median(A["ple"][i, idx][ok])
    return fid, sd, ple


def pct(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))] if x.size >= 2 else [None, None]


def level_means(M, levels):
    """M: (..., K) per-setting metric; levels: K level labels -> {level: mean over that level's settings, NaN ignored}."""
    M = np.asarray(M, float)
    out = {}
    for lv in sorted(set(levels), key=str):
        sel = np.array([x == lv for x in levels])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)          # all-NaN level -> NaN
            out[lv] = np.nanmean(M[..., sel], axis=-1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modality", default="meg")
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--test-tag", default="default")
    a = ap.parse_args()
    t0 = utcnow()
    base = (RESULTS / "g1_test" / a.test_tag) if a.test else RESULTS
    src = base / f"outcomes_{a.modality}.jsonl"
    data = load(src, a.test)
    rng = np.random.default_rng([CFG["seed_master"], 38])            # reviewed generator and call order
    nb, nstore = int(Q["n_boot_front"]), int(Q["n_stored_bootstrap_fronts"])
    out = {"modality": a.modality, "test_mode": a.test, "fronts": {}, "n_boot_front": nb,
           "n_stored_bootstrap_fronts": nstore, "main_effects_definition": Q["main_effects"],
           "ple_definition": "median geodesic PLE over detected realisations with an ipsilateral peak (contralateral sentinel censored, FIX-B6)"}
    for (site, meth), settings in sorted(data.items()):
        keys = sorted(settings)
        files = sorted(set.intersection(*[set(settings[k]) for k in keys]))
        if not files:
            continue
        A = arrays(settings, keys, files)
        allidx = np.arange(len(files))
        fid, sd, ple = metrics(A, allidx)
        front = qp.pareto(fid, sd)
        cnt = np.zeros(len(keys))
        Bf, Bs, Bp = np.full((nb, len(keys)), np.nan), np.full((nb, len(keys)), np.nan), np.full((nb, len(keys)), np.nan)
        stored = []
        for b in range(nb):
            ib = rng.choice(allidx, len(files), replace=True)         # same draws as rng.choice(files, ...) (reviewed)
            f_, s_, p_ = metrics(A, ib)
            fr = qp.pareto(f_, s_)
            for i in fr:
                cnt[i] += 1
            Bf[b], Bs[b], Bp[b] = f_, s_, p_
            if b < nstore:
                stored.append({"b": b, "front": [int(i) for i in fr], "fidelity": [float(f_[i]) for i in fr],
                               "sd": [float(s_[i]) for i in fr]})
        rows = []
        for i, k in enumerate(keys):
            rows.append({"index": i, "covariance": COV_OF[k[0]], "kernel": k[0], "radius_mm": k[1], "method": k[2],
                         "normalisation": NORM_OF.get(k[2], "correlation (M1)"),
                         "fidelity_model_mean": float(fid[i]), "fidelity_model_ci95": pct(Bf[:, i]),
                         "fidelity_noisefree_mean": float(np.mean(A["fidnf"][i])),
                         "sd_median_detected": float(sd[i]), "sd_ci95": pct(Bs[:, i]),
                         "ple_geo_median_detected_ipsilateral": float(ple[i]), "ple_geo_ci95": pct(Bp[:, i]),
                         "n_detected": int(A["det"][i].sum()), "n_contralateral_detected": int((A["det"][i] & A["contra"][i]).sum()),
                         "n": len(files), "on_front": i in front, "bootstrap_front_frequency": float(cnt[i] / nb)})
        factors = {"covariance": [COV_OF[k[0]] for k in keys], "radius_mm": [float(k[1]) for k in keys]}
        if meth == "crossnobis":
            factors["normalisation"] = [NORM_OF[k[2]] for k in keys]
        me = {}
        for fac, lv in factors.items():
            pt = {m: level_means(v, lv) for m, v in (("fidelity_model", fid), ("sd", sd), ("ple_geo", ple))}
            bt = {m: level_means(v, lv) for m, v in (("fidelity_model", Bf), ("sd", Bs), ("ple_geo", Bp))}
            me[fac] = {str(L): {"n_settings": int(sum(x == L for x in lv)),
                                **{m: {"mean": (None if not np.isfinite(pt[m][L]) else float(pt[m][L])), "ci95": pct(bt[m][L])}
                                   for m in pt}} for L in pt["fidelity_model"]}
        out["fronts"][f"{site}|{meth}"] = {"n_realisations": len(files), "settings": rows, "main_effects": me,
                                           "stored_bootstrap_fronts": stored}
    out["note"] = "No single optimal setting is declared (spec 3.8)."
    man = base / f"manifest_runs_{a.modality}.json"
    out["provenance"] = provenance(__file__, inputs=[src], start=t0,
                                   extra={"q2_pareto_py_md5": md5_file(Path(qp.__file__)),
                                          "manifests_md5": {man.name: md5_file(man) if man.exists() else None}})
    write_json(base / f"q2_pareto_{a.modality}{'_TEST' if a.test else ''}.json", out)
    log(f"q2 pareto(B) {a.modality}: {list(out['fronts'])}")


if __name__ == "__main__":
    main()
