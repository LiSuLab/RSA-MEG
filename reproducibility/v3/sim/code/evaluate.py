"""Spec 3.4-3.5 evaluation: null-calibrated max-statistic thresholds + FWER validation, per-realisation outcomes
(four-way cluster outcome, PLE geodesic/Euclidean, SD), sign-flip outcomes, per-cell summaries.

  evaluate.py thresholds --modality meg        -> results/thresholds_<mod>.json   (calibration n0000-0499, validation n0500-0999)
  evaluate.py outcomes   --modality meg        -> results/outcomes_<mod>.jsonl    (one line per realisation x map x inference)
  evaluate.py summary    --modality meg        -> results/cell_summary_<mod>.json
  --test: G1 test mode on pilot/timing data (thresholds from sim/pilot/null; outputs under results/g1_test/)
"""
import re
import sys
import json
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from simlib.common import CFG, CACHE, RESULTS, NULLDIR, RUNS, PILOT, utcnow, write_json, provenance, log, rng_for
from simlib import stats as st

import numpy as np
import scipy.sparse as sp
from scipy.stats import beta as beta_dist

INF = CFG["inference"]
N_BOOT_SUMMARY = 2000


def fsbase():
    d = np.load(CACHE / "fsbase.npz")
    adj = sp.csr_matrix((d["adj_data"], d["adj_indices"], d["adj_indptr"]), shape=tuple(d["adj_shape"]))
    return adj, d["xyz"]


NULL_RE = re.compile(r"^n(\d{4})\.npz$")
RUN_RE = re.compile(r"^r(\d{3})\.npz$")


def _indexed(directory, rx):
    """Files matching the strict realisation pattern (hidden .tmp_ files of interrupted writes never match)."""
    out = {}
    for f in Path(directory).glob("*.npz"):
        m = rx.match(f.name)
        if m:
            out[int(m.group(1))] = f
    return out


def null_files(mod, test, null_dir=None, rnd=1, round2_dir=None):
    """Calibration / validation null files. Round 1: n0000-0499 / n0500-0999. Round 2 (spec 3.4 stop rule, DV-B11a):
    n0000-0499 (full) + n1000-1499 (restricted) / n1500-1999 (restricted). Test mode (G1 dry run only): round 1 = halves
    of the pilot nulls; round 2 = first pilot half + first half of the restricted dry-run nulls in round2_dir /
    second half of those."""
    if test:
        fl = [f for _, f in sorted(_indexed((Path(null_dir) if null_dir else PILOT / "null") / mod, NULL_RE).items())]
        h = len(fl) // 2
        if rnd == 2:
            r2 = [f for _, f in sorted(_indexed(Path(round2_dir) / mod, NULL_RE).items())] if round2_dir else []
            if len(r2) < 2:
                raise SystemExit("test round 2 needs restricted dry-run nulls (--round2-dir)")
            h2 = len(r2) // 2
            return fl[:h] + r2[:h2], r2[h2:]
        return (fl[:h], fl[h:]) if len(fl) >= 2 else (fl, [])
    idx = _indexed(NULLDIR / mod, NULL_RE)
    nc, nv = INF["n_null_calib"], INF["n_null_valid"]
    if rnd == 1:
        want_c, want_v = list(range(nc)), list(range(nc, nc + nv))
    else:
        ne, nv2 = INF["n_null_calib_extra"], INF["n_null_valid_round2"]
        want_c = list(range(nc)) + list(range(nc + nv, nc + nv + ne))
        want_v = list(range(nc + nv + ne, nc + nv + ne + nv2))
    miss = [i for i in want_c + want_v if i not in idx]
    if miss:                                                    # FIX-A4: exact counts required
        raise SystemExit(f"{len(miss)} null files missing for round {rnd} (first: n{miss[0]:04d})")
    return [idx[i] for i in want_c], [idx[i] for i in want_v]


def clopper_pearson(x, n, conf):
    a = 1 - conf
    lo = 0.0 if x == 0 else float(beta_dist.ppf(a / 2, x, n - x + 1))
    hi = 1.0 if x == n else float(beta_dist.ppf(1 - a / 2, x + 1, n - x))
    return lo, hi


def apriori_fail_prob(n_cal, n_val, conf, target, n_sim, seed_key):
    """Probability that a perfectly calibrated key fails the gate: threshold = 95th percentile of n_cal i.i.d. nulls,
    realised FWER on n_val fresh nulls, gate CI at confidence conf must contain the target FWER (continuous maxima ->
    uniform)."""
    rng, _ = rng_for(seed_key)
    fails = 0
    for _ in range(n_sim):
        t = np.quantile(rng.random(n_cal), INF["threshold_quantile"])
        x = int(np.sum(rng.random(n_val) > t))
        lo, hi = clopper_pearson(x, n_val, conf)
        fails += not (lo <= target <= hi)
    return fails / n_sim


def thresholds(mod, test=False, outdir=RESULTS, null_dir=None, rnd=1, round2_dir=None):
    if rnd == 2:
        return thresholds_round2(mod, test, outdir, null_dir, round2_dir)
    t0 = utcnow()
    cal, val = null_files(mod, test, null_dir, 1)
    if not cal:
        raise SystemExit("no null files")
    keys = [k for k in np.load(cal[0]).files if k.startswith("max|")]
    mx_c = {k: [] for k in keys}
    for f in cal:
        d = np.load(f)
        for k in keys:
            mx_c[k].append(float(d[k][0]))
    thr = {k[4:]: float(np.quantile(v, INF["threshold_quantile"])) for k, v in mx_c.items()}
    gate = list(INF["fwer_gate_keys"])
    alpha = INF["fwer_gate_alpha"]                      # family-wise level of the gate itself (Bonferroni over gate keys)
    target = 1.0 - INF["threshold_quantile"]            # nominal FWER the thresholds aim at (5 %)
    conf_gate = 1 - alpha / len(gate)
    out = {"modality": mod, "round": rnd, "n_calibration": len(cal), "n_validation": len(val),
           "calibration_files": [f.name for f in cal], "validation_files": [f.name for f in val],
           "quantile": INF["threshold_quantile"], "quantile_method": "numpy linear interpolation", "thresholds": thr,
           "gate_keys": gate, "gate_rule": INF["fwer_gate_rule"], "gate_confidence": conf_gate, "gate_target_fwer": target,
           "descriptive_ci": INF["fwer_descriptive_ci"], "fwer_validation": {}, "signflip_fwer_validation": {}, "test_mode": test}
    missing_gate = [k for k in gate if k not in thr]
    out["gate_keys_missing"] = missing_gate
    if missing_gate and not test:
        raise SystemExit(f"gate keys missing from the nulls: {missing_gate}")
    if val:
        nv = len(val)
        p1 = apriori_fail_prob(len(cal), nv, conf_gate, target, INF["fwer_apriori_n_sim"], f"fwer_apriori_{len(cal)}_{nv}")
        out["apriori_fail_prob_per_calibrated_key"] = p1
        out["apriori_fail_prob_any_gate_key_if_independent"] = 1 - (1 - p1) ** len(gate)
        mx_v = {k: [] for k in keys}
        sf_any = {}
        for f in val:
            d = np.load(f)
            for k in keys:
                mx_v[k].append(float(d[k][0]))
            for k in d.files:
                if k.startswith("sf|"):
                    sf_any.setdefault(k[3:], []).append(bool(d[k].any()))
        lo_r, hi_r = INF["fwer_valid_range"]
        for k in keys:
            key = k[4:]
            x = int(np.sum(np.array(mx_v[k]) > thr[key]))
            ci = clopper_pearson(x, nv, INF["fwer_descriptive_ci"])
            rec = {"round": 1, "n_exceed": x, "fwer": x / nv, "ci95_clopper_pearson": list(ci),
                   "in_range_3_7": bool(lo_r <= x / nv <= hi_r), "gated": key in gate}
            if key in gate:
                gci = clopper_pearson(x, nv, conf_gate)
                rec["gate_ci"] = list(gci)
                rec["gate_pass"] = bool(gci[0] <= target <= gci[1])
            out["fwer_validation"][key] = rec
        for k, v in sf_any.items():
            x = int(np.sum(v))
            out["signflip_fwer_validation"][k] = {"n_any_significant": x, "fwer": x / nv,
                                                 "ci95_clopper_pearson": list(clopper_pearson(x, nv, INF["fwer_descriptive_ci"]))}
        failed = [k for k in gate if k in out["fwer_validation"] and not out["fwer_validation"][k]["gate_pass"]]
        out["gate_failed"] = failed
        out["gate_pass"] = not failed and not missing_gate
    out["provenance"] = provenance(__file__, inputs=cal[:1] + val[:1], start=t0,
                                   extra={"note": "md5 of the first calibration / validation file; the full list is in calibration_files / validation_files (per-file md5 manifest: FIX-B10)"})
    write_json(outdir / f"thresholds_{mod}.json", out)
    return out


def thresholds_round2(mod, test, outdir, null_dir, round2_dir):
    """Spec 3.4 stop rule, DV-B11a: recalibrate (n0000-0499 + n1000-1499) and re-validate (n1500-1999) only the gate keys
    that failed in round 1; every other key keeps its round-1 threshold and validation record."""
    t0 = utcnow()
    p, p1 = outdir / f"thresholds_{mod}.json", outdir / f"thresholds_{mod}_round1.json"
    r1 = json.loads(p.read_text()) if p.exists() else None
    if r1 is None or r1.get("round", 1) != 1:
        if not p1.exists():
            raise SystemExit("round 2 needs the round-1 thresholds file")
        r1 = json.loads(p1.read_text())
    keys2 = list(r1.get("gate_failed", []))
    if not keys2:
        raise SystemExit("round 2 requested but no gate key failed in round 1")
    write_json(p1, r1)                                          # the round-1 record is kept unchanged
    cal, val = null_files(mod, test, null_dir, 2, round2_dir)

    def maxima(files):
        v = {k: [] for k in keys2}
        for f in files:
            d = np.load(f)
            miss = [k for k in keys2 if f"max|{k}" not in d.files]
            if miss:                                            # FIX-A4: never silently drop a file
                raise SystemExit(f"{f.name}: missing round-2 keys {miss}")
            for k in keys2:
                v[k].append(float(d[f"max|{k}"][0]))
        return v
    mc, mv = maxima(cal), maxima(val)
    target, conf_gate = 1.0 - INF["threshold_quantile"], 1 - INF["fwer_gate_alpha"] / len(INF["fwer_gate_keys"])
    nv = len(val)
    out = json.loads(json.dumps(r1))                            # round-1 content for every other key
    out.update({"round": 2, "round2_keys": keys2, "round2_rule": INF["fwer_stop_rule"],
                "round2_null_content": INF["round2_null_content"], "test_mode": test,
                "n_calibration_round2": len(cal), "n_validation_round2": nv,
                "calibration_files_round2": [f.name for f in cal], "validation_files_round2": [f.name for f in val],
                "thresholds_round1_for_round2_keys": {k: r1["thresholds"][k] for k in keys2},
                "gate_failed_round1": keys2})
    p2 = apriori_fail_prob(len(cal), nv, conf_gate, target, INF["fwer_apriori_n_sim"], f"fwer_apriori_{len(cal)}_{nv}")
    out["apriori_fail_prob_per_calibrated_key_round2"] = p2
    lo_r, hi_r = INF["fwer_valid_range"]
    for k in keys2:
        thr = float(np.quantile(mc[k], INF["threshold_quantile"]))
        out["thresholds"][k] = thr
        x = int(np.sum(np.array(mv[k]) > thr))
        gci = clopper_pearson(x, nv, conf_gate)
        out["fwer_validation"][k] = {"round": 2, "n_exceed": x, "fwer": x / nv,
                                     "ci95_clopper_pearson": list(clopper_pearson(x, nv, INF["fwer_descriptive_ci"])),
                                     "in_range_3_7": bool(lo_r <= x / nv <= hi_r), "gated": True, "gate_ci": list(gci),
                                     "gate_pass": bool(gci[0] <= target <= gci[1])}
    failed = [k for k in keys2 if not out["fwer_validation"][k]["gate_pass"]]
    out["gate_failed"] = failed
    out["fwer_not_controlled"] = failed
    out["gate_pass"] = not failed and not out.get("gate_keys_missing")
    out["note_round2"] = ("spec 3.4 stop rule (DV-B11a): only the round-1 failing gate keys were recalibrated and re-validated; "
                          "keys in fwer_not_controlled are excluded from the matched-FWER comparisons; all other keys keep "
                          "their round-1 thresholds")
    out["provenance"] = provenance(__file__, inputs=cal[:1] + val[:1] + [p1], start=t0,
                                   extra={"note": "md5 of the first calibration / validation file and the round-1 record"})
    write_json(p, out)
    return out


def _truth(G, mod, kn, site, rad):
    return G[f"truth_{mod}_{kn}_{site}_{int(rad)}"].astype(bool)


def evaluate_file(f, thr, G, adj, xyz):
    d = np.load(f)
    task = json.loads(str(d["meta|task"]))
    mod = task["modality"]
    kind = task["kind"]
    if kind == "two_source":
        a = CFG["arms"]["two_source"]
        patches = [(a["strong"]["site"], a["strong"]["radius_mm"]), (a["weak"]["site"], a["weak"]["radius_mm"])]
    else:
        patches = [(task["site"], task["radius"])]
    base = {"file": str(f), "cell_key": task["cell_key"], "modality": mod, "kind": kind, "code": task.get("code"),
            "site": task.get("site"), "radius": task.get("radius"), "level": task.get("level"), "Q": task.get("Q"),
            "r": task["r"], "snr_db_median": float(np.median(d["meta|snr_db"]))}
    recs = []
    for k in d.files:
        if not k.startswith("g|"):
            continue
        key = k[2:]
        kn, meth, rad = key.split("|")
        kn_truth = kn
        g = d[k].astype(np.float64)
        infs = [("maxstat", g > thr[key] if key in thr else None)]
        if f"sf|{key}" in d.files:
            infs.append(("signflip", d[f"sf|{key}"].astype(bool)))
        for inf, sig in infs:
            if sig is None:
                continue
            rec = dict(base, key=key, kernel=kn, method=meth, sl_radius=float(rad), inference=inf,
                       threshold=thr.get(key) if inf == "maxstat" else None, gmax=float(g.max()), detected=bool(sig.any()),
                       n_suprathreshold=int(sig.sum()))
            if len(patches) == 1:
                site, prad = patches[0]
                pk = f"{site}_{int(prad)}"
                truth = _truth(G, mod, kn_truth, site, prad)
                out, nt, nf = st.classify(g, sig, adj, truth)
                pg, pe, peak = st.ple(g, G[f"dist_geo_{mod}_{pk}"], G[f"dist_eu_{mod}_{pk}"], G[f"patchfs_{mod}_{pk}"])
                rec.update(outcome=out, n_true=nt, n_false=nf, ple_geo=pg, ple_eu=pe, peak=peak,
                           peak_in_truth=bool(truth[peak]),
                           sd=st.spatial_dispersion(g, sig, xyz, G[f"centroid_{mod}_{pk}"]))
                for ref in ("model", "noisefree"):
                    fk = f"fid|{kn}|{meth}|{rad}|{site}|{ref}"
                    if fk in d.files:
                        rec[f"fidelity_{ref}"] = float(np.mean(d[fk]))
            else:
                truths = [_truth(G, mod, kn_truth, s, r_) for s, r_ in patches]
                cl = st.clusters(sig, adj)
                hit = [0] * len(patches)
                n_false = 0
                for c in cl:
                    pk_v = c[np.argmax(g[c])]
                    inside = [i for i, t in enumerate(truths) if t[pk_v]]
                    if inside:
                        for i in inside:
                            hit[i] += 1
                    else:
                        n_false += 1
                rec.update(detected_strong=bool(hit[0]), detected_weak=bool(hit[1]), n_false=n_false,
                           outcome=("none" if not cl else ("only_false" if not any(hit) else ("true_plus_false" if n_false else "only_true"))))
            recs.append(rec)
    return recs


def outcomes(mod, test=False, outdir=RESULTS, files=None):
    t0 = utcnow()
    th = json.loads((outdir / f"thresholds_{mod}.json").read_text())["thresholds"]
    G = np.load(CACHE / "group.npz")
    adj, xyz = fsbase()
    if files is None:
        files = expected_run_files(mod)
        miss = [f for f in files if not f.exists()]
        if miss:                                               # FIX-A4: every planned realisation must exist
            raise SystemExit(f"outcomes {mod}: {len(miss)} of {len(files)} planned realisation files missing (first {miss[0]})")
    n = 0
    tmp = outdir / f"outcomes_{mod}.jsonl.tmp"
    with open(tmp, "w") as fh:
        for f in files:
            for rec in evaluate_file(f, th, G, adj, xyz):
                fh.write(json.dumps(rec) + "\n")
                n += 1
    tmp.replace(outdir / f"outcomes_{mod}.jsonl")
    write_json(outdir / f"outcomes_{mod}.provenance.json",
               provenance(__file__, inputs=[outdir / f"thresholds_{mod}.json", CACHE / "group.npz"], start=t0,
                          extra={"n_files": len(files), "n_records": n}))
    log(f"outcomes {mod}: {len(files)} files, {n} records")


def expected_run_files(mod):
    """All realisation files the compute plan prescribes (main grid incl. Q2 / misspecification extras, two-source)."""
    import run_sim
    plan = run_sim.load_plan()
    files = [Path(t["out"]) for t in run_sim.grid_tasks(mod, plan)]
    files += [RUNS / mod / "twosource" / f"r{r:03d}.npz" for r in range(plan["R"])]
    return files


def _boot_ci(x, rng, stat=np.median):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if x.size < 2:
        return [None, None]
    b = [stat(rng.choice(x, x.size, replace=True)) for _ in range(N_BOOT_SUMMARY)]
    return [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


def summary(mod, outdir=RESULTS, test=False):
    t0 = utcnow()
    rng = np.random.default_rng([CFG["seed_master"], 7])
    cells = {}
    with open(outdir / f"outcomes_{mod}.jsonl") as fh:
        for line in fh:
            r = json.loads(line)
            cells.setdefault((r["cell_key"], r["key"], r["inference"]), []).append(r)
    out = {}
    if not test:                                               # FIX-A4: R realisations in every cell x map x inference
        import run_sim
        R_plan = run_sim.load_plan()["R"]
        bad = [(k, len(v)) for k, v in cells.items() if len(v) != R_plan]
        if bad:
            raise SystemExit(f"summary {mod}: {len(bad)} cell x map entries without R = {R_plan} realisations, e.g. {bad[0]}")
    for (ck, key, inf), rs in sorted(cells.items()):
        det = [r for r in rs if r["detected"]]
        s = {"n_realisations": len(rs), "n_detected": len(det), "detection_rate": len(det) / len(rs),
             "snr_db_median": float(np.median([r["snr_db_median"] for r in rs]))}
        if "ple_geo" in rs[0]:
            for o in ("only_true", "true_plus_false", "only_false", "none"):
                s[f"rate_{o}"] = float(np.mean([r["outcome"] == o for r in rs]))
            s["rate_false_containing"] = s["rate_true_plus_false"] + s["rate_only_false"]
            pg = [r["ple_geo"] for r in det]
            s["ple_geo_median_detected"] = float(np.median(pg)) if pg else None
            s["ple_geo_ci"] = _boot_ci(pg, rng)
            s["ple_geo_frac_zero_detected"] = float(np.mean(np.array(pg) == 0)) if pg else None
            pe = [r["ple_eu"] for r in det]
            s["ple_eu_median_detected"] = float(np.median(pe)) if pe else None
            sd = [r["sd"] for r in det if r["sd"] is not None and np.isfinite(r["sd"])]
            s["sd_median_detected"] = float(np.median(sd)) if sd else None
            for ref in ("model", "noisefree"):
                fv = [r[f"fidelity_{ref}"] for r in rs if f"fidelity_{ref}" in r]
                if fv:
                    s[f"fidelity_{ref}_mean"] = float(np.mean(fv))
        else:
            s["rate_strong"] = float(np.mean([r["detected_strong"] for r in rs]))
            s["rate_weak"] = float(np.mean([r["detected_weak"] for r in rs]))
            s["rate_any_false"] = float(np.mean([r["n_false"] > 0 for r in rs]))
        out[f"{ck}|{key}|{inf}"] = s
    write_json(outdir / f"cell_summary_{mod}.json", {"cells": out, "provenance": provenance(
        __file__, inputs=[outdir / f"outcomes_{mod}.jsonl"], start=t0)})
    log(f"summary {mod}: {len(out)} cell x map x inference entries")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["thresholds", "outcomes", "summary"])
    ap.add_argument("--modality", default="meg")
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--files", nargs="*", default=None)
    ap.add_argument("--test-tag", default="default", help="test mode only: sub-directory of results/g1_test")
    ap.add_argument("--null-dir", default=None, help="test mode only: directory holding <mod>/n*.npz null files")
    ap.add_argument("--round", type=int, default=1, choices=[1, 2])
    ap.add_argument("--round2-dir", default=None, help="test mode, round 2 only: directory with <mod>/n*.npz restricted dry-run nulls")
    ap.add_argument("--require-fwer", action="store_true", help="round 1 only: exit 3 if any gate key fails (g2_run_all.sh then applies the spec 3.4 stop rule)")
    a = ap.parse_args()
    outdir = (RESULTS / "g1_test" / a.test_tag) if a.test else RESULTS
    outdir.mkdir(parents=True, exist_ok=True)
    if a.what == "thresholds":
        res = thresholds(a.modality, a.test, outdir, a.null_dir if a.test else None, a.round, a.round2_dir if a.test else None)
        log(f"thresholds {a.modality} round {a.round}: gate_pass={res.get('gate_pass')} failed={res.get('gate_failed')}")
        if a.require_fwer and a.round == 1 and not res.get("gate_pass", False):
            log("FWER gate failed in round 1: spec 3.4 stop rule -> round 2 (exit 3)")
            sys.exit(3)
    elif a.what == "outcomes":
        files = [Path(x) for x in a.files] if a.files else None
        outcomes(a.modality, a.test, outdir, files)
    else:
        summary(a.modality, outdir, a.test)


if __name__ == "__main__":
    main()
