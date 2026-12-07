"""Virtual-group simulation runner (spec 3.2-3.4, 3.7-3.8).

One task = one virtual-group realisation (every head model of the modality, independent noise per head model).
All methods (U1, F, U2, U3, M1, M2; sensor U1/crossnobis; MNE and dSPM; Q2 kernels x radii; misspecified model)
are computed from the SAME simulated trials in one pass. One output file per realisation; existing files are
skipped (checkpointed / resumable).

CLI:
  run_sim.py pilot-null   --n 200 --jobs 12          (pilot thresholds, MEG MNE)
  run_sim.py pilot-signal --jobs 12                  (pilot SNR sweep, MEG MNE mixed HG-15)
  run_sim.py null   --n 1000 --modality meg --jobs 12      (G2: 500 calibration + 500 validation nulls)
  run_sim.py grid   --modality meg --jobs 12               (G2: main grid incl. Q2 and misspecification extras)
  run_sim.py two-source --modality meg --jobs 12           (G2)
  run_sim.py one --json '{...task...}'                     (smoke / timing)
"""
import sys
import argparse
import json
import time
import traceback
import resource
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from simlib.common import (CFG, CACHE, RESULTS, NULLDIR, RUNS, PILOT, utcnow, write_json, save_npz_atomic, log,
                           rng_for, choose_workers, provenance, ps_snapshot, status_running, status_done, md5_file,
                           CONFIG_PATH)
from simlib import generator as gen
from simlib import methods as mt
from simlib import stats as st

import numpy as np
import scipy.sparse as sp
from scipy.spatial.distance import pdist

C = CFG["design"]["n_conditions"]
MAIN_RAD = CFG["methods"]["searchlight_radius_mm"]
Q2_RADII = CFG["q2"]["searchlight_radii_mm"]
Q2_KERNELS = {"shrunk": "MNE", "isotropic": "MNE_iso", "empirical": "MNE_emp"}

_W = {}   # per-worker memo


def _groups():
    if "groups" not in _W:
        _W["groups"] = json.loads((RESULTS / "B0_inventory.json").read_text())["virtual_groups"]
    return _W["groups"]


def _subject_cache(sub, mod):
    key = (sub, mod)
    if key not in _W:
        d = np.load(CACHE / f"hm_{sub}_{mod}.npz")
        c = {k: d[k] for k in d.files}
        c["D"] = sp.csr_matrix((c["sl_data"], c["sl_indices"], c["sl_indptr"]), shape=tuple(c["sl_shape"]))
        c["sl"] = {}
        _W[key] = c
    return _W[key]


def _searchlight(c, rad):
    if rad not in c["sl"]:
        c["sl"][rad] = mt.Searchlight(c["D"], rad)
    return c["sl"][rad]


def _models():
    if "models" not in _W:
        f, fseed = gen.features()
        fm, mseed = gen.misspec_features(f)
        H, hseed, folds = gen.cv_prediction_matrix(f, CFG["methods"]["U2_n_folds"])
        Hm, _, _ = gen.cv_prediction_matrix(fm, CFG["methods"]["U2_n_folds"])
        rdm, rdm_m = gen.model_rdm(f), gen.model_rdm(fm)
        _W["models"] = {"f": f, "fm": fm, "H": H, "Hm": Hm, "mr": gen.model_rank_vector(rdm),
                        "mr_mis": gen.model_rank_vector(rdm_m), "seeds": {"features": fseed, "misspec": mseed, "u2_folds": hseed}}
    return _W["models"]


def _fsbase():
    if "fs" not in _W:
        d = np.load(CACHE / "fsbase.npz")
        adj = sp.csr_matrix((d["adj_data"], d["adj_indices"], d["adj_indptr"]), shape=tuple(d["adj_shape"]))
        _W["fs"] = {"adj": adj, "edges": st.edge_list(adj), "n": adj.shape[0]}
    return _W["fs"]


def _sigma_bg():
    if "sigma" not in _W:
        _W["sigma"] = float(np.load(CACHE / "group.npz")["sigma_bg_nAm"][0])
    return _W["sigma"]


def _levels():
    if "levels" not in _W:
        p = RESULTS / "snr_levels.json"
        _W["levels"] = json.loads(p.read_text()) if p.exists() else None
    return _W["levels"]


def _prov_base():
    """Static provenance (code / config / cache md5s), computed once per worker and stored in every output file."""
    if "prov" not in _W:
        inputs = [CACHE / "group.npz", CACHE / "fsbase.npz", RESULTS / "B0_inventory.json"]
        for mod in ("meg", "eeg"):
            inputs += [CACHE / f"hm_{s}_{mod}.npz" for s in _groups()[mod]]
        for extra in ("snr_levels.json", "compute_plan.json"):
            if (RESULTS / extra).exists():
                inputs.append(RESULTS / extra)
        _W["prov"] = provenance(__file__, inputs=inputs)
    return dict(_W["prov"])


def spearman_vec(a, mrank):
    return float(mt.spearman_rows(a[None, :], [mrank])[0][0])


# ------------------------------------------------------------------------------------------------------
def run_group(task):
    """Compute one virtual-group realisation. Returns the output path (written atomically)."""
    out = Path(task["out"])
    if out.exists():
        return str(out), "skipped", 0.0
    t_start = time.perf_counter()
    start_utc = utcnow()
    timers = {}

    def tick(k, t0):
        timers[k] = timers.get(k, 0.0) + time.perf_counter() - t0

    kind, mod = task["kind"], task["modality"]
    subs = _groups()[mod]
    M = _models()
    fs = _fsbase()
    sigma_bg = _sigma_bg()
    n_reps = task.get("n_reps", CFG["design"]["n_reps_main"])
    kernels = list(task.get("kernels", ["MNE", "dSPM"]))
    q2 = bool(task.get("q2", False))
    misspec = bool(task.get("misspec", False))
    signflip = bool(task.get("signflip", True))
    rep2 = bool(task.get("rep2", False))
    q2_kernels = [Q2_KERNELS[k] for k in task.get("q2_covs", CFG["q2"]["covariances"])] if q2 else []
    q2_radii = task.get("q2_radii", Q2_RADII)
    methods_only = task.get("methods_only")            # optional subset e.g. ["U1","M2"] (pilot)
    keys_only = task.get("keys_only")                  # DV-B11a: restricted round-2 nulls, ["kernel|method|radius", ...]
    meth_of = None
    if keys_only:
        kk = [k.split("|") for k in keys_only]
        if any(len(x) != 3 or int(x[2]) != int(MAIN_RAD) for x in kk):
            raise ValueError(f"keys_only must be kernel|method|{int(MAIN_RAD)} gate keys: {keys_only}")
        kernels = sorted({x[0] for x in kk})
        meth_of = {kn: {x[1] for x in kk if x[0] == kn} for kn in kernels}
        q2 = misspec = rep2 = signflip = False
        q2_kernels = []
    run_kernels = kernels + [k for k in q2_kernels if k not in kernels]

    # sources and amplitude
    lv = _levels()
    snr_target = None
    src_specs = []
    if kind in ("signal", "pilot_signal"):
        if "Q" in task:
            Q = float(task["Q"])
        elif task["level"] == "S2":
            Q = float(lv["Q_nAm"]["E2"])
            snr_target = float(lv["S2_snr_db"][mod])
        else:
            Q = float(lv["Q_nAm"][task["level"]])
        src_specs = [{"site": task["site"], "radius": task["radius"], "code": task["code"], "Q": Q}]
    elif kind == "two_source":
        a = CFG["arms"]["two_source"]
        Qs = float(lv["Q_nAm"][a["strong"]["level"]])
        src_specs = [{"site": a["strong"]["site"], "radius": a["strong"]["radius_mm"], "code": a["strong"]["code"], "Q": Qs},
                     {"site": a["weak"]["site"], "radius": a["weak"]["radius_mm"], "code": a["weak"]["code"],
                      "Q": Qs * np.sqrt(a["weak"]["energy_factor"])}]
    cell_key = task.get("cell_key", "null")

    per_sub = {}            # key -> list of fsaverage maps (n_sub, 5124)
    fid = {}                # fidelity key -> list per subject
    meta_s = []
    sensor_u1 = []
    sensor_cn = {"true": [], "mis": []}
    for si, sub in enumerate(subs):
        c = _subject_cache(sub, mod)
        rng, seed = rng_for(kind, mod, cell_key, task["r"], sub)
        sources = [{"patch": c[f"patch_{s['site']}_{int(s['radius'])}_gen"], "code": s["code"], "Q": s["Q"]} for s in src_specs]
        t0 = time.perf_counter()
        z, meta, patch_act = gen.simulate_subject(c, M["f"], sigma_bg, n_reps, sources, rng, snr_target_db=snr_target)
        tick("generate", t0)
        meta.update({"subject": sub, "seed": seed, "n_patch": [len(s["patch"]) for s in sources]})
        meta_s.append(meta)
        r = z.shape[0]
        N = n_reps * C
        z2 = z.reshape(r, N)
        zres = (z - z.mean(1, keepdims=True)).reshape(r, N)
        centres = [int(c[f"site_{s['site']}_centre_src"][0]) for s in src_specs]
        # noise-free patch RDM ranks (for Q2 fidelity, secondary reference)
        nf_ranks = []
        for pa in patch_act:
            nf_ranks.append(gen.model_rank_vector(pdist(pa.T, metric="euclidean")))
        morph = c["morph"]
        for kn in run_kernels:
            Kt = c[f"Kt_{kn}"]
            t0 = time.perf_counter()
            Y = (Kt @ z2).reshape(Kt.shape[0], n_reps, C)
            U1, F, Ym, E = mt.univariate(Y)
            Fz = mt.residual_factor(Kt, zres)
            tick("univariate", t0)
            mo = meth_of[kn] if keys_only else methods_only
            do_m2v = mo is None or "M2e" in mo or "M2d" in mo
            if do_m2v:
                t0 = time.perf_counter()
                Dv = mt.cv_pair_distances(Y)
                rvar = np.einsum("vn,vn->v", E, E) / E.shape[1]       # per-source residual variance (diag of E E^T / N)
                tick("m2_variants", t0)
            store = {}
            store[("U1", MAIN_RAD)] = U1
            store[("F", MAIN_RAD)] = F
            is_main = kn in kernels
            if is_main and (mo is None or "U2" in mo):
                store[("U2", MAIN_RAD)] = mt.u2(Ym, M["H"])
                if misspec and kn == "MNE":
                    store[("U2mis", MAIN_RAD)] = mt.u2(Ym, M["Hm"])
            radii = sorted(set(([MAIN_RAD] if is_main else []) + (list(q2_radii) if kn in q2_kernels else [])))
            for rad in radii:
                sl = _searchlight(c, rad)
                if rad == MAIN_RAD and is_main:
                    store[("U3", MAIN_RAD)] = sl.A_mean @ U1
                mranks = [M["mr"]] + ([M["mr_mis"]] if (misspec and kn == "MNE" and rad == MAIN_RAD) else [])
                do_m1 = mo is None or "M1" in mo
                do_m2 = mo is None or "M2" in mo
                res = {}
                if do_m1 or do_m2:
                    t0 = time.perf_counter()
                    res = mt.searchlight_rsa(Y, Ym, E, Fz, sl, mranks, do_m1=do_m1, do_m2=do_m2, rdm_centres=centres)
                    tick(f"searchlight_{int(rad)}", t0)
                if do_m2v:
                    t0 = time.perf_counter()
                    res.update(mt.searchlight_rsa_diag(Dv, rvar, sl, mranks, rdm_centres=centres))
                    tick(f"m2_variants_{int(rad)}", t0)
                for meth in ("M1", "M2", "M2e", "M2d"):
                    if (meth == "M1" and not do_m1) or (meth == "M2" and not do_m2) or (meth in ("M2e", "M2d") and not do_m2v):
                        continue
                    store[(meth, rad)] = res[meth][0]
                    if len(mranks) > 1:
                        store[(meth + "mis", rad)] = res[meth][1]
                    for ci, cen in enumerate(centres):
                        rdm = res[f"rdm_{meth}"].get(cen)
                        if rdm is None:
                            continue
                        fk = f"{kn}|{meth}|{int(rad)}|{src_specs[ci]['site']}"
                        fid.setdefault(fk + "|model", []).append(spearman_vec(rdm, M["mr"]))
                        fid.setdefault(fk + "|noisefree", []).append(spearman_vec(rdm, nf_ranks[ci]))
                if do_m2:
                    fid.setdefault(f"{kn}|shrink_median|{int(rad)}", []).append(float(np.median(res["shrink"])))
            if rep2 and is_main:
                Y2 = np.ascontiguousarray(Y[:, :2, :])
                U1b, Fb, Ymb, Eb = mt.univariate(Y2)
                zres2 = (z[:, :2, :] - z[:, :2, :].mean(1, keepdims=True)).reshape(r, 2 * C)
                Fz2 = mt.residual_factor(Kt, zres2)
                sl = _searchlight(c, MAIN_RAD)
                res2 = mt.searchlight_rsa(Y2, Ymb, Eb, Fz2, sl, [M["mr"]])
                store[("U1rep2", MAIN_RAD)] = U1b
                store[("M1rep2", MAIN_RAD)] = res2["M1"][0]
                store[("M2rep2", MAIN_RAD)] = res2["M2"][0]
            t0 = time.perf_counter()
            for (meth, rad), v in store.items():
                per_sub.setdefault(f"{kn}|{meth}|{int(rad)}", []).append(np.asarray(v, np.float32)[morph])
            tick("morph", t0)
        # sensor level
        if keys_only:
            continue
        t0 = time.perf_counter()
        x = (c["Bp"] @ z2).reshape(-1, n_reps, C)
        U1ch, _, _, _ = mt.univariate(x)
        sensor_u1.append(dict(zip(c["ch_names"].tolist(), U1ch.tolist())))
        mr_list = [M["mr"]] + ([M["mr_mis"]] if misspec else [])
        rho, shr = mt.sensor_crossnobis(z, mr_list)
        sensor_cn["true"].append(rho[0])
        if misspec:
            sensor_cn["mis"].append(rho[1])
        tick("sensor", t0)

    # ---------------- group level ----------------
    out_arr = {}
    t0 = time.perf_counter()
    if keys_only:                                       # DV-B11a: maxima of the requested keys only
        miss = [k for k in keys_only if k not in per_sub]
        if miss:
            raise KeyError(f"keys_only not computed: {miss}")
        per_sub = {k: per_sub[k] for k in keys_only}
    for k, lst in per_sub.items():
        X = np.stack(lst)
        g = X.mean(0)
        if not keys_only:
            out_arr[f"g|{k}"] = g.astype(np.float16 if kind == "null" else np.float32)
        out_arr[f"max|{k}"] = np.array([g.max()], np.float32)
    tick("group", t0)
    if signflip:
        t0 = time.perf_counter()
        for kn in kernels:
            for meth in CFG["inference"]["signflip_methods"]:
                k = f"{kn}|{meth}|{int(MAIN_RAD)}"
                if k not in per_sub:
                    continue
                sig, pv, mm = st.signflip_cluster_test(np.stack(per_sub[k]), fs["adj"], fs["edges"], alpha=CFG["inference"]["alpha"])
                out_arr[f"sf|{k}"] = sig
                out_arr[f"sfp|{k}"] = np.array(pv if pv else [1.0])
        tick("signflip", t0)
    # sensor group statistics (not in restricted round-2 nulls)
    if not keys_only:
        names = sorted(set().union(*[set(d) for d in sensor_u1]))
        U1g = np.array([np.nanmean([d.get(n, np.nan) for d in sensor_u1]) for n in names])
        out_arr["sensor|U1ch_group"] = U1g.astype(np.float32)
        out_arr["sensor|U1ch_max"] = np.array([np.nanmax(U1g)])
        out_arr["sensor|ch_names"] = np.array(names)
        out_arr["sensor|CN_true_sub"] = np.array(sensor_cn["true"])
        out_arr["sensor|CN_true_group"] = np.array([np.mean(sensor_cn["true"])])
        if misspec:
            out_arr["sensor|CN_mis_sub"] = np.array(sensor_cn["mis"])
            out_arr["sensor|CN_mis_group"] = np.array([np.mean(sensor_cn["mis"])])
        for k, v in fid.items():
            out_arr[f"fid|{k}"] = np.array(v)
    out_arr["meta|snr_db"] = np.array([m["snr_db"] for m in meta_s])
    out_arr["meta|Q_eff"] = np.array([m["Q_effective"] for m in meta_s]) if src_specs else np.zeros((len(subs), 0))
    out_arr["meta|bg_power"] = np.array([m["bg_power"] for m in meta_s])
    out_arr["meta|rank"] = np.array([m["rank"] for m in meta_s])
    out_arr["meta|n_patch"] = np.array([m["n_patch"] for m in meta_s]) if src_specs else np.zeros((len(subs), 0))
    out_arr["meta|subjects"] = np.array(subs)
    out_arr["meta|seeds"] = np.array([m["seed"] for m in meta_s])
    out_arr["meta|task"] = np.array(json.dumps({k: v for k, v in task.items() if k != "out"}))
    elapsed = time.perf_counter() - t_start
    timers["total"] = elapsed
    timers["maxrss_gb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9   # bytes on macOS
    out_arr["meta|timers"] = np.array(json.dumps(timers))
    prov = _prov_base()
    prov.update({"start_utc": start_utc, "end_utc": utcnow(), "n_workers": int(task.get("n_workers", 1))})
    out_arr["meta|provenance"] = np.array(json.dumps(prov, default=str))
    save_npz_atomic(out, **out_arr)
    return str(out), "done", elapsed


# ------------------------------------------------------------------------------------------------------
def _safe(task):
    try:
        return run_group(task)
    except Exception:
        return task.get("out"), "ERROR " + traceback.format_exc(), 0.0


def run_tasks(tasks, jobs, label):
    """Run the tasks whose outputs do not exist yet. Returns (results, n_errors, n_missing). Stale hidden temporary
    files of interrupted writes are removed first (FIX-A3)."""
    for d in sorted(set(Path(t["out"]).parent for t in tasks)):
        if d.exists():
            for stale in d.glob(".tmp_*"):
                stale.unlink()
    todo = [t for t in tasks if not Path(t["out"]).exists()]
    n, info = choose_workers(jobs)
    for t in todo:
        t["n_workers"] = n
    log(f"{label}: {len(todo)}/{len(tasks)} tasks to run with {n} workers ({info})")
    if not todo:
        return [], 0, 0
    from joblib import Parallel, delayed
    res = Parallel(n_jobs=n, backend="loky", verbose=5, batch_size=1)(delayed(_safe)(t) for t in todo)
    errs = [r for r in res if r[1].startswith("ERROR")]
    for e in errs[:5]:
        log(f"{e[0]}: {e[1][:2000]}")
    missing = [t["out"] for t in tasks if not Path(t["out"]).exists()]
    log(f"{label}: done {sum(1 for r in res if r[1] == 'done')}, errors {len(errs)}, missing outputs {len(missing)}")
    return res, len(errs), len(missing)


def cell_key(mod, code, site, rad, level):
    return f"{mod}_{code}_{site}_{int(rad)}_{level}"


def grid_tasks(mod, plan):
    """Main grid tasks for one modality following the compute plan (cuts)."""
    tasks = []
    g = CFG["grid"]
    R = plan["R"]
    for code in g["codes"]:
        for site in g["sites"]:
            for rad in g["radii_mm"]:
                if plan.get("drop_IFG_5mm") and site == "IFG" and rad == 5.0:
                    continue
                for level in g["levels"]:
                    ck = cell_key(mod, code, site, rad, level)
                    hq1 = (mod == CFG["hq1"]["modality"] and code == CFG["hq1"]["code"] and level == CFG["hq1"]["level"])
                    kernels = ["MNE", "dSPM"] if (not plan.get("dspm_only_hq1_primary") or hq1) else ["MNE"]
                    is_q2 = (code == CFG["q2"]["code"] and level == CFG["q2"]["level"] and site in CFG["q2"]["sites"]
                             and rad == CFG["q2"]["radius_mm"])
                    is_mis = (code == CFG["arms"]["misspec"]["code"] and level == CFG["arms"]["misspec"]["level"]
                              and site == CFG["arms"]["misspec"]["site"] and rad == CFG["arms"]["misspec"]["radius_mm"])
                    for r in range(R):
                        tasks.append({"kind": "signal", "modality": mod, "code": code, "site": site, "radius": rad,
                                      "level": level, "r": r, "cell_key": ck, "kernels": kernels,
                                      "q2": is_q2, "q2_radii": plan.get("q2_radii", Q2_RADII), "q2_covs": plan["q2_covs"][mod],
                                      "misspec": is_mis, "rep2": plan.get("rep2", False), "signflip": True,
                                      "out": str(RUNS / mod / ck / f"r{r:03d}.npz")})
    return tasks


def null_tasks(mod, n, plan, start=0, pilot=False, keys_only=None, out_dir=None, cell_key="null"):
    """Null groups. keys_only (DV-B11a): restricted round-2 nulls that store only max|<key> of the given gate keys.
    out_dir / cell_key: G1 dry runs only (separate directory and seeds)."""
    base = Path(out_dir) / mod if out_dir else ((PILOT / "null" / mod) if pilot else (NULLDIR / mod))
    tasks = []
    for i in range(start, start + n):
        t = {"kind": "pilot_null" if pilot else "null", "modality": mod, "r": i, "cell_key": cell_key,
             "kernels": ["MNE"] if pilot else ["MNE", "dSPM"], "signflip": not pilot,
             "out": str(base / f"n{i:04d}.npz")}
        if keys_only:
            t.update({"keys_only": list(keys_only), "signflip": False})
        elif not pilot:
            t.update({"q2": True, "q2_radii": plan.get("q2_radii", Q2_RADII), "q2_covs": plan["q2_covs"][mod],
                      "misspec": True, "rep2": plan.get("rep2", False)})
        else:
            t.update({"methods_only": ["U1", "M2"]})
        tasks.append(t)
    return tasks


def round1_failed_keys(mod, path=""):
    """DV-B11a: the gate keys that failed in round 1 (gate_failed of the round-1 thresholds file)."""
    cands = [Path(path)] if path else [RESULTS / f"thresholds_{mod}.json", RESULTS / f"thresholds_{mod}_round1.json"]
    for p in cands:
        if p.exists():
            d = json.loads(p.read_text())
            if d.get("round", 1) == 1:
                keys = list(d.get("gate_failed", []))
                if not keys:
                    raise SystemExit(f"{p}: no gate key failed in round 1, round 2 not needed")
                bad = [k for k in keys if k not in CFG["inference"]["fwer_gate_keys"]]
                if bad:
                    raise SystemExit(f"{p}: non-gate keys in gate_failed: {bad}")
                return keys
    raise SystemExit(f"no round-1 thresholds file found among {[str(c) for c in cands]}")


def load_plan():
    p = RESULTS / "compute_plan.json"
    if p.exists():
        return json.loads(p.read_text())
    return {"R": CFG["grid"]["R"], "q2_covs": {"meg": CFG["q2"]["covariances"], "eeg": CFG["q2"]["covariances"]},
            "rep2": CFG["grid"]["include_2rep_variant"]}


def check_g2_freeze():
    """FIX-A6: G2 runs only with the frozen configuration and code (results/G2_FREEZE.json, written by g2_freeze.py)."""
    p = RESULTS / "G2_FREEZE.json"
    if not p.exists():
        raise SystemExit("results/G2_FREEZE.json missing: G2 needs the frozen configuration (g2_freeze.py)")
    fz = json.loads(p.read_text())
    if md5_file(CONFIG_PATH) != fz["config_md5"]:
        raise SystemExit("sim_config.json differs from the G2 freeze")
    code_dir = Path(__file__).resolve().parent
    bad = [k for k, v in fz["code_md5"].items() if md5_file(code_dir / k) != v]
    if bad:
        raise SystemExit(f"code differs from the G2 freeze: {bad}")
    bad = [k for k, v in fz["inputs_md5"].items() if md5_file(Path(k)) != v]
    if bad:
        raise SystemExit(f"inputs differ from the G2 freeze: {bad}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["pilot-null", "pilot-signal", "pilot-verify", "null", "grid", "two-source", "one"])
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--modality", default="meg")
    ap.add_argument("--jobs", type=int, default=12)
    ap.add_argument("--json", default=None)
    ap.add_argument("--Q", type=float, nargs="*", default=None)
    ap.add_argument("--R", type=int, default=None)
    ap.add_argument("--refine", action="store_true", help="pilot-signal: use the refinement grid (DV-B7)")
    ap.add_argument("--round2-failed", nargs="?", const="", default=None,
                    help="null: DV-B11a restricted round-2 nulls for the gate keys that failed in round 1, read from the given "
                         "round-1 thresholds file (default results/thresholds_<mod>.json, or its _round1 copy)")
    ap.add_argument("--keys", default=None, help="null, G1 dry run only: explicit comma-separated keys for restricted nulls")
    ap.add_argument("--test-dir", default=None, help="null, G1 dry run only: output directory; seeds use cell key 'dryrun_null'")
    a = ap.parse_args()
    if a.test_dir is None and a.keys is not None:
        raise SystemExit("--keys is for G1 dry runs only (needs --test-dir)")
    if a.what in ("null", "grid", "two-source") and a.test_dir is None:
        check_g2_freeze()
    plan = load_plan()
    if a.what == "one":
        task = json.loads(a.json)
        res = run_group(task)
        log(str(res))
        return
    if a.what == "pilot-null":
        tasks = null_tasks("meg", a.n or CFG["amplitude"]["pilot_n_null"], plan, pilot=True)
    elif a.what == "pilot-signal":
        pc = CFG["amplitude"]["pilot_cell"]
        Qs = a.Q or (CFG["amplitude"]["pilot_refine_Q_grid_nAm"] if a.refine else CFG["amplitude"]["pilot_Q_grid_nAm"])
        R = a.R or CFG["amplitude"]["pilot_R"]
        tasks = []
        for q in Qs:
            for r in range(a.start, a.start + R):
                ck = f"pilot_{pc['modality']}_{pc['code']}_{pc['site']}_{int(pc['radius_mm'])}_Q{q:g}"
                tasks.append({"kind": "pilot_signal", "modality": pc["modality"], "code": pc["code"], "site": pc["site"],
                              "radius": pc["radius_mm"], "Q": q, "r": r, "cell_key": ck, "kernels": ["MNE"],
                              "signflip": False, "methods_only": ["U1", "M2"],
                              "out": str(PILOT / "signal" / ck / f"r{r:03d}.npz")})
    elif a.what == "pilot-verify":
        pc = CFG["amplitude"]["pilot_cell"]
        lv = _levels()
        if lv is None:
            raise SystemExit("snr_levels.json not frozen")
        tasks = []
        for lev in CFG["amplitude"]["levels_primary"]:
            ck = f"verify_{pc['modality']}_{pc['code']}_{pc['site']}_{int(pc['radius_mm'])}_{lev}"
            for r in range(CFG["amplitude"]["pilot_verify_R"]):
                tasks.append({"kind": "pilot_signal", "modality": pc["modality"], "code": pc["code"], "site": pc["site"],
                              "radius": pc["radius_mm"], "Q": float(lv["Q_nAm"][lev]), "level": lev, "r": r, "cell_key": ck,
                              "kernels": ["MNE"], "signflip": False, "methods_only": ["U1", "M2"],
                              "out": str(PILOT / "verify" / ck / f"r{r:03d}.npz")})
    elif a.what == "null":
        keys = None
        if a.round2_failed is not None:
            keys = round1_failed_keys(a.modality, a.round2_failed)
            log(f"null round 2 (DV-B11a): restricted to the round-1 failing gate keys {keys}")
        elif a.keys:
            keys = [k for k in a.keys.split(",") if k]
        tasks = null_tasks(a.modality, a.n or (CFG["inference"]["n_null_calib"] + CFG["inference"]["n_null_valid"]), plan,
                           start=a.start, keys_only=keys, out_dir=a.test_dir,
                           cell_key="dryrun_null" if a.test_dir else "null")
    elif a.what == "grid":
        tasks = grid_tasks(a.modality, plan)
    elif a.what == "two-source":
        R = plan["R"]
        tasks = [{"kind": "two_source", "modality": a.modality, "r": r, "cell_key": f"{a.modality}_twosource",
                  "kernels": ["MNE"], "signflip": True, "out": str(RUNS / a.modality / "twosource" / f"r{r:03d}.npz")}
                 for r in range(R)]
    _, n_err, n_missing = run_tasks(tasks, a.jobs, a.what)
    if n_err or n_missing:                      # FIX-A4: never swallow errors
        log(f"FAILED: {n_err} task errors, {n_missing} missing outputs")
        sys.exit(2)


if __name__ == "__main__":
    main()
