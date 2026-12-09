"""Experiment A (DV-B13) runner: paired MEG / EEG / joint / MEG x2 / EEG x2 virtual-group realisations.

One task = one virtual-group realisation over the 4 dual-modality head models. All readouts of a task share the source
current and the brain background; each readout has its own sensor noise (q2gen.simulate_multi). Every source map uses the
frozen v3 method functions (simlib.methods) with the v3 MNE kernels (MEG, EEG; cached) or the joint MNE kernel
(cache/q2_head_<S>.npz), the v3 20 mm geodesic searchlights and the v3 nearest-neighbour morph to fsaverage ico4.

CLI:
  run_q2.py null  [--start 0 --n 1000] [--keys-only K1,K2] --jobs 8      (nulls n0000-n0999; restricted round 2: --start 1000 --n 1000 --round2)
  run_q2.py grid  [--rounds 0-49] --jobs 8                             (grid, realisation-major order)
  run_q2.py qc-identity                                                (bit-identity QC vs the v3 single-modality path)
  run_q2.py smoke --n 2 --jobs 8                                       (smoke / timing, not part of the experiment)
"""
import sys
import json
import time
import argparse
import resource
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import q2common as Q
from q2common import (HEADS, READOUTS, SOURCE_METHODS, OPERATOR_OF, N_REPS, N_COND, SL_RADIUS, CACHE, RESULTS, NULLDIR,
                      RUNDIR, QCDIR, utcnow, write_json, save_npz_atomic, log, md5_file, q2_rng, cells, amplitudes_nAm)
import q2gen

import numpy as np
import scipy.sparse as sp

from simlib import generator as gen, methods as mt          # v3, read-only
from simlib.common import rng_for as v3_rng_for             # v3 seeds (QC only)

C = N_COND
_W = {}


def _models():
    if "models" not in _W:
        f, _ = gen.features()
        H, _, _ = gen.cv_prediction_matrix(f, 8)
        _W["models"] = {"f": f, "H": H, "mr": gen.model_rank_vector(gen.model_rdm(f))}
    return _W["models"]


def _head(sub):
    if sub not in _W:
        cm = np.load(Q.V3_CACHE / f"hm_{sub}_meg.npz")
        ce = np.load(Q.V3_CACHE / f"hm_{sub}_eeg.npz")
        qh = np.load(CACHE / f"q2_head_{sub}.npz")
        grp = _group()
        c = {"Kt": {"MEG": cm["Kt_MNE"], "EEG": ce["Kt_MNE"], "JOINT": qh["Kt_JOINT"]},
             "Bp": {"MEG": cm["Bp"], "EEG": ce["Bp"]},
             "BG": {"MEG": cm["BGt"], "EEG_pert": _eeg_pert(qh["BGt_EEG_pert"], ce["BGt"]), "EEG_default": ce["BGt"]},
             "ch": {"MEG": cm["ch_names"].tolist(), "EEG": ce["ch_names"].tolist()},
             "morph": cm["morph"], "patch": {s: cm[f"patch_{s}_{Q.PATCH_RADIUS}_gen"] for s in Q.SITES},
             "subset": {tag: (grp[f"subset_{tag}_idx"], grp[f"subset_{tag}_{sub}_T"], grp[f"subset_{tag}_{sub}_H"])
                        for tag in Q.EEG_SUBSETS}}
        assert np.array_equal(cm["morph"], ce["morph"])
        for s in Q.SITES:
            assert np.array_equal(c["patch"][s], ce[f"patch_{s}_{Q.PATCH_RADIUS}_gen"])
        D = sp.csr_matrix((cm["sl_data"], cm["sl_indices"], cm["sl_indptr"]), shape=tuple(cm["sl_shape"]))
        assert np.array_equal(cm["sl_data"], ce["sl_data"]) and np.array_equal(cm["sl_indices"], ce["sl_indices"])
        c["sl"] = mt.Searchlight(D, SL_RADIUS)
        _W[sub] = c
    return _W[sub]


def _eeg_pert(bg_pert, bg_default):
    """Perturbed-conductivity EEG generation gain (whitened, per nAm); gain-matched to the default total power by one scalar
    per head when Q.EEG_GEN_GAIN_MATCH is on (frozen: on, lead decision D1)."""
    if not Q.EEG_GEN_GAIN_MATCH:
        return bg_pert
    s = Q.eeg_gain_match_scale(bg_pert, bg_default)
    return (bg_pert.astype(np.float64) * s).astype(np.float32)


def _group():
    if "group" not in _W:
        d = np.load(CACHE / "q2_group.npz")
        _W["group"] = {k: d[k] for k in d.files}
    return _W["group"]


def _sigma_bg():
    return float(np.load(Q.V3_CACHE / "group.npz")["sigma_bg_nAm"][0])


def m2d_only(Dv, resid_var, sl, mranks):
    """M2d branch of simlib.methods.searchlight_rsa_diag (identical arithmetic; M2e skipped). QC: equal to v3 output."""
    w = (1.0 / np.maximum(resid_var, 1e-300)).astype(np.float32)
    D = np.asarray(sl.A @ (Dv * w[:, None]), dtype=np.float32)
    return mt.spearman_rows(D, mranks)


def source_maps(Kt, z, sl, M, methods):
    """All requested source maps of one readout of one head (inverse-space vectors, before morphing)."""
    r = z.shape[0]
    Y = (Kt @ z.reshape(r, N_REPS * C)).reshape(Kt.shape[0], N_REPS, C)
    U1, F, Ym, E = mt.univariate(Y)
    out = {}
    if "U1" in methods:
        out["U1"] = U1
    if "F" in methods:
        out["F"] = F
    if "U2" in methods:
        out["U2"] = mt.u2(Ym, M["H"])
    if "M1" in methods:
        res = mt.searchlight_rsa(Y, Ym, E, np.zeros((Y.shape[0], 1), np.float32), sl, [M["mr"]], do_m1=True, do_m2=False)
        out["M1"] = res["M1"][0]
    if "M2d" in methods:
        Dv = mt.cv_pair_distances(Y)
        rvar = np.einsum("vn,vn->v", E, E) / E.shape[1]
        out["M2d"] = m2d_only(Dv, rvar, sl, [M["mr"]])[0]
    return out


def readout_data(c, zs, zavg):
    """Whitened data and physical channel data of the five readouts."""
    zd = {"MEG": zs["MEG1"], "EEG": zs["EEG1"], "JOINT": np.concatenate([zs["MEG1"], zs["EEG1"]], 0),
          "MEG2": zavg["MEG2"], "EEG2": zavg["EEG2"]}
    return zd


def phys(c, ro, z):
    """Channel-space data (v3 recipe: float32 Bp @ float32 z) and channel names."""
    r = z.shape[0]
    if ro == "JOINT":
        rm = c["Bp"]["MEG"].shape[1]
        xm, _ = phys(c, "MEG", z[:rm])
        xe, _ = phys(c, "EEG", z[rm:])
        return np.concatenate([xm, xe], 0), c["ch"]["MEG"] + c["ch"]["EEG"]
    base = OPERATOR_OF[ro]
    x = (c["Bp"][base] @ z.reshape(r, N_REPS * C)).reshape(-1, N_REPS, C)
    return x, c["ch"][base]


def run_group(task):
    """One virtual-group realisation. task keys: kind (null/signal/smoke/qc), cell (dict or None), r, out,
    keys_only (optional list of 'RO|METH'), store_subject_maps (bool), qc_v3 (optional {"modality": "meg"|"eeg"})."""
    out = Path(task["out"])
    if out.exists():
        return str(out), "skipped", 0.0
    t_start = time.perf_counter()
    start_utc = utcnow()
    timers = {}
    M = _models()
    sigma_bg = _sigma_bg()
    cell = task.get("cell")
    keys_only = task.get("keys_only")
    if keys_only:
        need = {}
        for k in keys_only:
            ro, meth = k.split("|")
            if ro == "LF":
                need.setdefault("MEG", set()).add(meth)
                need.setdefault("EEG", set()).add(meth)
            else:
                need.setdefault(ro, set()).add(meth)
    else:
        need = {ro: set(SOURCE_METHODS) for ro in READOUTS}
    qc_v3 = task.get("qc_v3")
    eeg_gen = task.get("eeg_gen", "pert")
    per_sub, smeta, sensor = {}, [], {}
    for sub in HEADS:
        c = _head(sub)
        if qc_v3:
            mod = qc_v3["modality"]
            rng, seed = v3_rng_for("signal", mod, qc_v3["cell_key"], task["r"], sub)
            order = ("MEG1", "EEG1", "MEG2", "EEG2") if mod == "meg" else ("EEG1", "MEG1", "MEG2", "EEG2")
        else:
            rng, seed = q2_rng(task["kind"], cell["cell_idx"] if cell else 0, task["r"], sub)
            order = q2gen.PROD_ORDER
        sources = []
        if cell:
            sources = [{"patch": c["patch"][cell["site"]], "code": cell["code"], "Q": float(cell["Q"])}]
        BG = {"MEG": c["BG"]["MEG"], "EEG": c["BG"]["EEG_pert" if eeg_gen == "pert" else "EEG_default"]}
        t0 = time.perf_counter()
        zs, zavg, meta, _ = q2gen.simulate_multi(BG, M["f"], sigma_bg, N_REPS, sources, rng, noise_order=order)
        timers["generate"] = timers.get("generate", 0.0) + time.perf_counter() - t0
        meta["seed"] = seed
        smeta.append(meta)
        zd = readout_data(c, zs, zavg)
        for ro in READOUTS:
            meths = sorted(need.get(ro, ()))
            if not meths:
                continue
            t0 = time.perf_counter()
            maps = source_maps(c["Kt"][OPERATOR_OF[ro]], zd[ro], c["sl"], M, meths)
            timers[f"src_{ro}"] = timers.get(f"src_{ro}", 0.0) + time.perf_counter() - t0
            for meth, v in maps.items():
                per_sub.setdefault(f"{ro}|{meth}", []).append(np.asarray(v, np.float32)[c["morph"]])
        if keys_only:
            continue
        # ---------------- sensor arm ----------------
        t0 = time.perf_counter()
        for ro in READOUTS:
            x, names = phys(c, ro, zd[ro])
            U1ch = mt.univariate(x)[0]
            rho, _ = mt.sensor_crossnobis(zd[ro], [M["mr"]])
            sensor.setdefault(ro, {"u1": [], "cn": [], "names": names})
            sensor[ro]["u1"].append(U1ch)
            sensor[ro]["cn"].append(rho[0])
        xe, names_e = phys(c, "EEG", zd["EEG"])
        for tag, (sel, T, Hm) in c["subset"].items():
            xs = xe[sel].astype(np.float64).reshape(len(sel), -1)
            xr = (Hm @ xs).reshape(len(sel), N_REPS, C)
            zsub = (T @ xs).reshape(T.shape[0], N_REPS, C).astype(np.float32)
            U1ch = mt.univariate(xr)[0]
            rho, _ = mt.sensor_crossnobis(zsub, [M["mr"]])
            sensor.setdefault(tag, {"u1": [], "cn": [], "names": [names_e[i] for i in sel]})
            sensor[tag]["u1"].append(U1ch)
            sensor[tag]["cn"].append(rho[0])
        timers["sensor"] = timers.get("sensor", 0.0) + time.perf_counter() - t0

    # ---------------- group level ----------------
    arr = {}
    if keys_only:
        per_key = {}
        for k in keys_only:
            ro, meth = k.split("|")
            if ro == "LF":
                per_key[k] = None
            else:
                per_key[k] = per_sub[k]
    else:
        per_key = dict(per_sub)
        per_key["LF|M1"] = None
    groups = {}
    for k, lst in per_key.items():
        if lst is None:
            continue
        X = np.stack(lst)
        groups[k] = X.mean(0)
        if not keys_only:
            arr[f"g|{k}"] = groups[k].astype(np.float32)
            arr[f"smax|{k}"] = X.max(1).astype(np.float32)
            if task.get("store_subject_maps"):
                arr[f"s|{k}"] = X.astype(np.float32)
        arr[f"max|{k}"] = np.array([groups[k].max()], np.float32)
    if "LF|M1" in per_key:
        lf = (0.5 * (np.stack(per_sub["MEG|M1"]) + np.stack(per_sub["EEG|M1"]))).astype(np.float32)
        g = lf.mean(0)
        arr["max|LF|M1"] = np.array([g.max()], np.float32)
        if not keys_only:
            arr["g|LF|M1"] = g.astype(np.float32)
            arr["smax|LF|M1"] = lf.max(1).astype(np.float32)
    if not keys_only:
        for ro, d in sensor.items():
            names = d["names"]
            U = np.stack(d["u1"])                       # (n_sub, n_ch): same channel names in every head (asserted in cache)
            g = U.mean(0)
            arr[f"sensor|{ro}|U1ch_group"] = g.astype(np.float32)
            arr[f"sensor|{ro}|U1ch_max"] = np.array([g.max()])
            arr[f"sensor|{ro}|U1ch_max_sub"] = U.max(1)
            arr[f"sensor|{ro}|CN_sub"] = np.array(d["cn"])
            arr[f"sensor|{ro}|CN_group"] = np.array([np.mean(d["cn"])])
            arr[f"sensor|{ro}|ch_names"] = np.array(names)
    arr["meta|subjects"] = np.array(HEADS)
    arr["meta|seeds"] = np.array([json.dumps(m["seed"]) for m in smeta])
    arr["meta|snr_db"] = np.array([[m["MEG"]["snr_db"], m["EEG"]["snr_db"], m["JOINT"]["snr_db"], m["MEG"]["snr_db_x2"],
                                    m["EEG"]["snr_db_x2"]] for m in smeta])
    arr["meta|snr_db_columns"] = np.array(["MEG", "EEG", "JOINT", "MEG2", "EEG2"])
    arr["meta|bg_power"] = np.array([[m["MEG"]["bg_power"], m["EEG"]["bg_power"]] for m in smeta])
    arr["meta|task"] = np.array(json.dumps({k: v for k, v in task.items() if k != "out"}))
    timers["total"] = time.perf_counter() - t_start
    timers["maxrss_gb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9
    arr["meta|timers"] = np.array(json.dumps(timers))
    arr["meta|provenance"] = np.array(json.dumps(_prov_static() | {"start_utc": start_utc, "end_utc": utcnow(),
                                                                  "n_workers": int(task.get("n_workers", 1))}))
    save_npz_atomic(out, **arr)
    return str(out), "done", timers["total"]


def _prov_static():
    if "prov" not in _W:
        _W["prov"] = {"code_md5": Q.code_md5(), "v3_code_md5_read_only": Q.v3_md5(),
                      "appendix_md5": md5_file(Q.APPENDIX) if Q.APPENDIX.exists() else None}
    return dict(_W["prov"])


def _safe(task):
    try:
        return run_group(task)
    except Exception:
        return task.get("out"), "ERROR " + traceback.format_exc(), 0.0


# ------------------------------------------------------------------------------------------------ task lists
def null_tasks(start, n, keys_only=None):
    tasks = []
    for i in range(start, start + n):
        t = {"kind": "null", "cell": None, "r": i, "out": str(NULLDIR / f"n{i:04d}.npz")}
        if keys_only:
            t["keys_only"] = list(keys_only)
        tasks.append(t)
    return tasks


def grid_tasks(r_lo=0, r_hi=Q.R_MAX, cell_list=None):
    amps = amplitudes_nAm()
    tasks = []
    for r in range(r_lo, r_hi):                       # realisation-major: the grid can stop after any complete round
        for cl in (cell_list or cells()):
            cell = dict(cl, Q=amps[cl["amp"]])
            tasks.append({"kind": "signal", "cell": cell, "r": r, "store_subject_maps": True,
                          "out": str(RUNDIR / cl["cell_key"] / f"r{r:03d}.npz")})
    return tasks


def choose_workers(requested):
    """Worker cap 8 (brief); the v3 halving rule and thresholds (sim_config.json compute.load_halve_threshold = 26,
    free_mem_halve_pct = 40)."""
    from simlib.common import loadavg, free_mem_pct, CFG
    la = loadavg()[0]
    fm = free_mem_pct()
    n = min(int(requested), 8)
    if la > CFG["compute"]["load_halve_threshold"] or (fm == fm and fm < CFG["compute"]["free_mem_halve_pct"]):
        n = max(1, n // 2)
        log(f"WORKERS HALVED: 1-min load {la}, free memory {fm} %")
    return n, {"loadavg_1min": la, "free_mem_pct": fm, "requested": requested, "used": n}


def run_tasks(tasks, jobs, label):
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
        return 0, 0
    from joblib import Parallel, delayed
    res = Parallel(n_jobs=n, backend="loky", verbose=5, batch_size=1)(delayed(_safe)(t) for t in todo)
    errs = [r for r in res if r[1].startswith("ERROR")]
    for e in errs[:5]:
        log(f"{e[0]}: {e[1][:3000]}")
    missing = [t["out"] for t in tasks if not Path(t["out"]).exists()]
    log(f"{label}: done {sum(1 for r in res if r[1] == 'done')}, errors {len(errs)}, missing outputs {len(missing)}")
    return len(errs), len(missing)


# ------------------------------------------------------------------------------------------------ freeze check
def check_freeze():
    Q.check_freeze()


# ------------------------------------------------------------------------------------------------ QC: bit identity
def qc_identity():
    """(1) MEG readout and (2) default-conductivity EEG readout of this runner == the v3 single-modality path
    (simlib.generator.simulate_subject + run_sim.run_group over the same 4 head models, same v3 seeds), bit for bit;
    (3) production-seed MEG data == v3 simulate_subject with the same rng; (4) m2d_only == methods.searchlight_rsa_diag."""
    import run_sim as v3run
    t0u = utcnow()
    QCDIR.mkdir(parents=True, exist_ok=True)
    res = {"checks": {}}
    v3run._W["groups"] = {"meg": list(HEADS), "eeg": list(HEADS)}     # v3 run_group over the 4 dual-modality heads
    amps = amplitudes_nAm()
    lv = json.loads((Q.V3_RESULTS / "snr_levels.json").read_text())
    assert amps["A1"] == float(lv["Q_nAm"]["E2"])
    cases = [("STG", "pure_pattern", 0), ("HG", "uniform", 1)]
    for mod in ("meg", "eeg"):
        for site, code, r in cases:
            ck = f"qc_{mod}_{code}_{site}_15_E2"
            v3task = {"kind": "signal", "modality": mod, "code": code, "site": site, "radius": 15.0, "level": "E2", "r": r,
                      "cell_key": ck, "kernels": ["MNE"], "q2": False, "misspec": False, "rep2": False, "signflip": False,
                      "out": str(QCDIR / f"v3path_{ck}_r{r}.npz")}
            for p in (Path(v3task["out"]),):
                if p.exists():
                    p.unlink()
            v3run.run_group(v3task)
            dv = np.load(v3task["out"])
            mine_out = QCDIR / f"q2path_{ck}_r{r}.npz"
            if mine_out.exists():
                mine_out.unlink()
            cell = {"site": site, "code": code, "Q": amps["A1"], "cell_idx": -1, "cell_key": ck}
            run_group({"kind": "signal", "cell": cell, "r": r, "out": str(mine_out), "eeg_gen": "default",
                       "qc_v3": {"modality": mod, "cell_key": ck}})
            dm = np.load(mine_out)
            ro = mod.upper()
            chk = {}
            for meth in SOURCE_METHODS:
                a, b = dv[f"g|MNE|{meth}|20"], dm[f"g|{ro}|{meth}"]
                chk[meth] = {"bit_identical": bool(np.array_equal(a, b)), "max_abs_diff": float(np.abs(a.astype(float) - b).max())}
            chk["sensor_U1ch_max"] = bool(np.array_equal(dv["sensor|U1ch_max"], dm[f"sensor|{ro}|U1ch_max"]))
            chk["sensor_CN_group"] = bool(np.array_equal(dv["sensor|CN_true_group"], dm[f"sensor|{ro}|CN_group"]))
            chk["snr_db_equal"] = bool(np.allclose(dv["meta|snr_db"], dm["meta|snr_db"][:, 0 if mod == "meg" else 1], rtol=0, atol=1e-12))
            res["checks"][f"{mod}_{ck}_r{r}"] = chk
    # (3) production seeds: MEG data of simulate_multi == v3 simulate_subject with the same rng (signal and null)
    M = _models()
    sigma_bg = _sigma_bg()
    prod = {}
    for sub in HEADS:
        c = _head(sub)
        for kind, cl in (("signal", cells()[5]), ("null", None)):
            src = [{"patch": c["patch"][cl["site"]], "code": cl["code"], "Q": amps[cl["amp"]]}] if cl else []
            rng1, _ = q2_rng(kind, cl["cell_idx"] if cl else 0, 3, sub)
            rng2, _ = q2_rng(kind, cl["cell_idx"] if cl else 0, 3, sub)
            zs, zavg, meta, _ = q2gen.simulate_multi({"MEG": c["BG"]["MEG"], "EEG": c["BG"]["EEG_pert"]}, M["f"], sigma_bg,
                                                     N_REPS, src, rng1)
            zv3, _, _ = gen.simulate_subject({"BGt": c["BG"]["MEG"]}, M["f"], sigma_bg, N_REPS, src, rng2)
            hd = 0.5 * (zs["MEG1"].astype(float) - zs["MEG2"].astype(float))     # = (n1 - n2) / 2, variance 0.5 expected
            prod[f"{sub}_{kind}"] = {"meg_bit_identical": bool(np.array_equal(zs["MEG1"], zv3)),
                                     "meg_half_difference_var_expected_0.5": float(hd.var()),
                                     "x2_average_consistency_max_abs": float(np.abs(zavg["MEG2"].astype(float) - 0.5 * (zs["MEG1"].astype(float) + zs["MEG2"].astype(float))).max()),
                                     "eeg1_vs_eeg2_differ": bool(not np.array_equal(zs["EEG1"], zs["EEG2"]))}
    res["checks"]["production_seed_meg_identity"] = prod
    # (3b) the runner's EEG generation gain is the gain-matched perturbed forward (D1): total power equal to the default
    gm = {}
    for sub in HEADS:
        c = _head(sub)
        qh = np.load(CACHE / f"q2_head_{sub}.npz")
        s_ = Q.eeg_gain_match_scale(qh["BGt_EEG_pert"], c["BG"]["EEG_default"])
        p_run = float(np.sum(c["BG"]["EEG_pert"].astype(np.float64) ** 2))
        p_def = float(np.sum(c["BG"]["EEG_default"].astype(np.float64) ** 2))
        gm[sub] = {"gain_match_on": bool(Q.EEG_GEN_GAIN_MATCH), "scale": s_,
                   "total_power_rel_diff_vs_default": abs(p_run - p_def) / p_def,
                   "equals_scaled_perturbed": bool(np.array_equal(c["BG"]["EEG_pert"],
                                                                  (qh["BGt_EEG_pert"].astype(np.float64) * s_).astype(np.float32))),
                   "pattern": Q.gain_pattern_correlation(c["BG"]["EEG_pert"], c["BG"]["EEG_default"])}
    res["checks"]["eeg_generation_gain_match"] = gm
    # (4) M2d-only == v3 searchlight_rsa_diag["M2d"]
    c = _head(HEADS[0])
    rng, _ = q2_rng("smoke", 0, 0, HEADS[0])
    zs, zavg, _, _ = q2gen.simulate_multi({"MEG": c["BG"]["MEG"], "EEG": c["BG"]["EEG_pert"]}, M["f"], sigma_bg, N_REPS,
                                          [{"patch": c["patch"]["STG"], "code": "mixed", "Q": 5.0}], rng)
    Kt = c["Kt"]["EEG"]
    Y = (Kt @ zs["EEG1"].reshape(Kt.shape[1], -1)).reshape(Kt.shape[0], N_REPS, C)
    U1, F, Ym, E = mt.univariate(Y)
    Dv = mt.cv_pair_distances(Y)
    rvar = np.einsum("vn,vn->v", E, E) / E.shape[1]
    ref = mt.searchlight_rsa_diag(Dv, rvar, c["sl"], [M["mr"]])["M2d"][0]
    res["checks"]["m2d_only_equals_v3"] = bool(np.array_equal(ref, m2d_only(Dv, rvar, c["sl"], [M["mr"]])[0]))
    passes = []
    for k, v in res["checks"].items():
        if k == "production_seed_meg_identity":
            passes += [(f"{k}:{kk}", vv["meg_bit_identical"] and vv["eeg1_vs_eeg2_differ"]) for kk, vv in v.items()]
        elif k == "eeg_generation_gain_match":
            passes += [(f"{k}:{kk}", vv["gain_match_on"] and vv["equals_scaled_perturbed"]
                        and vv["total_power_rel_diff_vs_default"] <= 1e-6) for kk, vv in v.items()]
        elif k == "m2d_only_equals_v3":
            passes.append((k, v))
        else:
            passes += [(f"{k}:{kk}", (vv["bit_identical"] if isinstance(vv, dict) else bool(vv))) for kk, vv in v.items()]
    res["n_checks"] = len(passes)
    res["failed"] = [n for n, ok in passes if not ok]
    res["all_pass"] = not res["failed"]
    res["provenance"] = Q.provenance(__file__, start=t0u, inputs=[CACHE / f"q2_head_{s}.npz" for s in HEADS] + [CACHE / "q2_group.npz"])
    write_json(RESULTS / "QC_identity.json", res)
    log(f"qc-identity: {'PASS' if res['all_pass'] else 'FAIL'}")
    return res["all_pass"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["null", "grid", "qc-identity", "smoke", "one"])
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--round2", action="store_true", help="null: restricted round-2 nulls for the round-1 failing gate keys")
    ap.add_argument("--rounds", default=None, help="grid: realisation range lo-hi (inclusive), default 0-49")
    ap.add_argument("--smoke-dir", default=None)
    ap.add_argument("--json", default=None)
    ap.add_argument("--drop-sites", default="", help="grid: cut-order step 2, e.g. IFG")
    ap.add_argument("--drop-amps", default="", help="grid: cut-order step 3, e.g. A1")
    a = ap.parse_args()
    if a.what == "qc-identity":
        sys.exit(0 if qc_identity() else 3)
    if a.what == "one":
        log(str(run_group(json.loads(a.json))))
        return
    if a.what == "smoke":
        # smoke / timing (not part of the experiment): kind "smoke" seeds; production file layout under the smoke root
        # (null/nNNNN.npz, runs/<cell_key>/r000.npz) so that the evaluator chain can run on it unchanged
        sd = Path(a.smoke_dir or (Q.Q2 / "smoke"))
        n = a.n or 1
        tasks = []
        for i in range(n):
            tasks.append({"kind": "smoke", "cell": None, "r": i, "out": str(sd / "null" / f"n{i:04d}.npz")})
        amps = amplitudes_nAm()
        for i, cl in enumerate(cells()[::7]):
            tasks.append({"kind": "smoke", "cell": dict(cl, Q=amps[cl["amp"]]), "r": 1000 + i, "store_subject_maps": True,
                          "out": str(sd / "runs" / cl["cell_key"] / "r000.npz")})
        t_wall = time.perf_counter()
        n_err, n_miss = run_tasks(tasks, a.jobs, "smoke")
        write_json(sd / "smoke_wall.json", {"wall_s": time.perf_counter() - t_wall, "n_tasks": len(tasks), "jobs_requested": a.jobs,
                                            "end_utc": utcnow()})
        sys.exit(2 if (n_err or n_miss) else 0)
    check_freeze()
    if a.what == "null":
        keys = None
        if a.round2:
            thr = json.loads((RESULTS / "thresholds_round1.json").read_text())
            keys = list(thr["gate_failed"])
            if not keys:
                raise SystemExit("round 2 not needed: no gate key failed in round 1")
            log(f"restricted round-2 nulls for {keys}")
        start = a.start
        n = a.n if a.n is not None else (Q.N_NULL_CAL + Q.N_NULL_VAL)
        tasks = null_tasks(start, n, keys)
    else:
        lo, hi = (0, Q.R_MAX - 1) if a.rounds is None else tuple(int(x) for x in a.rounds.split("-"))
        cl_ = Q.cells_subset(Q.parse_drop(a.drop_sites), Q.parse_drop(a.drop_amps))
        if len(cl_) < len(cells()):
            log(f"cut order applied: {len(cl_)} of {len(cells())} cells (drop sites {a.drop_sites!r}, amps {a.drop_amps!r})")
        tasks = grid_tasks(lo, hi + 1, cl_)
    n_err, n_miss = run_tasks(tasks, a.jobs, a.what)
    if n_err or n_miss:
        log(f"FAILED: {n_err} task errors, {n_miss} missing outputs")
        sys.exit(2)


if __name__ == "__main__":
    main()
