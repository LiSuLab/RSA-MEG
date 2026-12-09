#!/usr/bin/env python3
# chk_maxwell_m14.py -- EXEC-PIPE 2026-12-09: N = 14 copy of figures/chk_fig/code/chk_maxwell.py (md5 d50915f03da441f0e7fc9373531ea29b); substitutions in figures/v4/code_m14/COPIES.json.
"""CHK-FIG: facts for the Fig 1d legend (how the group average was formed), read-only.

For every MEG listener and every run used: effective_config.json sss block, the preprocessed FIF's proc_history
(max_info: sss_info frame / origin / in_order / out_order / job, max_st (tSSS), sss_ctc, sss_cal), dev_head_t.
Head-frame origin in device coordinates per run; spread within and across listeners (run 1 only, as the executor
computed, and all runs). Also compares with the dev_head_t stored in real/cache/<S>_epochs.npz.
Writes $V/figures/chk_fig/out/chk_maxwell.json
"""
import hashlib
import json
import time
from pathlib import Path

import numpy as np

R = Path(__import__("os").environ["RSA_MEEG_ROOT"])
V = R / "revision_20261204_v3"
OUT = V / "figures/chk_fig/out_m14"


def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def tojs(x):
    if isinstance(x, dict):
        return {str(k): tojs(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [tojs(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    if hasattr(x, "isoformat"):
        return x.isoformat()
    try:
        json.dumps(x)
        return x
    except Exception:
        return str(x)


def main():
    import mne
    t0 = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    cfg = json.loads((V / "real_meg14/config_real_meg14.json").read_text())
    subs = cfg["cohorts"]["meg_sensor"]
    res = {"per_listener": {}}
    run1, allr = [], []
    within = {}
    for s in subs:
        d = R / "derivatives" / s / "sensors_approved_v1"
        ec = json.loads((d / "effective_config.json").read_text())
        E = np.load(V / "real_meg14/cache" / f"{s}_epochs.npz", allow_pickle=False)
        dht_cache = np.asarray(E["dev_head_t"], float)
        rep_run = [str(x) for x in E["rep_run"]]
        L = {"runs": [], "rep_run": rep_run, "reuse_preprocessed": ec.get("reuse_preprocessed"),
             "save_preprocessed": ec.get("save_preprocessed")}
        origins = []
        for k, r in enumerate(ec["runs"]):
            p = d / f"{r['id']}_preprocessed_raw.fif"
            item = {"run": r["id"], "sss_config": tojs({kk: r.get("sss", {}).get(kk) for kk in ("mode", "evidence", "calibration", "cross_talk")}),
                    "exists": p.exists()}
            if p.exists():
                info = mne.io.read_info(p, verbose=False)
                ph = info.get("proc_history") or []
                item["proc_history_n"] = len(ph)
                mi = []
                for e in ph:
                    m = e.get("max_info", {})
                    si = m.get("sss_info", {})
                    st = m.get("max_st", {})
                    mi.append({"creator": str(e.get("creator")), "date": tojs(e.get("date")),
                               "sss_job": tojs(si.get("job")), "sss_frame": tojs(si.get("frame")),
                               "sss_origin_mm": (1000 * np.asarray(si.get("origin"))).tolist() if si.get("origin") is not None else None,
                               "in_order": tojs(si.get("in_order")), "out_order": tojs(si.get("out_order")),
                               "nfree": tojs(si.get("nfree")), "hpi_g_limit": tojs(si.get("hpi_g_limit")),
                               "max_st": tojs(st) if st else {}, "has_ctc": bool(m.get("sss_ctc")), "has_cal": bool(m.get("sss_cal"))})
                item["max_info"] = mi
                T = info["dev_head_t"]["trans"]
                o = 1000 * np.linalg.inv(T)[:3, 3]
                item["head_origin_in_device_mm"] = o.tolist()
                origins.append(o)
                if k < dht_cache.shape[0]:
                    item["dev_head_t_equals_epochs_cache"] = bool(np.allclose(T, dht_cache[k]))
            L["runs"].append(item)
        origins = np.array(origins)
        L["within_listener_max_pairwise_head_origin_mm"] = float(np.max(np.linalg.norm(origins[:, None] - origins[None], axis=-1)))
        L["dev_head_t_identical_across_runs"] = bool(all(np.allclose(origins[0], o) for o in origins))
        within[s] = L["within_listener_max_pairwise_head_origin_mm"]
        run1.append(origins[0])
        allr.extend(list(origins))
        L["mean_origin_over_runs_mm"] = origins.mean(0).tolist()
        res["per_listener"][s] = L
    run1 = np.array(run1)
    allr = np.array(allr)
    means = np.array([res["per_listener"][s]["mean_origin_over_runs_mm"] for s in subs])
    pdist = lambda A: float(np.max(np.linalg.norm(A[:, None] - A[None], axis=-1)))
    res["run1_max_pairwise_head_origin_mm"] = pdist(run1)
    res["run1_mean_sd_range_mm"] = [run1.mean(0).tolist(), run1.std(0, ddof=1).tolist(), (run1.max(0) - run1.min(0)).tolist()]
    res["all_runs_max_pairwise_head_origin_mm"] = pdist(allr)
    res["per_listener_mean_max_pairwise_mm"] = pdist(means)
    res["within_listener_max_pairwise_mm"] = within
    res["n_runs_total"] = int(len(allr))
    # summary of the proc_history across all runs
    flat = [mi for s in subs for it in res["per_listener"][s]["runs"] for mi in it.get("max_info", [])]
    res["proc_history_summary"] = {
        "n_entries": len(flat),
        "creators": sorted({m["creator"] for m in flat}),
        "frames": sorted({str(m["sss_frame"]) for m in flat}),
        "in_orders": sorted({str(m["in_order"]) for m in flat}),
        "out_orders": sorted({str(m["out_order"]) for m in flat}),
        "jobs": sorted({str(m["sss_job"]) for m in flat}),
        "any_max_st": any(bool(m["max_st"]) for m in flat),
        "max_st_examples": [m["max_st"] for m in flat if m["max_st"]][:3],
        "all_have_ctc_cal": [all(m["has_ctc"] for m in flat), all(m["has_cal"] for m in flat)],
        "sss_modes_in_config": sorted({str(it["sss_config"].get("mode")) for s in subs for it in res["per_listener"][s]["runs"]}),
        "runs_per_listener_entries": sorted({len(it.get("max_info", [])) for s in subs for it in res["per_listener"][s]["runs"]})}
    pre = R / "01_preprocess_and_source.py"
    res["preproc_script_md5"] = md5(pre)
    res["preproc_maxwell_lines"] = [ln.strip() for ln in pre.read_text().splitlines() if "maxwell_filter(" in ln or "sss['mode']" in ln or 'sss.get' in ln]
    res["provenance"] = {"script": str(Path(__file__).resolve()), "script_md5": md5(Path(__file__).resolve()), "start_utc": t0,
                         "end_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "mne": mne.__version__}
    (OUT / "chk_maxwell.json").write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps({k: v for k, v in res.items() if k not in ("per_listener",)}, indent=1, default=str))


if __name__ == "__main__":
    main()
