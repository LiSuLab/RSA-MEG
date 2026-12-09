#!/usr/bin/env python3
# export_inputs_m14.py -- EXEC-PIPE 2026-12-09: N = 14 copy of figures/matlab_v4/code/export_inputs.py (md5 8850b563ef6cbc0b4b4d68270994ee10); substitutions in figures/v4/code_m14/COPIES.json.
"""export_inputs.py -- matlab_v4 figure prototypes (EXEC-FIG, 2026-12-08).

Read-only export of the stored v3 arrays used by the MATLAB prototypes (Fig 1d, Fig 4c, Fig 2e) into
MATLAB .mat files under figures/matlab_v4/work/. No value is transformed except dtype (float32 -> float64)
and 0-based -> 1-based index copies (kept side by side with the 0-based originals). Also records, read-only,
the facts needed for the Fig 1d legend: how the group average was formed (Maxwell settings, coordinate
frames, per-listener head positions in device coordinates).
Run: OMP_NUM_THREADS=2 nice -n 10 $R/venv/bin/python -I export_inputs.py
"""
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import scipy.io as sio

ROOT = Path(__import__("os").environ["RSA_MEEG_ROOT"])
V = ROOT / "revision_20261204_v3"
MV4 = V / "figures" / "matlab_v4"
WORK = MV4 / "work_m14"
GROUP = V / "real_meg14" / "results" / "group"
SIMRES = V / "sim" / "results"
IN = {
    "topo": GROUP / "sensor_searchlight_and_topo.npz",
    "sl": GROUP / "group_sensor_sl.json",
    "times": V / "real_meg14" / "results" / "C2C6_example_E9.npz",
    "cfg_real": V / "real_meg14" / "config_real_meg14.json",
    "cfgA": V / "figures" / "inputs" / "config_A.json",
    "sim_config": V / "sim" / "code" / "sim_config.json",
    "maps_meg_json": SIMRES / "fig2d_maps_meg.json", "maps_meg_npz": SIMRES / "fig2d_maps_meg.npz",
    "maps_eeg_json": SIMRES / "fig2d_maps_eeg.json", "maps_eeg_npz": SIMRES / "fig2d_maps_eeg.npz",
    "thr_meg": SIMRES / "thresholds_meg.json", "thr_eeg": SIMRES / "thresholds_eeg.json",
    "src": ROOT / "analysis" / "corrected_MEG_anatomical_geometry_v1" / "fsaverage-ico4-src.fif",
    "preproc": ROOT / "01_preprocess_and_source.py",
}
CELLS = ["HG_15|uniform|E2", "HG_15|pure_pattern|E2", "STG_15|uniform|E2", "STG_15|pure_pattern|E2"]  # v3 Fig 2 row order
METHODS = ["U1", "M1", "M2", "M2d"]


def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def utc():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def cellstr(a):
    return np.array([str(x) for x in a], dtype=object)


def main():
    t0 = utc()
    inputs = {k: str(p) for k, p in IN.items()}
    used = dict(IN)
    WORK.mkdir(parents=True, exist_ok=True)
    z = np.load(IN["topo"], allow_pickle=False)
    times = np.asarray(np.load(IN["times"], allow_pickle=False)["times"], float)
    cfg = json.loads(IN["cfg_real"].read_text())
    topo_ms = cfg["sensor_searchlight"]["topo_times_ms"]
    i100 = int(np.argmin(np.abs(times - 0.100)))
    checks = {}
    T = {"times_s": times, "i100_1based": i100 + 1, "t100_s": times[i100]}
    for t in ("grad", "mag", "eeg"):
        ev_ga = np.asarray(z[f"evoked_grand_average__{t}"], float)
        ev_pp = np.asarray(z[f"evoked_per_participant__{t}"], float)
        topo = np.asarray(z[f"topo_grand_average__{t}__100ms"], float)
        assert ev_ga.shape[1] == times.size
        # consistency: the stored 100-ms topography is the grand average at the sample nearest 100 ms,
        # and the grand average is the mean of the per-participant evoked arrays
        checks[f"{t}_topo100_equals_ga_at_i100_maxabs"] = float(np.max(np.abs(topo - ev_ga[:, i100])))
        checks[f"{t}_ga_equals_mean_pp_maxabs_rel"] = float(np.max(np.abs(ev_ga - ev_pp.mean(0))) / np.max(np.abs(ev_ga)))
        T[f"ch_{t}"] = cellstr(z[f"ch__{t}"])
        T[f"pos_{t}_mm"] = np.asarray(z[f"pos_mm_mean__{t}"], float)
        T[f"topo100_{t}"] = topo
        T[f"ev_ga_{t}"] = ev_ga
        T[f"ev_pp_{t}"] = ev_pp
        T[f"subjects_{t}"] = cellstr(z[f"subjects__{t}"])
    # searchlight (Fig 4c)
    sl = json.loads(IN["sl"].read_text())
    key = "grad/A1/H1"
    r = sl[key]
    T["ssl_grad_A1_H1_mean"] = np.asarray(z["ssl__grad__A1_H1__mean"], float)
    T["ssl_grad_A1_H1_t"] = np.asarray(z["ssl__grad__A1_H1__t"], float)
    T["ssl_cluster_nodes0"] = np.array([np.asarray(c["nodes"], float) for c in r["clusters"]] + [np.zeros(0)], dtype=object)[:-1]
    T["ssl_cluster_nodes1"] = np.array([np.asarray(c["nodes"], float) + 1 for c in r["clusters"]] + [np.zeros(0)], dtype=object)[:-1]
    T["ssl_cluster_p"] = np.array([c["p_fwer"] for c in r["clusters"]], float)
    T["ssl_cluster_n"] = np.array([c["n_nodes"] for c in r["clusters"]], float)
    T["ssl_cluster_sign"] = cellstr([c["sign"] for c in r["clusters"]])
    T["ssl_window_ms"] = np.array(r["window_ms"], float)
    T["ssl_n"] = float(r["n"])
    T["ssl_n_signs"] = float(r["n_signs"])
    T["alpha"] = float(json.loads(IN["cfgA"].read_text())["stats"]["alpha"]["value"])
    sio.savemat(WORK / "topo_inputs.mat", T, do_compression=True)

    # Fig 2e maps
    sc = json.loads(IN["sim_config"].read_text())
    rtag = f"{sc['methods']['searchlight_radius_mm']:g}"
    sentinel = float(sc["outcomes"]["ple_cross_hemisphere_geodesic_mm"])
    M = {"cells": cellstr(CELLS), "methods": cellstr(METHODS), "rtag": rtag, "ple_sentinel_mm": sentinel}
    for mod in ("meg", "eeg"):
        mj = json.loads(IN[f"maps_{mod}_json"].read_text())
        assert md5(IN[f"maps_{mod}_npz"]) == mj["npz_md5"]
        mz = np.load(IN[f"maps_{mod}_npz"], allow_pickle=False)
        thr_all = json.loads(IN[f"thr_{mod}"].read_text())["thresholds"]
        sel = np.zeros((len(CELLS), len(METHODS), 5124))
        thr = np.zeros((len(CELLS), len(METHODS)))
        truth = np.zeros((len(CELLS), 5124), bool)
        ple = np.zeros(len(CELLS))
        for i, c in enumerate(CELLS):
            truth[i] = np.asarray(mz[f"{c}|truth"], bool)
            ple[i] = float(mj["cells"][c]["selected_M2_ple_geo_mm"])
            for j, m in enumerate(METHODS):
                tt = float(mj["cells"][c]["thresholds"][m])
                assert np.isclose(tt, thr_all[f"{mj['kernel']}|{m}|{rtag}"]), (mod, c, m)
                thr[i, j] = tt
                sel[i, j] = np.asarray(mz[f"{c}|selected|{m}"], float)
        M[f"{mod}_selected"] = sel
        M[f"{mod}_thr"] = thr
        M[f"{mod}_truth"] = truth
        M[f"{mod}_ple_M2_geo_mm"] = ple
        M[f"{mod}_kernel"] = mj["kernel"]
        M[f"{mod}_rule"] = mj["rule"]
        checks[f"{mod}_thresholds_equal_thresholds_json"] = True
        checks[f"{mod}_n_nonfinite_selected"] = int((~np.isfinite(sel)).sum())
    sio.savemat(WORK / "fig2e_inputs.mat", M, do_compression=True)

    # fsaverage ico4 source space (vertex order of every map: lh vertno then rh vertno)
    import mne
    src = mne.read_source_spaces(IN["src"], verbose=False)
    S = {}
    for h, s in zip(("lh", "rh"), src):
        S[f"{h}_vertno0"] = np.asarray(s["vertno"], float)
        S[f"{h}_use_tris0"] = np.asarray(s["use_tris"], float)
        S[f"{h}_np"] = float(s["np"])
    checks["vertno_is_0_to_2561_both_hemis"] = bool(all(np.array_equal(s["vertno"], np.arange(2562)) for s in src))
    sio.savemat(WORK / "fsavg_ico4_src.mat", S, do_compression=True)

    # how the group average was formed (Fig 1d legend facts), read-only
    pre = IN["preproc"].read_text()
    mf_lines = [ln.strip() for ln in pre.splitlines() if "maxwell_filter(" in ln]
    heads = {}
    for s in [str(x) for x in z["subjects__grad"]]:
        ec = json.loads((ROOT / "derivatives" / s / "sensors_approved_v1" / "effective_config.json").read_text())
        runs = {}
        for rr in ec["runs"]:
            rp = ROOT / "derivatives" / s / "sensors_approved_v1" / f"{rr['id']}_preprocessed_raw.fif"
            info = mne.io.read_info(rp, verbose=False)
            hd = np.linalg.inv(info["dev_head_t"]["trans"])  # head -> device: head-frame origin in device coordinates
            ph = info.get("proc_history") or []
            max_info = ph[0]["max_info"] if ph else {}
            sss = max_info.get("sss_info", {}) if max_info else {}
            runs[rr["id"]] = {"info_file": str(rp), "info_md5": md5(rp),
                              "head_origin_in_device_mm": (1000 * hd[:3, 3]).tolist(),
                              "sss_origin_mm": (1000 * np.asarray(sss.get("origin", [np.nan] * 3))).tolist() if sss else None,
                              "sss_frame": int(sss.get("frame")) if sss and sss.get("frame") is not None else None,
                              "sss_in_order": int(sss["in_order"]) if sss and "in_order" in sss else None,
                              "max_st_present": bool(max_info.get("max_st")) if max_info else None,
                              "proc_history_n": len(ph)}
            used[f"info_{s}_{rr['id']}"] = rp
        O = np.array([v["head_origin_in_device_mm"] for v in runs.values()])
        heads[s] = {"runs": runs, "n_runs": len(runs), "mean_head_origin_in_device_mm": O.mean(0).tolist(),
                    "within_listener_max_pairwise_mm": float(np.max(np.linalg.norm(O[:, None] - O[None], axis=-1)))}

    def maxpair(A):
        return float(np.max(np.linalg.norm(A[:, None] - A[None], axis=-1)))
    allruns = np.array([r["head_origin_in_device_mm"] for h in heads.values() for r in h["runs"].values()])
    means = np.array([h["mean_head_origin_in_device_mm"] for h in heads.values()])
    first = np.array([next(iter(h["runs"].values()))["head_origin_in_device_mm"] for h in heads.values()])
    head_facts = {
        "maxwell_filter_calls_in_preprocessing": mf_lines,
        "maxwell_destination_or_head_pos_argument_present": any(("destination" in ln) or ("head_pos" in ln) for ln in mf_lines),
        "meg_positions_frame": cfg["sensor_searchlight"]["distance"],
        "per_listener": heads,
        "n_listeners": len(heads),
        "n_runs_all": int(allruns.shape[0]),
        "max_pairwise_head_origin_distance_all_runs_mm": maxpair(allruns),
        "max_pairwise_distance_between_listener_mean_head_origins_mm": maxpair(means),
        "within_listener_max_pairwise_mm": {s: h["within_listener_max_pairwise_mm"] for s, h in heads.items()},
        "head_origin_in_device_mm_mean_all_runs": allruns.mean(0).tolist(),
        "head_origin_in_device_mm_sd_all_runs": allruns.std(0, ddof=1).tolist(),
        "head_origin_in_device_mm_range_all_runs": (allruns.max(0) - allruns.min(0)).tolist(),
        "run1_only_max_pairwise_head_origin_distance_mm": maxpair(first),
    }
    head_facts["legend_sentence"] = (
        "head positions were not aligned across runs or listeners; the head origin in device coordinates spans up to "
        f"{head_facts['max_pairwise_head_origin_distance_all_runs_mm']:.1f} mm across all {head_facts['n_runs_all']} runs "
        f"({head_facts['max_pairwise_distance_between_listener_mean_head_origins_mm']:.1f} mm between per-listener mean positions)")
    t1 = utc()
    code = Path(__file__).resolve()
    prov = {"script": str(code), "script_md5": md5(code), "start_utc": t0, "end_utc": t1, "host": platform.node(),
            "python": sys.version.split()[0], "workers": 1, "inputs": {k: str(p) for k, p in used.items()},
            "inputs_md5": {k: md5(p) for k, p in used.items()},
            "outputs": {n: str(WORK / n) for n in ("topo_inputs.mat", "fig2e_inputs.mat", "fsavg_ico4_src.mat")}}
    prov["outputs_md5"] = {n: md5(p) for n, p in prov["outputs"].items()}
    out = {"provenance": prov, "checks": checks, "i100_0based": i100, "t100_s": float(times[i100]),
           "topo_times_ms_config": topo_ms, "group_average_formation": head_facts,
           "fig2e": {"cells": CELLS, "methods": METHODS, "rtag": rtag, "ple_sentinel_mm": sentinel}}
    (WORK / "export_inputs.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({"checks": checks, "head": {k: v for k, v in head_facts.items() if k != "per_listener"}}, indent=1))


if __name__ == "__main__":
    main()
