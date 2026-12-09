#!/usr/bin/env python3
# chk_fig4c_m14.py -- EXEC-PIPE 2026-12-09: N = 14 copy of figures/chk_fig/code/chk_fig4c.py (md5 a919969b9f87f9d2975460db2364c875); substitutions in figures/v4/code_m14/COPIES.json.
"""CHK-FIG: Fig 4c facts, independently.

(1) Stored cluster result (real/results/group/group_sensor_sl.json, grad/A1/H1): number of significant
    clusters, p, gradiometers, complete pair sites, MNE Vectorview selections per site.
(2) Own re-implementation of the two-sided exhaustive sign-flip cluster-mass test from the per-listener
    searchlight maps (real/results/subjects/<S>_sensorextras.npz ssl__grad__A1, mean over the A1 windows),
    40 mm adjacency on device positions; compare clusters, p and the group-mean map with the stored ones.
(3) Compare with the MATLAB stage (work/fig4c_values.mat, out/fig4c_proto.json).
Writes $V/figures/chk_fig/out/chk_fig4c.json
"""
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import scipy.io as sio
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.stats import t as student_t

R = Path(__import__("os").environ["RSA_MEEG_ROOT"])
V = R / "revision_20261204_v3"
M = V / "figures" / "matlab_v4"
OUT = V / "figures" / "chk_fig" / "out_m14"


def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    import mne
    t0 = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    cfg = json.loads((V / "real_meg14/config_real_meg14.json").read_text())
    subs = cfg["cohorts"]["meg_sensor"]
    res = {}
    inputs = {}
    sl_p = V / "real_meg14/results/group/group_sensor_sl.json"
    inputs["group_sensor_sl"] = str(sl_p)
    sl = json.loads(sl_p.read_text())["grad/A1/H1"]
    alpha = 0.05
    cfgA = json.loads((V / "figures/inputs/config_A.json").read_text())
    alpha = float(cfgA["stats"]["alpha"]["value"])
    res["alpha_config_A"] = alpha
    sig = [c for c in sl["clusters"] if c["p_fwer"] < alpha]
    res["stored"] = {"n_clusters": len(sl["clusters"]), "n_significant": len(sig),
                     "p_values": [c["p_fwer"] for c in sl["clusters"]],
                     "p_times_n_signs": [c["p_fwer"] * sl["n_signs"] for c in sl["clusters"]],
                     "n_nodes": [c["n_nodes"] for c in sl["clusters"]], "signs": [c["sign"] for c in sl["clusters"]],
                     "window_ms": sl["window_ms"], "n": sl["n"], "n_signs": sl["n_signs"], "threshold_t": sl["threshold_t"]}
    # channel names / positions from a per-listener file
    X, chs, poss = [], None, []
    for s in subs:
        p = V / "real_meg14/results/subjects" / f"{s}_sensorextras.npz"
        pj = p.with_suffix(".json")
        inputs[f"{s}_sensorextras"] = str(p)
        Z = np.load(p, allow_pickle=False)
        meta = json.loads(pj.read_text())["meta"]
        iw = meta["model_windows_in_subset"]["A1"]
        wins = [meta["searchlight_windows"][k] for k in iw]
        ch = [str(c) for c in Z["ch__grad"]]
        if chs is None:
            chs = ch
            res["A1_windows_ms"] = wins
        assert ch == chs
        X.append(np.asarray(Z["ssl__grad__A1"], float)[:, iw].mean(1))
        poss.append(np.asarray(Z["pos_mm__grad"], float))
    X = np.stack(X)
    pos = np.mean(poss, 0)
    N = X.shape[0]
    # own t and cluster test
    mean = X.mean(0)
    sd = X.std(0, ddof=1)
    tobs = mean / (sd / np.sqrt(N))
    thr = student_t.ppf(1 - 0.05 / 2, N - 1)
    d = np.linalg.norm(pos[:, None] - pos[None], axis=-1)
    A = csr_matrix((d <= 40.0) & ~np.eye(len(chs), dtype=bool))

    def clusters(t):
        out = []
        for sgn in (1, -1):
            idx = np.flatnonzero(sgn * t > thr)
            if idx.size == 0:
                continue
            nc, lab = connected_components(A[idx][:, idx], directed=False)
            for c in range(nc):
                out.append((sgn, idx[lab == c], float(t[idx[lab == c]].sum())))
        return out

    obs = clusters(tobs)
    nulls = []
    for k in range(2 ** N):
        sg = np.array([(-1.0 if (k >> i) & 1 else 1.0) for i in range(N)])
        Xs = X * sg[:, None]
        m = Xs.mean(0)
        t = m / (Xs.std(0, ddof=1) / np.sqrt(N))
        nulls.append(max([abs(c[2]) for c in clusters(t)], default=0.0))
    nulls = np.array(nulls)
    mine = sorted([dict(sign=int(s), n=int(ix.size), nodes=sorted(ix.tolist()), mass=m,
                        p=float(np.mean(nulls >= abs(m) - 1e-9))) for s, ix, m in obs], key=lambda c: c["p"])
    res["mine"] = {"threshold_t": float(thr), "clusters": [{k: v for k, v in c.items() if k != "nodes"} for c in mine]}
    st0 = sl["clusters"][0]
    res["mine_vs_stored_cluster1_same_nodes"] = sorted(st0["nodes"]) == mine[0]["nodes"]
    res["mine_vs_stored_cluster1_p_equal"] = abs(st0["p_fwer"] - mine[0]["p"]) < 1e-12
    # stored group mean / t vs mine
    z = np.load(V / "real_meg14/results/group/sensor_searchlight_and_topo.npz", allow_pickle=False)
    inputs["sensor_searchlight_and_topo"] = str(V / "real_meg14/results/group/sensor_searchlight_and_topo.npz")
    res["stored_mean_vs_mine_maxabs"] = float(np.max(np.abs(np.asarray(z["ssl__grad__A1_H1__mean"], float) - mean)))
    res["stored_t_vs_mine_maxabs"] = float(np.max(np.abs(np.asarray(z["ssl__grad__A1_H1__t"], float) - tobs)))
    res["mean_range"] = [float(mean.min()), float(mean.max())]
    # sites and selections of the significant cluster (stored nodes)
    nodes = sorted(set().union(*[set(c["nodes"]) for c in sig]))
    names = [chs[i] for i in nodes]
    stems = sorted(set(n[:-1] for n in names))
    complete = [s for s in stems if (s + "2") in names and (s + "3") in names]
    res["cluster_gradiometers"] = len(names)
    res["cluster_sites"] = len(stems)
    res["cluster_complete_pair_sites"] = len(complete)
    sel_names = ["Left-temporal", "Right-temporal", "Left-parietal", "Right-parietal", "Left-occipital",
                 "Right-occipital", "Left-frontal", "Right-frontal"]
    selmap = {}
    for sn in sel_names:
        chans = [c.replace(" ", "") for c in mne.read_vectorview_selection(sn)]
        selmap[sn] = set(chans)
    per_site = {}
    for s in stems:
        member = [sn for sn in sel_names if (s + "2") in selmap[sn] or (s + "3") in selmap[sn]]
        per_site[s] = member
    counts = {}
    for s, mem in per_site.items():
        key = "+".join(mem) if mem else "none"
        counts[key] = counts.get(key, 0) + 1
    res["cluster_sites_per_selection"] = counts
    res["cluster_grads_per_selection"] = {sn: sum(1 for n in names if n in selmap[sn]) for sn in sel_names}
    res["n_sites_in_more_than_one_selection"] = sum(1 for m in per_site.values() if len(m) > 1)
    # midline
    site_x = {n[:-1]: pos[chs.index(n), 0] for n in names}
    res["cluster_sites_right_of_midline_x_gt_0"] = int(sum(1 for s in stems if site_x[s] > 0))
    res["cluster_sites_left_x_lt_0"] = sorted([s for s in stems if site_x[s] < 0])
    imax = int(np.argmax(tobs))
    res["t_peak_channel"] = chs[imax]
    res["t_peak_value"] = float(tobs[imax])
    res["t_peak_channel_selection"] = [sn for sn in sel_names if chs[imax] in selmap[sn]]
    pair_partner = chs[imax][:-1] + ("3" if chs[imax].endswith("2") else "2")
    res["t_peak_pair_partner_t"] = float(tobs[chs.index(pair_partner)])
    # pair values identical
    stems_all = []
    for c in chs:
        if c[:-1] not in stems_all:
            stems_all.append(c[:-1])
    p1 = np.array([chs.index(s + "2") for s in stems_all]); p2 = np.array([chs.index(s + "3") for s in stems_all])
    res["pair_values_identical"] = bool(np.array_equal(mean[p1], mean[p2]))
    vsite = mean[p1]
    # MATLAB stage
    fv = M / "work_m14/fig4c_values.mat"
    inputs["matlab_fig4c_values"] = str(fv)
    D = sio.loadmat(fv, squeeze_me=True, struct_as_record=False)
    o = D["vals"].ssl
    mv = np.asarray(o.values, float).ravel()
    mhl = np.asarray(o.highlight, bool).ravel()
    lab = [str(x) for x in np.atleast_1d(o.label)]
    assert lab == stems_all
    res["matlab_values_vs_mine_maxabs"] = float(np.max(np.abs(mv - vsite)))
    my_hl = np.array([s in complete or s in stems for s in stems_all])
    res["matlab_highlight_equals_cluster_sites"] = bool(np.array_equal(mhl, my_hl))
    res["matlab_n_highlight"] = int(mhl.sum())
    res["matlab_clim"] = np.asarray(o.clim, float).ravel().tolist()
    res["expected_clim"] = [-float(np.max(np.abs(vsite))), float(np.max(np.abs(vsite)))]
    res["matlab_grid_range"] = np.asarray(o.grid_range, float).ravel().tolist()
    res["data_range_sites"] = [float(vsite.min()), float(vsite.max())]
    J = json.loads((M / "out_m14/fig4c_proto.json").read_text())
    res["fig4c_json_checks"] = J.get("checks")
    np.savez(OUT / "chk_fig4c_values.npz", vsite=vsite, stems=np.array(stems_all), hl=my_hl, pos_site=pos[p1])
    code = Path(__file__).resolve()
    res["provenance"] = {"script": str(code), "script_md5": md5(code), "start_utc": t0,
                         "end_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                         "inputs_md5": {k: md5(p) for k, p in inputs.items()}, "mne": mne.__version__}
    (OUT / "chk_fig4c.json").write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps({k: v for k, v in res.items() if k != "provenance"}, indent=1, default=str))


if __name__ == "__main__":
    main()
