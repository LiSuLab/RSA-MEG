#!/usr/bin/env python3
"""CHK-FIG: Fig 2e data facts, recomputed from the per-realisation run files and the null files.

For MEG and EEG, cells HG-15/STG-15 x uniform/pure pattern (E2, MNE), methods U1, M1, M2, M2d (radius 20 mm):
  * M2 peak error of every realisation: own Dijkstra geodesic on fsaverage ?h.white (full resolution) from the
    stored patch union (group.npz patchfs_<mod>_<pk>) to the M2 group-map peak; 0 inside the patch; sentinel if
    the peak is in the other hemisphere. Lower-median realisation (ties -> lowest r) = selected.
  * selected maps in fig2d_maps_<mod>.npz == run file g|MNE|<m>|20 of the selected realisation.
  * thresholds recomputed: 0.95 quantile (numpy linear) of max|MNE|<m>|20 over the calibration null files.
  * truth: fig2d npz '<cell>|truth' == group.npz truth_<mod>_MNE_<pk> == (psfmean >= 0.5 max) | patch union.
  * ratio = map / threshold; per tile (lh) n >= 1, max, argmax; compare with MATLAB inputs (work/fig2e_inputs.mat).
Writes $V/figures/chk_fig/out/chk_fig2e.json and chk_fig2e_ratios.npz (for the pixel checks).
"""
import hashlib
import json
import time
from pathlib import Path

import nibabel as nib
import numpy as np
import scipy.io as sio
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

R = Path(__import__("os").environ["RSA_MEEG_ROOT"])
V = R / "revision_20261204_v3"
M = V / "figures" / "matlab_v4"
OUT = V / "figures" / "chk_fig" / "out"
SURF = R / "subjects" / "fsaverage" / "surf"
CELLS = ["HG_15|uniform|E2", "HG_15|pure_pattern|E2", "STG_15|uniform|E2", "STG_15|pure_pattern|E2"]
METHODS = ["U1", "M1", "M2", "M2d"]


def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def mesh_graph(rr, tri):
    e = np.vstack([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]])
    e = np.unique(np.sort(e, 1), axis=0)
    w = np.linalg.norm(rr[e[:, 0]] - rr[e[:, 1]], axis=1)
    n = rr.shape[0]
    return coo_matrix((w, (e[:, 0], e[:, 1])), shape=(n, n)).tocsr()


def main():
    t0 = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    sc = json.loads((V / "sim/code/sim_config.json").read_text())
    SENT = float(sc["outcomes"]["ple_cross_hemisphere_geodesic_mm"])
    G = np.load(V / "sim/cache/group.npz", allow_pickle=False)
    inputs = {"group_npz": str(V / "sim/cache/group.npz")}
    graphs = {}
    for h in ("lh", "rh"):
        rr, tri = nib.freesurfer.read_geometry(str(SURF / f"{h}.white"))
        graphs[h] = mesh_graph(rr, tri)
        inputs[f"{h}.white"] = str(SURF / f"{h}.white")
    res = {"sentinel_mm": SENT}
    ratios_out = {}
    for mod in ("meg", "eeg"):
        mj = json.loads((V / f"sim/results/fig2d_maps_{mod}.json").read_text())
        mzp = V / f"sim/results/fig2d_maps_{mod}.npz"
        mz = np.load(mzp, allow_pickle=False)
        inputs[f"fig2d_{mod}"] = str(mzp)
        thj = json.loads((V / f"sim/results/thresholds_{mod}.json").read_text())
        # thresholds recomputed from the null calibration files
        thr_mine = {}
        for m in METHODS:
            key = f"MNE|{m}|20"
            if key in (thj.get("round2_keys") or []):
                files = thj["calibration_files_round2"]
            else:
                files = thj["calibration_files"]
            vals = [float(np.load(V / "sim/null" / mod / f, allow_pickle=False)[f"max|{key}"].ravel()[0]) for f in files]
            thr_mine[m] = {"n_null": len(vals), "q95": float(np.quantile(vals, 0.95)),
                           "stored": float(thj["thresholds"][key]),
                           "fig2d_json": float(mj["cells"][CELLS[0]]["thresholds"][m])}
            thr_mine[m]["rel_diff"] = abs(thr_mine[m]["q95"] - thr_mine[m]["stored"]) / thr_mine[m]["stored"]
        res[f"{mod}_thresholds"] = thr_mine
        cells = {}
        for c in CELLS:
            site_rad, code, lev = c.split("|")
            site, rad = site_rad.split("_")
            pk = site_rad
            ck = f"{mod}_{code}_{site}_{rad}_{lev}"
            rdir = V / "sim/runs" / mod / ck
            files = sorted(rdir.glob("r*.npz"))
            assert [str(f) for f in files] == mj["cells"][c]["files"], (mod, c)
            patch = np.asarray(G[f"patchfs_{mod}_{pk}"], int)
            # own geodesic distance from the patch (full-resolution white, per hemisphere)
            dgeo = np.full(5124, SENT)
            for hi, h in enumerate(("lh", "rh")):
                ph = patch[(patch >= hi * 2562) & (patch < (hi + 1) * 2562)] - hi * 2562
                if ph.size == 0:
                    continue
                d = dijkstra(graphs[h], directed=False, indices=ph, min_only=True)
                dgeo[hi * 2562:(hi + 1) * 2562] = d[:2562]
            stored_dgeo = np.asarray(G[f"dist_geo_{mod}_{pk}"], float)
            ples, rs, peaks = [], [], []
            pset = set(patch.tolist())
            for f in files:
                d = np.load(f, allow_pickle=False)
                task = json.loads(str(d["meta|task"]))
                g = np.asarray(d["g|MNE|M2|20"], float)
                pkv = int(np.argmax(g))
                ples.append(0.0 if pkv in pset else float(dgeo[pkv]))
                rs.append(int(task["r"]))
                peaks.append(pkv)
            srt = np.sort(ples)
            med = float(srt[(len(srt) - 1) // 2])
            rsel = min(r for r, v in zip(rs, ples) if v == med)
            stored_all = np.asarray(mj["cells"][c]["M2_ple_geo_mm_all"], float)
            fin = stored_all < SENT
            info = {"n_realisations": len(files), "selected_r_mine": rsel, "selected_r_stored": mj["cells"][c]["selected_r"],
                    "median_M2_ple_mine_mm": med, "median_M2_ple_stored_mm": mj["cells"][c]["selected_M2_ple_geo_mm"],
                    "label_mine": "contralateral" if med >= SENT else f"{med:.0f} mm",
                    "n_contralateral": int(np.sum(np.array(ples) >= SENT)),
                    "ple_mine_vs_stored_maxabs_ipsi_mm": float(np.max(np.abs(np.array(ples)[fin] - stored_all[fin]))) if fin.any() else None,
                    "ple_contralateral_sets_equal": bool(np.array_equal(np.array(ples) >= SENT, ~fin)),
                    "own_vs_stored_dist_geo_maxabs_mm_same_hemi": float(np.max(np.abs(dgeo[dgeo < SENT] - stored_dgeo[dgeo < SENT]))),
                    "selected_peak_vertex": peaks[rs.index(rsel)],
                    "selected_peak_hemi": "lh" if peaks[rs.index(rsel)] < 2562 else "rh"}
            dsel = np.load(files[rs.index(rsel)], allow_pickle=False)
            # truth
            tr = np.asarray(mz[f"{c}|truth"], bool)
            tr_g = np.asarray(G[f"truth_{mod}_MNE_{pk}"], bool)
            psf = np.asarray(G[f"psfmean_{mod}_MNE_{pk}"], float)
            tr_re = psf >= 0.5 * psf.max()
            tr_re[patch] = True
            info["truth_equals_group_npz"] = bool(np.array_equal(tr, tr_g))
            info["truth_equals_recomputed_halfmax_union_patch"] = bool(np.array_equal(tr, tr_re))
            info["truth_n_lh_rh"] = [int(tr[:2562].sum()), int(tr[2562:].sum())]
            meth = {}
            for m in METHODS:
                sel = np.asarray(mz[f"{c}|selected|{m}"], float)
                run = np.asarray(dsel[f"g|MNE|{m}|20"], float)
                ratio = sel / thr_mine[m]["stored"]
                ratios_out[f"{mod}|{c}|{m}"] = ratio
                meth[m] = {"selected_equals_run_file_maxabs": float(np.max(np.abs(sel - run))),
                           "n_ge1_lh": int(np.sum(ratio[:2562] >= 1)), "n_ge1_all": int(np.sum(ratio >= 1)),
                           "max_lh": float(ratio[:2562].max()), "max_all": float(ratio.max()),
                           "argmax_all_hemi": "lh" if int(np.argmax(ratio)) < 2562 else "rh",
                           "frac_lh_gt0": float(np.mean(ratio[:2562] > 0))}
            info["methods"] = meth
            ratios_out[f"{mod}|{c}|truth"] = tr.astype(float)
            cells[c] = info
        res[f"{mod}_cells"] = cells
        allr = np.array([ratios_out[f"{mod}|{c}|{m}"] for c in CELLS for m in METHODS])
        res[f"{mod}_vmax_all_maps"] = float(allr.max())
        res[f"{mod}_vmax_lh_only"] = float(allr[:, :2562].max())
        # MATLAB inputs (exported .mat) vs mine
        F = sio.loadmat(M / "work/fig2e_inputs.mat", squeeze_me=True)
        inputs["matlab_fig2e_inputs"] = str(M / "work/fig2e_inputs.mat")
        selm = np.asarray(F[f"{mod}_selected"], float)
        thrm = np.asarray(F[f"{mod}_thr"], float)
        trm = np.asarray(F[f"{mod}_truth"], bool)
        plem = np.asarray(F[f"{mod}_ple_M2_geo_mm"], float)
        d1 = max(float(np.max(np.abs(selm[i, j] / thrm[i, j] - ratios_out[f"{mod}|{c}|{m}"])))
                 for i, c in enumerate(CELLS) for j, m in enumerate(METHODS))
        res[f"{mod}_matlab_ratio_vs_mine_maxabs"] = d1
        res[f"{mod}_matlab_truth_equal"] = bool(all(np.array_equal(trm[i], ratios_out[f"{mod}|{c}|truth"] > 0.5) for i, c in enumerate(CELLS)))
        res[f"{mod}_matlab_ple_labels"] = plem.tolist()
        Jm = json.loads((M / f"out/fig2e_proto_{mod}.json").read_text())
        res[f"{mod}_matlab_vmax"] = Jm.get("vmax")
        res[f"{mod}_matlab_tiles"] = Jm.get("tiles")
    np.savez_compressed(OUT / "chk_fig2e_ratios.npz", **{k.replace("|", "__"): v for k, v in ratios_out.items()})
    code = Path(__file__).resolve()
    res["provenance"] = {"script": str(code), "script_md5": md5(code), "start_utc": t0,
                         "end_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                         "inputs_md5": {k: md5(p) for k, p in inputs.items()}}
    (OUT / "chk_fig2e.json").write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps({k: v for k, v in res.items() if k != "provenance"}, indent=1, default=str))


if __name__ == "__main__":
    main()
