#!/usr/bin/env python3
"""CHK-FIG round 2: Fig 1d after the rework, against my round-1 recomputation from the upstream per-listener files.
(1) upstream inputs unchanged (md5 now vs the md5 recorded by chk_fig1d.py in round 1);
(2) MATLAB values (work/fig1d_values.mat): grad == my mean of per-listener pair RMS, variant == my RMS of the grand
    average, mag, EEG; labels; colour limits; interpolation grid inside the data range;
(3) the lossless raster of each panel (work/rasters/fig1d_*__<panel>.png) holds my colour-table colour of every MATLAB
    grid value (my own LUT from the figlib hex stops; index floor((v - c0) / (c1 - c0) * 256)); white outside;
(4) out/fig1d_proto.json: colour limits, definitions, head-position sentence numbers vs my chk_maxwell.json.
Writes $V/figures/chk_fig/out_r2/chk_r2_fig1d.json"""
import hashlib
import json
from pathlib import Path

import numpy as np
import scipy.io as sio
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image

R = Path(__import__("os").environ["RSA_MEEG_ROOT"])
V = R / "revision_20261204_v3"
M = V / "figures" / "matlab_v4"
C = V / "figures" / "chk_fig"
SEQ = ["#f4f9ff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e", "#08264f"]
DIV = ["#0e3d7e", "#1b64be", "#519ced", "#b6d5f8", "#efefef", "#f7c1c1", "#f07a7a", "#d42f30", "#8f1b1c"]


def lut(stops):
    return np.round(LinearSegmentedColormap.from_list("x", stops, N=256)(np.linspace(0, 1, 256))[:, :3] * 255).astype(int)


def md5(p):
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


def main():
    r1 = json.loads((C / "out_r1/chk_fig1d.json").read_text())
    mine = np.load(C / "out_r1/chk_fig1d_values.npz")
    res = {}
    # (1) upstream inputs unchanged
    changed = {}
    for k, p in r1["provenance"]["inputs_md5"].items():
        if k.startswith("matlab"):
            continue
        S = k.split("_")[0]
        kind = k.split("_", 1)[1]
        f = V / "real/cache" / f"{S}_epochs.npz" if kind == "epochs" else V / "real/results/subjects" / f"{S}_sensorextras.npz"
        if not f.exists():
            changed[k] = "missing at expected path " + str(f)
            continue
        if md5(f) != p:
            changed[k] = "md5 differs"
    res["upstream_inputs_checked"] = len([k for k in r1["provenance"]["inputs_md5"] if not k.startswith("matlab")])
    res["upstream_inputs_changed"] = changed
    # (2) MATLAB values
    D = sio.loadmat(M / "work/fig1d_values.mat", squeeze_me=True, struct_as_record=False)["vals"]
    stems = [str(s) for s in mine["stems"]]
    want = {"grad": (mine["mean_of_rms"], stems, "seq"), "mag": (mine["mag"], [str(s) for s in mine["ch_mag"]], "div"),
            "eeg": (mine["eeg"], [str(s) for s in mine["ch_eeg"]], "div"),
            "grad_variant_rms_of_grand_average": (mine["rms_of_ga"], stems, "seq")}
    cmp = {}
    for key, (mv, labs, kind) in want.items():
        o = getattr(D, key)
        v = np.asarray(o.values, float).ravel()
        lab = [str(x) for x in np.atleast_1d(o.label)]
        clim = np.asarray(o.clim, float).ravel()
        exp_clim = [0.0, float(mv.max())] if kind == "seq" else [-float(np.abs(mv).max()), float(np.abs(mv).max())]
        gr = np.asarray(o.grid_range, float).ravel()
        Zi = np.asarray(o.Zi, float)
        c = {"labels_equal": lab == labs, "n": int(v.size), "max_rel_diff_vs_mine": float(np.max(np.abs(v - mv)) / np.max(np.abs(mv))),
             "matlab_clim": clim.tolist(), "expected_clim": exp_clim,
             "clim_rel_diff": float(np.max(np.abs(np.array(exp_clim) - clim)) / np.max(np.abs(clim))),
             "grid_range": gr.tolist(), "data_range_mine": [float(mv.min()), float(mv.max())],
             "grid_within_data_range": bool(gr[0] >= mv.min() - 1e-6 * np.abs(mv).max() and gr[1] <= mv.max() + 1e-6 * np.abs(mv).max())}
        if key == "grad":
            c["max_abs_diff_vs_rms_of_ga_fT_cm"] = float(np.max(np.abs(v - mine["rms_of_ga"])))
        # (3) raster vs MATLAB grid through my LUT
        stem = "fig1d_grad_variant_rms_of_grand_average" if key.startswith("grad_variant") else "fig1d_proto"
        panel = "grad" if key.startswith("grad") else key
        rf = M / "work/rasters" / f"{stem}__{panel}.png"
        im = np.asarray(Image.open(rf).convert("RGB"), int)
        L = lut(SEQ if kind == "seq" else DIV)
        fin = np.isfinite(Zi)
        idx = np.clip(np.floor((Zi - clim[0]) / (clim[1] - clim[0]) * 256), 0, 255).astype(int)
        res_or = {}
        for tag, img in (("row0_top_is_max_y", im[::-1]), ("row0_top_is_min_y", im)):
            if img.shape[:2] != Zi.shape:
                res_or[tag] = "shape mismatch"
                continue
            d = np.abs(img[fin] - L[idx[fin]]).max(1)
            res_or[tag] = {"max_rgb_diff_inside": int(d.max()), "frac_exact_inside": float(np.mean(d == 0)),
                           "frac_within_1": float(np.mean(d <= 1)), "outside_all_white": bool(np.all(img[~fin] == 255))}
        c["raster"] = {"file": rf.name, "md5": md5(rf), "shape": list(im.shape[:2]), "grid_shape": list(Zi.shape),
                       "yi_increasing": bool(np.all(np.diff(np.asarray(o.yi, float).ravel()) > 0)), "vs_grid_via_my_lut": res_or}
        cmp[key] = c
    res["matlab_compare"] = cmp
    # (4) json
    J = json.loads((M / "out/fig1d_proto.json").read_text())
    res["json_colour_limits"] = J.get("colour_limits")
    res["json_definitions"] = J.get("definitions")
    hp = J["checks"]["head_positions"]
    mx = json.loads((C / "out_r1/chk_maxwell.json").read_text())
    res["head_positions"] = {"json": hp, "mine_all_runs_mm": mx["all_runs_max_pairwise_head_origin_mm"],
                             "mine_listener_means_mm": mx["per_listener_mean_max_pairwise_mm"],
                             "mine_run1_mm": mx["run1_max_pairwise_head_origin_mm"], "mine_n_runs": mx["n_runs_total"],
                             "all_runs_diff_mm": abs(hp["max_pairwise_head_origin_distance_all_runs_mm"] - mx["all_runs_max_pairwise_head_origin_mm"]),
                             "means_diff_mm": abs(hp["max_pairwise_distance_between_listener_mean_head_origins_mm"] - mx["per_listener_mean_max_pairwise_mm"])}
    code = Path(__file__).resolve()
    res["provenance"] = {"script": str(code), "script_md5": md5(code), "fig1d_values_md5": md5(M / "work/fig1d_values.mat"),
                         "fig1d_json_md5": md5(M / "out/fig1d_proto.json")}
    (C / "out_r2").mkdir(exist_ok=True)
    (C / "out_r2/chk_r2_fig1d.json").write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps({k: v for k, v in res.items() if k not in ("json_definitions",)}, indent=1, default=str))


if __name__ == "__main__":
    main()
