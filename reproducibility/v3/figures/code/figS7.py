"""Supplementary Fig S7 -- HuBERT whole-cortex searchlight maps, all 13 layers (FIGURE_PLAN_FINAL: S7, pattern A;
SYNTHESIS_Q3_v1 S2: all layer maps go in S7). Group t maps of the C4 searchlight for each HuBERT layer model C_Lxx,
crossnobis and correlation distance (real/results/group/theory_c4_maps.npz, group_theory_c4.json), masked at the
cluster-forming t, with cluster outlines. Every plotted value is read at run time."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

import figlib as FL  # noqa: E402

STEM = "FigS7"
LAYOUT = {
    "W": 180.0, "H": 130.0, "left": 9.0, "top": 13.0, "bw": 19.6, "bh": 13.2, "b_gap_h": 0.3, "dist_gap": 1.6,
    "half_gap": 6.5, "row_pitch": 16.6, "txt_dy": 0.1, "hdr_up": 6.2, "view_up": 0.4, "lab_dx": 0.8,
    "cb_h": 1.6, "cb_dy": 2.0, "clip_pct": 99.0, "cb_dy2": 3.0, "cb_inset": 3.0, "key_h": 8.0,
}
DISTS = ("crossnobis", "correlation")


def main():
    F = FL.Fig(STEM, __file__, {"S7": "A"})
    L = LAYOUT
    alpha_cl = FL.cluster_alpha(F, "S7")
    geo = FL.fsavg(F)
    n_total = sum(g["n"] for g in geo.values())
    z = F.npz(FL.GROUP / "theory_c4_maps.npz")
    gj = F.json(FL.GROUP / "group_theory_c4.json")
    layers = sorted({k.split("_t")[0].split("_", 1)[1] for k in z.files if k.startswith("crossnobis_C_L") and k.endswith("_t")})
    win = gj["c4_window_ms"]
    keys = {(d, m): f"{d}/{m}/window_{json.dumps(win)}" for d in DISTS for m in layers}
    assert all(k in gj for k in keys.values())
    tmaps = {(d, m): np.asarray(z[f"{d}_{m}_t"], float) for d in DISTS for m in layers}
    supra = np.concatenate([np.abs(t[np.isfinite(t) & (np.abs(t) >= gj[keys[dm]]["threshold_t"])]) for dm, t in tmaps.items()])
    vmax = float(np.percentile(supra, L["clip_pct"]))
    vmax_all = float(supra.max())
    fig = FL.figure(L["W"], L["H"])
    n_half = int(np.ceil(len(layers) / 2))
    pair_w = 2 * L["bw"] + L["b_gap_h"]
    half_w = 2 * pair_w + L["dist_gap"]
    out = {}
    for hi in range(2):
        x0 = L["left"] + hi * (half_w + L["half_gap"])
        for di, d in enumerate(DISTS):
            xp = x0 + di * (pair_w + L["dist_gap"])
            FL.ftext(fig, xp + pair_w / 2, L["top"] - L["hdr_up"], d, ha="center", va="bottom",
                     fontsize=FL.STYLE["fs_label"], fontweight="bold")
            for k, lab in enumerate(("left", "right")):
                FL.ftext(fig, xp + k * (L["bw"] + L["b_gap_h"]) + L["bw"] / 2, L["top"] - L["view_up"], lab,
                         ha="center", va="bottom", fontsize=FL.STYLE["fs_tick"], color=FL.STYLE["ink2"])
    FL.ftext(fig, L["left"] - L["lab_dx"], L["top"] - L["view_up"], "HuBERT\nlayer", ha="right", va="bottom",
             fontsize=FL.STYLE["fs_tick"], color=FL.STYLE["ink2"])
    for li, m in enumerate(layers):
        hi, ri = divmod(li, n_half)
        x0 = L["left"] + hi * (half_w + L["half_gap"])
        y = L["top"] + ri * L["row_pitch"]
        FL.ftext(fig, x0 - L["lab_dx"], y + L["bh"] / 2, m.replace("C_L", "L"), ha="right", va="center",
                 fontsize=FL.STYLE["fs_label"], fontweight="bold")
        for di, d in enumerate(DISTS):
            res = gj[keys[(d, m)]]
            t = tmaps[(d, m)]
            thr = res["threshold_t"]
            cl = res["clusters"]
            sig = sorted([c for c in cl if c["p_fwer"] < alpha_cl], key=lambda c: -c["n_nodes"])
            largest = max(cl, key=lambda c: c["n_nodes"]) if cl else None
            sets, styles = [], []
            for c in sig:
                sets.append(FL.nodes_mask(c["nodes"], n_total))
                styles.append({"color": FL.STYLE["ink"], "lw": FL.SURF["edge_lw"]})
            if not sig and largest is not None:
                sets.append(FL.nodes_mask(largest["nodes"], n_total))
                styles.append({"color": FL.STYLE["ink"], "ls": FL.SURF["dash"], "lw": FL.SURF["edge_lw"]})
            mask = np.isfinite(t) & (np.abs(t) >= thr)
            xp = x0 + di * (pair_w + L["dist_gap"])
            for k, h in enumerate(("lh", "rh")):
                ax = FL.axes_mm(fig, xp + k * (L["bw"] + L["b_gap_h"]), y, L["bw"], L["bh"])
                FL.brain(ax, h, t, FL.CMAP_DIV, -vmax, vmax, view="lateral", mask=mask, outline_sets=sets,
                         outline_styles=styles)
            if sig:
                c = sig[0]
                p = FL.fmt_p(c["p_fwer"], res["n_signs"])
                txt = f"{c['n_nodes']:,} vertices, p = {p}"
                F.num("S7", txt, [c["n_nodes"], c["p_fwer"]], FL.GROUP / "group_theory_c4.json",
                      f"{keys[(d, m)]}/clusters[largest significant]/n_nodes, p_fwer")
            elif largest is not None:
                p = FL.fmt_p(largest["p_fwer"], res["n_signs"])
                txt = f"largest {largest['n_nodes']:,} vertices, p = {p}"
                F.num("S7", txt, [largest["n_nodes"], largest["p_fwer"]], FL.GROUP / "group_theory_c4.json",
                      f"{keys[(d, m)]}/clusters[largest]/n_nodes, p_fwer")
            else:
                txt = "no cluster"
            FL.ftext(fig, xp + pair_w / 2, y + L["bh"] + L["txt_dy"], txt, ha="center", va="top",
                     fontsize=FL.STYLE["fs_tick"])
            out[f"{d}|{m}"] = {"key": keys[(d, m)], "cluster_forming_t": thr, "n": res["n"], "n_signs": res["n_signs"],
                               "n_significant_clusters": len(sig),
                               "significant_clusters": [{"sign": c["sign"], "n_nodes": c["n_nodes"], "p_fwer": c["p_fwer"]}
                                                        for c in sig],
                               "annotation": txt}
    # colour bar and outline key in the free slot (second half, last row)
    x2 = L["left"] + half_w + L["half_gap"]
    yb = L["top"] + (n_half - 1) * L["row_pitch"] + L["cb_dy"]
    ax_k = FL.axes_mm(fig, x2, yb, pair_w, L["key_h"])
    ax_k.axis("off")
    hk = [Line2D([], [], color=FL.STYLE["ink"], lw=FL.SURF["edge_lw"], label=f"cluster, FWER p < {alpha_cl:g}"),
          Line2D([], [], color=FL.STYLE["ink"], lw=FL.SURF["edge_lw"], ls=FL.SURF["dash"],
                 label="largest cluster, if\nnone below that")]
    ax_k.legend(handles=hk, loc="upper left", fontsize=FL.STYLE["fs_tick"], handlelength=2.0, borderaxespad=0)
    cax = FL.axes_mm(fig, x2 + pair_w + L["dist_gap"] + L["cb_inset"], yb + L["cb_dy2"], pair_w - 2 * L["cb_inset"],
                     L["cb_h"])
    tk = [-np.floor(vmax), 0, np.floor(vmax)]
    FL.cbar(fig, cax, FL.scalar_mappable(FL.CMAP_DIV, -vmax, vmax), "t", ticks=tk, orientation="horizontal",
            extend="both")
    F.num("S7", "/".join(FL.minus(f"{v:g}") for v in tk), [vmax, vmax_all], FL.GROUP / "theory_c4_maps.npz",
          f"colour limit = {L['clip_pct']:g}th percentile of |t| over all supra-threshold vertices of the "
          f"{len(tmaps)} maps (<distance>_C_Lxx_t); larger |t| shown at the end colour (maximum also recorded); "
          "ticks = floor")
    n_sig = {d: sum(out[f"{d}|{m}"]["n_significant_clusters"] > 0 for m in layers) for d in DISTS}
    F.panel("S7", plotted=f"Group t maps of the C4 RSA searchlight for each HuBERT layer model ({layers[0]}-{layers[-1]}), crossnobis "
                          "and correlation distance, on the inflated fsaverage cortex (left and right lateral views). "
                          f"C4 map = mean partial rho over the analysis windows fully inside {win[0]}–{win[1]} ms "
                          "(DESIGN_REAL C4). Surface faces with fewer than "
                          f"{FL.SURF['face_min_vertices']} vertices at or above the cluster-forming |t| are grey (see rendering).",
            text_under_each_pair="size of the largest significant cluster and its p; where none is significant, the "
                                 "largest cluster and its p. Every significant cluster is outlined; further significant "
                                 "clusters are not annotated in the figure (the earlier '(+k)' suffix is removed) and are "
                                 "listed here",
            maps_with_more_than_one_significant_cluster={k: v["significant_clusters"] for k, v in out.items()
                                                         if v["n_significant_clusters"] > 1},
            test=gj[keys[("crossnobis", layers[0])]].get("test"),
            layers_with_a_significant_cluster=n_sig, maps=out, colour_scale={"t": [-vmax, vmax], "max_abs_t": vmax_all,
                                                         "rule": f"{L['clip_pct']:g}th percentile of supra-threshold |t|; beyond it the end colour"},
            encodings={"solid outline": f"cluster with two-sided sign-flip cluster-mass FWER p < {alpha_cl:g}",
                       "dashed outline": "where no cluster reaches that level: the largest cluster"},
            source="real/results/group/theory_c4_maps.npz (<distance>_C_Lxx_t); group_theory_c4.json (clusters)",
            rendering=f"{FL.RENDER_RULE}; "
                      f"rasterised at {FL.STYLE['dpi_raster']} dpi "
                      "inside the PDF")
    F.save(fig)


if __name__ == "__main__":
    main()
