"""Fig 6 -- story data, whole cortex (FIGURE_PLAN_FINAL md5 099e0a83..., C-ORCH 1):
a A whole-cortex maps: RSA searchlight for A1, B1 and A1-B1 (C4_maps.npz crossnobis_*); regression map for A1 and B1
(srcregr_maps.npz; there is no A1-B1 regression map and none is computed); ROI cross-talk (CTF) maps for HG and STG as
a separate row (group_ctf_maps.npz, keyed by ROI). b I C8 leakage-prediction fits with 95 % CIs.
Every plotted value is read from v3 result files at run time; annotated numbers go through Fig.num()."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

import figlib as FL  # noqa: E402

STEM = "Fig6"
LAYOUT = {
    "W": 180.0, "H": 113.0, "letter_x": 0.5,
    "a_left": 14.0, "a_top": 10.0, "bw": 27.0, "bh": 18.0, "b_gap_h": 0.5, "blk_gap": 5.0, "row_pitch": 23.5,
    "ctf_gap": 6.0, "txt_dy": 0.3, "hdr_dy": 1.0, "row_lab_dx": 1.0, "cb_w": 1.6, "cb_h": 16.0,
    "b_left": 152.0, "b_top": 14.0, "b_w": 19.0, "b_h": 40.0, "ms": 3.0, "elw": 0.8, "pb_dx": 1.0,
    "b_title_up": 2.0,
    "ctf_cb_top_dy": 1.5, "key_dx": 2.5, "b_lab_w": 16.0, "view_dy": 0.3, "hdr_up": 3.6, "cb_pitch": 13.0,
}
VIEWS = ("lh", "rh")
HYP_NAME = {"H_early": "early auditory", "H_assoc": "association", "H_lang": "language", "H_distr": "distributed"}


def cluster_sets(res, alpha_cl, n_total):
    cl = res["clusters"]
    sig = [c for c in cl if c["p_fwer"] < alpha_cl]
    nonsig = [c for c in cl if c["p_fwer"] >= alpha_cl]
    largest_ns = max(nonsig, key=lambda c: c["n_nodes"]) if (nonsig and not sig) else None
    sets, styles = [], []
    for c in sig:
        sets.append(FL.nodes_mask(c["nodes"], n_total))
        styles.append({"color": FL.STYLE["ink"], "lw": FL.SURF["edge_lw"]})
    if largest_ns is not None:
        sets.append(FL.nodes_mask(largest_ns["nodes"], n_total))
        styles.append({"color": FL.STYLE["ink"], "ls": FL.SURF["dash"], "lw": FL.SURF["edge_lw"]})
    return sig, largest_ns, sets, styles


def draw_pair(fig, x, y, L, values, cmap, vmin, vmax, mask, sets, styles):
    for k, h in enumerate(VIEWS):
        ax = FL.axes_mm(fig, x + k * (L["bw"] + L["b_gap_h"]), y, L["bw"], L["bh"])
        FL.brain(ax, h, values, cmap, vmin, vmax, view="lateral", mask=mask, outline_sets=sets, outline_styles=styles)


def cluster_text(F, panel, sig, largest_ns, res, src, key):
    parts = []
    for c in sig:
        p = FL.fmt_p(c["p_fwer"], res["n_signs"])
        parts.append(f"cluster {c['n_nodes']} vertices, p = {p}")
        F.num(panel, f"{c['n_nodes']}; p = {p}", [c["n_nodes"], c["p_fwer"]], src, f"{key}/clusters[sig]/n_nodes, p_fwer")
    if largest_ns is not None and not sig:
        p = FL.fmt_p(largest_ns["p_fwer"], res["n_signs"])
        parts.append(f"largest cluster {largest_ns['n_nodes']} vertices, p = {p}")
        F.num(panel, f"{largest_ns['n_nodes']}; p = {p}", [largest_ns["n_nodes"], largest_ns["p_fwer"]], src,
              f"{key}/clusters[largest]/n_nodes, p_fwer")
    return "; ".join(parts)


def panel_a(fig, F, L, alpha_cl):
    geo = FL.fsavg(F)
    n_total = sum(g["n"] for g in geo.values())
    c4 = F.npz(FL.GROUP / "C4_maps.npz")
    c4j = F.json(FL.GROUP / "group_c4.json")
    rg = F.npz(FL.GROUP / "srcregr_maps.npz")
    rgj = F.json(FL.GROUP / "group_srcregr.json")
    ctf = F.npz(FL.GROUP / "group_ctf_maps.npz")
    win = [k for k in c4j if k.startswith("crossnobis/A1/window_")][0].split("/")[-1]
    import json as _json
    wl = _json.loads(win.split("_", 1)[1])
    win_ms = f"{wl[0]}–{wl[1]}"
    rsa_rows = ["A1", "B1", "A1_minus_B1"]
    reg_rows = [m for m in ("A1", "B1") if f"{m}_t" in rg.files]
    maps = {}
    for m in rsa_rows:
        maps[("rsa", m)] = (np.asarray(c4[f"crossnobis_{m}_t"], float), c4j[f"crossnobis/{m}/{win}"],
                            FL.GROUP / "group_c4.json", f"crossnobis/{m}/{win}", None,
                            np.asarray(c4[f"crossnobis_{m}_mean"], float))
    valid = np.asarray(rg["valid_all"], bool)
    for m in reg_rows:
        maps[("reg", m)] = (np.asarray(rg[f"{m}_t"], float), rgj[f"{m}/{win}"], FL.GROUP / "group_srcregr.json",
                            f"{m}/{win}", valid, np.asarray(rg[f"{m}_mean"], float))

    def shown_mask(v):
        t, res, _, _, vmask, mu = v
        mk = np.isfinite(t) & np.isfinite(mu) & (np.abs(t) >= res["threshold_t"])
        if vmask is not None:
            mk &= vmask
        assert np.all(np.sign(mu[mk]) == np.sign(t[mk]))
        return mk

    vmax = {blk: float(max(np.max(np.abs(v[5][shown_mask(v)])) for k, v in maps.items() if k[0] == blk and shown_mask(v).any()))
            for blk in ("rsa", "reg")}
    xb = {"rsa": L["a_left"], "reg": L["a_left"] + 2 * L["bw"] + L["b_gap_h"] + L["blk_gap"]}
    hdr = {"rsa": f"RSA searchlight (crossnobis), {win_ms} ms", "reg": f"feature regression map, {win_ms} ms"}
    out = {}
    for blk in ("rsa", "reg"):
        FL.ftext(fig, xb[blk] + L["bw"], L["a_top"] - L["hdr_up"], hdr[blk], ha="center", va="bottom",
                 fontsize=FL.STYLE["fs_label"], fontweight="bold")
        for k, lab in enumerate(("left", "right")):
            FL.ftext(fig, xb[blk] + k * (L["bw"] + L["b_gap_h"]) + L["bw"] / 2, L["a_top"] - L["view_dy"], lab,
                     ha="center", va="bottom", fontsize=FL.STYLE["fs_tick"], color=FL.STYLE["ink2"])
    for ri, m in enumerate(rsa_rows):
        y = L["a_top"] + ri * L["row_pitch"]
        FL.ftext(fig, L["a_left"] - L["row_lab_dx"], y + L["bh"] / 2, m.replace("_minus_", "−"), ha="right",
                 va="center", fontsize=FL.STYLE["fs_label"], fontweight="bold")
        for blk in ("rsa", "reg"):
            if (blk, m) not in maps:
                continue
            t, res, src, key, vmask, mu = maps[(blk, m)]
            thr = res["threshold_t"]
            mask = shown_mask(maps[(blk, m)])
            sig, lns, sets, styles = cluster_sets(res, alpha_cl, n_total)
            draw_pair(fig, xb[blk], y, L, mu, FL.CMAP_DIV, -vmax[blk], vmax[blk], mask, sets, styles)
            txt = cluster_text(F, "a", sig, lns, res, src, key)
            FL.ftext(fig, xb[blk] + L["bw"], y + L["bh"] + L["txt_dy"], txt, ha="center", va="top",
                     fontsize=FL.STYLE["fs_tick"])
            out[f"{blk}|{m}"] = {"source": f"{FL.rel(src)}:{key}",
                                 "colour_source": (f"real/results/group/C4_maps.npz:crossnobis_{m}_mean" if blk == "rsa"
                                                   else f"real/results/group/srcregr_maps.npz:{m}_mean"),
                                 "n_vertices_coloured": int(mask.sum()), "cluster_forming_t": thr, "n": res["n"],
                                 "n_signs": res["n_signs"], "test": res.get("test"), "annotation": txt,
                                 "clusters": [{k: c[k] for k in ("sign", "n_nodes", "p_fwer")} for c in res["clusters"]],
                                 "n_vertices_excluded_no_data": res.get("n_vertices_excluded_no_data")}
    # one colour bar per block, then the outline key, in the free slot of the regression block (third row)
    y3 = L["a_top"] + 2 * L["row_pitch"]
    cb_lab = {"rsa": "RSA: partial ρ", "reg": "regression:\nr − null mean"}
    cb_src = {"rsa": (FL.GROUP / "C4_maps.npz", "max |crossnobis_<A1, B1, A1_minus_B1>_mean| over the coloured vertices"),
              "reg": (FL.GROUP / "srcregr_maps.npz", "max |<A1, B1>_mean| over the coloured vertices")}
    ticks = {}
    for i, blk in enumerate(("rsa", "reg")):
        cax = FL.axes_mm(fig, xb["reg"] + L["row_lab_dx"] + i * L["cb_pitch"], y3 + L["ctf_cb_top_dy"], L["cb_w"],
                         L["cb_h"])
        v = vmax[blk]
        tk = [-FL.floor_sig(v, 2), 0, FL.floor_sig(v, 2)]
        FL.cbar(fig, cax, FL.scalar_mappable(FL.CMAP_DIV, -v, v), cb_lab[blk], ticks=tk)
        F.num("a", "/".join(FL.minus(f"{x:g}") for x in tk), v, cb_src[blk][0],
              cb_src[blk][1] + "; colour limit = that maximum, end ticks truncated to 2 significant digits")
        ticks[blk] = tk
    kx = xb["reg"] + L["row_lab_dx"] + 2 * L["cb_pitch"] + L["key_dx"]
    ax_k = FL.axes_mm(fig, kx, y3 + L["ctf_cb_top_dy"], 2 * L["bw"] - kx + xb["reg"], L["cb_h"])
    ax_k.axis("off")
    hk = [Line2D([], [], color=FL.STYLE["ink"], lw=FL.SURF["edge_lw"], label=f"cluster,\nFWER p < {alpha_cl:g}"),
          Line2D([], [], color=FL.STYLE["ink"], lw=FL.SURF["edge_lw"], ls=FL.SURF["dash"], label="largest cluster,\nif none below"),
          Line2D([], [], ls="none", marker="s", mfc=FL.SULC_GREYS[0], mec="none", label="grey: |t| below\ncluster-forming t")]
    ax_k.legend(handles=hk, loc="center left", fontsize=FL.STYLE["fs_tick"], handlelength=2.0, borderaxespad=0,
                labelspacing=0.8, handletextpad=0.5)
    # CTF row
    yc = L["a_top"] + 3 * L["row_pitch"] + L["ctf_gap"]
    FL.ftext(fig, L["a_left"] + 2 * L["bw"] + (L["blk_gap"]) / 2, yc - L["hdr_dy"],
             "ROI cross-talk function (CTF)", ha="center", va="bottom",
             fontsize=FL.STYLE["fs_label"], fontweight="bold")
    rois = sorted({k.split("__")[0] for k in ctf.files if k.count("__") == 2})
    variant = "vertexmean_energy"
    per_mille = 1e3  # lint: param (unit conversion: share -> per mille)
    ctf_max = float(max(np.nanmax(np.asarray(ctf[f"{r}__{variant}__mean"], float)) for r in rois)) * per_mille
    sums = {}
    for i, roi in enumerate(rois):
        v = np.asarray(ctf[f"{roi}__{variant}__mean"], float) * per_mille
        pp = np.asarray(ctf[f"{roi}__{variant}__per_participant"], float)
        sums[roi] = {"group_mean_map": float(np.nansum(v) / per_mille),
                     "per_participant_min_max": [float(np.nansum(pp, 1).min()), float(np.nansum(pp, 1).max())]}
        x = L["a_left"] + i * (2 * L["bw"] + L["b_gap_h"] + L["blk_gap"])
        draw_pair(fig, x, yc, L, v, FL.CMAP_SEQ, 0, ctf_max, None, [], [])
        FL.ftext(fig, x + L["bw"], yc + L["bh"] + L["txt_dy"], f"{roi} ROI", ha="center", va="top",
                 fontsize=FL.STYLE["fs_label"])
        out[f"ctf|{roi}"] = {"source": f"real/results/group/group_ctf_maps.npz:{roi}__{variant}__mean",
                             "n": int(np.asarray(ctf[f"{roi}__{variant}__per_participant"]).shape[0]),
                             "display": f"share of CTF energy per vertex, in per mille (x {per_mille:g}), on the common scale "
                                        "of both ROIs", "sum_over_fsaverage_vertices": sums[roi]}
    cax2 = FL.axes_mm(fig, L["a_left"] + 4 * L["bw"] + 2 * L["b_gap_h"] + L["blk_gap"] + L["row_lab_dx"], yc + L["txt_dy"],
                      L["cb_w"], L["bh"] - 2 * L["txt_dy"])
    tk2 = [0, FL.floor_sig(ctf_max, 2)]
    FL.cbar(fig, cax2, FL.scalar_mappable(FL.CMAP_SEQ, 0, ctf_max), "CTF energy share\nper vertex (‰)", ticks=tk2)
    F.num("a", f"{tk2[-1]:g}", ctf_max, FL.GROUP / "group_ctf_maps.npz",
          f"max over ROIs of <ROI>__{variant}__mean x {per_mille:g}; end tick truncated to 2 significant digits")
    ctf_def = {"quantity": "vertexmean_energy (real/code/geometry.py ctf_profile): for every ROI vertex, its row of the "
                           "MNE resolution matrix R = K G is squared and divided by its sum over all sources (energy "
                           "share, sums to 1 in the participant's source space), then averaged over the ROI vertices; "
                           "per participant mean over runs, morphed to fsaverage ico4; group mean over participants",
               "display": f"per mille (share x {per_mille:g}), one scale for HG and STG",
               "sum_check": sums, "assumption": "equal-variance independent sources; depends on source-space density"}
    return out, vmax, win_ms, ticks, ctf_def


def panel_b(fig, F, L):
    c8 = F.json(FL.GROUP / "group_c8_wb.json")
    models = ["A1"]
    assert "A1" in c8
    cfg_real = F.json(FL.V / "real" / "code" / "config_real.json")
    out = {"models_in_file": [k for k in c8 if k != "provenance"], "shown": models,
           "hypothesis_regions": cfg_real["c8"]["hypotheses"]}
    for mi, m in enumerate(models):
        d = c8[m]
        hyps = [k for k in d if k.startswith("H_")]
        assert set(hyps) == set(HYP_NAME) == set(cfg_real["c8"]["hypotheses"])
        ax = FL.axes_mm(fig, L["b_left"], L["b_top"], L["b_w"], L["b_h"])
        for i, h in enumerate(hyps):
            e = d[h]
            best = h == d["best"]
            c = FL.STYLE["ink"]
            ax.errorbar(e["r"], i, xerr=[[e["r"] - e["ci95"][0]], [e["ci95"][1] - e["r"]]], fmt="o", ms=L["ms"],
                        color=c, mfc=c if best else "white", mec=c, elinewidth=L["elw"], capsize=0)
            pb = e["p_best_bootstrap"]
            F.num("b", f"{pb:.2f}", pb, FL.GROUP / "group_c8_wb.json", f"{m}/{h}/p_best_bootstrap")
            out[f"{m}|{h}"] = {k: e[k] for k in ("r", "ci95", "n_boot", "p_best_bootstrap")}
        ax.axvline(0, color=FL.STYLE["hair"], lw=FL.STYLE["lw_thin"], zorder=0)
        ax.set_yticks(range(len(hyps)))
        ax.set_yticklabels([HYP_NAME[h] for h in hyps])
        ax.invert_yaxis()
        for i, h in enumerate(hyps):
            ax.text(1, i, f"{d[h]['p_best_bootstrap']:.2f}", transform=ax.get_yaxis_transform(), ha="left", va="center",
                    fontsize=FL.STYLE["fs_tick"], color=FL.STYLE["ink2"])
        ax.text(1, -0.5, "ranked\nfirst", transform=ax.get_yaxis_transform(), ha="left", va="bottom",  # lint: layout
                fontsize=FL.STYLE["fs_tick"], color=FL.STYLE["ink2"])
        ax.set_xlabel("fit r (predicted vs observed map)")
        wtxt = f"{d['observed_window_ms'][0]}–{d['observed_window_ms'][1]} ms"
        FL.ftext(fig, L["b_left"] - L["b_lab_w"], L["b_top"] - L["b_title_up"],
                 f"{m} searchlight map, {wtxt}", ha="left", va="bottom", fontsize=FL.STYLE["fs_tick"])
        FL.clean(ax)
        out[f"{m}|meta"] = {"best": d["best"], "observed_window_ms": d["observed_window_ms"],
                            "observed_source": d["observed_source"], "subjects": d["subjects"],
                            "expectation_stated_beforehand": d.get("expectation_stated_beforehand"),
                            "generator": d.get("generator")}
    return out


def main():
    F = FL.Fig(STEM, __file__, {"a": "A", "b": "I"})
    L = LAYOUT
    fig = FL.figure(L["W"], L["H"])
    alpha_cl = FL.cluster_alpha(F, "a")
    a_out, vmax, win_ms, ticks, ctf_def = panel_a(fig, F, L, alpha_cl)
    FL.letter(fig, L["letter_x"], 1.0, "a")  # lint: layout
    F.panel("a", plotted=f"Group-mean maps on the inflated fsaverage cortex (left and right lateral views), MEG source "
                         f"cohort, C4 maps (mean over the analysis windows fully inside {win_ms} ms; DESIGN_REAL C4). Left "
                         "block: RSA searchlight, group-mean crossnobis partial rho, for A1, B1 and the A1-B1 contrast. Right "
                         "block: source-level feature-regression map, group mean of the cross-validated r minus its null "
                         "mean, for A1 and B1. Each block has its own colour bar. Surface faces with fewer than "
                         f"{FL.SURF['face_min_vertices']} vertices at or above the cluster-forming |t| are left grey "
                         "(t from the same files; see rendering). Bottom row: group-mean "
                         "cross-talk function (CTF) energy share of the HG and STG ROI estimates (vertex-mean variant), "
                         "per vertex, in per mille, on one scale.",
            maps=a_out, colour_scale={"rsa_partial_rho": [-vmax["rsa"], vmax["rsa"]],
                                      "regression_r_minus_null": [-vmax["reg"], vmax["reg"]],
                                      "colour_bar_ticks": ticks}, ctf=ctf_def,
            layout="columns: RSA block (left), regression block (right); rows A1, B1, A1-B1 (no A1-B1 regression map); "
                   "CTF maps in the bottom row; colour bars and outline key in the free regression slot of the A1-B1 row",
            encodings={"solid outline": f"cluster with two-sided sign-flip cluster-mass FWER p < {alpha_cl:g}",
                       "dashed outline": "where no cluster reaches that level: the largest cluster (its size and p are printed)"},
            data_note="No A1-B1 regression map exists in srcregr_maps.npz; none was computed (C-ORCH 1). CTF maps are "
                      "keyed by ROI, not by model.",
            rendering=f"{FL.RENDER_RULE}; "
                      f"rasterised at {FL.STYLE['dpi_raster']} dpi inside the PDF")
    b_out = panel_b(fig, F, L)
    FL.letter(fig, L["b_left"] - L["b_lab_w"] - 2.0, 1.0, "b")  # lint: layout
    F.panel("b", plotted="C8 leakage-prediction fits for A1 only (model D is not shown: PI decision D9, Supplementary Note X): "
                         "correlation r (95 % bootstrap CI) between each a priori hypothesis's "  # lint: quote (CI level of the group_c8_wb ci95 fields)
                         "predicted searchlight map (simulated through the frozen generator) and the observed group A1 map; "
                         "filled marker = best-fitting hypothesis; number right of each row = fraction of bootstrap "
                         "resamples in which it ranks first (p_best_bootstrap). Rows use the hypothesis names (early "
                         "auditory, association, language, distributed), not the codes.", fits=b_out,
            hypothesis_names=HYP_NAME)
    F.save(fig)


if __name__ == "__main__":
    main()
