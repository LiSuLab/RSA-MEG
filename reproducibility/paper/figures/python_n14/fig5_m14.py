# fig5_m14.py -- EXEC-PIPE 2026-12-09: N = 14 copy of figures/v4/code/fig5.py (md5 69632f1a3847c701d91d6e49655b32aa); substitutions in figures/v4/code_m14/COPIES.json.
"""fig5.py -- EXEC-FIGD v4 Fig 5 (180 x 120 mm). FIG_SPEC_V4 r1 §3 Fig 5 + S1 alignment (MJ2, m6, m10, m11).
Derived from v3 figures/code/fig5.py (md5 1a4784ffa5f37b1080d09a40600890f9) panels b and c; the v3 file is not edited.
  a D  common permutation scale, gradiometers only, one linear z axis; blocks model-free | GFP RDM | pattern,
       then a B1 block; one dot per listener, thick mean tick                               box (0, 4) 86 x 112
  b M  HuBERT layer x time, crossnobis: gradiometers, HG ROI, STG ROI; A1 reference strip above each facet;
       cluster rectangles in ink; one diverging scale                                       box (92, 4) 88 x 112
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

import v4figlib as FL  # noqa: E402

STEM = "Fig5"
W, H = 180.0, 120.0
BOX = {"a": (0.0, 4.0, 86.0, 112.0), "b": (92.0, 4.0, 88.0, 112.0)}
LA = {"lab_right": 31.5, "tag_x": 33.5, "ax_x": 44.0, "ax_w": 40.0, "ax_top": 13.0, "ax_h": 82.0, "gap": 0.6,
      "jit": 0.28, "ms": 2.0, "mean_h": 0.40, "xlim": (-2.5, 23.0)}
LB = {"left": 104.5, "w": 61.0, "top": 5.0, "title_h": 3.0, "strip_h": 2.0, "strip_gap": 0.8, "mat_h": 26.0,
      "fgap": 3.4, "cb_x": 167.5, "cb_w": 1.4, "rect_lw": 0.6}
# (F3B method key, colour key, row label (FIG_SPEC §1 real-data rows), tag, block)
ROWS = [("u1_H1", "U1", "cross-validated ANOVA\nmap (U1)", "H1", 0),
        ("F_H1", "F", FL.NAMES["Freal"], "H1", 0),
        ("gfp_A1_H1", "GFP", FL.NAMES["GFP"], "A1, H1", 1),
        ("rsa_correlation_A1_H1", "M1", FL.NAMES["RSAcorr"], "A1, H1", 2),
        ("rsa_crossnobis_A1_H1", "M2", FL.NAMES["RSAxn"], "A1, H1", 2),
        ("regr_A1_H1", "U2", FL.NAMES["ENC"], "A1, H1", 2),
        ("decoding_a1pc_H1", "DEC", FL.NAMES["DEC"], "A1, H1", 2),
        ("rsa_correlation_B1_H2", "M1", FL.NAMES["RSAcorr"], "B1, H2", 3),
        ("rsa_crossnobis_B1_H2", "M2", FL.NAMES["RSAxn"], "B1, H2", 3)]
F3B_P = FL.GROUP / "group_fig3b.json"
GTM_P = FL.GROUP / "group_theory_models.json"
GS_P = FL.GROUP / "group_sensor.json"
GSRC_P = FL.GROUP / "group_source.json"
P5 = FL.PANELS / "Fig5"


def qd(F, panel, qdv, name, computed, shown="caption"):
    """QD key (v3 manuscript/derived/q3_derived.json, local only): the value is recomputed here from the keyed source
    and checked against the registry value by check_keys.py (EXEC-FIGD, local)."""
    F.key(panel, f"{shown}", computed, f"num:{FL.QD_REL}:values/{name}/value", note="recomputed from the source file")


def panel_a(fig, F, f3, gs, qdv):
    g = f3["grad"]
    assert g["n"] == gs["n_meg"] and sorted(g["subjects"]) == sorted(gs["meg_subjects"])
    nrow = len(ROWS)
    ypos, y, prev = [], 0.0, None
    for m, ck, lab, tag, blk in ROWS:
        if prev is not None and blk != prev:
            y += LA["gap"]
        ypos.append(y)
        y += 1.0
        prev = blk
    ymax = y - 1.0
    ax = FL.axes_mm(fig, LA["ax_x"], LA["ax_top"], LA["ax_w"], LA["ax_h"])
    lo, hi = -0.5, ymax + 0.5
    ax.set_ylim(hi, lo)
    zmax_rows = max(max(g["z_per_participant"][r[0]]) for r in ROWS)  # m14: x range follows the data
    LA["xlim"] = (LA["xlim"][0], max(LA["xlim"][1], float(5 * np.ceil(zmax_rows / 5) + 3.0)))
    ax.set_xlim(*LA["xlim"])
    ax.axvline(0, color=FL.STYLE["hair"], lw=FL.STYLE["lw_thin"], zorder=0)
    mm_per_unit = LA["ax_h"] / (hi - lo)
    out = {}
    for (m, ck, lab, tag, blk), yy in zip(ROWS, ypos):
        c = FL.COLOURS[ck]
        z = np.asarray(g["z_per_participant"][m], float)
        assert len(z) == gs["n_meg"]
        assert LA["xlim"][0] < z.min() and z.max() < LA["xlim"][1], (m, z.min(), z.max())
        order = np.argsort(np.argsort(z, kind="stable"), kind="stable")
        ys = yy + (order / (len(z) - 1) - 0.5) * 2 * LA["jit"]
        ax.plot(z, ys, ls="none", marker="o", ms=LA["ms"], mfc="white", mec=c, mew=FL.STYLE["lw_thin"], zorder=2)
        mz = g["z_mean"][m]
        assert abs(mz - z.mean()) < 1e-9
        ax.plot([mz, mz], [yy - LA["mean_h"], yy + LA["mean_h"]], color=c, lw=FL.STYLE["lw_max"] * 2,
                solid_capstyle="butt", zorder=3)
        for i in range(len(z)):
            F.key("a", "listener dot", float(z[i]), FL.num_key(FL.F3B_REL, ["grad", "z_per_participant", m, i]))
        F.key("a", "mean tick", mz, FL.num_key(FL.F3B_REL, ["grad", "z_mean", m]))
        ymm = LA["ax_top"] + (yy - lo) * mm_per_unit
        FL.ftext(fig, LA["lab_right"], ymm, lab, ha="right", va="center", fontsize=FL.STYLE["fs_tick"], linespacing=1.0)
        FL.ftext(fig, LA["tag_x"], ymm, tag, ha="left", va="center", fontsize=FL.STYLE["fs_tick"],
                 color=FL.STYLE["ink2"])
        out[m] = {"label": lab.replace("\n", " "), "tag": tag, "block": blk, "colour": c, "z_mean": mz,
                  "n_positive": int((z > 0).sum()), "n": len(z)}
    # hair lines between blocks, across the label columns and the axis
    for k in range(1, nrow):
        if ROWS[k][4] != ROWS[k - 1][4]:
            yb = (ypos[k] + ypos[k - 1] + 1.0) / 2
            ymm = LA["ax_top"] + (yb - lo) * mm_per_unit
            fig.add_artist(Line2D([1.0 / W, (LA["ax_x"] + LA["ax_w"]) / W], [1 - ymm / H] * 2, color=FL.STYLE["hair"],
                                  lw=FL.STYLE["lw_thin"]))
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xticks(list(range(0, int(LA["xlim"][1]), 5 if LA["xlim"][1] <= 23.0 else 10)))  # m14
    ax.set_xlabel("z vs common permutation null", labelpad=1.5)
    FL.clean(ax, left=False)
    ax.spines["left"].set_visible(False)
    ntxt = F.key("a", f"N = {gs['n_meg']}", gs["n_meg"], FL.num_key(FL.GS_REL, ["n_meg"]))
    FL.ftext(fig, LA["ax_x"] + LA["ax_w"] / 2, LA["ax_top"] - 1.0, f"gradiometers, {ntxt}", ha="center", va="bottom",
             fontsize=FL.STYLE["fs_label"])
    # key: listener dot, mean tick
    ky = LA["ax_top"] + LA["ax_h"] + 9.0
    hl = [Line2D([], [], ls="", marker="o", ms=LA["ms"], mfc="white", mec=FL.STYLE["ink2"], mew=FL.STYLE["lw_thin"]),
          Line2D([], [], ls="", marker="|", ms=5.0, mew=FL.STYLE["lw_max"] * 2, color=FL.STYLE["ink2"])]
    fig.legend(handles=hl, labels=["listener", "mean over listeners"], loc="upper left", ncol=2, frameon=False,
               fontsize=FL.STYLE["fs_tick"], handlelength=1.2, handletextpad=0.4, columnspacing=1.5, borderaxespad=0,
               borderpad=0, bbox_to_anchor=(LA["ax_x"] / W, 1 - ky / H))
    # caption keys (QD), each asserted against the values recomputed here
    z_mf = [g["z_mean"][m] for m in ("u1_H1", "u1_H2", "F_H1", "F_H2")]
    qd(F, "a", qdv, "f3_grad_modelfree_zmin", min(z_mf))
    qd(F, "a", qdv, "f3_grad_modelfree_zmax", max(z_mf))
    qd(F, "a", qdv, "f3_grad_modelfree_npos_min",
       min(int((np.asarray(g["z_per_participant"][m]) > 0).sum()) for m in ("u1_H1", "u1_H2", "F_H1", "F_H2")))
    qd(F, "a", qdv, "f3_grad_gfp_a1_npos", int((np.asarray(g["z_per_participant"]["gfp_A1_H1"]) > 0).sum()))
    a1 = ["rsa_crossnobis_A1_H1", "rsa_correlation_A1_H1", "regr_A1_H1", "decoding_a1pc_H1"]
    npos = [int((np.asarray(g["z_per_participant"][m]) > 0).sum()) for m in a1]
    qd(F, "a", qdv, "f3_grad_a1_npos_min", min(npos))
    qd(F, "a", qdv, "f3_grad_a1_npos_max", max(npos))
    return out


def panel_b(fig, F, th, gs, gsrc, qdv, alpha_cl):
    w = th["windows"]
    assert w == gs["windows"]
    xc = FL.win_centres(w)
    step = float(xc[1] - xc[0])
    layers = th["theory_models"]["C"]["rdms"]
    qd(F, "b", qdv, "c_n_layers", len(layers))
    facets = [("grad", "gradiometers", th["time_courses_meg"], "time_courses_meg", "olc/grad/",
               gs["time_courses_meg"]["olc/grad/prho_crossnobis_A1"], FL.GS_REL, ["time_courses_meg", "olc/grad/prho_crossnobis_A1"],
               gs["n_meg"], FL.num_key(FL.GS_REL, ["n_meg"]), "c_grad_cn_nlayers"),
              ("HG", "HG ROI", th["meg_source_roi_time_courses"], "meg_source_roi_time_courses", "olc/HG/",
               gsrc["meg_time_courses"]["olc/HG/prho_crossnobis_A1"], FL.GSRC_REL, ["meg_time_courses", "olc/HG/prho_crossnobis_A1"],
               gsrc["n_meg"], FL.num_key(FL.GSRC_REL, ["n_meg"]), "c_roi_hg_nlayers"),
              ("STG", "STG ROI", th["meg_source_roi_time_courses"], "meg_source_roi_time_courses", "olc/STG/",
               gsrc["meg_time_courses"]["olc/STG/prho_crossnobis_A1"], FL.GSRC_REL, ["meg_time_courses", "olc/STG/prho_crossnobis_A1"],
               gsrc["n_meg"], FL.num_key(FL.GSRC_REL, ["n_meg"]), "c_roi_stg_nlayers")]
    mats, refs = {}, {}
    for fk, _, src, _, pre, a1, *_ in facets:
        mats[fk] = np.asarray([src[f"{pre}prho_crossnobis_{L}"]["mean"] for L in layers], float)
        refs[fk] = np.asarray(a1["mean"], float)
        assert mats[fk].shape == (len(layers), len(xc)) and refs[fk].shape == (len(xc),)
    vmax = float(max(max(np.abs(mats[k]).max(), np.abs(refs[k]).max()) for k in mats))
    ext = [xc[0] - step / 2, xc[-1] + step / 2]
    out = {}
    fh = LB["title_h"] + LB["strip_h"] + LB["strip_gap"] + LB["mat_h"]
    for fi, (fk, flab, src, sname, pre, a1, a1rel, a1base, n, nkey, qname) in enumerate(facets):
        top = LB["top"] + fi * (fh + LB["fgap"])
        ntxt = F.key("b", f"N = {n}", n, nkey)
        FL.ftext(fig, LB["left"], top, f"{flab}, {ntxt}", ha="left", va="top", fontsize=FL.STYLE["fs_label"])
        st = top + LB["title_h"]
        axr = FL.axes_mm(fig, LB["left"], st, LB["w"], LB["strip_h"])
        axr.imshow(refs[fk][None, :], aspect="auto", cmap=FL.CMAP_DIV, vmin=-vmax, vmax=vmax,
                   extent=[ext[0], ext[1], 0, 1], interpolation="nearest")
        axr.set_xticks([])
        axr.set_yticks([0.5], labels=["A1"])
        axr.tick_params(axis="y", length=0, pad=1.5)
        for s in axr.spines.values():
            s.set_visible(False)
        assert a1["n"] == n
        for i, v in enumerate(refs[fk]):
            F.key("b", "A1 strip cell", float(v), FL.num_key(a1rel, a1base + ["mean", i]))
        a1cl = []
        for ci, cl in enumerate(a1["clusters"]):
            if cl["p_fwer"] < alpha_cl:
                x0 = xc[cl["start_win"]] - step / 2
                x1 = xc[cl["end_win"]] + step / 2
                axr.add_patch(Rectangle((x0, 0), x1 - x0, 1, fill=False, ec=FL.STYLE["ink"], lw=LB["rect_lw"],
                                        clip_on=False))
                for f in ("start_ms", "end_ms", "p_fwer"):
                    F.key("b", f"A1 cluster {f}", cl[f], FL.num_key(a1rel, a1base + ["clusters", ci, f]))
                a1cl.append({k: cl[k] for k in ("sign", "start_ms", "end_ms", "p_fwer")})
        ax = FL.axes_mm(fig, LB["left"], st + LB["strip_h"] + LB["strip_gap"], LB["w"], LB["mat_h"])
        ax.imshow(mats[fk], aspect="auto", cmap=FL.CMAP_DIV, vmin=-vmax, vmax=vmax, origin="lower",
                  extent=[ext[0], ext[1], -0.5, len(layers) - 0.5], interpolation="nearest")
        nl, cls = 0, []
        for li, L in enumerate(layers):
            e = src[f"{pre}prho_crossnobis_{L}"]
            assert e["n"] == n, (fk, L, e["n"], n)
            base = [sname, f"{pre}prho_crossnobis_{L}"]
            for i, v in enumerate(e["mean"]):
                F.key("b", "layer cell", float(v), FL.num_key(FL.GTM_REL, base + ["mean", i]))
            hit = False
            for ci, cl in enumerate(e["clusters"]):
                if cl["p_fwer"] < alpha_cl:
                    assert cl["sign"] == "positive"
                    x0 = xc[cl["start_win"]] - step / 2
                    x1 = xc[cl["end_win"]] + step / 2
                    ax.add_patch(Rectangle((x0, li - 0.5), x1 - x0, 1, fill=False, ec=FL.STYLE["ink"],
                                           lw=LB["rect_lw"]))
                    for f in ("start_ms", "end_ms", "p_fwer"):
                        F.key("b", f"layer cluster {f}", cl[f], FL.num_key(FL.GTM_REL, base + ["clusters", ci, f]))
                    cls.append({"layer": L, "sign": cl["sign"], "start_ms": cl["start_ms"], "end_ms": cl["end_ms"],
                                "p_fwer": cl["p_fwer"]})
                    hit = True
            nl += hit
        qd(F, "b", qdv, qname, nl)
        ax.set_yticks(range(len(layers)), labels=[str(int(L.split("L")[-1])) if i % 2 == 0 else ""
                                                  for i, L in enumerate(layers)])
        ax.set_ylabel("HuBERT layer", labelpad=1.5)
        if fi == len(facets) - 1:
            ax.set_xlabel("time (ms)", labelpad=1.0)
        else:
            ax.tick_params(labelbottom=False)
        FL.clean(ax)
        out[fk] = {"n": n, "layers_with_cluster": nl, "clusters": cls, "A1_clusters": a1cl}
    vfile = P5 / "fig5b.values.json"
    cax = FL.axes_mm(fig, LB["cb_x"], LB["top"] + LB["title_h"], LB["cb_w"], LB["strip_h"] + LB["strip_gap"] + LB["mat_h"])
    t = FL.floor_sig(vmax, 2)
    FL.cbar(fig, cax, FL.scalar_mappable(FL.CMAP_DIV, -vmax, vmax), "partial ρ", ticks=[-t, 0, t])
    F.nk("b", "colour limit", vmax, vfile, "vmax", derivation="max |group-mean partial rho| over the three layer "
         "matrices (13 x 31 each) and the three A1 strips")
    F.nk("b", FL.minus(f"{-t:g}") + " / " + f"{t:g}", t, vfile, "end_tick", derivation="vmax truncated to 2 "
         "significant digits (FL.floor_sig)")
    FL.save_values(vfile, {"panel": "Fig5b", "vmax": vmax, "end_tick": t, "vmax_by_facet": {
        k: {"layers": float(np.abs(mats[k]).max()), "A1": float(np.abs(refs[k]).max())} for k in mats},
        "layers": layers, "sources": {"layers": FL.rel(GTM_P), "A1": [FL.rel(GS_P), FL.rel(GSRC_P)]}})
    return out, vmax


def main():
    F = FL.Fig4(STEM, __file__, {"a": "D", "b": "M"})
    f3 = F.json(F3B_P)
    th = F.json(GTM_P)
    gs = F.json(GS_P)
    gsrc = F.json(GSRC_P)
    qdv = None  # q3_derived.json is local only; QD keys are verified by check_keys.py
    fig = FL.figure(W, H)
    a_out = panel_a(fig, F, f3, gs, qdv)
    F.panel("a", family="D", plotted="Each listener's permutation z, (observed - null mean) / null SD, on the common "
            f"word-type relabelling null (same null for every method), gradiometers, N = {gs['n_meg']}; rows: cross-validated "
            "ANOVA map (U1) and per-channel F (H1 window), GFP RDM, RSA with correlation and crossnobis distance, "
            "encoding model and decoding (A1, H1), then RSA with both distances for B1 (H2); one linear z axis; thick "
            "tick = mean over listeners (F3B z_mean); deterministic vertical offsets by rank of z within the row.",
            rows=a_out, xlim=list(LA["xlim"]), names_rule="FIG_SPEC §1 real-data rows (codes by space, U1 named)")
    alpha_cl = FL.cluster_alpha(F, "b")
    F.key("b", "cluster FWER level (caption)", alpha_cl, "cfg:stats/alpha/value",
          note="manuscript cfg token; figures/inputs/config_A.json")
    b_out, vmax = panel_b(fig, F, th, gs, gsrc, qdv, alpha_cl)
    F.panel("b", family="M", plotted="Group-mean partial Spearman rho (crossnobis, overlap-corrected) of each "
            f"HuBERT-base hidden layer (rows 0-12) per 50-ms window, for gradiometers (N = {gs['n_meg']}) and the HG and STG ROI "
            "source RDMs (MEG, N = 9); the strip above each matrix is the A1 model on the same diverging scale; ink "
            "rectangles: two-sided sign-flip cluster-mass clusters with FWER p < 0.05 for that layer (or A1).",
            model=th["theory_models"]["C"]["label"], colour_limit=vmax, facets=b_out)
    for k, b in BOX.items():
        FL.letter4(fig, b[0], b[1], k)
    F.facts["boxes_mm"] = BOX
    F.facts["letter_zone_violations"] = FL.zone_check(fig, BOX)
    F.save(fig)


if __name__ == "__main__":
    main()
