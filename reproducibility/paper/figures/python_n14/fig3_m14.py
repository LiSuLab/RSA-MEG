# fig3_m14.py -- EXEC-PIPE 2026-12-09: N = 14 copy of figures/v4/code/fig3.py (md5 c521ae2d95b81b1a17fe2a0aabc949fe); substitutions in figures/v4/code_m14/COPIES.json.
"""fig3.py -- EXEC-FIGD v4 Fig 3 (180 x 140 mm). FIG_SPEC_V4 r1 §3 Fig 3 + S1 alignment (m2, m3, m4, m6).
  a A  EXEC-FIG package Fig3a via draw_spec                                         box (0, 4) 88 x 58
  b M  Exp A detection shares (10 mm per-cluster): 4 heads + group map x P1/P2/P4/P5 readouts; P3 facet (U1 spread)
                                                                                     box (92, 4) 88 x 58
  c C  Exp A pooled maps (10 mm per-cluster), 5 readouts x {M1, M2d}, three segments box (0, 66) 108 x 68
  d I  Exp C fusion: A1 partial rho (H1), gradiometers / EEG / JOINT, N = 6           box (114, 66) 66 x 68
Lead D5 (CHK-FIG delta): rows c-d moved up by BAND_SHIFT so the a-b / c-d white band (was 6.3 mm) is <= 5 mm.
"""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402
from matplotlib.colors import Normalize, to_rgb  # noqa: E402

import v4figlib as FL  # noqa: E402

STEM = "Fig3"
W, H = 180.0, 140.0
BAND_SHIFT = 2.0   # mm, lead D5: rows c-d up; every element of c-d is placed relative to its box
BOX = {"a": (0.0, 4.0, 88.0, 58.0), "b": (92.0, 4.0, 88.0, 58.0), "c": (0.0, 68.0 - BAND_SHIFT, 108.0, 68.0),
       "d": (114.0, 68.0 - BAND_SHIFT, 66.0, 68.0)}
Q2 = FL.V / "sim" / "q2mod" / "results"
C16 = FL.V / "real_meg14" / "q2mod" / "results" / "c16" / "group_c16.json"  # m14: Exp C at N = 8
REGV = FL.PANELS / "regvals.json"
HEADS = ["E1", "E9", "E10", "E18"]
P3_MAX = 20.0      # P3-facet colour scale 0-20 mm: design constant (cfg), FIG_SPEC S1 m6


def lum_text(rgba):
    r, g, b = to_rgb(rgba)
    return "white" if 0.2126 * r + 0.7152 * g + 0.0722 * b < 0.5 else FL.STYLE["ink"]


def panel_b(fig, F, pr, regv, nheads):
    x0, y0, w, h = BOX["b"]
    cols = [("P1", "EEG"), ("P1", "MEG"), ("P2", "MEG"), ("P2", "EEG"), ("P4", "MEG"), ("P4", "EEG"), ("P4", "JOINT"),
            ("P5", "MEG2"), ("P5", "EEG2")]
    cw, rh, gap = 5.3, 4.9, 1.6
    mx, my = x0 + 12.0, y0 + 12.4
    ph = pr["per_head_descriptive"]
    gp = pr["predictions"]
    vals, srcs = {}, {}

    def put(row, ci, v, key=None, nkd=None):
        vals[(row, ci)] = v
        srcs[(row, ci)] = key or nkd

    for r, hd in enumerate(HEADS + ["group map"]):
        if hd == "group map":
            P, base = gp, "expA.pred"
        else:
            P, base = ph[hd], f"expA.perhead.{hd}"
        put(r, 0, P["P1"]["rate_a"], f"{base}.P1.rate_a")
        put(r, 1, P["P1"]["rate_b"], f"{base}.P1.rate_b")
        put(r, 2, P["P2"]["rate_a"], f"{base}.P2.rate_a")
        put(r, 3, P["P2"]["rate_b"], f"{base}.P2.rate_b")
        put(r, 4, P["P4"]["rate_b"], f"{base}.P4.rate_b")
        jm = P["P4"]["rate_JOINT_minus_EEG"] if hd != "group map" else P["P4"]["joint_minus_eeg"]["point"]
        eeg = P["P4"]["rate_a"] - jm
        put(r, 5, eeg, nkd=f"NEEDS_KEY:{base}.P4.rate_a - "
                           f"{base}.P4.{'rate_JOINT_minus_EEG' if hd != 'group map' else 'joint_minus_eeg.point'}")
        put(r, 6, P["P4"]["rate_a"], f"{base}.P4.rate_a")
        assert abs(P["P5"]["vs_MEG2"]["rate_a"] - P["P4"]["rate_a"]) < 1e-12
        assert abs(P["P5"]["vs_EEG2"]["rate_a"] - P["P4"]["rate_a"]) < 1e-12
        put(r, 7, P["P5"]["vs_MEG2"]["rate_b"], f"{base}.P5.vs_MEG2.rate_b")
        put(r, 8, P["P5"]["vs_EEG2"]["rate_b"], f"{base}.P5.vs_EEG2.rate_b")
    # group P4 EEG cross-check: pooled EEG|M1 eu10 / n
    cmap, norm = FL.CMAP_SEQ, Normalize(0, 1)
    ax = FL.axes_mm(fig, mx, my, len(cols) * cw, 4 * rh + gap + rh)
    ax.set_xlim(0, len(cols) * cw)
    ax.set_ylim(4 * rh + gap + rh, 0)
    ax.set_axis_off()
    for (r, ci), v in vals.items():
        yy = r * rh + (gap if r == 4 else 0)
        c = cmap(norm(v))
        ax.add_patch(Rectangle((ci * cw, yy), cw, rh, facecolor=c, edgecolor="white", lw=0.5))
        ax.text(ci * cw + cw / 2, yy + rh / 2, f"{v:.2f}", ha="center", va="center", fontsize=FL.STYLE["fs_tick"],
                color=lum_text(c))
        s = srcs[(r, ci)]
        if s.startswith("NEEDS_KEY:"):
            F.nk("b", f"{v:.2f}", v, FL.PANELS / "Fig3" / "fig3b_values.json", f"rows/{r}/cols/{ci}",
                 derivation=s[len("NEEDS_KEY:"):])
        else:
            F.key("b", f"{v:.2f}", v, s)
    for r, hd in enumerate(HEADS + ["group map"]):
        yy = my + r * rh + (gap if r == 4 else 0) + rh / 2
        FL.ftext(fig, mx - 0.8, yy, hd, ha="right", va="center", fontsize=FL.STYLE["fs_tick"])
    for ci, (p, mod) in enumerate(cols):
        FL.ftext(fig, mx + ci * cw + cw / 2, my + 4 * rh + gap + rh + 0.8, FL.MOD_LABEL[mod],
                 ha="center", va="top", rotation=90, linespacing=0.95, fontsize=FL.STYLE["fs_tick"])
    # brackets: level 1 (P1, P2, P4), level 2 (P5); the JOINT column is shared by P4 and P5 (K21)
    def bracket(c0, c1, lev, lab):
        yb = my - 1.2 - lev * 3.4
        xa, xb = mx + c0 * cw + 0.4, mx + (c1 + 1) * cw - 0.4
        fig.add_artist(Line2D([xa / W, xb / W], [1 - yb / H] * 2, color=FL.STYLE["ink"], lw=0.5))
        for xx in (xa, xb):
            fig.add_artist(Line2D([xx / W] * 2, [1 - yb / H, 1 - (yb + 0.8) / H], color=FL.STYLE["ink"], lw=0.5))
        FL.ftext(fig, (xa + xb) / 2, yb - 0.3, lab, ha="center", va="bottom", fontsize=FL.STYLE["fs_label"])
    bracket(0, 1, 0, "P1")
    bracket(2, 3, 0, "P2")
    bracket(4, 6, 0, "P4")
    bracket(6, 8, 1, "P5")
    # colour bar
    cy = my + 4 * rh + gap + rh + 12.4
    cax = FL.axes_mm(fig, mx, cy, len(cols) * cw, 1.3)
    FL.cbar(fig, cax, FL.scalar_mappable(cmap, 0, 1), "detections (10 mm per-cluster), share", ticks=[0, 0.5, 1],
            orientation="horizontal")
    # P3 facet (U1 spread, mm)
    p3 = gp["P3"]
    pv = {(0, 0): (p3["median_y"], "expA.pred.P3.median_y"), (0, 1): (p3["median_x"], "expA.pred.P3.median_x"),
          (1, 0): (regv["chk.sim.p3.all.mean_of_4_head_spreads_median_mm.MEG"],
                   "chk.sim.p3.all.mean_of_4_head_spreads_median_mm.MEG"),
          (1, 1): (regv["chk.sim.p3.all.mean_of_4_head_spreads_median_mm.EEG"],
                   "chk.sim.p3.all.mean_of_4_head_spreads_median_mm.EEG")}
    pw, px = 6.4, x0 + 73.4
    pnorm = Normalize(0, P3_MAX)
    axp = FL.axes_mm(fig, px, my, 2 * pw, 2 * rh)
    axp.set_xlim(0, 2 * pw)
    axp.set_ylim(2 * rh, 0)
    axp.set_axis_off()
    for (r, ci), (v, k) in pv.items():
        c = cmap(pnorm(v))
        axp.add_patch(Rectangle((ci * pw, r * rh), pw, rh, facecolor=c, edgecolor="white", lw=0.5))
        axp.text(ci * pw + pw / 2, r * rh + rh / 2, f"{v:.1f}", ha="center", va="center", fontsize=FL.STYLE["fs_tick"],
                 color=lum_text(c))
        F.key("b", f"{v:.1f}", v, k)
    for r, lab in enumerate(["group map", "own maps,\nmean"]):
        FL.ftext(fig, px - 0.8, my + r * rh + rh / 2, lab, ha="right", va="center", linespacing=0.95,
                 fontsize=FL.STYLE["fs_tick"])
    for ci, mod in enumerate(["MEG", "EEG"]):
        FL.ftext(fig, px + ci * pw + pw / 2, my - 0.4, mod, ha="center", va="bottom", fontsize=FL.STYLE["fs_tick"])
    yb = my - 1.2 - 3.4
    fig.add_artist(Line2D([(px + 0.4) / W, (px + 2 * pw - 0.4) / W], [1 - yb / H] * 2, color=FL.STYLE["ink"], lw=0.5))
    for xx in (px + 0.4, px + 2 * pw - 0.4):
        fig.add_artist(Line2D([xx / W] * 2, [1 - yb / H, 1 - (yb + 0.8) / H], color=FL.STYLE["ink"], lw=0.5))
    FL.ftext(fig, px + pw, yb - 0.3, "P3", ha="center", va="bottom", fontsize=FL.STYLE["fs_label"])
    caxp = FL.axes_mm(fig, px, my + 2 * rh + 2.0, 2 * pw, 1.3)
    FL.cbar(fig, caxp, FL.scalar_mappable(cmap, 0, P3_MAX), "U1 spread\n(mm)", ticks=[0, 10, 20],
            orientation="horizontal")
    rows = {hd: {f"{p}|{m}": vals[(r, ci)] for ci, (p, m) in enumerate(cols)} for r, hd in enumerate(HEADS + ["group map"])}
    vfile = FL.PANELS / "Fig3" / "fig3b_values.json"
    FL.save_values(vfile, {"panel": "Fig3b", "columns": [f"{p}|{m}" for p, m in cols], "rows": [
        {"row": hd, "cols": [vals[(r, ci)] for ci in range(len(cols))]} for r, hd in enumerate(HEADS + ["group map"])],
        "derived": "P4 EEG = P4.rate_a (JOINT) - rate_JOINT_minus_EEG (heads) or - joint_minus_eeg.point (group map)"})
    F.key("b", "legend (caption)", nheads, "expA.design.n_heads")
    F.panel("b", family="M", plotted="Exp A detection shares (10 mm per-cluster: at least one cluster peak within 10 mm "
            "of the patch) for the pre-specified readout pairs: per head on its own subject maps (rows E1, E9, E10, E18; "
            "descriptive) and on the group map (the tested rates). P1: STG-15 uniform, U1, EEG vs MEG (n = 150 per "
            "head); P2: STG-15 pure pattern, M1, MEG vs EEG (150); P4: all 36 cells, M1, JOINT vs MEG and JOINT - EEG "
            "(1,800); P5: JOINT vs MEG x2 and EEG x2 (1,800). The JOINT column is shared by P4 and P5. P3 facet: median "
            "U1 spread (mm) of the group map and the mean over heads of each head's own-map median.",
            rows=rows, p3={"group map": {"MEG": pv[(0, 0)][0], "EEG": pv[(0, 1)][0]},
                           "own maps (mean over heads)": {"MEG": pv[(1, 0)][0], "EEG": pv[(1, 1)][0]}},
            scales={"shares": [0, 1], "P3_mm": [0, P3_MAX], "P3_scale_rule": "design constant (cfg)"},
            n_heads_key="expA.design.n_heads", values_file=FL.rel(vfile), regvals=FL.rel(REGV))
    return vals


SEG = [("clean_eu10", "clean (10 mm)"), ("beyond20", "detected, with a cluster peak beyond 20 mm"),
       ("none10", "no cluster peak within 10 mm")]


def panel_c(fig, F, sm, th, vals_b, app):
    x0, y0, w, h = BOX["c"]
    readouts = ["MEG", "EEG", "JOINT", "MEG2", "EEG2"]
    maps = ["M1", "M2d"]
    grey = FL.STYLE["ink2"]
    hk = [Patch(fc=grey, lw=0), Patch(fc=grey, hatch="//////", ec="white", lw=0),
          Patch(fc="white", ec=FL.STYLE["hair"], lw=FL.STYLE["lw_thin"])]
    for i, (k, lab) in enumerate(SEG):
        fig.legend(handles=[hk[i]], labels=[lab], loc="upper left", fontsize=FL.STYLE["fs_tick"], handlelength=1.4,
                   handleheight=0.8, handletextpad=0.4, borderaxespad=0, borderpad=0,
                   bbox_to_anchor=((x0 + 14.0) / W, 1 - (y0 + 0.3 + i * 2.7) / H))
    ax = FL.axes_mm(fig, x0 + 14.0, y0 + 11.0, 92.0, 46.0)
    out = {}
    vfile = FL.PANELS / "Fig3" / "fig3c_values.json"
    for g, R in enumerate(readouts):
        for j, M in enumerate(maps):
            e = sm["source"][f"{R}|{M}"]["pooled_detections"]["all"]
            n, eu10, clean = e["n"], e["eu10"], e["clean_eu10"]
            assert 0 <= clean <= eu10 <= n == 1800
            base = f"expA.summ.source.{R}~{M}.pooled_detections.all"
            F.key("c", "segment clean (10 mm)", clean, f"{base}.clean_eu10")
            F.key("c", "eu10 (segment top)", eu10, f"{base}.eu10")
            F.key("c", "of 1,800", n, f"{base}.n")
            seg = {"clean_eu10": clean, "beyond20": eu10 - clean, "none10": n - eu10}
            F.nk("c", "segment (drawn)", seg["beyond20"], vfile, f"segments/{R}|{M}/beyond20", derivation=f"{base}.eu10 - .clean_eu10")
            F.nk("c", "segment (drawn)", seg["none10"], vfile, f"segments/{R}|{M}/none10", derivation=f"{base}.n - .eu10")
            out[f"{R}|{M}"] = dict(seg, n=n, eu10=eu10)
            col = FL.COLOURS[M]
            xi = g * 3 + j
            ax.bar(xi, clean, width=0.82, color=col, lw=0)
            ax.bar(xi, seg["beyond20"], bottom=clean, width=0.82, color=col, hatch="//////", edgecolor="white", lw=0)
            ax.bar(xi, n, width=0.82, fill=False, edgecolor=FL.STYLE["hair"], lw=FL.STYLE["lw_thin"])
            fw = th["fwer_validation"][f"{R}|{M}"]
            for f in ("fwer", "n_exceed", "round"):
                F.key("c", "legend (caption)", fw[f], f"expA.fwer.{R}.{M}.{f}")
            nul = app["inference_A"]["nulls"]["round2_restricted" if int(fw["round"]) == 2 else "round1"]
            blk = re.search(r"validation (n\d{4}-n\d{4})", nul).group(1)
            F.key("c", "legend (caption)", blk, f"expA.fwer.{R}.{M}.block")
            out[f"{R}|{M}"]["fwer"] = {"fwer": fw["fwer"], "n_exceed": fw["n_exceed"], "round": fw["round"], "block": blk}
    # P4 group EEG cross-check (3b derived value vs pooled EEG|M1 eu10 / n)
    chk = out["EEG|M1"]["eu10"] / out["EEG|M1"]["n"]
    assert abs(chk - vals_b[(4, 5)]) < 1e-12, (chk, vals_b[(4, 5)])
    ax.set_xlim(-0.7, 13.7)
    ax.set_ylim(0, 1800)
    ax.set_yticks([0, 600, 1200, 1800], labels=["0", "600", "1,200", "1,800"])
    ax.set_ylabel("maps (10 mm per-cluster), of 1,800", labelpad=1.5)
    ax.set_xticks([g * 3 + j for g in range(5) for j in range(2)], labels=[m for _ in readouts for m in maps],
                  fontsize=FL.STYLE["fs_tick"])
    ax.tick_params(axis="x", length=0, pad=1.0)
    FL.clean(ax)
    for g, R in enumerate(readouts):
        ax.text(g * 3 + 0.5, -0.085, FL.MOD_LABEL[R], transform=ax.get_xaxis_transform(), ha="center", va="top",
                fontsize=FL.STYLE["fs_label"])
    FL.save_values(vfile, {"panel": "Fig3c", "segments": out, "n": 1800,
                           "check_group_P4_EEG": {"pooled_EEG_M1_eu10_over_n": chk, "fig3b_value": vals_b[(4, 5)]}})
    F.panel("c", family="C", plotted="Exp A pooled source maps (all 36 cells x 50 realisations = 1,800 per bar) for five "
            "readouts and two maps, stacked: clean (10 mm); detected, with a cluster peak beyond 20 mm; no cluster peak "
            "within 10 mm. Colour = map (M1, M2d); fill style = category. Realised FWER per readout and map in the legend "
            "only (JOINT|M2d 8.2 %, 41/500, gated, round 2, block n1500-n1999, wherever 752 appears).",
            criterion="10 mm per-cluster", segments=out, values_file=FL.rel(vfile),
            names={"M1": FL.NAMES["M1"], "M2d": FL.NAMES["M2d"]})


def panel_d(fig, F, c16):
    x0, y0, w, h = BOX["d"]
    fu = c16["fusion"]
    subs = fu["subjects"]
    arms = [("G", "gradiometers", "MEG"), ("E", "EEG", "EEG"), ("GE", "fusion", "JOINT")]  # Exp C axis label fusion (gradiometers + EEG; fix pass E4); Exp A keeps JOINT
    ax = FL.axes_mm(fig, x0 + 25.0, y0 + 8.0, 38.0, 40.0)
    ys = [0, 1, 2]
    jit = np.linspace(-0.16, 0.16, len(subs))
    lo_all, hi_all = [], []
    for y, (a, lab, mod) in zip(ys, arms):
        e = fu["arms"][a]
        pl = np.asarray(e["per_listener"], float)
        assert len(pl) == len(subs) == len(set(subs))
        col = FL.MOD[mod]
        mk = FL.MOD_MARKER[mod]
        ax.scatter(pl, y + jit, s=7, marker=mk, facecolor="white", edgecolor=col, linewidth=0.5, zorder=3)
        lo, hi = e["t_ci95"]
        ax.plot([lo, hi], [y - 0.32] * 2, color=col, lw=0.8, solid_capstyle="butt", zorder=4)
        ax.scatter([e["mean"]], [y - 0.32], s=16, marker=mk, facecolor=col, edgecolor=col, linewidth=0.5, zorder=5)
        lo_all += [lo, pl.min()]
        hi_all += [hi, pl.max()]
        F.key("d", "mean marker", e["mean"], f"expC.fusion.{a}.mean")
        F.key("d", "interval low", lo, f"expC.fusion.{a}.t_lo")
        F.key("d", "interval high", hi, f"expC.fusion.{a}.t_hi")
        F.key("d", "legend (caption)", e["d_z"], f"expC.fusion.{a}.d_z")
        for i, s in enumerate(subs):
            F.key("d", "listener point", float(pl[i]), f"expC.fusion.{a}.listener.{s}")
        F.key("d", f"N = {len(pl)}", len(pl), f"expC.fusion.{a}.N")
    ax.axvline(0, color=FL.STYLE["hair"], lw=FL.STYLE["lw_thin"], zorder=1)
    ax.set_yticks(ys, labels=[a[1] for a in arms])
    ax.set_ylim(2.6, -0.7)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    FL.clean(ax, left=True)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("A1 partial ρ (H1), crossnobis", labelpad=1)
    ax.text(1.0, 1.0, f"N = {len(subs)}", transform=ax.transAxes, ha="right", va="bottom", fontsize=FL.STYLE["fs_tick"],
            color=FL.STYLE["ink2"])
    hl = [Line2D([], [], ls="", marker="o", ms=2.6, mfc="white", mec=FL.STYLE["ink2"], mew=0.5),
          Line2D([], [], ls="-", marker="o", ms=4.0, color=FL.STYLE["ink2"], lw=0.8)]
    fig.legend(handles=hl, labels=["listener", "mean, 95% t-interval"], loc="upper left", ncol=1,
               fontsize=FL.STYLE["fs_tick"], handlelength=1.6, handletextpad=0.4, borderaxespad=0, borderpad=0,
               labelspacing=0.3, bbox_to_anchor=((x0 + 25.0) / W, 1 - (y0 + 57.5) / H))
    F.panel("d", family="I", plotted="Exp C: mean A1 partial Spearman rho (frozen covariates, crossnobis, olc; H1 = mean "
            "over the 5 windows inside 50-200 ms) of gradiometers, EEG and JOINT (gradiometers + EEG) on the joint epoch set "
            f"(epochs retained under both rejections), N = {len(subs)} listeners with MEG and EEG sensor data; interval = mean +- "
            f"t(0.975, {len(subs) - 1}) SD / sqrt({len(subs)}); open markers = listeners (deterministic vertical offsets "
            f"{[round(float(v), 3) for v in jit]} in listener order {subs}). The bootstrap interval is not drawn.",
            N=len(subs), listeners=subs, names={"rows": "RSA, crossnobis distance (sensor rows, no code)"},
            source="real/q2mod/results/c16/group_c16.json fig_3d arms G, E, GE")


def main():
    F = FL.Fig4(STEM, __file__, {"a": "A", "b": "M", "c": "C", "d": "I"})
    pr = F.json(Q2 / "predictions.json")
    sm = F.json(Q2 / "summary.json")
    th = F.json(Q2 / "thresholds.json")
    c16 = F.json(C16)
    regv = F.json(REGV)["values"]
    app = F.json(Q2.parent / "APPENDIX_DV-B13_B14.json")
    nheads = len(app["design_A"]["heads"])
    fig = FL.figure(W, H)
    res = FL.place_map(fig, F, "Fig3a", *BOX["a"][:2])
    F.panel("a", family="A", executor="EXEC-FIG", package="$F/maps/Fig3a", composed=res is not None)
    vals_b = panel_b(fig, F, pr, regv, nheads)
    panel_c(fig, F, sm, th, vals_b, app)
    panel_d(fig, F, c16)
    for k, b in BOX.items():
        FL.letter4(fig, b[0], b[1], k)
    F.facts["boxes_mm"] = BOX
    F.facts["band_shift_mm"] = {"rows": ["c", "d"], "up_mm": BAND_SHIFT, "rule": "lead D5: internal white band "
                                "between rows a-b and c-d <= 5 mm (was 6.3 mm)"}
    F.facts["letter_zone_violations"] = FL.zone_check(fig, BOX)
    F.save(fig)


if __name__ == "__main__":
    main()
