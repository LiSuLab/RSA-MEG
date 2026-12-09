"""Registry batch R3 (lead 2026-12-09): writes local_integrity/code/r3_spec_v4.json, the entry list layer_R3 of
v4_numbers.py builds from. The spec holds key names, source paths, json paths, ops, format hints and descriptions only:
every value is read later by the builder from the file named (alias) or recomputed by its op (computation). This
script reads the source files to find the paths (e.g. the settings of q2_pareto, the cells of a Fig S4 share, the
heads of predictions.json) and asserts each path exists and that each cross-check pair agrees; it types no value.

Sections (R3_BATCH_LIST.md): A result labels, B caption-fact values, C design / display, D software, G1-G9, E writers.
Derived sources: v4/local_integrity/derived_r3/*.json (derive_r3_local.py) and the read-only mirror
v4/results_remote/mirror_r3/ (derive_r3_mat_remote.py, MANIFEST.md).

Usage: python3 -I -B make_r3_spec.py          (writes the spec; prints its md5 and the entry count)"""
import hashlib
import json
import re
import sys
import time
from collections import OrderedDict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
OUT = HERE.parent / "r3_spec_v4.json"

DER = "v4/local_integrity/derived_r3"
MIR = "v4/results_remote/mirror_r3/figures/v4"
MAT = f"{MIR}/values_r3/r3_mat_values.json"
FWHM = f"{MIR}/maps/values/impulse_fwhm.json"
CHKF = "v4/results_remote/v4/checkers_local/CHK-FIG"
CHKR = "v4/results_remote/v4/checkers_local/CHK-REAL"
FV = "v4/figures/values"
FO = "v4/figures/out"
EXPA = "v4/results_remote/v4/sim/q2mod/results"
APPX1 = "v4/results_remote/v4/sim/q2mod/APPENDIX_DV-B13_B14_addendum1.json"
E17 = "v4/results_remote/v4/real/q2mod/results/e17/group_e17.json"
V3G = "v3/results_remote/real/group"
V3SIM = "v3/results_remote/sim"
SIMCFG = "v3/repo_release/v3/sim/code/sim_config.json"
G3REP = "v3/results_remote/sim_qc/REPORT_SIM_G3.json"


def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def absp(r):
    return ROOT / r


INPUTS = OrderedDict()
_cache = {}


def J(r):
    if r not in _cache:
        INPUTS[r] = md5(absp(r))
        _cache[r] = json.load(open(absp(r), encoding="utf-8"))
    return _cache[r]


def at(r, jp):
    o = J(r)
    for x in jp:
        o = o[x]
    return o


def need(c, msg):
    if not c:
        raise SystemExit("make_r3_spec: " + msg)


ENTRIES = []
KEYS = set()


def ent(key, layer, kind, item, desc, file=None, jp=None, op=None, inputs=None, param=None, hint=None, xc=None,
        v3_original=None, derived_by=None):
    need(key not in KEYS, f"duplicate key {key}")
    KEYS.add(key)
    e = OrderedDict(key=key, layer=layer, kind=kind)
    if file is not None:
        at(file, jp)  # the path must exist
        e["file"], e["json_path"] = file, list(jp)
    else:
        for f, p in inputs:
            at(f, p)
        e["op"], e["inputs"] = op, [[f, list(p)] for f, p in inputs]
        if param is not None:
            e["param"] = param
    if hint is not None:
        e["hint"] = hint
    e["description"] = desc
    e["item"] = item
    if xc is not None:
        f, p, role = xc[:3]
        at(f, p)
        e["crosscheck"] = OrderedDict(file=f, json_path=list(p), role=role)
        if len(xc) > 3:
            e["crosscheck"]["rel_tol"] = xc[3]
    if v3_original:
        e["v3_original"] = v3_original
    if derived_by:
        e["derived_by"] = derived_by
    ENTRIES.append(e)
    return key


DLOC = "v4/local_integrity/code/derive_r3/derive_r3_local.py"
DREM = "v4/local_integrity/code/derive_r3/derive_r3_mat_remote.py (run on the Mac Studio; mirror_r3/MANIFEST.md)"
CF = OrderedDict()   # caption-fact NEEDS_KEY -> key   ("<Fig>#<index>" -> key)
NOT_KEYED = []       # values R3 cannot key, with the reason


def cf(fig, idx, key):
    rec = J(f"{FO}/{fig}.caption_facts.json")["numbers"][idx]
    need(rec.get("key") == "NEEDS_KEY", f"{fig} numbers[{idx}] is not a NEEDS_KEY record")
    CF[f"{fig}#{idx}"] = key


def cf_find(fig, pred):
    hits = [i for i, n in enumerate(J(f"{FO}/{fig}.caption_facts.json")["numbers"]) if n.get("key") == "NEEDS_KEY"
            and pred(n)]
    need(len(hits) == 1, f"{fig}: {len(hits)} NEEDS_KEY records match")
    return hits[0]


# ============================================================================================ A. result labels
def section_A():
    # Fig 4c cluster sites by side (recomputed, asserted equal to CHK-FIG)
    f = f"{DER}/fig4c_sites.json"
    c = f"{CHKF}/chk_fig4c_midline.json"
    for side, cfield in (("right", "right_x_gt_5mm"), ("midline", "midline_abs_x_le_5mm"),
                         ("left", "left_x_lt_minus5mm")):
        need(at(f, ["values", side]) == at(c, [cfield]), f"fig4c {side} differs from CHK-FIG")
        ent(f"v3ref.fig4c.cluster_sites.{side}", "v3ref_r3", "result", "A1",
            f"Fig 4c gradiometer cluster sites ({side}; mean device x vs the midline_mm rule of the MATLAB stack), "
            "recomputed from v3 group_sensor_sl.json and the listeners' gradiometer positions",
            file=f, jp=["values", side], xc=(c, [cfield], "CHK-FIG chk_fig4c_midline.json (independent checker)"),
            derived_by=DLOC)
    ent("v3ref.fig4c.cluster_sites.n", "v3ref_r3", "result", "A1", "number of Fig 4c cluster sites", file=f,
        jp=["values", "n_cluster_sites"], hint="d", xc=(c, ["n_cluster_sites"], "CHK-FIG chk_fig4c_midline.json"),
        derived_by=DLOC)
    # Fig 1d EEG extremes (grand average at 100 ms)
    f = f"{DER}/fig1d_eeg.json"
    c = f"{CHKF}/chk_fig1d.json"
    pre = "v3ref.fig1d.eeg_100ms"
    ent(pre + ".argmax_channel", "v3ref_r3", "result", "A2", "Fig 1d EEG map (group average, 100 ms): electrode of "
        "the maximum", file=f, jp=["values", "argmax_channel"], derived_by=DLOC)
    k = ent(pre + ".max_uV", "v3ref_r3", "result", "A2", "Fig 1d EEG map: maximum (microvolt)", file=f,
            jp=["values", "max_uV"], hint=".2f", xc=(c, ["eeg_range_uV", 1], "CHK-FIG chk_fig1d.json eeg_range_uV "
                                                     "(float64 recomputation from the epochs)", 1e-5), derived_by=DLOC)
    cf("Fig1", cf_find("Fig1", lambda n: n.get("panel") == "d" and "EEG maximum" in n.get("name", "")), k)
    ent(pre + ".argmin_channel", "v3ref_r3", "result", "A2", "Fig 1d EEG map: electrode of the minimum", file=f,
        jp=["values", "argmin_channel"], derived_by=DLOC)
    ent(pre + ".min_uV", "v3ref_r3", "result", "A2", "Fig 1d EEG map: minimum (microvolt)", file=f,
        jp=["values", "min_uV"], hint=".2f", xc=(c, ["eeg_range_uV", 0], "CHK-FIG chk_fig1d.json eeg_range_uV", 1e-5),
        derived_by=DLOC)
    # the electrode the writer's marker names as frontopolar (an identifier; not a data extreme, see the report)
    ent(pre + ".value_uV.EEG002", "v3ref_r3", "result", "A2", "Fig 1d EEG map: value at EEG002 (microvolt; the "
        "electrode the MAIN-Q3-01 marker names)", file=f, jp=["values", "value_uV", "EEG002"], hint=".2f",
        derived_by=DLOC)
    # P3 / P5 head groups (Exp A per-head directions)
    f = f"{DER}/heads_direction.json"
    P = f"{EXPA}/predictions.json"
    heads = list(at(P, ["per_head_descriptive"]))
    for pr in ("P3", "P5"):
        for g, rec in at(f, ["values", pr]).items():
            ent(f"expA.perhead.direction.{pr}.{g}.heads", "expA_r3", "result", "A3" if pr == "P3" else "A4",
                f"Exp A heads whose {pr} direction is '{rec['label']}' (predictions.json per_head_descriptive)",
                file=f, jp=["values", pr, g, "heads"], derived_by=DLOC)
            ent(f"expA.perhead.direction.{pr}.{g}.n_heads", "expA_r3", "result", "A3" if pr == "P3" else "A4",
                f"number of Exp A heads whose {pr} direction is '{rec['label']}'", op="count_true",
                inputs=[(P, ["per_head_descriptive", h, pr, "direction"]) for h in heads], param=rec["label"],
                hint="d")
            need(sum(1 for h in heads if at(P, ["per_head_descriptive", h, pr, "direction"]) == rec["label"]) ==
                 len(rec["heads"]), f"{pr} {g}: head count differs")
    # DV-C18 example listener and the Fig 1b example channels / segment
    dv = f"{FV}/Fig1/dvc18_example_listener.json"
    k = ent("expC.dvc18.example_listener", "expC_r3", "result", "A5", "DV-C18 example listener (largest "
            "leave-one-out pair-RMS field r among the dual-system listeners); dvc18_example_listener.json 'winner'",
            file=dv, jp=["winner"], xc=(f"{DER}/dvc18.json", ["values", "winner_recomputed"],
                                       "argmax of r_candidates, recomputed by derive_r3_local.py"))
    cf("Fig1", 0, k)
    f = f"{DER}/fig1b_example.json"
    names = {"grad": "gradiometer", "mag": "magnetometer", "eeg": "EEG"}
    for i, ch in enumerate(("grad", "mag", "eeg"), 1):
        k = ent(f"expC.dvc18.example.channel.{ch}", "expC_r3", "result", "A6", f"Fig 1b example {names[ch]} channel "
                "(frozen example_participant.py rule; C2C6_example_E13.npz provenance)", file=f,
                jp=["values", "channels", ch], derived_by=DLOC)
        cf("Fig1", i, k)
    for j, end in enumerate(("start", "end")):
        k = ent(f"expC.dvc18.example.segment_story_s.{end}", "expC_r3", "result", "A6", f"Fig 1b example segment "
                f"{end} (story time, s; C2C6_example_E13.npz provenance)", file=f, jp=["values", "segment_story_s", j],
                hint=".2f", derived_by=DLOC)
        CF.setdefault("Fig1#4", [])
        CF["Fig1#4"].append(k)


# ============================================================================================ B. caption facts
def section_B():
    # ---- Fig 1b group curves: n and the maximum of the drawn mean
    f = f"{FV}/Fig1/fig1b_group_curves.values.json"
    for ch, idx in (("grad", 7), ("mag", 9), ("eeg", 11)):
        n = ent(f"v3ref.fig1b.group_curve.{ch}.n", "v3ref_r3", "result", "B", f"Fig 1b group curve ({ch}): listeners",
                file=f, jp=["curves", ch, "n"], hint="d")
        m = ent(f"v3ref.fig1b.group_curve.{ch}.max_mean", "v3ref_r3", "result", "B",
                f"Fig 1b group curve ({ch}): maximum of the drawn mean", op="max",
                inputs=[(f, ["curves", ch, "mean", i]) for i in range(len(at(f, ["curves", ch, "mean"])))], hint=".2f",
                xc=(f"{DER}/fig1b_curves.json", ["values", ch, "max_mean"], "derive_r3_local.py fig1b_curves"))
        cf("Fig1", idx, [n, m])
    # ---- Fig 1c group RDM and Fig S10 listener RDMs
    f = f"{DER}/rdm_stats.json"
    ks = [ent(f"v3ref.fig1c.group_H1_rdm.{s}", "v3ref_r3", "result", "B", f"Fig 1c group-mean H1 RDM: {s}", file=f,
              jp=["values", "group", s], hint="d" if s == "n_pairs" else ".3f", derived_by=DLOC)
          for s in ("n_pairs", "min", "max")]
    cf("Fig1", 15, ks)
    cfs = J(f"{FO}/FigS10.caption_facts.json")["numbers"]
    subs = list(at(f, ["values", "listeners"]))
    for i, s in enumerate(subs):
        need(cfs[i]["field"].endswith(f"/{i}") and cfs[i]["shown_as"].startswith(s + " "), f"Fig S10 row {i}")
        ks = [ent(f"v3ref.figS10.{s}.H1_rdm.{st}", "v3ref_r3", "result", "B", f"Fig S10 listener {s} H1 RDM: {st}",
                  file=f, jp=["values", "listeners", s, st], hint="d" if st == "n_pairs" else ".3f", derived_by=DLOC)
              for st in ("n_pairs", "min", "max")]
        cf("FigS10", i, ks)
    # ---- Fig 1d colour limits (CHK-FIG record of the MATLAB values file; checked against its own recomputation)
    c = f"{CHKF}/chk_fig1d.json"
    for nm, lim, mc, idx in (("grad_mean_of_rms", "grad_variant", "grad_variant_mean_of_listener_rms", 17),
                             ("grad_rms_of_ga", "grad", "grad", None), ("mag", "mag", "mag", 19),
                             ("eeg", "eeg", "eeg", 21)):
        k = ent(f"chk.fig.fig1d.colour_limit.{nm}", "chk_r3", "checker", "B", f"Fig 1d colour limit ({nm}; "
                "fig1d_json_colour_limits = the MATLAB values file)", file=c, jp=["fig1d_json_colour_limits", lim, 1],
                hint=".2f", xc=(c, ["matlab_compare", mc, "expected_clim", 1], "CHK-FIG recomputation (expected_clim)",
                                1e-6))
        if idx is not None:
            cf("Fig1", idx, k)
    # ---- Fig 2a
    f = f"{FV}/Fig2/fig2a.values.json"
    g = "v3/figures/inputs/fig2a_generator_example.json"
    for i, fld in enumerate(("n_sources", "n_conditions")):
        k = ent(f"v3ref.fig2a.{fld}", "v3ref_r3", "result", "B", f"Fig 2a example: {fld}", file=f, jp=[fld], hint="d",
                xc=(g, [fld], "v3 generator example (fig2a_generator_example.json)"))
        cf("Fig2", i, k)
    for fld, idx in (("vmax_current", 2), ("end_tick_current", None), ("vmax_estimate", 3),
                     ("end_tick_estimate", None), ("clip_percentile", None)):
        k = ent(f"v3ref.fig2a.{fld}", "v3ref_r3", "result", "B", f"Fig 2a colour scale: {fld}", file=f, jp=[fld],
                hint=".2f" if fld != "clip_percentile" else ".0f")
        if idx is not None:
            cf("Fig2", idx, k)
    # ---- Fig 2c / Fig S8 colour maximum; M2 peak errors are existing keys
    c = f"{CHKF}/chk_fig2e.json"
    k = ent("chk.fig.fig2e.colour_vmax", "chk_r3", "checker", "B", "Fig 2c and Fig S8 colour-scale maximum (max of the "
            "MEG and EEG MATLAB vmax)", op="max", inputs=[(c, ["meg_matlab_vmax"]), (c, ["eeg_matlab_vmax"])],
            hint=".2f")
    cf("Fig2", 759, k)
    cf("FigS8", 0, k)
    for fig, mod, base in (("Fig2", "meg", 760), ("FigS8", "eeg", 1)):
        labels = at(c, [f"{mod}_matlab_ple_labels"])
        cells = list(at(c, [f"{mod}_cells"]))
        need(len(labels) == len(cells) == 4, "Fig 2e cells")
        for j, cell in enumerate(cells):
            rec = J(f"{FO}/{fig}.caption_facts.json")["numbers"][base + j]
            need(rec["name"].endswith(cell), f"{fig} caption fact {base + j} names {rec['name']}, not {cell}")
            cf(fig, base + j, f"v3ref.fig2e.{mod}.{cell.replace('|', '~')}.M2_peak_error_geo_mm (existing)")
    # ---- Fig 3a (MATLAB inputs, mirrored derive)
    for nm, fld, idx in (("HG", "patch_union_vertices_HG", 8), ("STG", "patch_union_vertices_STG", 17),
                         ("IFG", "patch_union_vertices_IFG", 26)):
        k = ent(f"expB.fig3a.patch_union_vertices.{nm}", "expB_r3", "result", "B", f"Fig 3a {nm} patch-union vertices "
                "(fig3a_inputs.mat)", file=MAT, jp=["fig3a", fld], hint="d",
                xc=(MAT, ["fig3a", f"patch_index_entries_{nm}"], "same .mat: entries of the patch index"),
                derived_by=DREM)
        cf("Fig3", idx, k)
    ks = [ent(f"expB.fig3a.{nm}", "expB_r3", "result", "B", f"Fig 3a ratio map: {nm} (fig3a_inputs.mat)", file=MAT,
              jp=["fig3a", fld], hint=h, derived_by=DREM)
          for nm, fld, h in (("n_vertices_beyond_clim", "n_beyond_clim", "d"), ("n_lh_vertices", "n_lh_vertices", ",d"),
                             ("frac_beyond_clim", "frac_beyond_clim", ".1%"), ("ratio_db_min", "ratio_lh_min", ".1f"),
                             ("ratio_db_max", "ratio_lh_max", ".1f"), ("n_heads", "n_heads_expB", "d"))]
    cf("Fig3", 27, ks[:3])
    # ---- Fig 3b: P4 EEG = P4 rate_a - (JOINT - EEG)
    P = f"{EXPA}/predictions.json"
    b = f"{FV}/Fig3/fig3b_values.json"
    col = at(b, ["columns"]).index("P4|EEG")
    for i, row in enumerate(at(b, ["rows"])):
        h = row["row"]
        if h in at(P, ["per_head_descriptive"]):
            ins = [(P, ["per_head_descriptive", h, "P4", "rate_a"]), (P, ["per_head_descriptive", h, "P4",
                                                                         "rate_JOINT_minus_EEG"])]
            key = f"expA.fig3b.{h}.P4.rate_EEG"
        else:
            need(h == "group map", f"Fig 3b row {h}")
            ins = [(P, ["predictions", "P4", "rate_a"]), (P, ["predictions", "P4", "joint_minus_eeg", "point"])]
            key = "expA.fig3b.group_map.P4.rate_EEG"
        k = ent(key, "expA_r3", "result", "B", f"Fig 3b P4 EEG rate ({h}) = P4 rate_a (JOINT) minus the JOINT - EEG "
                "difference", op="sub", inputs=ins, hint=".2f",
                xc=(b, ["rows", i, "cols", col], "Fig 3b values file (EXEC-FIG)", 1e-12))
        cf("Fig3", cf_find("Fig3", lambda n, i=i, col=col: n.get("field") == f"rows/{i}/cols/{col}"), k)
    # ---- Fig 3c
    S = f"{EXPA}/summary.json"
    cv = f"{FV}/Fig3/fig3c_values.json"
    for seg in at(cv, ["segments"]):
        base = ["source", seg, "pooled_detections", "all"]
        sk = seg.replace("|", "~")
        k1 = ent(f"expA.fig3c.{sk}.beyond20", "expA_r3", "result", "B", f"Fig 3c {seg}: detected (eu10) minus clean "
                 "(eu10)", op="sub", inputs=[(S, base + ["eu10"]), (S, base + ["clean_eu10"])], hint="d",
                 xc=(cv, ["segments", seg, "beyond20"], "Fig 3c values file (EXEC-FIG)"))
        k2 = ent(f"expA.fig3c.{sk}.none10", "expA_r3", "result", "B", f"Fig 3c {seg}: realisations minus detected "
                 "(eu10)", op="sub", inputs=[(S, base + ["n"]), (S, base + ["eu10"])], hint="d",
                 xc=(cv, ["segments", seg, "none10"], "Fig 3c values file (EXEC-FIG)"))
        cf("Fig3", cf_find("Fig3", lambda n, seg=seg: n.get("field") == f"segments/{seg}/beyond20"), k1)
        cf("Fig3", cf_find("Fig3", lambda n, seg=seg: n.get("field") == f"segments/{seg}/none10"), k2)
    # ---- Fig 4b / 4c, Fig 5b
    f = f"{FV}/Fig4/fig4b.values.json"
    cf("Fig4", 798, ent("v3ref.fig4b.vmax", "v3ref_r3", "result", "B", "Fig 4b data max |rho|", file=f, jp=["vmax"],
                        hint=".3f"))
    cf("Fig4", 799, ent("v3ref.fig4b.clim", "v3ref_r3", "result", "B", "Fig 4b colour limit (vmax rounded up to 2 "
                        "decimals)", file=f, jp=["clim"], hint=".2f"))
    cf("Fig4", 781, ent("v3ref.fig4c.colour_limit", "v3ref_r3", "result", "B", "Fig 4c colour limit: max |group mean "
                        "A1 partial rho| over the gradiometer sites (sensor_searchlight_and_topo.npz)",
                        file=f"{DER}/fig4c_clim.json", jp=["values", "clim_max"], hint=".3f", derived_by=DLOC))
    f = f"{FV}/Fig5/fig5b.values.json"
    cf("Fig5", 1536, ent("v3ref.fig5b.vmax", "v3ref_r3", "result", "B", "Fig 5b colour limit", file=f, jp=["vmax"],
                         hint=".3f"))
    cf("Fig5", 1537, ent("v3ref.fig5b.end_tick", "v3ref_r3", "result", "B", "Fig 5b colour-bar end tick", file=f,
                         jp=["end_tick"], hint=".3f"))
    # ---- Fig 6a PSF ranges, Fig 6c sim reps
    D9 = "v4/results_remote/v4/sim/q1_v4/results/D9_psf.json"
    f6 = f"{FV}/Fig6/fig6a.values.json"
    for mod in ("meg", "eeg"):
        sites = list(at(D9, ["table", "psf", mod]))
        ins = [(D9, ["table", "psf", mod, s, "sd_halfmax_mm"]) for s in sites]
        for st in ("min", "max"):
            k = ent(f"q1v4.fig6a.psf_sd_halfmax_mm.{mod}.{st}", "q1v4_r3", "result", "B", f"Fig 6a {mod.upper()} PSF "
                    f"spread: {st} over the {len(sites)} patches (D9_psf.json sd_halfmax_mm)", op=st, inputs=ins,
                    hint=".1f", xc=(f6, ["psf_range", mod, st], "Fig 6a values file (EXEC-FIG)"))
            cf("Fig6", cf_find("Fig6", lambda n, mod=mod, st=st: n.get("field") == f"psf_range/{mod}/{st}"), k)
    f6c = f"{FV}/Fig6/fig6c.values.json"
    for fld, rep in (("n_reps_main", "M1"), ("n_reps_variant", "M1rep2")):
        k = ent(f"v3ref.sim_config.design.{fld}", "v3ref_r3", "design", "B", f"v3 sim_config design/{fld}", file=SIMCFG,
                jp=["design", fld], hint="d", xc=(f6c, ["sim_reps", rep], "Fig 6c values file (EXEC-FIG)"))
        cf("Fig6", cf_find("Fig6", lambda n, rep=rep: n.get("field") == f"sim_reps/{rep}"), k)
    # ---- Fig S2, S7, S9 (maps)
    f = f"{DER}/figS2.json"
    cf("FigS2", 0, ent("v3ref.figS2.colour_limit", "v3ref_r3", "result", "B", "Fig S2 colour limit: max |crossnobis "
                       "A1 per participant| (C4_maps.npz)", file=f, jp=["values", "vmax"], hint=".3f",
                       xc=(MAT, ["export_record", "FigS2", "vmax"], "export_inputs_v4.json record (mirrored)"),
                       derived_by=DLOC))
    cf("FigS2", 1, ent("v3ref.figS2.end_tick", "v3ref_r3", "result", "B", "Fig S2 colour-bar end tick (2 significant "
                       "digits, truncated)", file=f, jp=["values", "end_tick"], hint=".2f", derived_by=DLOC))
    f = f"{DER}/figS7.json"
    k = ent("v3ref.figS7.n_vertex_maps_beyond_clim", "v3ref_r3", "result", "B", "Fig S7 shown vertex-maps beyond the "
            "colour limit", file=f, jp=["values", "n_beyond_clim"], hint="d",
            xc=(MAT, ["export_record", "FigS7", "n_beyond_6_shown"], "export_inputs_v4.json record"), derived_by=DLOC)
    k2 = ent("v3ref.figS7.n_shown_vertex_maps", "v3ref_r3", "result", "B", "Fig S7 shown vertex-maps (|t| at or "
             "above the map threshold)", file=f, jp=["values", "n_shown_vertex_maps"], hint=",d",
             xc=(MAT, ["export_record", "FigS7", "n_shown_vertex_maps"], "export_inputs_v4.json record"),
             derived_by=DLOC)
    ent("v3ref.figS7.n_maps", "v3ref_r3", "result", "B", "Fig S7 maps (distances x HuBERT layers)", file=f,
        jp=["values", "n_maps"], hint="d", xc=(MAT, ["export_record", "FigS7", "n_maps"], "export_inputs_v4.json record"),
        derived_by=DLOC)
    cf("FigS7", 53, [k, k2])
    for nm, fv, fe, idx, h in (("rsa", "vmax_rsa", "vmax_rsa", 29, ".3f"), ("encoding", "vmax_enc", "vmax_enc", 31, ".2f"),
                               ("crosstalk_per_mille", "ctf_max", "ctf_max_per_mille", 33, ".1f")):
        k = ent(f"v3ref.figS9.colour_limit.{nm}", "v3ref_r3", "result", "G9", f"Fig S9 colour limit ({nm}; "
                "figS9_inputs.mat)", file=MAT, jp=["figS9", fv], hint=h,
                xc=(MAT, ["export_record", "FigS9", fe], "export_inputs_v4.json record (Python export)"),
                derived_by=DREM)
        cf("FigS9", idx, k)
    for nm, fv, idx, h in (("rsa", "end_tick_rsa", 30, ".3f"), ("encoding", "end_tick_enc", 32, ".2f"),
                           ("crosstalk_per_mille", "end_tick_ctf", 34, ".1f")):
        cf("FigS9", idx, ent(f"v3ref.figS9.end_tick.{nm}", "v3ref_r3", "result", "G9", f"Fig S9 colour-bar end tick "
                             f"({nm}; 2 significant digits, truncated, mv4_floor_sig)", file=MAT, jp=["figS9", fv],
                             hint=h, derived_by=DREM))
    cf("FigS9", 35, ent("v3ref.figS9.n_vertices_without_encoding_data", "v3ref_r3", "result", "G9", "vertices without "
                        "encoding-model data in every listener (srcregr_maps.npz valid_all false)",
                        file=f"{DER}/srcregr.json", jp=["values", "n_vertices_without_data"], hint="d",
                        xc=(MAT, ["figS9", "n_vertices_without_encoding_data"], "figS9_inputs.mat (mirrored derive)"),
                        derived_by=DLOC))
    ent("v3ref.figS9.n_vertices", "v3ref_r3", "result", "G9", "Fig S9 vertices (both hemispheres)",
        file=f"{DER}/srcregr.json", jp=["values", "n_vertices"], hint=",d",
        xc=(MAT, ["figS9", "n_vertices"], "figS9_inputs.mat (mirrored derive)"), derived_by=DLOC)
    # ---- Fig S11
    f = f"{FV}/FigS11/figS11.values.json"
    for fld, idx, h in (("vmax_t", 516, ".1f"), ("end_tick_t", 517, ".0f"), ("vmin_F", 518, ".0f"),
                        ("vmax_F", 519, ".2f"), ("end_tick_F", 520, ".1f")):
        xc = None
        if fld == "vmax_t":
            k = ent("v3ref.figS11.vmax_t", "v3ref_r3", "result", "B", "Fig S11 t colour limit: max |t| over the method "
                    "rows", op="max", inputs=[(f, ["rows", r, "max_abs_t"]) for r in at(f, ["rows"])], hint=h,
                    xc=(f, ["vmax_t"], "Fig S11 values file (vmax_t)"))
        else:
            k = ent(f"v3ref.figS11.{fld}", "v3ref_r3", "result", "B", f"Fig S11 colour scale: {fld}", file=f, jp=[fld],
                    hint=h, xc=xc)
        cf("FigS11", idx, k)
    # ---- Fig S12: existing C8 keys
    for idx, j in ((65, 0), (66, 1)):
        cf("FigS12", idx, f"expE.grp.c8.M1.observed_window_ms.{j} (existing)")
    # ---- Fig S4 shares (v3 cell summaries)
    section_B_figS4()


def section_B_figS4():
    cfp = f"{FO}/FigS4.caption_facts.json"
    vf = f"{FV}/FigS4/figS4.values.json"
    rx_sum = re.compile(r"^sum over the (\d+) patch cells (\S+) of (\w+) / \d+$")
    rx_div = re.compile(r"^(\S+) (\w+) / n_realisations$")
    for idx, n in enumerate(J(cfp)["numbers"]):
        if n.get("key") != "NEEDS_KEY":
            continue
        fld = n["field"]
        need(fld.startswith("shares/"), f"Fig S4 field {fld}")
        rest = fld[len("shares/"):]
        mod = rest.split("/")[1]
        cs = f"{V3SIM}/cell_summary_{mod}.json"
        cells = J(cs)["cells"]
        key = "v3ref.figS4.share." + ".".join(rest.split("/"))
        m = rx_sum.match(n["derivation"])
        if m:
            k, tmpl, field = int(m.group(1)), m.group(2), m.group(3)
            rx = re.compile("^" + re.escape(tmpl).replace(re.escape("<patch>"), "(.+)") + "$")
            hit = [c for c in cells if rx.match(c)]
            need(len(hit) == k, f"Fig S4 {fld}: {len(hit)} cells match {tmpl}")
            ins = [(cs, ["cells", c, field]) for c in hit] + [(cs, ["cells", c, "n_realisations"]) for c in hit]
            ent(key, "v3ref_r3", "result", "B", f"Fig S4 share: sum of {field} over the {k} patch cells {tmpl} / "
                "their realisations (v3 cell_summary)", op="sum_ratio", inputs=ins, param={"n_num": k}, hint=".2f",
                xc=(vf, ["shares", rest], "Fig S4 values file (EXEC-FIG)"))
        else:
            m = rx_div.match(n["derivation"])
            need(m is not None, f"Fig S4 {fld}: derivation {n['derivation']!r}")
            cell, field = m.group(1), m.group(2)
            need(cell in cells, f"Fig S4 {fld}: cell {cell} not in {cs}")
            ent(key, "v3ref_r3", "result", "B", f"Fig S4 share: {cell} {field} / n_realisations (v3 cell_summary)",
                op="div", inputs=[(cs, ["cells", cell, field]), (cs, ["cells", cell, "n_realisations"])], hint=".2f",
                xc=(vf, ["shares", rest], "Fig S4 values file (EXEC-FIG)"))
        cf("FigS4", idx, key)


# ============================================================================================ C. design / display
def section_C():
    cc = ["code_constants"]
    k = ent("meta.display.maps.outline_smoothing.n_iterations", "meta_r3", "design", "C", "truth-region outline "
            "smoothing: iterations (v4_cfg.m smooth_iter; code line in r3_mat_values.json)", file=MAT,
            jp=cc + ["smooth_iter", "value"], hint="d", xc=(FWHM, ["smooth_iter_cfg", "value"], "impulse_fwhm.json "
                                                                                              "(EXEC-FIG measurement)"),
            derived_by=DREM)
    for surf in ("white", "inflated"):
        for st, h in (("mean", ".1f"), ("sd", ".1f"), ("median", ".1f"), ("min", ".1f"), ("max", ".1f"), ("n", "d")):
            ent(f"meta.display.maps.outline_smoothing.fwhm_mm.{surf}.{st}", "meta_r3", "design", "C",
                f"FWHM (mm, from the impulse-response sigma) of the outline smoothing on the {surf} surface: {st} over "
                "the impulses (impulse_fwhm.json)", file=FWHM, jp=["results", surf, "fwhm_from_sigma_mm", st], hint=h)
    ent("meta.display.maps.outline_smoothing.n_impulses", "meta_r3", "design", "C", "impulses measured "
        "(impulse_fwhm.json method.impulses)", file=FWHM, jp=["method", "impulses"], hint="d")
    ent("meta.display.maps.b9_fragment_max_vertices", "meta_r3", "design", "C", "B9 display cleanup: fragments of at "
        "most this many vertices are not drawn (mv4_truth_display.m)", file=MAT,
        jp=cc + ["b9_fragment_max_vertices", "value"], hint="d", derived_by=DREM)
    ent("meta.display.maps.b9_hole_size_filled", "meta_r3", "design", "C", "B9 display cleanup: holes of this many "
        "vertices are filled (mv4_truth_display.m)", file=MAT, jp=cc + ["b9_hole_size_filled", "value"], hint="d",
        derived_by=DREM)
    for fig in ("fig2c", "figS8"):
        ent(f"meta.display.{fig}.threshold_ratio", "meta_r3", "design", "C" if fig == "fig2c" else "E",
            f"{'Fig 2c' if fig == 'fig2c' else 'Fig S8'} display threshold of the ratio colour (v4_cfg.m disp_thr_ratio,"
            " shared by Fig 2e/2c and Fig S8)", file=MAT, jp=cc + ["disp_thr_ratio", "value"], hint=".1f",
            derived_by=DREM)
    ent("meta.display.fig4c.midline_mm", "meta_r3", "design", "C", "Fig 4c midline rule: |x| at most this many mm "
        "(v4_cfg.m midline_mm; second file chk_fig4c_midline.py)", file=MAT, jp=cc + ["midline_mm", "value"], hint="d",
        xc=(f"{DER}/fig4c_sites.json", ["values", "threshold_mm"], "derive_r3_local.py fig4c_sites (used threshold)"),
        derived_by=DREM)
    ent("meta.display.fig3a.ratio_clim_db", "meta_r3", "design", "C", "Fig 3a ratio colour limit (dB; v4_cfg.m)",
        file=MAT, jp=cc + ["fig3a_clim_db", "value"], hint="d", xc=(MAT, ["fig3a", "ratio_clim_db"], "fig3a_inputs.mat"),
        derived_by=DREM)
    ent("meta.display.figS7.clim_t", "meta_r3", "design", "C", "Fig S7 t colour limit (v4_cfg.m; second file "
        "v4_figS7.m)", file=MAT, jp=cc + ["figS7_clim_t", "value"], hint="d",
        xc=(f"{DER}/figS7.json", ["values", "clim_t"], "derive_r3_local.py figS7"), derived_by=DREM)


# ============================================================================================ D / G5. software
def section_D():
    sv = f"{FV}/software_versions.json"
    pre = "meta.software.figure"
    ent(f"{pre}.matlab.version_string", "meta_r3", "design", "D", "MATLAB version string (software_versions.json)",
        file=sv, jp=["matlab", "version"])
    ent(f"{pre}.matlab.version", "meta_r3", "design", "D", "MATLAB product version", file=sv,
        jp=["matlab", "product_version"])
    ent(f"{pre}.matlab.release", "meta_r3", "design", "D", "MATLAB release (from matlab.release)", op="regex",
        inputs=[(sv, ["matlab", "release"])], param={"pattern": r"(R\d{4}[ab])"},
        xc=None)
    ent(f"{pre}.matlab.update", "meta_r3", "design", "D", "MATLAB update number (from matlab.version)", op="regex",
        inputs=[(sv, ["matlab", "version"])], param={"pattern": r"Update (\d+)", "type": "int"}, hint="d")
    ent(f"{pre}.fieldtrip.version", "meta_r3", "design", "D", "FieldTrip version (ft_version, from the release "
        "folder name)", file=sv, jp=["fieldtrip", "ft_version"])
    rp = at(sv, ["required_products"])
    i = [j for j, r in enumerate(rp) if r["name"] == "Signal Processing Toolbox"]
    need(len(i) == 1, "Signal Processing Toolbox entry")
    ent(f"{pre}.signal_processing_toolbox.version", "meta_r3", "design", "D", "Signal Processing Toolbox version "
        "(matlab.codetools.requiredFilesAndProducts)", file=sv, jp=["required_products", i[0], "version"])
    for pk, fld in (("python", "python"), ("numpy", "numpy"), ("matplotlib", "matplotlib"), ("pillow", "Pillow")):
        ent(f"meta.software.compose.{pk}.version", "meta_r3", "design", "D", f"{fld} version of the figure composer "
            "(software_versions.json python_compose)", file=sv, jp=["python_compose", fld])
    # G5 analysis stack
    cr = f"{EXPA}/chance_rates.json"
    dm = "v4/results_remote/v4/sim/q1_v4/results/D_manifest.json"
    for pk in ("python", "numpy", "scipy"):
        ent(f"meta.software.analysis.{pk}.version", "meta_r3", "design", "G5", f"{pk} version of the analysis runs "
            "(Exp A chance_rates.json provenance)", file=cr, jp=["provenance", pk],
            xc=(dm, ["provenance", pk], "Q1 v4 D_manifest.json provenance"))
    ent("meta.software.analysis.mne.version", "meta_r3", "design", "G5", "MNE-Python version of the analysis runs "
        "(Exp A chance_rates.json provenance)", file=cr, jp=["provenance", "mne"],
        xc=("v3/results_remote/real/qc/story_pipeline_facts.json", ["story_pipeline_software", "mne_version"],
            "v3 story pipeline facts"))
    hu = "v3/results_remote/real/models/d8/C_hubert_features.json"
    for pk in ("torch", "transformers"):
        ent(f"meta.software.analysis.{pk}.version", "meta_r3", "design", "G5", f"{pk} version of the HuBERT feature "
            "extraction (C_hubert_features.json)", file=hu, jp=[pk],
            xc=("v3/results_remote/real/models/d8/D_q14_features.json", [pk], "D_q14_features.json"))


# ============================================================================================ G. Methods / W-SUPP
def section_G():
    # G1 tau_A
    gs = f"{V3G}/group_sensor.json"
    hk = "H2/olc/crossnobis/tauA"
    for fld, h in (("mean", ".3f"), ("p_one_sided", ".2f"), ("n", "d"), ("n_signs", ",d")):
        ent(f"v3ref.group_sensor.H2_olc_crossnobis.tauA.{fld}", "v3ref_r3", "result", "G1", f"H2 Kendall tau_A "
            f"sensitivity (group_sensor.json hypotheses/{hk}): {fld}", file=gs, jp=["hypotheses", hk, fld], hint=h)
    # G2 SSS settings
    mx = f"{CHKF}/chk_maxwell.json"
    runs = []
    for s, rec in at(mx, ["per_listener"]).items():
        for i, r in enumerate(rec["runs"]):
            need(len(r["max_info"]) == 1, f"{s} run {i}: {len(r['max_info'])} max_info entries")
            runs.append(["per_listener", s, "runs", i, "max_info", 0])
    need(len(runs) == at(mx, ["n_runs_total"]), "chk_maxwell run count")
    for fld in ("in_order", "out_order", "nfree"):
        for st in ("min", "max"):
            ent(f"chk.fig.maxwell.sss.{fld}.{st}", "chk_r3", "checker", "G2", f"Maxwell filter {fld}: {st} over the "
                f"{len(runs)} runs (chk_maxwell.json max_info)", op=st, inputs=[(mx, r + [fld]) for r in runs],
                hint="d")
    ent("chk.fig.maxwell.sss.n_runs_without_max_st", "chk_r3", "checker", "G2", "runs whose Maxwell record has no "
        "temporal extension (max_st empty)", op="count_true", inputs=[(mx, r + ["max_st"]) for r in runs], param={},
        hint="d")
    ent("chk.fig.maxwell.sss.any_max_st", "chk_r3", "checker", "G2", "any run with temporal SSS (proc_history_summary)",
        file=mx, jp=["proc_history_summary", "any_max_st"])
    # G3 whitened rank
    wr = ["M1_P5", "numbers", "whitened_ranks_per_head"]
    hs = list(at(APPX1, wr))
    for st in ("min", "max"):
        ent(f"expB.appx1.M1_P5.whitened_rank_MEG.{st}", "expB_r3", "design", "G3", f"MEG whitened rank: {st} over the "
            f"{len(hs)} Exp A heads (APPENDIX_DV-B13_B14_addendum1.json)", op=st,
            inputs=[(APPX1, wr + [h, "rank_MEG"]) for h in hs], hint="d")
    # G4 segment margin
    ent("meta.display.fig1b.segment_margin_s", "meta_r3", "design", "G4", "Fig 1b example segment: margin before the "
        "first and after the last target (s; example_participant.py line, cross-checked with the v3 original)",
        file=f"{DER}/fig1b_example.json", jp=["values", "segment_margin_s"], hint=".0f", derived_by=DLOC)
    # G6 Table S13
    ts = f"{FV}/TableS13_values.json"
    recs = at(ts, ["records"])
    fmap = (("n_detected", ["n_detected"], "d"), ("n", ["n"], "d"), ("sd_median_detected", ["sd_median_detected"], ".1f"),
            ("sd_ci95.lo", ["sd_ci95", 0], ".1f"), ("sd_ci95.hi", ["sd_ci95", 1], ".1f"))
    tmap = {"n_detected": "n_detected", "n": "n_realisations", "sd_median_detected": "sd_median_detected_mm",
            "sd_ci95.lo": "sd_ci95_lo_mm", "sd_ci95.hi": "sd_ci95_hi_mm"}
    for ri, rec in enumerate(recs):
        mod, site, si = rec["modality"], rec["site"], rec["setting_index"]
        src = f"{V3SIM}/q2_pareto_{mod}.json"
        need(J(src) is not None and INPUTS[src] == J(ts)["inputs_md5"][f"sim/results/q2_pareto_{mod}.json"],
             f"q2_pareto_{mod}.json md5 differs from TableS13_values inputs")
        fr = f"{site}|crossnobis"
        st = at(src, ["fronts", fr, "settings", si])
        need(st["index"] == si, "setting index")
        for nm, jp, h in fmap:
            tk = rec[tmap[nm]]
            orig = tk["key"]
            if orig is None:  # no detected realisation: the source stores NaN / null, which is not a registry value
                need(rec["n_detected"]["value"] == 0 and tk["value"] is None, f"Table S13 record {ri} {nm}: no key")
                NOT_KEYED.append(OrderedDict(
                    what=f"Table S13 {mod.upper()} {site} crossnobis setting {si} {nm}",
                    path=f"{src}:fronts/{fr}/settings/{si}/" + "/".join(str(x) for x in jp),
                    reason="n_detected = 0 (key v3ref.q2_pareto.%s.%s~crossnobis.settings.%d.n_detected): the SD is "
                           "undefined and stored as NaN/null; the table cell shows a dash, no number" % (mod, site, si)))
                continue
            need(orig == f"num:results_remote/sim/q2_pareto_{mod}.json:fronts/{fr}/settings/{si}/" +
                 "/".join(str(x) for x in jp), f"Table S13 record {ri} {nm}: key {orig}")
            ent(f"v3ref.q2_pareto.{mod}.{site}~crossnobis.settings.{si}.{nm}", "v3ref_r3", "result", "G6",
                f"Table S13: {mod.upper()} {site} crossnobis setting {si} ({st['covariance']}, {st['radius_mm']:g} mm, "
                f"{st['method']}): {nm}", file=src, jp=["fronts", fr, "settings", si] + jp, hint=h,
                xc=(ts, ["records", ri, tmap[nm], "value"], "TableS13_values.json (EXEC-FIG)"), v3_original=orig)
    # G7 / G8 Table S3 (chkR2b top[0] = group_e17 cluster 0)
    ck = f"{CHKR}/chkR2b_e17_clusters_all_st.json"
    for t, rec in at(ck, ["tests"]).items():
        me, it, w = t.split("/")
        wn = "window" if w.startswith("window") else w
        cl0 = at(E17, [t, "clusters", 0])
        top = rec["top"][0]
        need(top["n_nodes"] == cl0["n_nodes"] and abs(top["mass"] - cl0["mass"]) <= 1e-9 * abs(cl0["mass"]) and
             top["p_fwer"] == cl0["p_fwer"], f"chkR2b {t} top[0] is not group_e17 cluster 0")
        pre = f"expE.c4.{me}.{it}.{wn}.cluster0"
        ent(pre + ".peak_label", "expE_r3", "result", "G7", f"Table S3: label at the peak of the smallest-p cluster "
            f"({t}; chkR2b top[0] = group_e17 cluster 0 by n_nodes, mass and p_fwer)", file=ck,
            jp=["tests", t, "top", 0, "peak", "label"])
        if wn == "spatiotemporal":
            for j, nm in enumerate(("t_first_window_start_ms", "t_last_window_start_ms")):
                ent(f"{pre}.{nm}", "expE_r3", "result", "G8", f"Table S3: {'first' if j == 0 else 'last'} window start "
                    f"(ms) of the smallest-p spatiotemporal cluster ({t})", file=ck,
                    jp=["tests", t, "top", 0, "windows_ms", j], hint="d")


# ============================================================================================ E. writer items
def section_E():
    f = f"{DER}/g3_blocks.json"
    for b, rec in at(f, ["values"]).items():
        need(at(G3REP, ["null_fwer_primary", "meg_U1_round2", "block_exceed_final_thr", rec["block"]]) ==
             rec["n_exceed"], f"G3 {b}")
        ent(f"v3ref.g3.meg_U1_round2.final_thr_noncalibration.{b}.fwer", "v3ref_r3", "result", "E",
            f"v3 G3 realised FWER of null block {rec['block']} under the final threshold (exceedances / block size; "
            "Table S7-04)", file=f, jp=["values", b, "fwer"], hint=".3f", derived_by=DLOC)


def main():
    section_A()
    section_B()
    section_C()
    section_D()
    section_G()
    section_E()
    # every caption-fact NEEDS_KEY record must be mapped
    n_need = 0
    for p in sorted((ROOT / FO).glob("*.caption_facts.json")):
        fig = p.name.split(".")[0]
        for i, n in enumerate(J(f"{FO}/{p.name}")["numbers"] if "numbers" in J(f"{FO}/{p.name}") else []):
            if n.get("key") == "NEEDS_KEY":
                n_need += 1
                need(f"{fig}#{i}" in CF, f"caption fact {fig}#{i} not mapped")
    me = Path(__file__).resolve()
    spec = OrderedDict(schema="v4-r3-spec-1",
                       description="Registry batch R3 (lead 2026-12-09): entries for layer_R3 of v4_numbers.py. "
                                   "Written by make_r3_spec.py; values are read or recomputed by the builder.",
                       caption_fact_map=OrderedDict(what="caption-fact NEEDS_KEY record (<Fig>#<numbers index>) -> "
                                                         "key(s); '(existing)' = a key already in the registry",
                                                    n=n_need, map=CF),
                       not_keyed=NOT_KEYED,
                       provenance=OrderedDict(script=str(me.relative_to(ROOT)), script_md5=md5(me),
                                              inputs_md5=INPUTS,
                                              utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())),
                       entries=ENTRIES)
    tmp = OUT.with_suffix(".part")
    tmp.write_text(json.dumps(spec, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(OUT)
    print("r3_spec_v4.json", md5(OUT), len(ENTRIES), "entries;", n_need, "caption-fact NEEDS_KEY mapped")


if __name__ == "__main__":
    sys.exit(main())
