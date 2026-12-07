"""schematics.py -- Fig 1a (pipeline) and Fig 2a (generator) schematics in the house style.

Ported from W-A's local_integrity/code/make_figs.py (fig1a, fig2a) and re-drawn at 180 mm with the
house fonts. Orchestrator ruling 2026-12-06: every design value is read from the RUN files, not the
spec:
  sim/code/sim_config.json   the run config; its md5 is asserted equal to the config_md5 stored in
                             sim/results/models.json
  sim/results/models.json    misspecification weights w_true / w_indep, achieved rho (DV-B8)
  sim/results/compute_plan.json  R, Q2 searchlight radii
  sim/results/snr_levels.json    energy levels
  sim/results/B0_inventory.json  head models per modality
Real data: real/results/C0_inventory.json (playbacks), real/models/token_table.json (target words),
group_sensor.json (RSA windows, N), group_source.json (N), sim thresholds_meg.json (quantile).
W-A's config_A.json is read ONLY for the glyph layout entry ("layout only" in its own origin field:
illustrative intensities); no design value is taken from it.
Method names follow SYNTHESIS_STORY_v2 section 1; "matched FWER" -> "null-calibrated thresholds" (R13).
No random numbers: the Fig 2a glyphs are deterministic illustrations, labelled as such.
"""
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, to_rgba
from matplotlib.patches import FancyBboxPatch, Rectangle
from scipy import stats

import figlib as FL

CFG_A = FL.FIGDIR / "inputs" / "config_A.json"
SIM_CONFIG = FL.V / "sim" / "code" / "sim_config.json"
TOKENS = FL.V / "real" / "models" / "token_table.json"
INPUTS = FL.FIGDIR / "inputs"
PLAYBACKS = {}
LAYOUT_BOX = {"round": 0.8, "pad": 1.0, "title_gap": 3.0, "line_gap": 1.18, "arrow_ms": 6.0, "fill_alpha": 0.10}
NEUTRAL = {"real": "#191919", "sim": "#666666", "badge_fill": "#f2a600", "badge_alpha": 0.22, "edge": "#191919"}  # lint: param (numerical constant, not data)
GLYPH_DIV = ["#1b64be", "#efefef", "#d42f30"]
APARC_READABLE = {"transversetemporal": "transverse temporal", "superiortemporal": "superior temporal",
                  "parsopercularis": "pars opercularis"}
RULE_READABLE = {"mid_lateral": "mid-lateral", "nearest_gen_vertex_to_label_centroid": "centroid"}
CODE_READABLE = {"uniform": "uniform gain", "heterogeneous": "heterogeneous gain", "mixed": "mixed",
                 "pure_pattern": "pure pattern"}
HEMI_READABLE = {"lh": "left hemisphere", "rh": "right hemisphere"}


def glyph_layout(fobj):
    """W-A's illustrative glyph intensities (config_A 'glyph', origin 'layout only')."""
    return fobj.json(CFG_A)["schematic"]["glyph"]["value"]


def run_design(fobj):
    """Design values of the simulation as run. Returns (values, sources) for the ledger."""
    sc = fobj.json(SIM_CONFIG)
    mo = fobj.json(FL.SIM / "models.json")
    cp = fobj.json(FL.SIM / "compute_plan.json")
    sl = fobj.json(FL.SIM / "snr_levels.json")
    b0 = fobj.json(FL.SIM / "B0_inventory.json")
    assert FL.md5(SIM_CONFIG) == mo["provenance"]["config_md5"], "sim_config.json is not the run config"
    assert cp["R"] == sc["grid"]["R"]
    assert [int(r) for r in cp["q2_radii"]] == [int(r) for r in sc["q2"]["searchlight_radii_mm"]]
    assert np.isclose(mo["w_true"], sc["arms"]["misspec"]["w_true"])
    assert np.isclose(mo["w_indep"], sc["arms"]["misspec"]["w_indep"])
    cfg, mod, cpf, slf, b0f = SIM_CONFIG, FL.SIM / "models.json", FL.SIM / "compute_plan.json", \
        FL.SIM / "snr_levels.json", FL.SIM / "B0_inventory.json"
    D, S = {}, {}

    def put(key, value, f, field):
        D[key], S[key] = value, (f, field)

    put("n_conditions", sc["design"]["n_conditions"], cfg, "design/n_conditions")
    put("n_reps", sc["design"]["n_reps_main"], cfg, "design/n_reps_main")
    put("n_features", sc["design"]["n_features"], cfg, "design/n_features")
    put("model_rdm", sc["design"]["model_rdm"], cfg, "design/model_rdm")
    put("codes", sc["codes"]["list"], cfg, "codes/list")
    put("hetero", [sc["codes"]["hetero_gain_mean"], sc["codes"]["hetero_gain_sd"]], cfg,
        "codes/hetero_gain_mean, codes/hetero_gain_sd")
    put("mixed_frac", sc["codes"]["mixed_energy_fractions"], cfg,
        "codes/mixed_energy_fractions (energy fractions; amplitude weights = their square roots, generator.code_matrix)")
    put("sites", sc["grid"]["sites"], cfg, "grid/sites")
    put("site_labels", {k: sc["sites"][k]["label"] for k in sc["grid"]["sites"]}, cfg, "sites/<site>/label")
    put("site_rules", {k: sc["sites"][k]["rule"] for k in sc["grid"]["sites"]}, cfg, "sites/<site>/rule")
    put("hemi", sc["sites"]["hemi"], cfg, "sites/hemi")
    put("radii", [int(r) for r in sc["patch_radii_mm"]], cfg, "patch_radii_mm")
    put("spacing", sc["generation"]["spacing"], cfg, "generation/spacing")
    put("n_bg", sc["generation"]["n_background_dipoles"], cfg, "generation/n_background_dipoles")
    put("jit", [sc["generation"]["trans_jitter_translation_mm"], sc["generation"]["trans_jitter_rotation_deg"]], cfg,
        "generation/trans_jitter_translation_mm, generation/trans_jitter_rotation_deg")
    put("levels", sorted(sl["Q_nAm"].keys()), slf, "Q_nAm (keys)")
    put("level_secondary", sc["amplitude"]["level_secondary"], cfg, "amplitude/level_secondary")
    put("pilot_level", sc["hq1"]["level"], cfg, "hq1/level (= the level whose SNR defines S2, snr_levels S2_definition)")
    put("R", cp["R"], cpf, "R")
    put("inverses", sc["inverse"]["methods_main"], cfg, "inverse/methods_main")
    put("sl_radius", int(sc["methods"]["searchlight_radius_mm"]), cfg, "methods/searchlight_radius_mm")
    put("n_cal", sc["inference"]["n_null_calib"], cfg, "inference/n_null_calib")
    put("n_val", sc["inference"]["n_null_valid"], cfg, "inference/n_null_valid")
    put("q", sc["inference"]["threshold_quantile"], cfg, "inference/threshold_quantile")
    put("q2_radii", [int(r) for r in cp["q2_radii"]], cpf, "q2_radii")
    put("q2_covs", sc["q2"]["covariances"], cfg, "q2/covariances")
    put("q2_norms", list(sc["q2"]["normalisations"].keys()), cfg, "q2/normalisations (keys)")
    put("q2_cell", {"code": sc["q2"]["code"], "level": sc["q2"]["level"], "sites": sc["q2"]["sites"],
                    "radius_mm": int(sc["q2"]["radius_mm"])}, cfg, "q2/code, level, sites, radius_mm")
    put("two", sc["arms"]["two_source"], cfg, "arms/two_source")
    put("mis", sc["arms"]["misspec"], cfg, "arms/misspec (code, site, radius_mm, level, inverse)")
    put("w_true", mo["w_true"], mod, "w_true")
    put("w_indep", mo["w_indep"], mod, "w_indep")
    put("rho_ach", mo["misspec_rdm_spearman_rho_achieved"], mod, "misspec_rdm_spearman_rho_achieved")
    put("n_hm_meg", b0["virtual_groups"]["N_meg"], b0f, "virtual_groups/N_meg")
    put("n_hm_eeg", b0["virtual_groups"]["N_eeg"], b0f, "virtual_groups/N_eeg")
    return D, S


def rec(fobj, panel, D, S, key, shown):
    f, field = S[key]
    fobj.num(panel, shown, D[key], f, field)
    return shown


def _box(ax, x, y, w, h, title, body, edge, fill=True, ha="center", title_fs=None, fc=None):
    face = fc if fc is not None else (to_rgba(edge, LAYOUT_BOX["fill_alpha"]) if fill else "none")
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={LAYOUT_BOX['round']}",
                                fc=face, ec=edge, lw=FL.STYLE["lw_thin"]))
    pad = LAYOUT_BOX["pad"]
    tx = x + w / 2 if ha == "center" else x + pad
    fs_t = title_fs or FL.STYLE["fs_text"]
    if title:
        ax.text(tx, y + h - pad, title, ha=ha, va="top", fontsize=fs_t, fontweight="bold")
    if body:
        off = LAYOUT_BOX["title_gap"] * fs_t / FL.STYLE["fs_text"] if title else 0
        ax.text(tx, y + h - pad - off, "\n".join(body), ha=ha, va="top", fontsize=FL.STYLE["fs_tick"],
                linespacing=LAYOUT_BOX["line_gap"])


def _arrow(ax, x1, y1, x2, y2, colour=None):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="-|>", lw=FL.STYLE["lw_thin"], color=colour or FL.STYLE["ink"],
                                shrinkA=0, shrinkB=0, mutation_scale=LAYOUT_BOX["arrow_ms"]))


def canvas(ax, w, h):
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.axis("off")


def patch_name(site, radius):
    return f"{site}-{int(radius)}"


# ---------------------------------------------------------------------------------------------
# Fig 1a
# ---------------------------------------------------------------------------------------------
LAYOUT_1A = {"title_a": 2.5, "note_a": 6.2, "row_h": 21.0, "row_a_top": 9.0, "title_b": 31.5, "row_b_top": 35.0,
             "row_b_h": 22.0, "q2_top": 60.0, "q2_h": 10.5, "x0": 0.5, "box_w": 26.2, "gap": 3.0, "badge_w": 28.0, "indent": 4.0}


def playbacks_per_modality(fobj, c0, gs, gsrc):
    """Playbacks per word by cohort (B8). Read from the registered Methods facts (METHODS_FACTS_REPS.json,
    METHODS_FACTS_COHORT.json; read-only copies in figures/inputs, md5 recorded) and checked against their source,
    real/results/C0_inventory.json (source md5 asserted; every range recomputed from C0 and asserted equal).
    MEG and EEG sensor: retained single playbacks per word, min over words and listeners to max (reps_per_word_*);
    MEG source: playbacks in the source-eligible runs (source_playbacks), min-max over the source cohort."""
    reps = fobj.json(INPUTS / "METHODS_FACTS_REPS.json")
    coh = fobj.json(INPUTS / "METHODS_FACTS_COHORT.json")
    c0_md5 = FL.md5(FL.REAL / "C0_inventory.json")
    assert reps["source_md5"] == c0_md5 and coh["source_md5"] == c0_md5
    mem = c0["members"]
    cohort = {k: [s for s, v in mem.items() if k in v["cohorts"]] for k in ("meg_sensor", "eeg_sensor", "meg_source")}
    assert len(cohort["meg_sensor"]) == gs["n_meg"] and len(cohort["eeg_sensor"]) == gs["n_eeg"]
    assert len(cohort["meg_source"]) == gsrc["n_meg"]
    out = {}
    for k, fld in (("meg_sensor", "reps_per_word_meg"), ("eeg_sensor", "reps_per_word_eeg")):
        lo = min(reps["members"][s][fld]["min"] for s in cohort[k])
        hi = max(reps["members"][s][fld]["max"] for s in cohort[k])
        assert lo == min(mem[s]["v3_single_playback"][fld]["min"] for s in cohort[k])
        assert hi == max(mem[s]["v3_single_playback"][fld]["max"] for s in cohort[k])
        out[k] = fobj.num("a", f"{lo}–{hi}" if lo != hi else f"{hi}", [lo, hi], INPUTS / "METHODS_FACTS_REPS.json",
                          f"members/<{k} listener>/{fld}/{{min,max}} (min of min, max of max)",
                          note="checked equal to real/results/C0_inventory.json members/<s>/v3_single_playback")
    sp = [coh["members"][s]["source_playbacks"] for s in cohort["meg_source"]]
    sp_c0 = [sum(mem[s]["playbacks_per_run"][r] for r in mem[s]["v2_meg_source"]["runs"]) for s in cohort["meg_source"]]
    assert sp == sp_c0
    out["meg_source"] = fobj.num("a", f"{min(sp)}–{max(sp)}" if min(sp) != max(sp) else f"{max(sp)}", [min(sp), max(sp)],
                                 INPUTS / "METHODS_FACTS_COHORT.json",
                                 "members/<meg_source listener>/source_playbacks (min-max)",
                                 note="checked equal to C0_inventory playbacks_per_run summed over v2_meg_source/runs")
    out["definition"] = {"meg_sensor": "retained single playbacks per word (min over words and listeners - max)",
                         "eeg_sensor": "retained single playbacks per word (min over words and listeners - max)",
                         "meg_source": "playbacks in each listener's source-eligible runs (min - max over listeners)",
                         "cohorts": cohort}
    PLAYBACKS.update(out)
    return out


def round2_recalibration(fobj, thr, D):
    """B9: keys recalibrated in round 2 (thresholds_meg.json round2_keys); counts read from the file and checked
    against its file lists and the null manifest (manifest_null_meg.json)."""
    keys = thr["round2_keys"]
    assert keys == [f"MNE|U1|{D['sl_radius']}"], keys
    n_cal, n_val = thr["n_calibration_round2"], thr["n_validation_round2"]
    assert len(thr["calibration_files_round2"]) == n_cal and len(thr["validation_files_round2"]) == n_val
    man = fobj.json(FL.SIM / "manifest_null_meg.json")
    have = {Path(k).name for k in man["md5"]}
    assert all(f in have for f in thr["calibration_files_round2"] + thr["validation_files_round2"])
    assert not set(thr["validation_files_round2"]) & set(thr["calibration_files_round2"] + thr["validation_files"])
    assert thr["fwer_validation"][keys[0]]["round"] == 2 and thr["fwer_not_controlled"] == []
    fobj.num("a", f"{n_cal:,}", n_cal, FL.SIM / "thresholds_meg.json", "n_calibration_round2",
             note="= len(calibration_files_round2); every file listed in manifest_null_meg.json")
    fobj.num("a", f"{n_val:,}", n_val, FL.SIM / "thresholds_meg.json", "n_validation_round2",
             note="= len(validation_files_round2); fresh (disjoint from all round-1 files); in manifest_null_meg.json")
    fobj.num("a", "MEG U1 (H_Q1)", keys, FL.SIM / "thresholds_meg.json", "round2_keys")
    return {"label": "MEG U1 (H_Q1)", "round": thr["round"], "n_cal": n_cal, "n_val": n_val, "keys": keys,
            "rule": thr["round2_rule"]}


def fig1a(ax, fobj, W, H):
    """Draw the pipeline schematic into ax (mm canvas W x H, y measured from the top)."""
    D, S = run_design(fobj)
    G = LAYOUT_1A
    canvas(ax, W, H)
    Y = lambda top: H - top  # noqa: E731  (mm from the top -> data y)
    c0 = fobj.json(FL.REAL / "C0_inventory.json")
    gs = fobj.json(FL.GROUP / "group_sensor.json")
    gsrc = fobj.json(FL.GROUP / "group_source.json")
    tok = fobj.json(TOKENS)
    pbk = playbacks_per_modality(fobj, c0, gs, gsrc)
    n_words = fobj.num("a", str(len(tok)), len(tok), TOKENS, "len(token list) = target words")
    n_ms, n_ss = gs["n_meg"], gsrc["n_meg"]
    n_es, n_esrc = gs["n_eeg"], gsrc["n_eeg"]
    cohort = (f"MEG sensor N = {n_ms}; MEG source N = {n_ss}; EEG sensor N = {n_es}; "
              f"EEG source N = {n_esrc} (EEG: estimation only)")
    for v, fld, src in ((n_ms, "n_meg", FL.GROUP / "group_sensor.json"), (n_ss, "n_meg", FL.GROUP / "group_source.json"),
                        (n_es, "n_eeg", FL.GROUP / "group_sensor.json"), (n_esrc, "n_eeg", FL.GROUP / "group_source.json")):
        fobj.num("a", str(v), v, src, fld)
    win = gs["windows"]
    ep = [win[0][0], win[-1][1]]
    wwid, wstep = win[0][1] - win[0][0], win[1][0] - win[0][0]
    ep_s = [FL.minus(v) for v in ep]
    fobj.num("a", f"{ep_s[0]} to {ep_s[1]}", ep, FL.GROUP / "group_sensor.json",
             "windows[0][0], windows[-1][1] (span of the RSA windows = analysed epoch)")
    fobj.num("a", str(wwid), wwid, FL.GROUP / "group_sensor.json", "windows[0][1] - windows[0][0]")
    fobj.num("a", str(wstep), wstep, FL.GROUP / "group_sensor.json", "windows[1][0] - windows[0][0]")
    c_real, c_sim = NEUTRAL["real"], NEUTRAL["sim"]
    badge = dict(fc=to_rgba(NEUTRAL["badge_fill"], NEUTRAL["badge_alpha"]))
    xs = [G["x0"] + i * (G["box_w"] + G["gap"]) for i in range(5)]
    bx = xs[-1] + G["box_w"] + G["gap"]
    ax.text(G["x0"] + G["indent"], Y(G["title_a"]), "Story data (Q3): pre-specified analysis of an existing cohort",
            ha="left", va="top", fontsize=FL.STYLE["fs_label"], fontweight="bold", color=c_real)
    ax.text(G["x0"] + G["indent"], Y(G["note_a"]), cohort, ha="left", va="top", fontsize=FL.STYLE["fs_tick"],
            color=c_real)
    h = G["row_h"]
    ya = Y(G["row_a_top"] + h)
    rows_a = [
        ("Stimulus", [f"{n_words} target words", "from one narrative;", "playbacks per word:",
                      f"MEG sensor {pbk['meg_sensor']},", f"EEG sensor {pbk['eeg_sensor']},",
                      f"MEG source {pbk['meg_source']};", "forced-aligned timing"]),
        ("Epochs", [f"{ep_s[0]} to {ep_s[1]} ms,", "word-locked;", "overlap-corrected", "(and uncorrected)"]),
        ("Data RDMs", ["sensors, HG/STG ROIs,", "searchlight; crossnobis", "and correlation distance;",
                       f"{wwid}-ms windows,", f"{wstep}-ms step"]),
        ("Model comparison", ["frozen models:", "A1 onset acoustics (H1),", "B1 manner (H2);", "partial Spearman ρ"]),
        ("Group inference", ["H1, H2: one-sided", "exact sign-flip;", "time courses and maps:", "two-sided cluster mass"]),
    ]
    for i, (t, b) in enumerate(rows_a):
        _box(ax, xs[i], ya, G["box_w"], h, t, b, c_real)
        if i:
            _arrow(ax, xs[i - 1] + G["box_w"], ya + h / 2, xs[i], ya + h / 2, c_real)
    _box(ax, bx, ya, G["badge_w"], h, "Q3", ["Do frozen acoustic and", "manner models appear,", "when, and where?"],
         NEUTRAL["edge"], title_fs=FL.STYLE["fs_letter"], **badge)
    _arrow(ax, xs[-1] + G["box_w"], ya + h / 2, bx, ya + h / 2)
    ax.text(G["x0"] + G["indent"], Y(G["title_b"]),
            "Simulation (Q1, Q2): one generator; every method runs on the same simulated data", ha="left", va="top",
            fontsize=FL.STYLE["fs_label"], fontweight="bold", color=c_sim)
    h = G["row_b_h"]
    yb = Y(G["row_b_top"] + h)
    thr = fobj.json(FL.SIM / "thresholds_meg.json")
    assert np.isclose(thr["quantile"], D["q"])
    q_pct = f"{thr['quantile']:.0%}".rstrip("%")
    fobj.num("a", q_pct, thr["quantile"], FL.SIM / "thresholds_meg.json",
             "quantile shown as a percentile; equals sim_config inference/threshold_quantile")
    r2 = round2_recalibration(fobj, thr, D)
    r = D["radii"]
    rec(fobj, "a", D, S, "n_conditions", str(D["n_conditions"]))
    rec(fobj, "a", D, S, "n_reps", str(D["n_reps"]))
    rec(fobj, "a", D, S, "codes", str(len(D["codes"])))
    rec(fobj, "a", D, S, "sites", str(len(D["sites"])))
    rec(fobj, "a", D, S, "radii", f"{r[0]} or {r[1]}")
    rec(fobj, "a", D, S, "spacing", D["spacing"])
    rec(fobj, "a", D, S, "n_bg", str(D["n_bg"]))
    rec(fobj, "a", D, S, "n_hm_meg", str(D["n_hm_meg"]))
    rec(fobj, "a", D, S, "n_hm_eeg", str(D["n_hm_eeg"]))
    rec(fobj, "a", D, S, "inverses", " / ".join(D["inverses"]))
    rec(fobj, "a", D, S, "sl_radius", str(D["sl_radius"]))
    rec(fobj, "a", D, S, "n_cal", str(D["n_cal"]))
    rec(fobj, "a", D, S, "n_val", str(D["n_val"]))
    inv = D["inverses"]
    rows_b = [
        ("Generator (Fig 2a)", [f"{D['n_conditions']} conditions ×", f"{D['n_reps']} repetitions;",
                                f"{len(D['codes'])} codes × {len(D['sites'])} sites", f"× patch {r[0]} or {r[1]} mm"]),
        ("Forward + noise", [f"dense {D['spacing']} forward,", "jittered transform;",
                             f"measured noise + {D['n_bg']}", "background dipoles;",
                             f"{D['n_hm_meg']} MEG, {D['n_hm_eeg']} EEG heads"]),
        ("Inverse", ["participants' operators;", f"{inv[0]} (primary),", f"{inv[1]} (secondary)"]),
        ("Seven methods", ["U1 variance map,", "U2 feature regression,", "U3 neighbourhood", "variance map;",
                           "RSA: M1 correlation,", "M2/M2d/M2e crossnobis", f"({D['sl_radius']}-mm searchlight)"]),
        ("Null-calibrated", [f"thresholds: {q_pct}th percentile", "of the null max statistic", f"({D['n_cal']} calibration",
                             f"+ {D['n_val']} validation nulls;", f"{r2['label']} round {r2['round']}:",
                             f"{r2['n_cal']:,} + {r2['n_val']:,} fresh)"]),
    ]
    for i, (t, b) in enumerate(rows_b):
        _box(ax, xs[i], yb, G["box_w"], h, t, b, c_sim)
        if i:
            _arrow(ax, xs[i - 1] + G["box_w"], yb + h / 2, xs[i], yb + h / 2, c_sim)
    _box(ax, bx, yb, G["badge_w"], h, "Q1", ["Detection and localisation:", "four-way outcome,", "peak error;",
                                             "H_Q1: M2 vs U1"], NEUTRAL["edge"], title_fs=FL.STYLE["fs_letter"], **badge)
    _arrow(ax, xs[-1] + G["box_w"], yb + h / 2, bx, yb + h / 2)
    q2c = D["q2_cell"]
    q2_cells = " and ".join(patch_name(s, q2c["radius_mm"]) for s in q2c["sites"])
    rec(fobj, "a", D, S, "q2_cell", f"{q2c['code']}, {q2c['level']}, {q2_cells}")
    rec(fobj, "a", D, S, "q2_covs", " / ".join(D["q2_covs"]))
    rec(fobj, "a", D, S, "q2_norms", " / ".join(D["q2_norms"]))
    rec(fobj, "a", D, S, "q2_radii", ", ".join(str(v) for v in D["q2_radii"]))
    q2x = xs[2]
    q2w = bx + G["badge_w"] - q2x
    yq = Y(G["q2_top"] + G["q2_h"])
    _box(ax, q2x, yq, q2w, G["q2_h"],
         f"Q2  Settings trade-off (simulation: {q2c['code']} code, {q2c['level']}, {q2_cells})",
         [f"inverse noise covariance ({' / '.join(D['q2_covs'])}) × crossnobis normalisation ({' / '.join(D['q2_norms'])})",
          f"× searchlight radius ({', '.join(str(v) for v in D['q2_radii'])} mm) → RDM fidelity vs spatial spread; "
          "Pareto fronts, bootstrap front frequency"], NEUTRAL["edge"], ha="left", **badge)
    for i in (2, 3):
        _arrow(ax, xs[i] + G["box_w"] / 2, yb, xs[i] + G["box_w"] / 2, yq + G["q2_h"], NEUTRAL["edge"])
    return {"design_source": FL.rel(SIM_CONFIG), "ported_from": "local_integrity/code/make_figs.py:fig1a",
            "playbacks_per_word": pbk, "null_recalibration_round2": r2}


# ---------------------------------------------------------------------------------------------
# Fig 2a
# ---------------------------------------------------------------------------------------------
LAYOUT_2A = {"header": 1.0, "top": 5.0, "left_x": 0.5, "left_w": 39.0, "mid_x": 42.5, "mid_w": 92.0,
             "right_x": 137.5, "right_w": 42.0, "cond_h": 20.5, "sites_h": 20.5, "gap": 2.0, "cell_h": 19.5,
             "two_h": 19.0, "mis_h": 22.0, "glyph_below_top": 11.0, "two_glyph_above_bottom": 5.5,
             "glyph_left": 4.5, "two_glyph_left": 7.0, "dot_r": 0.85, "dot_step": 2.35, "row_step": 2.6,
             "mean_gap": 2.0, "label_above": 0.75, "bottom_top": 48.5, "bottom_h": 9.0, "cell_gap": 2.0}


def rng_free_profile(n):
    """Deterministic, zero-mean, unit-scale profile over n sources (normal quantiles, fixed stride; W-A)."""
    q = stats.norm.ppf((np.arange(n) + 1) / (n + 1))
    stride = next(k for k in range(2, n) if np.gcd(k, n) == 1 and k > n // 3)
    return q[(np.arange(n) * stride) % n]


def code_glyphs(g, D):
    """Illustrative loadings per code; the code rules (gain law, mixing weights) are the run's (D)."""
    n = g["n_sources_drawn"]
    pos = np.arange(n) / (n - 1)
    d = np.asarray(g["condition_drive"], float)[: g["n_conditions_drawn"]]
    uni = np.repeat(d[:, None], n, axis=1)
    hm, hs = D["hetero"]
    a = np.abs(hm + hs * rng_free_profile(n))
    het = d[:, None] * a[None, :]
    cyc = np.asarray(g["pattern_cycles"], float)[:, None]
    ph = np.asarray(g["pattern_phase_frac"], float)[:, None]
    pat = np.cos(2 * np.pi * (cyc * pos[None, :] + ph))
    pat = pat - pat.mean(axis=1, keepdims=True)
    e = lambda m: np.sqrt(np.sum(m ** 2))  # noqa: E731
    pat = pat * e(uni) / e(pat)
    fu, fp = D["mixed_frac"]
    mix = np.sqrt(fu) * uni + np.sqrt(fp) * pat      # as generator.code_matrix: unit-power parts, sqrt weights
    mix = mix * e(uni) / e(mix)
    return {"uniform": uni, "heterogeneous": het, "mixed": mix, "pure_pattern": pat}


def _glyph(ax, x, y, M, cmap, vmax, with_mean=True, labels=None):
    G = LAYOUT_2A
    for c in range(M.shape[0]):
        yy = y - c * G["row_step"]
        for v in range(M.shape[1]):
            ax.add_patch(plt.Circle((x + v * G["dot_step"], yy), G["dot_r"], fc=cmap((M[c, v] / vmax + 1) / 2),
                                    ec=FL.STYLE["ink"], lw=FL.STYLE["lw_thin"]))
        if with_mean:
            mx = x + (M.shape[1] - 1) * G["dot_step"] + G["mean_gap"] + G["dot_step"]
            s = 2 * G["dot_r"]
            ax.add_patch(Rectangle((mx - G["dot_r"], yy - G["dot_r"]), s, s, fc=cmap((M[c].mean() / vmax + 1) / 2),
                                   ec=FL.STYLE["ink"], lw=FL.STYLE["lw_thin"]))
        if labels:
            ax.text(x - G["dot_step"], yy, labels[c], ha="right", va="center", fontsize=FL.STYLE["fs_tick"])


def fig2a(ax, fobj, W, H):
    D, S = run_design(fobj)
    g = glyph_layout(fobj)
    G = LAYOUT_2A
    canvas(ax, W, H)
    Y = lambda top: H - top  # noqa: E731
    cmap = LinearSegmentedColormap.from_list("glyph_div", GLYPH_DIV)
    gl = code_glyphs(g, D)
    vmax = max(np.abs(m).max() for m in gl.values())
    k = D["n_features"]
    edge, grey = NEUTRAL["edge"], FL.STYLE["ink"]
    fs = FL.STYLE["fs_label"]
    two, mis = D["two"], D["mis"]
    assert two["inverse"] == mis["inverse"] and two["strong"]["level"] == mis["level"]
    ax.text(G["left_x"] + LAYOUT_1A["indent"], Y(G["header"]), "Generator", ha="left", va="top", fontsize=fs,
            fontweight="bold")
    ax.text(G["mid_x"], Y(G["header"]), f"Encoding codes (A = patch sources × {k} loadings)", ha="left",
            va="top", fontsize=fs, fontweight="bold")
    ax.text(G["right_x"], Y(G["header"]), f"Extra arms ({mis['inverse']}, level {mis['level']})", ha="left",
            va="top", fontsize=fs, fontweight="bold")
    top = G["top"]
    rec(fobj, "a", D, S, "n_conditions", str(D["n_conditions"]))
    rec(fobj, "a", D, S, "n_reps", str(D["n_reps"]))
    rec(fobj, "a", D, S, "n_features", str(k))
    rec(fobj, "a", D, S, "model_rdm", D["model_rdm"])
    _box(ax, G["left_x"], Y(top + G["cond_h"]), G["left_w"], G["cond_h"], "Conditions and model",
         [f"{D['n_conditions']} conditions × {D['n_reps']} repetitions;",
          f"{k} features per condition,", "f(c) ~ N(0, I), drawn once;",
          f"true model RDM: {D['model_rdm'].capitalize()}", "distance of f(c); source activity",
          "s(v, c) = Σ A(v, k) f(c, k) over k"], edge)
    r = D["radii"]
    site_lines = []
    for s_ in D["sites"]:
        rule = RULE_READABLE.get(D["site_rules"][s_], "")
        extra = f", {rule}" if rule and rule != "centroid" else ""
        site_lines.append(f"{s_}: {APARC_READABLE.get(D['site_labels'][s_], D['site_labels'][s_])}{extra}")
    rec(fobj, "a", D, S, "hemi", HEMI_READABLE[D["hemi"]])
    rec(fobj, "a", D, S, "site_labels", "; ".join(site_lines))
    rec(fobj, "a", D, S, "site_rules", "mid-lateral (STG)")
    rec(fobj, "a", D, S, "radii", f"{r[0]} or {r[1]}")
    ys = top + G["cond_h"] + G["gap"]
    _box(ax, G["left_x"], Y(ys + G["sites_h"]), G["left_w"], G["sites_h"],
         f"Sites ({HEMI_READABLE[D['hemi']]})",
         site_lines + ["(aparc labels); patch = sources", f"within {r[0]} or {r[1]} mm (geodesic)"], edge)
    hm, hs = D["hetero"]
    fu, fp = D["mixed_frac"]
    rec(fobj, "a", D, S, "hetero", f"|N(mean {hm:g}, SD {hs:g})|")
    rec(fobj, "a", D, S, "mixed_frac", f"√{fu:g} · uniform + √{fp:g} · pattern")
    rec(fobj, "a", D, S, "codes", ", ".join(D["codes"]))
    body = {"uniform": ["A(v, k) = b(k) (patch moves as one)"],
            "heterogeneous": [f"A(v, k) = a(v) b(k), a(v) ~ |N(mean {hm:g}, SD {hs:g})|"],
            "mixed": [f"√{fu:g} · uniform + √{fp:g} · pattern (equal energy)"],
            "pure_pattern": ["A(v, k) ~ N(0, 1), centred: patch mean flat"]}
    cw = (G["mid_w"] - G["cell_gap"]) / 2
    n_drawn = g["n_sources_drawn"]
    for i, key in enumerate(D["codes"]):
        title = f"{i + 1}  {CODE_READABLE[key][0].upper()}{CODE_READABLE[key][1:]}"
        cx = G["mid_x"] + (i % 2) * (cw + G["cell_gap"])
        ctop = top + (i // 2) * (G["cell_h"] + G["cell_gap"])
        cy = Y(ctop + G["cell_h"])
        _box(ax, cx, cy, cw, G["cell_h"], title, body[key], grey, fill=False, ha="left")
        gx = cx + LAYOUT_BOX["pad"] + G["glyph_left"]
        gy = cy + G["cell_h"] - G["glyph_below_top"]
        _glyph(ax, gx, gy, gl[key], cmap, vmax, labels=[f"c{j + 1}" for j in range(gl[key].shape[0])])
        mx = gx + (n_drawn - 1) * G["dot_step"] + G["mean_gap"] + G["dot_step"]
        ly = gy + G["row_step"] * G["label_above"]
        ax.text(mx, ly, "mean", ha="center", va="bottom", fontsize=FL.STYLE["fs_tick"])
        ax.text(gx + (n_drawn - 1) * G["dot_step"] / 2, ly, "sources in patch", ha="center", va="bottom",
                fontsize=FL.STYLE["fs_tick"])
    rx, rwid = G["right_x"], G["right_w"]
    st, wk = two["strong"], two["weak"]
    ef = wk["energy_factor"]
    p_st, p_wk = patch_name(st["site"], st["radius_mm"]), patch_name(wk["site"], wk["radius_mm"])
    rec(fobj, "a", D, S, "two", f"strong {st['code']} {p_st} + weak {wk['code']} {p_wk} at {ef:g}× energy")
    ytwo = Y(top + G["two_h"])
    _box(ax, rx, ytwo, rwid, G["two_h"], "Two-source arm",
         [f"strong {CODE_READABLE[st['code']]} at {p_st} + weak",
          f"{CODE_READABLE[wk['code']]} at {p_wk} ({ef:g}× the energy)"], edge, ha="left")
    two_g = np.vstack([gl[st["code"]][0], gl[wk["code"]][0] * np.sqrt(ef)])
    _glyph(ax, rx + LAYOUT_BOX["pad"] + G["two_glyph_left"], ytwo + G["two_glyph_above_bottom"], two_g, cmap, vmax,
           with_mean=False, labels=[st["site"], wk["site"]])
    p_mis = patch_name(mis["site"], mis["radius_mm"])
    rec(fobj, "a", D, S, "mis", f"{mis['code']} code at {p_mis}, {mis['inverse']}, {mis['level']}")
    wt = rec(fobj, "a", D, S, "w_true", FL.fmt_num(D["w_true"]))
    wi = rec(fobj, "a", D, S, "w_indep", FL.fmt_num(D["w_indep"]))
    rho = rec(fobj, "a", D, S, "rho_ach", FL.fmt_num(D["rho_ach"]))
    _box(ax, rx, Y(top + G["two_h"] + G["gap"] + G["mis_h"]), rwid, G["mis_h"], "Misspecification arm",
         [f"{CODE_READABLE[mis['code']]} code at {p_mis}; methods are", "given a model RDM from features",
          f"{wt} f + {wi} g (g: independent draw;", "columns z-scored); its Spearman ρ",
          f"with the true model RDM = {rho}"], edge, ha="left")
    lv = D["levels"]
    j0, j1 = D["jit"]
    rec(fobj, "a", D, S, "levels", f"{len(lv)} levels, {lv[0]}–{lv[-1]}")
    rec(fobj, "a", D, S, "level_secondary", D["level_secondary"])
    rec(fobj, "a", D, S, "pilot_level", D["pilot_level"])
    rec(fobj, "a", D, S, "spacing", D["spacing"])
    rec(fobj, "a", D, S, "jit", f"{j0:g} mm, {j1:g}°")
    rec(fobj, "a", D, S, "R", str(D["R"]))
    _box(ax, G["left_x"], Y(G["bottom_top"] + G["bottom_h"]), W - G["left_x"] * 2, G["bottom_h"], None,
         [f"Amplitude: fixed source energy at {len(lv)} levels, {lv[0]}–{lv[-1]} (primary); fixed whitened single-trial "
          f"sensor SNR set at {D['pilot_level']} ({D['level_secondary']}; secondary).",
          f"Generation: separate dense ({D['spacing']}) forward; head-to-MRI transform jittered ({j0:g} mm, {j1:g}°); "
          f"MEG and EEG separately; {D['R']} realisations per cell.",
          "Glyph colour = illustrative source current (blue −, grey 0, red +); deterministic, not data."],
         grey, fill=False, ha="left")
    return {"design_source": FL.rel(SIM_CONFIG), "glyph_layout_source": FL.rel(CFG_A),
            "config_A_md5": FL.md5(CFG_A), "ported_from": "local_integrity/code/make_figs.py:fig2a",
            "glyph_random_numbers_used": False}
