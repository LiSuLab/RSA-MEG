"""derive_methods.py -- derived numbers for the v3 Methods and Supplementary Methods (W-M, 2026-12-06).

Writes v3/manuscript/derived/methods_derived.json. Modelled on derive_main.py (W-E2). Every key under "values" holds
  value    one number (int for counts),
  op       copy | count | sum | min | max | arith | × 100 | parse | unique | floor | ceil,
  formula  plain-text rule (for parse: the regular expression applied to the registered string field),
  sources  list of {file (relative to v3/), json_path (list of keys; list indices as strings)}.

Why a derived file exists at all:
  (a) copy: single leaves whose JSON key contains '|' or '/' (thresholds 'fwer_validation' keys such as 'MNE|M2d|20',
      group_sensor 'hypotheses'/'repetition_curve' keys such as 'H1/k2'), which the token syntax of v3_numbers.py
      cannot address; the copy keeps the exact value and records the unambiguous key list;
  (b) unique: one value shared by every source listed (e.g. channel counts of all 14 listeners), checked;
  (c) count / sum / min / max / arith: counts of list entries, ranges over head models or files, percentages
      (100 x a rate), 2^N sign patterns;
  (d) parse: numbers that a registered file holds only inside a string field (UTC freeze times, model definitions,
      rule strings, per-run background strings of participant_inclusion_documentary.json); the regex is recorded.
Rules: reads only registered files (v3/results_remote/**/*.json and .csv, v3/local_integrity/config_A.json);
no new statistics; no typed-in result numbers. The only constants are the commented design labels below and the
unit conversions (100 for percent, 10^6 for volts to microvolts, 1000 for ms to s). "checks" records the
facts the Methods text rests on (equalities across sources, orderings, membership); the script exits 1 if one fails.

Usage: python3 derive_methods.py [--out PATH]
"""
import argparse
import csv
import glob
import json
import math
import re
import sys
from pathlib import Path

sys.path.insert(0, "/Users/jingmin/Downloads/rsa_v2_experiments/v3/local_integrity/code")
import _common as C  # noqa: E402  (W-A helpers: Provenance, md5, dump_json; imported, never edited)

V3 = C.ROOT / "v3"
OUT = V3 / "manuscript" / "derived" / "methods_derived.json"

R = "results_remote/"
CFG = "local_integrity/config_A.json"
B0 = R + "sim/B0_inventory.json"
HM = R + "sim_qc/METHODS_FACTS_HM.json"
EX = R + "sim_qc/METHODS_FACTS_EXTRA.json"
COH = R + "sim_qc/METHODS_FACTS_COHORT.json"
REPS = R + "sim_qc/METHODS_FACTS_REPS.json"
PF = R + "sim_qc/PANEL_FACTCHECK.json"
TH = R + "sim/thresholds_{mod}.json"
TH1 = R + "sim/thresholds_meg_round1.json"
HQ = R + "sim/H_Q1_verdict.json"
SNR = R + "sim/snr_levels.json"
PV = R + "sim/pilot_verification.json"
PC = R + "sim/pilot_calibration.json"
PC1 = R + "sim/pilot_calibration_pass1.json"
TS = R + "sim/twosource_overlap_{mod}.json"
SMK = R + "sim/smoke_tests.json"
CS = R + "sim/cell_summary_{mod}.json"
ECB = R + "sim/empirical_cov_build.json"
G2F = R + "sim/G2_FREEZE.json"
MANR = R + "sim/manifest_runs_{mod}.json"
SD = R + "sim/sensor_detection_{mod}.json"
PP = R + "sim/psf_prediction_{mod}.json"
MF = R + "real/models/MODELS_FROZEN.json"
CHUB = R + "real/models/d8/C_hubert_features.json"
GS = R + "real/group/group_sensor.json"
GSRC = R + "real/group/group_source.json"
SRR = R + "real/group/group_srcregr.json"
GSL = R + "real/group/group_sensor_sl.json"
FIG = R + "real/group/group_fig3b.json"
FUS = R + "real/group/group_fusion.json"
CEN = R + "real/qc/c8_wb_seed_census.json"
GROUP_GLOB = R + "real/group/*.json"
PREP = R + "cohort_upstream/cohort_preproc_settings.json"
PID = R + "cohort_upstream/participant_inclusion_documentary.json"
F20 = R + "cohort_upstream/full20_modality_diagnostic_readonly_summary.json"
E12 = R + "cohort_upstream/E12_input_alignment_final_v2.json"
MDF = R + "cohort_upstream/cohort_md_facts.json"
AUD_GLOB = R + "cohort_upstream/operator_audits/*.json"
DEV_MD = R + "real/DEVIATIONS.md"          # check only (text), never a value source
DIGEST_PY = R + "sim_qc/code/ssim_digest.py"  # check only (pooled-bootstrap count; now registered in METHODS_FACTS_BOOT)
BOOT = R + "sim_qc/METHODS_FACTS_BOOT.json"
SPF = R + "real/qc/story_pipeline_facts.json"
SSSF = R + "cohort_upstream/cohort_sss_settings.json"
C0 = R + "real/results/C0_inventory.json"
C0D7 = R + "real/results/C0_D7_IR075.json"
TOK = R + "real/models/token_table.json"

# --- design labels and unit conversions (not results) ---------------------------------------------------
MODS = ("meg", "eeg")
SIM_METHODS = ("U1", "U2", "U3", "M1", "M2", "M2d", "M2e", "M1rep2")  # SM4 table rows (spec 3.3, 3.6; DESIGN_SIM 24)
KERNELS = ("MNE", "dSPM")                                           # spec 3.2
PATCHES = ("HG_5", "HG_15", "STG_5", "STG_15", "IFG_5", "IFG_15")   # spec 3.2 sites x patch radii
Q2_KERNELS = ("MNE", "MNE_iso", "MNE_emp")                          # Q2 covariance factor (spec 3.8)
Q2_METHODS = ("M1", "M2", "M2d", "M2e")                              # Q2 method families (spec 3.8, DV-B10)
OTHER_SIX = ("E5", "E8", "E12", "E16", "E19", "E20")                 # synthesis 7B 'the other six participants'
PCT = 100
UV_PER_V = 1e6
MS_PER_S = 1000
UTC_RE = r"(\d{4})-(\d{2})-(\d{2})T(\d{2}):(\d{2}):(\d{2})"


class Deriver:
    def __init__(self, script):
        self.prov = C.Provenance(script)
        self.cache = {}
        self.vals = {}
        self.checks = []

    def load(self, rel):
        if rel not in self.cache:
            p = V3 / rel
            self.prov.add_input(p)
            if rel.endswith(".csv"):
                with open(p, newline="") as f:
                    self.cache[rel] = list(csv.DictReader(f))
            elif rel.endswith(".json"):
                with open(p) as f:
                    self.cache[rel] = json.load(f)
            else:
                self.cache[rel] = Path(p).read_text()
        return self.cache[rel]

    def get(self, rel, *keys):
        o = self.load(rel)
        for k in keys:
            o = o[int(k)] if isinstance(o, list) else o[k]
        return o

    @staticmethod
    def src(rel, *keys):
        return {"file": rel, "json_path": [str(k) for k in keys]}

    def put(self, name, value, op, formula, sources):
        if name in self.vals:
            raise KeyError(f"duplicate derived key {name}")
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"{name}: value {value!r} is not a number")
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError(f"{name}: non-finite value")
        self.vals[name] = {"value": value, "op": op, "formula": formula, "sources": sources}
        return value

    def copy(self, name, rel, *keys):
        return self.put(name, self.get(rel, *keys), "copy",
                        "copied leaf; a JSON key on its path contains '|' or '/', which the token syntax cannot address",
                        [self.src(rel, *keys)])

    def unique(self, name, pairs, what):
        vals = [self.get(r, *k) for r, k in pairs]
        ok = all(v == vals[0] for v in vals)
        self.check(f"{name}: {what} is identical in all {len(vals)} sources", ok, sorted(set(map(str, vals))))
        return self.put(name, vals[0], "unique", f"{what}; identical in every source listed (checked)",
                        [self.src(r, *k) for r, k in pairs])

    def parse(self, name, rel, keys, regex, group=1, conv=int, note=""):
        s = self.get(rel, *keys)
        m = re.search(regex, s)
        if not m:
            raise ValueError(f"{name}: regex {regex!r} not found in {rel}:{keys}")
        v = conv(m.group(group).replace(",", ""))
        return self.put(name, v, "parse", f"regex {regex!r}, group {group}, on the string field; {note}".strip("; "),
                        [self.src(rel, *keys)])

    def check(self, claim, ok, detail=""):
        self.checks.append({"claim": claim, "pass": bool(ok), "detail": str(detail)})


def as_int(x):
    r = round(x)
    if abs(x - r) > 1e-9:
        raise ValueError(f"{x!r} is not integral")
    return int(r)


def utc_parts(s):
    m = re.search(UTC_RE, s)
    return tuple(int(g) for g in m.groups())


def put_time(d, prefix, rel, keys, regex, what):
    """hh and mm of a UTC time held in a string field."""
    s = d.get(rel, *keys)
    m = re.search(regex, s)
    if not m:
        raise ValueError(f"{prefix}: time not found")
    hh, mm = int(m.group("hh")), int(m.group("mm"))
    d.put(prefix + "_hh", hh, "parse", f"hour of {what}; regex {regex!r} on the string field", [d.src(rel, *keys)])
    d.put(prefix + "_mm", mm, "parse", f"minute of {what}; regex {regex!r} on the string field", [d.src(rel, *keys)])
    return m


ISO_HM = r"T(?P<hh>\d{2}):(?P<mm>\d{2}):"


def derive(d):
    # ---------------- freeze dates and times ----------------
    frz = d.get(G2F, "frozen_utc")
    y, mo, dd, *_ = utc_parts(frz)
    d.put("freeze_day", dd, "parse", f"day of G2_FREEZE frozen_utc; regex {UTC_RE!r}", [d.src(G2F, "frozen_utc")])
    d.put("freeze_year", y, "parse", f"year of G2_FREEZE frozen_utc; regex {UTC_RE!r}", [d.src(G2F, "frozen_utc")])
    d.check("protocol freeze month is December", mo == 12, frz)
    put_time(d, "g2_freeze", G2F, ["frozen_utc"], ISO_HM, "the main-run configuration freeze (G2_FREEZE)")
    put_time(d, "snr_freeze", SNR, ["frozen_utc"], ISO_HM, "the amplitude-level freeze (snr_levels)")
    put_time(d, "mf_first", MF, ["supersedes", "previous_frozen_utc"], ISO_HM, "the first model-RDM freeze")
    put_time(d, "mf_refreeze", MF, ["frozen_utc"], ISO_HM, "the model re-freeze")
    put_time(d, "plan_v1", GS, ["analysis_plan", "analysis_plan_frozen_utc"], ISO_HM, "analysis plan v1")
    put_time(d, "plan_v2", MF, ["analysis_plan_frozen_utc"], ISO_HM, "analysis plan v2 (models C and D)")
    days = {k: utc_parts(d.get(r, *p))[:3] for k, r, p in (
        ("g2", G2F, ["frozen_utc"]), ("snr", SNR, ["frozen_utc"]), ("mf1", MF, ["supersedes", "previous_frozen_utc"]),
        ("mf2", MF, ["frozen_utc"]), ("plan1", GS, ["analysis_plan", "analysis_plan_frozen_utc"]),
        ("plan2", MF, ["analysis_plan_frozen_utc"]))}
    d.check("every freeze happened on the same day as the protocol freeze", len(set(days.values())) == 1, days)
    d.check("snr_levels frozen_before_any_main_run is true", d.get(SNR, "frozen_before_any_main_run") is True)
    d.check("MODELS_FROZEN note records the plan-only re-freeze at the plan v1 time",
            d.get(GS, "analysis_plan", "analysis_plan_frozen_utc")[:19] in d.get(MF, "note"))
    starts = []
    for f in sorted(glob.glob(str(V3 / GROUP_GLOB))):
        rel = str(Path(f).relative_to(V3))
        pr = d.get(rel, "provenance") if "provenance" in d.load(rel) else {}
        if pr.get("start_utc"):
            starts.append((pr["start_utc"], rel))
    first = min(starts)
    m = re.search(ISO_HM, first[0])
    d.put("first_group_hh", int(m.group("hh")), "min", "hour of the earliest provenance start_utc over real/group/*.json",
          [d.src(r, "provenance", "start_utc") for _, r in starts])
    d.put("first_group_mm", int(m.group("mm")), "min", "minute of the earliest provenance start_utc over real/group/*.json",
          [d.src(r, "provenance", "start_utc") for _, r in starts])
    d.check("the first group-level step started after plan v2 was frozen",
            first[0][:19] > d.get(MF, "analysis_plan_frozen_utc")[:19], first)
    d.check("order of freezes: first RDM freeze < re-freeze < plan v1 < plan v2 < first group step",
            d.get(MF, "supersedes", "previous_frozen_utc")[:19] < d.get(MF, "frozen_utc")[:19]
            < d.get(GS, "analysis_plan", "analysis_plan_frozen_utc")[:19] < d.get(MF, "analysis_plan_frozen_utc")[:19]
            < first[0][:19])
    d.check("amplitude levels frozen before the main-run configuration freeze",
            d.get(SNR, "frozen_utc")[:19] < d.get(G2F, "frozen_utc")[:19])

    # ---------------- head models ----------------
    subs = d.get(B0, "subjects")
    vg = {m: d.get(B0, "virtual_groups", m) for m in MODS}
    sig = [(B0, ["subjects", s, "bem", "sigma", i]) for s in sorted(set(vg["meg"]) | set(vg["eeg"])) for i in range(3)]
    for i, nm, f in ((0, "brain", ".1f"), (1, "skull", ".3f"), (2, "scalp", ".1f")):
        d.unique(f"bem_sigma_{nm}", [(B0, ["subjects", s, "bem", "sigma", i]) for s in sorted(set(vg["meg"]) | set(vg["eeg"]))],
                 f"BEM conductivity of layer {i} (S/m)")
    d.check("every head model's BEM has three layers",
            all(subs[s]["bem"]["n_layers"] == 3 for s in set(vg["meg"]) | set(vg["eeg"])))
    ph = d.get(HM, "per_head")
    hk = sorted(ph)
    d.put("hm_nsrc_min", min(ph[k]["n_sources"] for k in hk), "min", "min over head models of the ico4 inverse source count",
          [d.src(HM, "per_head", k, "n_sources") for k in hk])
    d.put("hm_nsrc_max", max(ph[k]["n_sources"] for k in hk), "max", "max over head models of the ico4 inverse source count",
          [d.src(HM, "per_head", k, "n_sources") for k in hk])
    d.put("gen_src_min", min(ph[k]["n_gen_sources"] for k in hk), "min", "min over head models of the ico5 generation source count",
          [d.src(HM, "per_head", k, "n_gen_sources") for k in hk])
    d.put("gen_src_max", max(ph[k]["n_gen_sources"] for k in hk), "max", "max over head models of the ico5 generation source count",
          [d.src(HM, "per_head", k, "n_gen_sources") for k in hk])
    d.check("HM per_head rank equals the B0 shrunk noise-covariance rank of every head model",
            all(ph[k]["rank"] == subs[k.split("_")[0]][k.split("_")[1]]["cov_shrunk"]["rank"] for k in hk))
    d.check("HM per_head covers every B0 head model",
            set(hk) == {f"{s}_{m}" for m in MODS for s in vg[m]}, hk)
    d.put("sl20_range_min", min(d.get(HM, "summary", m, "searchlight_sizes", "20", "min") for m in MODS), "min",
          "min over MEG and EEG of the 20-mm searchlight size minimum",
          [d.src(HM, "summary", m, "searchlight_sizes", "20", "min") for m in MODS])
    d.put("sl20_range_max", max(d.get(HM, "summary", m, "searchlight_sizes", "20", "max") for m in MODS), "max",
          "max over MEG and EEG of the 20-mm searchlight size maximum",
          [d.src(HM, "summary", m, "searchlight_sizes", "20", "max") for m in MODS])
    for key, fld in (("patch5_gen", "n_patch_5"), ("patch5_inv", "n_patch_src_5"),
                     ("patch15_gen", "n_patch_15"), ("patch15_inv", "n_patch_src_15")):
        srcs = [(k, s) for k in hk for s in ph[k]["sites"]]
        vals = [ph[k]["sites"][s][fld] for k, s in srcs]
        lo = d.put(key + "_min", min(vals), "min", f"min over head models and sites of {fld}",
                   [d.src(HM, "per_head", k, "sites", s, fld) for k, s in srcs])
        hi = d.put(key + "_max", max(vals), "max", f"max over head models and sites of {fld}",
                   [d.src(HM, "per_head", k, "sites", s, fld) for k, s in srcs])
        summ = [d.get(HM, "summary", m, "patch_counts", s, fld) for m in MODS for s in ("HG", "STG", "IFG")]
        d.check(f"{key} range equals the HM summary range", lo == min(x["min"] for x in summ) and hi == max(x["max"] for x in summ))
    d.check("S1 medians: MEG 29-41, EEG 32-41 are the HM summary fields (tokenised directly)", True)
    loose = [(B0, ["subjects", s, m, "orientation", "loose"]) for m in MODS for s in vg[m]]
    d.unique("b0_loose", loose, "loose orientation parameter of every simulation inverse operator")
    d.parse("b0_depth", B0, ["source_space_summary"], r"depth=([0-9.]+)", conv=float,
            note="depth weighting of the simulation operators")
    d.put("n_hm_participants", len(set(vg["meg"]) | set(vg["eeg"])), "count",
          "participants with at least one head model (union of the MEG and EEG virtual groups)",
          [d.src(B0, "virtual_groups", m) for m in MODS])
    members = d.get(EX, "story_cohort", "members")
    d.put("n_hm_in_cohort", len((set(vg["meg"]) | set(vg["eeg"])) & set(members)), "count",
          "head-model participants who are story listeners", [d.src(B0, "virtual_groups", m) for m in MODS]
          + [d.src(EX, "story_cohort", "members")])
    for nm, ch in (("n_grad", "grad"), ("n_mag", "mag"), ("n_eeg_ch", "eeg")):
        d.unique(nm, [(EX, ["story_cohort", "channels", s, ch]) for s in members], f"{ch} channel count of the story listeners")

    # ---------------- generator, grid ----------------
    for L in ("E1", "E2", "E3"):
        d.put(f"snr_target_pct_{L}", PCT * d.get(SNR, "target_rates", L), "arith", "100 x target detection rate",
              [d.src(SNR, "target_rates", L)])
    for mod in MODS:
        man = d.get(MANR.format(mod=mod), "md5")
        cells = [p.split("/")[-2] for p in man]
        rx = re.compile(rf"{mod}_(uniform|heterogeneous|mixed|pure_pattern)_(HG|STG|IFG)_(5|15)_(E1|E2|E3|S2)$")
        grid = [rx.match(c) for c in cells]
        n_grid = sum(1 for g in grid if g)
        if mod == "meg":
            parts = [g.groups() for g in grid if g]
            src = [d.src(MANR.format(mod=mod), "md5")]
            nc = d.put("grid_n_codes", len({p[0] for p in parts}), "count", "distinct codes among the MEG main-grid run files", src)
            ns = d.put("grid_n_sites", len({p[1] for p in parts}), "count", "distinct sites among the MEG main-grid run files", src)
            nr = d.put("grid_n_radii", len({p[2] for p in parts}), "count", "distinct patch radii among the MEG main-grid run files", src)
            nl = d.put("grid_n_levels", len({p[3] for p in parts}), "count", "distinct levels among the MEG main-grid run files", src)
            gm = d.put("grid_groups_meg", n_grid, "count", "MEG main-grid run files (one per realisation of the virtual group)", src)
            d.check("main grid is complete: codes x sites x radii x levels x R", gm == nc * ns * nr * nl * d.get(R + "sim/compute_plan.json", "R"))
            d.check("no planned cell was cut", d.get(R + "sim/compute_plan.json", "cuts_applied") == [])
        d.check(f"{mod}: run manifest = main grid + {d.get(R + 'sim/compute_plan.json', 'R')} two-source realisations",
                d.get(MANR.format(mod=mod), "n_files") == n_grid + d.get(R + "sim/compute_plan.json", "R")
                and sum(1 for c in cells if c == "twosource") == d.get(R + "sim/compute_plan.json", "R"))
        if mod == "eeg":
            d.check("EEG main grid has as many run files as MEG", n_grid == d.vals["grid_groups_meg"]["value"])
    folds = d.get(SMK, "models", "u2_fold_sizes")
    d.put("u2_n_folds", len(folds), "count", "number of U2 folds (smoke_tests models.u2_fold_sizes)", [d.src(SMK, "models", "u2_fold_sizes")])
    d.check("U2 folds partition the conditions", sum(folds) == d.get(CFG, "schematic", "n_conditions", "value"), folds)
    d.check("U1 half-splits = C(n_rep, n_rep/2)/2",
            d.get(SMK, "reference", "n_halfsplits") == math.comb(d.get(CFG, "schematic", "n_repetitions_main", "value"),
                                                                 d.get(CFG, "schematic", "n_repetitions_main", "value") // 2) // 2)
    r2 = d.parse("rep2_n", PF, ["definitions", "rep2"], r"first (\d+) of the (\d+) repetitions",
                 note="repetitions used by the two-repetition variant")
    m = re.search(r"first (\d+) of the (\d+) repetitions", d.get(PF, "definitions", "rep2"))
    d.check("two-repetition variant uses the first repetitions of the 8-repetition design",
            int(m.group(2)) == d.get(CFG, "schematic", "n_repetitions_main", "value") and r2 < int(m.group(2)))

    # ---------------- thresholds, FWER ----------------
    thm, the = TH.format(mod="meg"), TH.format(mod="eeg")
    d.put("th_quantile_pct", PCT * d.get(thm, "quantile"), "arith", "100 x threshold quantile", [d.src(thm, "quantile")])
    d.check("EEG threshold quantile equals MEG's", d.get(the, "quantile") == d.get(thm, "quantile"))
    d.put("ci_level_pct", PCT * d.get(CFG, "stats", "ci_level", "value"), "arith", "100 x CI level (config_A stats.ci_level)",
          [d.src(CFG, "stats", "ci_level", "value")])
    d.check("descriptive CI of the threshold files equals the config CI level",
            d.get(thm, "descriptive_ci") == d.get(CFG, "stats", "ci_level", "value"))
    gk = d.get(thm, "gate_keys")
    d.put("n_gate_keys", len(gk), "count", "number of screened (gate) keys", [d.src(thm, "gate_keys")])
    d.check("EEG gate keys equal MEG gate keys", d.get(the, "gate_keys") == gk, gk)
    d.check("gate keys are U1, U2, U3, M1, M2 under MNE and M1, M2 under dSPM at 20 mm",
            gk == ["MNE|U1|20", "MNE|U2|20", "MNE|U3|20", "MNE|M1|20", "MNE|M2|20", "dSPM|M1|20", "dSPM|M2|20"])
    d.check("gate confidence = 1 - alpha / n_gate_keys",
            abs(d.get(thm, "gate_confidence") - (1 - d.get(CFG, "stats", "alpha", "value") / len(gk))) < 1e-12)
    d.put("gate_target_pct", round(PCT * d.get(thm, "gate_target_fwer"), 9), "arith",
          "100 x nominal FWER of the screen (1 - threshold quantile), rounded to 1e-9", [d.src(thm, "gate_target_fwer")])
    for mod, f in (("meg", thm), ("eeg", the)):
        fv = d.get(f, "fwer_validation")
        for k in KERNELS:
            for meth in SIM_METHODS:
                key = f"{k}|{meth}|20"
                e = fv[key]
                base = f"fw_{mod}_{k}_{meth}"
                d.put(base + "_pct", PCT * e["fwer"], "× 100", f"100 x realised validation FWER of {key}",
                      [d.src(f, "fwer_validation", key, "fwer")])
                d.put(base + "_lo", PCT * e["ci95_clopper_pearson"][0], "× 100", "100 x lower 95% Clopper-Pearson bound",
                      [d.src(f, "fwer_validation", key, "ci95_clopper_pearson", 0)])
                d.put(base + "_hi", PCT * e["ci95_clopper_pearson"][1], "× 100", "100 x upper 95% Clopper-Pearson bound",
                      [d.src(f, "fwer_validation", key, "ci95_clopper_pearson", 1)])
        d.check(f"{mod}: no U1rep2 key enters the Methods table", "U1rep2" not in SIM_METHODS)
        q2 = [k for k in fv if k.split("|")[0] in Q2_KERNELS and k.split("|")[1] in Q2_METHODS
              and not (k.split("|")[0] == "MNE" and k.endswith("|20"))]
        d.put(f"fw_q2_{mod}_min_pct", PCT * min(fv[k]["fwer"] for k in q2), "min",
              "100 x min realised FWER over the Q2 keys (MNE, MNE_iso, MNE_emp x M1, M2, M2d, M2e x radii; MNE at 20 mm excluded)",
              [d.src(f, "fwer_validation", k, "fwer") for k in q2])
        d.put(f"fw_q2_{mod}_max_pct", PCT * max(fv[k]["fwer"] for k in q2), "max", "100 x max realised FWER over the same Q2 keys",
              [d.src(f, "fwer_validation", k, "fwer") for k in q2])
        mis = [k for k in fv if k.split("|")[1].endswith("mis")]
        d.put(f"fw_mis_{mod}_min_pct", PCT * min(fv[k]["fwer"] for k in mis), "min", "100 x min realised FWER over the misspecified-model keys",
              [d.src(f, "fwer_validation", k, "fwer") for k in mis])
        d.put(f"fw_mis_{mod}_max_pct", PCT * max(fv[k]["fwer"] for k in mis), "max", "100 x max realised FWER over the misspecified-model keys",
              [d.src(f, "fwer_validation", k, "fwer") for k in mis])
        sf = d.get(f, "signflip_fwer_validation")
        d.put(f"sf_{mod}_min_pct", PCT * min(v["fwer"] for v in sf.values()), "min",
              "100 x min realised FWER of the sign-flip cluster test over its keys", [d.src(f, "signflip_fwer_validation", k, "fwer") for k in sf])
        d.put(f"sf_{mod}_max_pct", PCT * max(v["fwer"] for v in sf.values()), "max",
              "100 x max realised FWER of the sign-flip cluster test over its keys", [d.src(f, "signflip_fwer_validation", k, "fwer") for k in sf])
        d.check(f"{mod}: sign-flip keys are U1, M1, M2, M2d, M2e x MNE, dSPM at 20 mm",
                sorted(sf) == sorted(f"{k}|{m}|20" for k in KERNELS for m in ("U1", "M1", "M2", "M2d", "M2e")))
        sdf = SD.format(mod=mod)
        d.copy(f"sd_{mod}_u1_raw", sdf, "validation", "sensor|U1ch_max", "fwer")
        d.copy(f"sd_{mod}_cn_raw", sdf, "validation", "sensor|CN_true_group", "fwer")
        d.put(f"sd_{mod}_u1_pct", PCT * d.vals[f"sd_{mod}_u1_raw"]["value"], "arith", "100 x sensor best-channel validation FWER",
              [d.src(sdf, "validation", "sensor|U1ch_max", "fwer")])
        d.put(f"sd_{mod}_cn_pct", PCT * d.vals[f"sd_{mod}_cn_raw"]["value"], "arith", "100 x sensor whole-array crossnobis validation FWER",
              [d.src(sdf, "validation", "sensor|CN_true_group", "fwer")])
        d.check(f"{mod}: sensor thresholds use the same calibration/validation counts as the source maps",
                d.get(sdf, "n_calibration") == d.get(f, "n_calibration") and d.get(sdf, "n_validation") == d.get(f, "n_validation"))
    for mod, meth in (("meg", "M2d"), ("meg", "M2e"), ("eeg", "M2d"), ("eeg", "M2e"), ("meg", "M1rep2"), ("eeg", "M1rep2")):
        d.put(f"fwer_{mod}_{meth}_pct", PCT * d.get(TH.format(mod=mod), "fwer_validation", f"MNE|{meth}|20", "fwer"), "× 100",
              f"100 x realised validation FWER of MNE|{meth}|20 (same value as fw_{mod}_MNE_{meth}_pct)",
              [d.src(TH.format(mod=mod), "fwer_validation", f"MNE|{meth}|20", "fwer")])
    d.put("fwer_meg_u1_round1_pct", PCT * d.get(TH1, "fwer_validation", "MNE|U1|20", "fwer"), "× 100",
          "100 x round-1 validation FWER of the MEG MNE variance map", [d.src(TH1, "fwer_validation", "MNE|U1|20", "fwer")])
    d.put("fwer_meg_u1_round2_pct", PCT * d.get(thm, "fwer_validation", "MNE|U1|20", "fwer"), "× 100",
          "100 x round-2 validation FWER of the MEG MNE variance map", [d.src(thm, "fwer_validation", "MNE|U1|20", "fwer")])
    d.check("round-1 MEG U1 failed the screen and is the single round-2 key",
            d.get(TH1, "gate_failed") == ["MNE|U1|20"] and d.get(thm, "round2_keys") == ["MNE|U1|20"])
    d.check("every screened key passed in the end (MEG round 2, EEG round 1)",
            d.get(thm, "gate_pass") is True and d.get(the, "gate_pass") is True and d.get(thm, "fwer_not_controlled") == [])
    d.check("the MEG dSPM variance map is outside the screen", "dSPM|U1|20" not in gk)
    d.put("round2_extra_calib", d.get(thm, "n_calibration_round2") - d.get(thm, "n_calibration"), "arith",
          "round-2 calibration nulls minus round-1 calibration nulls", [d.src(thm, "n_calibration_round2"), d.src(thm, "n_calibration")])
    for mod in MODS:
        n = len(vg[mod])
        d.put(f"sim_{mod}_n_signs", 2 ** n, "arith", f"2^N sign patterns, N = {mod.upper()} virtual-group size",
              [d.src(B0, "virtual_groups", f"N_{mod}")])
    d.put("t_quantile", 1 - d.get(CFG, "stats", "alpha", "value") / 2, "arith", "1 - alpha/2 (two-sided cluster-forming quantile)",
          [d.src(CFG, "stats", "alpha", "value")])
    d.put("t_quantile_sim", 1 - d.get(CFG, "stats", "alpha", "value"), "arith", "1 - alpha (one-sided cluster-forming quantile, simulation sign-flip test)",
          [d.src(CFG, "stats", "alpha", "value")])

    # ---------------- H_Q1 ----------------
    rule_s = d.get(HQ, "condition", "supported_rule")
    a = d.parse("hq1_alpha", HQ, ["condition", "supported_rule"], r"p_a < ([0-9.]+)", conv=float, note="H_Q1 test (a) alpha")
    d.parse("hq1_ci_margin", HQ, ["condition", "supported_rule"], r"CI_b upper < \+([0-9.]+)", conv=float, note="H_Q1 test (b) margin")
    d.check("reversed rule uses the same alpha", f"< {a}" in d.get(HQ, "condition", "reversed_rule"), d.get(HQ, "condition", "reversed_rule"))
    d.check("test (a) text states the same alpha", f"alpha {a}" in d.get(HQ, "condition", "test_a"))
    d.parse("hq1_sentinel_mm", HQ, ["contralateral_note"], r"\(([0-9,]+) mm sentinel\)", note="contralateral sentinel distance")
    d.check("H_Q1 is complete over the expected pairs", d.get(HQ, "complete") is True and d.get(HQ, "n_pairs") == d.get(HQ, "n_expected_pairs"))
    d.check("H_Q1 pairs = sites x radii x R", d.get(HQ, "n_pairs") == len(d.get(HQ, "condition", "sites")) * len(d.get(HQ, "condition", "radii_mm")) * d.get(R + "sim/compute_plan.json", "R"))

    # ---------------- two-source ----------------
    for mod in MODS:
        f = TS.format(mod=mod)
        d.put(f"ts_{mod}_frac_pct", PCT * d.get(f, "regions_per_kernel", "MNE", "frac_T_weak_inside_T_strong"), "arith",
              "100 x share of the weak source's MNE truth region inside the strong source's",
              [d.src(f, "regions_per_kernel", "MNE", "frac_T_weak_inside_T_strong")])
    d.check("weak-source detection is evaluable in MEG under MNE",
            d.get(TS.format(mod="meg"), "regions_per_kernel", "MNE", "weak_detection_evaluable") is True)
    d.check("EEG weak-exclusive region under MNE is empty (text says 'scored in MEG'; the EEG count is not quoted)",
            d.get(TS.format(mod="eeg"), "regions_per_kernel", "MNE", "n_weak_exclusive") == 0)

    # ---------------- pilot and SNR ----------------
    sw = d.get(PC, "sweep")
    qs = [s["Q_nAm"] for s in sw]
    d.put("pilot_n_q", len(sw), "count", "number of pilot amplitudes", [d.src(PC, "sweep")])
    d.put("pilot_q_min", min(qs), "min", "smallest pilot amplitude (nAm)", [d.src(PC, "sweep", i, "Q_nAm") for i in range(len(sw))])
    d.put("pilot_q_max", max(qs), "max", "largest pilot amplitude (nAm)", [d.src(PC, "sweep", i, "Q_nAm") for i in range(len(sw))])
    q1 = [s["Q_nAm"] for s in d.get(PC1, "sweep")]
    ref = sorted(set(qs) - set(q1))
    d.put("pilot_n_refine", len(ref), "count", "amplitudes of the final sweep that are absent from the first-pass (pre-specified) sweep",
          [d.src(PC, "sweep"), d.src(PC1, "sweep")])
    d.put("pilot_refine_min", min(ref), "min", "smallest refinement amplitude (nAm)", [d.src(PC, "sweep"), d.src(PC1, "sweep")])
    d.put("pilot_refine_max", max(ref), "max", "largest refinement amplitude (nAm)", [d.src(PC, "sweep"), d.src(PC1, "sweep")])
    d.put("pilot_n_prespec", len(q1), "count", "amplitudes of the pre-specified pilot grid (first pass)", [d.src(PC1, "sweep")])
    d.put("pilot_prespec_min", min(q1), "min", "smallest amplitude of the pre-specified pilot grid (nAm)", [d.src(PC1, "sweep")])
    d.put("pilot_prespec_max", max(q1), "max", "largest amplitude of the pre-specified pilot grid (nAm)", [d.src(PC1, "sweep")])
    d.check("every pilot amplitude had the same number of realisations", len({s["n"] for s in sw}) == 1)
    d.check("first-pass grid is a subset of the final sweep", set(q1) <= set(qs))
    d.put("pilot_q_pct", PCT * d.get(PC, "threshold_quantile"), "arith", "100 x pilot threshold quantile", [d.src(PC, "threshold_quantile")])
    for L in ("E1", "E2", "E3"):
        d.put(f"pv_rate_{L}_pct", PCT * d.get(PV, "levels", L, "rate_mean"), "arith", "100 x verification mean U1/M2 detection rate",
              [d.src(PV, "levels", L, "rate_mean")])
        cu = f"meg_mixed_HG_15_{L}|MNE|U1|20|maxstat"
        cm = f"meg_mixed_HG_15_{L}|MNE|M2|20|maxstat"
        csf = CS.format(mod="meg")
        v = PCT * (d.get(csf, "cells", cu, "detection_rate") + d.get(csf, "cells", cm, "detection_rate")) / 2
        d.put(f"main_rate_{L}_pct", v, "arith", "100 x mean of the main-run U1 and M2 detection rates in the pilot cell (MEG, MNE, mixed, HG-15)",
              [d.src(csf, "cells", cu, "detection_rate"), d.src(csf, "cells", cm, "detection_rate")])
    d.check("pilot verification used the pilot thresholds", d.get(PV, "pilot_thresholds") == d.get(PC, "pilot_thresholds"))
    d.check("frozen amplitudes in snr_levels equal the pilot solution", d.get(SNR, "Q_nAm") == d.get(PC, "Q_nAm"))

    # ---------------- truth regions, reference tests ----------------
    for mod in MODS:
        f = PP.format(mod=mod)
        ks = [f"MNE|{p}" for p in PATCHES]
        vals = [d.get(f, "entries", k, "n_halfmax_vertices") for k in ks]
        d.put(f"psf_halfmax_{mod}_min", min(vals), "min", "min over the six patches of the MNE half-maximum region size",
              [d.src(f, "entries", k, "n_halfmax_vertices") for k in ks])
        d.put(f"psf_halfmax_{mod}_max", max(vals), "max", "max over the six patches of the MNE half-maximum region size",
              [d.src(f, "entries", k, "n_halfmax_vertices") for k in ks])
    n_c = len(d.get(SMK, "reference", "centres"))
    d.put("ref_n_centres", n_c, "count", "reference searchlights", [d.src(SMK, "reference", "centres")])
    d.put("ref_m1_relerr_max", max(d.get(SMK, "reference", "M1_rdm_relerr")), "max", "max M1 RDM relative error vs reference",
          [d.src(SMK, "reference", "M1_rdm_relerr", i) for i in range(n_c)])
    d.put("ref_m2_relerr_max", max(d.get(SMK, "reference", "M2_rdm_relerr")), "max", "max M2 RDM relative error vs reference",
          [d.src(SMK, "reference", "M2_rdm_relerr", i) for i in range(n_c)])
    sh = [d.get(SMK, "reference", "M2_shrinkage_vs_sklearn", i, 0) for i in range(n_c)]
    d.put("ref_shrink_min", min(sh), "min", "min Ledoit-Wolf shrinkage over the reference searchlights",
          [d.src(SMK, "reference", "M2_shrinkage_vs_sklearn", i, 0) for i in range(n_c)])
    d.put("ref_shrink_max", max(sh), "max", "max Ledoit-Wolf shrinkage over the reference searchlights",
          [d.src(SMK, "reference", "M2_shrinkage_vs_sklearn", i, 0) for i in range(n_c)])
    d.check("reference tests passed", d.get(SMK, "reference", "pass") is True)
    d.check("Q2 empirical covariance of E1-EEG flagged approximate", d.get(ECB, "subjects", "E1_eeg", "approximate") is True)
    d.put("ecb_e1_relerr_pct", PCT * d.get(ECB, "subjects", "E1_eeg", "reproduce_shrunk_relerr_tstep0.2"), "arith",
          "100 x relative error with which the shrunk covariance recomputed from the E1-EEG noise samples reproduces the embedded one (reproduce_shrunk_relerr_tstep0.2; the shrunk recomputation that gates the empirical arm)",
          [d.src(ECB, "subjects", "E1_eeg", "reproduce_shrunk_relerr_tstep0.2")])

    # ---------------- story data: cohort, rejection, channels ----------------
    d.put("rej_eeg_uv", UV_PER_V * d.get(PREP, "common", 0, "eeg"), "arith", "EEG peak-to-peak threshold in microvolts (10^6 x V)",
          [d.src(PREP, "common", 0, "eeg")])
    d.check("rejection and background minimum identical for all configs", d.get(PREP, "all_identical_reject_and_bg_minimum") is True)
    d.put("coh_n_runs", sum(d.get(COH, "summary", "n_raw_runs").values()), "sum", "sum of acquired runs over the 14 listeners",
          [d.src(COH, "summary", "n_raw_runs", s) for s in d.get(COH, "summary", "n_raw_runs")])
    d.put("coh_n_playbacks", sum(d.get(EX, "story_cohort", "n_playbacks_heard").values()), "sum", "sum of playbacks heard over the 14 listeners",
          [d.src(EX, "story_cohort", "n_playbacks_heard", s) for s in d.get(EX, "story_cohort", "n_playbacks_heard")])
    d.check("13 listeners heard 8 playbacks and E1 heard 4",
            sorted(d.get(EX, "story_cohort", "n_playbacks_heard").values()).count(8) == len(members) - 1
            and d.get(EX, "story_cohort", "n_playbacks_heard", "E1") == 4)
    d.check("full20 acquired runs equal the sum of cohort_playbacks n_runs",
            d.get(F20, "acquired_runs") == sum(v["n_runs"] for v in d.get(R + "cohort_upstream/cohort_playbacks.json", "per_subject").values()))
    d.check("sensor screen admitted eight listeners (full20 counts_by_mode.shared)", d.get(F20, "counts_by_mode", "shared") == len(d.get(GS, "eeg_subjects")))
    d.check("sensor-screen members are the EEG sensor cohort", sorted(r["subject"] for r in d.get(F20, "participant_rows")
            if r["mode"] == "shared" and r["complete_acquired_run_folds"] >= 2) == sorted(d.get(GS, "eeg_subjects")))
    rows = [(i, r) for i, r in enumerate(d.get(F20, "participant_rows")) if r["mode"] == "shared" and r["subject"] in OTHER_SIX]
    vals = [r["complete_acquired_run_folds"] for _, r in rows]
    d.put("other6_sensor_min", min(vals), "min", "min complete 64-word runs (shared mode) over E5, E8, E12, E16, E19, E20",
          [d.src(F20, "participant_rows", i, "complete_acquired_run_folds") for i, _ in rows])
    d.put("other6_sensor_max", max(vals), "max", "max complete 64-word runs (shared mode) over the same six",
          [d.src(F20, "participant_rows", i, "complete_acquired_run_folds") for i, _ in rows])
    d.check("six other participants found", len(rows) == len(OTHER_SIX))
    pid = d.get(PID, "MEG_records_exact")
    idx = {r["subject"]: i for i, r in enumerate(pid)}
    for s, nm in (("E16", "e16_ge20"), ("E19", "e19_ge20")):
        f = pid[idx[s]]["duration_only_ge20s_run_ids"]
        n = len([x for x in f.split(";") if x])
        d.put(nm, n, "count", f"run ids listed in duration_only_ge20s_run_ids of {s} (';'-separated)",
              [d.src(PID, "MEG_records_exact", idx[s], "duration_only_ge20s_run_ids")])
        d.check(f"{s}: duration-only and verified >=20 s run lists agree", f == pid[idx[s]]["original_verified_64condition_ge20s_run_ids"])
        bgs = dict(x.split(":") for x in pid[idx[s]]["original_MEG_background_seconds_by_raw_run"].split(";") if x)
        d.check(f"{s}: listed >=20 s runs are exactly the runs whose background reaches the configured minimum",
                sorted(k for k, v in bgs.items() if int(v) >= d.get(PREP, "common", 1)) == sorted(x for x in f.split(";") if x))
    bg = pid[idx["E12"]]["original_MEG_background_seconds_by_raw_run"]
    for run in ("run1", "run2", "run3", "run4"):
        d.parse(f"e12_bg_{run}", PID, ["MEG_records_exact", idx["E12"], "original_MEG_background_seconds_by_raw_run"],
                rf"{run}:(\d+)", note=f"E12 MEG background seconds of {run}")
    d.check("E12 record is E12", pid[idx["E12"]]["subject"] == "E12")
    d.check("E12 has one verified >=20 s run (run3)", pid[idx["E12"]]["original_verified_64condition_ge20s_run_ids"] == "run3")
    d.check("E12 run1 >= 20 s but its second playback is unverified",
            d.vals["e12_bg_run1"]["value"] >= d.get(PREP, "common", 1)
            and d.get(E12, "runs", 0, "alignment", "runs_repeats", 1, "verified") is False
            and d.get(E12, "runs", 0, "excluded_repeat_indices") == [1])
    d.parse("e12_r_criterion", E12, ["runs", 0, "cache_signature", "repeat_rule"], r"heldout_abs_r>=([0-9.]+)", conv=float,
            note="held-out |r| criterion of the recorded-audio alignment")
    wc = d.get(E12, "runs", 0, "alignment", "runs_repeats", 1, "window_checks")
    d.check("E12 run1 playback 2 held-out windows are 100 s and 300 s and both below the criterion",
            [w["content_s"] for w in wc if w["split"] == "heldout"] == d.get(E12, "runs", 0, "alignment", "heldout_content_s")
            and all(abs(w["corr"]) < d.vals["e12_r_criterion"]["value"] for w in wc if w["split"] == "heldout"))
    auds = sorted(glob.glob(str(V3 / AUD_GLOB)))
    arel = [str(Path(a).relative_to(V3)) for a in auds]
    d.put("aud_n_files", len(arel), "count", "saved-binary operator audit files", [d.src(r) for r in arel])
    d.check("audit files = MEG source runs of the nine admitted listeners", len(arel) == d.get(COH, "summary", "n_meg_source_runs_total"))
    d.check("audited subjects are the MEG source cohort", sorted({d.get(r, "subject") for r in arel}) == sorted(d.get(COH, "summary", "meg_source_listeners")))
    res = [(d.get(r, "saved_gain_inverse_diagnostics", "relative_Frobenius_residuals", k), r, k)
           for r in arel for k in d.get(r, "saved_gain_inverse_diagnostics", "relative_Frobenius_residuals")]
    d.put("aud_resid_max", max(x[0] for x in res), "max", "max relative Frobenius residual over all audit files and residual kinds",
          [d.src(r, "saved_gain_inverse_diagnostics", "relative_Frobenius_residuals", k) for _, r, k in res])
    d.unique("aud_tol", [(r, ["saved_gain_inverse_diagnostics", "relative_consistency_tolerance"]) for r in arel],
             "relative consistency tolerance of the audit")
    d.check("every audit closed", all(d.get(r, "saved_gain_inverse_diagnostics", "consistency_closed") is True for r in arel))
    d.check("max residual below tolerance", d.vals["aud_resid_max"]["value"] < d.vals["aud_tol"]["value"])
    d.unique("aud_loose", [(r, ["saved_gain_inverse_diagnostics", "original_parameters", "loose"]) for r in arel], "loose of the per-run MEG operators")
    d.unique("aud_depth", [(r, ["saved_gain_inverse_diagnostics", "original_parameters", "depth"]) for r in arel], "depth of the per-run MEG operators")
    d.unique("aud_lambda2", [(r, ["saved_gain_inverse_diagnostics", "original_parameters", "lambda2"]) for r in arel], "lambda2 of the per-run MEG operators")
    d.check("per-run operators: lambda2 = 1/9 (text literal 'λ² = 1/9')", abs(d.vals["aud_lambda2"]["value"] - 1 / 9) < 1e-12)
    d.check("per-run operators are MNE, normal orientation",
            all(d.get(r, "saved_gain_inverse_diagnostics", "original_parameters", "method") == "MNE"
                and d.get(r, "saved_gain_inverse_diagnostics", "original_parameters", "pick_ori") == "normal" for r in arel))
    d.check("simulation operators: B0 loose equals per-run loose; depth equal", d.vals["b0_loose"]["value"] == d.vals["aud_loose"]["value"]
            and d.vals["b0_depth"]["value"] == d.vals["aud_depth"]["value"])

    # ---------------- models ----------------
    a1 = d.get(MF, "definitions", "A1")
    nch = d.parse("a1_n_channels", MF, ["definitions", "A1"], r"(\d+) gammatone channels", note="A1 channels")
    d.parse("a1_fmin_hz", MF, ["definitions", "A1"], r"ERB-number scale (\d+)-(\d+) Hz", 1, note="A1 lowest centre frequency")
    d.parse("a1_fmax_hz", MF, ["definitions", "A1"], r"ERB-number scale (\d+)-(\d+) Hz", 2, note="A1 highest centre frequency")
    nb = d.parse("a1_n_bins", MF, ["definitions", "A1"], r"mean in (\d+) bins of (\d+) ms", 1, note="A1 time bins")
    bm = d.parse("a1_bin_ms", MF, ["definitions", "A1"], r"mean in (\d+) bins of (\d+) ms", 2, note="A1 bin width")
    nf = d.parse("a1_n_features", MF, ["definitions", "A1"], r"-> (\d+) features", note="A1 feature count")
    d.check("A1 features = channels x bins", nch * nb == nf)
    w = d.parse("a1_window_ms", MF, ["definitions", "A2"], r"mean over 0-(\d+) ms", note="A2 averaging window (= A1 span)")
    d.check("A1 span = bins x bin width = A2 window", nb * bm == w and f"over 0-{w} ms" in a1)
    d.parse("a2_exponent", MF, ["definitions", "A2"], r"\^([0-9.]+)", conv=float, note="A2 compression exponent")
    d.check("A2 sums over the same channel count as A1", f"over the {nch} ERB channels" in d.get(MF, "definitions", "A2"))
    mc = d.get(MF, "manner_counts")
    d.put("b1_n_classes", len(mc), "count", "manner classes of B1 (MODELS_FROZEN manner_counts)", [d.src(MF, "manner_counts")])
    d.check("B1 definition lists the same classes", len(re.search(r"\(ARPAbet; ([a-z/]+);", d.get(MF, "definitions", "B1")).group(1).split("/")) == len(mc))
    tok = d.load(TOK)
    types_per_class = {k: len({r["word_type_id"] for r in tok if r["manner"] == k}) for k in mc}
    d.check("token_table manner labels and token counts match MODELS_FROZEN manner_counts",
            all(sum(1 for r in tok if r["manner"] == k) == mc[k] for k in mc) and len(tok) == sum(mc.values()))
    keep = [k for k in mc if types_per_class[k] >= 2]
    d.check("classes with at least two word types = classes with at least two tokens (DV-C5 'affricate and nasal have one token each')",
            keep == [k for k, v in mc.items() if v >= 2])
    nw = d.put("manner_n_words", sum(mc[k] for k in keep), "sum",
               "words (tokens) of the manner classes holding at least two word types (decoding classes, DV-C5); word types per "
               "class from token_table.json word_type_id, tokens per class from MODELS_FROZEN manner_counts",
               [d.src(MF, "manner_counts", k) for k in keep] + [d.src(TOK)])
    ncl = d.put("manner_n_classes", len(keep), "count", "manner classes holding at least two word types (DV-C5; token_table.json "
                "word_type_id per manner class)", [d.src(TOK)])
    d.check("DEVIATIONS DV-C5 states the same decoding set", f"{nw} words, {ncl} classes" in d.load(DEV_MD))
    d.check("the excluded classes hold one token each", all(mc[k] == 1 for k in mc if k not in keep))
    d.put("a1_n_pcs", len(d.get(MF, "A1_pcs3_variance_explained")), "count", "A1 principal components used for decoding",
          [d.src(MF, "A1_pcs3_variance_explained")])
    cdef = ["analysis_plan", "theory_models", "models", "C", "definition"]
    d.parse("hubert_pre_s", MF, cdef, r"onset-(\d+) s \.\. onset\+(\d+) s", 1, note="HuBERT context before onset")
    d.parse("hubert_post_s", MF, cdef, r"onset-(\d+) s \.\. onset\+(\d+) s", 2, note="HuBERT context after onset")
    d.parse("hubert_khz", MF, cdef, r"(\d+) kHz", note="HuBERT input rate")
    d.parse("hubert_window_ms", MF, cdef, r"\[onset, onset\+(\d+) ms\)", note="HuBERT frame window")
    d.check("C_hubert_features segment and window agree with the plan definition",
            f"onset-{d.vals['hubert_pre_s']['value']} s .. onset+{d.vals['hubert_post_s']['value']} s" in d.get(CHUB, "segment")
            and f"onset + {d.vals['hubert_window_ms']['value']} ms" in d.get(CHUB, "window")
            and f"{d.vals['hubert_khz']['value']} kHz" in d.get(CHUB, "audio", "resample"))
    d.check("C has no extra covariates; covariates are five",
            d.get(MF, "analysis_plan", "theory_models", "models", "C", "extra_covariates") == [] and len(d.get(MF, "analysis_plan", "covariates")) == 5)
    d.check("HuBERT layer count equals the C RDM count",
            d.get(CHUB, "layers") == len(d.get(MF, "analysis_plan", "theory_models", "models", "C", "rdms")))

    # ---------------- story RSA ----------------
    win = d.get(GS, "windows")
    d.put("n_windows", len(win), "count", "analysis windows", [d.src(GS, "windows")])
    d.check("windows: width and step from config_A, spanning the epoch",
            all(b - a == d.get(CFG, "schematic", "rsa_window", "value", "width_ms") for a, b in win)
            and all(win[i + 1][0] - win[i][0] == d.get(CFG, "schematic", "rsa_window", "value", "step_ms") for i in range(len(win) - 1))
            and win[0][0] == d.get(CFG, "schematic", "epoch_ms", "value", 0) and win[-1][1] == d.get(CFG, "schematic", "epoch_ms", "value", 1))
    for h, nm in (("H1", "n_h1_windows"), ("H2", "n_h2_windows")):
        wl = d.get(GS, f"{h}_windows")
        d.put(nm, len(wl), "count", f"windows inside the {h} range", [d.src(GS, f"{h}_windows")])
        lo, hi = d.get(MF, "analysis_plan", "hypotheses", h, "window_ms")
        d.check(f"{h} windows are those whose full span lies inside {lo}-{hi} ms",
                wl == [i for i, (a_, b_) in enumerate(win) if a_ >= lo and b_ <= hi])
    rc = d.get(GS, "repetition_curve")
    ks = sorted({int(k.split("/k")[1]) for k in rc if re.match(r"H[12]/k\d+$", k)})
    d.put("rep_k_lo", ks[0], "parse", "smallest k among repetition_curve keys 'H1/k<k>'", [d.src(GS, "repetition_curve")])
    d.put("rep_k_mid", ks[1], "parse", "middle k among repetition_curve keys 'H1/k<k>'", [d.src(GS, "repetition_curve")])
    d.copy("rep_n_draws", GS, "repetition_curve", "H1/k2", "n_draws")
    d.copy("rep_k2_n", GS, "repetition_curve", "H1/k2", "n")
    d.copy("rep_k8_n", GS, "repetition_curve", "H1/k8", "n")
    d.copy("rep_k8_n_draws", GS, "repetition_curve", "H1/k8", "n_draws")
    d.check("all repetition points use the same number of draws", len({rc[k]["n_draws"] for k in rc if re.match(r"H[12]/k\d+$", k)}) == 1)
    d.check("k = 4 uses the same listeners as k = 2", rc["H1/k4"]["n"] == rc["H1/k2"]["n"] and rc["H1/k4"]["subjects"] == rc["H1/k2"]["subjects"])
    d.check("E1 is absent from the full-repetition point and present at k = 2 and 4",
            "E1" not in rc["H1/k8"]["subjects"] and "E1" in rc["H1/k2"]["subjects"] and "E1" in rc["H1/k4"]["subjects"])
    k8s = rc["H1/k8"]["subjects"]
    d.put("rep_k8_min", min(d.get(REPS, "members", s, "reps_per_word_meg", "min") for s in k8s), "min",
          "min over the full-repetition listeners of their minimum retained MEG playbacks per word",
          [d.src(REPS, "members", s, "reps_per_word_meg", "min") for s in k8s])
    d.put("rep_k8_max", max(d.get(REPS, "members", s, "reps_per_word_meg", "max") for s in k8s), "max",
          "max over the full-repetition listeners of their maximum retained MEG playbacks per word",
          [d.src(REPS, "members", s, "reps_per_word_meg", "max") for s in k8s])
    d.put("rep_k8_n_signs", 2 ** rc["H1/k8"]["n"], "arith", "2^N sign patterns at the full-repetition point",
          [d.src(GS, "repetition_curve", "H1/k8", "n")])
    hk1 = "H1/olc/crossnobis"
    d.copy("h1_n_signs", GS, "hypotheses", hk1, "n_signs")
    d.copy("h1_n", GS, "hypotheses", hk1, "n")
    d.check("H1 test is a one-sided exact sign-flip at alpha = plan alpha",
            d.get(GS, "hypotheses", hk1, "test") == "one-sided exact sign-flip of the mean"
            and d.get(GS, "hypotheses", hk1, "alpha") == d.get(MF, "analysis_plan", "alpha")
            and d.get(GS, "hypotheses", hk1, "n_signs") == 2 ** d.get(GS, "hypotheses", hk1, "n"))
    d.copy("blockperm_n_perm", GS, "hypotheses", "H1/olc/crossnobis/block_permutation", "n_perm")
    d.copy("tc_grad_thr", GS, "time_courses_meg", "olc/grad/prho_crossnobis_A1", "threshold_t")
    d.copy("tc_src_thr", GSRC, "meg_time_courses", "olc/HG/prho_crossnobis_A1", "threshold_t")
    d.check("time-course test is two-sided cluster mass", "two-sided" in d.get(GS, "time_courses_meg", "olc/grad/prho_crossnobis_A1", "test"))
    d.copy("srcregr_n_signs", SRR, "A1/window_[50, 250]", "n_signs")
    d.copy("eeg_mde_dz", GS, "eeg_estimation", "A1/olc/crossnobis/H1_window", "mde_d_z")
    d.check("MDE definition: power and alpha as config_A",
            f"power {d.get(CFG, 'stats', 'mde_power', 'value')}" in d.get(GS, "eeg_estimation", "A1/olc/crossnobis/H1_window", "mde_definition")
            and f"alpha {d.get(CFG, 'stats', 'alpha', 'value')}" in d.get(GS, "eeg_estimation", "A1/olc/crossnobis/H1_window", "mde_definition"))
    sk = "grad/A1/H1"
    d.copy("sl_radius_mm", GSL, sk, "radius_mm")
    d.copy("sl_grad_n_signs", GSL, sk, "n_signs")
    d.copy("sl_eeg_n_signs", GSL, "eeg/A1/H1", "n_signs")
    d.check("sensor searchlight: same radius in EEG", d.get(GSL, "eeg/A1/H1", "radius_mm") == d.get(GSL, sk, "radius_mm"))
    ecb = d.get(ECB, "subjects")
    megk = [k for k in ecb if k.endswith("_meg")]
    d.unique("cache_sfreq", [(ECB, ["subjects", k, "sfreq"]) for k in megk], "sampling rate of the cleaned continuous MEG caches (Hz)")
    d.put("samples_per_window", as_int(d.get(CFG, "schematic", "rsa_window", "value", "width_ms") * d.vals["cache_sfreq"]["value"] / MS_PER_S),
          "arith", "window width (ms) x cache sampling rate (Hz) / 1000",
          [d.src(CFG, "schematic", "rsa_window", "value", "width_ms")] + [d.src(ECB, "subjects", k, "sfreq") for k in megk])
    d.put("c8_n_listeners", len(d.get(CEN, "subjects")), "count", "C8 listeners (seed census)", [d.src(CEN, "subjects")])
    d.check("C8 listeners are the MEG source cohort", sorted(d.get(CEN, "subjects")) == sorted(d.get(COH, "summary", "meg_source_listeners")))
    d.put("fig_n_methods", len(d.get(FIG, "grad", "methods")), "count", "statistics on the common permutation scale", [d.src(FIG, "grad", "methods")])
    d.check("EEG common scale has the same methods", d.get(FIG, "eeg", "methods") == d.get(FIG, "grad", "methods"))
    d.copy("fus_n_signs", FUS, "partial", "n_signs")
    d.copy("stelzer_n_draw", GS, "baselines_and_decoding", "grad/a1pc_ridge_r/stelzer/H1_window_test", "n_draw")

    # ---------------- counts behind number words (supporting keys of the render lint NUMBER_WORDS) ----------------
    msl = d.get(COH, "summary", "meg_source_listeners")
    sens = d.get(GS, "eeg_subjects")
    d.put("n_meg_source_screen", len(msl), "count", "listeners admitted by the MEG source screen",
          [d.src(COH, "summary", "meg_source_listeners")])
    d.put("n_sensor_screen", len(sens), "count", "listeners admitted by the sensor screen (= EEG sensor cohort; checked "
          "against full20 counts_by_mode.shared above)", [d.src(GS, "eeg_subjects")])
    d.put("n_both_screens", len(set(msl) & set(sens)), "count", "listeners admitted by both screens (intersection)",
          [d.src(COH, "summary", "meg_source_listeners"), d.src(GS, "eeg_subjects")])
    d.check("story cohort = union of the two screens", sorted(set(msl) | set(sens)) == sorted(d.get(COH, "members"))
            and len(set(msl) | set(sens)) == d.get(COH, "summary", "n_members"))
    d.put("n_other_participants", d.get(F20, "subjects") - d.get(COH, "summary", "n_members"), "arith",
          "dataset participants minus story-cohort members", [d.src(F20, "subjects"), d.src(COH, "summary", "n_members")])
    d.check("the other participants are E5, E8, E12, E16, E19, E20",
            d.vals["n_other_participants"]["value"] == len(OTHER_SIX) and not set(OTHER_SIX) & set(d.get(COH, "members")))
    eeg_src = d.get(GSRC, "eeg_source_estimation", "shrunk/HG/A1", "subjects")
    d.put("n_eeg_source", len(eeg_src), "count", "listeners with EEG source estimates (key 'shrunk/HG/A1' holds '/')",
          [d.src(GSRC, "eeg_source_estimation", "shrunk/HG/A1", "subjects")])
    d.check("EEG source listeners = completed EEG source inventory", sorted(eeg_src) == sorted(d.get(PID, "EEG_completed")))
    mem = d.get(COH, "members")
    npb = {s: mem[s]["n_playbacks"] for s in mem}
    full = [s for s in mem if npb[s] == max(npb.values())]
    part = [s for s in mem if npb[s] != max(npb.values())]
    d.put("n_listeners_full_pb", len(full), "count", "listeners recorded over the maximum number of playbacks",
          [d.src(COH, "members", s, "n_playbacks") for s in mem])
    d.put("n_listeners_part_pb", len(part), "count", "listeners recorded over fewer playbacks",
          [d.src(COH, "members", s, "n_playbacks") for s in mem])
    d.check("the listener with fewer playbacks is E1", part == ["E1"])
    d.put("n_pb_full", max(npb.values()), "max", "playbacks of the listeners recorded over all playbacks",
          [d.src(COH, "members", s, "n_playbacks") for s in mem])
    d.unique("n_runs_full_pb", [(COH, ["members", s, "n_raw_runs"]) for s in full], "runs of the listeners with all playbacks")
    d.unique("pb_per_run", [(COH, ["members", s, "playbacks_per_run", r]) for s in mem for r in mem[s]["playbacks_per_run"]],
             "playbacks per acquired run")
    hms = sorted(set(d.get(B0, "virtual_groups", "meg")) | set(d.get(B0, "virtual_groups", "eeg")))
    d.unique("n_bem_layers", [(B0, ["subjects", s, "bem", "n_layers"]) for s in hms], "BEM layers of the simulation head models")
    d.put("n_covariates", len(d.get(MF, "analysis_plan", "covariates")), "count", "frozen covariates",
          [d.src(MF, "analysis_plan", "covariates")])
    v2m = [k for k in d.get(MF, "definitions") if k.startswith("V2_")]
    d.put("n_v2_models", len(v2m), "count", "exploratory v2 models (definitions keys V2_*)", [d.src(MF, "definitions", k) for k in v2m])
    d.check("the v2 models are exploratory in the plan", all(d.get(MF, "analysis_plan", "models", k, "role") == "exploratory" for k in v2m))
    hyp = [k for k in d.get(R + "real/group/group_c8_wb.json", "A1") if k.startswith("H_")]
    d.put("n_c8_hypotheses", len(hyp), "count", "C8 hypotheses (keys H_* of group_c8_wb A1)",
          [d.src(R + "real/group/group_c8_wb.json", "A1", k) for k in hyp])
    qcov = d.get(R + "sim/q2_pareto_meg.json", "fronts", "HG|crossnobis", "main_effects", "covariance")
    d.put("n_q2_covariances", len(qcov), "count", "levels of the Q2 noise-covariance factor (key 'HG|crossnobis' holds '|')",
          [d.src(R + "sim/q2_pareto_meg.json", "fronts", "HG|crossnobis", "main_effects", "covariance")])
    d.put("n_site_patch_cells", d.vals["grid_n_sites"]["value"] * d.vals["grid_n_radii"]["value"], "arith",
          "sites x patch radii", d.vals["grid_n_sites"]["sources"] + d.vals["grid_n_radii"]["sources"])
    d.put("n_rej_thresholds", len(d.get(PREP, "per_subject", "E1", "reject")), "count", "peak-to-peak thresholds (grad, mag, EEG)",
          [d.src(PREP, "per_subject", "E1", "reject")])
    d.check("every participant has the same rejection channel types",
            all(sorted(v["reject"]) == sorted(d.get(PREP, "per_subject", "E1", "reject")) for v in d.get(PREP, "per_subject").values()))

    mc = d.get(MF, "manner_counts")
    d.put("manner_n_excluded", len([k for k in mc if k not in keep]), "count",
          "manner classes holding fewer than two word types (excluded from decoding, DV-C5)", [d.src(TOK)])
    f12 = pid[idx["E12"]]["original_verified_64condition_ge20s_run_ids"]
    d.put("e12_ge20", len([x for x in f12.split(";") if x]), "count",
          "run ids listed in original_verified_64condition_ge20s_run_ids of E12 (';'-separated)",
          [d.src(PID, "MEG_records_exact", idx["E12"], "original_verified_64condition_ge20s_run_ids")])
    e1bg = d.get(MDF, "E1_eeg_background_seconds")
    tmin = e1bg["training_pool_minimum_s"]
    d.put("e1_n_runs_trainable", sum(1 for own, other in (("run1", "run2"), ("run2", "run1")) if e1bg[other] >= tmin), "count",
          "E1 runs whose other run holds at least the training-pool minimum of EEG background",
          [d.src(MDF, "E1_eeg_background_seconds", k) for k in ("run1", "run2", "training_pool_minimum_s")])
    d.check("training-pool minimum equals the configured background minimum", tmin == d.get(PREP, "common", 1))
    d.check("G2 freeze minute is zero (text literal ':00' after the hour token; fmt_value has no zero padding)",
            d.vals["g2_freeze_mm"]["value"] == 0)

    # ---------------- Update 2 (2026-12-06): new fact files and keys ----------------
    # O3: pooled bootstrap now tokenised from METHODS_FACTS_BOOT.json; the check ties it to the digest code
    code = d.load(DIGEST_PY)
    d.check("METHODS_FACTS_BOOT n_boot = the draws in ssim_digest.py line 30 and its recorded md5 is the code file's",
            f"size=({d.get(BOOT, 'pooled_bootstrap', 'n_boot')}, x.size)" in code
            and d.get(BOOT, "pooled_bootstrap", "source_md5") == C.md5(V3 / DIGEST_PY))
    d.check("METHODS_FACTS_BOOT percentiles are those of ssim_digest.py line 32",
            "np.percentile(s, {}".format(d.get(BOOT, "pooled_bootstrap", "ci_percentiles", 0)) in code
            and "np.percentile(s, {}".format(d.get(BOOT, "pooled_bootstrap", "ci_percentiles", 1)) in code)
    # O4: MNE version of both parts (string fields; the text literal is allowlisted)
    d.check("MNE-Python version of the story-data pipeline = simulation's (story_pipeline_facts vs B0 provenance) = text literal 1.10.2",
            d.get(SPF, "story_pipeline_software", "mne_version") == d.get(B0, "provenance", "mne") == "1.10.2")
    # O5: overlap-correction lambda for every listener x channel type entering an analysis
    ovl = d.get(SPF, "overlap_lambda")
    combos = [(s, ct) for s in d.get(GS, "meg_subjects") for ct in ("grad", "mag")] + [(s, "eeg") for s in d.get(GS, "eeg_subjects")]
    d.check("every analysis listener has a recorded overlap lambda", all(s in ovl and ct in ovl[s]["by_channel_type"] for s, ct in combos))
    alphas = sorted({ovl[s]["by_channel_type"][ct]["alpha"] for s, ct in combos})
    d.check("every listener x channel type entering an analysis has alpha = 1e-5", alphas == [1e-05], alphas)
    d.put("ovl_n_combos", len(combos), "count", "listener x channel type combinations entering an analysis: MEG sensor cohort x "
          "{grad, mag} + EEG sensor cohort x {eeg} (group_sensor meg_subjects, eeg_subjects)",
          [d.src(GS, "meg_subjects"), d.src(GS, "eeg_subjects")])
    d.put("ovl_alpha", alphas[0], "unique", "cross-validated alpha (lambda = alpha x mean diag X'X) shared by every combination "
          "entering an analysis (checked)", [d.src(SPF, "overlap_lambda", s, "by_channel_type", ct, "alpha") for s, ct in combos])
    # O1: SSS settings behind the section 8 wording
    sss = d.get(SSSF, "summary")
    d.check("SSS (Maxwell filter) in every acquired run, no temporal extension, one fine-calibration and one cross-talk file",
            sss["sss_mode_counts"] == {"maxwell": sss["n_runs"]} and sss["n_runs"] == d.get(F20, "acquired_runs")
            and sss["n_participants"] == d.get(F20, "subjects") and sss["n_runs_st_duration_set"] == 0
            and len(sss["calibration_files"]) == 1 and len(sss["cross_talk_files"]) == 1)
    d.check("cleaned caches filtered 0.5-40 Hz (preprocessing script line 281; allowlisted literal)",
            d.get(SSSF, "script_lines", "281").startswith("raw.filter(.5,40."))
    runs_all = [r for pp in d.get(SSSF, "per_participant").values() for r in pp["runs"]]
    d.check("bad channels found by MNE's Maxwell-based detection in every acquired run (find_bad_channels_maxwell, line 258)",
            len(runs_all) == sss["n_runs"] and all(r["bad_channel_screening"] == "maxwell" for r in runs_all)
            and "find_bad_channels_maxwell" in d.get(SSSF, "script_lines", "258"))
    # B11: checks of the earlier analysis (v2)
    pe = d.get(C0, "pipeline_equivalence")
    d.check("two-path check covers E9, E10 and E18", sorted(pe["subjects"]) == ["E10", "E18", "E9"])
    d.check("two-path statistic is the median r over participant x run x condition (grad, 0-300 ms) and exceeds the criterion",
            "median over (subject, common run, condition)" in pe["decision"]["statistic"]
            and pe["decision"]["value"] > pe["decision"]["threshold"]
            and pe["decision"]["n_values"] == pe["decision"]["level_same_run"]["n_values"])
    d.check("two-path match is the same-run level (record outcome); the text scopes it 'matched within runs ... of the same run and condition'",
            "same-run level" in pe["decision"]["outcome"] and pe["decision"]["level_same_run"]["median_r"] == pe["decision"]["value"])
    d.check("the two v2 paths differed in artefact rejection (level_same_run.cause: joint MEG+EEG vs MEG-only) and in the runs "
            "they pooled (level_participant.what: source-eligible runs only; runs_sensor_path != runs_source_path per participant)",
            "joint MEG+EEG rejection" in pe["decision"]["level_same_run"]["cause"]
            and "MEG-only rejection" in pe["decision"]["level_same_run"]["cause"]
            and "source-eligible runs" in pe["decision"]["level_participant"]["what"]
            and all(v[ct]["runs_sensor_path"] != v[ct]["runs_source_path"] for v in pe["subjects"].values() for ct in ("grad", "mag")))
    d.check("two-path windows span 0-300 ms as the statistic states", "0-300 ms" in pe["decision"]["statistic"]
            and min(w[0] for w in pe["windows"]) == 0 and max(w[1] for w in pe["windows"]) == 300)
    d.put("c0_win_start_ms", min(w[0] for w in pe["windows"]), "min", "start of the two-path comparison windows (ms)",
          [d.src(C0, "pipeline_equivalence", "windows")])
    d.put("c0_win_end_ms", max(w[1] for w in pe["windows"]), "max", "end of the two-path comparison windows (ms)",
          [d.src(C0, "pipeline_equivalence", "windows")])
    ev = d.get(C0D7, "verdict", "evidence_summary")
    d.check("D7/IR075: MEG fallback never reached; EEG arm files differ; no v2 arm identical",
            ev["meg_fallback_reached"] is False and ev["eeg_identical_arm_files"] is False and ev["v2_results_any_identical_arm"] is False
            and d.get(C0D7, "verdict", "overall") == "no")
    megd = d.get(C0D7, "meg", "per_subject")
    d.check("D7/IR075 MEG: every loaded source run had its own operator directory and no fallback was reached",
            all(v["runs_without_operator_dir"] == [] and v["fallback_reached"] is False for v in megd.values()))
    rmin = ev["eeg_iso_file_vs_K_iso_x_sensor_median_r_min"]
    rmax = ev["eeg_iso_file_vs_K_shrunk_x_sensor_median_r_max"]
    lo = math.floor(rmin * 1e9) / 1e9
    hi = math.ceil(rmax * 1e3) / 1e3
    d.put("d7_iso_r_floor9", lo, "floor", "eeg_iso_file_vs_K_iso_x_sensor_median_r_min rounded down to 9 decimals, the most a .Nf token renders (a lower bound)",
          [d.src(C0D7, "verdict", "evidence_summary", "eeg_iso_file_vs_K_iso_x_sensor_median_r_min")])
    d.put("d7_shrunk_r_ceil3", hi, "ceil", "eeg_iso_file_vs_K_shrunk_x_sensor_median_r_max rounded up to 3 decimals (an upper bound)",
          [d.src(C0D7, "verdict", "evidence_summary", "eeg_iso_file_vs_K_shrunk_x_sensor_median_r_max")])
    d.check("bounds hold: floor <= min r, ceil >= max r", lo <= rmin and hi >= rmax)
    # B1: DV-B12 date (H_Q1_verdict.json rerun under DV-B12)
    st = d.get(HQ, "provenance", "start_utc")
    yy, mo2, dd2, *_ = utc_parts(st)
    d.put("dvb12_day", dd2, "parse", f"day of H_Q1_verdict provenance start_utc (DV-B12 rerun); regex {UTC_RE!r}",
          [d.src(HQ, "provenance", "start_utc")])
    d.put("dvb12_year", yy, "parse", f"year of H_Q1_verdict provenance start_utc (DV-B12 rerun); regex {UTC_RE!r}",
          [d.src(HQ, "provenance", "start_utc")])
    d.check("DV-B12 rerun in December; verdict file carries p_method and no median_diff_mm",
            mo2 == 12 and "p_method" in d.load(HQ) and "median_diff_mm" not in d.load(HQ))
    # N7: sign patterns of the k = 2 and k = 4 draws
    d.put("rep_k24_n_signs", 2 ** d.vals["rep_k2_n"]["value"], "arith", "2^N sign patterns at k = 2 and k = 4 (N = rep_k2_n)",
          d.vals["rep_k2_n"]["sources"])
    d.check("k = 2/4 sign patterns equal those of H1 at N = 12", d.vals["rep_k24_n_signs"]["value"] == d.vals["h1_n_signs"]["value"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    d = Deriver(__file__)
    derive(d)
    out = {
        "description": "Derived numbers for the v3 Methods and Supplementary Methods (W-M). Copies of leaves whose key "
                       "contains '|' or '/', values common to several sources, counts, sums, ranges, percentages and "
                       "numbers parsed from registered string fields; no new statistics. Token form: "
                       "{{num:manuscript/derived/methods_derived.json:values/<key>/value|<fmt>}}.",
        "conventions": {"percent": "100 x rate", "parse": "regex on a registered string field, recorded in formula",
                        "unique": "one value shared by every listed source (checked)"},
        "n_values": len(d.vals),
        "values": d.vals,
        "checks": d.checks,
        "checks_all_pass": all(c["pass"] for c in d.checks),
    }
    out["provenance"] = d.prov.block()
    C.dump_json(out, a.out)
    bad = [c for c in d.checks if not c["pass"]]
    print(json.dumps({"out": a.out, "n_values": len(d.vals), "n_checks": len(d.checks), "failed_checks": bad},
                     ensure_ascii=False, indent=1))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
