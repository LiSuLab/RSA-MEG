#!/usr/bin/env python3
"""make_r5_spec.py -- EXEC-PIPE 2026-12-09, registry batch R5 (E6/E7 MEG extension; PI decision, lead decision (b)).

Writes
  local_integrity/code/r5_spec_v4.json   the R5 entries (read by v4_numbers.layer_R5 at build time)
  local_integrity/R5_KEY_MAP.json        old key -> R5 key for every printed real-data number (and every drawn one)

Which keys: (1) every key of the rendered ledgers (v4/manuscript/rendered/*_ledger.json) that r5map.r5_key renames,
plus the printed v3ref.group_sensor.* keys (named v3 group_sensor values); (2) every real.* key drawn in the N = 14
figures (caption facts of the local mirror of figures/v4/out_m14; their old key is the runner's key_pre_r5, or for the
MATLAB package numbers the inverse of the r5map rule, checked by round trip).

How each R5 entry is made (never a typed value):
  v3 group-file key  num:results_remote/real/group/<stem>.json:<path>: the path is resolved on the re-derive shadow
      (v3 derive inputs with the N = 14 files swapped in; derived_r5/v3_shadow), giving its JSON keys; the entry
      reads them from the local mirror of the N = 14 file (md5 = the shadow copy). Cross-check: CHK-R5
      chk_r5_stats.json when it recomputes the value (hypothesis n / mean / p / n_signs; Exp C statistics).
  v3 derived key     num:manuscript/[supp/]derived/<x>_derived.json:values/<K>/value -> derived_r5/<x>_derived.json
      (the frozen derive scripts re-run on the shadow; md5 = the shadow output).
  v4 registry key    (expC.*, chk.fig.*, expC.dvc18.*, v3ref.group_sensor.*): the old entry with its files swapped
      (FILEMAP); listener-indexed aliases are re-indexed by listener name; computations whose inputs enumerate
      listeners / runs are re-enumerated on the new file by the pattern of the old inputs, after checking that the
      pattern reproduces the old input list exactly on the old file.
  new listener keys  (E6 / E7 rows of a per-listener family, no old key): made from a sibling listener's old entry
      with the name swapped; 'replaces' is null.
Unchanged printed real-data keys (cohort facts, source cohort N = 9, simulations, models, frozen appendix, display
settings) are listed in the map with the reason, by key family.
Usage: python3 -I -B make_r5_spec.py"""
import hashlib
import json
import re
import sys
import time
from collections import OrderedDict
from pathlib import Path

HERE = Path(__file__).resolve().parent
CODE = HERE.parent
sys.path.insert(0, str(CODE))
sys.path.insert(0, str(HERE))
import v4common as V  # noqa: E402
import v4_numbers as VN4  # noqa: E402
from r5map import r5_key, seg, TREE_GROUP, DERIVED, DVC13  # noqa: E402

ROOT = V.ROOT
L4 = ROOT / "v4"
LI = L4 / "local_integrity"
REG = LI / "numbers_registry_v4.json"
PIN = LI / "registry_pin_v4.json"
D5 = LI / "derived_r5"
SHADOW = D5 / "v3_shadow"
MAN = D5 / "REDERIVE_MANIFEST.json"
SELFTEST = D5 / "REDERIVE_SELFTEST_MANIFEST.json"
M14 = L4 / "results_remote" / "v4" / "real_meg14"
MIR = L4 / "results_remote" / "v4" / "mirror_m14"
CL = L4 / "results_remote" / "v4" / "checkers_local"
CHKR5 = CL / "CHK-R5" / "chk_r5_stats.json"
LEDGERS = sorted((L4 / "manuscript" / "rendered").glob("*_ledger.json"))
FIGFACTS = sorted((MIR / "figures" / "v4" / "out_m14").glob("*.caption_facts.json"))
OUT_SPEC = CODE / "r5_spec_v4.json"
OUT_MAP = LI / "R5_KEY_MAP.json"
LAYER = "real_r5"

JOB = {"group_sensor": "m14_group_sensor", "group_sensor_sl": "m14_group_sensor_sl", "group_fig3b": "m14_group_fig3b",
       "group_fusion": "m14_group_fusion", "group_c4": "m14_group_c4", "group_source": "m14_group_source",
       "group_srcregr": "m14_group_srcregr", "group_theory_models": "m14_theory_models", "c16": "m14_c16_group"}


def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def rel(p):
    return str(Path(p).resolve().relative_to(ROOT.resolve()))


def need(c, msg):
    if not c:
        raise SystemExit("make_r5_spec: " + msg)


def load(p, _c={}):
    p = str(p)
    if p not in _c:
        _c[p] = json.load(open(p, encoding="utf-8"))
    return _c[p]


def walk(obj, keys):
    for k in keys:
        obj = obj[k]
    return obj


# --------------------------------------------------------------------------- verified_by texts (from the records)
def vby_group(stem):
    job = JOB[stem]
    w = M14 / "status" / f"WRAP_{job}.json"
    d = M14 / "status" / f"DONE_{job}.json"
    W = load(w)
    need(W.get("ok") is True and load(d).get("exit_code") == 0, f"{job}: wrapper or job not ok")
    return (f"N = 14 tree (lead decision (b)): frozen v3 code {W['script'].split('revision_20261204_v3/')[1]} "
            f"(md5 {W['script_md5']}) re-run unchanged on the Mac Studio by real_meg14/code/meg14_run.py, job {job} "
            f"({rel(w)} md5 {md5(w)}, exit 0); QC parts A and B pass ({rel(M14 / 'qc' / 'QC_A.json')} md5 "
            f"{md5(M14 / 'qc' / 'QC_A.json')}, {rel(M14 / 'qc' / 'QC_B.json')} md5 {md5(M14 / 'qc' / 'QC_B.json')}); "
            f"local mirror md5 = remote md5")


def vby_derived(x):
    m, st = load(MAN), load(SELFTEST)
    name = {"q3": "q3", "main": "main", "methods": "methods", "supp": "supp"}[x]
    s = m["scripts"][name]
    need(st["ok"] is True and st["scripts"][name]["n_values_changed_vs_v3"] == 0, "self-test record not clean")
    n_self = sum(v["n_values"] for v in st["scripts"].values())
    fc = s["failed_checks"]
    return (f"frozen v3 {Path(s['script']).name} (md5 {s['script_md5']}) re-run unchanged on the N = 14 results by "
            f"derive_r5/rederive_meg14.py (md5 {m['wrapper_md5']}; {rel(MAN)} md5 {md5(MAN)}); the same wrapper "
            f"reproduces all {n_self} v3 derived values on the v3 inputs ({rel(SELFTEST)} md5 {md5(SELFTEST)})"
            + (f"; the script's own text-claim checks that no longer hold at N = 14 ({len(fc)}) are listed in the "
               f"manifest and reported to the writers" if fc else "; all of the script's own checks pass"))


def vby_chkfig():
    cop = MIR / "figures" / "v4" / "code_m14" / "COPIES.json"
    return (f"CHK-FIG checker scripts re-run on the Mac Studio on the N = 14 inputs as recorded copies "
            f"(figures/chk_fig/code_m14; substitutions in {rel(cop)} md5 {md5(cop)}); outputs copied with md5 to "
            f"{rel(CL / 'CHK-FIG-M14')}; chk_fig1d re-computes the Fig 1d maps and matches the MATLAB package, "
            f"chk_fig4c reproduces the stored Fig 4c cluster (same nodes, same p)")


FILEMAP = {
    "v4/results_remote/v4/real/q2mod/results/c16/group_c16.json":
        "v4/results_remote/v4/real_meg14/q2mod/results/c16/group_c16.json",
    "v4/results_remote/v4/checkers_local/CHK-FIG/chk_maxwell.json":
        "v4/results_remote/v4/checkers_local/CHK-FIG-M14/chk_maxwell.json",
    "v4/results_remote/v4/checkers_local/CHK-FIG/chk_fig4c_midline.json":
        "v4/results_remote/v4/checkers_local/CHK-FIG-M14/chk_fig4c_midline.json",
    "v4/results_remote/v4/checkers_local/CHK-FIG/chk_fig1d.json":
        "v4/results_remote/v4/checkers_local/CHK-FIG-M14/chk_fig1d.json",
    "v4/figures/values/Fig1/dvc18_example_listener.json":
        "v4/results_remote/v4/mirror_m14/figures/v4/panels_m14/Fig1/dvc18_example_listener.json",
    "v4/local_integrity/derived_r3/fig1b_example.json": "v4/local_integrity/derived_r5/fig1b_example_m14.json",
    "v3/results_remote/real/group/group_sensor.json": "v4/results_remote/v4/real_meg14/results/group/group_sensor.json",
}


def vby_for_file(newf):
    if newf.endswith("c16/group_c16.json"):
        return vby_group("c16")
    if "CHK-FIG-M14" in newf:
        return vby_chkfig()
    if newf.endswith("dvc18_example_listener.json"):
        return ("frozen prep_fig1.py run as the N = 14 copy prep_fig1_m14.py (candidates = MEG and EEG sensor cohorts "
                "of the N = 14 config); winner recomputed as the argmax of r_candidates by derive_r5/derive_r5_fig.py "
                "(R3 function dvc18) and equal")
    if newf.endswith("fig1b_example_m14.json"):
        return ("R3 derivation fig1b_example (derive_r3_local.py, unchanged) applied by derive_r5/derive_r5_fig.py to "
                "the N = 14 example file of the DV-C18 winner; the copy that wrote it matches the npz provenance md5")
    if newf.endswith("real_meg14/results/group/group_sensor.json"):
        return vby_group("group_sensor")
    raise SystemExit(f"no verified_by for {newf}")


# --------------------------------------------------------------------------- patterns over listeners / runs
def pat(jp):
    return tuple("E*" if isinstance(x, str) and re.fullmatch(r"E\d+", x) else "#" if isinstance(x, int) and
                 not isinstance(x, bool) else x for x in jp)


def enum(obj, p):
    """All concrete paths of obj matching pattern p, in dict / list order."""
    if not p:
        return [[]]
    h, rest = p[0], p[1:]
    out = []
    if h == "E*":
        if isinstance(obj, dict):
            for k in obj:
                if re.fullmatch(r"E\d+", k):
                    out += [[k] + t for t in enum(obj[k], rest)]
    elif h == "#":
        if isinstance(obj, list):
            for i, v in enumerate(obj):
                out += [[i] + t for t in enum(v, rest)]
    else:
        if isinstance(obj, dict) and h in obj:
            out += [[h] + t for t in enum(obj[h], rest)]
    return out


def regroup_inputs(old_inputs):
    """[(file, pattern, [old paths])] in order (consecutive inputs of one file and pattern form one group)."""
    groups = []
    for i in old_inputs:
        f, jp = i["file"], list(i["json_path"])
        p = pat(jp)
        if groups and groups[-1][0] == f and groups[-1][1] == p:
            groups[-1][2].append(jp)
        else:
            groups.append((f, p, [jp]))
    return groups


# --------------------------------------------------------------------------- crosscheck from CHK-R5
def chk_r5_xc(newfile, keys):
    """CHK-R5 crosscheck for a group_sensor hypothesis value or an Exp C statistic, when CHK-R5 recomputed it."""
    C = load(CHKR5)
    if newfile.endswith("real_meg14/results/group/group_sensor.json") and len(keys) == 3 and keys[0] == "hypotheses":
        try:
            walk(C, keys)
        except (KeyError, IndexError, TypeError):
            return None
        return {"file": rel(CHKR5), "json_path": list(keys),
                "role": "CHK-R5 standard-library recomputation from the stored per-listener values", "rel_tol": 1e-12}
    if newfile.endswith("c16/group_c16.json"):
        try:
            walk(C, ["expC"] + list(keys))
        except (KeyError, IndexError, TypeError):
            return None
        return {"file": rel(CHKR5), "json_path": ["expC"] + list(keys),
                "role": "CHK-R5 standard-library recomputation from the stored per-listener values", "rel_tol": 1e-12}
    return None


# --------------------------------------------------------------------------- entry makers
def typed_keys(obj, keys):
    """The v3 path keys with list positions as int (the registry's json_path form)."""
    out = []
    for k in keys:
        if isinstance(obj, list):
            k = int(k)
        out.append(k)
        obj = obj[k]
    return out


LISTENER_LISTS = ("per_subject", "z_per_participant")


def listener_at(obj, keys):
    """Name of the listener a path addresses by list position (.../<per_subject|z_per_participant>/[<model>/]<i>,
    names from the 'subjects' list next to it), or None."""
    keys = list(keys)
    for k, x in enumerate(keys):
        if x in LISTENER_LISTS:
            parent = walk(obj, keys[:k])
            idx = next((y for y in keys[k + 1:] if isinstance(y, int)), None)
            if idx is not None and isinstance(parent, dict) and isinstance(parent.get("subjects"), list):
                return parent["subjects"][idx]
    return None


class Absent(Exception):
    """The printed path has no value in the N = 14 file (e.g. a cluster or a table row that no longer exists)."""


def from_v3(new_key, old_key):
    """(spec entry, old value or None, file family) for a v3 num key (group file or derived file)."""
    body = old_key[4:] if old_key.startswith("num:") else old_key
    f, _, jp = body.rpartition(":")
    try:
        res = V.v3_resolve("num:" + body, root=SHADOW)
    except Exception as ex:  # noqa: BLE001
        if "not found" in str(ex):
            raise Absent(str(ex)) from None
        raise
    keys = typed_keys(load(res["file"]), res["json_keys"])
    try:
        oldv, old_exists = V.v3_resolve("num:" + body)["value"], True
    except Exception:  # noqa: BLE001  (absent at N = 12, e.g. a 13th listener index or a new table row)
        oldv, old_exists = None, False
    old_key = old_key if old_exists else None
    who = listener_at(load(res["file"]), keys)
    if who is not None and old_exists:
        f0, _, _ = body.rpartition(":")
        was = listener_at(load(V.L3 / f0), typed_keys(load(V.L3 / f0), V.v3_resolve("num:" + body)["json_keys"]))
        if was != who:   # the position now holds another listener (E6, E7 joined the list): not the same number
            old_key, oldv = None, None
    m = re.fullmatch(r"results_remote/real/group/(\w+)\.json", f)
    if m:
        stem = m.group(1)
        newf = M14 / "results" / "group" / f"{stem}.json"
        rep = load(MAN)["replaced"][f]
        need(md5(newf) == rep["mirror_md5"] == md5(SHADOW / f), f"{f}: mirror md5 differs from the shadow")
        e = {"key": new_key, "layer": LAYER, "kind": "result", "file": rel(newf), "json_path": keys,
             "replaces": old_key, "verified_by": vby_group(stem),
             "description": f"N = 14 value of {f}:{jp} (frozen v3 code re-run, lead decision (b))"}
        xc = chk_r5_xc(rel(newf), keys)
        if xc:
            e["crosscheck"] = xc
        return e, oldv, stem
    if f == DVC13:
        newf = M14 / "qc" / "dvc13_diag_presence.json"
        need(md5(newf) == md5(SHADOW / f), "dvc13 mirror md5 differs from the shadow")
        return ({"key": new_key, "layer": LAYER, "kind": "result", "file": rel(newf), "json_path": keys,
                 "replaces": old_key, "verified_by": vby_group("group_sensor"),
                 "description": f"N = 14 value of {f}:{jp}"}, oldv, "dvc13")
    if f in DERIVED:
        x = DERIVED[f]
        newf = D5 / Path(f).name
        need(md5(newf) == md5(SHADOW / f), f"{f}: derived_r5 copy differs from the shadow output")
        ent = {"key": new_key, "layer": LAYER, "kind": "result", "file": rel(newf), "json_path": keys,
               "replaces": old_key, "verified_by": vby_derived(x),
               "description": f"N = 14 value of derived {f}:{jp} (frozen derive script re-run)"}
        # a copied leaf of a file CHK-R5 recomputed: cross-checked there
        dv = walk(load(newf), keys[:-1])
        if dv.get("op") == "copy" and len(dv.get("sources", [])) == 1:
            s0 = dv["sources"][0]
            stem = Path(s0["file"]).stem
            if s0["file"] == f"results_remote/real/group/{stem}.json" and stem == "group_sensor":
                xc = chk_r5_xc(rel(M14 / "results" / "group" / "group_sensor.json"), list(s0["json_path"]))
                if xc:
                    ent["crosscheck"] = xc
        return ent, oldv, "derived"
    raise SystemExit(f"no v3 family for {old_key}")


def from_v4(new_key, old_key, E, listener=None):
    """(spec entry, old value) for a v4 registry key; listener: build for this listener from a sibling's entry."""
    e = E[old_key]
    name = listener or (old_key.rsplit(".", 1)[1] if re.search(r"\.E\d+$", old_key) else None)
    base = {"key": new_key, "layer": LAYER, "kind": e["kind"], "replaces": None if listener else old_key}
    if e.get("fmt_hint"):
        base["hint"] = e["fmt_hint"]
    if e.get("role"):
        base["role"] = e["role"]
    if "source" in e:
        of = e["source"]["file"]
        need(of in FILEMAP, f"{old_key}: no N = 14 counterpart for {of}")
        nf = FILEMAP[of]
        jp = list(e["source"]["json_path"])
        if listener:
            sib = old_key.rsplit(".", 1)[1]
            jp = [listener if x == sib else x for x in jp]
            if "per_listener" in jp:
                k = jp.index("per_listener")
                old_obj = load(V.absp(of))
                need(old_obj[jp[0]]["subjects"][jp[k + 1]] == sib, f"{old_key}: sibling index check")
                jp[k + 1] = load(V.absp(nf))[jp[0]]["subjects"].index(listener)
        elif name and "per_listener" in jp:
            k = jp.index("per_listener")
            if k + 1 < len(jp) and isinstance(jp[k + 1], int):
                need(load(V.absp(of))[jp[0]]["subjects"][jp[k + 1]] == name, f"{old_key}: old index is not {name}")
                jp[k + 1] = load(V.absp(nf))[jp[0]]["subjects"].index(name)
        ent = dict(base, file=nf, json_path=jp, verified_by=vby_for_file(nf),
                   description=(e.get("description") or old_key) + " [N = 14 file]")
        xc = chk_r5_xc(nf, jp)
        if xc:
            ent["crosscheck"] = xc
        return ent, (None if listener else e["value"])
    need(not listener, f"{old_key}: listener template from a computation")
    c = e["computation"]
    ins = []
    for of, p, olds in regroup_inputs(c["inputs"]):
        need(of in FILEMAP, f"{old_key}: no N = 14 counterpart for {of}")
        nf = FILEMAP[of]
        got = enum(load(V.absp(of)), p)
        need(got == olds, f"{old_key}: the input pattern {p} does not reproduce the old inputs on {of}")
        new = enum(load(V.absp(nf)), p)
        need(new, f"{old_key}: the input pattern {p} matches nothing in {nf}")
        ins += [[nf, jp] for jp in new]
    ent = dict(base, op=c["op"], inputs=ins, verified_by=vby_for_file(ins[0][0]),
               description=(e.get("description") or old_key) + " [N = 14 file; inputs re-enumerated by the old pattern]")
    if c.get("param") is not None:
        ent["param"] = c["param"]
    return ent, e["value"]


def v3ref_r5_key(e):
    """R5 key of a printed v3ref.group_sensor.* key: the r5map name of its group_sensor path."""
    jp = e["source"]["json_path"]
    return "real.group_sensor." + ".".join(seg(x) for k in jp for x in str(k).split("/"))


def inverse(key):
    """Old key of an R5 key drawn without key_pre_r5 (MATLAB package numbers), checked by round trip."""
    head, _, rest = key.partition(".")
    stem, _, tail = rest.partition(".")
    if stem in TREE_GROUP:
        cand = f"num:results_remote/real/group/{stem}.json:{tail.replace('.', '/')}"
    elif stem == "fig":
        cand = "chk.fig." + tail
    elif stem == "dvc18":
        cand = "expC.dvc18." + tail
    elif stem == "expC":
        cand = "expC." + tail
    else:
        raise SystemExit(f"no inverse for {key}")
    need(r5_key(cand) == key, f"inverse of {key} does not round-trip")
    return cand


# --------------------------------------------------------------------------- unchanged printed real-data families
UNCHANGED = [
    (r"^num:results_remote/cohort_upstream/", "cohort facts upstream of the story analyses (C0 inventory, "
     "preprocessing settings, BEM / operator records): not changed by the E6/E7 MEG extraction"),
    (r"^num:results_remote/sim_qc/METHODS_FACTS_COHORT\.json:summary/(n_members|source_playbacks|n_meg_source)",
     "study cohort size (C0, 14 members) and MEG source cohort facts (N = 9, unchanged by lead decision (b))"),
    (r"^num:results_remote/sim_qc/", "simulation / methods facts (not real-data results of the MEG sensor cohort)"),
    (r"^num:results_remote/real/group/group_c8_wb\.json", "whole-brain source analysis, MEG source cohort (N = 9, "
     "unchanged by lead decision (b))"),
    (r"^num:results_remote/real/qc/c8_wb_seed_census\.json", "whole-brain source seed census (source cohort)"),
    (r"^num:results_remote/real/models/", "stimulus models and the analysis plan (no listener data)"),
    (r"^(num:)?expC\.appx", "frozen Exp C appendix values (not from the N = 14 tree)"),
    (r"^(num:)?meta\.display\.", "display settings of the figures (not data)"),
    (r"^(num:)?v3ref\.(figS9|fig2e|g3|hm|sim|sim_config|sensor|models|q2_pareto)", "v3 simulation / model reference "
     "values (not real-data results of the MEG sensor cohort)"),
]


NEW_ROW_PREFIX = ("tabD_r", "tabY_")   # derived table rows (Q3 supplementary Tables D and Y)
REAL_PREFIX = ("results_remote/real/", "results_remote/cohort_upstream/", "results_remote/sim_qc/METHODS_FACTS_COHORT",
               "manuscript/derived/", "manuscript/supp/derived/", "expC.", "chk.fig.", "v3ref.group_sensor.")
# a printed number whose ledger file or sources include a MEG-sensor-cohort file is real data as well
MEG_COHORT_FILES = ("real/group/", "real/C2C6", "real/C0_inventory", "c16/group_c16.json", "METHODS_FACTS_COHORT",
                    "cohort_md_facts", "chk_fig4c_midline", "chk_fig1d", "chk_maxwell", "r3_mat_values",
                    "fig1b_example", "dvc18_example_listener", "cohort_upstream")


def is_real(k, e):
    body = k[4:] if k.startswith("num:") else k
    if body.startswith(REAL_PREFIX):
        return True
    srcs = [e.get("file") or ""] + [(s.get("file") if isinstance(s, dict) else str(s)) or "" for s in
                                    (e.get("sources") or [])]
    return any(m in s for s in srcs for m in MEG_COHORT_FILES)


def unchanged_reason(k):
    for rx, why in UNCHANGED:
        if re.search(rx, k):
            return why
    return None


# --------------------------------------------------------------------------- main
def main():
    t0 = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    pin = load(PIN)
    need(md5(REG) == pin.get("md5"), f"registry {REG} differs from its pin")
    E = load(REG)["entries"]
    need(not any(k.startswith("real.") for k in E), "the pinned registry already holds real.* keys")
    # (1) printed keys
    printed = OrderedDict()   # old key -> {docs, pids, rendered, real}
    for lf in LEDGERS:
        doc = lf.name.replace("_ledger.json", "")
        for e in load(lf)["ledger"]:
            k = e.get("key")
            if not k:
                continue
            r = printed.setdefault(k, {"docs": [], "pids": [], "rendered": [], "real": False})
            r["real"] = r["real"] or is_real(k, e)
            if doc not in r["docs"]:
                r["docs"].append(doc)
            if e.get("pid") and e["pid"] not in r["pids"]:
                r["pids"].append(e["pid"])
            if e.get("rendered") not in r["rendered"]:
                r["rendered"].append(e.get("rendered"))
    # (2) drawn keys
    drawn = OrderedDict()     # R5 key -> {old, figures}
    for f in FIGFACTS:
        fig = f.name.split(".")[0]

        def visit(o):
            if isinstance(o, dict):
                k = o.get("key")
                if isinstance(k, str) and k.startswith("real."):
                    old = o.get("key_pre_r5") or inverse(k)
                    d = drawn.setdefault(k, {"old": old, "figures": []})
                    need(d["old"] == old, f"{k}: two old keys ({d['old']}, {old})")
                    if fig not in d["figures"]:
                        d["figures"].append(fig)
                for v in o.values():
                    visit(v)
            elif isinstance(o, list):
                for v in o:
                    visit(v)
        visit(load(f))
    # R5 key -> old key (or None for a new listener key)
    want = OrderedDict()
    for k in printed:
        nk = r5_key(k)
        kk = k[4:] if k.startswith("num:") else k
        if nk is None and kk.startswith("v3ref.group_sensor.") and kk in E:
            nk = v3ref_r5_key(E[kk])
        if nk:
            need(want.get(nk, k) == k, f"{nk}: two old keys ({want.get(nk)}, {k})")
            want[nk] = k
    for nk, d in drawn.items():
        old = d["old"]
        oldn = old[4:] if old.startswith("num:") else old
        if nk in want:
            a, b = want[nk], old
            need((a[4:] if a.startswith("num:") else a) == oldn, f"{nk}: ledger old key {a} != figure old key {b}")
            continue
        want[nk] = old
    # rows of the derived supplementary tables that exist only at N = 14 (Table D / Table Y rows): R5 keys too, so
    # that the tables can print the N = 14 row set
    for f, x in DERIVED.items():
        newv = load(D5 / Path(f).name)["values"]
        oldv3 = load(V.L3 / f)["values"]
        for K in newv:
            if K.startswith(NEW_ROW_PREFIX) and K not in oldv3:
                nk = f"real.{x}.{seg(K)}"
                if nk not in want:
                    want[nk] = f"num:{f}:values/{K}/value"
    entries, rows, errors, absent = [], OrderedDict(), [], OrderedDict()
    for nk, old in want.items():
        oldn = old[4:] if old.startswith("num:") else old
        try:
            if oldn.startswith(("results_remote/", "manuscript/")):
                ent, oldv, fam = from_v3(nk, old)
            elif oldn in E:
                ent, oldv = from_v4(nk, oldn, E)
                fam = oldn.split(".")[0] + "." + oldn.split(".")[1]
            elif re.search(r"\.E\d+$", oldn):
                pre, name = oldn.rsplit(".", 1)
                sibs = [k for k in E if k.startswith(pre + ".") and re.fullmatch(r"E\d+", k[len(pre) + 1:])]
                need(sibs, f"{nk}: no old key and no sibling listener key")
                ent, oldv = from_v4(nk, sibs[0], E, listener=name)
                ent["description"] = f"N = 14 value for listener {name} (a listener added by the extension); " \
                                     f"same path as {sibs[0]}"
                fam = "new listener"
                old = None
            else:
                raise SystemExit(f"{nk}: old key {old} not found")
        except Absent as ex:
            try:
                oldv = V.v3_resolve("num:" + oldn)["value"]
            except Exception:  # noqa: BLE001
                oldv = None
            src = printed.get(old) or {}
            absent[nk] = OrderedDict(old_key=old, new_key=None, status="no value at N = 14", old_value=oldv,
                                     detail=str(ex).split(" in /")[0], printed_in=src.get("docs", []),
                                     pids=src.get("pids", []), drawn_in=drawn.get(nk, {}).get("figures", []))
            continue
        except SystemExit as ex:
            errors.append(str(ex))
            continue
        # the value the build will read (alias or computation), for the map
        if "file" in ent:
            nv = V.get_list_path(load(V.absp(ent["file"])), ent["json_path"])
        else:
            nv = VN4.compute_value({"op": ent["op"], "inputs": [{"file": str(V.absp(f)), "json_path": jp}
                                                                    for f, jp in ent["inputs"]],
                                    **({"param": ent["param"]} if "param" in ent else {})})
        if ent["replaces"] is None and fam != "new listener":
            old, fam = None, fam + " (new at N = 14)"
        entries.append(ent)
        src = printed.get(old) or printed.get("num:" + (old or "")) or {}
        rows[nk] = OrderedDict(old_key=old, new_key=nk, status="replaced" if old else "new at N = 14",
                               old_value=oldv, new_value=nv,
                               value_changed=(oldv != nv) if old else None, family=fam,
                               printed_in=src.get("docs", []), pids=src.get("pids", []),
                               drawn_in=drawn.get(nk, {}).get("figures", []))
    need(not errors, "errors:\n  " + "\n  ".join(errors[:40]))
    # unchanged printed real-data keys, with reasons
    unchanged = OrderedDict()
    unreasoned = []
    replaced_old = {row["old_key"] for row in rows.values()} | {row["old_key"] for row in absent.values()}
    for k, r in printed.items():
        if k in replaced_old or not r["real"]:
            continue
        why = unchanged_reason(k)
        if why:
            unchanged[k] = OrderedDict(old_key=k, new_key=None, status="unchanged", reason=why,
                                       printed_in=r["docs"], pids=r["pids"])
        else:
            unreasoned.append(k)
    me = Path(__file__).resolve()
    prov = OrderedDict(script=rel(me), script_md5=md5(me), r5map=rel(HERE / "r5map.py"),
                       r5map_md5=md5(HERE / "r5map.py"), registry=rel(REG), registry_md5=md5(REG),
                       rederive_manifest=rel(MAN), rederive_manifest_md5=md5(MAN), chk_r5=rel(CHKR5),
                       chk_r5_md5=md5(CHKR5), ledgers={rel(p): md5(p) for p in LEDGERS},
                       figure_facts={rel(p): md5(p) for p in FIGFACTS}, start_utc=t0,
                       end_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    spec = OrderedDict(what="registry batch R5 entries (E6/E7 MEG extension; N = 14 MEG sensor cohort); built by "
                            "v4_numbers.layer_R5", n=len(entries), entries=entries, provenance=prov)
    OUT_SPEC.write_text(json.dumps(spec, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    n_chg = sum(1 for r in rows.values() if r["value_changed"])
    kmap = OrderedDict(
        what="old key -> R5 key for every printed real-data number of the rendered ledgers and every real-data number "
             "drawn in the N = 14 figures (registry batch R5); printed real-data keys that keep their old key are "
             "listed under 'unchanged' with the reason. Values are read from the files (old: the pinned registry or "
             "the v3 files; new: the R5 entry's files).",
        counts=OrderedDict(r5_keys=len(rows), printed_replaced=sum(1 for r in rows.values() if r["printed_in"]),
                           drawn=sum(1 for r in rows.values() if r["drawn_in"]),
                           new_at_n14=sum(1 for r in rows.values() if r["old_key"] is None),
                           value_changed=n_chg, no_value_at_n14=len(absent), unchanged_printed=len(unchanged),
                           printed_without_reason=len(unreasoned)),
        printed_without_reason=unreasoned, no_value_at_n14=list(absent.values()), replaced=list(rows.values()),
        unchanged=list(unchanged.values()),
        spec=rel(OUT_SPEC), spec_md5=md5(OUT_SPEC), provenance=prov)
    OUT_MAP.write_text(json.dumps(kmap, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(kmap["counts"]), "spec", md5(OUT_SPEC), "map", md5(OUT_MAP))


if __name__ == "__main__":
    main()
