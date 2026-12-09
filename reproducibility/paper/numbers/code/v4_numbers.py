"""v4_numbers.py -- the v4 number registry (EXEC-PIPE, 2026-12-08).

Two layers of keys, one token syntax (the v3 syntax, unchanged):

1. BASE layer = the v3 section registries, read-only, referenced in place (they are 0.06-0.37 GB each and are not
   copied). `base-index` streams each one once and writes a compact index (v4/local_integrity/v3_base_index.json.gz):
   per registry its path and md5 and, per result file (relative to v3/), the file md5, the kind (result /
   v2_exploratory) and the exact set of JSON paths it registered. A v3 token {{num:<file rel. to v3/>:<json/path>|fmt}}
   or {{cfg:<json/path>|fmt}} keeps working: the key must be in the index of the chosen registry (or, by default, of
   the newest registry that holds it: main > supp > methods > q3), is re-read from the current file with the v3
   resolver and the file md5 must equal the registry md5 -- exactly the v3 rule.

2. NAMED v4 layers, keys `<prefix>.<a>.<b>...` (prefix q1v4 = Exp D Q1 re-analysis, expB, expC, expA, expE; no ':' and
   no '|' in a name), used as {{num:q1v4.mcnemar.meg.preset.B|d}}. Every entry stores: value, value_type, source
   file + md5 + exact JSON path (a list: dict keys as strings, list indices as integers), or a computation (op,
   inputs with file + md5 + JSON path, formula), a format hint (text values: 's', or 'range' for a null block
   'nAAAA-nBBBB'), p-value metadata (p_value, p_test with n_signs and sidedness for exact sign-flip tests), kind
   (result / design / checker in the real registry; SMOKE / DRYRUN / TEST only in test registries), verified (a bool;
   false entries carry unverified_reason) and, for an alias, the generic key it repeats. File paths are stored
   relative to the folder holding v3/ and v4/ ('v4/...', 'v3/...'; v4common.rel / absp), so a copy of the tree
   resolves them. Two kinds of named keys:
     * generic keys: every numeric (and boolean) leaf of every registered file, named <layer>.<fileid>.<path>, path
       segments sanitised ([^A-Za-z0-9_-] -> '~'; a 2-list under a *ci*/*range* key -> lo/hi); a name collision fails;
     * alias keys: short semantic names for the facts the writers need (families listed in LAYER_SPECS below).
   Layers A and E are OFF by default (`--with-A`, `--with-E`); they read only the mirrored files under
   v4/results_remote/v4/ and refuse any SMOKE / DRYRUN / scratch path. Smoke and dry-run outputs are extracted only
   with `test-layer`, into v4/local_integrity/test_layers/, with every entry's kind = SMOKE / DRYRUN / TEST.

Render-time rule (resolve_named): the key must exist, kind exactly result / design / checker (the test kinds only
with allow_test_kinds), verified exactly true (unless allow_unverified, drafts only), and its files unchanged.

Commands (python3 -I -B v4_numbers.py [--root V4] ...; --root names the v4 tree, default the tree holding this file):
  base-index [--out PATH]
  build [--with-A] [--with-E] [--A-verified ...] [--out PATH]
  verify [--registry PATH]     every entry: kind / verified / unverified_reason, missing file, stale md5, value differs
  pin [--registry PATH]        verify, then record the registry md5 in local_integrity/registry_pin_v4.json; the
                               resolver, renderer, export and assembly accept only the pinned md5 (re-pin explicitly
                               after every rebuild)
  import-checker --src DIR --manifest FILE|none --label CHK-X [--expect-md5 NAME=MD5] [--report FILE] NAMES...
  test-layer {A,E} --src DIR --label {SMOKE,DRYRUN,TEST} --out PATH   (every entry verified = false)
  keys [--registry PATH] [--prefix P]  list keys (counts per layer)
Registry batch R3 (lead 2026-12-09): `build` also reads local_integrity/code/r3_spec_v4.json (data, when present) and
adds its entries with the same Builder methods (layer_R3); see layer_R3.
Registry batch R4 with R6-m1 (coordinator 2026-12-09): `build` then reads local_integrity/code/r4_spec_v4.json (layer_R4):
entries as in R3, each with a verified_by record, plus annotations that add a verified_by record to named existing
keys (R6-m1: the four expA.perhead.direction.*.heads lists). New ops clopper_pearson, file_run and label_lookup; the
existing ops are unchanged. expA_r3 / expA_r4 follow the expA rule (CHK-PIPE r6 R6-m1, r7 R7-M1); see derive_verified.
Exit codes: 0 ok; 1 failure (any error is fatal; nothing partial is written).
"""
import sys
sys.dont_write_bytecode = True

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import re  # noqa: E402
import time  # noqa: E402
from collections import OrderedDict  # noqa: E402
from pathlib import Path  # noqa: E402

# --root (the v4 tree to work on; default: the tree holding this file) is read only when this file runs as a script,
# before v4common is imported (v4common reads V4_ROOT once, at import). Importing this module never reads sys.argv and
# never changes os.environ (lead item 30: an importer's own --root must not leak into V4_ROOT).
if __name__ == "__main__" and "--root" in sys.argv[:-1]:
    import os  # noqa: E402
    _i = sys.argv.index("--root")
    os.environ["V4_ROOT"] = str(Path(sys.argv[_i + 1]).absolute())
    del sys.argv[_i:_i + 2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import v4common as V  # noqa: E402

M = V.MIRROR
REGISTRIES = OrderedDict([  # priority: newest first (union lookup takes the first registry holding the key)
    ("main", V.L3 / "manuscript" / "main" / "registry_main.json"),
    ("supp", V.L3 / "manuscript" / "supp" / "registry_supp.json"),
    ("methods", V.L3 / "manuscript" / "methods" / "registry_methods.json"),
    ("q3", V.L3 / "manuscript" / "q3" / "registry_q3.json"),
])
SKIP_KEYS = {"provenance", "appendix", "description", "definition", "definitions", "outputs", "code_md5",
             "inputs_md5", "md5", "file_md5", "nodes", "seeds", "seed", "v3_code_md5_read_only", "freeze",
             "md5_record", "q2mod_code_md5", "v3_code_md5", "input_md5", "cells"}
P_LEAF_RE = re.compile(r"^(?:p|p_fwer|p_holm|min_p|p_one_sided|p_two_sided|signflip_p_one_sided|signflip_p_two_sided|"
                       r"p_one_sided_[A-Za-z0-9_]+|p_two_sided_[A-Za-z0-9_]+|p_value)$")
PAIR_PARENT_RE = re.compile(r"(?:ci|range|interval)", re.I)
# '/chk_' marks checker scratch files (e.g. chk_a1_m7_smoke.json); CHK-SIM's mirrored result tables
# (results_remote/v4/sim/chk_sim/out/chk_res_*.json, md5-checked against the checker's MD5_results.txt) are exempt.
TEST_PATH_RE = re.compile(r"(?:/smoke/|/smoke_|/[Ss]moke[^/]*/|DRYRUN|/chk_(?!sim/out/chk_res_|res_)|/scratchpad/|"
                          r"/test_layers/|/TEST_|_TEST\b|_SMOKE\b)")
CHECKERS_LOCAL = M / "checkers_local"   # md5-checked local copies of checker files (import-checker)
CHECKER_SCRATCH_RE = re.compile(r"(?i)smoke|dryrun|/test_|_test\b|scratch")


def refused_path(p):
    """True for a smoke / dry-run / scratch path, which never feeds the real registry. A checker file copied with
    import-checker into checkers_local/<LABEL>/ is accepted although its name starts with 'chk_' (the checkers'
    naming), unless its name marks it as a smoke or test file."""
    p = V.absp(p)
    r = V.rel(p)  # judge the path as the registry stores it (relative to the tree), not where the tree sits:
    s = r if r.startswith("/") else "/" + r  # a copy of the tree under a scratch folder is not a scratch source
    if not TEST_PATH_RE.search(s):
        return False
    try:
        rel = Path(p).resolve().relative_to(CHECKERS_LOCAL.resolve())
    except ValueError:
        return True
    return bool(CHECKER_SCRATCH_RE.search("/" + str(rel))) or len(rel.parts) != 2


# =============================================================================================== base index
class BaseIndex:
    def __init__(self, path=V.BASE_INDEX):
        self.path = Path(path)
        self.data = V.load_json(self.path)
        self.md5 = V.md5(self.path)
        self._sets = {}

    def _set(self, h):
        if h not in self._sets:
            self._sets[h] = set(self.data["leafsets"][h])
        return self._sets[h]

    def lookup(self, full, registry=None):
        """Registry record of a v3 key ('num:<rel>:<jp>' or 'cfg:<jp>'), or None."""
        kind, _, rest = full.partition(":")
        names = [registry] if registry else list(self.data["priority"])
        for n in names:
            R = self.data["registries"][n]
            if kind == "num":
                rel, sep, jp = rest.rpartition(":")
                f = R["files"].get(rel) if sep else None
                if f and jp in self._set(f["leafset"]):
                    stale = jp in set(f.get("stale_jps") or ())  # value changed since the v3 registry: stays stale
                    return {"registry": n, "registry_md5": R["md5"],
                            "file_md5": f["md5_recorded"] if stale else f["md5"], "kind": f["kind"],
                            "rebased": bool(f.get("md5_recorded")) and not stale}
            elif kind == "cfg" and R.get("cfg"):
                if rest in self._set(R["cfg"]["leafset"]):
                    return {"registry": n, "registry_md5": R["md5"], "file_md5": R["cfg"]["md5"], "kind": "design"}
        return None


def build_base_index(out):
    prov = V.Prov(__file__)
    idx = {"description": "compact index of the v3 section registries (read-only, referenced in place): per registry "
                          "the path and md5 and, per file relative to v3/, the md5, kind and the exact set of "
                          "registered JSON paths (leafsets, deduplicated by md5 of the sorted list)",
           "root": str(V.L3), "priority": list(REGISTRIES), "registries": {}, "leafsets": {}}
    for name, path in REGISTRIES.items():
        t0 = time.time()
        rmd5 = V.md5(path)
        with open(path) as f:
            reg = json.load(f)
        if Path(reg["root"]).resolve() != V.L3.resolve():
            raise SystemExit(f"{name}: unexpected root {reg['root']}")
        per, cfg, n, unres = {}, None, 0, []
        for key, e in reg["entries"].items():
            kind, _, rest = key.partition(":")
            if kind == "num":
                rel, _, jp = rest.rpartition(":")
                if jp != e["json_path"] or str(Path(reg["root"]) / rel) != e["file"]:
                    # a JSON path that itself contains ':' -- v3_numbers.resolve splits such a key at the last
                    # ':' and can never resolve it, so it is not a usable v3 key; counted, not indexed
                    unres.append(key)
                    n += 1
                    continue
                d = per.setdefault(rel, {"md5": e["file_md5"], "kind": e["kind"], "jps": []})
                if d["md5"] != e["file_md5"] or d["kind"] != e["kind"]:
                    raise SystemExit(f"{name}: inconsistent md5/kind within {rel}")
                d["jps"].append(jp)
            elif kind == "cfg":
                cfg = cfg or {"file": e["file"], "md5": e["file_md5"], "jps": []}
                cfg["jps"].append(rest)
            else:
                raise SystemExit(f"{name}: unknown key kind {key}")
            n += 1
        if n != reg["n_entries"] or n != len(reg["entries"]):
            raise SystemExit(f"{name}: indexed {n} != n_entries {reg['n_entries']}")
        # A v3 registry may record an md5 that is no longer the file's (e.g. registry_main.json records
        # manuscript/derived/methods_derived.json as ea416eb5..., the file is now 4668d718... after values were
        # appended). Every key of that registry on the file is re-read (v3 resolver, current file): keys whose value
        # is identical are re-based to the current md5; keys whose value differs (or no longer resolves) keep the
        # recorded md5, so a render that uses them fails as stale (listed in stale_jps).
        rebased = {}
        for rel, d in per.items():
            fp = V.L3 / rel
            cur = V.md5(fp) if fp.exists() else None
            if cur is None or cur == d["md5"]:
                continue
            n_chk, diffs = 0, []
            for jp in d["jps"]:
                key = f"num:{rel}:{jp}"
                want = reg["entries"][key]["value"]
                try:
                    got = V.v3_resolve(key)["value"]  # the v4 path reading (lead item 31)
                except V.TokenError as ex:
                    got = f"<unresolvable: {ex}>"
                n_chk += 1
                if type(got) is not type(want) or got != want:
                    diffs.append({"key": key, "registry": want, "file_now": got})
            rec = {"md5_recorded": d["md5"], "md5_current": cur, "n_keys_checked": n_chk,
                   "n_keys_rebased": n_chk - len(diffs), "n_keys_stale": len(diffs), "differences": diffs}
            d["md5_recorded"] = d["md5"]
            d["md5"] = cur
            d["stale_jps"] = sorted(x["key"].rpartition(":")[2] for x in diffs)
            rebased[rel] = rec
            print(f"  {name}: {rel} md5 recorded {rec['md5_recorded'][:8]} current {cur[:8]}: {n_chk} keys re-read, "
                  f"{rec['n_keys_rebased']} equal (re-based), {len(diffs)} differ (stay stale)", flush=True)
        files = {}
        for rel, d in per.items():
            jps = sorted(d["jps"])
            h = V.md5_bytes("\n".join(jps).encode())
            idx["leafsets"].setdefault(h, jps)
            files[rel] = {"md5": d["md5"], "kind": d["kind"], "leafset": h, "n": len(jps),
                          "md5_recorded": d.get("md5_recorded"), "stale_jps": d.get("stale_jps", []),
                          "file_md5_registry_vs_files_table": reg["files"].get(str(Path(reg["root"]) / rel), {}).get("md5")
                          == d["md5"]}
        cfgd = None
        if cfg:
            jps = sorted(cfg["jps"])
            h = V.md5_bytes("\n".join(jps).encode())
            idx["leafsets"].setdefault(h, jps)
            cfgd = {"file": cfg["file"], "md5": cfg["md5"], "leafset": h, "n": len(jps)}
        idx["registries"][name] = {"path": str(path), "md5": rmd5, "root": reg["root"], "n_entries": reg["n_entries"],
                                   "n_unresolvable_keys_not_indexed": len(unres),
                                   "unresolvable_keys_examples": unres[:5],
                                   "n_files": len(files), "files": files, "cfg": cfgd, "md5_rebased": rebased,
                                   "result_roots": reg.get("result_roots"), "seconds": round(time.time() - t0, 1)}
        prov.add(path)
        del reg
        print(f"indexed {name}: {n} entries ({len(unres)} unresolvable, not indexed), {len(files)} files "
              f"({time.time() - t0:.0f} s)", flush=True)
    idx["provenance"] = prov.block(extra_code=[V.SEED_CODE / "v3_numbers.py"])
    V.dump_json(idx, out)
    return idx


# =============================================================================================== named layers
def flatten(obj, path=()):
    """(path list, value, parent dict) for every finite numeric or boolean leaf; SKIP_KEYS pruned."""
    out = []

    def rec(o, p, parent):
        if isinstance(o, dict):
            for k, v in o.items():
                if k in SKIP_KEYS:
                    continue
                rec(v, p + [k], o)
        elif isinstance(o, list):
            for i, v in enumerate(o):
                rec(v, p + [i], parent)
        elif isinstance(o, bool) or V.is_number(o):
            out.append((list(p), o, parent))
    rec(obj, list(path), None)
    return out


def key_segments(rel_path, full_obj_path_for_pairs):
    """Segments for the part of a path below a family root; lo/hi naming only for 2-element lists."""
    segs = []
    for i, k in enumerate(rel_path):
        if isinstance(k, int):
            parent = rel_path[i - 1] if i > 0 else (full_obj_path_for_pairs[-1] if full_obj_path_for_pairs else "")
            if isinstance(parent, str) and PAIR_PARENT_RE.search(parent) and k in (0, 1):
                segs.append("lo" if k == 0 else "hi")
            else:
                segs.append(str(k))
        else:
            segs.append(V.sanitize_segment(k))
    return segs


def fmt_hint(path, v):
    leaf = next((k for k in reversed(path) if isinstance(k, str)), "")
    name = "/".join(str(k) for k in path).lower()
    if isinstance(v, bool):
        return None
    if P_LEAF_RE.match(leaf):
        return "p2"
    if isinstance(v, int):
        return ",d" if abs(v) >= 10000 else "d"
    if re.search(r"fwer|rate|fraction|prop", leaf.lower()) and 0 <= v <= 1:
        return ".1%"
    if "mm" in name.split("/")[-1] or leaf.endswith("_mm") or "_mm" in name:
        return ".1f"
    if "db" in leaf.lower() or "_1dp" in leaf or "db" in name.split("/")[-2:][0]:
        return ".1f"
    if leaf.startswith("d_z") or "d_z" in name:
        return ".2f"
    if v == int(v) and abs(v) < 1e6:
        return ".0f"
    return ".4f" if abs(v) < 0.1 else ".2f" if abs(v) < 1000 else ",.0f"


def p_meta(obj, path):
    """(p_value, p_test) for a leaf: p_test = {n_signs, sided} when an ancestor dict holds 'n_signs'."""
    leaf = path[-1] if path and isinstance(path[-1], str) else ""
    if not P_LEAF_RE.match(leaf):
        return False, None
    anc, o = [], obj
    for k in path[:-1]:
        o = o[k]
        anc.append(o)
    for a in reversed(anc):
        if isinstance(a, dict) and "n_signs" in a:
            if "one_sided" in leaf:
                sided = "one"
            elif "two_sided" in leaf:
                sided = "two"
            else:
                sib = [k for k in a if isinstance(k, str) and P_LEAF_RE.match(k) and k != leaf]
                one = any("one_sided" in k for k in sib)
                two = any("two_sided" in k for k in sib)
                t = str(a.get("test", ""))
                sided = "one" if (one and not two) or ("one-sided" in t) else "two" if (two and not one) or (
                    "two-sided" in t) else None
            return True, {"n_signs": a["n_signs"], "sided": sided}
    return True, None


class Builder:
    def __init__(self, real=True):
        self.real = real
        self.entries = OrderedDict()
        self.files = OrderedDict()
        self.generic_prefix = {}
        self.errors = []
        self.layer_files = {}

    # ---- files
    def file(self, path, layer, role, kind, fileid=None):
        p = Path(path).resolve()
        if not p.exists():
            raise SystemExit(f"missing source file for layer {layer}: {p}")
        if self.real and refused_path(p):
            raise SystemExit(f"REFUSED in the real registry (smoke / dry-run / scratch path): {p}")
        if self.real and kind in V.TEST_KINDS:
            raise SystemExit(f"REFUSED kind {kind} in the real registry: {p}")
        if str(p) not in self.files:
            self.files[str(p)] = {"md5": V.md5(p), "size_bytes": p.stat().st_size, "layer": layer, "role": role,
                                  "kind": kind, "fileid": fileid}
            self.layer_files.setdefault(layer, []).append(str(p))
        return p, V.load_cached(p)

    def src(self, p, jp):
        return {"file": str(p), "md5": self.files[str(p)]["md5"], "json_path": list(jp)}

    # ---- entries
    def add(self, key, layer, kind, value, source=None, computation=None, hint=None, p_value=False, p_test=None,
            alias_of=None, description=None, crosscheck=None):
        if not V.V4_KEY_RE.match(key) or not key.startswith(layer.split("_")[0]):
            self.errors.append(f"bad key name {key!r} for layer {layer}")
            return
        if key in self.entries:
            old = self.entries[key]
            if old.get("source") == source and old.get("computation") == computation:
                return
            self.errors.append(f"key collision {key!r}: {old.get('source') or old.get('computation')} vs "
                               f"{source or computation}")
            return
        vt = "bool" if isinstance(value, bool) else "int" if isinstance(value, int) else "float" if isinstance(
            value, float) else "list" if isinstance(value, list) else "text"
        if vt == "list":  # lead ruling 2 (R3): a list of names renders with |list ('A, B and C')
            if not value or not all(isinstance(x, str) and x.strip() for x in value):
                self.errors.append(f"list key {key!r} must hold a non-empty list of names, got {value!r}")
                return
            hint = "list"
        elif not isinstance(value, (bool, int, float, str)):
            self.errors.append(f"key {key!r} holds a {type(value).__name__} value: not a registry value")
            return
        elif isinstance(value, float) and not math.isfinite(value):  # CHK-PIPE r3 R3-i3: no NaN or +-inf entry
            self.errors.append(f"key {key!r} holds {value!r}: not a finite number")
            return
        if vt == "text" and hint is None:  # text keys render with |s (verbatim) or |range ('A-B' -> 'A–B')
            hint = "range" if key.endswith(".block") and re.fullmatch(r"[A-Za-z0-9.]+-[A-Za-z0-9.]+", value) else "s"
        e = OrderedDict(layer=layer, kind=kind, value=value, value_type=vt)
        if source is not None:
            e["source"] = source
        if computation is not None:
            e["computation"] = computation
        e["fmt_hint"] = hint
        e["verified"] = True  # the build's verification policy sets the final value (apply_verification)
        e["p_value"] = bool(p_value)
        e["p_test"] = p_test
        if alias_of:
            e["alias_of"] = alias_of
        if description:
            e["description"] = description
        if crosscheck is not None:
            e["crosscheck"] = crosscheck
        self.entries[key] = e

    def generic(self, layer, kind, fileid, path, role="result"):
        p, obj = self.file(path, layer, role, kind, fileid)
        prefix = f"{layer.split('_')[0]}.{fileid}" if "." not in fileid else fileid
        self.generic_prefix[str(p)] = prefix
        for jp, v, _ in flatten(obj):
            key = prefix + "." + ".".join(key_segments(jp, []))
            pv, pt = p_meta(obj, jp)
            self.add(key, layer, kind, v, source=self.src(p, jp), hint=fmt_hint(jp, v), p_value=pv, p_test=pt)
        return p, obj

    def generic_key(self, p, jp):
        pre = self.generic_prefix.get(str(p))
        if not pre:
            return None
        k = pre + "." + ".".join(key_segments(list(jp), []))
        return k if k in self.entries else None

    def family(self, layer, kind, prefix, p, root, rename=None, only=None, description=None):
        """Alias keys prefix.<segments below root> for every leaf under root (rename: {relative dotted name: new})."""
        obj = V.load_cached(p)
        try:
            sub = V.get_list_path(obj, root)
        except (KeyError, IndexError, TypeError):
            self.errors.append(f"family {prefix}: path {root} not in {p}")
            return 0
        n = 0
        for rel, v, _ in flatten(sub):
            jp = list(root) + rel
            segs = key_segments(rel, list(root))
            dotted = ".".join(segs)
            if only and not any(re.match(o, dotted) for o in only):
                continue
            if rename:
                for a, b in rename.items():
                    if dotted == a or dotted.startswith(a + "."):
                        dotted = b + dotted[len(a):]
                        break
            key = prefix + ("." + dotted if dotted else "")
            pv, pt = p_meta(obj, jp)
            self.add(key, layer, kind, v, source=self.src(p, jp), hint=fmt_hint(jp, v), p_value=pv, p_test=pt,
                     alias_of=self.generic_key(p, jp), description=description)
            n += 1
        return n

    def alias(self, key, layer, kind, p, jp, hint=None, description=None):
        obj = V.load_cached(p)
        try:
            v = V.get_list_path(obj, jp)
        except (KeyError, IndexError, TypeError):
            self.errors.append(f"alias {key}: path {jp} not in {p}")
            return
        names = isinstance(v, list) and bool(v) and all(isinstance(x, str) for x in v)  # a '|list' key (R3)
        if not (isinstance(v, (bool, str)) or V.is_number(v) or names):
            self.errors.append(f"alias {key}: value at {jp} is not a scalar or a list of names")
            return
        pv, pt = p_meta(obj, list(jp)) if not isinstance(v, (str, list)) else (False, None)
        self.add(key, layer, kind, v, source=self.src(p, jp),
                 hint=hint if hint is not None else (fmt_hint(list(jp), v) if not isinstance(v, (str, list)) else None),
                 p_value=pv, p_test=pt, alias_of=self.generic_key(p, jp), description=description)

    def compute(self, key, layer, kind, op, inputs, hint=None, param=None, description=None, crosscheck=None):
        """inputs: list of (path, json_path). The value is recomputed from the files by OPS[op]."""
        ins = [self.src(Path(p).resolve(), jp) for p, jp in inputs]
        comp = {"op": op, "inputs": ins}
        if param is not None:
            comp["param"] = param
        comp["formula"] = OP_FORMULA[op]
        try:
            v = compute_value(comp)
        except Exception as ex:  # noqa: BLE001
            self.errors.append(f"compute {key}: {ex}")
            return
        self.add(key, layer, kind, v, computation=comp, hint=hint, description=description, crosscheck=crosscheck)


OP_FORMULA = {"len": "number of elements of the list at inputs[0]",
              "sub": "inputs[0] - inputs[1]",
              "min": "minimum over the inputs", "max": "maximum over the inputs",
              "sum": "sum over the inputs",
              "text_eq": "inputs[0] (a string) == param",
              "count_true": "number of inputs equal to param (or true when no param)",
              "dict_len": "number of keys of the dict at inputs[0]",
              "div": "inputs[0] / inputs[1]",
              "mul_int": "inputs[0] * inputs[1], which must be a whole number (e.g. p_FWER x n_signs = permutation count)",
              "count_p_below": "number of clusters, over the cluster lists in inputs, whose param.field < param.alpha",
              "min_field": "minimum of param.field over the cluster list at inputs[0]",
              "count_gt": "number of inputs greater than param",
              "n_inputs": "number of inputs (each must exist in its file)",
              "div_int": "inputs[0] / inputs[1], which must be a whole number (relative tolerance 1e-9)",
              "sum_ratio": "sum(inputs[:param.n_num]) / sum(inputs[param.n_num:])",
              "regex": "re.search(param.pattern, s) on s = the value at inputs[0] (param.on = 'value') or the last "
                       "json_path segment of inputs[0], i.e. its key name (param.on = 'key'); returns group param.group "
                       "as text (param.type = 'text') or int ('int'), or int(group 2) - int(group 1) + 1 ('range_len'), "
                       "or param.template.format(*groups) ('template')",
              "key_names": "the last json_path segments (key names) of the inputs, joined by param.sep",
              "file_block": "inputs[0] is a list of null file names matching param.pattern (one integer group) that "
                            "must be consecutive integers; returns param.part: 'text' = 'n<first>-n<last>' (zero-padded "
                            "to param.width), 'first', 'last' or 'n' (number of files)"}
# Registry batch R4 (coordinator 2026-12-09): new ops only; the formulas above are stored in existing entries and stay.
OP_FORMULA.update({
    "clopper_pearson": "exact (Clopper-Pearson) interval of k = sum(inputs[:param.n_num]) successes in n = "
                       "sum(inputs[param.n_num:]) trials (param.n_num default 1) at confidence param.conf (default "
                       "0.95); returns its param.bound ('lo' or 'hi'); bisection on the binomial tail "
                       "(v4_numbers.clopper_pearson)",
    "file_run": "inputs[0] is a list of null file names matching param.pattern (one integer group), strictly "
                "increasing; it is split into runs of consecutive numbers and run param.run (0-based) gives param.part: "
                "'text' = 'n<first>-n<last>' (zero-padded to param.width), 'first', 'last', 'n' or 'n_runs'",
    "label_lookup": "inputs[0] is an atlas label '<region>-<lh|rh>', inputs[1] a label table; returns the table's "
                    "words for it: table.format with the hemisphere word and the region name, or table.no_region.format "
                    "for a label that names no region (v4_numbers.label_lookup)"})


def _input_value(i):
    return V.get_list_path(V.load_cached(V.absp(i["file"])), i["json_path"])


def compute_value(comp):
    vals = [_input_value(i) for i in comp["inputs"]]
    op = comp["op"]
    if op == "len":
        if not isinstance(vals[0], list):
            raise ValueError("len of a non-list")
        return len(vals[0])
    if op == "dict_len":
        if not isinstance(vals[0], dict):
            raise ValueError("dict_len of a non-dict")
        return len(vals[0])
    if op == "sub":
        return vals[0] - vals[1]
    if op == "min":
        return min(vals)
    if op == "max":
        return max(vals)
    if op == "sum":
        return sum(vals)
    if op == "div":
        return vals[0] / vals[1]
    if op == "text_eq":
        return vals[0] == comp["param"]
    if op == "count_true":
        return sum(1 for x in vals if (x == comp["param"] if "param" in comp else x is True))
    if op == "mul_int":
        x = vals[0] * vals[1]
        if abs(x - round(x)) > 1e-9:
            raise ValueError(f"mul_int: {x} is not a whole number")
        return int(round(x))
    if op == "count_p_below":
        f, a = comp["param"]["field"], comp["param"]["alpha"]
        return sum(1 for lst in vals for c in lst if c[f] < a)
    if op == "min_field":
        return min(c[comp["param"]["field"]] for c in vals[0])
    if op == "count_gt":
        return sum(1 for x in vals if x > comp["param"])
    if op == "n_inputs":
        return len(vals)
    if op == "div_int":
        x = vals[0] / vals[1]
        if abs(x - round(x)) > 1e-9 * max(1.0, abs(x)):
            raise ValueError(f"div_int: {x} is not a whole number")
        return int(round(x))
    if op == "sum_ratio":
        k = comp["param"]["n_num"]
        return sum(vals[:k]) / sum(vals[k:])
    if op == "regex":
        prm = comp["param"]
        s_ = vals[0] if prm.get("on", "value") == "value" else comp["inputs"][0]["json_path"][-1]
        m = re.search(prm["pattern"], str(s_))
        if not m:
            raise ValueError(f"regex {prm['pattern']!r} does not match {s_!r}")
        t = prm.get("type", "text")
        if t == "range_len":
            return int(m.group(2)) - int(m.group(1)) + 1
        if t == "template":
            return prm["template"].format(*m.groups())
        g = m.group(prm.get("group", 1))
        return int(g) if t == "int" else g
    if op == "key_names":
        return comp["param"]["sep"].join(str(i["json_path"][-1]) for i in comp["inputs"])
    if op == "file_block":
        prm = comp["param"]
        if not isinstance(vals[0], list) or not vals[0]:
            raise ValueError("file_block of an empty or non-list value")
        nums = []
        for f in vals[0]:
            m = re.search(prm["pattern"], str(f))
            if not m:
                raise ValueError(f"file_block: {f!r} does not match {prm['pattern']!r}")
            nums.append(int(m.group(1)))
        if any(b_ != a_ + 1 for a_, b_ in zip(nums, nums[1:])):
            raise ValueError("file_block: file numbers are not consecutive")
        part, w = prm["part"], int(prm.get("width", 4))
        return {"text": f"n{nums[0]:0{w}d}-n{nums[-1]:0{w}d}", "first": nums[0], "last": nums[-1],
                "n": len(nums)}[part]
    if op == "clopper_pearson":
        prm = comp["param"]
        k_ = prm.get("n_num", 1)
        if not isinstance(k_, int) or isinstance(k_, bool) or not 0 < k_ < len(vals):
            raise ValueError(f"clopper_pearson: param.n_num {k_!r} must split the {len(vals)} inputs")
        if prm.get("bound") not in ("lo", "hi"):
            raise ValueError("clopper_pearson: param.bound must be 'lo' or 'hi'")
        lo, hi = clopper_pearson(sum(vals[:k_]), sum(vals[k_:]), prm.get("conf", 0.95))
        return lo if prm["bound"] == "lo" else hi
    if op == "file_run":
        prm = comp["param"]
        runs = _file_runs(vals[0], prm["pattern"])
        r = prm["run"]
        if not isinstance(r, int) or isinstance(r, bool) or not 0 <= r < len(runs):
            raise ValueError(f"file_run: run {r!r} not in 0..{len(runs) - 1}")
        nums, w = runs[r], int(prm.get("width", 4))
        return {"text": f"n{nums[0]:0{w}d}-n{nums[-1]:0{w}d}", "first": nums[0], "last": nums[-1],
                "n": len(nums), "n_runs": len(runs)}[prm["part"]]
    if op == "label_lookup":
        return label_lookup(vals[0], vals[1])
    raise ValueError(f"unknown op {op}")


def _binom_cdf(k, n, p):
    """P(X <= k) for X ~ Binomial(n, p), summed in log space (stdlib)."""
    if k < 0:
        return 0.0
    if k >= n or p <= 0.0:
        return 1.0
    if p >= 1.0:
        return 0.0
    lp, lq, ln_ = math.log(p), math.log1p(-p), math.lgamma(n + 1)
    terms = [ln_ - math.lgamma(i + 1) - math.lgamma(n - i + 1) + i * lp + (n - i) * lq for i in range(k + 1)]
    m = max(terms)
    return min(1.0, math.exp(m) * math.fsum(math.exp(x - m) for x in terms))


def clopper_pearson(k, n, conf=0.95):
    """Exact (Clopper-Pearson) two-sided interval for k successes in n trials at confidence conf: lo solves
    P(X >= k | lo) = (1 - conf) / 2 (0 when k = 0), hi solves P(X <= k | hi) = (1 - conf) / 2 (1 when k = n); both by
    bisection on the binomial tail (Registry batch R4; equal to the scipy beta-quantile form of the v3 / v4 result
    files within 1e-9, test_v4_numbers TestR4Ops)."""
    for x in (k, n):
        if not isinstance(x, int) or isinstance(x, bool):
            raise ValueError(f"clopper_pearson: counts must be integers, got {x!r}")
    if not (n > 0 and 0 <= k <= n) or not 0.0 < conf < 1.0:
        raise ValueError(f"clopper_pearson: need 0 <= k <= n, n > 0, 0 < conf < 1 (k={k}, n={n}, conf={conf})")
    a = (1.0 - conf) / 2.0

    def solve(f):  # f increasing in p on (0, 1); root of f(p) = 0
        lo_, hi_ = 0.0, 1.0
        for _ in range(200):
            mid = (lo_ + hi_) / 2.0
            if mid in (lo_, hi_):
                break
            if f(mid) < 0.0:
                lo_ = mid
            else:
                hi_ = mid
        return (lo_ + hi_) / 2.0
    lo = 0.0 if k == 0 else solve(lambda p: (1.0 - _binom_cdf(k - 1, n, p)) - a)
    hi = 1.0 if k == n else solve(lambda p: a - _binom_cdf(k, n, p))
    return lo, hi


def _file_runs(files, pattern):
    """Runs of consecutive file numbers (each file name matches pattern with one integer group; numbers strictly
    increasing)."""
    if not isinstance(files, list) or not files:
        raise ValueError("file_run of an empty or non-list value")
    nums = []
    for f in files:
        m = re.search(pattern, str(f))
        if not m:
            raise ValueError(f"file_run: {f!r} does not match {pattern!r}")
        nums.append(int(m.group(1)))
    if any(b_ <= a_ for a_, b_ in zip(nums, nums[1:])):
        raise ValueError("file_run: file numbers are not strictly increasing")
    runs = [[nums[0]]]
    for x in nums[1:]:
        if x == runs[-1][-1] + 1:
            runs[-1].append(x)
        else:
            runs.append([x])
    return runs


def label_lookup(label, table):
    """An atlas label ('superiortemporal-rh') in words, from a label table (derived_r4/dk_regions_en.json 'table'):
    table.label_pattern (groups region, hemisphere), table.hemisphere {lh, rh: word}, table.regions {region: name},
    table.format ('{hemi} {name}'), table.no_region {labels: [...], format} for a label that names no region."""
    if not isinstance(label, str) or not isinstance(table, dict):
        raise ValueError("label_lookup: inputs are (label text, table object)")
    m = re.fullmatch(table["label_pattern"], label)
    if not m:
        raise ValueError(f"label_lookup: {label!r} does not match {table['label_pattern']!r}")
    region, hemi = m.group(1), m.group(2)
    if hemi not in table["hemisphere"]:
        raise ValueError(f"label_lookup: hemisphere {hemi!r} not in the table")
    h = table["hemisphere"][hemi]
    if region in table["no_region"]["labels"]:
        return table["no_region"]["format"].format(hemi=h, label=label)
    if region not in table["regions"]:
        raise ValueError(f"label_lookup: region {region!r} not in the table")
    return table["format"].format(hemi=h, name=table["regions"][region], label=label)


# ------------------------------------------------------------------------------------------- layer: D (q1v4)
D_DIR = M / "sim" / "q1_v4"
D_FILES = OrderedDict([("D0", "results/D0_crosschecks.json"), ("D1", "results/D1_fourway.json"),
                       ("D2", "results/D2_criteria.json"), ("D3", "results/D3_crossover_cells.json"),
                       ("D4", "results/D4_tiers.json"), ("D5", "results/D5_paired_tests.json"),
                       ("D6", "results/D6_classic_F.json"), ("D7", "results/D7_ple_per_site.json"),
                       ("D8", "results/D8_q4_pooled.json"), ("D9", "results/D9_psf.json")])
V3_THRESH = {"meg": V.L3 / "results_remote" / "sim" / "thresholds_meg.json",
             "eeg": V.L3 / "results_remote" / "sim" / "thresholds_eeg.json"}
MCN_RENAME = {"B_M1_only": "B", "C_other_only": "C", "net_B_minus_C": "net", "conditional_odds_ratio_B_over_C": "OR",
              "odds_ratio_ci95_exact.lo": "OR_lo", "odds_ratio_ci95_exact.hi": "OR_hi",
              "prop_B_of_discordant": "prop_B", "prop_ci95_clopper_pearson.lo": "prop_B_lo",
              "prop_ci95_clopper_pearson.hi": "prop_B_hi", "table_2x2": "pairs"}


def layer_D(b):
    L, K = "q1v4", "result"
    for fid, rel in D_FILES.items():
        b.generic(L, K, fid, D_DIR / rel)
    pa, _ = b.generic(L, "design", "appx", D_DIR / "APPENDIX_DV-B15.json", role="appendix")
    p2 = (D_DIR / D_FILES["D2"]).resolve()
    b.family(L, K, "q1v4.crit", p2, ["table"],
             description="true detections per criterion (preset, clean, any, eu10, eu20, geo10; n) by modality x level x map")
    p1 = (D_DIR / D_FILES["D1"]).resolve()
    b.family(L, K, "q1v4.fourway", p1, ["table"], description="four-way outcomes (preset criterion)")
    p4 = (D_DIR / D_FILES["D4"]).resolve()
    d4 = V.load_cached(p4)
    for mod in d4["table"]:
        for tiering, tiers in d4["table"][mod].items():
            if not isinstance(tiers, dict):
                continue
            for tier, rec in tiers.items():
                if not isinstance(rec, dict):
                    continue
                pre = f"q1v4.tier.{mod}.{V.sanitize_segment(tiering)}.{V.sanitize_segment(tier)}"
                b.family(L, K, pre, p4, ["table", mod, tiering, tier],
                         rename={"snr_range_dB.lo": "snr_lo", "snr_range_dB.hi": "snr_hi",
                                 "snr_range_dB_1dp.lo": "snr_lo_1dp", "snr_range_dB_1dp.hi": "snr_hi_1dp",
                                 "F_preset_range.lo": "F_lo", "F_preset_range.hi": "F_hi"})
        for k in ("n_cells", "n_distinct_snr", "min_gap_between_sorted_snr_dB"):
            if k in d4["table"][mod]:
                b.alias(f"q1v4.tier.{mod}.{k}", L, K, p4, ["table", mod, k])
    p5 = (D_DIR / D_FILES["D5"]).resolve()
    d5 = V.load_cached(p5)
    for k in d5["primary"]:
        mod, crit, comp = k.split("|")
        b.family(L, K, f"q1v4.mcnemar.{mod}.{crit}", p5, ["primary", k], rename=MCN_RENAME,
                 description=f"primary stratified exact McNemar {comp} ({mod}, {crit}); Holm family of 4")
    b.compute("q1v4.mcnemar.n_tests", L, K, "len", [(p5, ["holm_family"])], hint="d",
              description="size of the Holm family of primary tests")
    for grp, recs in d5["descriptive"].items():
        mod, crit = grp.split("|")
        for k in recs:
            parts = k.split("|")
            pre = f"q1v4.pairs.{mod}.{crit}." + ".".join(V.sanitize_segment(x) for x in parts)
            b.family(L, K, pre, p5, ["descriptive", grp, k], rename=MCN_RENAME,
                     description="descriptive discordant pairs (uncorrected)")
    p6 = (D_DIR / D_FILES["D6"]).resolve()
    for mod in ("meg", "eeg"):
        b.family(L, K, f"q1v4.classicF.fwer.{mod}", p6, ["fwer", mod],
                 rename={"ci95_clopper_pearson.lo": "ci_lo", "ci95_clopper_pearson.hi": "ci_hi"},
                 only=[r"^(n_validation|n_exceed|fwer|ci95_clopper_pearson\.(lo|hi)|threshold_\w+)$"])
        b.family(L, K, f"q1v4.classicF.counts.{mod}", p6, ["counts", mod])
    # realised FWER of every source key (v3 threshold files; their '|' keys cannot be v3 tokens)
    for mod, p in V3_THRESH.items():
        p, t = b.file(p, L, "v3 threshold file (read-only)", K, fileid=f"v3thr_{mod}")
        for k in ("n_validation", "n_validation_round2", "n_calibration", "round"):
            if k in t:
                b.alias(f"q1v4.fwer.{mod}.{k}", L, K, p, [k])
        for k in t["fwer_validation"]:
            inv, meth, rad = k.split("|")
            pre = f"q1v4.fwer.{mod}.{V.sanitize_segment(inv)}.{V.sanitize_segment(meth)}.{rad}"
            b.family(L, K, pre, p, ["fwer_validation", k],
                     rename={"ci95_clopper_pearson.lo": "ci_lo", "ci95_clopper_pearson.hi": "ci_hi",
                             "gate_ci.lo": "gate_ci_lo", "gate_ci.hi": "gate_ci_hi"},
                     description=f"realised FWER on the validation nulls, key {k} ({mod})")
        b.compute(f"q1v4.fwer.{mod}.n_gate_keys", L, K, "len", [(p, ["gate_keys"])], hint="d")
    p3 = (D_DIR / D_FILES["D3"]).resolve()
    d3 = V.load_cached(p3)
    for mod, rows in d3["table"].items():
        for i, r in enumerate(rows):
            b.family(L, K, f"q1v4.cell.{V.sanitize_segment(r['cell'])}", p3, ["table", mod, i])
    p7 = (D_DIR / D_FILES["D7"]).resolve()
    b.family(L, K, "q1v4.ple", p7, ["table"])
    p8 = (D_DIR / D_FILES["D8"]).resolve()
    b.family(L, K, "q1v4.q4pooled", p8, ["table"])
    p9 = (D_DIR / D_FILES["D9"]).resolve()
    b.family(L, K, "q1v4.psf", p9, ["table", "psf"])
    b.family(L, K, "q1v4.preset_to_eu10", p9, ["table", "e2_preset_to_eu10"])


# ------------------------------------------------------------------------------------------- layer: B (expB)
Q2 = M / "sim" / "q2mod"


def layer_B(b):
    L, K = "expB", "result"
    pb, d = b.generic(L, K, "phys", Q2 / "results" / "expB_physics.json")
    pa, _ = b.generic(L, "design", "appx", Q2 / "APPENDIX_DV-B13_B14.json", role="appendix")
    pa1, a1 = b.generic(L, "design", "appx1", Q2 / "APPENDIX_DV-B13_B14_addendum1.json", role="appendix")
    for k in d["hemisphere_lh_fsaverage"]:
        if "|" in k:
            mod, metric = k.split("|")
            pre = f"expB.lh.{mod}.{V.sanitize_segment(metric)}"
        else:
            pre = f"expB.lh.{V.sanitize_segment(k)}"
        b.family(L, K, pre, pb, ["hemisphere_lh_fsaverage", k],
                 description="left hemisphere, fsaverage ico4, 4-head group map: median, p10, p90 over vertices")
    for site, rec in d["group_sites"].items():
        b.family(L, K, f"expB.site.{site}.psf", pb, ["group_sites", site, "psf_prediction_inversion_forward"],
                 description="site PSF (inversion forward): peak error (ple_eu_mm, ple_geo_mm) and half-max SD")
        b.family(L, K, f"expB.site.{site}.psfgen", pb, ["group_sites", site, "psf_prediction_generation_forward"],
                 description="site PSF (generation forward; EEG = gain-matched perturbed-skull generator)")
        for k, v in rec.items():
            if k.startswith("psf_prediction"):
                continue
            short = k.replace("patch_mean_", "").replace("patch_", "")
            b.family(L, K, f"expB.site.{site}.{V.sanitize_segment(short)}", pb, ["group_sites", site, k],
                     rename={"mean_over_heads": "mean"},
                     description=f"{k}: mean over the 4 heads (min, max)")
    for h, rec in d["heads"].items():
        b.family(L, K, f"expB.head.{h}", pb, ["heads", h])
    heads = list(d["heads"])
    for stat in ("min", "max"):
        b.compute(f"expB.gain_scale.{stat}", L, K, stat, [(pb, ["heads", h, "eeg_gain_match_scale"]) for h in heads],
                  hint=".3f", description="EEG generation gain-match scale over the 4 heads")
        b.compute(f"expB.gain_scale_db.{stat}", L, K, stat,
                  [(pb, ["heads", h, "eeg_gain_match_scale_db"]) for h in heads], hint=".1f")
    b.compute("expB.n_heads", L, K, "dict_len", [(pb, ["heads"])], hint="d")
    m8 = ["register_notes_DV-B13", "m8_gain_match_site_power"]
    b.family(L, "design", "expB.gm_power_change_db", pa1, m8 + ["mean_over_heads_db"],
             description="EEG patch generation power, gain-matched perturbed vs default conductivity, mean over heads (dB)")
    b.alias("expB.stg_pattern_gap_db", L, "design", pa1, m8 + ["STG_pattern_gap_db_median"])
    b.alias("expB.stg_gain_match_part_db", L, "design", pa1, m8 + ["STG_gain_match_part_db_median"])
    b.family(L, "design", "expB.eeg_noisefree_ple", pa1, ["register_notes_DV-B13", "m9_eeg_ifg_localisation", "values"])
    # Experiment A design values (frozen appendices; not A's results)
    LA = "expA_design"
    b.family(LA, "design", "expA.design.x2_snr_gain_db", pa1,
             ["supersedes", "predictions_A.P5.x2_snr_gain_measured_db"], only=[r"^(MEG|EEG)\."],
             description="x2 readout SNR gain computed from the generation model (addendum 1 supersedes the base appendix)")
    da = V.load_cached(pa)["design_A"]
    for k in ("Q_E2_nAm", "n_cells", "R_max", "R_min", "n_reps", "n_conditions", "patch_radius_mm"):
        if k in da:
            b.alias(f"expA.design.{k}", LA, "design", pa, ["design_A", k])
    b.family(LA, "design", "expA.design.amplitudes_nAm", pa, ["design_A", "amplitudes_nAm"])
    b.compute("expA.design.n_heads", LA, "design", "len", [(pa, ["design_A", "heads"])], hint="d")
    b.compute("expA.design.n_sites", LA, "design", "len", [(pa, ["design_A", "sites"])], hint="d")
    b.compute("expA.design.n_codes", LA, "design", "len", [(pa, ["design_A", "codes"])], hint="d")
    b.alias("expA.design.p3_companion_threshold_mm", LA, "design", pa1, ["m7_p3_peak_companion", "threshold_mm"])
    # scoring criteria radii (design constants for prose and legends; lead 2026-12-08)
    for crit, rec in (V.load_cached(pa).get("scoring_A", {}).get("criteria") or {}).items():
        for fld in ("true_le", "false_gt"):
            if fld in rec:
                b.alias(f"expA.design.criteria.{V.sanitize_segment(crit)}.{fld}_mm", LA, "design", pa,
                        ["scoring_A", "criteria", crit, fld], hint=".0f")


# ------------------------------------------------------------------------------------------- layer: C (expC)
QR = M / "real" / "q2mod"
C_SUBJECTS = ("E1", "E6", "E7", "E9", "E10", "E11", "E13", "E18")


def layer_C(b):
    L, K = "expC", "result"
    pg, g = b.generic(L, K, "grp", QR / "results" / "c16" / "group_c16.json")
    b.generic(L, "design", "appx", QR / "APPENDIX_DV-C16_C17.json", role="appendix")
    b.generic(L, "design", "appx1", QR / "APPENDIX_DV-C16_C17_addendum1.json", role="appendix")
    b.generic(L, K, "fps", QR / "results" / "c16" / "eeg_fps_channels.json")
    for s in C_SUBJECTS:
        b.generic(L, K, f"subj_{s}", QR / "results" / "c16" / f"{s}_c16.json")
    ren = {"t_ci95.lo": "t_lo", "t_ci95.hi": "t_hi", "d_z_ci95.lo": "dz_lo", "d_z_ci95.hi": "dz_hi",
           "boot_ci95.lo": "boot_ci95_secondary.lo", "boot_ci95.hi": "boot_ci95_secondary.hi",
           "signflip_p_one_sided": "p_signflip_descriptive", "signflip_p_two_sided": "p_signflip_descriptive"}
    # name traps (lead 2026-12-08): fusion (N = 6) and eeg_subsets (N = 8) both have an arm E_own; t_ci95 is the
    # primary interval, boot_ci95 is secondary; sign-flip p values are descriptive (estimation-only experiment)
    for grp, short in (("fusion", "fusion"), ("eeg_subsets", "eeg_subsets")):
        G = g[grp]
        b.compute(f"expC.{short}.N", L, K, "len", [(pg, [grp, "subjects"])], hint="d",
                  description=f"listeners in the {grp} analysis")
        for arm in G["arms"]:
            b.family(L, K, f"expC.{short}.{V.sanitize_segment(arm)}", pg, [grp, "arms", arm], rename=ren,
                     only=[r"^(?!per_listener)"])
            b.compute(f"expC.{short}.{V.sanitize_segment(arm)}.N", L, K, "len", [(pg, [grp, "arms", arm, "per_listener"])],
                      hint="d")
            for i, s in enumerate(G["subjects"]):
                b.alias(f"expC.{short}.{V.sanitize_segment(arm)}.listener.{s}", L, K, pg,
                        [grp, "arms", arm, "per_listener", i], hint=".4f")
        for dk in G["differences"]:
            a_, _, b_ = dk.partition("-")
            nm = f"{V.sanitize_segment(a_)}_minus_{V.sanitize_segment(b_)}"
            b.family(L, K, f"expC.{short}.{nm}", pg, [grp, "differences", dk], rename=ren,
                     only=[r"^(?!per_listener)"])
            b.compute(f"expC.{short}.{nm}.N", L, K, "len", [(pg, [grp, "differences", dk, "per_listener"])], hint="d")
            for i, s in enumerate(G["subjects"]):
                b.alias(f"expC.{short}.{nm}.listener.{s}", L, K, pg, [grp, "differences", dk, "per_listener", i],
                        hint=".4f")
    for s, q in g["qc"].items():
        if "joint_mask_meg_epochs_excluded" in q:
            b.alias(f"expC.listener.{s}.joint_excl_meg", L, K, pg, ["qc", s, "joint_mask_meg_epochs_excluded"], hint="d")
            b.alias(f"expC.listener.{s}.joint_excl_eeg", L, K, pg, ["qc", s, "joint_mask_eeg_epochs_excluded"], hint="d")
        if "masks" in q:
            b.family(L, K, f"expC.listener.{s}.masks", pg, ["qc", s, "masks"])
    fus = [s for s in g["qc"] if "joint_mask_meg_epochs_excluded" in g["qc"][s]]
    for kk, nm in (("joint_mask_meg_epochs_excluded", "joint_excl_meg"), ("joint_mask_eeg_epochs_excluded", "joint_excl_eeg")):
        for stat in ("sum", "min", "max"):
            b.compute(f"expC.listener.all.{nm}.{stat}", L, K, stat, [(pg, ["qc", s, kk]) for s in fus], hint="d")
    b.alias("expC.qc_all_v3_reproductions_bitwise", L, K, pg, ["qc_all_v3_reproductions_bitwise"])
    b.alias("expC.n_boot", L, K, pg, ["n_boot"], hint=",d")


# ------------------------------------------------------------------------------------------- layer: A (expA)
A_FILES = OrderedDict([("thr1", "thresholds_round1.json"), ("thr", "thresholds.json"), ("pred", "predictions.json"),
                       ("summ", "summary.json"), ("chance", "chance_rates.json"), ("a1", "addendum1_eval.json"),
                       ("qc_cache", "QC_cache_gates.json"), ("qc_ident", "QC_identity.json"),
                       ("unit_tests", "unit_tests.json"), ("timing", "smoke_eval_timing.json")])
A_REQUIRED_REAL = ("thr1", "thr", "pred", "summ", "chance", "a1")
# smoke_eval_timing.json is the remote smoke run's timing/QC record: mirrored for provenance, never read into the
# real registry (its values come from a smoke run; the frozen design values live in expA.design.*).
A_PROVENANCE_ONLY_REAL = ("timing",)


def layer_A(b, src_dir, kind="result", required=("thr", "pred")):
    L = "expA"
    src_dir = Path(src_dir)
    paths = {}
    for fid, fn in A_FILES.items():
        p = src_dir / fn
        if kind == "result" and fid in A_PROVENANCE_ONLY_REAL:
            continue
        if p.exists():
            paths[fid] = b.generic(L, kind, fid, p)[0]
        elif fid in required:
            raise SystemExit(f"layer A: required file missing: {p}")
    po = src_dir / "outcomes.provenance.json"
    if po.exists():  # only the record count; the rest of the file is provenance (code md5, inputs)
        po = b.file(po, L, "outcome provenance (record count only)", kind, "oprov")[0]
        b.alias("expA.n_records", L, kind, po, ["n_records"], hint=",d",
                description="number of outcome records written by evaluate_q2.py (outcomes.jsonl.gz)")
    pp = paths["pred"]
    pr = V.load_cached(pp)
    for k in ("R_complete_rounds", "R_min", "n_realisations_per_key", "n_cells"):
        if k in pr:
            b.alias(f"expA.{k}", L, kind, pp, [k])
    b.compute("expA.n_fwer_not_controlled", L, kind, "len", [(pp, ["fwer_not_controlled"])], hint="d")
    ren = {"joint_minus_eeg.ci95.lo": "joint_minus_eeg.lo", "joint_minus_eeg.ci95.hi": "joint_minus_eeg.hi"}
    for P, rec in pr["predictions"].items():
        b.family(L, kind, f"expA.pred.{P}", pp, ["predictions", P], rename=ren)
        b.alias(f"expA.pred.{P}.verdict", L, kind, pp, ["predictions", P, "verdict"])
        b.compute(f"expA.pred.{P}.supported", L, kind, "text_eq", [(pp, ["predictions", P, "verdict"])],
                  param="Supported", description="verdict == 'Supported'")
    b.compute("expA.pred.n_supported", L, kind, "count_true",
              [(pp, ["predictions", P, "verdict"]) for P in pr["predictions"]], param="Supported", hint="d",
              description="number of predictions with verdict 'Supported'")
    if "eeg_default" in pr:
        b.family(L, kind, "expA.eegdefault", pp, ["eeg_default"])
        for t in ("choice", "decided_by"):
            if t in pr["eeg_default"]:
                b.alias(f"expA.eegdefault.{t}", L, kind, pp, ["eeg_default", t])
    if "per_head_descriptive" in pr:
        for h, rec in pr["per_head_descriptive"].items():
            b.family(L, kind, f"expA.perhead.{h}", pp, ["per_head_descriptive", h])
            for P, r in rec.items():
                for dk in ("direction", "direction_vs_MEG"):
                    if isinstance(r, dict) and dk in r:
                        b.alias(f"expA.perhead.{h}.{P}.{dk}", L, kind, pp, ["per_head_descriptive", h, P, dk])
    pt = paths["thr"]
    t = V.load_cached(pt)
    for k in ("round", "n_calibration", "n_validation", "n_validation_round2"):
        if k in t:
            b.alias(f"expA.thr.{k}", L, kind, pt, [k])
    if "gate_pass" in t:
        b.alias("expA.gate.pass", L, kind, pt, ["gate_pass"])
    for k in ("gate_failed", "fwer_not_controlled", "gate_keys"):
        if k in t:
            b.compute(f"expA.gate.n_{k}", L, kind, "len", [(pt, [k])], hint="d")
    ren2 = {"ci95_clopper_pearson.lo": "ci_lo", "ci95_clopper_pearson.hi": "ci_hi", "gate_ci.lo": "gate_ci_lo",
            "gate_ci.hi": "gate_ci_hi"}
    for grp, nm in (("fwer_validation", "fwer"), ("fwer_validation_sensor", "fwer_sensor")):
        for k in t.get(grp, {}):
            segs = ".".join(V.sanitize_segment(x) for x in k.split("|"))
            b.family(L, kind, f"expA.{nm}.{segs}", pt, [grp, k], rename=ren2)
    if "summ" in paths:
        ps = paths["summ"]
        s = V.load_cached(ps)
        for k, rec in s.get("source", {}).items():
            segs = ".".join(V.sanitize_segment(x) for x in k.split("|"))
            for sub, r in rec.items():
                if sub == "per_cell":
                    for cell in r:
                        b.family(L, kind, f"expA.rate.{segs}.{V.sanitize_segment(cell)}", ps,
                                 ["source", k, "per_cell", cell])
                else:
                    b.family(L, kind, f"expA.rate.{segs}.{V.sanitize_segment(sub)}", ps, ["source", k, sub])
        for k, rec in s.get("sensor", {}).items():
            segs = ".".join(V.sanitize_segment(x) for x in k.split("|"))
            b.family(L, kind, f"expA.sensor.{segs}", ps, ["sensor", k])
    if "chance" in paths:
        pc = paths["chance"]
        c = V.load_cached(pc)
        for k in c.get("rates", {}):
            segs = ".".join(V.sanitize_segment(x) for x in k.split("|"))
            b.family(L, kind, f"expA.chance.{segs}", pc, ["rates", k], rename=None)
    if "a1" in paths:
        p1 = paths["a1"]
        a1 = V.load_cached(p1)
        if "m1_eeg_default" in a1:
            b.family(L, kind, "expA.eegdefault.a1", p1, ["m1_eeg_default"])
            for tk in ("choice", "decided_by", "default_named", "frozen_rule_output"):
                v = a1["m1_eeg_default"].get(tk)
                if isinstance(v, str):
                    b.alias(f"expA.eegdefault.a1.{tk}", L, kind, p1, ["m1_eeg_default", tk])
            for var, r in (a1["m1_eeg_default"].get("gate") or {}).items():
                if isinstance(r, dict) and "eligible" in r:
                    b.alias(f"expA.eegdefault.eligible.{V.sanitize_segment(var)}", L, kind, p1,
                            ["m1_eeg_default", "gate", var, "eligible"])
        if "m7_p3_peak_companion" in a1:
            b.family(L, kind, "expA.p3comp", p1, ["m7_p3_peak_companion"])
    return paths


def layer_E_extra(b, pg, g, src_dir, kind, chk_dir):
    """MINOR-R1 (CHK-REAL, lead 2026-12-08): n_sig for the spatiotemporal tests from the cluster p values, family
    totals, the significant spatiotemporal clusters, the M1 A1 window facts and the E design constants. Values come
    from group_e17.json (+ the first listener file for n_centres and the window grid); CHK-REAL's
    chkR2_e17_clusters.json / chkR2b_e17_clusters_all_st.json (local copies, md5 = the checker's MANIFEST.md5)
    cross-check every value they hold; peak |t| and the null 95th percentile exist only in the checker's file."""
    L = "expE"
    tests = [k for k in g if isinstance(g[k], dict) and "clusters" in g[k] and _e_key_parts(k)]
    chk = {}
    if chk_dir is not None:
        for fid, fn in (("chkR2", "chkR2_e17_clusters.json"), ("chkR2b", "chkR2b_e17_clusters_all_st.json")):
            fp = Path(chk_dir) / fn
            if fp.exists():
                chk[fid] = b.file(fp, L, "cross-check (CHK-REAL independent recomputation)", kind, fid)

    def xc(fid, jp, tol=None):
        if fid not in chk:
            return None
        p = chk[fid][0]
        d = {"file": str(p), "md5": b.files[str(p)]["md5"], "json_path": list(jp),
             "role": "CHK-REAL independent recomputation"}
        if tol:
            d["rel_tol"] = tol
        return d

    def check(key, fid, jp, tol=None):
        e = b.entries.get(key)
        if e is None or fid not in chk:
            return
        w = V.get_list_path(chk[fid][1], jp)
        v = e["value"]
        same = abs(w - v) <= tol * max(abs(w), abs(v)) if tol else w == v
        if not same:
            b.errors.append(f"{key}: group_e17.json gives {v!r}, CHK-REAL {chk[fid][0].name} gives {w!r}")
        else:
            e["crosscheck"] = xc(fid, jp, tol)
    subj = sorted(Path(src_dir).glob("E*_e17.json"))
    if not subj:
        b.errors.append("layer E: no listener file for n_centres / windows")
        return
    ps = b.file(subj[0], L, "result", kind)[0]
    win_in = (ps, ["meta", "windows"])
    st, wd = [k for k in tests if k.endswith("/spatiotemporal")], [k for k in tests if "/window" in k]
    for k in st:
        pre = "expE.c4." + ".".join(V.sanitize_segment(x) for x in _e_key_parts(k))
        b.compute(pre + ".n_sig", L, kind, "count_p_below", [(pg, [k, "clusters"])], hint="d",
                  param={"field": "p_fwer", "alpha": 0.05}, description="clusters with p_FWER < 0.05 (computed: "
                  "group_e17.json stores n_significant_clusters only for the window tests)")
        check(pre + ".n_sig", "chkR2b", ["tests", k, "n_significant"])
        sig = [i for i, c in enumerate(g[k]["clusters"]) if c["p_fwer"] < 0.05]
        for j, i in enumerate(sig):
            q = f"{pre}.sig{j}"
            cl = [k, "clusters", i]
            b.alias(q + ".p_fwer", L, kind, pg, cl + ["p_fwer"], hint=".4f")
            b.compute(q + ".k_perm", L, kind, "mul_int", [(pg, cl + ["p_fwer"]), (pg, [k, "n_signs"])], hint="d",
                      description="sign patterns at least as extreme = p_FWER x n_signs")
            b.alias(q + ".n_perm", L, kind, pg, [k, "n_signs"], hint="d")
            b.alias(q + ".n_vertex_windows", L, kind, pg, cl + ["n_nodes"], hint=",d")
            b.alias(q + ".mass", L, kind, pg, cl + ["mass"], hint=".1f")
            b.alias(q + ".sign", L, kind, pg, cl + ["sign"])
            # the checker lists its clusters by mass ('top'); match the same cluster by its node count and p
            top = chk["chkR2b"][1]["tests"][k]["top"] if "chkR2b" in chk else []
            m = [t for t in top if t["n_nodes"] == g[k]["clusters"][i]["n_nodes"] and t["p_fwer"] == g[k]["clusters"][i]["p_fwer"]]
            if "chkR2b" in chk and len(m) != 1:
                b.errors.append(f"{q}: cluster not found exactly once in chkR2b top list")
                continue
            if m:
                ti = top.index(m[0])
                tj = ["tests", k, "top", ti]
                check(q + ".p_fwer", "chkR2b", tj + ["p_fwer"])
                check(q + ".n_vertex_windows", "chkR2b", tj + ["n_nodes"])
                check(q + ".mass", "chkR2b", tj + ["mass"], tol=1e-9)
                check(q + ".n_perm", "chkR2b", ["n_signs"])
                # group_e17.json keeps only the first 50 node indices of a cluster, so its distinct vertices and its
                # time span exist only in CHK-REAL's recomputation from e17_maps.npz: registered from that file
                pc = chk["chkR2b"][0]
                for nm, jp, h in (("n_vertices", tj + ["n_vertices_unique"], "d"),
                                  ("t_first_window_start_ms", tj + ["windows_ms", 0], "d"),
                                  ("t_last_window_start_ms", tj + ["windows_ms", 1], "d")):
                    b.add(f"{q}.{nm}", L, kind, V.get_list_path(chk["chkR2b"][1], jp), source=b.src(pc, jp), hint=h,
                          description="from CHK-REAL's recomputation only (group_e17.json stores 50 node indices per "
                                      "cluster); time = start of the first / last 50-ms window of the cluster")
    for k in wd:
        pre = "expE.c4." + ".".join(V.sanitize_segment(x) for x in _e_key_parts(k))
        check(pre + ".n_sig", "chkR2", ["tests", k, "n_significant"])
        if g[k]["clusters"]:   # a test without any supra-threshold cluster has no smallest p
            b.compute(pre + ".min_p", L, kind, "min_field", [(pg, [k, "clusters"])], param={"field": "p_fwer"},
                      hint=".4f")
            check(pre + ".min_p", "chkR2", ["tests", k, "min_p"])
    # family totals
    prim = sorted({g[k]["role"] for k in tests if g[k]["role"].startswith("primary")})
    if len(prim) != 1:
        b.errors.append(f"layer E: expected one primary role string, found {prim}")
        return
    for fam, ks in (("window", wd), ("spatiotemporal", st)):
        b.compute(f"expE.{fam}.n_tests", L, kind, "count_true", [(pg, [k, "kind"]) for k in ks], param="exhaustive",
                  hint="d", description=f"{fam} tests (each its own family; exhaustive sign flips)")
        b.compute(f"expE.{fam}.n_primary_tests", L, kind, "count_true", [(pg, [k, "role"]) for k in ks],
                  param=prim[0], hint="d")
        b.compute(f"expE.{fam}.n_sig_total", L, kind, "count_p_below", [(pg, [k, "clusters"]) for k in ks], hint="d",
                  param={"field": "p_fwer", "alpha": 0.05})
        pk = [k for k in ks if g[k]["role"] == prim[0]]
        if pk:
            b.compute(f"expE.{fam}.n_sig_primary", L, kind, "count_p_below", [(pg, [k, "clusters"]) for k in pk],
                      hint="d", param={"field": "p_fwer", "alpha": 0.05})
    # M1 A1 window: the smallest-p cluster
    kA = next((k for k in wd if k.startswith("M1/A1/")), None)
    if kA:
        cl = g[kA]["clusters"]
        i = min(range(len(cl)), key=lambda j: cl[j]["p_fwer"])
        b.alias("expE.c4.M1.A1.window.min_p_cluster.mass", L, kind, pg, [kA, "clusters", i, "mass"], hint=".0f")
        b.alias("expE.c4.M1.A1.window.min_p_cluster.n_vertices", L, kind, pg, [kA, "clusters", i, "n_nodes"], hint="d")
        if "chkR2" in chk:
            check("expE.c4.M1.A1.window.min_p_cluster.mass", "chkR2", ["tests", kA, "top", 0, "mass"], tol=1e-9)
            for key, jp, h in (("expE.c4.M1.A1.window.max_abs_t", ["tests", kA, "max_abs_t"], ".2f"),
                               ("expE.c4.M1.A1.window.null_max_mass_q95", ["tests", kA, "null_max_mass_quantiles", "0.95"],
                                ".0f")):
                pc = chk["chkR2"][0]
                b.add(key, L, kind, V.get_list_path(chk["chkR2"][1], jp), source=b.src(pc, jp), hint=h,
                      description="from CHK-REAL's recomputation only: group_e17.json does not store this value")
    # design constants (kind design)
    k0 = tests[0]
    dk = "design" if kind == "result" else kind   # test layers keep their test kind
    b.alias("expE.design.n_signs", L, dk, pg, [k0, "n_signs"], hint="d")
    b.alias("expE.design.t_threshold", L, dk, pg, [k0, "threshold_t"], hint=".3f")
    b.alias("expE.design.n_listeners", L, dk, pg, [k0, "n"], hint="d")
    b.compute("expE.design.n_windows", L, dk, "len", [win_in], hint="d")
    b.alias("expE.design.c4_window_start_ms", L, dk, pg, ["c4_window_ms", 0], hint="d")
    b.alias("expE.design.c4_window_end_ms", L, dk, pg, ["c4_window_ms", 1], hint="d")
    b.alias("expE.design.n_centres", L, dk, ps, ["meta", "n_centres"], hint=",d")
    if "chkR2" in chk:
        check("expE.design.n_signs", "chkR2", ["n_signs"])
        check("expE.design.t_threshold", "chkR2", ["threshold_t"], tol=1e-12)
        check("expE.design.n_centres", "chkR2", ["adjacency", "n_vertices"])


# ------------------------------------------------------------------------------------- layer: A, Fig 3 tables
def layer_A_fig3(b, summary_path, chk_dir, kind="result"):
    """expA.fig3.*: the Fig 3 b/c tables keyed to summary.json (value source) with CHK-SIM's independent tables
    (chk_res_fig3b.json, chk_res_fig3c.json) as the cross-check of every value; a difference stops the build.
      expA.fig3.b.<METHOD>.<READOUT>.<cell>.{n, n_detected, rate}   eu10 detections per cell (rate = n_detected / n)
      expA.fig3.c.<group>.<READOUT>.<METHOD>.<cell|pooled>.<outcome>  eu10 four-way outcomes (pooled = sum over the
                                                                     group's cells, the cells listed by the checker)
      expA.fig3.clean.<READOUT>.M1, expA.fig3.clean.n                  clean eu10 detections over all 36 cells
    """
    L = "expA"
    ps = Path(summary_path).resolve()
    s = V.load_cached(ps)
    chk = {}
    for fid, fn in (("chk3b", "chk_res_fig3b.json"), ("chk3c", "chk_res_fig3c.json")):
        chk[fid] = b.file(Path(chk_dir) / fn, L, "cross-check (CHK-SIM independent recomputation)", kind, fid)

    def xc(fid, jp):
        p = chk[fid][0]
        return {"file": str(p), "md5": b.files[str(p)]["md5"], "json_path": list(jp),
                "role": "CHK-SIM independent recomputation"}

    def put(key, jp_sum, fid, jp_chk, hint="d", op=None, inputs=None, description=None):
        if op:
            b.compute(key, L, kind, op, inputs, hint=hint, crosscheck=xc(fid, jp_chk), description=description)
        else:
            v = V.get_list_path(s, jp_sum)
            b.add(key, L, kind, v, source=b.src(ps, jp_sum), hint=hint, alias_of=b.generic_key(ps, jp_sum),
                  crosscheck=xc(fid, jp_chk), description=description)
        e = b.entries.get(key)
        if e is not None:
            w = V.get_list_path(chk[fid][1], jp_chk)
            if w != e["value"]:
                b.errors.append(f"{key}: summary.json gives {e['value']!r}, CHK-SIM {chk[fid][0].name} gives {w!r}")
    tb = chk["chk3b"][1]
    for M, cells in tb["table"].items():
        for cell, rr in cells.items():
            for R in rr:
                base = ["source", f"{R}|{M}", "per_cell", cell]
                pre = f"expA.fig3.b.{V.sanitize_segment(M)}.{V.sanitize_segment(R)}.{V.sanitize_segment(cell)}"
                put(pre + ".n", base + ["n"], "chk3b", ["table", M, cell, R, "n"])
                put(pre + ".n_detected", base + ["eu10", "n_detected"], "chk3b", ["table", M, cell, R, "n_detected"])
                put(pre + ".rate", None, "chk3b", ["table", M, cell, R, "rate"], hint=".2f", op="div",
                    inputs=[(ps, base + ["eu10", "n_detected"]), (ps, base + ["n"])])
    tc = chk["chk3c"][1]
    for g, keys in tc["groups"].items():
        for rk, rec in keys.items():
            R, M = rk.split("|")
            pre = f"expA.fig3.c.{V.sanitize_segment(g)}.{V.sanitize_segment(R)}.{V.sanitize_segment(M)}"
            cells = list(rec["per_cell"])
            for cell, outc in rec["per_cell"].items():
                for o in outc:
                    put(f"{pre}.{V.sanitize_segment(cell)}.{o}", ["source", rk, "per_cell", cell, "eu10", "outcomes", o],
                        "chk3c", ["groups", g, rk, "per_cell", cell, o])
            for o in rec["pooled"]:
                put(f"{pre}.pooled.{o}", None, "chk3c", ["groups", g, rk, "pooled", o], op="sum",
                    inputs=[(ps, ["source", rk, "per_cell", c, "eu10", "outcomes", o]) for c in cells],
                    description=f"sum over the {len(cells)} cells of group {g}")
            for site, outc in (rec.get("by_site") or {}).items():
                sc = [c for c in cells if s["source"][rk]["per_cell"][c].get("site") == site]
                for o in outc:
                    put(f"{pre}.site.{V.sanitize_segment(site)}.{o}", None, "chk3c", ["groups", g, rk, "by_site", site, o],
                        op="sum", inputs=[(ps, ["source", rk, "per_cell", c, "eu10", "outcomes", o]) for c in sc])
    allg = [g for g, keys in tc["groups"].items() if len(next(iter(keys.values()))["per_cell"]) == len(tb["cells"])]
    if len(allg) != 1:
        b.errors.append(f"fig3: expected one all-cell group in chk_res_fig3c.json, found {allg}")
        return
    for rk in tc["groups"][allg[0]]:
        R, M = rk.split("|")
        put(f"expA.fig3.clean.{V.sanitize_segment(R)}.{V.sanitize_segment(M)}",
            ["source", rk, "pooled_detections", "all", "clean_eu10"], "chk3c", ["groups", allg[0], rk, "pooled", "only_true"],
            description="clean eu10 detections (only true clusters) over all cells")
    rk0 = next(iter(tc["groups"][allg[0]]))
    b.add("expA.fig3.clean.n", L, kind, s["source"][rk0]["pooled_detections"]["all"]["n"],
          source=b.src(ps, ["source", rk0, "pooled_detections", "all", "n"]), hint=",d",
          description="realisations over all cells (denominator of expA.fig3.clean.*)")


# ------------------------------------------------------------------------------------------- layer: W0 requests
CHK_SIM_DIR = CHECKERS_LOCAL / "CHK-SIM"
CHK_FIG_DIR = CHECKERS_LOCAL / "CHK-FIG"
V3_SIM = V.L3 / "results_remote" / "sim"
V3_G3 = V.L3 / "results_remote" / "sim_qc" / "REPORT_SIM_G3.json"
CHK_HEAD_ORDER = ("per_head lists of chk_res_compare.json follow HEADS = [E1, E9, E10, E18] of the checker's builder "
                  "build_check_sim_results_md.py (its md5 = chk_res_compare.json builder_md5); the build confirms the "
                  "order against expB_physics.json (ratio_db_incoherent per head = patch_gen_sens_ratio_EEGpertGM_MEG_db)")
XC_ROLE_SIM = "CHK-SIM independent recomputation (chk_res_compare.json)"
XC_ROLE_FIG = "CHK-FIG independent recomputation (chk_fig2e.json)"
XC_ROLE_G3 = "v3 checker S-SIM G3 recomputation (REPORT_SIM_G3.json)"
XC_ROLE_PIPE = ("v4 checker CHK-PIPE independent confirmation of the EEG validation block from thresholds_eeg.json "
                "validation_files (eeg_block_confirm.json, fix round 2026-12-08)")
VAL_BLOCK_TEXT = r"validation (n\d{4}-n\d{4})"
VAL_BLOCK_INT = r"validation n(\d{4})-n(\d{4})"


def layer_W0(b, with_A=True, with_E=True):
    """Registry requests of the W0 panel (lead 2026-12-08, rounds 1 and 2). Every value is read from a file or derived
    from file values by a recorded computation; values recomputable from v4 result files come from those files and
    carry a cross-check against the checker.
      chk.sim.physics.<site>.*      CHK-SIM coherence gains and SNR gaps (kind checker; checker-only values)
      chk.sim.p3.<site>.*           CHK-SIM P3 mechanism per site (kind checker); for 'all' the group values are the
                                    existing expA.pred.P3.{n_pairs, median_diff, median_x (EEG), median_y (MEG)} keys,
                                    now cross-checked against the checker
      expB.head.*.psf_prediction_generation_forward.*, expB.site.*.psfgen.*   cross-checked against CHK-SIM
      expB.psfgen_heads.<sites>.<MOD>.*   per-head PSF peak on / off the patch counts (STG_IFG = the '7 of 8')
      chk.fig.maxwell.*             CHK-FIG head-origin spans (kind checker)
      chk.fig.fig1d.*, chk.fig.fig4c.*   CHK-FIG Fig 1d group GFP peak latency (gradiometers) and Fig 4c cluster sites
                                    right / midline / left (kind checker; lead addendum 2)
      v3ref.fig2e.<mod>.<cell>.*    v3 Fig 2 maps: M2 peak error of the realisation shown (Fig 2e), cross-checked
                                    against CHK-FIG
      v3ref.g3.meg_U1_round2.*      v3 G3 report: final-threshold FWER on the 1,000 non-calibration nulls (66/1,000)
                                    with its two blocks named, and the round-2 fresh validation block
      expA.fwer.<READOUT>.<METHOD>.{n, block, block_first, block_last, block_n}  denominator and null block of the
                                    final-round fresh-validation FWER (the FWER itself: the existing .fwer / .n_exceed)
      expA.derived.*                HG uniform U1 sums; EEG clean shares
      q1v4.D5.derived.*             tier-B (M1 only) sums over the weak and mid SNR tiers
      expE.qc.M1_equals_v3_C4       number of C4 equality checks that hold (of expE.qc.M1_equals_v3_C4_n_items)
    Lead addendum 2026-12-08 (keys marked verify_rule: verified only with a checker cross-check):
      q1v4.fwer.<mod>.<method>.<map>.20.{n, block, block_first, block_last, block_n}  final-round validation block of
                                    the 32 primary v3 maps (S-SIM G3 cross-checks on n_exceed, fwer, n and the block)
      q1v4.fwer.<mod>.MNE.M1rep2.20.{n, block}  the same for the ungated M1rep2 map (fix round 2, item 21)
      q1v4.design.n_heads.<meg|eeg>  Q1 simulation head counts from v3 B0_inventory.json (fix round 2, item 22)
      chk.sim.joint_m2d.final_thr.*  JOINT|M2d final threshold: exceedances per 500-null block, all 2,000 nulls and the
                                    1,000 non-calibration nulls (CHK-SIM)
      expA.derived.<P1|P2>.<R~M>.*  clean / detected eu10 counts of the prediction cells, all and higher amplitudes
    """
    touched = []
    LC, KC = "chk", "checker"

    def add_alias(key, layer, kind, p, jp, hint=None, description=None):
        b.alias(key, layer, kind, p, jp, hint=hint, description=description)
        touched.append(key)

    def add_comp(key, layer, kind, op, inputs, hint=None, param=None, description=None, crosscheck=None):
        b.compute(key, layer, kind, op, inputs, hint=hint, param=param, description=description, crosscheck=crosscheck)
        touched.append(key)

    def xc_value(p, jp, role, rel_tol=None):
        p = Path(p).resolve()
        x = {"file": str(p), "md5": b.files[str(p)]["md5"], "json_path": list(jp), "role": role}
        if rel_tol:
            x["rel_tol"] = rel_tol
        return x

    def xc_comp(op, inputs, role, param=None):
        comp = {"op": op, "inputs": [b.src(Path(p).resolve(), jp) for p, jp in inputs]}
        if param is not None:
            comp["param"] = param
        comp["formula"] = OP_FORMULA[op]
        return {"computation": comp, "role": role}

    def attach(key, xc):
        e = b.entries.get(key)
        if e is None:
            b.errors.append(f"W0: key {key} missing (cross-check not attached)")
            return
        if e.get("crosscheck") not in (None, xc):
            b.errors.append(f"W0: {key} already carries a different cross-check")
            return
        e["crosscheck"] = xc
        touched.append(key)

    # ---------------------------------------------------------------- (a) CHK-SIM physics, P3 by site, PSF peaks
    pc, cc = b.file(CHK_SIM_DIR / "chk_res_compare.json", LC, "checker result (CHK-SIM; local copy, md5 = MD5_results.txt)",
                    KC, "chk_compare")
    pb = (Q2 / "results" / "expB_physics.json").resolve()
    pb, db = b.file(pb, "expB", "result", "result")
    heads = list(db["heads"])
    for site, ph in cc["physics"].items():
        lst = ph["ratio_db_incoherent_EEGgm_MEG"]["per_head"]
        ref = [db["heads"][h]["sites"][site]["patch_gen_sens_ratio_EEGpertGM_MEG_db"] for h in heads]
        if len(lst) != len(heads) or any(abs(x - y) > 1e-9 * max(1.0, abs(y)) for x, y in zip(lst, ref)):
            b.errors.append(f"W0: chk_res_compare physics.{site} per-head order does not match expB_physics heads {heads}")
    for site, ph in cc["physics"].items():
        S = V.sanitize_segment(site)
        for mod in ph["coherence_gain_db_median"]:
            add_alias(f"chk.sim.physics.{S}.coherence_gain_db_median.{V.sanitize_segment(mod)}", LC, KC, pc,
                      ["physics", site, "coherence_gain_db_median", mod], hint=".2f",
                      description="coherence (unison) gain in dB, median over heads (CHK-SIM chk_gain_physics)")
        for gap in ("uniform", "pattern"):
            fld = f"snr_gap_db_{gap}_EEGgm_minus_MEG"
            pre = f"chk.sim.physics.{S}.{fld}"
            add_alias(pre + ".mean", LC, KC, pc, ["physics", site, fld, "mean_over_heads"], hint=".2f")
            add_alias(pre + ".median", LC, KC, pc, ["physics", site, fld, "median_over_heads"], hint=".2f")
            for i, h in enumerate(heads):
                add_alias(f"{pre}.{h}", LC, KC, pc, ["physics", site, fld, "per_head", i], hint=".2f",
                          description=CHK_HEAD_ORDER)
    p3_only_all = [r"^per_head_median_diff_same_pairs_mm\.", r"^mean_of_4_head_spreads_median_mm\.",
                   r"^averaging_change_median_mm\.", r"^interhead_global_peak_dist_median_mm\."]
    for site in cc["p3_mechanism_by_site"]:
        n0 = len(b.entries)
        b.family(LC, KC, f"chk.sim.p3.{V.sanitize_segment(site)}", pc, ["p3_mechanism_by_site", site],
                 only=p3_only_all if site == "all" else None,
                 description="P3 (EEG|U1 vs MEG|U1 spread) on the group P3 pairs of this site (CHK-SIM); "
                             "per_head_median_diff_same_pairs_mm = per-head EEG-MEG spread on the same pairs")
        touched.extend(list(b.entries)[n0:])
    if with_A:
        pp = (Q2 / "results" / "predictions.json").resolve()
        P3 = V.load_cached(pp)["predictions"]["P3"]
        if P3.get("keys") != ["EEG|U1", "MEG|U1"]:
            b.errors.append(f"W0: predictions P3 keys {P3.get('keys')} (x = EEG, y = MEG expected)")
        for k_, jc in (("n_pairs", ["n"]), ("median_diff", ["group_median_diff_mm"]),
                       ("median_x", ["group_median_mm", "EEG"]), ("median_y", ["group_median_mm", "MEG"])):
            attach(f"expA.pred.P3.{k_}", xc_value(pc, ["p3_mechanism_by_site", "all"] + jc, XC_ROLE_SIM,
                                                   rel_tol=None if k_ == "n_pairs" else 1e-12))
    psf = cc["expB_psf_generation_forward"]
    for site, mods in psf.items():
        for mod, rec in mods.items():
            for fld in rec["group"]:
                attach(f"expB.site.{site}.psfgen.{mod}.{fld}",
                       xc_value(pc, ["expB_psf_generation_forward", site, mod, "group", fld], XC_ROLE_SIM))
            for h in rec["per_head"]:
                for fld in rec["per_head"][h]:
                    attach(f"expB.head.{h}.sites.{site}.psf_prediction_generation_forward.{mod}.{fld}",
                           xc_value(pc, ["expB_psf_generation_forward", site, mod, "per_head", h, fld], XC_ROLE_SIM))
    for sites in (("HG",), ("STG",), ("IFG",), ("STG", "IFG")):
        sn = "_".join(sites)
        for mod, op, prm, nm, what in (("EEG", "count_gt", 0.0, "n_heads_peak_off_patch", "peak off the patch (ple_eu_mm > 0)"),
                                        ("MEG", "count_true", 0.0, "n_heads_peak_on_patch", "peak on the patch (ple_eu_mm = 0)")):
            jp = lambda s_, h_: ["heads", h_, "sites", s_, "psf_prediction_generation_forward", mod, "ple_eu_mm"]  # noqa: E731
            ins = [(pb, jp(s_, h_)) for s_ in sites for h_ in heads]
            xins = [(pc, ["expB_psf_generation_forward", s_, mod, "per_head", h_, "ple_eu_mm"]) for s_ in sites for h_ in heads]
            add_comp(f"expB.psfgen_heads.{sn}.{mod}.{nm}", "expB", "result", op, ins, hint="d", param=prm,
                     description=f"number of head x site PSFs (generation forward, {mod}) with the {what}, over "
                                 f"{', '.join(sites)} x heads {', '.join(heads)}",
                     crosscheck=xc_comp(op, xins, XC_ROLE_SIM, param=prm))
        add_comp(f"expB.psfgen_heads.{sn}.n_head_sites", "expB", "result", "n_inputs",
                 [(pb, ["heads", h_, "sites", s_, "psf_prediction_generation_forward", "EEG", "ple_eu_mm"])
                  for s_ in sites for h_ in heads], hint="d", description="denominator: sites x heads")

    # ---------------------------------------------------------------- (b) CHK-FIG head positions
    pm, mx = b.file(CHK_FIG_DIR / "chk_maxwell.json", LC, "checker result (CHK-FIG; local copy)", KC, "chk_maxwell")
    for key, jp, h in (("all_runs_max_pairwise_head_origin_mm", ["all_runs_max_pairwise_head_origin_mm"], ".1f"),
                       ("listener_means_max_pairwise_mm", ["per_listener_mean_max_pairwise_mm"], ".1f"),
                       ("run1_max_pairwise_head_origin_mm", ["run1_max_pairwise_head_origin_mm"], ".1f"),
                       ("n_runs", ["n_runs_total"], "d")):
        add_alias(f"chk.fig.maxwell.{key}", LC, KC, pm, jp, hint=h,
                  description="head origin in device coordinates (CHK-FIG chk_maxwell.json, CHECK_FIG C2)")
    wl = list(mx["within_listener_max_pairwise_mm"])
    win = [(pm, ["within_listener_max_pairwise_mm", w]) for w in wl]
    for stat in ("min", "max"):
        add_comp(f"chk.fig.maxwell.within_listener_max_pairwise_mm.{stat}", LC, KC, stat, win, hint=".1f",
                 description=f"{stat} over the {len(wl)} listeners of the largest between-run head-origin distance")
    add_comp("chk.fig.maxwell.n_listeners", LC, KC, "dict_len", [(pm, ["within_listener_max_pairwise_mm"])], hint="d")
    for w in wl:
        add_alias(f"chk.fig.maxwell.within_listener_max_pairwise_mm.{V.sanitize_segment(w)}", LC, KC, pm,
                  ["within_listener_max_pairwise_mm", w], hint=".1f")

    # ---------------------------------------------------------------- (b2) lead addendum 2: Fig 1d GFP peak, Fig 4c
    # sides (CHK-FIG checker-only values; the 46 runs and the head-origin spans are the chk.fig.maxwell.* keys above)
    p1d, c1d = b.file(CHK_FIG_DIR / "chk_fig1d.json", LC, "checker result (CHK-FIG; local copy)", KC, "chk_fig1d")
    gk = [k for k in c1d if k.startswith("gfp_peak_ms_")]
    if not gk:
        b.errors.append("W0 addendum 2: chk_fig1d.json has no gfp_peak_ms_* field")
    for k in gk:
        add_alias("chk.fig.fig1d.gfp_peak_ms." + V.sanitize_segment(k[len("gfp_peak_ms_"):]), LC, KC, p1d, [k],
                  hint=".0f", description="latency (ms) of the group GFP peak of the gradiometer data, definition "
                                          f"'{k[len('gfp_peak_ms_'):]}' (CHECK_FIG A1f; the file has no EEG or "
                                          "magnetometer GFP peak)")
    add_alias("chk.fig.fig1d.sfreq_hz", LC, KC, p1d, ["sfreq_hz"], hint=".0f",
              description="sampling rate of the evoked data (one sample = 1000 / sfreq_hz ms)")
    p4c, c4c = b.file(CHK_FIG_DIR / "chk_fig4c_midline.json", LC, "checker result (CHK-FIG; local copy)", KC,
                      "chk_fig4c_midline")
    sides = (("right", "right_x_gt_5mm"), ("midline", "midline_abs_x_le_5mm"), ("left", "left_x_lt_minus5mm"))
    if any(f_ not in c4c for _, f_ in sides) or len(c4c.get("split_sites_right_mid_left") or []) != 3:
        b.errors.append("W0 addendum 2: chk_fig4c_midline.json fields not as expected")
    else:
        add_alias("chk.fig.fig4c.n_cluster_sites", LC, KC, p4c, ["n_cluster_sites"], hint="d",
                  description="gradiometer sites (pairs) of the Fig 4c cluster")
        attach("chk.fig.fig4c.n_cluster_sites", xc_comp("dict_len", [(p4c, ["x_mm_of_cluster_sites"])],
                                                         "same checker file: sites listed with their x (mm)"))
        for i, (nm, fld) in enumerate(sides):
            add_comp(f"chk.fig.fig4c.sites.{nm}", LC, KC, "len", [(p4c, [fld])], hint="d",
                     description=f"Fig 4c cluster sites {nm} (checker list {fld}; device x, midline = |x| <= 5 mm; "
                                 "CHECK_FIG A2d / MINOR-3)",
                     crosscheck=xc_value(p4c, ["split_sites_right_mid_left", i],
                                         "same checker file: split_sites_right_mid_left"))

    # ---------------------------------------------------------------- (c) Fig 2e M2 peak errors (v3 result files)
    pf2, cf2 = b.file(CHK_FIG_DIR / "chk_fig2e.json", LC, "checker result (CHK-FIG; local copy)", KC, "chk_fig2e")
    for mod in ("meg", "eeg"):
        p, d = b.file(V3_SIM / f"fig2d_maps_{mod}.json", "v3ref", "v3 result (read-only)", "result", f"fig2d_{mod}")
        for cell, rec in d["cells"].items():
            pre = f"v3ref.fig2e.{mod}.{V.sanitize_segment(cell.replace('|', '~'))}"
            add_alias(pre + ".M2_peak_error_geo_mm", "v3ref", "result", p, ["cells", cell, "selected_M2_ple_geo_mm"],
                      hint=".0f", description="M2 geodesic peak error of the realisation Fig 2e shows (v3 rule: the "
                                              "cell's median M2 error); 10000 = peak in the other hemisphere (v3 "
                                              "sentinel, fig2c_ple note)")
            attach(pre + ".M2_peak_error_geo_mm", xc_value(pf2, [f"{mod}_cells", cell, "median_M2_ple_stored_mm"],
                                                           XC_ROLE_FIG))
            add_alias(pre + ".selected_r", "v3ref", "result", p, ["cells", cell, "selected_r"], hint="d")
            add_alias(pre + ".n_realisations", "v3ref", "result", p, ["cells", cell, "n_realisations"], hint="d")
            add_comp(pre + ".n_contralateral", "v3ref", "result", "count_true",
                     [(p, ["cells", cell, "M2_ple_geo_mm_all", i]) for i in range(len(rec["M2_ple_geo_mm_all"]))],
                     param=10000.0, hint="d",
                     description="realisations whose M2 peak lies in the other hemisphere (10000 mm sentinel)")

    # ---------------------------------------------------------------- (d) v3 G3: 66 / 1,000 with its blocks
    pg3, g3 = b.file(V3_G3, "v3ref", "v3 result (read-only)", "result", "g3")
    r2 = ["null_fwer_primary", "meg_U1_round2"]
    rec2 = g3["null_fwer_primary"]["meg_U1_round2"]
    fa = r2 + ["final_thr_fwer_all_1000_noncalibration_nulls"]
    pre = "v3ref.g3.meg_U1_round2.final_thr_noncalibration"
    add_alias(pre + ".n_exceed", "v3ref", "result", pg3, fa + [0], hint="d")
    add_alias(pre + ".fwer", "v3ref", "result", pg3, fa + [1], hint=".3f")
    add_alias(pre + ".ci_lo", "v3ref", "result", pg3, fa + [2, 0], hint=".3f")
    add_alias(pre + ".ci_hi", "v3ref", "result", pg3, fa + [2, 1], hint=".3f")
    add_comp(pre + ".n", "v3ref", "result", "div_int", [(pg3, fa + [0]), (pg3, fa + [1])], hint=",d",
             description="number of nulls = n_exceed / fwer")
    # the non-calibration blocks are the ones the report names in its field names (final_thr_exceed_on_nXXXX_YYYY,
    # n_exceed_nXXXX_YYYY); block keys of block_exceed_final_thr are 'nXXXX-YYYY'
    named = []
    for fk in rec2:
        m = re.match(r"^(?:final_thr_exceed_on|n_exceed)_n(\d{4})_(\d{4})$", fk)
        if m:
            named.append((fk, f"n{m.group(1)}-{m.group(2)}"))
    bx = r2 + ["block_exceed_final_thr"]
    blocks = sorted(blk for _, blk in named)
    for fk, blk in named:
        if rec2["block_exceed_final_thr"].get(blk) != rec2[fk]:
            b.errors.append(f"W0: G3 {fk} = {rec2[fk]} but block_exceed_final_thr[{blk}] = "
                            f"{rec2['block_exceed_final_thr'].get(blk)}")
    bin_ = [(pg3, bx + [blk]) for blk in blocks]
    add_comp(pre + ".blocks", "v3ref", "result", "key_names", bin_, param={"sep": " + "},
             description="the null blocks of the 1,000 non-calibration nulls (calibration: the other blocks)")
    add_comp(pre + ".n_exceed_blocks_sum", "v3ref", "result", "sum", bin_, hint="d",
             crosscheck=xc_value(pg3, fa + [0], "same report: final_thr_fwer_all_1000_noncalibration_nulls[0]"))
    for j, blk in enumerate(blocks, 1):
        bp = pre + f".block{j}"
        add_alias(bp + ".n_exceed", "v3ref", "result", pg3, bx + [blk], hint="d")
        for nm, prm in (("first", {"pattern": r"^n(\d+)-(\d+)$", "group": 1, "type": "int", "on": "key"}),
                        ("last", {"pattern": r"^n(\d+)-(\d+)$", "group": 2, "type": "int", "on": "key"}),
                        ("n", {"pattern": r"^n(\d+)-(\d+)$", "type": "range_len", "on": "key"})):
            add_comp(f"{bp}.{nm}", "v3ref", "result", "regex", [(pg3, bx + [blk])], param=prm, hint=",d",
                     description=f"null block {blk} (from its key name)")
    fv = [fk for fk, _ in named if fk.startswith("n_exceed_")]
    if len(fv) == 1:
        fp = "v3ref.g3.meg_U1_round2.fresh_validation"
        add_alias(fp + ".n_exceed", "v3ref", "result", pg3, r2 + [fv[0]], hint="d",
                  description="round-2 threshold exceedances on the fresh validation block (from its field name)")
        for nm, prm in (("first", {"pattern": r"n(\d+)_(\d+)$", "group": 1, "type": "int", "on": "key"}),
                        ("last", {"pattern": r"n(\d+)_(\d+)$", "group": 2, "type": "int", "on": "key"}),
                        ("n", {"pattern": r"n(\d+)_(\d+)$", "type": "range_len", "on": "key"})):
            add_comp(f"{fp}.{nm}", "v3ref", "result", "regex", [(pg3, r2 + [fv[0]])], param=prm, hint=",d")
    else:
        b.errors.append(f"W0: G3 fresh-validation field not unique: {fv}")

    if with_A:
        # ------------------------------------------------------------ (e) final-round fresh-validation FWER per key
        pt = (Q2 / "results" / "thresholds.json").resolve()
        t = V.load_cached(pt)
        pa = (Q2 / "APPENDIX_DV-B13_B14.json").resolve()
        nul = ["inference_A", "nulls"]
        rounds = {1: (nul + ["round1"], ["n_validation"]), 2: (nul + ["round2_restricted"], ["n_validation_round2"])}
        vf = t["validation_files"]
        for k, rec in t["fwer_validation"].items():
            # the existing family expA.fwer.<READOUT>.<METHOD>.{round, n_exceed, fwer, ci_lo, ci_hi, gated, gate_*}
            # (layer_A) already holds the final-round values; W0 adds the denominator and the null block
            pre = "expA.fwer." + ".".join(V.sanitize_segment(x) for x in k.split("|"))
            if pre + ".fwer" not in b.entries:
                b.errors.append(f"W0: {pre}.fwer missing (layer_A family)")
                continue
            if rec["round"] not in rounds:
                b.errors.append(f"W0: {k} round {rec['round']} unknown")
                continue
            rj, nj = rounds[rec["round"]]
            add_alias(pre + ".n", "expA", "result", pt, nj, hint="d",
                      description=f"validation nulls of round {rec['round']}")
            desc = (f"validation null block of round {rec['round']} (frozen appendix inference_A.nulls."
                    f"{rj[-1]})" + ("; equals thresholds.json validation_files" if rec["round"] == 1 else
                                    "; thresholds.json lists no round-2 files"))
            add_comp(pre + ".block", "expA_design", "design", "regex", [(pa, rj)],
                     param={"pattern": VAL_BLOCK_TEXT, "group": 1, "type": "text"}, description=desc)
            for nm, g, idx in (("block_first", 1, 0), ("block_last", 2, len(vf) - 1)):
                xc = (xc_comp("regex", [(pt, ["validation_files", idx])], "thresholds.json validation file list",
                              param={"pattern": r"^n(\d+)\.npz$", "group": 1, "type": "int"})
                      if rec["round"] == 1 else None)
                add_comp(f"{pre}.{nm}", "expA_design", "design", "regex", [(pa, rj)],
                         param={"pattern": VAL_BLOCK_INT, "group": g, "type": "int"}, hint=",d", description=desc,
                         crosscheck=xc)
            add_comp(pre + ".block_n", "expA_design", "design", "regex", [(pa, rj)],
                     param={"pattern": VAL_BLOCK_INT, "type": "range_len"}, hint=",d", description=desc,
                     crosscheck=xc_value(pt, nj, "thresholds.json n_validation of this round"))

        # ------------------------------------------------------------ (f) derived sums and shares (summary.json)
        ps = (Q2 / "results" / "summary.json").resolve()
        sm = V.load_cached(ps)
        for R in ("EEG", "MEG"):
            rk = f"{R}|U1"
            cells = [c for c, r in sm["source"][rk]["per_cell"].items()
                     if r.get("site") == "HG" and r.get("code") == "uniform"]
            pre = f"expA.derived.{R}~U1.site~HG.code~uniform"
            idet = [(ps, ["source", rk, "per_cell", c, "eu10", "n_detected"]) for c in cells]
            inn = [(ps, ["source", rk, "per_cell", c, "n"]) for c in cells]
            dsc = f"summed over the {len(cells)} HG uniform cells ({', '.join(cells)})"
            add_comp(pre + ".eu10", "expA", "result", "sum", idet, hint="d", description="eu10 detections " + dsc)
            add_comp(pre + ".n", "expA", "result", "sum", inn, hint="d", description="realisations " + dsc)
            add_comp(pre + ".rate_eu10", "expA", "result", "sum_ratio", idet + inn, param={"n_num": len(cells)},
                     hint=".2f", description="eu10 detection rate " + dsc,
                     crosscheck=xc_value(pc, ["physics", "HG", "observed_eu10_rate", f"uniform_{R}|U1"], XC_ROLE_SIM,
                                         rel_tol=1e-12))
        for M_ in ("U1", "M1", "M2d"):
            base = ["source", f"EEG|{M_}", "pooled_detections", "all"]
            add_comp(f"expA.derived.EEG~{M_}.clean_share_eu10", "expA", "result", "div",
                     [(ps, base + ["clean_eu10"]), (ps, base + ["eu10"])], hint=".2f",
                     description="clean eu10 detections (only true clusters) / all eu10 detections, all 36 cells")

    # ---------------------------------------------------------------- (g) D5 tier B sums (q1v4)
    p5 = (D_DIR / D_FILES["D5"]).resolve()
    d5 = V.load_cached(p5)
    for rd in d5["descriptive"]:
        tiers = [t_ for t_ in ("weak", "mid", "strong") if f"M1_vs_U1|snr_tier|{t_}" in d5["descriptive"][rd]]
        if tiers != ["weak", "mid", "strong"]:
            continue
        pr = f"{rd}|M1_vs_U1"
        if pr not in d5["primary"]:
            continue
        rs = V.sanitize_segment(rd.replace("|", "~"))
        ins = {t_: (p5, ["descriptive", rd, f"M1_vs_U1|snr_tier|{t_}", "B_M1_only"]) for t_ in tiers}
        prim = (p5, ["primary", pr, "B_M1_only"])
        pre = f"q1v4.D5.derived.{rs}.M1_vs_U1~snr_tier"
        add_comp(pre + "~weak_mid.B_M1_only", "q1v4", "result", "sum", [ins["weak"], ins["mid"]], hint="d",
                 description="M1-only discordant pairs (tier B) in the weak and mid SNR tiers")
        add_comp(pre + "~weak_mid.share_of_B", "q1v4", "result", "sum_ratio", [ins["weak"], ins["mid"], prim],
                 param={"n_num": 2}, hint=".2f", description="(weak + mid tier B) / all M1-only discordant pairs")
        add_comp(pre + "~all.B_M1_only", "q1v4", "result", "sum", [ins[t_] for t_ in tiers], hint="d",
                 description="tier B summed over the three SNR tiers (equals the primary B)",
                 crosscheck=xc_value(p5, prim[1], "D5 primary B_M1_only"))

    if with_E:
        # ------------------------------------------------------------ (h) E: C4 equality checks
        pg = (QR / "results" / "e17" / "group_e17.json").resolve()
        qc = V.load_cached(pg).get("qc") or {}
        qin = [(pg, ["qc", k]) for k, v in qc.items() if isinstance(v, bool) and "_equals_v3_" in k]
        add_comp("expE.qc.M1_equals_v3_C4", "expE", "result", "count_true", qin, hint="d",
                 description="number of the M1 C4 correlation items identical to v3 (" +
                             ", ".join(i[1][1] for i in qin) + ")")
        add_comp("expE.qc.M1_equals_v3_C4_n_items", "expE", "result", "n_inputs", qin, hint="d")

    # ---------------------------------------------------------------- (i) lead addendum 2026-12-08 (four groups)
    def need_checker(key, if_unconfirmed):
        """the key is verified only if it carries a checker cross-check (apply_verification)"""
        e = b.entries.get(key)
        if e is not None:
            e["verify_rule"] = {"rule": "verified only if a checker file confirms the value (cross-check)",
                                "lead": "addendum 2026-12-08", "if_unconfirmed": if_unconfirmed}

    # (i1) Q1 (v3 simulation) realised FWER per primary map on the final round's validation block. The existing
    #      q1v4.fwer.<mod>.<method>.<map>.20.{round, n_exceed, fwer} (thresholds_<mod>.json) gain .n and the null block,
    #      for the 32 primary maps the v3 checker S-SIM recomputed (REPORT_SIM_G3.json null_fwer_primary); n_exceed and
    #      fwer get the S-SIM cross-check.
    g3p = g3["null_fwer_primary"]
    r1name = [fk for fk in g3p if re.match(r"^meg_.*_round1_fwer_n\d{4}_\d{4}$", fk)]
    r2name = [fk for fk in rec2 if re.match(r"^n_exceed_n\d{4}_\d{4}$", fk)]
    BLK = r"n(\d{4})_(\d{4})$"
    FB = r"^n(\d+)\.npz$"
    # CHK-PIPE (fix round 2026-12-08, item 8): independent confirmation of the EEG final-round block per map
    peeg = (CHECKERS_LOCAL / "CHK-PIPE" / "eeg_block_confirm.json").resolve()
    eeg_conf = {}
    if peeg.exists():
        b.file(peeg, LC, "checker result (CHK-PIPE; local copy, md5 = MD5_eeg_block_confirm.txt)", KC, "chk_eeg_block")
        for i_, m_ in enumerate(V.load_cached(peeg)["maps"]):
            if m_.get("confirmed") is True:
                eeg_conf[m_["map_key"]] = (i_, m_["registry_prefix"])
    else:
        b.errors.append(f"W0 addendum: {peeg} missing (CHK-PIPE EEG block confirmation; import-checker)")
    if len(r1name) != 1 or len(r2name) != 1:
        b.errors.append(f"W0 addendum: G3 block field names not unique: {r1name} {r2name}")
    else:
        for mod in ("meg", "eeg"):
            pt = (V3_SIM / f"thresholds_{mod}.json").resolve()
            t = V.load_cached(pt)
            for k in g3p[mod]:
                rec = t["fwer_validation"].get(k)
                pre = f"q1v4.fwer.{mod}." + ".".join(V.sanitize_segment(x) for x in k.split("|"))
                if rec is None or pre + ".fwer" not in b.entries:
                    b.errors.append(f"W0 addendum: {pre}.fwer missing")
                    continue
                rnd = rec["round"]
                g3k = ["null_fwer_primary", mod, k]
                if rnd == 1:
                    lj, nj = ["validation_files"], ["n_validation"]
                    blk_src = (pg3, ["null_fwer_primary", r1name[0]]) if mod == "meg" else None
                    attach(pre + ".n_exceed", xc_value(pg3, g3k + [0], XC_ROLE_G3))
                    attach(pre + ".fwer", xc_value(pg3, g3k + [1], XC_ROLE_G3))
                    xc_n = xc_comp("div_int", [(pg3, g3k + [0]), (pg3, g3k + [1])], XC_ROLE_G3 + ": n_exceed / fwer")
                elif rnd == 2 and mod == "meg" and k in t.get("round2_keys", []):
                    lj, nj = ["validation_files_round2"], ["n_validation_round2"]
                    blk_src = (pg3, r2 + [r2name[0]])
                    attach(pre + ".n_exceed", xc_value(pg3, r2 + [r2name[0]], XC_ROLE_G3 + " (round 2)"))
                    xc_n = xc_comp("regex", [blk_src], XC_ROLE_G3 + ": block in the field name",
                                   param={"pattern": BLK, "type": "range_len", "on": "key"})
                else:
                    b.errors.append(f"W0 addendum: {mod} {k} round {rnd} not covered")
                    continue
                desc = (f"final round ({rnd}) validation nulls of {k} ({mod}); thresholds_{mod}.json "
                        f"{lj[0]}")
                add_alias(pre + ".n", "q1v4", "result", pt, nj, hint="d", description=desc)
                attach(pre + ".n", xc_n)
                for part, hint_ in (("text", None), ("first", "d"), ("last", "d"), ("n", "d")):
                    kk = pre + {"text": ".block", "first": ".block_first", "last": ".block_last", "n": ".block_n"}[part]
                    if part == "n":
                        xc = xc_n
                    elif blk_src is None:
                        xc = None
                        if mod == "eeg" and k in eeg_conf and eeg_conf[k][1] == pre:
                            xc = xc_value(peeg, ["maps", eeg_conf[k][0],
                                                 {"text": "block_confirmed", "first": "block_first",
                                                  "last": "block_last"}[part]], XC_ROLE_PIPE)
                    elif part == "text":
                        xc = xc_comp("regex", [blk_src], XC_ROLE_G3 + ": block in the field name",
                                     param={"pattern": BLK, "type": "template", "template": "n{0}-n{1}", "on": "key"})
                    else:
                        xc = xc_comp("regex", [blk_src], XC_ROLE_G3 + ": block in the field name",
                                     param={"pattern": BLK, "group": 1 if part == "first" else 2, "type": "int",
                                            "on": "key"})
                    add_comp(kk, "q1v4", "design", "file_block", [(pt, lj)],
                             param={"pattern": FB, "part": part, "width": 4}, hint=hint_, description=desc,
                             crosscheck=xc)
                for kk in (".n", ".block", ".block_first", ".block_last", ".block_n"):
                    need_checker(pre + kk, f"no checker file names this block; source thresholds_{mod}.json {lj[0]} "
                                           f"(the run's own record)")
        # (i1b) fix round 2, lead addendum item 21: the ungated M1rep2 map (round 1) gets .n and .block in the form of
        #       the gated 20 mm keys, from the same thresholds_<mod>.json fields (n_validation, validation_files).
        #       Cross-checks: MEG, the S-SIM G3 round-1 block (the field name that names the round-1 validation block
        #       every round-1 MEG map shares); EEG, CHK-PIPE's file-level confirmation of thresholds_eeg.json
        #       validation_files (eeg_block_confirm.json n / block; the EEG file has one round). Verified only with
        #       that cross-check (verify_rule, as for the gated keys). M1rep2 stays ungated.
        for mod in ("meg", "eeg"):
            k = "MNE|M1rep2|20"
            pt = (V3_SIM / f"thresholds_{mod}.json").resolve()
            rec = V.load_cached(pt)["fwer_validation"].get(k)
            pre = f"q1v4.fwer.{mod}.MNE.M1rep2.20"
            if rec is None or pre + ".fwer" not in b.entries or rec.get("round") != 1 or rec.get("gated") is not False:
                b.errors.append(f"W0 item 21: {mod} {k} not an ungated round-1 map with {pre}.fwer registered")
                continue
            lj, nj = ["validation_files"], ["n_validation"]
            desc = (f"final round (1) validation nulls of {k} ({mod}; ungated map); thresholds_{mod}.json "
                    f"{lj[0]} (fix round 2, item 21)")
            if mod == "meg":
                blk_src = (pg3, ["null_fwer_primary", r1name[0]])
                role = XC_ROLE_G3 + ": round-1 validation block in the field name (shared by every round-1 MEG map)"
                xc_n = xc_comp("regex", [blk_src], role, param={"pattern": BLK, "type": "range_len", "on": "key"})
                xc_b = xc_comp("regex", [blk_src], role, param={"pattern": BLK, "type": "template",
                                                                "template": "n{0}-n{1}", "on": "key"})
            else:
                if not peeg.exists() or V.load_cached(peeg).get("final_round") != 1:
                    b.errors.append("W0 item 21: CHK-PIPE eeg_block_confirm.json missing or not a round-1 confirmation")
                    continue
                role = XC_ROLE_PIPE + " (file-level: thresholds_eeg.json validation_files, shared by every EEG map)"
                xc_n = xc_value(peeg, ["n"], role)
                xc_b = xc_value(peeg, ["block"], role)
            add_alias(pre + ".n", "q1v4", "result", pt, nj, hint="d", description=desc)
            attach(pre + ".n", xc_n)
            add_comp(pre + ".block", "q1v4", "design", "file_block", [(pt, lj)],
                     param={"pattern": FB, "part": "text", "width": 4}, description=desc, crosscheck=xc_b)
            for kk in (".n", ".block"):
                need_checker(pre + kk, f"no checker file names this block; source thresholds_{mod}.json {lj[0]} "
                                       f"(the run's own record)")

    # (i5) fix round 2, lead addendum item 22 (figure rulings K19): head counts of the Q1 simulation (11 MEG, 6 EEG
    #      heads) from the v3 design file B0_inventory.json (virtual_groups N_meg / N_eeg), each cross-checked against
    #      the length of the head list it counts. The 4 shared heads of Exps A and B are the existing
    #      expA.design.n_heads (frozen appendix design_A.heads) and expB.n_heads (expB_physics.json heads).
    pb0, _b0 = b.file(V3_SIM / "B0_inventory.json", "q1v4", "v3 design file (read-only): head inventory and virtual "
                      "groups of the Q1 simulation", "design", "b0_inventory")
    for mod in ("meg", "eeg"):
        add_alias(f"q1v4.design.n_heads.{mod}", "q1v4", "design", pb0, ["virtual_groups", "N_" + mod], hint="d",
                  description=f"number of {mod.upper()} heads of the Q1 simulation (B0_inventory.json "
                              f"virtual_groups.N_{mod}; fix round 2, item 22)")
        attach(f"q1v4.design.n_heads.{mod}", xc_comp("len", [(pb0, ["virtual_groups", mod])],
                                                     f"length of the head list virtual_groups.{mod} (same file)"))

    if with_A:
        # (i2) Exp A JOINT|M2d at its final (round-2) threshold: the fresh block (existing expA.fwer.JOINT.M2d.*,
        #      now cross-checked) and all 2,000 nulls / the 1,000 non-calibration nulls (CHK-SIM only). Block order
        #      of joint_m2d_blocks: n0000-0499, n0500-0999, n1000-1499, n1500-1999 (CHECK_SIM.md m1).
        jb = cc.get("joint_m2d_blocks")
        pt = (Q2 / "results" / "thresholds.json").resolve()
        t = V.load_cached(pt)
        if not (isinstance(jb, list) and len(jb) == 4 and t["fwer_validation"]["JOINT|M2d"]["round"] == 2):
            b.errors.append(f"W0 addendum: joint_m2d_blocks {jb} / JOINT|M2d round not as expected")
        else:
            order = "block order n0000-0499, n0500-0999, n1000-1499, n1500-1999 (CHECK_SIM.md m1, md5 " + \
                    CHECK_SIM_REPORT_MD5 + ")"
            attach("expA.fwer.JOINT.M2d.n_exceed", xc_value(pc, ["joint_m2d_blocks", 3], XC_ROLE_SIM + "; " + order))
            pre = "chk.sim.joint_m2d.final_thr"
            for i in range(4):
                add_alias(f"{pre}.block{i + 1}.n_exceed", LC, KC, pc, ["joint_m2d_blocks", i], hint="d",
                          description=f"exceedances of the final JOINT|M2d threshold in null block {i + 1}; {order}")
            nin_all = [(pt, ["n_calibration_round2"]), (pt, ["n_validation_round2"]), (pt, ["n_validation"])]
            nin_nc = [(pt, ["n_validation"]), (pt, ["n_validation_round2"])]
            jin = [(pc, ["joint_m2d_blocks", i]) for i in range(4)]
            add_comp(pre + ".all_2000.n_exceed", LC, KC, "sum", jin, hint="d",
                     description="exceedances over all 2,000 nulls (the 1,000 calibration nulls of round 2 included)")
            add_comp(pre + ".all_2000.n", LC, KC, "regex", [(pc, ["joint_m2d_pooled_2000_rate"])],
                     param={"pattern": r"pooled_(\d+)_rate$", "group": 1, "type": "int", "on": "key"}, hint=",d",
                     description="number of nulls (from the checker's field name)",
                     crosscheck=xc_comp("sum", nin_all, "thresholds.json n_calibration_round2 + n_validation_round2 "
                                                         "+ n_validation"))
            add_alias(pre + ".all_2000.fwer", LC, KC, pc, ["joint_m2d_pooled_2000_rate"], hint=".3f",
                      description="realised FWER of the final threshold over all 2,000 nulls")
            attach(pre + ".all_2000.fwer", xc_comp("sum_ratio", jin + nin_all, "blocks / (thresholds.json null counts)",
                                                   param={"n_num": 4}))
            add_comp(pre + ".noncalibration_1000.n_exceed", LC, KC, "sum", [jin[1], jin[3]], hint="d",
                     description="exceedances on the two blocks not used for calibration (n0500-0999, n1500-1999)")
            add_comp(pre + ".noncalibration_1000.n", LC, KC, "sum", nin_nc, hint=",d",
                     description="thresholds.json n_validation + n_validation_round2")
            add_alias(pre + ".noncalibration_1000.fwer", LC, KC, pc, ["joint_m2d_out_of_sample_rate"], hint=".3f",
                      description="realised FWER of the final threshold on the 1,000 non-calibration nulls")
            attach(pre + ".noncalibration_1000.fwer", xc_comp("sum_ratio", [jin[1], jin[3]] + nin_nc,
                                                               "blocks 2 + 4 / (thresholds.json n_validation + "
                                                               "n_validation_round2)", param={"n_num": 2}))

        # (i3) P1 / P2 prediction cells: clean eu10 counts (only true clusters: >= 1 cluster peak <= 10 mm, none
        #      > 20 mm; = summary.json per_cell eu10 n_clean, the scoring of pooled_detections clean_eu10), pooled
        #      over the three amplitudes and over the two higher amplitudes. Per amplitude: the existing
        #      expA.summ.source.<R~M>.per_cell.<cell>.eu10.{n_clean, n_detected} and .n keys.
        pp = (Q2 / "results" / "predictions.json").resolve()
        pr = V.load_cached(pp)
        ps = (Q2 / "results" / "summary.json").resolve()
        sm = V.load_cached(ps)
        for P in ("P1", "P2"):
            rec = pr["predictions"][P]
            m = re.match(r"^(\S+) (\S+), all amplitudes$", rec["cells"])
            if not m:
                b.errors.append(f"W0 addendum: {P} cells {rec['cells']!r} not parsed")
                continue
            se, code = m.groups()
            for rk in rec["keys"]:
                pcell = sm["source"][rk]["per_cell"]
                cells = sorted((c for c in pcell if c.startswith(f"{se}_{code}_A") and pcell[c]["code"] == code),
                               key=lambda c: int(pcell[c]["amp"][1:]))
                if len(cells) != 3 or sum(pcell[c]["n"] for c in cells) != rec["n_pairs"]:
                    b.errors.append(f"W0 addendum: {P} {rk} cells {cells}")
                    continue
                hi = cells[1:]
                amps_hi = "+".join(pcell[c]["amp"] for c in hi)
                pre = f"expA.derived.{P}.{V.sanitize_segment(rk.replace('|', '~'))}"
                cp = lambda cs, f: [(ps, ["source", rk, "per_cell", c] + f) for c in cs]  # noqa: E731
                dsc = f"{P} cells {', '.join(cells)} ({rk})"
                add_comp(pre + ".clean_eu10", "expA", "result", "sum", cp(cells, ["eu10", "n_clean"]), hint="d",
                         description="clean eu10 detections (only true clusters), " + dsc)
                add_comp(pre + ".n_detected_eu10", "expA", "result", "sum", cp(cells, ["eu10", "n_detected"]),
                         hint="d", description="eu10 detections, " + dsc)
                add_comp(pre + ".n", "expA", "result", "sum", cp(cells, ["n"]), hint="d",
                         description="realisations (pairs), " + dsc,
                         crosscheck=xc_value(pp, ["predictions", P, "n_pairs"], "predictions.json n_pairs"))
                add_comp(f"{pre}.amp~{amps_hi}.clean_eu10", "expA", "result", "sum", cp(hi, ["eu10", "n_clean"]),
                         hint="d", description=f"clean eu10 detections at the two higher amplitudes ({amps_hi}), {dsc}")
                add_comp(f"{pre}.amp~{amps_hi}.n_detected_eu10", "expA", "result", "sum",
                         cp(hi, ["eu10", "n_detected"]), hint="d",
                         description=f"eu10 detections at the two higher amplitudes ({amps_hi}), {dsc}")
                for kk in (".clean_eu10", ".n_detected_eu10", ".n", f".amp~{amps_hi}.clean_eu10",
                           f".amp~{amps_hi}.n_detected_eu10"):
                    if pre + kk in b.entries:
                        b.entries[pre + kk]["verified_by"] = P_CELLS_VERIFIED_BY

    # (i4) P3 between-head peak spreads per site: the existing chk.sim.p3.<site>.interhead_global_peak_dist_median_mm.*

    # v3 files cited by v3ref.* must be the files the v3 registries recorded (v3 base index md5)
    bx_ = V.load_json(V.BASE_INDEX) if V.BASE_INDEX.exists() else None
    for f, rec in b.files.items():
        if rec["layer"] != "v3ref":
            continue
        rel = str(Path(f).relative_to(V.L3.resolve()))
        recs = [R["files"][rel]["md5"] for R in (bx_ or {}).get("registries", {}).values() if rel in R["files"]]
        if not recs or any(m != rec["md5"] for m in recs):
            b.errors.append(f"W0: v3 file {rel} md5 {rec['md5']} not equal to the v3 base index ({recs})")
    # every W0 key and attached cross-check is re-read from its files now; a difference stops the build
    for k in dict.fromkeys(touched):
        e = b.entries.get(k)
        if e is None:
            continue
        errs = check_entry(e)
        if errs:
            b.errors.append(f"W0 {k}: " + "; ".join(errs))
    return list(dict.fromkeys(touched))


# ------------------------------------------------------------------------------------------- verification policy
A_VERIFIED_FILES = ("predictions.json", "summary.json", "outcomes.provenance.json", "thresholds.json",
                    "thresholds_round1.json", "chance_rates.json", "addendum1_eval.json")


def apply_roles(b):
    """role field for keys a writer could misuse (CHK-REAL, lead 2026-12-08): boot_ci95 = secondary interval
    (t_ci95 is the primary one); sign-flip p values of Exp C = descriptive. lint_v4 refuses secondary keys in the
    main text and the abstract."""
    for k, e in b.entries.items():
        if "boot_ci95" in k:
            e["role"] = "secondary"
        elif e["layer"] == "expC" and ("p_signflip" in k or "signflip_p" in k):
            e["role"] = "descriptive"


CHECK_SIM_REPORT = Path((__import__("os").environ["RSA_MEEG_CHECK_DIR"] + "/chk_sim/CHECK_SIM.md"))
CHECK_SIM_REPORT_MD5 = "0a47dd863759cfe4e4fdf9c0a1879f6f"
A_DESIGN_VERIFIED_BY = {"checker": "CHK-SIM", "item": "C4", "report": str(CHECK_SIM_REPORT),
                        "report_md5": CHECK_SIM_REPORT_MD5,
                        "lead": "W0 panel 2026-12-08, round 1 (d) and round 2 item 4: expA.design.* verified by CHK-SIM C4",
                        "scope_note": "C4 recomputes the x2 SNR gain (expA.design.x2_snr_gain_db.*); the other "
                                      "expA.design.* keys are frozen appendix values marked verified on the lead's "
                                      "instruction"}
A_BLOCK_VERIFIED_BY = {"source": "frozen appendix APPENDIX_DV-B13_B14.json inference_A.nulls (round1 / "
                                 "round2_restricted)",
                       "lead": "W0 panel 2026-12-08, round 2 item 3 (FWER convention: block named per map key)",
                       "check": "round 1: equals thresholds.json validation_files (cross-check); block_n equals "
                                "thresholds.json n_validation / n_validation_round2 (cross-check)"}


P_CELLS_VERIFIED_BY = {"checker": "CHK-SIM", "report": str(CHECK_SIM_REPORT), "report_md5": CHECK_SIM_REPORT_MD5,
                       "basis": "every input is a summary.json per-cell count; CHK-SIM recomputed all of them from the "
                                "outcome records (CHECK_SIM_RESULTS section 5: 26 keys x 36 cells, 0 differing); the "
                                "pooled P1 / P2 clean counts are also stated in CHECK_SIM.md M2",
                       "lead": "addendum 2026-12-08, group 3"}


BUILD_FLAGS = (("A_verified", "--A-verified"), ("C_verified", "--C-verified"), ("E_verified", "--E-verified"),
               ("A_design_verified", "--A-design-verified"))


def derive_verified(k, e, A_verified=False, C_verified=False, E_verified=False, A_design_verified=False):
    """(verified, unverified reason or None, verified_by or None) of one entry under the build's verification rule --
    the one rule apply_verification writes at build time and verify re-applies to a built registry (fix round 2, m5).
    expA: true only with --A-verified (lead 2026-12-08: CHK-SIM recomputation 92/92) and only when every value source
    is one of A_VERIFIED_FILES under sim/q2mod/results (QC values never); expA.design.* / null blocks: with
    --A-design-verified, recording who verified them; expC.* / expE.*: with --C-verified / --E-verified; every other
    layer: true. A key with a verify_rule (lead addendum 2026-12-08) is true only with its checker cross-check."""
    files = [e["source"]["file"]] if "source" in e else [i["file"] for i in e["computation"]["inputs"]]
    lay = e["layer"]
    why, vby = None, None
    if lay in ("expA", "expA_r3", "expA_r4"):
        def _a(fs):
            return all(Path(f).name in A_VERIFIED_FILES and "/sim/q2mod/results/" in f for f in fs)
        a_files = _a(files)
        # CHK-PIPE r6 R6-m1, r7 R7-M1: outside the recomputed files, an expA_r3 key is verified only by a checker
        # recomputation recorded in its verified_by (R4 annotations: the four head lists), an expA_r4 key only by a
        # cross-check whose every source is a recomputed Exp A file; never by a verified_by text alone
        xc = e.get("crosscheck") or {}
        xf = [xc["file"]] if "file" in xc else [i["file"] for i in (xc.get("computation") or {}).get("inputs", [])]
        rec = (lay == "expA_r3" and isinstance(e.get("verified_by"), str) and bool(e["verified_by"].strip())) or \
              (lay == "expA_r4" and bool(xf) and _a(xf))
        ok = bool(A_verified) and (a_files or rec)
        if not A_verified:
            why = "expA: built without --A-verified (CHK-SIM recomputation not applied)"
        elif not (a_files or rec):
            bad = sorted({Path(f).name for f in files
                          if not (Path(f).name in A_VERIFIED_FILES and "/sim/q2mod/results/" in f)})
            why = (f"expA QC value: source {', '.join(bad)} is not among the CHK-SIM recomputed files "
                   f"({', '.join(sorted(A_VERIFIED_FILES))}); no checker has recomputed it")
    elif lay == "expA_design":
        ok = bool(A_design_verified)
        if A_design_verified:
            vby = A_DESIGN_VERIFIED_BY if k.startswith("expA.design.") else A_BLOCK_VERIFIED_BY
        else:
            why = "expA design value: built without --A-design-verified (lead confirmation not applied)"
    elif lay in ("expC", "expC_r3", "expC_r4"):
        ok = bool(C_verified)
        why = None if C_verified else "expC: built without --C-verified (lead confirmation not applied)"
    elif lay in ("expE", "expE_r3", "expE_r4"):
        ok = bool(E_verified)
        why = None if E_verified else "expE: built without --E-verified (lead confirmation not applied)"
    else:
        ok = True
    vr = e.get("verify_rule")
    if vr is not None and "crosscheck" not in e:  # lead addendum 2026-12-08: verified only with a checker cross-check
        ok = False
        why = vr["if_unconfirmed"]
    return ok, why, vby


def apply_verification(b, A_verified=False, C_verified=False, E_verified=False, A_design_verified=False):
    """verified flag per entry from derive_verified (the build rule); every unverified entry says why (CHK-PIPE
    item 11)."""
    for k, e in b.entries.items():
        ok, why, vby = derive_verified(k, e, A_verified, C_verified, E_verified, A_design_verified)
        e["verified"] = ok
        if vby is not None:
            e["verified_by"] = vby
        if ok is True:
            e.pop("unverified_reason", None)
        else:
            e["unverified_reason"] = why or "not verified"


def build_flags(reg):
    """The verification flags a registry was built with, read from its build record (provenance argv of
    'v4_numbers.py build ...'); None when the registry has no build record (a test or fixture registry)."""
    argv = (reg.get("provenance") or {}).get("argv") or []
    if len(argv) < 2 or argv[1] != "build":
        return None
    return {name: flag in argv for name, flag in BUILD_FLAGS}


# ------------------------------------------------------------------------------------------- layer: R3 (spec data)
R3_SPEC = Path(__file__).resolve().parent / "r3_spec_v4.json"
R3_LAYERS = ("q1v4_r3", "expA_r3", "expB_r3", "expC_r3", "expE_r3", "chk_r3", "v3ref_r3",
             "meta_r3")  # lead R3 decision (c): neutral prefix meta, verified by the build rule like chk
R3_FIELDS = {"key", "layer", "kind", "file", "json_path", "op", "inputs", "param", "hint", "description", "item",
             "crosscheck", "v3_original", "derived_by"}


def layer_R3(b, spec_path=None):
    """Registry batch R3 (lead 2026-12-09): the entries listed in r3_spec_v4.json (data next to this file; absent ->
    nothing added). Each entry is an alias (file + json_path: the value read from its file) or a computation (op +
    inputs [[file, json_path], ...] + param: recomputed from file values by compute_value), made with the Builder
    methods every other layer uses; no value is typed in. Optional fields: crosscheck {file, json_path, role[, rel_tol]}
    (an independent file that must hold the same value; checked here and again by verify), v3_original (the v3 token a
    key replaces, e.g. a v3 key containing '|'), derived_by (the derive script under local_integrity/code/ that wrote a
    derived source file), item (the R3 list item). Layers: R3_LAYERS ('<prefix>_r3'); expC_r3 / expE_r3 follow
    --C-verified / --E-verified like expC / expE, the others are verified like expB, chk and v3ref. Returns the keys."""
    sp_ = Path(spec_path) if spec_path else R3_SPEC
    if not sp_.exists():
        return []
    spec = V.load_json(sp_)
    keys = []
    for s in spec["entries"]:
        bad = sorted(set(s) - R3_FIELDS)
        if bad or s.get("layer") not in R3_LAYERS or ("op" in s) == ("file" in s):
            b.errors.append(f"R3 spec entry {s.get('key')!r}: unknown fields {bad}, a layer outside R3_LAYERS, or not "
                            f"exactly one of 'file' / 'op'")
            continue
        n0 = len(b.errors)
        if "file" in s:
            p, _ = b.file(V.absp(s["file"]), s["layer"], "result", s["kind"])
            b.alias(s["key"], s["layer"], s["kind"], p, s["json_path"], hint=s.get("hint"),
                    description=s.get("description"))
        else:
            ins = [(b.file(V.absp(f), s["layer"], "result", s["kind"])[0], jp) for f, jp in s["inputs"]]
            b.compute(s["key"], s["layer"], s["kind"], s["op"], ins, hint=s.get("hint"), param=s.get("param"),
                      description=s.get("description"))
        if len(b.errors) > n0 or s["key"] not in b.entries:
            continue
        e = b.entries[s["key"]]
        if "crosscheck" in s:
            x = s["crosscheck"]
            px, _ = b.file(V.absp(x["file"]), s["layer"], "crosscheck", "checker")
            e["crosscheck"] = OrderedDict(file=str(px), md5=b.files[str(px)]["md5"], json_path=list(x["json_path"]),
                                          role=x["role"])
            if x.get("rel_tol"):
                e["crosscheck"]["rel_tol"] = x["rel_tol"]
            errs = check_entry(e)
            if errs:
                b.errors.append(f"R3 {s['key']}: {errs}")
                continue
        for f in ("item", "v3_original", "derived_by"):
            if f in s:
                e[f] = s[f]
        keys.append(s["key"])
    return keys


# ------------------------------------------------------------------------------------------- layer: R4 (spec data)
R4_SPEC = Path(__file__).resolve().parent / "r4_spec_v4.json"
R4_LAYERS = ("q1v4_r4", "expA_r4", "expC_r4", "expE_r4", "chk_r4", "v3ref_r4")
R4_FIELDS = R3_FIELDS | {"verified_by"}
R4_XC_FIELDS = {"file", "json_path", "op", "inputs", "param", "role", "rel_tol"}
R4_ANNOT_FIELDS = {"key", "verified_by", "item"}


def layer_R4(b, spec_path=None):
    """Registry batch R4 with R6-m1 (coordinator 2026-12-09): the entries and annotations of r4_spec_v4.json (data
    next to this file; absent -> nothing added). Entries: as in layer_R3 (an alias, file + json_path, or a
    computation, op + inputs [[file, json_path], ...] + param; no value typed in), each with a non-empty verified_by
    (the check that verified it: a checker recomputation, a cross-check, or the op's own test) and optionally a
    crosscheck, either one value {file, json_path, role[, rel_tol]} or a computation {op, inputs, param, role
    [, rel_tol]}, checked here and again by verify. Annotations: {key, verified_by, item} adds a verified_by record to
    an existing R3 key that has none (R6-m1); nothing else of an existing entry changes. Layers R4_LAYERS: expC_r4 /
    expE_r4 follow --C-verified / --E-verified, expA_r4 the expA rule, the others are true by the build rule.
    Returns (keys added, keys annotated)."""
    sp_ = Path(spec_path) if spec_path else R4_SPEC
    if not sp_.exists():
        return [], []
    spec = V.load_json(sp_)
    keys = []
    for s in spec.get("entries", []):
        bad = sorted(set(s) - R4_FIELDS)
        xbad = sorted(set(s.get("crosscheck") or {}) - R4_XC_FIELDS)
        vby = s.get("verified_by")
        if bad or xbad or s.get("layer") not in R4_LAYERS or ("op" in s) == ("file" in s) or \
                not (isinstance(vby, str) and vby.strip()):
            b.errors.append(f"R4 spec entry {s.get('key')!r}: unknown fields {bad + xbad}, a layer outside R4_LAYERS, "
                            f"not exactly one of 'file' / 'op', or no verified_by")
            continue
        n0 = len(b.errors)
        if "file" in s:
            p, _ = b.file(V.absp(s["file"]), s["layer"], "result", s["kind"])
            b.alias(s["key"], s["layer"], s["kind"], p, s["json_path"], hint=s.get("hint"),
                    description=s.get("description"))
        else:
            ins = [(b.file(V.absp(f), s["layer"], "result", s["kind"])[0], jp) for f, jp in s["inputs"]]
            b.compute(s["key"], s["layer"], s["kind"], s["op"], ins, hint=s.get("hint"), param=s.get("param"),
                      description=s.get("description"))
        if len(b.errors) > n0 or s["key"] not in b.entries:
            continue
        e = b.entries[s["key"]]
        if e["layer"] != s["layer"] or e.get("item") is not None:  # an existing key of the same source: refused
            b.errors.append(f"R4 {s['key']}: the key already exists (registry batches only add keys)")
            continue
        if "crosscheck" in s:
            x = s["crosscheck"]
            if ("op" in x) == ("file" in x) or not x.get("role"):
                b.errors.append(f"R4 {s['key']}: a crosscheck needs exactly one of 'file' / 'op', and a role")
                continue
            if "file" in x:
                px, _ = b.file(V.absp(x["file"]), s["layer"], "crosscheck", "checker")
                xc = OrderedDict(file=str(px), md5=b.files[str(px)]["md5"], json_path=list(x["json_path"]),
                                 role=x["role"])
            else:
                xins = [b.src(b.file(V.absp(f), s["layer"], "crosscheck", "checker")[0], jp) for f, jp in x["inputs"]]
                comp = OrderedDict(op=x["op"], inputs=xins)
                if x.get("param") is not None:
                    comp["param"] = x["param"]
                comp["formula"] = OP_FORMULA[x["op"]]
                xc = OrderedDict(computation=comp, role=x["role"])
            if x.get("rel_tol"):
                xc["rel_tol"] = x["rel_tol"]
            e["crosscheck"] = xc
            errs = check_entry(e)
            if errs:
                b.errors.append(f"R4 {s['key']}: {errs}")
                continue
        for f in ("item", "v3_original", "derived_by"):
            if f in s:
                e[f] = s[f]
        e["verified_by"] = vby
        keys.append(s["key"])
    annotated = []
    for a in spec.get("annotations", []):
        bad = sorted(set(a) - R4_ANNOT_FIELDS)
        e = b.entries.get(a.get("key"))
        vby = a.get("verified_by")
        if bad or e is None or not str(e.get("layer", "")).endswith("_r3") or "verified_by" in e or \
                not (isinstance(vby, str) and vby.strip()):
            b.errors.append(f"R4 annotation {a.get('key')!r}: unknown fields {bad}, not an existing R3 key, already "
                            f"carries a verified_by, or no verified_by")
            continue
        e["verified_by"] = vby
        annotated.append(a["key"])
    return keys, annotated


# ------------------------------------------------------------------------------------------- layer: E (expE)
def _e_key_parts(k):
    """'M1/A1/window_[50, 250]' -> ('M1', 'A1', 'window'); 'M1/A1_minus_B1/spatiotemporal' -> (.., 'spatiotemporal')."""
    parts = k.split("/")
    if len(parts) != 3:
        return None
    me, item, w = parts
    return me, item, ("window" if w.startswith("window") else w)


E_STATS_REAL_MD5 = "f66d62ff0ae1321855430f4cea7a1f09"   # stats_real.py as listed in group_e17.json provenance
E_SIDED_SOURCE = ("two-sided: the E cluster tests are stats_real.cluster_test_graph (stats_real.py md5 "
                  + E_STATS_REAL_MD5 + ", listed in group_e17.json provenance.v3_code_md5; docstring 'Two-sided "
                  "sign-flip cluster-mass test', FWER null = maximum |mass| over clusters of either sign); "
                  "group_e17.json threshold '|t| > t(0.975, N-1)'")


def e_sidedness(b, pg, g):
    """Sign-flip cluster p values of Exp E: p_test.sided = two (source recorded), min_p marked as a p value.
    Refuses unless the provenance of group_e17.json lists stats_real.py with the md5 whose docstring was read."""
    prov_md5 = ((g.get("provenance") or {}).get("v3_code_md5") or {}).get("stats_real.py")
    if prov_md5 != E_STATS_REAL_MD5 or "|t|" not in str(g.get("threshold", "")):
        if not b.real:   # test layers (DRYRUN): sidedness stays unknown, so their p values cannot render
            return
        b.errors.append(f"expE sidedness: group_e17.json provenance stats_real.py md5 {prov_md5} != "
                        f"{E_STATS_REAL_MD5} or threshold not two-sided: p values left without sidedness")
        return
    for key, e in b.entries.items():
        if e["layer"] != "expE":
            continue
        leaf = key.rsplit(".", 1)[-1]
        if e.get("p_value") and isinstance(e.get("p_test"), dict) and e["p_test"].get("sided") is None:
            e["p_test"] = dict(e["p_test"], sided="two", sided_source=E_SIDED_SOURCE)
        elif leaf == "min_p" and "computation" in e:
            jp = e["computation"]["inputs"][0]["json_path"]
            n_signs = g[jp[0]]["n_signs"]
            e["p_value"] = True
            e["p_test"] = {"n_signs": n_signs, "sided": "two", "sided_source": E_SIDED_SOURCE}


def layer_E(b, src_dir, kind="result", require_group=True, chk_dir=None):
    L = "expE"
    src_dir = Path(src_dir)
    pg = src_dir / "group_e17.json"
    if pg.exists():
        pg, g = b.generic(L, kind, "grp", pg)
        b.compute("expE.N", L, kind, "len", [(pg, ["subjects"])], hint="d")
        for k, v in g.items():
            if not isinstance(v, dict) or "clusters" not in v:
                continue
            kp = _e_key_parts(k)
            if not kp:
                continue
            pre = "expE.c4." + ".".join(V.sanitize_segment(x) for x in kp)
            if "n_significant_clusters" in v:
                b.alias(pre + ".n_sig", L, kind, pg, [k, "n_significant_clusters"], hint="d")
            b.compute(pre + ".n_clusters", L, kind, "len", [(pg, [k, "clusters"])], hint="d")
            for i, c in enumerate(v["clusters"][:10]):
                b.family(L, kind, f"{pre}.cluster{i}", pg, [k, "clusters", i])
        for me, rec in (g.get("c8") or {}).items():
            if not isinstance(rec, dict):
                continue
            for h, r in rec.items():
                if isinstance(r, dict):
                    b.family(L, kind, f"expE.c8.{V.sanitize_segment(me)}.{V.sanitize_segment(h)}", pg, ["c8", me, h],
                             rename={"ci95.lo": "ci_lo", "ci95.hi": "ci_hi"})
            if isinstance(rec.get("best"), str):
                b.alias(f"expE.c8.{V.sanitize_segment(me)}.best", L, kind, pg, ["c8", me, "best"])
        for qk, qv in (g.get("qc") or {}).items():
            if isinstance(qv, bool):
                b.alias(f"expE.qc.{V.sanitize_segment(qk)}", L, kind, pg, ["qc", qk])
        layer_E_extra(b, pg, g, src_dir, kind, chk_dir)
        e_sidedness(b, pg, g)
    elif require_group:
        raise SystemExit(f"layer E: group file missing: {pg}")
    for p in sorted(src_dir.glob("E*_e17.json")):
        s = p.name.split("_")[0]
        b.generic(L, kind, f"subj_{s}", p)
        b.family(L, kind, f"expE.subj.{s}", p.resolve(), ["meta"])


# =============================================================================================== build / verify
CHK_REAL_DIR = M / "checkers_local" / "CHK-REAL"   # local copies of CHK-REAL's files (import-checker)


# ------------------------------------------------------------------------------------------- layer: R5 (spec data)
R5_SPEC = Path(__file__).resolve().parent / "r5_spec_v4.json"
R5_LAYERS = ("real_r5",)
R5_FIELDS = R4_FIELDS | {"role", "replaces", "p_sided"}
# 'p_sided' (coordinator 2026-12-09): {"sided": "one" | "two", "source": <where the test's sidedness was read>} for an
# R5 p value whose file does not state its sidedness next to n_signs; set only on a p value with sided unknown.


def layer_R5(b, spec_path=None):
    """Registry batch R5 (E6/E7 MEG extension; PI decision and lead decision (b), 2026-12-09; EXEC-PIPE): the entries
    of r5_spec_v4.json (data next to this file; absent -> nothing added), all in layer real_r5 with keys real.*: the
    real-data values of the N = 14 tree (MEG sensor cohort with E6, E7) and of the frozen derive scripts re-run on it.
    Each entry is an alias (file + json_path) or a computation (op + inputs [[file, json_path], ...] + param), never a
    typed value; it names the old key it replaces ('replaces'; null for a value with no old key), carries a non-empty
    verified_by and optionally a role (copied from the old key) and a cross-check {file, json_path, role[, rel_tol]} or
    {op, inputs, param, role[, rel_tol]}, checked here and again by verify. Existing keys are never touched: an R5
    key that already exists is refused. Verified by the build rule (with the recorded verified_by). Returns the keys."""
    sp_ = Path(spec_path) if spec_path else R5_SPEC
    if not sp_.exists():
        return []
    spec = V.load_json(sp_)
    keys = []
    for s in spec.get("entries", []):
        bad = sorted(set(s) - R5_FIELDS)
        xbad = sorted(set(s.get("crosscheck") or {}) - R4_XC_FIELDS)
        vby = s.get("verified_by")
        if bad or xbad or s.get("layer") not in R5_LAYERS or ("op" in s) == ("file" in s) or "replaces" not in s or \
                not (isinstance(vby, str) and vby.strip()) or not str(s.get("key", "")).startswith("real."):
            b.errors.append(f"R5 spec entry {s.get('key')!r}: unknown fields {bad + xbad}, a layer outside R5_LAYERS, "
                            f"a key outside real.*, not exactly one of 'file' / 'op', no 'replaces' or no verified_by")
            continue
        if s["key"] in b.entries:
            b.errors.append(f"R5 {s['key']}: the key already exists (registry batches only add keys)")
            continue
        n0 = len(b.errors)
        if "file" in s:
            p, _ = b.file(V.absp(s["file"]), s["layer"], "result", s["kind"])
            b.alias(s["key"], s["layer"], s["kind"], p, s["json_path"], hint=s.get("hint"),
                    description=s.get("description"))
        else:
            ins = [(b.file(V.absp(f), s["layer"], "result", s["kind"])[0], jp) for f, jp in s["inputs"]]
            b.compute(s["key"], s["layer"], s["kind"], s["op"], ins, hint=s.get("hint"), param=s.get("param"),
                      description=s.get("description"))
        if len(b.errors) > n0 or s["key"] not in b.entries:
            continue
        e = b.entries[s["key"]]
        if "crosscheck" in s:
            x = s["crosscheck"]
            if ("op" in x) == ("file" in x) or not x.get("role"):
                b.errors.append(f"R5 {s['key']}: a crosscheck needs exactly one of 'file' / 'op', and a role")
                del b.entries[s["key"]]
                continue
            if "file" in x:
                px, _ = b.file(V.absp(x["file"]), s["layer"], "crosscheck", "checker")
                xc = OrderedDict(file=str(px), md5=b.files[str(px)]["md5"], json_path=list(x["json_path"]),
                                 role=x["role"])
            else:
                xins = [b.src(b.file(V.absp(f), s["layer"], "crosscheck", "checker")[0], jp) for f, jp in x["inputs"]]
                comp = OrderedDict(op=x["op"], inputs=xins)
                if x.get("param") is not None:
                    comp["param"] = x["param"]
                comp["formula"] = OP_FORMULA[x["op"]]
                xc = OrderedDict(computation=comp, role=x["role"])
            if x.get("rel_tol"):
                xc["rel_tol"] = x["rel_tol"]
            e["crosscheck"] = xc
            errs = check_entry(e)
            if errs:
                b.errors.append(f"R5 {s['key']}: {errs}")
                del b.entries[s["key"]]
                continue
        if "p_sided" in s:
            ps, pt = s["p_sided"], e.get("p_test")
            if not (isinstance(ps, dict) and ps.get("sided") in ("one", "two") and str(ps.get("source", "")).strip()
                    and e.get("p_value") and isinstance(pt, dict) and pt.get("sided") is None):
                b.errors.append(f"R5 {s['key']}: p_sided needs sided one/two and a source, on a p value whose "
                                f"sidedness is unknown")
                del b.entries[s["key"]]
                continue
            e["p_test"] = dict(pt, sided=ps["sided"], sided_source=ps["source"])
        for f in ("item", "derived_by", "role"):
            if f in s:
                e[f] = s[f]
        e["replaces"] = s["replaces"]
        e["verified_by"] = vby
        keys.append(s["key"])
    return keys


def build(out, with_A=False, with_E=False, A_verified=False, C_verified=False, E_verified=False,
          A_design_verified=False):
    prov = V.Prov(__file__)
    pm_before = V.protected_md5()
    b = Builder(real=True)
    layers = OrderedDict()
    layer_D(b)
    layers["q1v4"] = "built"
    layer_B(b)
    layers["expB"] = "built"
    layers["expA_design"] = ("built (frozen appendix values only: expA.design.* and, with --with-A, the null-block keys "
                             "expA.fwer.*.block*); " + (
        "verified (expA.design.*: CHK-SIM C4, lead W0 2026-12-08; see verified_by per entry)" if A_design_verified
        else "verified = false until the lead confirms these design values (then rebuild with --A-design-verified)"))
    layer_C(b)
    layers["expC"] = ("built; verified" if C_verified else "built; PROVISIONAL: verified = false while the "
                      "independent recomputation of Exp C runs (then rebuild with --C-verified)")
    if with_A:
        layer_A(b, Q2 / "results", kind="result", required=A_REQUIRED_REAL)
        chk = M / "sim" / "chk_sim" / "out"
        if (chk / "chk_res_fig3b.json").exists():
            layer_A_fig3(b, Q2 / "results" / "summary.json", chk)
        layers["expA"] = (("built; verified = true for keys whose values come only from " + ", ".join(A_VERIFIED_FILES)
                           + " (CHK-SIM recomputation passed, lead 2026-12-08); keys from QC_cache_gates.json, "
                           "QC_identity.json and unit_tests.json stay verified = false") if A_verified else
                          "built; PROVISIONAL: every expA.* key has verified = false until the independent "
                          "recomputation (CHK-SIM) passes and the lead says so (then rebuild with --A-verified)") + \
            ("; expA.fig3.* keyed to summary.json, each value cross-checked against CHK-SIM's chk_res_fig3b/3c.json"
             if (chk / "chk_res_fig3b.json").exists() else "") + \
            "; smoke_eval_timing.json is mirrored for provenance only and not registered"
    else:
        layers["expA"] = "OFF (flag --with-A not given; Experiment A results are not registered)"
    if with_E:
        layer_E(b, QR / "results" / "e17", kind="result", chk_dir=CHK_REAL_DIR if CHK_REAL_DIR.exists() else None)
        layers["expE"] = "built; verified" if E_verified else "built; PROVISIONAL: verified = false"
    else:
        layers["expE"] = "OFF (flag --with-E not given)"
    w0 = layer_W0(b, with_A=with_A, with_E=with_E)
    r3 = layer_R3(b)
    r4, r4_annot = layer_R4(b)
    r5 = layer_R5(b)
    layers["chk"] = ("built; verified (kind checker): values that exist only in an independent checker's output -- "
                     "CHK-SIM chk_res_compare.json (physics, P3 by site, JOINT|M2d null blocks) and CHK-FIG chk_maxwell.json "
                     "(head origin), chk_fig1d.json (GFP peak), chk_fig4c_midline.json (cluster sites by side); CHK-PIPE "
                     "eeg_block_confirm.json cross-checks the EEG Q1 validation blocks; all read from md5-checked local copies in results_remote/v4/checkers_local/ (W0 panel 2026-12-08)")
    layers["v3ref"] = ("built; verified: named keys for v3 result values that v4 cites (v3 Fig 2 maps: Fig 2e M2 peak "
                       "errors, cross-checked against CHK-FIG; v3 G3 report: 66/1,000 with its null blocks); v3 files "
                       "are read-only and their md5 equals the v3 base index")
    for L_ in R3_LAYERS:
        if any(e["layer"] == L_ for e in b.entries.values()):
            layers[L_] = ("built: registry batch R3 (lead 2026-12-09), the entries of local_integrity/code/r3_spec_v4.json"
                          "; verified by the build rule" + (" (with --C-verified / --E-verified)" if L_ in
                                                               ("expC_r3", "expE_r3") else ""))
    for L_ in R5_LAYERS:
        if any(e["layer"] == L_ for e in b.entries.values()):
            layers[L_] = ("built: registry batch R5 (E6/E7 MEG extension; PI and lead decision (b) 2026-12-09), the "
                          "entries of local_integrity/code/r5_spec_v4.json: real-data values of the N = 14 tree, each "
                          "naming the old key it replaces; verified by the build rule (verified_by per entry)")
    for L_ in R4_LAYERS:
        if any(e["layer"] == L_ for e in b.entries.values()):
            layers[L_] = ("built: registry batch R4 with R6-m1 (coordinator 2026-12-09), the entries of "
                          "local_integrity/code/r4_spec_v4.json; each entry records its verified_by; " +
                          ("verified with --C-verified / --E-verified" if L_ in ("expC_r4", "expE_r4") else
                           "verified by the expA rule (--A-verified and a recomputed source, or a cross-check "
                           "against a recomputed Exp A file)" if L_ == "expA_r4" else "verified by the build rule"))
    if b.errors:
        for e in b.errors[:50]:
            print("ERROR", e)
        raise SystemExit(f"registry build failed: {len(b.errors)} errors; nothing written")
    apply_verification(b, A_verified, C_verified, E_verified, A_design_verified)
    apply_roles(b)
    bi = V.BASE_INDEX
    reg = OrderedDict()
    reg["description"] = ("v4 number registry. Named v4 keys (q1v4.*, expB.*, expC.*, expA.design.*; expA.* and expE.* "
                          "only when built with --with-A / --with-E) plus a pointer to the v3 base index (v3 keys keep "
                          "working through it). Built by v4_numbers.py; see its docstring for the schema.")
    reg["schema"] = "v4-registry-1"
    reg["base_index"] = {"path": V.rel(bi), "md5": V.md5(bi) if bi.exists() else None}
    if bi.exists():
        bx = V.load_json(bi)
        reg["base_index"]["registries"] = {n: {"path": V.rel(r["path"]), "md5": r["md5"]}
                                             for n, r in bx["registries"].items()}
    reg["layers"] = OrderedDict()
    for L_, st in layers.items():
        keys = [k for k, e in b.entries.items() if e["layer"] == L_]
        reg["layers"][L_] = {"status": st, "n_keys": len(keys),
                             "n_alias_keys": sum(1 for k in keys if b.entries[k].get("alias_of") is not None or
                                                 b.entries[k].get("computation")),
                             "n_verified": sum(1 for k in keys if b.entries[k]["verified"]),
                             "files": b.layer_files.get(L_, [])}
    relativize(b)
    reg["path_base"] = ("registry paths are relative to the folder holding v3/ and v4/ ('v4/...' resolves to the v4 "
                        "tree in use, 'v3/...' to its v3 sibling); absolute paths are outside that folder")
    reg["files"] = b.files
    for L_ in reg["layers"]:
        reg["layers"][L_]["files"] = [V.rel(f) for f in reg["layers"][L_]["files"]]
    reg["w0_keys"] = {"what": "keys added or cross-checked for the W0 panel (lead 2026-12-08, rounds 1-2)",
                      "n": len(w0), "keys": w0}
    if r3:
        reg["r3_keys"] = {"what": "keys added by registry batch R3 (lead 2026-12-09)", "spec": V.rel(R3_SPEC),
                          "spec_md5": V.md5(R3_SPEC), "n": len(r3), "keys": r3}
        prov.add(R3_SPEC)
    if r4 or r4_annot:
        reg["r4_keys"] = {"what": "keys added by registry batch R4 with R6-m1 (coordinator 2026-12-09); annotations add "
                                  "a verified_by record to existing keys and change nothing else",
                          "spec": V.rel(R4_SPEC), "spec_md5": V.md5(R4_SPEC), "n": len(r4), "keys": r4,
                          "annotated": r4_annot}
        prov.add(R4_SPEC)
    if r5:
        reg["r5_keys"] = {"what": "keys added by registry batch R5 (E6/E7 MEG extension, 2026-12-09): the real-data values "
                                  "of the N = 14 tree; the old keys stay in the registry unchanged",
                          "spec": V.rel(R5_SPEC), "spec_md5": V.md5(R5_SPEC), "n": len(r5), "keys": r5}
        prov.add(R5_SPEC)
    reg["n_entries"] = len(b.entries)
    reg["entries"] = b.entries
    for f in b.files:
        prov.add(V.absp(f))
    reg["provenance"] = prov.block(extra_code=V.seeded_code_files())
    reg["protected_registry_md5"] = {"before": pm_before, "after": V.protected_md5()}
    if reg["protected_registry_md5"]["after"] != V.PROTECTED_MD5:
        raise SystemExit("protected v3 registry md5 changed -- STOP")
    V.dump_json(reg, out)
    return reg


def check_entry(e):
    """Errors for one entry: missing file, stale md5, value differing from its file."""
    errs = []
    srcs = [e["source"]] if "source" in e else list(e["computation"]["inputs"])
    for s in srcs:
        p = V.absp(s["file"])
        if not p.exists():
            errs.append(f"source file missing: {p}")
            continue
        cur = V.md5(p)
        if cur != s["md5"]:
            errs.append(f"stale source md5: {p} is {cur}, registry has {s['md5']}")
    if errs:
        return errs
    try:
        if "source" in e:
            v = V.get_list_path(V.load_cached(V.absp(e["source"]["file"])), e["source"]["json_path"])
        else:
            v = compute_value(e["computation"])
    except Exception as ex:  # noqa: BLE001
        return [f"cannot re-read the value: {ex}"]
    if type(v) is not type(e["value"]) and not (V.is_number(v) and V.is_number(e["value"]) and
                                               not isinstance(v, bool) and not isinstance(e["value"], bool)):
        errs.append(f"value type differs from its file: registry {e['value']!r}, file {v!r}")
    elif v != e["value"]:
        errs.append(f"value differs from its file: registry {e['value']!r}, file {v!r}")
    xc = e.get("crosscheck")
    if xc and not errs:  # an independent file (e.g. CHK-SIM's table) that must hold the same value
        # either one value {file, md5, json_path} or a computation over independent files {computation}
        xin = xc["computation"]["inputs"] if "computation" in xc else [xc]
        for i in xin:
            p = V.absp(i["file"])
            if not p.exists():
                errs.append(f"cross-check file missing: {p}")
            elif V.md5(p) != i["md5"]:
                errs.append(f"stale cross-check md5: {p}")
        if not errs:
            try:
                w = compute_value(xc["computation"]) if "computation" in xc else \
                    V.get_list_path(V.load_cached(V.absp(xc["file"])), xc["json_path"])
            except Exception as ex:  # noqa: BLE001
                return [f"cannot re-read the cross-check value: {ex}"]
            tol = xc.get("rel_tol")
            same = (abs(w - e["value"]) <= tol * max(abs(w), abs(e["value"]))) if tol else w == e["value"]
            if not same:
                errs.append(f"cross-check differs: registry {e['value']!r}, {Path(xin[0]['file']).name} {w!r}")
    return errs


def import_checker(src, manifest, label, names, expect_md5=None, report=None):
    """Copy named checker files into results_remote/v4/checkers_local/<label>/ (the registry may not read scratch
    paths). Each file's md5 must equal its line in the checker's manifest ('<md5>  <name>' lines). A checker that
    wrote no manifest for a file: give manifest None and the expected md5 per file (expect_md5 {name: md5}, e.g. the
    md5 the lead or the checker's report quotes); the copy record says so. report: the checker's report (path and
    md5 recorded). COPY_MANIFEST.json keeps the records of earlier imports into the same label."""
    if not re.match(r"^[A-Z][A-Z0-9-]*$", label):
        raise SystemExit("label must look like CHK-REAL")
    rec = {}
    if manifest:
        for line in Path(manifest).read_text().splitlines():
            parts = line.split()
            if len(parts) == 2:
                rec[Path(parts[1]).name] = parts[0]
    for n, m in (expect_md5 or {}).items():
        if n in rec and rec[n] != m:
            raise SystemExit(f"{n}: expected md5 {m} differs from the manifest {rec[n]}")
        rec.setdefault(n, m)
    dst = M / "checkers_local" / label
    V.assert_v4_output(dst / "x")
    dst.mkdir(parents=True, exist_ok=True)
    cm = dst / "COPY_MANIFEST.json"
    old = V.load_json(cm) if cm.exists() else None
    out = {"what": f"local copies of {label} result files (md5 = the checker's manifest, or the expected md5 given "
                   f"at import when the checker wrote no manifest for the file)", "imports": [], "files": []}
    if old:
        out["imports"] = old.get("imports") or [{k: old.get(k) for k in ("src", "manifest", "manifest_md5", "utc",
                                                                           "script", "script_md5")}]
        out["files"] = list(old.get("files") or [])
    imp = {"src": str(src), "manifest": str(manifest) if manifest else None,
           "manifest_md5": V.md5(manifest) if manifest else None,
           "expected_md5_given": dict(expect_md5 or {}) or None,
           "report": str(report) if report else None, "report_md5": V.md5(report) if report else None,
           "utc": V.utc_now(), "script": str(Path(__file__).resolve()), "script_md5": V.md5(__file__),
           "names": list(names)}
    out["imports"].append(imp)
    for n in names:
        sp_ = Path(src) / n
        m = V.md5(sp_)
        if rec.get(n) != m:
            raise SystemExit(f"{n}: md5 {m} != manifest/expected {rec.get(n)}")
        tmp = dst / (n + ".part")
        tmp.write_bytes(sp_.read_bytes())
        if V.md5(tmp) != m:
            raise SystemExit(f"{n}: copy md5 differs")
        tmp.replace(dst / n)
        out["files"] = [f for f in out["files"] if f["name"] != n]
        out["files"].append({"name": n, "md5": m, "src": str(sp_), "dst": str(dst / n),
                             "md5_basis": "checker manifest" if (manifest and n in rec and n not in (expect_md5 or {}))
                             else "expected md5 given at import (no checker manifest lists this file)",
                             "report": imp["report"], "report_md5": imp["report_md5"]})
    V.dump_json(out, cm)
    return out


def resolve_named(key, reg, allow_test_kinds=False, allow_unverified=False):
    """Render-time lookup of a named v4 key: returns the entry; raises TokenError on any rule break."""
    if not V.V4_KEY_RE.match(key):
        raise V.TokenError(f"malformed v4 key {key!r}")
    e = reg["entries"].get(key)
    if e is None:
        raise V.TokenError(f"unknown key {key!r}: not in the v4 registry")
    kind = e.get("kind")
    if not isinstance(kind, str):
        raise V.TokenError(f"key {key!r} has no kind: refused")
    if kind not in V.REAL_KINDS and not (allow_test_kinds and kind in V.TEST_KINDS):
        raise V.TokenError(f"key {key!r} has kind {kind!r}: only {', '.join(V.REAL_KINDS)} entries reach a manuscript")
    if e.get("verified") is not True and not allow_unverified:
        raise V.TokenError(f"key {key!r} is provisional (verified: {e.get('verified')!r}; only verified: true renders)")
    errs = check_entry(e)
    if errs:
        raise V.TokenError(f"key {key!r}: " + "; ".join(errs))
    return e


def check_meta(e, allow_test_kinds=False):
    """Structural errors of one entry: kind in the allowlist (exact), verified a bool, an unverified entry with a
    reason."""
    errs = []
    kind = e.get("kind")
    if not isinstance(kind, str) or (kind not in V.REAL_KINDS and not (allow_test_kinds and kind in V.TEST_KINDS)):
        errs.append(f"kind {kind!r} not in the allowlist {V.REAL_KINDS}")
    if not isinstance(e.get("verified"), bool):
        errs.append(f"verified {e.get('verified')!r} is not a bool")
    elif e["verified"] is False and not (isinstance(e.get("unverified_reason"), str) and e["unverified_reason"].strip()):
        errs.append("unverified entry without an unverified_reason")
    return errs


REGISTRY_LEVEL = "<registry>"


def check_derived(k, e, flags):
    """fix round 2, m5: the verified flag (and verified_by) must be what the build rule gives for this entry under the
    registry's build flags -- a flag flipped by hand, or a verify_rule key without its cross-check, fails."""
    if not isinstance(e.get("verified"), bool):
        return []  # check_meta reports it
    if not isinstance(e.get("layer"), str):
        return ["no layer: the verified flag cannot be re-derived"]
    try:
        want, why, vby = derive_verified(k, e, **flags)
    except (KeyError, TypeError) as ex:
        return [f"the verified flag cannot be re-derived: {type(ex).__name__} {ex}"]
    errs = []
    if e["verified"] is not want:
        errs.append(f"verified {e['verified']} differs from the build rule ({want}"
                    + (f": {why}" if why else "") + "): a flag changed by hand, or a cross-check missing")
    if want and vby is not None and e.get("verified_by") != vby:
        errs.append("verified_by differs from the record the build rule writes")
    return errs


def verify(reg_path, allow_test_kinds=None):
    """check_meta + check_entry for every entry and, for a built registry (build record in its provenance), the
    verified flag re-derived from the build rule (check_derived). A registry without a build record that is not a
    test registry fails as a whole (key '<registry>'). Test kinds are admitted only in a test registry (label SMOKE,
    DRYRUN or TEST) unless allow_test_kinds says otherwise."""
    reg = V.load_json(reg_path)
    if allow_test_kinds is None:
        allow_test_kinds = reg.get("label") in V.TEST_KINDS
    flags = build_flags(reg)
    bad = {}
    if flags is None and reg.get("label") not in V.TEST_KINDS:
        bad[REGISTRY_LEVEL] = ["no build record (provenance argv 'v4_numbers.py build ...'): the verified flags "
                               "cannot be re-derived"]
    for k, e in reg["entries"].items():
        errs = check_meta(e, allow_test_kinds) + check_entry(e)
        if flags is not None:
            errs += check_derived(k, e, flags)
        if errs:
            bad[k] = errs
    return reg, bad


def relativize(b):
    """Registry paths relative to ROOT (V.rel) in entries and the file table, so a copy of the tree resolves them.
    Builders share input dicts between entries (e.g. one cross-check attached to two keys): each dict is converted
    once (V.rel of an already relative path would be read against the working directory)."""
    seen = set()

    def fix(d):
        if id(d) in seen:
            return
        seen.add(id(d))
        if isinstance(d, dict):
            if "file" in d and isinstance(d["file"], str):
                d["file"] = V.rel(d["file"])
            for v in d.values():
                fix(v)
        elif isinstance(d, list):
            for v in d:
                fix(v)
    for e in b.entries.values():
        for f in ("source", "computation", "crosscheck"):
            if f in e:
                fix(e[f])
    b.files = OrderedDict((V.rel(f), r) for f, r in b.files.items())


def pin(reg_path):
    """Pin the registry: after a build has been verified, record its md5 in registry_pin_v4.json (the resolver and
    the renderer refuse any other registry file)."""
    reg, bad = verify(reg_path)
    if bad:
        raise SystemExit(f"not pinned: {len(bad)} entries fail verify (first: {next(iter(bad.items()))})")
    if reg.get("label") in V.TEST_KINDS or build_flags(reg) is None:
        raise SystemExit("not pinned: only a built registry (no test label, build record in its provenance) is pinned")
    rec = OrderedDict(what="pinned v4 numbers registry: resolve_v4 / render_v4 / export / assembly accept only this md5",
                      registry=V.rel(reg_path), md5=V.md5(reg_path), n_entries=reg["n_entries"], pinned_utc=V.utc_now(),
                      protected_registry_md5=V.protected_md5(), script=V.rel(__file__), script_md5=V.md5(__file__))
    V.dump_json(rec, V.REGISTRY_PIN)
    return rec


def test_layer(which, src, label, out):
    prov = V.Prov(__file__)
    if label not in V.TEST_KINDS:
        raise SystemExit("label must be SMOKE, DRYRUN or TEST")
    b = Builder(real=False)
    if which == "A":
        layer_A(b, src, kind=label, required=("thr", "pred"))
    else:
        layer_E(b, src, kind=label, require_group=False)
    if b.errors:
        for e in b.errors[:50]:
            print("ERROR", e)
        raise SystemExit(f"test layer failed: {len(b.errors)} errors")
    for e in b.entries.values():  # test values are never verified (render needs --allow-test-kinds AND --allow-unverified)
        e["verified"] = False
        e["unverified_reason"] = f"TEST-ONLY layer ({label} outputs): never verified, never a manuscript source"
    relativize(b)
    reg = OrderedDict(description=f"TEST-ONLY layer {which} extracted from {label} outputs. Never a manuscript source: "
                                  f"every entry has kind {label}; the renderer refuses these kinds.",
                      schema="v4-registry-1", label=label, layers={f"exp{which}": {"status": f"{label} test",
                                                                                     "n_keys": len(b.entries)}},
                      files=b.files, n_entries=len(b.entries), entries=b.entries)
    for f in b.files:
        prov.add(f)
    reg["provenance"] = prov.block()
    V.dump_json(reg, out)
    return reg


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sp = ap.add_subparsers(dest="cmd", required=True)
    a = sp.add_parser("base-index")
    a.add_argument("--out", default=str(V.BASE_INDEX))
    a = sp.add_parser("build")
    a.add_argument("--with-A", action="store_true")
    a.add_argument("--with-E", action="store_true")
    a.add_argument("--A-verified", action="store_true", help="only after the lead confirms the A recomputation")
    a.add_argument("--C-verified", action="store_true", help="only after the lead confirms the C recomputation")
    a.add_argument("--E-verified", action="store_true", help="only after the lead confirms the E recomputation")
    a.add_argument("--A-design-verified", action="store_true", help="only after the lead confirms the A design values")
    a.add_argument("--out", default=str(V.REGISTRY_V4))
    a = sp.add_parser("import-checker", help="copy a checker's local result files into the v4 tree (md5 vs its manifest)")
    a.add_argument("--src", required=True)
    a.add_argument("--manifest", required=True, help="md5 manifest written by the checker ('<md5>  <name>' lines), "
                                                     "or 'none' when the checker wrote none (then give --expect-md5)")
    a.add_argument("--label", required=True)
    a.add_argument("--expect-md5", action="append", default=[], metavar="NAME=MD5",
                   help="expected md5 of a file no checker manifest lists")
    a.add_argument("--report", help="the checker's report that cites the files (path and md5 recorded)")
    a.add_argument("files", nargs="+")
    a = sp.add_parser("verify")
    a.add_argument("--registry", default=str(V.REGISTRY_V4))
    a = sp.add_parser("pin", help="record the md5 of a verified registry in registry_pin_v4.json")
    a.add_argument("--registry", default=str(V.REGISTRY_V4))
    a = sp.add_parser("test-layer")
    a.add_argument("which", choices=["A", "E"])
    a.add_argument("--src", required=True)
    a.add_argument("--label", required=True, choices=list(V.TEST_KINDS))
    a.add_argument("--out", required=True)
    a = sp.add_parser("keys")
    a.add_argument("--registry", default=str(V.REGISTRY_V4))
    a.add_argument("--prefix", default="")
    args = ap.parse_args()
    if args.cmd == "base-index":
        V.assert_v4_output(args.out)
        idx = build_base_index(args.out)
        print(json.dumps({n: {"n_entries": r["n_entries"], "n_files": r["n_files"], "md5": r["md5"]}
                          for n, r in idx["registries"].items()}, indent=1))
    elif args.cmd == "build":
        V.assert_v4_output(args.out)
        reg = build(args.out, args.with_A, args.with_E, args.A_verified, args.C_verified, args.E_verified,
                    args.A_design_verified)
        print(json.dumps({"n_entries": reg["n_entries"],
                          "layers": {k: {"status": v["status"], "n_keys": v["n_keys"], "n_alias_or_computed": v["n_alias_keys"],
                                         "n_verified": v["n_verified"]}
                                     for k, v in reg["layers"].items()},
                          "protected_registry_md5": reg["protected_registry_md5"]}, indent=1))
    elif args.cmd == "pin":
        print(json.dumps(pin(args.registry), indent=1))
    elif args.cmd == "verify":
        reg, bad = verify(args.registry)
        print(json.dumps({"registry": args.registry, "n_entries": reg["n_entries"], "n_failed": len(bad),
                          "failed": dict(list(bad.items())[:20])}, indent=1))
        sys.exit(1 if bad else 0)
    elif args.cmd == "test-layer":
        V.assert_v4_output(args.out)
        reg = test_layer(args.which, args.src, args.label, args.out)
        print(json.dumps({"n_entries": reg["n_entries"], "label": args.label, "out": args.out}, indent=1))
    elif args.cmd == "import-checker":
        exp = dict(x.split("=", 1) for x in args.expect_md5)
        man = None if args.manifest.lower() == "none" else args.manifest
        if man is None and not exp:
            raise SystemExit("--manifest none needs --expect-md5 NAME=MD5 for every file")
        print(json.dumps(import_checker(args.src, man, args.label, args.files, exp, args.report), indent=1))
    elif args.cmd == "keys":
        reg = V.load_json(args.registry)
        ks = [k for k in reg["entries"] if k.startswith(args.prefix)]
        for k in ks:
            e = reg["entries"][k]
            print(k, "=", e["value"], "|", e.get("fmt_hint"))


if __name__ == "__main__":
    main()
