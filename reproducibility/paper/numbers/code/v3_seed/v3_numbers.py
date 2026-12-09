"""v3_numbers.py -- key-based number registry for the v3 manuscript (spec 7; REVIEW_A_G3 6).

Writers never type result numbers. They write tokens:
  {{num:<file relative to v3/>:<json/path>|<fmt>}}    a value from a v3 result file
  {{cfg:<json/path>|<fmt>}}                            a design value from config_A.json ('|<fmt>' optional
                                                       for integers)
<fmt> (exactly one of):
  .Nf / +.Nf / ,.Nf   fixed point with N decimals ('+' forces a sign, ',' groups thousands)
  d / ,d              integer (the value must be integral)
  .N%                 value x 100 with N decimals and a % sign
  sciN                mantissa with N decimals x 10 with a Unicode-superscript exponent ('2.3 × 10⁻⁶')
Negative numbers are always rendered with U+2212 (−), never '-'.

The registry is built only from v3 result files (default root v3/results_remote, JSON and CSV) and
config_A.json. Refused, and never registered: anything under the v2 results/ or scripts/ folders, any file
whose name starts with 'v2_', and any (file, field) that build_registry.TAINT_RULES marks as typed in.
A file whose provenance lists an input under the v2 results/ folder is registered as kind 'v2_exploratory'
(spec 7 rule d: usable only in a paragraph that carries the label 'v2 exploratory').

Usage:
  python v3_numbers.py [--root V3] [--results-root DIR ...] [--config PATH] [--out PATH]
  python v3_numbers.py --selftest
"""
import argparse
import csv
import json
import math
import re
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _common as C  # noqa: E402
from build_registry import TAINT_RULES  # noqa: E402

V3 = C.ROOT / "v3"
DEFAULT_RESULT_ROOTS = ("results_remote",)
DEFAULT_CONFIG = C.OUT / "config_A.json"
REGISTRY_V3 = C.OUT / "numbers_registry_v3.json"
MINUS = "−"
TOKEN_RE = re.compile(r"\{\{(num|cfg):([^|{}]+?)(?:\|([^{}]*?))?\}\}")
FMT_RE = re.compile(r"^(?:(?P<plus>\+)?(?P<fc>,)?\.(?P<fd>\d)f|(?P<dc>,)?d|\.(?P<pd>\d)%|sci(?P<sd>\d))$")
SUP = str.maketrans("0123456789-", "⁰¹²³⁴⁵⁶⁷⁸⁹⁻")  # lint: quote (digit-to-superscript map)
V2_LABEL = re.compile(r"v2[ -]exploratory", re.I)
SKIP_KEYS = {"provenance", "_description", "_origin", "origin", "md5", "file_md5"}


class TokenError(ValueError):
    pass


def fmt_value(v, fmt):
    """Deterministic rendering of one value. Raises TokenError on a bad format or value."""
    if v is None or isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        raise TokenError(f"value {v!r} is not a finite number")
    m = FMT_RE.match(fmt or "")
    if not m:
        raise TokenError(f"format {fmt!r} not allowed (use .Nf, +.Nf, ,.Nf, d, ,d, .N%, sciN)")
    if m.group("fd") is not None:
        s = format(v, ("+" if m.group("plus") else "") + ("," if m.group("fc") else "") + "." + m.group("fd") + "f")
    elif fmt.endswith("d"):
        if float(v) != int(v):
            raise TokenError(f"format {fmt!r} needs an integral value, got {v!r}")
        s = format(int(v), "," if m.group("dc") else "d")
    elif m.group("pd") is not None:
        s = format(v * 100, "." + m.group("pd") + "f") + "%"  # lint: param (percent scale)
    else:
        nd = int(m.group("sd"))
        if v == 0:
            raise TokenError("sci format of 0")
        e = int(math.floor(math.log10(abs(v))))
        mant = round(v / 10 ** e, nd)
        if abs(mant) >= 10:  # rounding carried into the next decade
            e, mant = e + 1, round(v / 10 ** (e + 1), nd)
        s = format(mant, "." + str(nd) + "f") + " × 10" + str(e).translate(SUP)  # lint: quote (rendered 'x 10' of sci format)
    if s.startswith("-"):
        s = MINUS + s[1:]
    if re.fullmatch(r"[" + MINUS + r"+]?0(\.0+)?%?", s) and v != 0:
        raise TokenError(f"value {v!r} renders as {s!r}: choose more decimals or sci")
    return s


def refusal(path, field=""):
    """Reason a file/field may not back a v3 number, or None."""
    p = Path(path).resolve()
    for bad in (C.RESULTS, C.SCRIPTS_V2):
        try:
            p.relative_to(bad.resolve())
            return f"under the v2 folder {bad}"
        except ValueError:
            pass
    if p.name.startswith("v2_"):
        return "v2 file name"
    for frx, krx, taint, why, _ in TAINT_RULES:
        if re.search(frx, p.name) and re.search(krx, field):
            return f"tainted: {taint} ({why})"
    return None


def _v2_inputs(obj):
    prov = obj.get("provenance") if isinstance(obj, dict) else None
    ins = (prov or {}).get("inputs") or {}
    res = str(C.RESULTS.resolve())
    return sorted(k for k in ins if str(k).startswith(res + "/"))


def _flatten(obj, path, out):
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in SKIP_KEYS:
                continue
            _flatten(v, f"{path}/{k}" if path else str(k), out)
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _flatten(v, f"{path}/{i}" if path else str(i), out)
    elif isinstance(obj, (int, float)) and not isinstance(obj, bool) and math.isfinite(obj):
        out.append((path, obj))


def _load(path):
    path = Path(path)
    if path.suffix == ".json":
        with open(path) as f:
            return json.load(f)
    if path.suffix == ".csv":
        with open(path, newline="") as f:
            rows = list(csv.DictReader(f))
        for r in rows:
            for k, v in r.items():
                try:
                    r[k] = float(v) if re.search(r"[.eE]|nan|inf", v) else int(v)
                except (TypeError, ValueError):
                    pass
        return rows
    raise TokenError(f"unsupported result file type {path.suffix}")


def resolve(key, root=V3, config=DEFAULT_CONFIG):
    """Re-read a key from the CURRENT file: returns dict(value, file, json_path, file_md5)."""
    kind, _, rest = key.partition(":")
    if kind == "cfg":
        f, jp = Path(config), rest
    elif kind == "num":
        rel, sep, jp = rest.rpartition(":")
        if not sep:
            raise TokenError(f"num key {key!r} needs '<file>:<json/path>'")
        f = (Path(root) / rel).resolve()
        if not str(f).startswith(str(Path(root).resolve()) + "/"):
            raise TokenError(f"key {key!r} points outside the v3 root")
    else:
        raise TokenError(f"unknown token kind in {key!r}")
    why = refusal(f, jp)
    if why:
        raise TokenError(f"refused key {key!r}: {why}")
    if not f.exists():
        raise TokenError(f"file of key {key!r} not found: {f}")
    try:
        v = C.get_path(_load(f), jp)
    except (KeyError, IndexError, ValueError, TypeError):
        raise TokenError(f"json path of key {key!r} not found in {f}")
    return {"value": v, "file": str(f), "json_path": jp, "file_md5": C.md5(f)}


def build(root=V3, result_roots=DEFAULT_RESULT_ROOTS, config=DEFAULT_CONFIG):
    root = Path(root)
    ents, files, refused = {}, {}, []
    cands = []
    for rr in result_roots:
        d = root / rr
        if d.exists():
            cands += sorted(p for p in d.rglob("*") if p.suffix in (".json", ".csv") and p.is_file())
    for p in cands:
        why = refusal(p)
        if why:
            refused.append({"file": str(p), "reason": why})
            continue
        try:
            obj = _load(p)
        except (ValueError, TokenError) as e:
            refused.append({"file": str(p), "reason": f"unreadable: {e}"})
            continue
        provsrc = p
        if not isinstance(obj, dict):  # CSV: provenance lives in a sibling <stem>.json / <stem>.provenance.json
            sib = [q for q in (p.with_suffix(".json"), p.with_suffix(".provenance.json")) if q.exists()]
            provsrc = sib[0] if sib else None
        pobj = obj if provsrc == p else (_load(provsrc) if provsrc else {})
        v2in = _v2_inputs(pobj) if isinstance(pobj, dict) else []
        kind = "v2_exploratory" if v2in else "result"
        md = C.md5(p)
        files[str(p)] = {"md5": md, "kind": kind, "v2_inputs": v2in,
                         "provenance_from": str(provsrc) if provsrc else None,
                         "has_provenance": bool(isinstance(pobj, dict) and pobj.get("provenance"))}
        leaves = []
        _flatten(obj, "", leaves)
        rel = str(p.relative_to(root))
        for jp, v in leaves:
            if refusal(p, jp):
                continue
            ents[f"num:{rel}:{jp}"] = {"file": str(p), "json_path": jp, "value": v, "file_md5": md, "kind": kind,
                                       "has_provenance": files[str(p)]["has_provenance"]}
    if Path(config).exists():
        md = C.md5(config)
        files[str(Path(config).resolve())] = {"md5": md, "kind": "design", "v2_inputs": []}
        leaves = []
        _flatten(_load(config), "", leaves)
        for jp, v in leaves:
            ents[f"cfg:{jp}"] = {"file": str(Path(config).resolve()), "json_path": jp, "value": v, "file_md5": md,
                                 "kind": "design"}
    return {"description": "v3 key registry: only v3 result files + config_A.json (spec 7). Keys: "
                           "'num:<file relative to v3/>:<json/path>' and 'cfg:<json/path>'.",
            "root": str(root), "result_roots": list(result_roots), "config": str(config),
            "n_entries": len(ents), "files": files, "refused_files": refused, "entries": ents}


def load_registry(path=REGISTRY_V3):
    with open(path) as f:
        return json.load(f)


# ---------------------------------------------------------------------------
def selftest():
    fails = []
    cases = [(-0.05712, ".3f", MINUS + "0.057"), (2.3e-6, "sci1", "2.3 × 10⁻⁶"), (2016, ",d", "2,016"),
             (0.361, ".1%", "36.1%"), (0.5, "+.2f", "+0.50"), (-1234.5, ",.1f", MINUS + "1,234.5"),
             (9.96e-5, "sci1", "1.0 × 10⁻⁴"), (-3.2e-3, "sci2", MINUS + "3.20 × 10⁻³")]
    for v, f, want in cases:
        try:
            got = fmt_value(v, f)
        except TokenError as e:
            got = f"error {e}"
        if got != want:
            fails.append({"value": v, "fmt": f, "got": got, "want": want})
    for v, f in ((2.5, "d"), (0.0001, ".2f"), (1.0, ".3e"), (True, ".1f"), (float("nan"), ".1f")):
        try:
            fmt_value(v, f)
            fails.append({"value": v, "fmt": f, "want": "TokenError"})
        except TokenError:
            pass
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        (root / "results_remote" / "real").mkdir(parents=True)
        json.dump({"a": {"rho": -0.05712, "flag": True, "name": "x"}, "provenance": {"inputs": {}}},
                  open(root / "results_remote" / "real" / "demo.json", "w"))
        json.dump({"a": 1.0, "provenance": {"inputs": {str(C.RESULTS.resolve() / "x.json"): "0"}}},
                  open(root / "results_remote" / "real" / "remap.json", "w"))
        json.dump({"b": 98.06}, open(root / "results_remote" / "real" / "v2_12_reviewer_robustness_controls.json", "w"))
        json.dump({"stats": {"alpha": 0.05}}, open(root / "cfg.json", "w"))
        reg = build(root, ("results_remote",), root / "cfg.json")
        e = reg["entries"]
        if set(e) != {"num:results_remote/real/demo.json:a/rho", "num:results_remote/real/remap.json:a",
                      "cfg:stats/alpha"}:
            fails.append({"registry_keys": sorted(e)})
        if e.get("num:results_remote/real/remap.json:a", {}).get("kind") != "v2_exploratory":
            fails.append("v2_exploratory kind")
        if len(reg["refused_files"]) != 1:
            fails.append("v2_ file refusal")
        r = resolve("num:results_remote/real/demo.json:a/rho", root, root / "cfg.json")
        if r["value"] != -0.05712:
            fails.append("resolve")
        for bad in ("num:results_remote/real/v2_12_reviewer_robustness_controls.json:b",
                    "num:../../x.json:a", "num:results_remote/real/demo.json:a/zzz"):
            try:
                resolve(bad, root, root / "cfg.json")
                fails.append({"should_refuse": bad})
            except TokenError:
                pass
    print(json.dumps({"selftest": "PASS" if not fails else "FAIL", "failures": fails}, ensure_ascii=False))
    return not fails


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(V3))
    ap.add_argument("--results-root", action="append")
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--out", default=str(REGISTRY_V3))
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        sys.exit(0 if selftest() else 1)
    prov = C.Provenance(__file__)
    reg = build(a.root, tuple(a.results_root or DEFAULT_RESULT_ROOTS), a.config)
    for f in reg["files"]:
        prov.add_input(f)
    reg["provenance"] = prov.block()
    C.dump_json(reg, a.out)
    print(json.dumps({"n_entries": reg["n_entries"], "n_files": len(reg["files"]),
                      "n_refused": len(reg["refused_files"])}))


if __name__ == "__main__":
    main()
