"""v4common.py -- shared helpers for the v4 number registry, renderer, lint, assembler and change log (EXEC-PIPE).

Standard library only (Python 3.9 compatible). Every v4 tool imports this module first:
  * it switches off byte-code writing (no __pycache__ appears in the v3 tree when v3 code is imported);
  * it imports the v3 W-A tooling (v3_numbers, _common) from the md5-checked SEEDED copies in
    v4/local_integrity/code/v3_seed/, never from the v3 tree, and refuses to run if a seeded copy differs from
    its v3 original;
  * it refuses any output path outside v4/ (the v3 tree, the v2 documents and the protected registry are
    read-only for every v4 tool).
"""
import sys
sys.dont_write_bytecode = True

import ast  # noqa: E402
import datetime  # noqa: E402
import gzip  # noqa: E402
import types  # noqa: E402
from decimal import Decimal, ROUND_HALF_UP  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import os  # noqa: E402
import platform  # noqa: E402
import re  # noqa: E402
from pathlib import Path  # noqa: E402

# The v4 tree is the folder two levels above this file (a copy of the tree is self-rooted), unless V4_ROOT names
# another one (tools also take --root, which sets V4_ROOT before this module is imported). v3 is the sibling folder
# 'v3' unless V3_ROOT names it. Registry source paths are stored relative to ROOT (the folder holding v3/ and v4/).
L4 = Path(os.environ.get("V4_ROOT") or Path(__file__).resolve().parents[2]).absolute()
L3 = Path(os.environ.get("V3_ROOT") or (L4.parent / "v3")).absolute()
ROOT = L4.parent
CODE4 = L4 / "local_integrity" / "code"
SEED_CODE = CODE4 / "v3_seed"
MIRROR = L4 / "results_remote" / "v4"
PROTECTED_REGISTRY = L3 / "local_integrity" / "numbers_registry_v3.json"
PROTECTED_MD5 = "8c89ae07eafadb6b79c88ade13ec899a"
REGISTRY_V4 = L4 / "local_integrity" / "numbers_registry_v4.json"
BASE_INDEX = L4 / "local_integrity" / "v3_base_index.json.gz"

# chk.*   values that exist only in an independent checker's output (kind 'checker'; local md5-checked copies under
#         results_remote/v4/checkers_local/<LABEL>/), e.g. CHK-SIM physics and CHK-FIG head positions;
# v3ref.* named keys for v3 result values that v4 text cites (v3 files under v3/results_remote/, read-only).
# meta.*  neutral keys for values that belong to no experiment (lead R3 decision (c)): meta.software.<stack>.<package>
#         (e.g. meta.software.figure.matlab) and meta.display.<figure>.<setting>; layer meta_r3, verified like chk.
# "real": registry batch R5 (E6/E7 MEG extension, EXEC-PIPE 2026-12-09): real-data values of the N = 14 tree
V4_PREFIXES = ("q1v4", "expA", "expB", "expC", "expE", "chk", "v3ref", "meta", "real")
V4_KEY_RE = re.compile(r"^(?:q1v4|expA|expB|expC|expE|chk|v3ref|meta|real)(?:\.[A-Za-z0-9_+~-]+)+$")
SEG_BAD = re.compile(r"[^A-Za-z0-9_-]")
TEST_KINDS = ("SMOKE", "DRYRUN", "TEST")


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def md5_bytes(b):
    return hashlib.md5(b).hexdigest()


def utc_now():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


_EXTRA_OUT = [Path(x).resolve() for x in (os.environ.get("V4_EXTRA_OUTPUT_DIRS") or "").split(os.pathsep) if x]


def allow_output_dir(path):
    """Register one more output folder for this run (a test's own temp dir, or a folder the operator named)."""
    p = Path(path).resolve()
    if p == Path("/") or len(p.parts) < 3:
        raise SystemExit(f"REFUSED output root {p}")
    if p not in _EXTRA_OUT:
        _EXTRA_OUT.append(p)
    return p


def assert_v4_output(path):
    """Refuse any output outside v4/ (L4) and the folders registered for this run (fail loudly)."""
    p = Path(path).resolve()
    ok_roots = [L4.resolve()] + _EXTRA_OUT
    if not any(str(p).startswith(str(r) + "/") for r in ok_roots):
        raise SystemExit(f"REFUSED output outside v4/ and the registered output folders: {p}")
    if p == PROTECTED_REGISTRY.resolve():
        raise SystemExit("REFUSED: the protected v3 registry is read-only")
    return p


def protected_md5():
    return md5(PROTECTED_REGISTRY)


class Prov:
    """Provenance block: script path + md5, input paths + md5, UTC start/end."""

    def __init__(self, script_file, argv=None):
        self.script = Path(script_file).resolve()
        self.start = utc_now()
        self.inputs = {}
        self.argv = list(argv if argv is not None else sys.argv)

    def add(self, *paths):
        for p in paths:
            p = Path(p).resolve()
            if str(p) not in self.inputs and p.exists() and p.is_file():
                self.inputs[str(p)] = md5(p)
        return self

    def block(self, extra_code=()):
        code = {str(Path(__file__).resolve()): md5(Path(__file__).resolve())}
        for c in extra_code:
            code[str(Path(c).resolve())] = md5(c)
        return {"script": str(self.script), "script_md5": md5(self.script), "code_md5": code,
                "inputs": dict(self.inputs), "argv": self.argv, "start_utc": self.start, "end_utc": utc_now(),
                "host": platform.node(), "python": sys.version.split()[0]}


def dump_json(obj, path, indent=1):
    path = assert_v4_output(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    if str(path).endswith(".gz"):
        with gzip.open(tmp, "wt", encoding="utf-8") as f:
            json.dump(obj, f, ensure_ascii=False)
    else:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(obj, f, indent=indent, ensure_ascii=False)
            f.write("\n")
    os.replace(tmp, path)
    return path


def write_text(path, text):
    path = assert_v4_output(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)
    return path


def load_json(path):
    path = str(path)
    if path.endswith(".gz"):
        with gzip.open(path, "rt", encoding="utf-8") as f:
            return json.load(f)
    with open(path, encoding="utf-8") as f:
        return json.load(f)


_CACHE = {}


def load_cached(path):
    """JSON content cached by (path, md5); a changed file is re-read."""
    p = str(Path(path).resolve())
    m = md5(p)
    hit = _CACHE.get(p)
    if hit and hit[0] == m:
        return hit[1]
    obj = load_json(p)
    _CACHE[p] = (m, obj)
    return obj


def get_list_path(obj, keys):
    """Resolve a list path (dict keys as str, list indices as int)."""
    cur = obj
    for k in keys:
        if isinstance(cur, list):
            if not isinstance(k, int):
                raise KeyError(f"list index expected, got {k!r}")
            cur = cur[k]
        else:
            cur = cur[k]
    return cur


def rel(path):
    """A path as stored in the registry: relative to ROOT (the folder holding v3/ and v4/) when inside it."""
    p = Path(path)
    for base in (p.absolute(), p.resolve()):
        for root in (ROOT, ROOT.resolve()):
            try:
                return str(base.relative_to(root))
            except ValueError:
                pass
        for top, name in ((L4, "v4"), (L4.resolve(), "v4"), (L3, "v3"), (L3.resolve(), "v3")):
            try:
                return str(Path(name) / base.relative_to(top))
            except ValueError:
                pass
    return str(p.resolve())


def absp(path):
    """A registry path made absolute: relative paths resolve against ROOT ('v4/...' -> L4, 'v3/...' -> L3)."""
    p = Path(path)
    if p.is_absolute():
        return p
    if p.parts and p.parts[0] == "v4":
        return L4.joinpath(*p.parts[1:])
    if p.parts and p.parts[0] == "v3":
        return L3.joinpath(*p.parts[1:])
    return ROOT / p


def sanitize_segment(s):
    return SEG_BAD.sub("~", str(s))


def is_number(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


# ---------------------------------------------------------------------------- seeded v3 tooling
SEED_ORIGINALS = {
    "v3_numbers.py": L3 / "local_integrity" / "code" / "v3_numbers.py",
    "_common.py": L3 / "local_integrity" / "code" / "_common.py",
    "build_registry.py": L3 / "local_integrity" / "code" / "build_registry.py",
}


def _check_seed():
    bad = []
    for name, orig in SEED_ORIGINALS.items():
        s = SEED_CODE / name
        if not s.exists() or md5(s) != md5(orig):
            bad.append(name)
    if bad:
        raise SystemExit(f"seeded v3 tooling differs from the v3 originals: {bad}")


_check_seed()
if str(SEED_CODE) not in sys.path:
    sys.path.insert(0, str(SEED_CODE))


def _taint_rules_without_numpy():
    """v3_numbers needs only TAINT_RULES from build_registry, whose module level imports numpy. Read the literal
    from the seeded build_registry.py with ast and offer it as the module 'build_registry' (the seeded file is not
    edited; its md5 was checked above), so no tool imports numpy."""
    src = (SEED_CODE / "build_registry.py").read_text(encoding="utf-8")
    for node in ast.parse(src).body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "TAINT_RULES" for t in node.targets):
            mod = types.ModuleType("build_registry")
            mod.__file__ = str(SEED_CODE / "build_registry.py")
            mod.TAINT_RULES = ast.literal_eval(node.value)
            mod.NUMPY_FREE_STUB = True
            return mod
    raise SystemExit("TAINT_RULES not found in the seeded build_registry.py")


if "build_registry" not in sys.modules:
    sys.modules["build_registry"] = _taint_rules_without_numpy()
import _common as C3  # noqa: E402,F401  (seeded copy; ROOT is an absolute path, identical to v3)
import v3_numbers as VN  # noqa: E402  (seeded copy)

TokenError = VN.TokenError
fmt_value = VN.fmt_value
TOKEN_RE = VN.TOKEN_RE
FMT_RE = VN.FMT_RE
MINUS = VN.MINUS


# ---------------------------------------------------------------------------- v3 JSON paths (lead item 31)
# A v3 key 'num:<file rel. to v3/>:<json path>' joins the object names of its path with '/'. The seeded
# _common.get_path splits the path on every '/', so it cannot read a key whose object name itself contains '/' (e.g.
# group_c4.json 'crossnobis/A1/window_[50, 250]/...'). The v4 layer reads the path against the object instead (the
# seeded copy is not modified): at a dict level, every prefix of the rest of the path that ends at a '/' (or at the end)
# and is a key of the dict is a candidate; at a list level the next '/'-separated segment is an integer index, read
# as the seeded get_path reads it (int()). Exactly one complete reading must exist: none is a missing path, more than
# one an ambiguous path, which is an error and never resolved by preference. A path the seeded get_path reads keeps
# the same reading unless an object along it also holds a name that joins two of its segments (then: ambiguous).
class V3PathError(LookupError):
    pass


def v3_path_readings(obj, path, limit=2):
    """The complete readings (key lists) of a '/'-joined v3 json path in obj, at most `limit` of them."""
    found = []

    def walk(o, rest, acc):
        if len(found) >= limit:
            return
        if isinstance(o, list):
            seg, sep, tail = rest.partition("/")
            try:
                i = int(seg)
            except ValueError:
                return
            if not -len(o) <= i < len(o):
                return
            if sep:
                walk(o[i], tail, acc + [seg])
            else:
                found.append(acc + [seg])
        elif isinstance(o, dict):
            for c in [i for i, ch in enumerate(rest) if ch == "/"] + [len(rest)]:
                k = rest[:c]
                if k in o:
                    if c == len(rest):
                        found.append(acc + [k])
                    else:
                        walk(o[k], rest[c + 1:], acc + [k])
                if len(found) >= limit:
                    return

    walk(obj, path, [])
    return found


def v3_path_keys(obj, path):
    """The one reading (key list) of a v3 json path; V3PathError when there is none or more than one."""
    rd = v3_path_readings(obj, path)
    if not rd:
        raise V3PathError(f"json path {path!r} not found")
    if len(rd) > 1:
        raise V3PathError(f"ambiguous json path {path!r}: it reads as {rd[0]!r} and as {rd[1]!r}")
    return rd[0]


def v3_walk(obj, keys):
    for k in keys:
        obj = obj[int(k)] if isinstance(obj, list) else obj[k]
    return obj


def v3_get_path(obj, path):
    """get_path of the v4 layer: the value at the one reading of a v3 json path (see v3_path_readings)."""
    return v3_walk(obj, v3_path_keys(obj, path))


def v3_resolve(key, root=None, config=None):
    """VN.resolve (the seeded v3_numbers.resolve: re-read a key from the CURRENT file) with the v4 path reading:
    returns dict(value, file, json_path, file_md5, json_keys). Same refusals and errors as the seeded function; an
    ambiguous path raises TokenError naming both readings."""
    root = VN.V3 if root is None else root
    config = VN.DEFAULT_CONFIG if config is None else config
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
    why = VN.refusal(f, jp)
    if why:
        raise TokenError(f"refused key {key!r}: {why}")
    if not f.exists():
        raise TokenError(f"file of key {key!r} not found: {f}")
    obj = VN._load(f)
    try:
        keys = v3_path_keys(obj, jp)
    except V3PathError as ex:
        if str(ex).startswith("ambiguous"):
            raise TokenError(f"{ex} in {f} (key {key!r}): not resolved") from None
        raise TokenError(f"json path of key {key!r} not found in {f}") from None
    return {"value": v3_walk(obj, keys), "file": str(f), "json_path": jp, "file_md5": C3.md5(f), "json_keys": keys}


def seeded_code_files():
    return [SEED_CODE / n for n in SEED_ORIGINALS]


# ---------------------------------------------------------------------------- v4 number formatting
# The v4 profiles round once, half up, on the decimal written form of the value (Decimal(repr(v))); percent formats
# scale with Decimal before rounding. The v3 profiles keep v3's fmt_value (VN.fmt_value) unchanged.
REAL_KINDS = ("result", "design", "checker")
STRING_FMTS = ("s", "range", "date")
# '|word' / '|Word' (lead addendum item 28): a keyed whole number written as an English word, lower case or with a
# capital ('{{num:expA.design.n_heads|word}}-head' -> 'four-head'), so a number word in a mandated sentence stays
# registry-sourced. Whole numbers zero to twenty only; any other value is a TokenError.
WORD_FMTS = ("word", "Word")
NUMBER_WORDS_EN = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven",
                   "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen", "twenty")


def fmt_word_v4(v, fmt):
    if v is None or isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) \
            or float(v) != int(v):
        raise TokenError(f"format {fmt!r} needs a whole number, got {v!r}")
    n = int(v)
    if not 0 <= n < len(NUMBER_WORDS_EN):
        raise TokenError(f"format {fmt!r} writes whole numbers from zero to twenty as words; got {n} (use d)")
    w = NUMBER_WORDS_EN[n]
    return w[:1].upper() + w[1:] if fmt == "Word" else w


def _q(d, nd):
    return d.quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP)


def fmt_value_v4(v, fmt):
    if fmt in WORD_FMTS:
        return fmt_word_v4(v, fmt)
    if v is None or isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        raise TokenError(f"value {v!r} is not a finite number")
    m = FMT_RE.match(fmt or "")
    if not m:
        raise TokenError(f"format {fmt!r} not allowed (use .Nf, +.Nf, ,.Nf, d, ,d, .N%, sciN, word, Word; text keys: "
                         f"s, range)")
    D = Decimal(repr(v)) if isinstance(v, float) else Decimal(int(v))
    if m.group("fd") is not None:
        nd = int(m.group("fd"))
        s = format(_q(D, nd), ("+" if m.group("plus") else "") + ("," if m.group("fc") else "") + "." + str(nd) + "f")
    elif fmt.endswith("d"):
        if float(v) != int(v):
            raise TokenError(f"format {fmt!r} needs an integral value, got {v!r}")
        s = format(int(v), "," if m.group("dc") else "d")
    elif m.group("pd") is not None:
        nd = int(m.group("pd"))
        s = format(_q(D * 100, nd), "." + str(nd) + "f") + "%"  # lint: param (percent scale)
    else:
        nd = int(m.group("sd"))
        if v == 0:
            raise TokenError("sci format of 0")
        e = D.adjusted()
        mant = _q(D.scaleb(-e), nd)
        if abs(mant) >= 10:  # rounding carried into the next decade
            e += 1
            mant = _q(D.scaleb(-e), nd)
        s = format(mant, "." + str(nd) + "f") + " × 10" + str(e).translate(VN.SUP)  # lint: quote (sci format)
    if s.startswith("-"):
        s = MINUS + s[1:]
    if re.fullmatch(r"[" + MINUS + r"+]?0(\.0+)?%?", s) and v != 0:
        raise TokenError(f"value {v!r} renders as {s!r}: choose more decimals or sci")
    return s


def fmt_text_v4(v, fmt):
    """Text keys (e.g. a null block 'n0500-n0999'): 's' renders the text as stored; 'range' renders a single
    ASCII hyphen between two alphanumeric parts as an en dash ('n0500–n0999'); 'date' renders an ISO calendar date
    'YYYY-MM-DD' in the house style 'D Month YYYY' ('2026-12-09' -> '9 December 2026'; coordinator 2026-12-09)."""
    if not isinstance(v, str) or not v:
        raise TokenError(f"format {fmt!r} needs a text value, got {v!r}")
    if fmt == "s":
        return v
    if fmt == "range":
        parts = v.split("-")
        if len(parts) != 2 or not all(re.fullmatch(r"[A-Za-z0-9.]+", x) for x in parts):
            raise TokenError(f"format 'range' needs 'A-B', got {v!r}")
        return parts[0] + "–" + parts[1]
    if fmt == "date":
        m = re.fullmatch(r"(\d{4})-(\d{2})-(\d{2})", v)
        try:
            d = datetime.date(int(m.group(1)), int(m.group(2)), int(m.group(3))) if m else None
        except ValueError:
            d = None
        if d is None:
            raise TokenError(f"format 'date' needs an ISO calendar date 'YYYY-MM-DD', got {v!r}")
        return f"{d.day} {MONTHS_EN[d.month - 1]} {d.year}"
    raise TokenError(f"text keys need format 's', 'range' or 'date', got {fmt!r}")


MONTHS_EN = ("January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
             "November", "December")


# '|list' (lead ruling 2, round 2; code path ready for registry rebuild R3, no list key exists before it): a keyed
# list of names (e.g. the Fig 4c midline sites) written as 'A', 'A and B' or 'A, B and C', in the stored order.
LIST_FMTS = ("list",)


def fmt_list_v4(v, fmt):
    if fmt not in LIST_FMTS:
        raise TokenError(f"list keys need format 'list', got {fmt!r}")
    if not isinstance(v, list) or not v or not all(isinstance(x, str) and x.strip() for x in v):
        raise TokenError(f"format 'list' needs a non-empty list of names, got {v!r}")
    return v[0] if len(v) == 1 else ", ".join(v[:-1]) + " and " + v[-1]


# ---------------------------------------------------------------------------- new in-text citation forms
# Lead item 1 (CHK-PIPE r4 batch): v4/assembly/refs_intext_v4.json lists the in-text forms of references new in v4
# (data, not code; entries come from the lead or the reference verifier, never from writers). A v4 render allows a
# year only inside an exact listed form (or a seeded v3 citation entry); mode 'final' of the assembly requires every
# listed form a source uses to be 'verified' and to be an in-text form of the v4 reference list (REFS_V4.md).
REFS_INTEXT_V4 = L4 / "assembly" / "refs_intext_v4.json"
REFS_INTEXT_STATUS = ("pending", "verified")
_RI_NEED = ("form", "author", "year", "suffix", "doi", "source", "status")
_RI_FIELDS = _RI_NEED + ("source_md5", "cited_at", "verified_by", "verified_utc")
REFS_V4 = L4 / "assembly" / "REFS_V4.md"
REFS_V4_CITATION_MAP = L4 / "assembly" / "REFS_V4_citation_map.json"
_RI_PID = re.compile(r"[A-Z][A-Za-z0-9]*(?:-[A-Za-z0-9]+)*")


def refs_intext_places(e):
    """The citing places of a refs_intext entry: cited_at is one pid or a list of two or more distinct pids (Batch G2:
    Oostenveld et al. 2011 at METH-14-01 and SUPP-SM18-01); [] without cited_at."""
    c = e.get("cited_at")
    return [] if c is None else [c] if isinstance(c, str) else list(c)


def _cited_at_ok(c):
    if isinstance(c, str):
        return bool(_RI_PID.fullmatch(c))
    return (isinstance(c, list) and len(c) >= 2 and len(set(c)) == len(c) and
            all(isinstance(x, str) and _RI_PID.fullmatch(x) for x in c))


def load_refs_intext(path=None):
    """The entries of refs_intext_v4.json (a missing file lists none). Each entry: form = '<author> <year><suffix>'
    exactly (year 1900-2099, suffix '' or one lower-case letter), doi (string or null), source (the file it came
    from), status pending|verified; optional source_md5 and cited_at (one pid, or a list of two or more distinct
    pids: refs_intext_places); verified_by (who verified it, non-empty) and verified_utc only with status verified
    (Batch G2: the seeder's --verify writes both). No form twice; any other field stops."""
    p = Path(path) if path else REFS_INTEXT_V4
    if not p.is_file():
        return []
    d = load_json(p)
    es = d.get("forms") if isinstance(d, dict) else None
    if not isinstance(es, list):
        raise SystemExit(f"{p.name}: 'forms' must be a list of entries")
    seen = set()
    for e in es:
        bad = None
        if not isinstance(e, dict) or set(_RI_NEED) - set(e) or set(e) - set(_RI_FIELDS):
            bad = f"fields must be {', '.join(_RI_NEED)} (optional source_md5, cited_at, verified_by, verified_utc)"
        elif not (isinstance(e["author"], str) and e["author"].strip() == e["author"] and e["author"]):
            bad = "author must be the author form as written"
        elif not (type(e["year"]) is int and 1900 <= e["year"] <= 2099):
            bad = "year must be an integer 1900-2099"
        elif not (isinstance(e["suffix"], str) and re.fullmatch(r"[a-z]?", e["suffix"])):
            bad = "suffix must be '' or one lower-case letter"
        elif e["form"] != f"{e['author']} {e['year']}{e['suffix']}":
            bad = "form must be '<author> <year><suffix>' exactly"
        elif e["status"] not in REFS_INTEXT_STATUS:
            bad = f"status must be one of {', '.join(REFS_INTEXT_STATUS)}"
        elif not (e["doi"] is None or (isinstance(e["doi"], str) and re.fullmatch(r"10\.\S+/\S+", e["doi"]))):
            bad = "doi must be a DOI (10.<prefix>/<suffix>) or null"
        elif not (isinstance(e["source"], str) and e["source"]):
            bad = "source must name the file the entry came from"
        elif "cited_at" in e and not _cited_at_ok(e["cited_at"]):
            bad = "cited_at must be one pid or a list of two or more distinct pids"
        elif ("verified_by" in e or "verified_utc" in e) and e["status"] != "verified":
            bad = "verified_by and verified_utc go only with status verified"
        elif "verified_by" in e and not (isinstance(e["verified_by"], str) and e["verified_by"].strip()):
            bad = "verified_by must name who verified the entry"
        elif "verified_utc" in e and not (isinstance(e["verified_utc"], str) and
                                          re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ", e["verified_utc"])):
            bad = "verified_utc must be a UTC time YYYY-MM-DDTHH:MM:SSZ"
        elif e["form"] in seen:
            bad = "form listed twice"
        if bad:
            raise SystemExit(f"{p.name}: entry {e!r}: {bad}")
        seen.add(e["form"])
    return es


def doi_in_row(doi, row):
    """CHK-PIPE r5 M1 (Batch G; moved here from assemble_v4 in Batch G2): the row carries 'doi:' + this DOI as a whole
    token (any case, optional space after 'doi:'), not as the prefix of a longer DOI."""
    return re.search(r'doi:\s*' + re.escape(doi) + r'(?![\w./-])', row, re.I) is not None


def _split_table_row(s):
    """The cells of a Markdown table row; an escaped pipe (backslash + |) stays in its cell (assemble_v3.split_row)."""
    s = s.strip()
    if s.startswith("|"):
        s = s[1:]
    if s.endswith("|") and not s.endswith("\\|"):
        s = s[:-1]
    return [c.replace("\\|", "|").strip() for c in re.split(r"(?<!\\)\|", s)]


def refs_v4_rows(path=None):
    """The rows of a reference list in the REFS_FINAL table format (default REFS_V4.md; Batch G2), read as the
    assembler reads them (assemble_v4.load_refs): a line '| <n> | key | "form"[, "form"]; cited in | entry |' is a row;
    rows run 1..n; no in-text form in two rows. [{row, key, forms, entry, line}]; any problem stops."""
    p = Path(path) if path else REFS_V4
    rows, seen = [], {}
    for ln, s in enumerate(p.read_text(encoding="utf-8").split("\n"), 1):
        if not re.match(r"^\|\s*(\d+)\s*\|", s):
            continue
        cells = _split_table_row(s)
        if len(cells) != 4:
            raise SystemExit(f"{p.name} l.{ln}: a reference row has {len(cells)} cells, not 4")
        forms = re.findall(r'"([^"]+)"', cells[2].split(";")[0])
        if not forms:
            raise SystemExit(f"{p.name} l.{ln}: row {cells[0]} has no in-text form")
        for f in forms:
            if f in seen:
                raise SystemExit(f"{p.name} l.{ln}: in-text form {f!r} is also in row {seen[f]}")
            seen[f] = int(cells[0])
        rows.append({"row": int(cells[0]), "key": cells[1], "forms": forms, "entry": cells[3], "line": ln})
    if [r["row"] for r in rows] != list(range(1, len(rows) + 1)):
        raise SystemExit(f"{p.name}: rows are not numbered 1..n")
    return rows


def refs_intext_rx(forms):
    """The regex of the exact listed forms (None for none): no letter or digit may touch a form on either side, so
    'Oostenveld et al. 2011a', 'Oostenveld et al. 20110' and 'Oostenveld et al., 2011' are not 'Oostenveld et al. 2011'."""
    if not forms:
        return None
    return r"(?<!\w)(?:" + "|".join(re.escape(f) for f in sorted(forms, key=len, reverse=True)) + r")(?!\w)"


# ---------------------------------------------------------------------------- registry pin and render gate
REGISTRY_PIN = L4 / "local_integrity" / "registry_pin_v4.json"


def pinned_registry():
    """(registry path, md5) pinned by 'v4_numbers.py pin'; a rebuilt registry must be re-pinned explicitly."""
    if not REGISTRY_PIN.exists():
        raise TokenError(f"no registry pin ({REGISTRY_PIN}): run v4_numbers.py pin after checking the build")
    pin = load_json(REGISTRY_PIN)
    return absp(pin["registry"]), pin["md5"]


_PIN_SEEN = {}


def check_registry_pin(path, allow_unpinned=False):
    """Raise TokenError unless the registry file has the pinned md5 (allow_unpinned: tests with fixture registries)."""
    if allow_unpinned:
        return None
    p = Path(path).resolve()
    st = p.stat()
    key = (str(p), st.st_size, st.st_mtime_ns)
    if key not in _PIN_SEEN:
        _PIN_SEEN[key] = md5(p)
    _, want = pinned_registry()
    if _PIN_SEEN[key] != want:
        raise TokenError(f"registry {p} md5 {_PIN_SEEN[key]} is not the pinned md5 {want} "
                         f"({REGISTRY_PIN.name}); re-pin explicitly after a rebuild")
    return want


def ledger_of(md_path):
    p = Path(md_path)
    return p.with_name(p.name.replace("_rendered.md", "_ledger.json"))


# Render profiles (render_v4.profiles): the v3 profiles keep v3's rules and rounding; the v4 profiles round half up
# and add allowlist_v4.json. A token source under v4/manuscript/src/ is a v4 source: it renders only under a v4
# profile (fix round 2, m4 / item 13), and every gate re-checks the profile recorded in the ledger.
V3_PROFILES = ("main", "methods", "supp", "q3")
V4_PROFILES = ("v4main", "v4methods", "v4supp", "v4q3")
V4_SRC_DIR = L4 / "manuscript" / "src"


def is_v4_source(path):
    """True for a token source inside v4/manuscript/src/ of the tree in use."""
    try:
        Path(path).resolve().relative_to(V4_SRC_DIR.resolve())
        return True
    except ValueError:
        return False


# The toolbox variants file (synthesis r10 §1a; lead addendum item 25): basename starts with 'main_variants_toolbox'.
# Each variant is keyed by '<!-- for: PID -->' (the pid of the delivered unit it replaces in the toolbox release); the
# file carries no pid comments and has no pid contract of its own (pid_tool check skips it, render records its 'for'
# targets).
VARIANTS_PREFIX = "main_variants_toolbox"


def is_variants_file(path):
    return Path(path).name.startswith(VARIANTS_PREFIX)


# The delivered Supplementary item IDs (lead addendum item 24, replaced, 2026-12-08): Figs S1-S4 and S6-S12 (Fig S5
# retired: its values are Supplementary Table S13), Tables S1-S14, S-lev, P, Y, E, Z, X; Notes S1 and X. The final
# assembly stops on any other ID (cited or present as an item), on plural / range citations, on the bare v3 form
# 'Supplementary S<n>' and on Fig S5 in either form; render_v4's allowlist_v4.json admits exactly these IDs.
SUPP_VALID_V4 = {
    "fig": tuple("S%d" % i for i in (1, 2, 3, 4, 6, 7, 8, 9, 10, 11, 12)),
    "table": tuple("S%d" % i for i in range(1, 15)) + ("S-lev", "P", "Y", "E", "Z", "X"),
    "note": ("S1", "X"),
}
SUPP_RETIRED_V4 = {"Fig S5": "Supplementary Table S13"}


def gate_rendered(md_path, ledger_path=None, final=False, require_v4_profile=False):
    """Errors that keep a rendered document out of the export and the assembly:
      * the ledger exists with status OK and literal lint CLEAN, and its rendered_md5 equals the file;
      * the token source the ledger names exists and its md5 equals the ledger's source_md5 (a render older than its
        source fails; fix round 2, m2);
      * the ledger's profile is a known render profile, and a v4 profile (v4main, v4methods, v4supp, v4q3) when the
        source lies under v4/manuscript/src/, when named v4 keys were rendered, or when the caller requires one
        (final v4 assembly, real v4 export; fix round 2, m4);
      * a v4 registry it used is the pinned one;
      * in final mode no provisional (unverified) key was rendered."""
    md_path = Path(md_path)
    lp = Path(ledger_path) if ledger_path else ledger_of(md_path)
    if not md_path.exists():
        return [f"{md_path.name}: rendered file missing"]
    if not lp.exists() or lp == md_path:
        return [f"{md_path.name}: ledger {lp.name} missing (render with render_v4.py)"]
    led = load_json(lp)
    errs = []
    if led.get("status") != "OK":
        errs.append(f"{md_path.name}: ledger status {led.get('status')!r}, not OK")
    if (led.get("lint") or {}).get("status") != "CLEAN":
        errs.append(f"{md_path.name}: ledger lint {(led.get('lint') or {}).get('status')!r}, not CLEAN")
    if led.get("rendered_md5") != md5(md_path):
        errs.append(f"{md_path.name}: md5 differs from the ledger's rendered_md5 (stale or edited after render)")
    src = led.get("source")
    sp = absp(src) if isinstance(src, str) and src else None
    if sp is None:
        errs.append(f"{md_path.name}: the ledger names no token source (cannot show the render is current)")
    elif not sp.is_file():
        errs.append(f"{md_path.name}: token source {src} missing (cannot show the render is current)")
    elif md5(sp) != led.get("source_md5"):
        errs.append(f"{md_path.name}: token source {src} changed since the render (md5 {md5(sp)}, ledger "
                    f"{led.get('source_md5')}): the render is older than its source; render again")
    prof = led.get("profile")
    if prof not in V3_PROFILES + V4_PROFILES:
        errs.append(f"{md_path.name}: ledger profile {prof!r} is not a render profile")
    else:
        need = [why for why, cond in (("its source lies under v4/manuscript/src/", sp is not None and is_v4_source(sp)),
                                      ("it renders named v4 keys", (led.get("n_v4_keys") or 0) > 0),
                                      ("this gate requires v4 profiles", require_v4_profile)) if cond]
        if need and prof not in V4_PROFILES:
            errs.append(f"{md_path.name}: rendered with the v3 profile {prof!r}, but {'; '.join(need)}: a v4 "
                        f"profile ({', '.join(V4_PROFILES)}) is required")
    if led.get("registry_v4_md5") is not None:
        try:
            _, want = pinned_registry()
            if led["registry_v4_md5"] != want:
                errs.append(f"{md_path.name}: rendered with registry md5 {led['registry_v4_md5']}, pinned is {want}")
        except TokenError as ex:
            errs.append(f"{md_path.name}: {ex}")
    if final and (led.get("n_unverified_keys_rendered") or led.get("allow_unverified")):
        errs.append(f"{md_path.name}: {led.get('n_unverified_keys_rendered')} unverified (provisional) keys rendered"
                    f"{' (render run with allow_unverified)' if led.get('allow_unverified') else ''}; final mode "
                    f"accepts verified keys only")
    return errs


# ---------------------------------------------------------------------------- assembly configs (assemble_v4, check_v4)
DOC_SOURCES = ("main", "methods", "supp_methods", "supp_legends", "supp_tables", "supp_table_S1", "q3")
# The only document that may skip the render ledger: the generated participant table (build_table_s1.py output with
# pids; no tokens), matched by its exact document id (fix round 2, m1). Every other document is a render_v4 output.
LEDGER_EXEMPT_ALLOWED = ("supp_table_S1",)


def config_paths(cfg):
    """(root, out_dir) of an assembly config as absolute strings: 'root' absent -> ROOT (the folder holding v3/ and
    v4/ of the tree in use); a relative root -> under ROOT; a relative out_dir -> under root."""
    r = cfg.get("root")
    root = ROOT if not r else (Path(r) if Path(r).is_absolute() else ROOT / r)
    o = Path(cfg["out_dir"])
    out = o if o.is_absolute() else root / o
    return str(root.absolute()), str(out.absolute())


TABLE_RULE_RE = re.compile(r"^\|(?:\s*:?-{3,}:?\s*\|)+\s*$")


def generated_table_header(md_path, J):
    """(column labels, errors) of a generated table: the builder's labels (cell file J) with the ruled header edits
    recorded next to the table, in <stem>.provenance.json 'ruled_header_edits' [{before, after, ruling}], applied
    (fix pass m1, 2026-12-09). An edit whose 'before' is not exactly one builder label, or that lacks an 'after' or a
    'ruling', is an error. Cells are never relabelled."""
    labels = [c["label"] for c in (J.get("columns") or [])]
    pv = Path(md_path).with_name(Path(md_path).stem + ".provenance.json")
    edits = (load_json(pv).get("ruled_header_edits") or []) if pv.is_file() else []
    errs = []
    for k, ed in enumerate(edits):
        b, a, r = (ed.get(x) if isinstance(ed, dict) else None for x in ("before", "after", "ruling"))
        if not all(isinstance(x, str) and x.strip() for x in (b, a, r)):
            errs.append(f"{pv.name}: ruled_header_edits[{k}] needs before, after and ruling")
            continue
        hits = [i for i, lab in enumerate(labels) if lab == b]
        if len(hits) != 1:
            errs.append(f"{pv.name}: ruled_header_edits[{k}] 'before' {b!r} is not exactly one builder column label")
            continue
        labels[hits[0]] = a
    return labels, errs


def generated_table_errors(md_path, cells_path):
    """Errors of the generated participant table against its builder's cell file (build_table_s1.py): the cell file
    reports its claim checks pass, its script and every input (paths relative to v3/) are unchanged, and the table rows
    of the markdown (HTML comments removed) equal the header and the cell texts. The export applies the same check."""
    md_path, cells_path = Path(md_path), Path(cells_path)
    if not md_path.is_file():
        return [f"{md_path.name}: missing"]
    if not cells_path.is_file():
        return [f"builder cell file {cells_path} missing"]
    J = load_json(cells_path)
    errs = []
    if J.get("checks_all_pass") is not True:
        errs.append(f"builder cell file {cells_path.name} reports a failed claim check")
    script = L3 / J.get("script", "")
    if not script.is_file() or md5(script) != J.get("script_md5"):
        errs.append(f"builder script {script} missing or changed since {cells_path.name} was written")
    stale = [r for r, m in (J.get("inputs_md5") or {}).items() if not (L3 / r).is_file() or md5(L3 / r) != m]
    if stale:
        errs.append(f"builder inputs changed since {cells_path.name} was written: {stale[:5]}")
    cols = J.get("columns") or []
    labels, herr = generated_table_header(md_path, J)
    errs += herr
    want = ["| Participant | " + " | ".join(labels) + " |"]
    want += ["| " + r["participant"] + " | " + " | ".join(r["cells"][c["key"]]["text"] for c in cols) + " |"
             for r in J.get("rows") or []]
    text = re.sub(r"<!--.*?-->", "", md_path.read_text(encoding="utf-8"), flags=re.S)
    rows = [ln.strip() for ln in text.split("\n") if ln.strip().startswith("|") and not TABLE_RULE_RE.match(ln.strip())]
    if rows != want:
        bad = next((i for i, (a, b) in enumerate(zip(rows, want)) if a != b), min(len(rows), len(want)))
        errs.append(f"{md_path.name}: table row {bad} differs from the builder cells ({len(rows)} rows, {len(want)} "
                    "expected): a generated table is never edited by hand")
    return errs


def gate_sources(cfg, root):
    """The render gate for an assembly config: every document source is a render_v4 output (*_rendered.md) whose
    ledger passes gate_rendered (final mode: config mode 'final', which also requires v4 profiles), except the
    generated participant table supp_table_S1, which may be named in the config's 'ledger_exempt' with a reason.
    'ledger_exempt' naming any other document stops the run. An exempt table is checked against its builder's cell
    file when the config names one in 'generated_cells' {doc: path}; in final mode the cell file is required.
    Returns (errors, {source rel path: rendered md5}, per-document record)."""
    final = cfg.get("mode") == "final"
    exempt = cfg.get("ledger_exempt") or {}
    errs, gated, info = [], {}, {}
    for k, why in exempt.items():
        if k not in LEDGER_EXEMPT_ALLOWED:
            errs.append(f"ledger_exempt names {k!r}: only {', '.join(LEDGER_EXEMPT_ALLOWED)} (the generated "
                        "participant table) may skip the render ledger; every other document is a render_v4 output")
        elif k not in cfg["sources"]:
            errs.append(f"ledger_exempt names {k!r}, not a document source of this config")
        elif not (isinstance(why, str) and why.strip()):
            errs.append(f"ledger_exempt {k!r} has no reason")
    for k in DOC_SOURCES:
        if k not in cfg["sources"]:
            continue
        rp = cfg["sources"][k]
        p = Path(root) / rp
        if k in exempt and k in LEDGER_EXEMPT_ALLOWED:
            if p.name.endswith("_rendered.md"):
                errs.append(f"{k}: a render_v4 output ({rp}) cannot be ledger-exempt")
            cells = (cfg.get("generated_cells") or {}).get(k)
            if cells:
                ge = generated_table_errors(p, Path(root) / cells)
                errs += [f"{k}: {x}" for x in ge]
            elif final:
                errs.append(f"{k}: final mode checks the generated table against its builder's cell file: name it in "
                            "the config's 'generated_cells' (e.g. v3/manuscript/methods/supp_table_S1.json)")
            info[k] = {"source": rp, "gate": "exempt", "reason": exempt[k], "md5": md5(p) if p.is_file() else None,
                       "builder_cells": cells or None,
                       "builder_cells_md5": md5(Path(root) / cells) if cells and (Path(root) / cells).is_file()
                       else None}
            continue
        if not p.name.endswith("_rendered.md"):
            errs.append(f"{k}: source {rp} is not a render_v4 output (*_rendered.md with its *_ledger.json)"
                        + ("; only the generated participant table may be ledger-exempt (with a reason)"
                           if k in LEDGER_EXEMPT_ALLOWED else ""))
            continue
        e = gate_rendered(p, final=final, require_v4_profile=final)
        errs += e
        if not e:
            lp = ledger_of(p)
            led = load_json(lp)
            gated[rp] = led["rendered_md5"]
            info[k] = {"source": rp, "gate": "OK", "ledger": rel(lp), "ledger_md5": md5(lp),
                       "rendered_md5": led["rendered_md5"], "lint": led["lint"]["status"],
                       "token_source": led.get("source"), "token_source_md5": led.get("source_md5"),
                       "profile": led.get("profile"),
                       "registry_v4_md5": led.get("registry_v4_md5"),
                       "n_unverified_keys_rendered": led.get("n_unverified_keys_rendered"), "final_mode": final}
    return errs, gated, info
