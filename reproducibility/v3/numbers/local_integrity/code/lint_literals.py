"""lint_literals.py -- flag result-like literals in plotting/writing scripts (spec R1).

Usage: python lint_literals.py <file.py> [...] [--out PATH.json]

Categories (one finding per occurrence, with file:line:col and source line):
  float_literal        float constant in code (not a known layout kwarg, not on a
                       line marked '# lint: layout', not inside a LAYOUT/STYLE/
                       CONFIG dict or tuple assignment).
  float_layout         float constant passed to a known layout/style keyword
                       (figsize, fontsize, lw, alpha, ...) -- reported, not flagged.
  data_call_literal    a float, or an integer with >= 2 digits, passed positionally or through a
                       geometry keyword (x, y, xy, xytext, height, width, s, positions, bottom,
                       left, ...) to a data-drawing call (plot, axhline/axvline, axhspan/axvspan,
                       bar/barh, scatter, errorbar, annotate, text, fill_between, hlines/vlines,
                       step, stem, boxplot, violinplot, hist) -- flagged unless the line is
                       marked '# lint: layout' (e.g. axes-fraction text positions) or
                       '# lint: param'. Geometry keywords are layout only outside such calls.
  numeric_in_string    a string literal (incl. constant parts of f-strings) that
                       contains a decimal number, a p-value pattern, a percentage,
                       a ratio like 237/256, or an integer with >= 2 digits
                       (e.g. 'N=12', '11 windows', '2048') -- typed by hand.
                       Not counted: v2 code line references (l.387, l.387-417,
                       reported as line_ref), hex colours (#0072B2) and URLs.
  selftest_fixture     any finding inside a function whose name starts with 'selftest'
                       (synthetic test values of the checkers) -- reported, not flagged.
  random               np.random.*, default_rng, RandomState, random.* calls, rng*.<draw>(...) calls.
  interpolation        griddata, scipy.ndimage.zoom, interp2d, RectBivariateSpline,
                       Rbf, interpolation='bicubic'/'bilinear'/'spline*', shading='gouraud'.
Line markers (the reason is visible in the source and in the report; nothing is silently dropped):
  '# lint: layout'  floats on the line are layout constants           -> float_layout  (not flagged)
  '# lint: param'   floats on the line are documented analysis/numeric
                    parameters (e.g. a tolerance rule)                -> float_param   (not flagged)
  '# lint: quote'   numbers in strings on the line quote v2 code/text or
                    a spec section number, not a v3 result           -> quoted_number (not flagged);
                    random/interpolation names inside quoted code     -> quoted_code   (not flagged)
Exit code 1 if any flagged finding (everything except float_layout, float_param, quoted_number, quoted_code).
"""
import ast
import io
import json
import re
import sys
import tokenize
from pathlib import Path

LAYOUT_KW = {
    "figsize", "fontsize", "size", "lw", "linewidth", "linewidths", "alpha", "pad",
    "s", "ms", "markersize", "markeredgewidth", "mew", "width", "height", "wspace",
    "hspace", "dpi", "zorder", "labelpad", "left", "right", "top", "bottom",
    "elinewidth", "capsize", "capthick", "length", "shrink", "aspect", "fraction",
    "borderpad", "handlelength", "handletextpad", "columnspacing", "labelspacing",
    "borderaxespad", "w_pad", "h_pad", "rect", "bbox_to_anchor", "x", "y", "xy",
    "xytext", "frameon", "framealpha", "head_width", "head_length", "tickdir",
    "rotation", "markerscale", "scale", "headwidth", "headlength", "boxstyle",
    "mutation_scale", "anchor", "loc", "ncol", "length_includes_head", "bw_method",
    "widths", "positions", "jitter", "offset", "pad_inches", "edgewidth",
}
LAYOUT_NAMES = re.compile(r"^(LAYOUT|STYLE|CONFIG|FIG|PANEL|COLORS?|LAYOUT_\w+|STYLE_\w+)$")
STR_NUM = re.compile(
    r"(?<![\w.])\d+\.\d+(?![\w.])|"           # decimal 0.006, 41.4
    r"\b[pP]\s*[=<>≤]\s*\.?\d|"                # p=0.0, p < .05
    r"(?<![\w.])\d+(?:\.\d+)?\s*%|"            # 36.1%, 87 %
    r"(?<![\w.])\d+\s*/\s*\d+(?![\w.])|"      # 237/256
    r"[+\-−]\d+(?:\.\d+)?\s*(?:%|x|×)")        # +87%, 2.53x
RANDOM_RE = re.compile(r"\b(np\.random\.\w+|numpy\.random\.\w+|default_rng|RandomState|random\.(random|gauss|uniform|choice|shuffle|seed)|"
                       r"rng\w*\.(normal|standard_normal|uniform|choice|permutation|shuffle|integers|random|standard_t|multivariate_normal))\b")
INTERP_RE = re.compile(r"\b(griddata|ndimage\.zoom|\bzoom\(|interp2d|RectBivariateSpline|Rbf|"
                       r"SmoothBivariateSpline|CloughTocher2DInterpolator)\b|"
                       r"interpolation\s*=\s*['\"](bicubic|bilinear|spline\d*|gaussian|lanczos)['\"]|"
                       r"shading\s*=\s*['\"]gouraud['\"]|method\s*=\s*['\"]cubic['\"]")


NOT_FLAGGED = {"float_layout", "float_param", "quoted_number", "quoted_code", "line_ref", "selftest_fixture"}
URL = re.compile(r"(https?://|www\.)\S+")
GEOM_KW = {"x", "y", "xy", "xytext", "height", "width", "s", "positions", "bottom", "left", "widths", "x1", "x2",
           "y1", "y2", "xmin", "xmax", "ymin", "ymax", "bins"}
DATA_CALLS = {"plot", "axhline", "axvline", "axhspan", "axvspan", "bar", "barh", "scatter", "errorbar", "annotate",
              "text", "fill_between", "fill_betweenx", "hlines", "vlines", "step", "stem", "boxplot", "violinplot",
              "hist", "semilogy", "semilogx", "loglog"}
LINE_REF = re.compile(r"\bl\.\s?\d+(?:\s?[-–,]\s?(?:l\.)?\d+)*")
HEX_COLOUR = re.compile(r"#[0-9A-Fa-f]{6}\b")
STR_INT = re.compile(r"(?<![\w.^])\d{2,}(?![\w.])")


def _layout_lines(src_lines):
    return _marked(src_lines, "layout")


def _marked(src_lines, tag):
    return {i + 1 for i, l in enumerate(src_lines) if f"# lint: {tag}" in l}


def _call_name(node):
    f = node.func
    return f.attr if isinstance(f, ast.Attribute) else f.id if isinstance(f, ast.Name) else ""


class V(ast.NodeVisitor):
    def __init__(self):
        self.float_nodes = []  # (node, context)
        self.int_nodes = []    # (node, context) only inside data-drawing calls
        self._ctx = []
        self._calls = []

    def visit_Call(self, node):
        data = _call_name(node) in DATA_CALLS
        self._calls.append(data)
        self.visit(node.func)
        self._ctx.append("data_call" if data else None)
        for a in node.args:
            self.visit(a)
        self._ctx.pop()
        for k in node.keywords:
            self.visit(k)
        self._calls.pop()

    def visit_Assign(self, node):
        names = [t.id for t in node.targets if isinstance(t, ast.Name)]
        tag = "layout_assign" if any(LAYOUT_NAMES.match(n) for n in names) else None
        self._ctx.append(tag)
        self.generic_visit(node)
        self._ctx.pop()

    def visit_keyword(self, node):
        in_data = bool(self._calls and self._calls[-1])
        if in_data and node.arg in GEOM_KW:
            tag = "data_call"
        elif node.arg in LAYOUT_KW:
            tag = "layout_kw"
        else:
            tag = None
        self._ctx.append(tag)
        self.generic_visit(node)
        self._ctx.pop()

    def visit_Constant(self, node):
        ctx = next((c for c in reversed(self._ctx) if c), None)
        if isinstance(node.value, float):
            self.float_nodes.append((node, ctx))
        elif isinstance(node.value, int) and not isinstance(node.value, bool) and ctx == "data_call" \
                and abs(node.value) >= 10:
            self.int_nodes.append((node, ctx))


def lint(path):
    src = Path(path).read_text()
    lines = src.splitlines()
    layout_ln = _layout_lines(lines)
    param_ln = _marked(lines, "param")
    quote_ln = _marked(lines, "quote")
    findings = []
    tree = ast.parse(src)
    v = V()
    # docstrings: skip string-literal scan of module/function/class docstrings
    doc_nodes = set()
    for n in ast.walk(tree):
        if isinstance(n, (ast.Module, ast.FunctionDef, ast.ClassDef, ast.AsyncFunctionDef)):
            if n.body and isinstance(n.body[0], ast.Expr) and isinstance(getattr(n.body[0], "value", None), ast.Constant) \
                    and isinstance(n.body[0].value.value, str):
                doc_nodes.add((n.body[0].lineno, n.body[0].end_lineno))
    v.visit(tree)
    for node, ctx in v.float_nodes + v.int_nodes:
        ln = node.lineno
        if ln in layout_ln:
            cat = "float_layout"
        elif ln in param_ln:
            cat = "float_param"
        elif ctx == "data_call":
            cat = "data_call_literal"
        elif ctx:
            cat = "float_layout"
        else:
            cat = "float_literal"
        findings.append(dict(category=cat, line=ln, col=node.col_offset,
                             literal=repr(node.value), source=lines[ln - 1].strip()[:160]))

    def in_doc(ln):
        return any(a <= ln <= b for a, b in doc_nodes)

    # string literals (tokenize; Python 3.12 splits f-strings into FSTRING_MIDDLE)
    toks = tokenize.generate_tokens(io.StringIO(src).readline)
    str_types = {tokenize.STRING}
    if hasattr(tokenize, "FSTRING_MIDDLE"):
        str_types.add(tokenize.FSTRING_MIDDLE)
    for t in toks:
        if t.type in str_types:
            ln = t.start[0]
            if in_doc(ln) or ln in layout_ln:
                continue
            body = t.string
            if re.fullmatch(r"\.\d+[fegs%]?", body.strip()):
                continue  # format spec of an f-string field, e.g. {x:.3f}
            for m in LINE_REF.finditer(body):
                findings.append(dict(category="line_ref", line=ln, col=t.start[1], literal=m.group(0),
                                     source=lines[ln - 1].strip()[:160]))
            body = URL.sub(" ", HEX_COLOUR.sub(" ", LINE_REF.sub(" ", body)))
            hits = [m.group(0) for m in STR_NUM.finditer(body)]
            spans = [m.span() for m in STR_NUM.finditer(body)]
            hits += [m.group(0) for m in STR_INT.finditer(body)
                     if not any(a <= m.start() < b for a, b in spans)]
            for h in hits:
                findings.append(dict(category="quoted_number" if ln in quote_ln else "numeric_in_string",
                                     line=ln, col=t.start[1],
                                     literal=h, source=lines[ln - 1].strip()[:160]))
    for i, l in enumerate(lines, 1):
        code = l.split("#", 1)[0]
        for m in RANDOM_RE.finditer(code):
            findings.append(dict(category="quoted_code" if i in quote_ln else "random", line=i, col=m.start(),
                                 literal=m.group(0), source=l.strip()[:160]))
        for m in INTERP_RE.finditer(code):
            findings.append(dict(category="quoted_code" if i in quote_ln else "interpolation", line=i,
                                 col=m.start(), literal=m.group(0), source=l.strip()[:160]))
    st = [(n.lineno, n.end_lineno) for n in ast.walk(tree)
          if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name.startswith("selftest")]
    for f in findings:
        if f["category"] not in NOT_FLAGGED and any(a <= f["line"] <= b for a, b in st):
            f["category"] = "selftest_fixture"
    findings.sort(key=lambda d: (d["line"], d["col"]))
    counts = {}
    for f in findings:
        counts[f["category"]] = counts.get(f["category"], 0) + 1
    return findings, counts


def main():
    args = sys.argv[1:]
    out = None
    if "--out" in args:
        i = args.index("--out")
        out = args[i + 1]
        args = args[:i] + args[i + 2:]
    report = {}
    flagged_total = 0
    for p in args:
        f, c = lint(p)
        fl = sum(v for k, v in c.items() if k not in NOT_FLAGGED)
        flagged_total += fl
        report[str(Path(p).resolve())] = {"counts": c, "n_flagged": fl, "findings": f}
        print(f"{Path(p).name}: flagged={fl} {c}")
    if out:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import _common as C
        prov = C.Provenance(__file__)
        for p in args:
            prov.add_input(p)
        C.dump_json({"files": report, "n_flagged_total": flagged_total,
                     "provenance": prov.block()}, out)
    sys.exit(1 if flagged_total else 0)


if __name__ == "__main__":
    main()
