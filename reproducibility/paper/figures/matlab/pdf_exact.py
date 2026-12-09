"""pdf_exact.py (EXEC-FIG, stage 1): float64 reading of a matplotlib PDF page content stream, for the draw_spec
position tests (T3, T7 dashes, T9). PyMuPDF's own geometry is single precision (about 1e-5 mm at page scale); this
reader parses the decimal numbers of the content stream itself and applies the graphics state in double precision.

Handles the operators matplotlib writes: q Q cm, m l c v y re h, S s f F f* B B* b b* n, w d, g G rg RG cs CS sc scn SC
SCN, BT ET Tf Td TD Tm TJ Tj, Do (image XObjects are recorded with their placement matrix; form XObjects, such as
markers, are entered with their /Matrix and their paths recorded). Others are ignored.
Output units: figure millimetres, origin top-left, y down (page height from the MediaBox).
"""
import re

import fitz

PT_MM = 25.4 / 72
_DELIM = b"()<>[]{}/%"
_WS = b" \t\r\n\x00\x0c"


def _tokens(data):
    i, n = 0, len(data)
    while i < n:
        c = data[i]
        if c in _WS:
            i += 1
        elif c == 0x25:                                     # % comment
            while i < n and data[i] not in b"\r\n":
                i += 1
        elif c == 0x28:                                     # ( literal string
            depth, i, out = 1, i + 1, bytearray()
            while i < n:
                ch = data[i]
                if ch == 0x5C:                              # backslash
                    nx = data[i + 1]
                    esc = {0x6E: 10, 0x72: 13, 0x74: 9, 0x62: 8, 0x66: 12, 0x28: 0x28, 0x29: 0x29, 0x5C: 0x5C}
                    if nx in esc:
                        out.append(esc[nx])
                        i += 2
                    elif 0x30 <= nx <= 0x37:
                        j = i + 1
                        while j < i + 4 and j < n and 0x30 <= data[j] <= 0x37:
                            j += 1
                        out.append(int(data[i + 1:j], 8) & 0xFF)
                        i = j
                    elif nx in b"\r\n":
                        i += 2
                        if nx == 0x0D and i < n and data[i] == 0x0A:
                            i += 1
                    else:
                        out.append(nx)
                        i += 2
                    continue
                if ch == 0x28:
                    depth += 1
                elif ch == 0x29:
                    depth -= 1
                    if depth == 0:
                        i += 1
                        break
                out.append(ch)
                i += 1
            yield ("str", bytes(out))
        elif c == 0x3C:                                     # < hex string or <<
            if data[i + 1] == 0x3C:
                yield ("op", "<<")
                i += 2
            else:
                j = data.index(b">", i)
                hx = re.sub(rb"\s", b"", data[i + 1:j])
                if len(hx) % 2:
                    hx += b"0"
                yield ("str", bytes.fromhex(hx.decode()))
                i = j + 1
        elif c == 0x3E:
            yield ("op", ">>")
            i += 2
        elif c in b"[]":
            yield ("op", chr(c))
            i += 1
        elif c == 0x2F:                                     # /name
            j = i + 1
            while j < n and data[j] not in _WS and data[j] not in _DELIM:
                j += 1
            yield ("name", data[i + 1:j].decode("latin1"))
            i = j
        else:
            j = i
            while j < n and data[j] not in _WS and data[j] not in _DELIM:
                j += 1
            w = data[i:j].decode("latin1")
            i = j
            try:
                yield ("num", float(w))
            except ValueError:
                yield ("op", w)


def _mul(m1, m2):
    a1, b1, c1, d1, e1, f1 = m1
    a2, b2, c2, d2, e2, f2 = m2
    return (a1 * a2 + b1 * c2, a1 * b2 + b1 * d2, c1 * a2 + d1 * c2, c1 * b2 + d1 * d2,
            e1 * a2 + f1 * c2 + e2, e1 * b2 + f1 * d2 + f2)


def _apply(m, x, y):
    return (m[0] * x + m[2] * y + m[4], m[1] * x + m[3] * y + m[5])


def _xobjects(doc, xref):
    """{name: xref} of the XObject resources of a page or form (xref = the page/form object)."""
    t, v = doc.xref_get_key(xref, "Resources/XObject")
    if t == "xref":
        t, v = "dict", doc.xref_object(int(v.split()[0]), compressed=True)
    if t != "dict":
        return {}
    return {m.group(1): int(m.group(2)) for m in re.finditer(r"/([^\s/<>\[\]()]+)\s*(\d+)\s+0\s+R", v)}


def _fonts(doc, page):
    return {f[4]: re.sub(r"^[A-Z]{6}\+", "", f[3]) for f in page.get_fonts(full=True)}


def read_page(doc, pno=0, page_mm=None):
    """page_mm: the figure size in mm, when known. matplotlib writes the MediaBox rounded to about 1e-5 pt, while its
    drawing transform uses the exact figure height, so the y flip takes the exact height when it is given."""
    page = doc[pno]
    mb = [float(v) for v in doc.xref_get_key(page.xref, "MediaBox")[1].strip("[]").split()]
    if page_mm is not None:
        assert abs((mb[2] - mb[0]) * PT_MM - page_mm[0]) < 1e-3 and abs((mb[3] - mb[1]) * PT_MM - page_mm[1]) < 1e-3, (mb, page_mm)
        H = page_mm[1] / PT_MM
        pmm = [float(page_mm[0]), float(page_mm[1])]
    else:
        H = mb[3] - mb[1]
        pmm = [(mb[2] - mb[0]) * PT_MM, H * PT_MM]
    fonts = _fonts(doc, page)
    res = {"paths": [], "images": [], "forms": [], "texts": [], "dashes": [], "page_mm": pmm, "mediabox_pt": mb}

    def tomm(p):
        return (p[0] * PT_MM, (H - p[1]) * PT_MM)

    def run(data, ctm, xmap, depth):
        st = {"ctm": ctm, "fill": None, "stroke": None, "lw": 1.0, "dash": ([], 0.0), "fcs": "DeviceGray", "scs": "DeviceGray"}
        stack = []
        ops = []
        arr = None
        cur = []
        tm = tlm = (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)
        font = size = None
        for kind, val in _tokens(data):
            if kind == "op" and val == "[":
                arr = []
                continue
            if kind == "op" and val == "]":
                ops.append(("arr", arr))
                arr = None
                continue
            if arr is not None:
                arr.append(val)
                continue
            if kind != "op":
                ops.append((kind, val))
                continue
            a = [v for k, v in ops]
            ops = []
            m = st["ctm"]
            if val == "q":
                stack.append(dict(st))
            elif val == "Q":
                st = stack.pop()
            elif val == "cm":
                st["ctm"] = _mul(tuple(a[-6:]), m)
            elif val == "m":
                cur.append([("m", tomm(_apply(m, a[-2], a[-1])))])
            elif val == "l":
                cur[-1].append(("l", tomm(_apply(m, a[-2], a[-1]))))
            elif val == "c":
                for k in range(3):
                    cur[-1].append(("c", tomm(_apply(m, a[-6 + 2 * k], a[-5 + 2 * k]))))
            elif val in ("v", "y"):
                for k in range(2):
                    cur[-1].append((val, tomm(_apply(m, a[-4 + 2 * k], a[-3 + 2 * k]))))
            elif val == "re":
                x, y, w, h = a[-4:]
                cur.append([("re", tomm(_apply(m, px, py))) for px, py in ((x, y), (x + w, y), (x + w, y + h), (x, y + h))])
            elif val == "h":
                pass
            elif val in ("S", "s", "f", "F", "f*", "B", "B*", "b", "b*", "n"):
                if val != "n":
                    fill = val not in ("S", "s")
                    stroke = val in ("S", "s", "B", "B*", "b", "b*")
                    for sub in cur:
                        res["paths"].append({"pts": [p for _, p in sub], "ops": [o for o, _ in sub], "paint": val,
                                             "fill": st["fill"] if fill else None, "stroke": st["stroke"] if stroke else None,
                                             "lw": st["lw"] if stroke else None, "dash": st["dash"] if stroke else None,
                                             "depth": depth, "path_index": len(res["paths"])})
                cur = []
            elif val == "w":
                st["lw"] = a[-1]
            elif val == "d":
                st["dash"] = (list(a[-2]), a[-1])
                res["dashes"].append(tuple(a[-2]))
            elif val == "g":
                st["fill"] = (a[-1],) * 3
            elif val == "G":
                st["stroke"] = (a[-1],) * 3
            elif val == "rg":
                st["fill"] = tuple(a[-3:])
            elif val == "RG":
                st["stroke"] = tuple(a[-3:])
            elif val == "cs":
                st["fcs"] = a[-1]
            elif val == "CS":
                st["scs"] = a[-1]
            elif val in ("sc", "scn"):
                nums = [v for v in a if isinstance(v, float)]
                st["fill"] = tuple(nums[-3:]) if st["fcs"] == "DeviceRGB" else (nums[-1],) * 3
            elif val in ("SC", "SCN"):
                nums = [v for v in a if isinstance(v, float)]
                st["stroke"] = tuple(nums[-3:]) if st["scs"] == "DeviceRGB" else (nums[-1],) * 3
            elif val == "BT":
                tm = tlm = (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)
            elif val == "Tf":
                font, size = a[-2], a[-1]
            elif val in ("Td", "TD"):
                tlm = _mul((1.0, 0.0, 0.0, 1.0, a[-2], a[-1]), tlm)
                tm = tlm
            elif val == "Tm":
                tm = tlm = tuple(a[-6:])
            elif val in ("TJ", "Tj"):
                s = a[-1]
                raw = b"".join(v for v in s if isinstance(v, bytes)) if isinstance(s, list) else s
                trm = _mul(tm, m)
                res["texts"].append({"raw": raw, "font": fonts.get(font, font), "size": size, "origin": tomm((trm[4], trm[5])),
                                     "dir": (trm[0], trm[1])})
            elif val == "Do":
                name = a[-1]
                xr = xmap.get(name)
                sub = doc.xref_get_key(xr, "Subtype")[1] if xr else None
                if sub == "/Image":
                    corners = [tomm(_apply(m, px, py)) for px, py in ((0, 0), (1, 0), (0, 1), (1, 1))]
                    xs = [p[0] for p in corners]
                    ys = [p[1] for p in corners]
                    res["images"].append({"name": name, "xref": xr, "ctm": m, "bbox_mm": [min(xs), min(ys), max(xs), max(ys)]})
                elif sub == "/Form":
                    t, v = doc.xref_get_key(xr, "Matrix")
                    fm = tuple(float(x) for x in v.strip("[]").split()) if t == "array" else (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)
                    fctm = _mul(fm, m)
                    res["forms"].append({"name": name, "xref": xr, "origin": tomm((fctm[4], fctm[5]))})
                    run(doc.xref_stream(xr), fctm, _xobjects(doc, xr) or xmap, depth + 1)

    run(page.read_contents(), (1.0, 0.0, 0.0, 1.0, 0.0, 0.0), _xobjects(doc, page.xref), 0)
    return res


class Grid:
    """Nearest-point queries in mm (float64) on a uniform grid hash; exact fall-back to the full set when the 3 x 3
    neighbourhood is empty."""

    def __init__(self, pts, cell=0.05):
        import numpy as np
        self.np = np
        self.P = np.asarray(pts, float).reshape(-1, 2)
        self.cell = cell
        self.g = {}
        for i, (x, y) in enumerate(self.P):
            self.g.setdefault((int(x // cell), int(y // cell)), []).append(i)

    def dist(self, x, y):
        np = self.np
        kx, ky = int(x // self.cell), int(y // self.cell)
        idx = [i for dx in (-1, 0, 1) for dy in (-1, 0, 1) for i in self.g.get((kx + dx, ky + dy), [])]
        Q = self.P[idx] if idx else self.P
        if len(Q) == 0:
            return float("inf")
        return float(np.sqrt(((Q - np.array([x, y])) ** 2).sum(1)).min())


def is_page_background(path, page_mm, tol=1e-6):
    """The figure patch matplotlib paints first: a filled rectangle covering the whole page."""
    if path["fill"] is None or len(path["pts"]) != 4:
        return False
    xs = sorted({round(p[0], 6) for p in path["pts"]})
    ys = sorted({round(p[1], 6) for p in path["pts"]})
    return (len(xs) == 2 and len(ys) == 2 and abs(xs[0]) < tol and abs(ys[0]) < tol
            and abs(xs[1] - page_mm[0]) < 1e-4 and abs(ys[1] - page_mm[1]) < 1e-4)
