"""Registry batch R3 (lead decision (d)/(e), 2026-12-09): values of the two frozen MATLAB figure inputs and the
display constants of the MATLAB figure code, read on the Mac Studio. Stdlib plus scipy.io only (loadmat); every
array is turned into Python lists before any arithmetic.

Run on the Mac Studio, inputs read-only, the script piped on stdin (nothing written on the remote but the output):
  ssh $RSA_MEEG_HOST "nice -n 10 env PYTHONDONTWRITEBYTECODE=1 <venv>/bin/python3 -I -B - \
      --v <V> --out <V>/figures/v4/values_r3/r3_mat_values.json --script-md5 <md5 of this file> \
      --script-path v4/local_integrity/code/derive_r3/derive_r3_mat_remote.py" < derive_r3_mat_remote.py

Inputs (all under V = revision_20261204_v3, read-only):
  figures/matlab_v4/work/v4/fig3a_inputs.mat, figS9_inputs.mat   the figure inputs (the drawn values)
  figures/matlab_v4/work/v4/export_inputs_v4.json                 the export record (second file: cross-checks)
  figures/matlab_v4/code/*.m, export_inputs_v4.py                 the figure code (named-pattern constants)
  figures/chk_fig/code/chk_fig4c_midline.py                       CHK-FIG's midline split (second file, |x| rule)
Every value is read from a file or from a code line by a named pattern; the script types no value. Each code constant
records the code file's md5, the pattern, the line number and the matched line, and, where a second file states the
same constant, that file's md5, line and value (asserted equal). Output: one JSON with provenance (script path + md5
as piped, input paths + md5, UTC time).
"""
import argparse
import hashlib
import json
import math
import os
import re
import sys
import time

import scipy
import scipy.io as sio


def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


INPUTS = {}


def inp(path):
    INPUTS[path] = md5(path)
    return path


def code_const(path, name, pattern, conv):
    """The one line of `path` matching `pattern` (exactly one match required); value = conv(group 1)."""
    inp(path)
    rx = re.compile(pattern)
    hits = [(i + 1, ln.rstrip("\n")) for i, ln in enumerate(open(path, encoding="utf-8")) if rx.search(ln)]
    if len(hits) != 1:
        raise SystemExit(f"{name}: pattern {pattern!r} matches {len(hits)} lines of {path}")
    no, line = hits[0]
    return {"name": name, "value": conv(rx.search(line).group(1)), "file": path, "file_md5": INPUTS[path],
            "pattern": pattern, "line_no": no, "line": line.strip()}


def second(rec, path, pattern, conv, label):
    """Cross-check a code constant against a second file (same value required)."""
    c = code_const(path, rec["name"] + ":" + label, pattern, conv)
    if c["value"] != rec["value"]:
        raise SystemExit(f"{rec['name']}: {rec['value']!r} in {rec['file']} but {c['value']!r} in {path}")
    rec.setdefault("second_files", []).append({k: c[k] for k in ("file", "file_md5", "pattern", "line_no", "line",
                                                                 "value")})
    return rec


def flat(a):
    """A scipy array (or scalar) as a flat Python list (C order)."""
    if hasattr(a, "tolist"):
        x = a.tolist()
    else:
        x = a
    out = []

    def rec(v):
        if isinstance(v, list):
            for w in v:
                rec(w)
        else:
            out.append(v)
    rec(x)
    return out


def rows(a):
    x = a.tolist()
    return x if isinstance(x[0], list) else [x]


def floor_sig(v, sig):
    """The rule of mv4_floor_sig.m (read and recorded below), in floating point as MATLAB evaluates it."""
    if v == 0:
        return 0.0
    d = 10.0 ** (math.floor(math.log10(abs(v))) - (sig - 1))
    return math.copysign(math.floor(abs(v) / d) * d, v)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--script-md5", required=True)
    ap.add_argument("--script-path", required=True)
    a = ap.parse_args()
    t0 = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    V = a.v.rstrip("/")
    M = V + "/figures/matlab_v4"
    out_dir = V + "/figures/v4/values_r3"
    if os.path.dirname(os.path.abspath(a.out)) != out_dir:
        raise SystemExit("output must go to " + out_dir)
    code = M + "/code/"
    num = lambda s: float(s) if "." in s else int(s)  # noqa: E731
    res = {"schema": "v4-r3-mat-1", "what": "values of fig3a_inputs.mat and figS9_inputs.mat and display constants of "
                                            "the MATLAB figure code, for registry batch R3", "code_constants": {}}
    C = res["code_constants"]

    # ---------------------------------------------------------------- code constants (named patterns)
    cfg = code + "v4_cfg.m"
    C["fig3a_clim_db"] = code_const(cfg, "fig3a_clim_db", r"^C\.fig3a_clim_db = ([0-9.]+);", num)
    C["fig3a_clim_db"]["used_by"] = code_const(code + "v4_fig3a.m", "fig3a_clim_db:used_by", r"^lim = C\.(fig3a_clim_db);",
                                               str)
    C["fig3a_n_lh_vertices"] = code_const(code + "v4_fig3a.m", "fig3a_n_lh_vertices", r"^NS = (\d+);", int)
    C["disp_thr_ratio"] = code_const(cfg, "disp_thr_ratio", r"^C\.disp_thr_ratio = ([0-9.]+);", num)
    second(C["disp_thr_ratio"], code + "v4_fig2e.m", r"Colour where the interpolated ratio >= ([0-9.]+) \(display",
           num, "v4_fig2e_header")
    C["disp_thr_ratio"]["shared_with"] = code_const(code + "v4_fig2e.m", "fig2e_figS8_shared",
                                                    r"'shared_with', '(Fig2e and FigS8)[^']*'", str)
    C["midline_mm"] = code_const(cfg, "midline_mm", r"^C\.midline_mm = ([0-9.]+);", num)
    second(C["midline_mm"], V + "/figures/chk_fig/code/chk_fig4c_midline.py",
           r'"midline_abs_x_le_5mm": \[stems\[i\] for i in idx if abs\(xmm\[i\]\) <= ([0-9.]+)\]', num,
           "chk_fig4c_midline")
    C["smooth_iter"] = code_const(cfg, "smooth_iter", r"^C\.smooth_iter = (\d+);", int)
    C["figS7_clim_t"] = code_const(cfg, "figS7_clim_t", r"^C\.figS7_clim_t = ([0-9.]+);", num)
    C["figS7_clim_t"]["used_by"] = code_const(code + "v4_figS7.m", "figS7_clim_t:used_by", r"^lim = C\.(figS7_clim_t);",
                                              str)
    second(C["figS7_clim_t"], code + "v4_figS7.m", r"'vertex-maps beyond \+-([0-9.]+)'", num, "v4_figS7_numrec")
    tdisp = code + "mv4_truth_display.m"
    C["b9_fragment_max_vertices"] = code_const(tdisp, "b9_fragment_max_vertices", r"^\s*small = find\(sz <= (\d+)\);",
                                               int)
    second(C["b9_fragment_max_vertices"], tdisp, r"of <= (\d+) vertices are omitted", int, "docstring")
    C["b9_hole_size_filled"] = code_const(tdisp, "b9_hole_size_filled",
                                          r"single = ismember\(cb\(:\), holes\(sz\(holes\) == (\d+)\)\);", int)
    C["floor_sig_rule"] = code_const(code + "mv4_floor_sig.m", "floor_sig_rule",
                                     r"^(d = 10 \^ \(floor\(log10\(abs\(v\)\)\) - \(sig - 1\)\);)$", str)
    s9 = code + "v4_figS9.m"
    C["figS9_sig_rsa"] = code_const(s9, "figS9_sig_rsa", r"^tr_ = mv4_floor_sig\(vr, (\d+)\);", int)
    C["figS9_sig_enc"] = code_const(s9, "figS9_sig_enc", r"^te = mv4_floor_sig\(ve, (\d+)\);", int)
    C["figS9_sig_ctf"] = code_const(s9, "figS9_sig_ctf", r"^tc = mv4_floor_sig\(vc, (\d+)\);", int)
    C["figS2_sig"] = code_const(code + "v4_figS2.m", "figS2_sig", r"^tv = mv4_floor_sig\(vmax, (\d+)\);", int)
    ex = code + "export_inputs_v4.py"
    C["export_dists"] = code_const(ex, "export_dists", r'^DISTS = \(("crossnobis", "correlation")\)$',
                                   lambda s: [x.strip().strip('"') for x in s.split(",")])
    C["export_n_vertices"] = code_const(ex, "export_n_vertices", r"^NT = (\d+)$", int)

    # ---------------------------------------------------------------- export record (second file)
    rec_p = inp(M + "/work/v4/export_inputs_v4.json")
    rec = json.load(open(rec_p))
    chk = rec["checks"]

    # ---------------------------------------------------------------- Fig 3a (fig3a_inputs.mat)
    p3 = inp(M + "/work/v4/fig3a_inputs.mat")
    if rec["outputs_md5"]["fig3a_inputs.mat"] != INPUTS[p3]:
        raise SystemExit("fig3a_inputs.mat differs from the export record")
    D = sio.loadmat(p3, squeeze_me=True, struct_as_record=False)
    NS = C["fig3a_n_lh_vertices"]["value"]
    lim = C["fig3a_clim_db"]["value"]
    ratio = flat(D["ratio_db"])
    if len(ratio) != 2 * NS or not all(math.isfinite(x) for x in ratio[:NS]) or \
            not all(math.isnan(x) for x in ratio[NS:]):
        raise SystemExit("ratio_db layout differs from the v4_fig3a.m assertion")
    f3 = {"n_lh_vertices": NS, "ratio_clim_db": lim,
          "n_beyond_clim": sum(1 for x in ratio[:NS] if abs(x) > lim),
          "ratio_lh_min": min(ratio[:NS]), "ratio_lh_max": max(ratio[:NS])}
    f3["frac_beyond_clim"] = f3["n_beyond_clim"] / NS
    if [f3["ratio_lh_min"], f3["ratio_lh_max"]] != chk["Fig3a"]["ratio_lh_min_max"] or \
            chk["Fig3a"]["ratio_lh_finite"] != NS:
        raise SystemExit("Fig3a ratio range differs from the export record")
    for s in ("HG", "STG", "IFG"):
        ix = flat(D["patch_" + s])
        if not all(float(x).is_integer() and 1 <= x <= NS for x in ix):
            raise SystemExit(f"patch_{s}: indices outside 1..NS")
        f3["patch_union_vertices_" + s] = len({int(x) for x in ix})
        f3["patch_index_entries_" + s] = len(ix)
    f3["n_heads_expB"] = int(flat(D["n_heads_expB"])[0])
    res["fig3a"] = f3

    # ---------------------------------------------------------------- Fig S9 (figS9_inputs.mat)
    p9 = inp(M + "/work/v4/figS9_inputs.mat")
    if rec["outputs_md5"]["figS9_inputs.mat"] != INPUTS[p9]:
        raise SystemExit("figS9_inputs.mat differs from the export record")
    D = sio.loadmat(p9, squeeze_me=True, struct_as_record=False)
    RM, RS = rows(D["rsa_mean"]), rows(D["rsa_shown"])
    EM, ES = rows(D["enc_mean"]), rows(D["enc_shown"])
    valid = flat(D["enc_valid"])
    CT = rows(D["ctf_pm"])
    vr = max(max([0.0] + [abs(m) for m, s in zip(RM[k], RS[k]) if s]) for k in range(len(RM)))
    ve = max(max([0.0] + [abs(m) for m, s in zip(EM[k], ES[k]) if s]) for k in range(len(EM)))
    vc = max(x for r in CT for x in r if not math.isnan(x))
    st = {"vmax_rsa": float(flat(D["vmax_rsa"])[0]), "vmax_enc": float(flat(D["vmax_enc"])[0]),
          "ctf_max": float(flat(D["ctf_max"])[0])}
    for k, w in (("vmax_rsa", vr), ("vmax_enc", ve), ("ctf_max", vc)):
        if abs(st[k] - w) >= 1e-12:
            raise SystemExit(f"FigS9 {k}: stored {st[k]!r}, recomputed {w!r}")
    xs = {"vmax_rsa": chk["FigS9"]["vmax_rsa"], "vmax_enc": chk["FigS9"]["vmax_enc"],
          "ctf_max": chk["FigS9"]["ctf_max_per_mille"]}
    if xs != st:
        raise SystemExit("FigS9 limits differ from the export record")
    f9 = dict(st)
    f9["end_tick_rsa"] = floor_sig(st["vmax_rsa"], C["figS9_sig_rsa"]["value"])
    f9["end_tick_enc"] = floor_sig(st["vmax_enc"], C["figS9_sig_enc"]["value"])
    f9["end_tick_ctf"] = floor_sig(st["ctf_max"], C["figS9_sig_ctf"]["value"])
    f9["n_vertices"] = len(valid)
    f9["n_vertices_without_encoding_data"] = sum(1 for x in valid if not x)
    if f9["n_vertices_without_encoding_data"] != chk["FigS9"]["n_vertices_without_data"]:
        raise SystemExit("FigS9 vertices without data differ from the export record")
    f9["rows"] = [str(x) for x in flat(D["rows"])]
    res["figS9"] = f9

    # ---------------------------------------------------------------- export record values (second file)
    res["export_record"] = {"file": rec_p, "md5": INPUTS[rec_p],
                            "FigS2": {"vmax": chk["FigS2"]["vmax"], "n_nan": chk["FigS2"]["n_nan"]},
                            "FigS7": {"n_beyond_6_shown": chk["FigS7"]["n_beyond_6_shown"],
                                      "n_shown_vertex_maps": chk["FigS7"]["n_shown_vertex_maps"],
                                      "n_maps": chk["FigS7"]["n_maps"], "layers": chk["FigS7"]["layers"]},
                            "FigS9": {"n_vertices_without_data": chk["FigS9"]["n_vertices_without_data"],
                                      "vmax_rsa": chk["FigS9"]["vmax_rsa"], "vmax_enc": chk["FigS9"]["vmax_enc"],
                                      "ctf_max_per_mille": chk["FigS9"]["ctf_max_per_mille"]}}
    res["provenance"] = {"script": a.script_path, "script_md5_as_piped": a.script_md5, "run": "stdin on the Mac Studio",
                         "python": sys.version.split()[0], "scipy": scipy.__version__,
                         "inputs_md5": dict(sorted(INPUTS.items())), "start_utc": t0,
                         "end_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    os.makedirs(out_dir, exist_ok=True)
    tmp = a.out + ".part"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
        f.write("\n")
    os.replace(tmp, a.out)
    print(json.dumps({"out": a.out, "md5": md5(a.out), "fig3a": f3, "figS9": {k: v for k, v in f9.items()
                                                                               if k != "rows"}}))


if __name__ == "__main__":
    main()
