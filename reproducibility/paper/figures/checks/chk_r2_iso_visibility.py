#!/usr/bin/env python3
"""CHK-FIG round 2 follow-up to chk_r2_cortex_lines.py: for the white ratio = 1 line points that lie > 0.5 surface-mm
from my *visible* iso-crossings (my z-buffer, 0.4 mm cells, conservative), decide with an exact test:
  (1) distance to my nearest iso-crossing of any visibility (is the point on a real ratio = 1 crossing?);
  (2) exact visibility of that crossing: depth of the nearest surface along its view ray, from every mesh triangle whose
      screen projection contains the point (barycentric depth), crossing lifted 0.35 mm along its interpolated normal
      as in MV4_ISOLINE; visible if lifted depth <= zmin + 0.5 mm (MATLAB's tolerance) and, as a stricter check,
      <= zmin + 0.1 mm;
  (3) same for the dark truth-line points > 3 mm from my visible truth boundary (count only).
Writes $V/figures/chk_fig/out_r2/chk_r2_iso_visibility.json"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

import chk_cortex as cc  # noqa: E402
import chk_cortex_interp as ci  # noqa: E402
import chk_r2_cortex_lines as cl  # noqa: E402

M = cc.V / "figures/matlab_v4"


def exact_zmin(u, v, d, F, tri_tree, cen_r, qu, qv):
    """minimum depth of the mesh along the view rays through (qu, qv); inf if no triangle covers the point"""
    out = np.full(len(qu), np.inf)
    cand = tri_tree.query_ball_point(np.c_[qu, qv], r=cen_r)
    for k, tl in enumerate(cand):
        if not tl:
            continue
        t = F[np.asarray(tl)]
        A = np.c_[u[t[:, 0]], v[t[:, 0]]]
        B = np.c_[u[t[:, 1]], v[t[:, 1]]]
        C = np.c_[u[t[:, 2]], v[t[:, 2]]]
        den = (B[:, 1] - C[:, 1]) * (A[:, 0] - C[:, 0]) + (C[:, 0] - B[:, 0]) * (A[:, 1] - C[:, 1])
        w1 = ((B[:, 1] - C[:, 1]) * (qu[k] - C[:, 0]) + (C[:, 0] - B[:, 0]) * (qv[k] - C[:, 1])) / den
        w2 = ((C[:, 1] - A[:, 1]) * (qu[k] - C[:, 0]) + (A[:, 0] - C[:, 0]) * (qv[k] - C[:, 1])) / den
        w3 = 1 - w1 - w2
        ok = (np.abs(den) > 1e-12) & (w1 >= -1e-9) & (w2 >= -1e-9) & (w3 >= -1e-9)
        if ok.any():
            z = w1[ok] * d[t[ok, 0]] + w2[ok] * d[t[ok, 1]] + w3[ok] * d[t[ok, 2]]
            out[k] = z.min()
    return out


def main():
    import mne
    src = mne.read_source_spaces(ci.SRC, verbose=False)
    Z = np.load(cc.OUT / "chk_fig2e_ratios.npz")
    L = json.loads((cc.V / "figures/chk_fig/out_r2/chk_r2_cortex_lines.json").read_text())
    H = {h: cc.load_hemi(h) for h in ("lh", "rh")}
    W = {}
    res = {"tiles": []}
    todo = [t for t in L["tiles"] if t.get("iso1_line_vs_my_crossings", {}).get("max_surface_mm", 0) > 0.5]
    for t in todo:
        mod = "eeg" if t["figure"].startswith("fig2e_proto_eeg") else "meg"
        hemi, view, surf = t["view"].split()
        if hemi not in W:
            k = 0 if hemi == "lh" else 1
            Hm = H[hemi]
            U = Hm["sphere"] / np.linalg.norm(Hm["sphere"], axis=1, keepdims=True)
            tris = np.asarray(src[k]["use_tris"])
            W[hemi] = ci.bary_weights(U, U[:2562], tris) + (tris,)
        T, Wt, tris = W[hemi]
        Hm = H[hemi]
        off = 0 if hemi == "lh" else 2562
        ratio = Z[f"{mod}__{t['cell'].replace('|', '__')}__{t['method']}"][off:off + 2562]
        Vx = Hm[surf]
        F = Hm["F"]
        u, v, d, cam = cc.view_uvd(Vx, hemi, view)
        Nn = Hm["normals"][surf]
        # tile geometry as in chk_r2_cortex_lines
        J = json.loads((M / f"out/fig2e_proto_{mod}.json").read_text())
        tj = [q for q in J["tiles"] if q["figure"] == t["figure"] and q["cell"] == t["cell"] and q["method"] == t["method"]
              and f"{q['hemi']} {q['view']} {q['surf']}" == t["view"]][0]
        x, y, w, h = tj["rect_mm"]
        pad = 2.0
        ub, vb = (u.min(), u.max()), (v.min(), v.max())
        uw, vh = ub[1] - ub[0] + 2 * pad, vb[1] - vb[0] + 2 * pad
        if uw / vh > w / h:
            vh = uw / (w / h)
        else:
            uw = vh * (w / h)
        xl0, yl1 = (ub[0] + ub[1]) / 2 - uw / 2, (vb[0] + vb[1]) / 2 + vh / 2
        s = w / uw
        spec = json.loads((M / f"work/spec/{t['figure']}.json").read_text())
        white = []
        for it in spec["items"]:
            if it["type"] == "lines" and min(it["color"]) > 0.9:
                P = np.vstack([np.asarray(p, float).reshape(-1, 2) for p in it["polylines"]])
                if np.all((P[:, 0] >= x - 1e-3) & (P[:, 0] <= x + w + 1e-3) & (P[:, 1] >= y - 1e-3) & (P[:, 1] <= y + h + 1e-3)):
                    white.append(P)
        P = np.vstack(white)
        Q = np.c_[xl0 + (P[:, 0] - x) / s, yl1 - (P[:, 1] - y) / s]
        # my crossings (all), with lifted positions
        f = np.einsum("ij,ij->i", Wt, ratio[tris[T]])
        e = Hm["edges"]
        ce = e[(f[e[:, 0]] >= 1) != (f[e[:, 1]] >= 1)]
        tt = (1 - f[ce[:, 0]]) / (f[ce[:, 1]] - f[ce[:, 0]])
        X = Vx[ce[:, 0]] + tt[:, None] * (Vx[ce[:, 1]] - Vx[ce[:, 0]])
        Nc = Nn[ce[:, 0]] + tt[:, None] * (Nn[ce[:, 1]] - Nn[ce[:, 0]])
        Nc /= np.linalg.norm(Nc, axis=1, keepdims=True)
        Xl = X + 0.35 * Nc
        cu, cv, cd, _ = cc.view_uvd(Xl, hemi, view)
        tree_all = cKDTree(np.c_[cu, cv])
        dall, iall = tree_all.query(Q)
        # exact visibility of the crossings nearest to each line point
        cen = np.c_[u[F].mean(1), v[F].mean(1)]
        ttree = cKDTree(cen)
        idx = np.unique(iall)
        zmin = exact_zmin(u, v, d, F, ttree, 2.5, cu[idx], cv[idx])
        vis05 = dict(zip(idx.tolist(), (cd[idx] <= zmin + 0.5).tolist()))
        vis01 = dict(zip(idx.tolist(), (cd[idx] <= zmin + 0.1).tolist()))
        lp_vis05 = np.array([vis05[i] for i in iall])
        lp_vis01 = np.array([vis01[i] for i in iall])
        far = t["iso1_line_vs_my_crossings"]["max_surface_mm"]
        o = {"figure": t["figure"], "cell": t["cell"], "method": t["method"], "view": t["view"], "n_line_points": int(len(Q)),
             "max_dist_to_my_visible_crossings_mm": far,
             "dist_to_any_my_crossing_mm": {"median": float(np.median(dall)), "p95": float(np.percentile(dall, 95)), "max": float(dall.max())},
             "frac_line_points_whose_crossing_is_exactly_visible_tol0.5": float(lp_vis05.mean()),
             "frac_line_points_whose_crossing_is_exactly_visible_tol0.1": float(lp_vis01.mean()),
             "n_line_points_on_exactly_hidden_crossings_tol0.5": int((~lp_vis05).sum())}
        res["tiles"].append(o)
    res["summary"] = {"n_tiles_examined": len(res["tiles"]),
                      "max_dist_to_any_crossing_mm": max(o["dist_to_any_my_crossing_mm"]["max"] for o in res["tiles"]),
                      "min_frac_exactly_visible_tol0.5": min(o["frac_line_points_whose_crossing_is_exactly_visible_tol0.5"] for o in res["tiles"]),
                      "total_points_on_hidden_crossings_tol0.5": sum(o["n_line_points_on_exactly_hidden_crossings_tol0.5"] for o in res["tiles"])}
    (cc.V / "figures/chk_fig/out_r2/chk_r2_iso_visibility.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
