#!/usr/bin/env python3
"""export_inputs_v4.py (EXEC-FIG, stage 1, 2026-12-08): inputs for the v4 map packages Fig3a, FigS2, FigS7, FigS9.

Reads the stored result files read-only and writes MATLAB inputs plus a check record to
$M/work/v4/{fig3a,figS2,figS7,figS9}_inputs.mat and $M/work/v4/export_inputs_v4.json (M = figures/matlab_v4).
Nothing here computes a statistic anew; it selects, reshapes and re-identifies:
  * ico4 adjacency from fsaverage-ico4-src.fif use_tris (asserted 15,360 edges, both hemispheres, no cross edges);
  * cluster sets to outline (v3 rule, figlib/figS7.py/fig6.py): every cluster with p_fwer < alpha (config_A.json
    stats/alpha) solid; where none, the largest cluster (most nodes; first in the stored order on ties) dashed;
  * Exp E window clusters (group_e17.json stores at most 50 nodes per cluster): re-identified from the stored group
    t maps (e17_maps.npz <M>_<item>_t) as sign-separated connected components of |t| > threshold_t on the ico4
    adjacency; a stored cluster is accepted only if sign, n_nodes, mass (relative difference <= 1e-9) and its stored
    node prefix all match one component. The same re-identification is run on every v3 map used (complete node
    lists) as a check of the adjacency and the threshold rule.
  * shown masks and colour limits as in v3 (fig6.py: finite & |t| >= threshold_t (& valid_all); limit = max |mean|
    over the shown vertices of a block; CTF per mille, no mask; figS2.py: max |value| over all listeners).
fmt_p is copied from v3 figures/code/figlib.py (md5 fff5103bb0c9bad2f5ee51f4c9494c40), unchanged.
Run: OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 nice -n 10 $R/venv/bin/python -I -B export_inputs_v4.py
"""
import hashlib
import json
import time
from pathlib import Path

import mne
import numpy as np
import scipy
import scipy.io as sio
from scipy import sparse
from scipy.sparse.csgraph import connected_components

R = Path(__import__("os").environ["RSA_MEEG_ROOT"])
V = R / "revision_20261204_v3"
M = V / "figures/matlab_v4"
OUT = M / "work/v4"
GRP = V / "real/results/group"
E17 = V / "real/q2mod/results/e17"
EXB = V / "sim/q2mod/results"
Q2C = V / "sim/q2mod/cache"
SRC = R / "analysis/corrected_MEG_anatomical_geometry_v1/fsaverage-ico4-src.fif"
CFG = V / "figures/inputs/config_A.json"
EXPECT = {  # MAP_SPEC_V4 section 2 (read in stage 0)
    GRP / "C4_maps.npz": "58f75a3ef817e49bab02d2f93bfc161e",
    GRP / "group_c4.json": "094215d61178993a018d832820627f88",
    GRP / "srcregr_maps.npz": "248e71c3f97bf75bc08ebfc0247b7b4e",
    GRP / "group_srcregr.json": "f0ececa25587823ab1af52910d39c7e2",
    GRP / "group_ctf_maps.npz": "8f9a83e2d988219bd5e08ced3633a55c",
    GRP / "theory_c4_maps.npz": "f8c816533aaadb0c14bc091b79ef2099",
    GRP / "group_theory_c4.json": "ab772dd2c90d206339488fe4490b87f6",
    E17 / "e17_maps.npz": "94c673b99f93a4a33d15fe097d0dc342",
    E17 / "group_e17.json": "442201e5d582d315aacfa500436a5132",
    EXB / "expB_maps.npz": "82e0bfb8fc1a2446daab8c6b0517018d",
    EXB / "expB_physics.json": "21547ec951f97e51e3f708dfc705edd8",
    Q2C / "q2_group.npz": "03041e6f1ce04822481ef6b57303e645",
    SRC: "888792b7d44a7d48b408b46c25ae90ee",
    CFG: "5eebb3218cffed1983852cb74da36159",
}
SITES = ("HG", "STG", "IFG")
OPS = ("MEG", "EEG", "JOINT")
ITEMS = ("A1", "B1", "A1_minus_B1")
E_METHODS = ("M1", "M2d", "M2e")
DISTS = ("crossnobis", "correlation")
NS = 2562
NT = 5124
MASS_TOL = 1e-9


def md5(p):
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


def fmt_p(p, n_signs=None):
    """p for display: exact sign-flip minimum shown as k/N when p*N is a small integer, else 2 s.f."""
    if n_signs:
        k = p * n_signs
        if abs(k - round(k)) < 1e-6 and round(k) <= 2:  # lint: param (k/N display rule for the smallest exact p)
            return f"{int(round(k))}/{int(n_signs):,}"
    if p >= 0.1:  # lint: param (display rule: 2 decimals at p >= .1)
        return f"{p:.2f}"
    return f"{p:.2g}" if p >= 0.0001 else f"{p:.1e}"  # lint: param (display rule)


def adjacency():
    src = mne.read_source_spaces(str(SRC), verbose="error")
    assert len(src) == 2 and [int(s["id"]) for s in src] == [101, 102]
    edges, off = [], 0
    for s in src:
        vno = np.asarray(s["vertno"])
        assert np.array_equal(vno, np.arange(NS)), "ico4 vertno is not 0..2561"
        ut = np.asarray(s["use_tris"])
        assert ut.shape == (5120, 3) and ut.max() < NS
        tri = np.searchsorted(vno, ut)
        e = np.vstack([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]])
        edges.append(np.unique(np.sort(e, 1), axis=0) + off)
        off += NS
    edges = np.vstack(edges)
    A = sparse.coo_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(NT, NT))
    A = ((A + A.T) > 0).astype(np.int8).tocsr()
    cross = int(np.sum((edges[:, 0] < NS) != (edges[:, 1] < NS)))
    return A, {"n_edges": int(len(edges)), "n_cross_hemisphere_edges": cross, "src_md5": md5(SRC)}


def components(t, thr, A):
    out = []
    for sign, m in (("positive", t > thr), ("negative", t < -thr)):
        idx = np.flatnonzero(np.isfinite(t) & m)
        if idx.size == 0:
            continue
        nc, lab = connected_components(A[idx][:, idx], directed=False)
        for c in range(nc):
            nodes = np.sort(idx[lab == c])
            out.append({"sign": sign, "nodes": nodes, "n_nodes": int(nodes.size), "mass": float(t[nodes].sum())})
    return out


def reidentify(res, t, A, where):
    """Match every stored cluster of a result entry to one recomputed component. Returns per-cluster full node lists."""
    thr = float(res["threshold_t"])
    comp = components(t, thr, A)
    stored = res["clusters"]
    used, full, rows = set(), [], []
    for i, c in enumerate(stored):
        sn = np.asarray(c["nodes"], int)
        cand = []
        for j, q in enumerate(comp):
            if j in used or q["sign"] != c["sign"] or q["n_nodes"] != int(c["n_nodes"]):
                continue
            rel = abs(q["mass"] - float(c["mass"])) / max(1.0, abs(float(c["mass"])))
            pref = bool(np.array_equal(q["nodes"][:sn.size], sn))
            if rel <= MASS_TOL and pref:
                cand.append((j, rel))
        assert len(cand) == 1, f"{where}: stored cluster {i} matched {len(cand)} components"
        j, rel = cand[0]
        used.add(j)
        full.append(comp[j]["nodes"])
        rows.append({"index": i, "sign": c["sign"], "n_nodes": int(c["n_nodes"]), "n_nodes_stored": int(sn.size),
                     "mass_rel_diff": rel, "stored_prefix_equal": True})
    return full, {"where": where, "threshold_t": thr, "n_stored": len(stored), "n_recomputed": len(comp),
                  "all_stored_matched": len(used) == len(stored), "complete_list": len(comp) == len(stored),
                  "n_truncated_in_store": int(sum(r["n_nodes_stored"] < r["n_nodes"] for r in rows)),
                  "max_mass_rel_diff": max([r["mass_rel_diff"] for r in rows], default=0.0)}


def draw_sets(res, full, alpha, key_prefix, key_style, src_name):
    """v3 rule: all clusters with p < alpha solid; where none, the largest dashed. Annotation as v3 (largest shown)."""
    cl = res["clusters"]
    ns = res["n_signs"]
    sig = [i for i, c in enumerate(cl) if c["p_fwer"] < alpha]
    if sig:
        draw = [(i, "solid") for i in sig]
        lead = sorted(sig, key=lambda i: -cl[i]["n_nodes"])[0]          # stable: first on ties
        txt = f"{cl[lead]['n_nodes']:,} vertices, p = {fmt_p(cl[lead]['p_fwer'], ns)}"
    elif cl:
        lead = max(range(len(cl)), key=lambda i: cl[i]["n_nodes"])      # first maximal
        draw = [(lead, "dashed")]
        txt = f"largest {cl[lead]['n_nodes']:,} vertices, p = {fmt_p(cl[lead]['p_fwer'], ns)}"
    else:
        lead, draw, txt = None, [], ""
    sets = np.zeros((len(draw), NT), bool)
    for k, (i, _) in enumerate(draw):
        sets[k, full[i]] = True
        assert sets[k].sum() == cl[i]["n_nodes"]
    if key_style == "v3":
        keys = {f: f"{key_prefix}/clusters/{lead}/{f}" for f in ("n_nodes", "p_fwer")} if lead is not None else {}
    else:
        keys = {f: f"{key_prefix}.clusters.{lead}.{f}" for f in ("n_nodes", "p_fwer")} if lead is not None else {}
    info = {"source": src_name, "n_signs": ns, "alpha": alpha, "n_significant": len(sig),
            "drawn": [{"index": i, "style": s, "sign": cl[i]["sign"], "n_nodes": cl[i]["n_nodes"], "p_fwer": cl[i]["p_fwer"]}
                      for i, s in draw],
            "annotated_index": lead, "annotation": txt,
            "annotated_n_nodes": cl[lead]["n_nodes"] if lead is not None else None,
            "annotated_p_fwer": cl[lead]["p_fwer"] if lead is not None else None, "keys": keys}
    return sets, [s for _, s in draw], info


def objarr(lst):
    a = np.empty((len(lst),), dtype=object)
    for i, v in enumerate(lst):
        a[i] = v
    return a


def main():
    t0 = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    OUT.mkdir(parents=True, exist_ok=True)
    rec = {"inputs_md5": {}, "checks": {}}
    for p, h in EXPECT.items():
        got = md5(p)
        assert got == h, f"input md5 differs: {p} {got} != {h}"
        rec["inputs_md5"][str(p)] = got
    alpha = float(json.loads(CFG.read_text())["stats"]["alpha"]["value"])
    rec["alpha"] = {"value": alpha, "source": f"{CFG}:stats/alpha/value"}
    A, ainfo = adjacency()
    assert ainfo["n_edges"] == 15360 and ainfo["n_cross_hemisphere_edges"] == 0, ainfo
    rec["adjacency"] = ainfo

    # ------------------------------------------------------------------ Fig3a (Exp B)
    zb = np.load(EXB / "expB_maps.npz")
    phys = json.loads((EXB / "expB_physics.json").read_text())
    zq = np.load(Q2C / "q2_group.npz")
    ratio = np.asarray(zb["gen_sens_ratio_EEGpertGM_MEG_db"], float)
    nh = np.asarray(zb["gen_sens_ratio_EEGpertGM_MEG_db__n_heads"])
    assert np.all(np.isfinite(ratio[:NS])) and np.all(np.isnan(ratio[NS:]))
    D = {"ratio_db": ratio, "ratio_n_heads": nh.astype(float)}
    c3 = {"ratio_key": "expB_maps.npz:gen_sens_ratio_EEGpertGM_MEG_db", "ratio_lh_finite": int(np.isfinite(ratio[:NS]).sum()),
          "ratio_rh_nan": int(np.isnan(ratio[NS:]).sum()), "ratio_n_heads_lh_unique": sorted(set(nh[:NS].tolist())),
          "ratio_lh_min_max": [float(ratio[:NS].min()), float(ratio[:NS].max())], "halfmax": {}, "patch": {}}
    for s in SITES:
        p = np.asarray(zq[f"patchfs_{s}_15"], int)
        assert p.min() >= 0 and p.max() < NS and np.unique(p).size == p.size
        D[f"patch_{s}"] = (p + 1).astype(float)
        c3["patch"][s] = {"n": int(p.size), "all_lh": True, "source": f"q2_group.npz:patchfs_{s}_15"}
        for op in OPS:
            f = np.asarray(zb[f"psfmean_{op}_{s}_15"], float)
            assert np.array_equal(f, np.asarray(zq[f"psfmean_{op}_{s}_15"], float)), "expB and q2_group psfmean differ"
            hm = f >= 0.5 * np.nanmax(f)
            key_n = phys["group_sites"][s]["psf_prediction_inversion_forward"][op]["n_halfmax_vertices"]
            D[f"psf_{op}_{s}"] = f
            D[f"hm_{op}_{s}"] = hm
            c3["halfmax"][f"{op}_{s}"] = {"n": int(hm.sum()), "n_rh": int(hm[NS:].sum()), "expB_physics_n_halfmax_vertices": key_n,
                                         "equal": int(hm.sum()) == int(key_n), "psf_max": float(np.nanmax(f)),
                                         "source": f"expB_maps.npz:psfmean_{op}_{s}_15 >= 0.5 x max"}
            assert int(hm.sum()) == int(key_n) and hm[NS:].sum() == 0
    D["n_heads_expB"] = float(len(phys["heads"]))
    sio.savemat(OUT / "fig3a_inputs.mat", D, do_compression=False, oned_as="column")
    rec["checks"]["Fig3a"] = c3

    # ------------------------------------------------------------------ FigS2 (per-listener C4 A1, M2)
    z4 = np.load(GRP / "C4_maps.npz")
    j4 = json.loads((GRP / "group_c4.json").read_text())
    win = j4["c4_window_ms"] if "c4_window_ms" in j4 else None
    wkey = [k for k in j4 if k.startswith("crossnobis/A1/window_")][0].split("/")[-1]
    per = np.asarray(z4["crossnobis_A1_per_participant"], float)
    subs = [str(x) for x in z4["crossnobis_A1_subjects"]]
    assert per.shape == (len(subs), NT) and len(subs) == j4[f"crossnobis/A1/{wkey}"]["n"]
    assert np.allclose(np.nanmean(per, 0), np.asarray(z4["crossnobis_A1_mean"], float), equal_nan=True)
    sio.savemat(OUT / "figS2_inputs.mat", {"per": per, "subjects": objarr(subs), "vmax": float(np.nanmax(np.abs(per))),
                                           "n_nan": float(np.isnan(per).sum())}, do_compression=False, oned_as="column")
    rec["checks"]["FigS2"] = {"source": "C4_maps.npz:crossnobis_A1_per_participant", "subjects": subs,
                              "n": j4[f"crossnobis/A1/{wkey}"]["n"], "n_key": f"crossnobis/A1/{wkey}/n",
                              "vmax": float(np.nanmax(np.abs(per))), "mean_equals_crossnobis_A1_mean": True,
                              "n_nan": int(np.isnan(per).sum()), "window_key": wkey, "c4_window_ms": win}

    # ------------------------------------------------------------------ FigS7 (HuBERT layers, M2 and M1)
    zt = np.load(GRP / "theory_c4_maps.npz")
    jt = json.loads((GRP / "group_theory_c4.json").read_text())
    layers = sorted({k.split("_t")[0].split("_", 1)[1] for k in zt.files if k.startswith("crossnobis_C_L") and k.endswith("_t")})
    wt = json.dumps(jt["c4_window_ms"])
    T, thr, SETS, STY, ANN, INFO, REID = [], [], [], [], [], [], []
    for d in DISTS:
        for m in layers:
            key = f"{d}/{m}/window_{wt}"
            res = jt[key]
            t = np.asarray(zt[f"{d}_{m}_t"], float)
            full, ri = reidentify(res, t, A, f"theory {key}")
            assert ri["complete_list"] and ri["n_truncated_in_store"] == 0
            sets, sty, info = draw_sets(res, full, alpha, f"num:results_remote/real/group/group_theory_c4.json:{key}", "v3",
                                        "group_theory_c4.json")
            info.update(map_key=f"theory_c4_maps.npz:{d}_{m}_t", json_key=key, n=res["n"])
            T.append(t); thr.append(float(res["threshold_t"])); SETS.append(sets); STY.append(objarr(sty)); ANN.append(info["annotation"])
            INFO.append(info); REID.append(ri)
    T = np.vstack(T)
    thr = np.asarray(thr)
    shown = np.isfinite(T) & (np.abs(T) >= thr[:, None])
    supra = np.abs(T[shown])
    sio.savemat(OUT / "figS7_inputs.mat", {"t": T, "thr": thr, "shown": shown, "sets": objarr(SETS), "styles": objarr(STY),
                                           "annotation": objarr(ANN), "dists": objarr(list(DISTS)), "layers": objarr(layers)},
                do_compression=False, oned_as="column")
    rec["checks"]["FigS7"] = {"maps": INFO, "reidentification": REID, "n_maps": len(INFO), "n_shown_vertex_maps": int(shown.sum()),
                              "max_abs_t_shown": float(supra.max()), "p99_abs_t_shown": float(np.percentile(supra, 99)),
                              "n_beyond_6_shown": int((supra > 6).sum()), "window": jt["c4_window_ms"], "layers": layers}

    # ------------------------------------------------------------------ FigS9 (Exp E M1/M2d/M2e, v3 M2, encoding, CTF)
    ze = np.load(E17 / "e17_maps.npz")
    je = json.loads((E17 / "group_e17.json").read_text())
    we = json.dumps(je["c4_window_ms"])
    zr = np.load(GRP / "srcregr_maps.npz")
    jr = json.loads((GRP / "group_srcregr.json").read_text())
    zc = np.load(GRP / "group_ctf_maps.npz")
    rows, MEAN, TT, SH, SETS, STY, ANN, INFO, REID = [], [], [], [], [], [], [], [], []
    for it in ITEMS:
        for meth in E_METHODS + ("M2",):
            if meth == "M2":
                key = f"crossnobis/{it}/{wkey}"
                res = j4[key]
                t = np.asarray(z4[f"crossnobis_{it}_t"], float)
                mu = np.asarray(z4[f"crossnobis_{it}_mean"], float)
                kp, ks, sname = f"num:results_remote/real/group/group_c4.json:{key}", "v3", "group_c4.json"
                mkey = f"C4_maps.npz:crossnobis_{it}_{{mean,t}}"
            else:
                key = f"{meth}/{it}/window_{we}"
                res = je[key]
                t = np.asarray(ze[f"{meth}_{it}_t"], float)
                mu = np.asarray(ze[f"{meth}_{it}_mean"], float)
                ekey = key.replace("/", "~").replace("[", "~").replace("]", "~").replace(", ", "~~")
                kp, ks, sname = f"expE.grp.{ekey}", "v4", "group_e17.json"
                mkey = f"e17_maps.npz:{meth}_{it}_{{mean,t}}"
            full, ri = reidentify(res, t, A, f"{sname} {key}")
            sets, sty, info = draw_sets(res, full, alpha, kp, ks, sname)
            sh = np.isfinite(t) & np.isfinite(mu) & (np.abs(t) >= res["threshold_t"])
            assert np.all(np.sign(mu[sh]) == np.sign(t[sh]))
            info.update(map_key=mkey, json_key=key, n=res["n"], item=it, method=meth, n_shown=int(sh.sum()))
            rows.append(f"{it}|{meth}")
            MEAN.append(mu); TT.append(t); SH.append(sh); SETS.append(sets); STY.append(objarr(sty)); ANN.append(info["annotation"])
            INFO.append(info); REID.append(ri)
    valid = np.asarray(zr["valid_all"], bool)
    EMEAN, ET, ESH = [], [], []
    for it in ("A1", "B1"):
        key = f"{it}/{wkey}"
        res = jr[key]
        t = np.asarray(zr[f"{it}_t"], float)
        mu = np.asarray(zr[f"{it}_mean"], float)
        tv = np.where(valid, t, np.nan)
        full, ri = reidentify(res, tv, A, f"group_srcregr.json {key}")
        sets, sty, info = draw_sets(res, full, alpha, f"num:results_remote/real/group/group_srcregr.json:{key}", "v3",
                                    "group_srcregr.json")
        sh = np.isfinite(t) & np.isfinite(mu) & (np.abs(t) >= res["threshold_t"]) & valid
        assert np.all(np.sign(mu[sh]) == np.sign(t[sh]))
        info.update(map_key=f"srcregr_maps.npz:{it}_{{mean,t}}", json_key=key, n=res["n"], item=it, method="encoding model",
                    n_shown=int(sh.sum()), n_without_data=int((~valid).sum()),
                    n_vertices_excluded_no_data=res.get("n_vertices_excluded_no_data"))
        rows.append(f"{it}|encoding")
        EMEAN.append(mu); ET.append(t); ESH.append(sh); SETS.append(sets); STY.append(objarr(sty)); ANN.append(info["annotation"])
        INFO.append(info); REID.append(ri)
    rois = sorted({k.split("__")[0] for k in zc.files if k.count("__") == 2})
    assert rois == ["HG", "STG"], rois
    ctf = np.vstack([np.asarray(zc[f"{r}__vertexmean_energy__mean"], float) * 1e3 for r in rois])
    ctf_n = [int(np.asarray(zc[f"{r}__vertexmean_energy__per_participant"]).shape[0]) for r in rois]
    MEAN = np.vstack(MEAN); SH = np.vstack(SH)
    EMEAN = np.vstack(EMEAN); ESH = np.vstack(ESH)
    vmax_rsa = float(max(np.abs(MEAN[k][SH[k]]).max() for k in range(len(MEAN)) if SH[k].any()))
    vmax_enc = float(max(np.abs(EMEAN[k][ESH[k]]).max() for k in range(len(EMEAN)) if ESH[k].any()))
    ctf_max = float(np.nanmax(ctf))
    sio.savemat(OUT / "figS9_inputs.mat", {
        "rsa_mean": MEAN, "rsa_t": np.vstack(TT), "rsa_shown": SH, "enc_mean": EMEAN, "enc_t": np.vstack(ET), "enc_shown": ESH,
        "enc_valid": valid, "ctf_pm": ctf, "rois": objarr(rois), "rows": objarr(rows), "sets": objarr(SETS), "styles": objarr(STY),
        "annotation": objarr(ANN), "vmax_rsa": vmax_rsa, "vmax_enc": vmax_enc, "ctf_max": ctf_max,
        "items": objarr(list(ITEMS)), "methods": objarr(list(E_METHODS) + ["M2"])}, do_compression=False, oned_as="column")
    rec["checks"]["FigS9"] = {"maps": INFO, "reidentification": REID, "rows": rows, "vmax_rsa": vmax_rsa, "vmax_enc": vmax_enc,
                              "ctf_max_per_mille": ctf_max, "ctf_n": ctf_n, "rois": rois,
                              "n_vertices_without_data": int((~valid).sum()),
                              "vmax_rule": "max |mean| over the shown vertices (finite, |t| >= threshold_t, valid for encoding) of the block (v3 fig6.py)",
                              "ctf_rule": "<ROI>__vertexmean_energy__mean x 1e3 (per mille), common 0..max scale, no mask (v3 fig6.py)",
                              "window_e17": je["c4_window_ms"], "window_key_c4": wkey,
                              "n_truncated_window_clusters_drawn": sum(1 for i, r in zip(INFO, REID)
                                                                       if any(d["n_nodes"] > 50 for d in i["drawn"]) and r["n_truncated_in_store"])}
    rec["outputs_md5"] = {f.name: md5(f) for f in sorted(OUT.glob("*_inputs.mat"))}
    code = Path(__file__).resolve()
    rec["provenance"] = {"script": str(code), "script_md5": md5(code), "numpy": np.__version__, "scipy": scipy.__version__,
                         "mne": mne.__version__, "start_utc": t0, "end_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    (OUT / "export_inputs_v4.json").write_text(json.dumps(rec, indent=1, default=str))
    print("ok", "vmax_rsa", vmax_rsa, "vmax_enc", vmax_enc, "ctf_max", ctf_max,
          "S7 beyond6", rec["checks"]["FigS7"]["n_beyond_6_shown"], "of", rec["checks"]["FigS7"]["n_shown_vertex_maps"],
          "outputs", rec["outputs_md5"])


if __name__ == "__main__":
    main()
