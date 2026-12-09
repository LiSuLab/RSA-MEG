"""CHK-SIM independent check C2: re-score every smoke signal file from the stored group / subject maps and the stored smoke
thresholds with my own code (no import of executor or v3 code), and compare with the executor's outcomes.jsonl.gz.

Independent pieces: patch unions (from the v3 per-head patch_<site>_15_fs), Euclidean distance maps (fsaverage ico4 xyz),
geodesic distance maps (own Dijkstra on fsaverage lh/rh.white), truth regions (MEG/EEG from the v3 per-head psffs_MNE;
JOINT recomputed from K_JOINT and the inversion gains), clusters (own BFS on the fsaverage ico4 adjacency), classification,
peak error, P3 spread, per-head scoring. Writes out/chk_smoke_eval.json only.
"""
import gzip
import json
import sys
import hashlib
from collections import deque
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import dijkstra

R = Path(__import__("os").environ["RSA_MEEG_ROOT"])
V = R / "revision_20261204_v3"
Q2 = V / "sim" / "q2mod"
SMOKE = Q2 / "smoke"
OUT = V / "sim" / "chk_sim" / "out" / "chk_smoke_eval.json"
HEADS = ["E1", "E9", "E10", "E18"]
SITES = ["HG", "STG", "IFG"]
READOUTS = ["MEG", "EEG", "JOINT", "MEG2", "EEG2"]
METHODS = ["F", "U1", "U2", "M1", "M2d"]
OPER = {"MEG": "MEG", "EEG": "EEG", "JOINT": "JOINT", "MEG2": "MEG", "EEG2": "EEG"}


def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


t0 = datetime.now(timezone.utc).isoformat(timespec="seconds")
inputs = {}
fsb = np.load(V / "sim" / "cache" / "fsbase.npz")
inputs[str(V / "sim/cache/fsbase.npz")] = md5(V / "sim/cache/fsbase.npz")
xyz = fsb["xyz"].astype(np.float64)
hemi = fsb["hemi"]
A = sp.csr_matrix((fsb["adj_data"], fsb["adj_indices"], fsb["adj_indptr"]), shape=tuple(fsb["adj_shape"]))
A.setdiag(0)
A.eliminate_zeros()
nbr = [A.indices[A.indptr[i]:A.indptr[i + 1]] for i in range(A.shape[0])]
nfs = xyz.shape[0]


def components(mask):
    """Own BFS connected components of the vertices in mask."""
    lab = -np.ones(nfs, int)
    comps = []
    for v in np.flatnonzero(mask):
        if lab[v] >= 0:
            continue
        q = deque([v])
        lab[v] = len(comps)
        mem = [v]
        while q:
            u = q.popleft()
            for w in nbr[u]:
                if mask[w] and lab[w] < 0:
                    lab[w] = len(comps)
                    q.append(w)
                    mem.append(w)
        comps.append(np.array(sorted(mem)))
    return comps


def mindist(points_idx):
    P = xyz[points_idx]
    return np.sqrt(((xyz[:, None, :] - P[None, :, :]) ** 2).sum(2)).min(1)


# ---------- patch unions, Euclidean + geodesic distances, truth regions (own) ----------
cm = {s: np.load(V / "sim" / "cache" / f"hm_{s}_meg.npz") for s in HEADS}
ce = {s: np.load(V / "sim" / "cache" / f"hm_{s}_eeg.npz") for s in HEADS}
qh = {s: np.load(Q2 / "cache" / f"q2_head_{s}.npz") for s in HEADS}
for s in HEADS:
    for p in (V / f"sim/cache/hm_{s}_meg.npz", V / f"sim/cache/hm_{s}_eeg.npz", Q2 / f"cache/q2_head_{s}.npz"):
        inputs[str(p)] = md5(p)
grp = np.load(Q2 / "cache" / "q2_group.npz")
inputs[str(Q2 / "cache/q2_group.npz")] = md5(Q2 / "cache/q2_group.npz")
from nibabel.freesurfer import read_geometry  # only for reading the FreeSurfer surfaces
SUBJ = R / "subjects"
graphs = {}
for h, hn in enumerate(("lh", "rh")):
    rr, tri = read_geometry(str(SUBJ / "fsaverage" / "surf" / f"{hn}.white"))
    e = np.vstack([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]])
    e = np.unique(np.sort(e, 1), axis=0)
    w = np.linalg.norm(rr[e[:, 0]] - rr[e[:, 1]], axis=1)
    graphs[h] = sp.coo_matrix((np.r_[w, w], (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(len(rr),) * 2).tocsr()
    # check fsbase xyz equals the white-surface coordinates of the ico4 vertices (units mm)
    vno = fsb[f"vertno_{hn}"]
    sel = hemi == h
    graphs[f"xyzcheck_{h}"] = float(np.abs(rr[vno] - xyz[sel]).max())
vno = [fsb["vertno_lh"], fsb["vertno_rh"]]
off = [0, len(vno[0])]

mine = {}
geom_cmp = {}
for site in SITES:
    pk = f"{site}_15"
    union = np.unique(np.concatenate([cm[s][f"patch_{pk}_fs"] for s in HEADS]))
    d_eu = mindist(union)
    d_geo = np.full(nfs, 10000.0)
    for h in (0, 1):
        uh = union[hemi[union] == h]
        if len(uh):
            dd = dijkstra(graphs[h], directed=False, indices=vno[h][uh - off[h]], min_only=True)
            d_geo[off[h]:off[h] + len(vno[h])] = dd[vno[h]]
    d_eu_head = {s: mindist(cm[s][f"patch_{pk}_fs"]) for s in HEADS}
    truth = {}
    for op in ("MEG", "EEG", "JOINT"):
        envs = []
        for s in HEADS:
            if op == "MEG":
                envs.append(cm[s][f"psffs_MNE_{pk}"].astype(np.float64))
            elif op == "EEG":
                envs.append(ce[s][f"psffs_MNE_{pk}"].astype(np.float64))
            else:
                u, wgt = cm[s][f"patch_{pk}_srcidx"], cm[s][f"patch_{pk}_srcw"].astype(float)
                Gj = np.vstack([qh[s]["G_inv_MEG"], qh[s]["G_inv_EEG"]])
                env = np.sqrt(((qh[s]["K_JOINT"] @ Gj[:, u]) ** 2) @ wgt)
                env = env / env.max()
                envs.append(env[cm[s]["morph"]])
        pm = np.mean(envs, 0)
        reg = pm >= 0.5 * pm.max()
        reg[union] = True
        truth[op] = reg
        geom_cmp[f"truth_{op}_{pk}"] = {"n_mine": int(reg.sum()), "n_exec": int(grp[f"truth_{op}_{pk}"].sum()),
                                        "n_disagree": int(np.sum(reg != grp[f"truth_{op}_{pk}"]))}
    geom_cmp[f"union_{pk}"] = {"equal": bool(np.array_equal(union, grp[f"patchfs_{pk}"])), "n": int(len(union))}
    geom_cmp[f"dist_eu_{pk}"] = float(np.abs(d_eu - grp[f"dist_eu_{pk}"]).max())
    geom_cmp[f"dist_geo_{pk}"] = float(np.abs(d_geo - grp[f"dist_geo_{pk}"]).max())
    for s in HEADS:
        geom_cmp[f"dist_eu_{s}_{pk}"] = float(np.abs(d_eu_head[s] - grp[f"dist_eu_{s}_{pk}"]).max())
    mine[site] = {"d_eu": d_eu, "d_geo": d_geo, "d_eu_head": d_eu_head, "truth": truth}
geom_cmp["fsbase_xyz_vs_white_max_abs_mm"] = [graphs["xyzcheck_0"], graphs["xyzcheck_1"]]


def score(g, thr, d_eu, d_geo=None, truth=None):
    sig = g > thr
    recs = []
    for c in components(sig):
        pk = int(c[np.argmax(g[c])])
        r = {"peak": pk, "size": int(c.size), "d_eu": float(d_eu[pk])}
        if d_geo is not None:
            r["d_geo"] = float(d_geo[pk])
        if truth is not None:
            r["in_truth"] = bool(truth[pk])
        recs.append(r)
    return sig, recs


def classify(recs, field, tle, fgt):
    nt = sum(1 for r in recs if r[field] <= tle)
    nf = sum(1 for r in recs if r[field] > fgt)
    nn = len(recs) - nt - nf
    out = "only_true" if nt and not nf else ("true_plus_false" if nt and nf else ("only_false" if nf else "none"))
    return {"n_true": nt, "n_neutral": nn, "n_false": nf, "outcome": out, "detected": nt > 0, "clean": nt > 0 and nf == 0}


def classify_truth(recs):
    nt = sum(1 for r in recs if r["in_truth"])
    nf = len(recs) - nt
    out = "only_true" if nt and not nf else ("true_plus_false" if nt and nf else ("only_false" if nf else "none"))
    return {"n_true": nt, "n_neutral": 0, "n_false": nf, "outcome": out, "detected": nt > 0, "clean": nt > 0 and nf == 0}


def spread(g):
    pk = int(np.argmax(g))
    if not g[pk] > 0:
        return float("nan"), 0, pk
    m = g >= 0.5 * g[pk]
    comp = [c for c in components(m) if pk in set(c.tolist())][0]
    return float(np.sqrt(np.mean(np.sum((xyz[comp] - xyz[pk]) ** 2, 1)))), int(comp.size), pk


thr_all = json.loads((SMOKE / "results" / "thresholds.json").read_text())
inputs[str(SMOKE / "results/thresholds.json")] = md5(SMOKE / "results/thresholds.json")
TH, THH = thr_all["thresholds"], thr_all["thresholds_per_head"]
ex = {}
with gzip.open(SMOKE / "results" / "outcomes.jsonl.gz", "rt") as fh:
    for line in fh:
        r = json.loads(line)
        if r["key"] != "sensor":
            ex[(r["cell_key"], r["key"])] = r
inputs[str(SMOKE / "results/outcomes.jsonl.gz")] = md5(SMOKE / "results/outcomes.jsonl.gz")

mism = []
n_cmp = 0
summary = {}
keys = [f"{ro}|{m}" for ro in READOUTS for m in METHODS] + ["LF|M1"]
for f in sorted((SMOKE / "runs").glob("*/r000.npz")):
    cell = f.parent.name
    site = cell.split("-")[0]
    inputs[str(f)] = md5(f)
    d = np.load(f)
    G = mine[site]
    summ = {}
    for key in keys:
        g = d[f"g|{key}"].astype(np.float64)
        ro = key.split("|")[0]
        tr = (G["truth"]["MEG"] | G["truth"]["EEG"]) if ro == "LF" else G["truth"][OPER[ro]]
        sig, recs = score(g, TH[key], G["d_eu"], G["d_geo"], tr)
        mrec = {"n_significant": int(sig.sum()), "n_clusters": len(recs),
                "eu10": classify(recs, "d_eu", 10.0, 20.0), "eu20": classify(recs, "d_eu", 20.0, 20.0),
                "geo10": classify(recs, "d_geo", 10.0, 20.0), "truth": classify_truth(recs)}
        tl = [r["d_eu"] for r in recs if r["d_eu"] <= 10.0]
        mrec["peak_error_eu10"] = min(tl) if tl else None
        mrec["spread_mm"], mrec["spread_n_vertices"], mrec["global_peak"] = spread(g)
        e = ex[(cell, key)]
        comp = {"n_significant": e["n_significant"], "n_clusters": len(e["clusters"]),
                **{c: {k_: e[c][k_] for k_ in ("n_true", "n_neutral", "n_false", "outcome", "detected", "clean")} for c in ("eu10", "eu20", "geo10", "truth")},
                "peak_error_eu10": e["peak_error_eu10"], "spread_mm": e["spread_mm"], "spread_n_vertices": e["spread_n_vertices"],
                "global_peak": e["global_peak"]}
        # cluster peaks and distances
        mp = sorted((r["peak"], r["d_eu"], r["d_geo"], r["in_truth"]) for r in recs)
        ep = sorted((r["peak"], r["d_eu"], r["d_geo"], r["in_truth"]) for r in e["clusters"])
        peaks_same = len(mp) == len(ep) and all(a[0] == b[0] and abs(a[1] - b[1]) <= 1e-3 and abs(a[2] - b[2]) <= 1e-2 and a[3] == b[3]
                                                for a, b in zip(mp, ep))
        n_cmp += 1
        for k_ in comp:
            a, b = mrec[k_], comp[k_]
            if isinstance(a, float) and isinstance(b, float):
                same = (np.isnan(a) and np.isnan(b)) or abs(a - b) <= 1e-3
            else:
                same = a == b
            if not same:
                mism.append({"cell": cell, "key": key, "field": k_, "mine": a, "exec": b})
        n_peaks_cmp = globals().setdefault("n_peaks_cmp", [0])
        n_peaks_cmp[0] += len(mp)
        if not peaks_same:
            mism.append({"cell": cell, "key": key, "field": "cluster_peaks (index exact, d_eu 1e-3 mm, d_geo 1e-2 mm, in_truth exact)", "mine": mp[:10], "exec": ep[:10]})
        # per head
        if f"s|{key}" in d.files:
            X = d[f"s|{key}"].astype(np.float64)
            for i, h in enumerate(HEADS):
                sh, rh = score(X[i], THH[key][h], G["d_eu_head"][h])
                c10, c20 = classify(rh, "d_eu", 10.0, 20.0), classify(rh, "d_eu", 20.0, 20.0)
                sph = spread(X[i])[0]
                eh = e["per_head"][i]
                for k_, a in (("eu10_detected", c10["detected"]), ("eu10_clean", c10["clean"]), ("eu10_outcome", c10["outcome"]),
                              ("eu20_detected", c20["detected"]), ("spread_mm", sph)):
                    b = eh[k_]
                    same = (abs(a - b) <= 1e-3 or (np.isnan(a) and np.isnan(b))) if isinstance(a, float) else a == b
                    if not same:
                        mism.append({"cell": cell, "key": key, "head": h, "field": k_, "mine": a, "exec": b})
        summ[key] = {"eu10": mrec["eu10"]["outcome"], "n_clusters": mrec["n_clusters"], "peak_error_eu10": mrec["peak_error_eu10"],
                     "spread_mm": mrec["spread_mm"], "clusters": [(r["peak"], round(r["d_eu"], 2)) for r in recs][:6]}
    summary[cell] = summ

out = {"what": "independent re-scoring of the smoke signal files (all 26 source keys x 6 cells, group + per head)",
       "geometry_vs_executor": geom_cmp, "n_key_cell_compared": n_cmp, "n_cluster_peaks_compared": globals().get("n_peaks_cmp", [0])[0], "n_mismatches": len(mism), "mismatches": mism[:200],
       "my_scores": summary,
       "provenance": {"script": __file__, "script_md5": md5(__file__), "inputs_md5": inputs, "start_utc": t0,
                      "end_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "numpy": np.__version__,
                      "python": sys.version.split()[0], "nibabel_used_for": "read_geometry only"}}
json.dump(out, open(OUT, "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
print("compared", n_cmp, "mismatches", len(mism))
print(json.dumps(geom_cmp, indent=0))
