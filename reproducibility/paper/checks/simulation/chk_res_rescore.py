"""CHK-SIM results check 2: independent re-scoring of Experiment A run files (runs/, not outcomes.jsonl.gz) with my own
code (no import of executor or v3 code): own patch unions, Euclidean / geodesic distances, truth regions (JOINT recomputed),
BFS clusters, the four criteria (eu10, eu20, geo10, truth/preset) plus the 10 mm strongest-peak criterion, peak error,
P3 spread, per-head scoring; thresholds from my own recomputation (out/chk_res_thresholds.json). Stratified random sample:
N_PER_CELL realisations per cell (seed 20261208), all 26 source keys. Also: chance rates from the validation nulls, and the
P3 mechanism diagnostics (inter-head dispersion of the U1 per-head peaks). Reads $Q2 read-only; writes argv[1].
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
OUT = Path(sys.argv[1])
N_PER_CELL = int(sys.argv[2]) if len(sys.argv) > 2 else 10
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



def score(g, thr, d_eu, d_geo=None, truth=None):
    sig = g > thr
    recs = []
    for c in components(sig):
        pk = int(c[np.argmax(g[c])])
        r = {"peak": pk, "size": int(c.size), "d_eu": float(d_eu[pk]), "peak_value": float(g[pk])}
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


def strongest10(recs):
    if not recs:
        return False
    return max(recs, key=lambda r: r["peak_value"])["d_eu"] <= 10.0


def spread(g):
    pk = int(np.argmax(g))
    if not g[pk] > 0:
        return float("nan"), 0, pk
    m = g >= 0.5 * g[pk]
    comp = [c for c in components(m) if pk in set(c.tolist())][0]
    return float(np.sqrt(np.mean(np.sum((xyz[comp] - xyz[pk]) ** 2, 1)))), int(comp.size), pk


thr_mine = json.loads((V / "sim" / "chk_sim" / "out" / "chk_res_thresholds.json").read_text())
TH = {k: v["threshold"] for k, v in thr_mine["final"].items()}
THH = thr_mine["thresholds_per_head"]
ex = {}
with gzip.open(Q2 / "results" / "outcomes.jsonl.gz", "rt") as fh:
    for line in fh:
        r = json.loads(line)
        if r["key"] != "sensor":
            ex[(r["cell_key"], r["r"], r["key"])] = r
inputs[str(Q2 / "results/outcomes.jsonl.gz")] = md5(Q2 / "results/outcomes.jsonl.gz")
cells = sorted({k[0] for k in ex})
rng = np.random.default_rng(20261208)
sample = [(c, int(r)) for c in cells for r in sorted(rng.choice(50, N_PER_CELL, replace=False))]

keys = [f"{ro}|{m}" for ro in READOUTS for m in METHODS] + ["LF|M1"]
mism = []
n_cmp = n_head_cmp = n_peaks = 0
strong_cmp = {"n": 0, "mismatch": 0}
mine_recs = []
disp = {"EEG|U1": [], "MEG|U1": []}
for cell, r in sample:
    site = cell.split("-")[0]
    f = Q2 / "runs" / cell / f"r{r:03d}.npz"
    d = np.load(f)
    G = mine[site]
    for key in keys:
        g = d[f"g|{key}"].astype(np.float64)
        ro = key.split("|")[0]
        tr = (G["truth"]["MEG"] | G["truth"]["EEG"]) if ro == "LF" else G["truth"][OPER[ro]]
        sig, recs = score(g, TH[key], G["d_eu"], G["d_geo"], tr)
        m = {"n_significant": int(sig.sum()), "n_clusters": len(recs),
             "eu10": classify(recs, "d_eu", 10.0, 20.0), "eu20": classify(recs, "d_eu", 20.0, 20.0),
             "geo10": classify(recs, "d_geo", 10.0, 20.0), "truth": classify_truth(recs)}
        tl = [x["d_eu"] for x in recs if x["d_eu"] <= 10.0]
        m["peak_error_eu10"] = min(tl) if tl else None
        m["spread_mm"], m["spread_n_vertices"], m["global_peak"] = spread(g)
        m["global_peak_d_eu"] = float(G["d_eu"][m["global_peak"]])
        m["gmax"] = float(g.max())
        e = ex[(cell, r, key)]
        n_cmp += 1
        for fld in ("n_significant", "n_clusters", "peak_error_eu10", "spread_mm", "spread_n_vertices", "global_peak", "global_peak_d_eu", "gmax"):
            a = m[fld]
            b = e[fld] if fld != "n_clusters" else len(e["clusters"])
            if isinstance(a, float) and isinstance(b, (float, int)):
                same = (np.isnan(a) and np.isnan(b)) or abs(a - b) <= 1e-3
            else:
                same = a == b
            if not same:
                mism.append({"cell": cell, "r": r, "key": key, "field": fld, "mine": a, "exec": b})
        for c in ("eu10", "eu20", "geo10", "truth"):
            for k_ in ("n_true", "n_neutral", "n_false", "outcome", "detected", "clean"):
                if m[c][k_] != e[c][k_]:
                    mism.append({"cell": cell, "r": r, "key": key, "field": f"{c}.{k_}", "mine": m[c][k_], "exec": e[c][k_]})
        mp = sorted((x["peak"], x["d_eu"], x["d_geo"], x["in_truth"], x["size"]) for x in recs)
        ep = sorted((x["peak"], x["d_eu"], x["d_geo"], x["in_truth"], x["size"]) for x in e["clusters"])
        n_peaks += len(mp)
        if not (len(mp) == len(ep) and all(a[0] == b[0] and abs(a[1] - b[1]) <= 1e-3 and abs(a[2] - b[2]) <= 1e-2 and a[3] == b[3] and a[4] == b[4]
                                           for a, b in zip(mp, ep))):
            mism.append({"cell": cell, "r": r, "key": key, "field": "clusters", "mine": mp[:8], "exec": ep[:8]})
        s_m = strongest10(recs)
        s_e = (max(e["clusters"], key=lambda x: x["peak_value"])["d_eu"] <= 10.0) if e["clusters"] else False
        strong_cmp["n"] += 1
        strong_cmp["mismatch"] += int(s_m != s_e)
        rec_out = {"cell_key": cell, "cell_idx": e["cell_idx"], "site": site, "code": cell.split("_", 1)[1].rsplit("_", 1)[0],
                   "amp": cell.rsplit("_", 1)[1], "r": r, "key": key,
                   "eu10": {k_: m["eu10"][k_] for k_ in ("outcome", "detected", "clean")},
                   "eu20": {k_: m["eu20"][k_] for k_ in ("outcome", "detected", "clean")},
                   "geo10": {k_: m["geo10"][k_] for k_ in ("outcome", "detected", "clean")},
                   "truth": {k_: m["truth"][k_] for k_ in ("outcome", "detected", "clean")},
                   "strongest10": s_m, "peak_error_eu10": m["peak_error_eu10"], "spread_mm": m["spread_mm"],
                   "global_peak_d_eu": m["global_peak_d_eu"], "per_head": None}
        ph = []
        if f"s|{key}" in d.files:
            X = d[f"s|{key}"].astype(np.float64)
            pks, sps = [], []
            for i, h in enumerate(HEADS):
                sh, rh = score(X[i], THH[key][h], G["d_eu_head"][h])
                c10, c20 = classify(rh, "d_eu", 10.0, 20.0), classify(rh, "d_eu", 20.0, 20.0)
                sph, _, gp = spread(X[i])
                pks.append(gp)
                sps.append(sph)
                eh = e["per_head"][i]
                ph.append({"head": h, "eu10_detected": c10["detected"], "eu10_clean": c10["clean"], "eu10_outcome": c10["outcome"],
                           "eu20_detected": c20["detected"], "spread_mm": sph})
                n_head_cmp += 1
                for k_, a in (("eu10_detected", c10["detected"]), ("eu10_clean", c10["clean"]), ("eu10_outcome", c10["outcome"]),
                              ("eu20_detected", c20["detected"]), ("spread_mm", sph)):
                    b = eh[k_]
                    same = (abs(a - b) <= 1e-3 or (np.isnan(a) and np.isnan(b))) if isinstance(a, float) else a == b
                    if not same:
                        mism.append({"cell": cell, "r": r, "key": key, "head": h, "field": k_, "mine": a, "exec": b})
            if key in disp:
                P = xyz[pks]
                pair = [float(np.linalg.norm(P[a] - P[b])) for a in range(4) for b in range(a + 1, 4)]
                disp[key].append({"cell": cell, "r": r, "mean_pairwise_peak_dist_mm": float(np.mean(pair)),
                                  "per_head_peak_d_eu_own_patch": [float(G["d_eu_head"][h][p]) for h, p in zip(HEADS, pks)],
                                  "per_head_spread_mm": sps, "group_spread_mm": m["spread_mm"], "group_eu20": m["eu20"]["detected"],
                                  "head_eu20": [bool(e["per_head"][i]["eu20_detected"]) for i in range(4)]})
        rec_out["per_head"] = ph if ph else None
        mine_recs.append(rec_out)

# chance rates on the validation nulls under my thresholds
ch_ex = json.loads((Q2 / "results" / "chance_rates.json").read_text())
hits = {k: {s: 0 for s in SITES} for k in keys}
for i in range(500, 1000):
    d = np.load(Q2 / "null" / f"n{i:04d}.npz")
    for k in keys:
        g = d[f"g|{k}"].astype(np.float64)
        sig = g > TH[k]
        if not sig.any():
            continue
        comps = components(sig)
        pk = [int(c[np.argmax(g[c])]) for c in comps]
        for s in SITES:
            hits[k][s] += any(mine[s]["d_eu"][p] <= 10.0 for p in pk)
chance_cmp = {"n_mismatch": sum(int(hits[k][s] != ch_ex["rates"][k][s]["n"]) for k in keys for s in SITES),
              "n_compared": len(keys) * len(SITES), "mine": hits}

out = {"what": "independent re-scoring of a stratified random sample of run files + chance rates",
       "n_per_cell": N_PER_CELL, "sample": sample, "geometry_vs_executor": geom_cmp,
       "n_group_records_compared": n_cmp, "n_per_head_records_compared": n_head_cmp, "n_cluster_peaks_compared": n_peaks,
       "n_mismatches": len(mism), "mismatches": mism[:300], "strongest_peak_10mm": strong_cmp,
       "chance_rates": chance_cmp, "p3_mechanism": disp, "my_records_file": str(OUT.with_name(OUT.stem + "_records.jsonl.gz")),
       "thresholds_source": "out/chk_res_thresholds.json (final)",
       "provenance": {"script": __file__, "script_md5": md5(__file__), "inputs_md5": inputs, "start_utc": t0,
                      "end_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "numpy": np.__version__,
                      "python": sys.version.split()[0], "run_files": "sampled files read-only (list in 'sample')"}}
with gzip.open(OUT.with_name(OUT.stem + "_records.jsonl.gz"), "wt") as fh:
    for x in mine_recs:
        fh.write(json.dumps(x) + "\n")
json.dump(out, open(OUT, "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
print("group", n_cmp, "per-head", n_head_cmp, "peaks", n_peaks, "mismatches", len(mism), "strongest", strong_cmp,
      "chance mismatches", chance_cmp["n_mismatch"])
print(json.dumps({k: v for k, v in geom_cmp.items() if not k.startswith("dist_eu_E")}))
