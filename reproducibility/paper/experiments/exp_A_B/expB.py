"""Experiment B (DV-B14): noise-free physics maps for the MEG, EEG and joint MNE operators of the 4 dual-modality heads.

Deterministic and descriptive. Per head (inverse ico4 source space, left hemisphere; distances in the subject's white-surface
coordinates, mm) and per operator X in {MEG, EEG, JOINT}:
  R_X = K_X G_X (the operator's own fixed-normal inversion forward; the v3 resolution-matrix convention, as for psf_MNE_*);
  PSF of source v = |R_X[:, v]| (all 5124 sources).
  - peak error PE(v): Euclidean distance between v and the PSF peak argmax_u |R_X[u, v]|; companion: geodesic distance on the
    subject's left white mesh (NaN and counted when the peak lies in the right hemisphere);
  - point-spread dispersion SD(v) = sqrt( sum_{u in HM} |R_uv| ||r_u - r_v||^2 / sum_{u in HM} |R_uv| ),
    HM = {u : |R_uv| >= 0.5 max_u |R_uv|} (all sources, not necessarily connected): the v3 FIX-B8 PSF-weighted SD over the
    half-max region, centred on the true source;
  - whitened single-dipole sensitivity s_mod(v) = ||B_mod G_mod[:, v]||^2 per (1 nAm)^2 (B = the v3 whitener basis; dB) and the
    ratio 10 log10(s_EEG / s_MEG) dB; generation-forward companion at the nearest generation source (ico5, jittered transform;
    EEG with the perturbed skull conductivity, with the default, and "pertGM" = the Experiment-A generator: perturbed pattern
    rescaled by one scalar per head to the default total power);
  - patch generation sensitivity: mean whitened power per (1 nAm)^2 over each site's generation sources (MEG; EEG perturbed and
    default conductivity) and the EEG/MEG ratio (dB); EEG perturbed-vs-default generation gain over all generation sources;
  - radiality(v) = |n_v . (p_v - c) / ||p_v - c|| | (n_v = fixed-normal orientation, c = centre of the least-squares sphere
    fitted to the inner-skull BEM surface; head frame): 1 radial, 0 tangential;
  - depth(v) = exact minimum distance from p_v to the inner-skull BEM triangle mesh (mm); companion: to the scalp mesh.
Maps are morphed to fsaverage ico4 with the v3 nearest-neighbour morph; group map = mean over the 4 heads (geodesic PE: mean over
heads with an ipsilateral peak, count stored). Site summaries (HG-15, STG-15, IFG-15): the v3 FIX-B8 psf_prediction (PLE of the
argmax of the head-mean max-normalised patch PSF envelope; PSF-weighted SD over its half-max region about the patch-union
centroid) per operator for the inversion forward (q2 4-head group cache) and the generation forward; per head (own morphed
patch, Euclidean); patch means (multiplicity-weighted) of sensitivity (linear mean, then dB), radiality and depth.

Usage: expB.py heads [--jobs 4] | group | check-v3
"""
import sys
import json
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import q2common as Q
from q2common import HEADS, SITES, PATCH_RADIUS, CACHE, RESULTS, V3_CACHE, utcnow, write_json, save_npz_atomic, log

import numpy as np
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

from simlib import geometry as geo                     # v3, read-only
from simlib.common import SUBJECTS_DIR, CFG
import groupb_metrics as gb                            # v3, read-only (psf_prediction)

OPS3 = ("MEG", "EEG", "JOINT")
SENT = float(CFG["outcomes"]["ple_cross_hemisphere_geodesic_mm"])


# ------------------------------------------------------------------ geometry helpers (unit-tested in test_q2.py)
def fit_sphere(rr):
    """Least-squares sphere |x - c|^2 = R^2 (linear form). Returns centre, radius."""
    A = np.c_[2 * rr, np.ones(len(rr))]
    b = np.sum(rr ** 2, 1)
    sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    c = sol[:3]
    return c, float(np.sqrt(sol[3] + c @ c))


def closest_point_on_triangles(p, a, b, c):
    """Closest point to p on triangle (a, b, c), vectorised over rows (Ericson, Real-Time Collision Detection, 5.1.5)."""
    ab, ac, ap = b - a, c - a, p - a
    d1, d2 = np.sum(ab * ap, 1), np.sum(ac * ap, 1)
    bp = p - b
    d3, d4 = np.sum(ab * bp, 1), np.sum(ac * bp, 1)
    cp = p - c
    d5, d6 = np.sum(ab * cp, 1), np.sum(ac * cp, 1)
    vc = d1 * d4 - d3 * d2
    vb = d5 * d2 - d1 * d6
    va = d3 * d6 - d5 * d4
    with np.errstate(divide="ignore", invalid="ignore"):
        v_ab = d1 / (d1 - d3)
        w_ac = d2 / (d2 - d6)
        w_bc = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        den = 1.0 / (va + vb + vc)
    conds = [(d1 <= 0) & (d2 <= 0), (d3 >= 0) & (d4 <= d3), (vc <= 0) & (d1 >= 0) & (d3 <= 0),
             (d6 >= 0) & (d5 <= d6), (vb <= 0) & (d2 >= 0) & (d6 <= 0), (va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0)]
    out = a + ab * (vb * den)[:, None] + ac * (vc * den)[:, None]
    choices = [a, b, a + ab * v_ab[:, None], c, a + ac * w_ac[:, None], b + (c - b) * w_bc[:, None]]
    for k in range(len(conds) - 1, -1, -1):      # applied in reverse so that the first true condition wins (Ericson order)
        out = np.where(conds[k][:, None], choices[k], out)
    return out


def point_mesh_distance(pts, rr, tris, chunk=32):
    """Exact minimum Euclidean distance from each point to a triangle mesh (all triangles)."""
    A, Bv, C = rr[tris[:, 0]], rr[tris[:, 1]], rr[tris[:, 2]]
    nt = len(tris)
    d = np.empty(len(pts))
    for i0 in range(0, len(pts), chunk):
        P = pts[i0:i0 + chunk]
        Pr = np.repeat(P, nt, axis=0)
        q = closest_point_on_triangles(Pr, np.tile(A, (len(P), 1)), np.tile(Bv, (len(P), 1)), np.tile(C, (len(P), 1)))
        d[i0:i0 + len(P)] = np.sqrt(np.sum((Pr - q) ** 2, 1)).reshape(len(P), nt).min(1)
    return d


def per_vertex_psf(Rabs, xyz, cols, chunk=256):
    """For each source column v in cols: PSF peak index, Euclidean peak error and half-max PSF-weighted SD about r_v."""
    pk = np.empty(len(cols), int)
    pe = np.empty(len(cols))
    sd = np.empty(len(cols))
    nhm = np.empty(len(cols), int)
    for i0 in range(0, len(cols), chunk):
        cc = cols[i0:i0 + chunk]
        A = Rabs[:, cc]
        mx = A.max(0)
        p = A.argmax(0)
        W = np.where(A >= 0.5 * mx[None, :], A, 0.0)
        d2 = np.sum((xyz[:, None, :] - xyz[cc][None, :, :]) ** 2, axis=2)
        sl = slice(i0, i0 + len(cc))
        sd[sl] = np.sqrt(np.sum(W * d2, 0) / np.sum(W, 0))
        pk[sl] = p
        pe[sl] = np.linalg.norm(xyz[p] - xyz[cc], axis=1)
        nhm[sl] = np.sum(W > 0, 0)
    return pk, pe, sd, nhm


# ------------------------------------------------------------------ per head
def head_maps(sub):
    t0 = utcnow()
    import mne
    cm = np.load(V3_CACHE / f"hm_{sub}_meg.npz")
    ce = np.load(V3_CACHE / f"hm_{sub}_eeg.npz")
    qh = np.load(CACHE / f"q2_head_{sub}.npz")
    xyz = cm["src_xyz"].astype(np.float64)                   # subject white coordinates, mm (v3 cache)
    hemi = cm["hemi_src"].astype(int)
    lh = np.flatnonzero(hemi == 0)
    nlh = len(lh)
    G = {"MEG": qh["G_inv_MEG"], "EEG": qh["G_inv_EEG"]}
    G["JOINT"] = np.vstack([G["MEG"], G["EEG"]])
    K = {"MEG": qh["K_MEG"], "EEG": qh["K_EEG"], "JOINT": qh["K_JOINT"]}
    out, qc = {}, {}
    # QC: the (K, G) pairs reproduce the v3 cached patch PSF envelopes (MEG, EEG) and the q2 joint envelopes
    for site in SITES:
        pk_ = f"{site}_{PATCH_RADIUS}"
        u, w = cm[f"patch_{pk_}_srcidx"], cm[f"patch_{pk_}_srcw"].astype(float)
        for op, ref in (("MEG", cm[f"psf_MNE_{pk_}"]), ("EEG", ce[f"psf_MNE_{pk_}"]), ("JOINT", qh[f"psf_JOINT_{pk_}"])):
            env = np.sqrt(((K[op] @ G[op][:, u]) ** 2) @ w)
            env = env / env.max()
            qc[f"psf_env_{op}_{pk_}_max_abs_diff_vs_cache"] = float(np.abs(env.astype(np.float32) - ref).max())
    # geodesic distances among left-hemisphere sources on the left white mesh (computed once)
    rr, tri = mne.read_surface(SUBJECTS_DIR / sub / "surf" / "lh.white")
    graph = geo.mesh_graph(rr, tri)
    vno_lh = cm["vertno_lh"]
    Dlh = np.empty((nlh, nlh))
    for i0 in range(0, nlh, 128):
        Dlh[i0:i0 + 128] = dijkstra(graph, directed=False, indices=vno_lh[i0:i0 + 128])[:, vno_lh]
    qc["geodesic_matrix_symmetry_max_abs_mm"] = float(np.abs(Dlh - Dlh.T).max())
    qc["geodesic_ge_euclid_min_mm"] = float(np.min(Dlh - np.linalg.norm(xyz[lh][:, None] - xyz[lh][None], axis=2)))
    pos_lh = np.full(len(hemi), -1)
    pos_lh[lh] = np.arange(nlh)
    for op in OPS3:
        Rabs = np.abs(K[op] @ G[op])
        pk, pe, sd, nhm = per_vertex_psf(Rabs, xyz, lh)
        ipsi = hemi[pk] == 0
        pe_geo = np.full(nlh, np.nan)
        pe_geo[ipsi] = Dlh[np.arange(nlh)[ipsi], pos_lh[pk[ipsi]]]
        out[f"{op}|psf_peak"] = pk
        out[f"{op}|pe_eu_mm"] = pe
        out[f"{op}|pe_geo_mm"] = pe_geo
        out[f"{op}|sd_halfmax_mm"] = sd
        out[f"{op}|n_halfmax"] = nhm
        qc[f"{op}_n_contralateral_psf_peak"] = int((~ipsi).sum())
        qc[f"{op}_pe_eu_le_pe_geo_all"] = bool(np.all(pe[ipsi] <= pe_geo[ipsi] + 1e-6))
        del Rabs
    # sensitivities (inversion forward; whitened, per nAm^2)
    sM = np.sum((qh["B_MEG"] @ G["MEG"]) ** 2, 0) * 1e-18
    sE = np.sum((qh["B_EEG"] @ G["EEG"]) ** 2, 0) * 1e-18
    out["sens_MEG_db"] = 10 * np.log10(sM[lh])
    out["sens_EEG_db"] = 10 * np.log10(sE[lh])
    out["sens_ratio_EEG_MEG_db"] = 10 * np.log10(sE[lh] / sM[lh])
    # generation-forward companion (BGt = B G_gen x 1e-9: whitened per nAm)
    gi, gd = geo.nearest(xyz[lh], cm["gen_xyz"].astype(np.float64))
    sgM = np.sum(cm["BGt"][:, gi].astype(np.float64) ** 2, 0)
    sgE = np.sum(qh["BGt_EEG_pert"][:, gi].astype(np.float64) ** 2, 0)
    sgE0 = np.sum(ce["BGt"][:, gi].astype(np.float64) ** 2, 0)
    out["gen_sens_MEG_db"] = 10 * np.log10(sgM)
    out["gen_sens_EEGpert_db"] = 10 * np.log10(sgE)
    out["gen_sens_EEGdefault_db"] = 10 * np.log10(sgE0)
    out["gen_sens_ratio_EEGpert_MEG_db"] = 10 * np.log10(sgE / sgM)
    out["gen_sens_ratio_EEGdefault_MEG_db"] = 10 * np.log10(sgE0 / sgM)
    # Experiment A generation (D1): perturbed pattern, gain-matched to the default total power (one scalar per head)
    gms = Q.eeg_gain_match_scale(qh["BGt_EEG_pert"], ce["BGt"])
    out["eeg_gain_match_scale"] = np.array([gms])
    out["gen_sens_EEGpertGM_db"] = out["gen_sens_EEGpert_db"] + 20 * np.log10(gms)
    out["gen_sens_ratio_EEGpertGM_MEG_db"] = out["gen_sens_ratio_EEGpert_MEG_db"] + 20 * np.log10(gms)
    qc["eeg_gain_match_scale"] = gms
    qc["eeg_gain_match_scale_db"] = float(20 * np.log10(gms))
    qc["eeg_pert_vs_default_gain_pattern"] = Q.gain_pattern_correlation(qh["BGt_EEG_pert"], ce["BGt"])
    out["gen_match_dist_mm"] = gd
    # radiality and depth (head frame)
    c, Rs = fit_sphere(qh["inner_skull_rr_head_m"])
    p = qh["source_rr_head_m"][lh]
    n = qh["source_nn_head"][lh]
    u_ = (p - c) / np.linalg.norm(p - c, axis=1, keepdims=True)
    out["radiality"] = np.abs(np.sum(n * u_, 1))
    out["depth_inner_skull_mm"] = point_mesh_distance(p, qh["inner_skull_rr_head_m"], qh["inner_skull_tris"]) * 1000
    out["depth_scalp_mm"] = point_mesh_distance(p, qh["scalp_rr_head_m"], qh["scalp_tris"]) * 1000
    dv = cKDTree(qh["inner_skull_rr_head_m"]).query(p)[0] * 1000
    qc["depth_mesh_le_vertex_all"] = bool(np.all(out["depth_inner_skull_mm"] <= dv + 1e-9))
    qc["depth_vertex_minus_mesh_median_mm"] = float(np.median(dv - out["depth_inner_skull_mm"]))
    qc["source_rr_head_vs_white_distance_consistency_max_abs_mm"] = float(np.abs(
        np.linalg.norm(p[:, None] - p[None, :200], axis=2) * 1000 - np.linalg.norm(xyz[lh][:, None] - xyz[lh][None, :200], axis=2)).max())
    sphere_res = np.linalg.norm(qh["inner_skull_rr_head_m"] - c, axis=1) - Rs
    qc["sphere_fit_residual_rms_mm"] = float(np.sqrt(np.mean(sphere_res ** 2)) * 1000)
    out["lh_src_idx"] = lh
    out["sphere_centre_head_m"] = c
    out["sphere_radius_m"] = np.array([Rs])
    # generation-forward patch envelopes (the Experiment-A generation forwards; uniform unit power over the patch's
    # generation sources), max-normalised and morphed to fsaverage; the EEG envelope is invariant to the gain-match scalar,
    # the JOINT envelope uses the gain-matched EEG part as Experiment A does
    Kt = {"MEG": cm["Kt_MNE"].astype(np.float64), "EEG": ce["Kt_MNE"].astype(np.float64), "JOINT": qh["Kt_JOINT"].astype(np.float64)}
    BGg = {"MEG": cm["BGt"].astype(np.float64), "EEG": qh["BGt_EEG_pert"].astype(np.float64)}
    BGg["JOINT"] = np.vstack([BGg["MEG"], BGg["EEG"] * gms])     # the Experiment-A joint generator (gain-matched EEG part)
    for site in SITES:
        pk_ = f"{site}_{PATCH_RADIUS}"
        pg = cm[f"patch_{pk_}_gen"]
        for op in OPS3:
            env = np.sqrt(np.sum((Kt[op] @ BGg[op][:, pg]) ** 2, 1))
            out[f"genpsffs_{op}_{pk_}"] = (env / env.max())[cm["morph"]].astype(np.float32)
        env = np.sqrt(np.sum((Kt["EEG"] @ ce["BGt"].astype(np.float64)[:, pg]) ** 2, 1))
        out[f"genpsffs_EEGdefault_{pk_}"] = (env / env.max())[cm["morph"]].astype(np.float32)
        # mean whitened power per (1 nAm)^2 over the patch's generation sources (the simulated sources themselves)
        out[f"genpatch_sens_{pk_}"] = np.array([np.mean(np.sum(BGg["MEG"][:, pg] ** 2, 0)), np.mean(np.sum(BGg["EEG"][:, pg] ** 2, 0)),
                                                np.mean(np.sum(ce["BGt"].astype(np.float64)[:, pg] ** 2, 0)),
                                                np.mean(np.sum(BGg["EEG"][:, pg] ** 2, 0)) * gms ** 2])
    # EEG generation gain of the perturbed conductivity relative to the default, over all generation sources
    pw_p = np.sum(qh["BGt_EEG_pert"].astype(np.float64) ** 2, 0)
    pw_d = np.sum(ce["BGt"].astype(np.float64) ** 2, 0)
    qc["gen_EEG_pert_vs_default_power_db_median"] = float(np.median(10 * np.log10(pw_p / pw_d)))
    qc["gen_EEG_pert_vs_default_power_db_total"] = float(10 * np.log10(pw_p.sum() / pw_d.sum()))
    out["qc_json"] = np.array(json.dumps(qc))
    save_npz_atomic(CACHE / f"expB_head_{sub}.npz", **out)
    log(f"expB {sub} done ({t0} -> {utcnow()})")
    return sub


def to_fs(vals_lh, lh, morph, nsrc):
    full = np.full(nsrc, np.nan)
    full[lh] = vals_lh
    return full[morph]


PER_MAP_KEYS = [f"{op}|{m}" for op in OPS3 for m in ("pe_eu_mm", "pe_geo_mm", "sd_halfmax_mm")] + \
    ["sens_MEG_db", "sens_EEG_db", "sens_ratio_EEG_MEG_db", "gen_sens_MEG_db", "gen_sens_EEGpert_db", "gen_sens_EEGdefault_db",
     "gen_sens_ratio_EEGpert_MEG_db", "gen_sens_ratio_EEGdefault_MEG_db", "gen_sens_EEGpertGM_db", "gen_sens_ratio_EEGpertGM_MEG_db",
     "radiality", "depth_inner_skull_mm", "depth_scalp_mm"]
PSF_FIELDS = ("peak_vertex", "ple_eu_mm", "sd_halfmax_mm", "n_halfmax_vertices")


def group():
    t0 = utcnow()
    fsb = np.load(V3_CACHE / "fsbase.npz")
    fs_hemi, fs_xyz = fsb["hemi"], fsb["xyz"]
    G = np.load(CACHE / "q2_group.npz")
    maps_fs = {k: [] for k in PER_MAP_KEYS}
    heads = {}
    summary = {"experiment": "B (DV-B14)", "definitions": __doc__, "heads": {}, "group_sites": {}, "hemisphere_lh_fsaverage": {}}
    qc_all = {}
    for s in HEADS:
        hb = np.load(CACHE / f"expB_head_{s}.npz")
        cm = np.load(V3_CACHE / f"hm_{s}_meg.npz")
        ce = np.load(V3_CACHE / f"hm_{s}_eeg.npz")
        qh = np.load(CACHE / f"q2_head_{s}.npz")
        heads[s] = hb
        qc_all[s] = json.loads(str(hb["qc_json"]))
        nsrc = cm["src_xyz"].shape[0]
        lh = hb["lh_src_idx"]
        for k in PER_MAP_KEYS:
            maps_fs[k].append(to_fs(hb[k], lh, cm["morph"], nsrc))
        hs = {"sphere_radius_mm": float(hb["sphere_radius_m"][0] * 1000),
              "eeg_gain_match_scale": qc_all[s]["eeg_gain_match_scale"], "eeg_gain_match_scale_db": qc_all[s]["eeg_gain_match_scale_db"],
              "eeg_pert_vs_default_gain_pattern": qc_all[s]["eeg_pert_vs_default_gain_pattern"],
              "n_contralateral_psf_peaks": {op: qc_all[s][f"{op}_n_contralateral_psf_peak"] for op in OPS3}, "sites": {}}
        pos = {int(v): i for i, v in enumerate(lh)}
        own_env = {"MEG": cm, "EEG": ce}
        for site in SITES:
            pk = f"{site}_{PATCH_RADIUS}"
            u, w = cm[f"patch_{pk}_srcidx"], cm[f"patch_{pk}_srcw"].astype(float)
            ii = np.array([pos[int(x)] for x in u])

            def wmean(key, lin=False):
                v = hb[key][ii]
                if lin:
                    return float(10 * np.log10(np.sum(w * 10 ** (v / 10)) / w.sum()))
                return float(np.sum(w * v) / w.sum())
            rec = {"patch_sens_MEG_db": wmean("sens_MEG_db", True), "patch_sens_EEG_db": wmean("sens_EEG_db", True),
                   "patch_mean_radiality": wmean("radiality"), "patch_mean_depth_inner_skull_mm": wmean("depth_inner_skull_mm"),
                   "patch_mean_depth_scalp_mm": wmean("depth_scalp_mm"),
                   "patch_mean_pe_eu_mm": {op: wmean(f"{op}|pe_eu_mm") for op in OPS3},
                   "patch_mean_sd_halfmax_mm": {op: wmean(f"{op}|sd_halfmax_mm") for op in OPS3},
                   "psf_prediction_inversion_forward": {}, "psf_prediction_generation_forward": {}}
            rec["patch_sens_ratio_EEG_MEG_db"] = rec["patch_sens_EEG_db"] - rec["patch_sens_MEG_db"]
            gpw = 10 * np.log10(hb[f"genpatch_sens_{pk}"])
            (rec["patch_gen_sens_MEG_db"], rec["patch_gen_sens_EEGpert_db"], rec["patch_gen_sens_EEGdefault_db"],
             rec["patch_gen_sens_EEGpertGM_db"]) = map(float, gpw)
            rec["patch_gen_sens_ratio_EEGpert_MEG_db"] = float(gpw[1] - gpw[0])
            rec["patch_gen_sens_ratio_EEGdefault_MEG_db"] = float(gpw[2] - gpw[0])
            rec["patch_gen_sens_ratio_EEGpertGM_MEG_db"] = float(gpw[3] - gpw[0])
            de = G[f"dist_eu_{s}_{pk}"].astype(np.float64)
            ps = cm[f"patch_{pk}_fs"]
            cen = fs_xyz[ps].mean(0)
            nog = np.full_like(de, np.nan)
            for op in OPS3:
                env = (own_env[op][f"psffs_MNE_{pk}"] if op != "JOINT" else qh[f"psffs_JOINT_{pk}"]).astype(np.float64)
                r_ = gb.psf_prediction(env, nog, de, ps, fs_xyz, cen, SENT)
                rec["psf_prediction_inversion_forward"][op] = {k_: r_[k_] for k_ in PSF_FIELDS}
                r_ = gb.psf_prediction(hb[f"genpsffs_{op}_{pk}"].astype(np.float64), nog, de, ps, fs_xyz, cen, SENT)
                rec["psf_prediction_generation_forward"][op] = {k_: r_[k_] for k_ in PSF_FIELDS}
            hs["sites"][site] = rec
        summary["heads"][s] = hs
    # group maps
    gmaps = {}
    import warnings
    for k, lst in maps_fs.items():
        X = np.stack(lst)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)     # right-hemisphere fsaverage vertices: all NaN by design
            gmaps[k] = np.nanmean(X, 0)
        gmaps[k + "|n_heads"] = np.sum(np.isfinite(X), 0)
    lhm = fs_hemi == 0
    for k in PER_MAP_KEYS:
        v = gmaps[k][lhm]
        summary["hemisphere_lh_fsaverage"][k] = {"median": float(np.nanmedian(v)), "p10": float(np.nanpercentile(v, 10)),
                                                 "p90": float(np.nanpercentile(v, 90))}
    for site in SITES:
        pk = f"{site}_{PATCH_RADIUS}"
        args = (G[f"dist_geo_{pk}"], G[f"dist_eu_{pk}"], G[f"patchfs_{pk}"], fs_xyz, G[f"centroid_{pk}"], SENT)
        rec = {"psf_prediction_inversion_forward": {}, "psf_prediction_generation_forward": {}}
        for op in OPS3:
            rec["psf_prediction_inversion_forward"][op] = gb.psf_prediction(G[f"psfmean_{op}_{pk}"].astype(np.float64), *args)
            pm = np.mean([heads[s][f"genpsffs_{op}_{pk}"].astype(np.float64) for s in HEADS], 0)
            rec["psf_prediction_generation_forward"][op] = gb.psf_prediction(pm, *args)
            gmaps[f"genpsfmean_{op}_{pk}"] = pm
            gmaps[f"psfmean_{op}_{pk}"] = G[f"psfmean_{op}_{pk}"]
        pm0 = np.mean([heads[s][f"genpsffs_EEGdefault_{pk}"].astype(np.float64) for s in HEADS], 0)
        rec["psf_prediction_generation_forward"]["EEG_default_conductivity"] = gb.psf_prediction(pm0, *args)
        for k in ("patch_sens_MEG_db", "patch_sens_EEG_db", "patch_sens_ratio_EEG_MEG_db", "patch_gen_sens_MEG_db",
                  "patch_gen_sens_EEGpert_db", "patch_gen_sens_EEGdefault_db", "patch_gen_sens_EEGpertGM_db",
                  "patch_gen_sens_ratio_EEGpert_MEG_db", "patch_gen_sens_ratio_EEGdefault_MEG_db",
                  "patch_gen_sens_ratio_EEGpertGM_MEG_db", "patch_mean_radiality",
                  "patch_mean_depth_inner_skull_mm", "patch_mean_depth_scalp_mm"):
            vals = [summary["heads"][s]["sites"][site][k] for s in HEADS]
            rec[k] = {"mean_over_heads": float(np.mean(vals)), "min": float(np.min(vals)), "max": float(np.max(vals))}
        for k in ("patch_mean_pe_eu_mm", "patch_mean_sd_halfmax_mm"):
            rec[k] = {op: float(np.mean([summary["heads"][s]["sites"][site][k][op] for s in HEADS])) for op in OPS3}
        summary["group_sites"][site] = rec
    # QC aggregate
    qc_pass = {
        "psf_env_reproduces_cache_max_abs_diff": max(v for s in HEADS for k, v in qc_all[s].items() if k.startswith("psf_env_")),
        "geodesic_symmetric": all(qc_all[s]["geodesic_matrix_symmetry_max_abs_mm"] < 1e-6 for s in HEADS),
        "geodesic_ge_euclidean": all(qc_all[s]["geodesic_ge_euclid_min_mm"] > -1e-3 for s in HEADS),
        "pe_eu_le_pe_geo": all(qc_all[s][f"{op}_pe_eu_le_pe_geo_all"] for s in HEADS for op in OPS3),
        "depth_mesh_le_vertex": all(qc_all[s]["depth_mesh_le_vertex_all"] for s in HEADS),
        "head_frame_vs_white_distance_max_abs_mm": max(qc_all[s]["source_rr_head_vs_white_distance_consistency_max_abs_mm"] for s in HEADS),
    }
    qc_pass["all_pass"] = bool(qc_pass["psf_env_reproduces_cache_max_abs_diff"] < 1e-5 and qc_pass["geodesic_symmetric"]
                               and qc_pass["geodesic_ge_euclidean"] and qc_pass["pe_eu_le_pe_geo"] and qc_pass["depth_mesh_le_vertex"]
                               and qc_pass["head_frame_vs_white_distance_max_abs_mm"] < 1e-3)
    summary["qc"] = {"per_head": qc_all, "gates": qc_pass}
    save_npz_atomic(RESULTS / "expB_maps.npz", fs_hemi=fs_hemi, **{k.replace("|", "__"): v for k, v in gmaps.items()})
    summary["outputs"] = {"maps_npz": str(RESULTS / "expB_maps.npz"), "map_keys_note": "'|' in map names is stored as '__'",
                          "per_head_npz": {s: str(CACHE / f"expB_head_{s}.npz") for s in HEADS}}
    summary["provenance"] = Q.provenance(__file__, start=t0, inputs=[CACHE / f"expB_head_{s}.npz" for s in HEADS] +
                                         [CACHE / f"q2_head_{s}.npz" for s in HEADS] + [CACHE / "q2_group.npz"] +
                                         [V3_CACHE / f"hm_{s}_{m}.npz" for s in HEADS for m in ("meg", "eeg")] + [V3_CACHE / "fsbase.npz"],
                                         extra={"maps_npz_md5": Q.md5_file(RESULTS / "expB_maps.npz")})
    write_json(RESULTS / "expB_physics.json", summary)
    log(f"expB group written; QC all_pass = {qc_pass['all_pass']}")
    return qc_pass["all_pass"]


def check_v3():
    """The psf_prediction call used here reproduces the stored v3 psf_prediction_<mod>.json from the v3 group cache."""
    t0 = utcnow()
    G3 = np.load(V3_CACHE / "group.npz")
    fsb = np.load(V3_CACHE / "fsbase.npz")
    res = {}
    for mod in ("meg", "eeg"):
        ref = json.loads((Q.V3_RESULTS / f"psf_prediction_{mod}.json").read_text())["entries"]
        for site in SITES:
            pk = f"{site}_{PATCH_RADIUS}"
            r_ = gb.psf_prediction(G3[f"psfmean_{mod}_MNE_{pk}"].astype(np.float64), G3[f"dist_geo_{mod}_{pk}"], G3[f"dist_eu_{mod}_{pk}"],
                                   G3[f"patchfs_{mod}_{pk}"], fsb["xyz"], G3[f"centroid_{mod}_{pk}"], SENT)
            rv = ref[f"MNE|{pk}"]
            res[f"{mod}_{pk}"] = {"recomputed": r_, "stored": rv, "identical": bool(r_ == rv)}
    res["all_identical"] = all(v["identical"] for v in res.values() if isinstance(v, dict))
    write_json(RESULTS / "expB_check_v3_psf_prediction.json", dict(res, provenance=Q.provenance(
        __file__, start=t0, inputs=[V3_CACHE / "group.npz", Q.V3_RESULTS / "psf_prediction_meg.json", Q.V3_RESULTS / "psf_prediction_eeg.json"])))
    log(f"check-v3: {res['all_identical']}")
    return res["all_identical"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["heads", "group", "check-v3"])
    ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args()
    if a.what == "heads":
        from joblib import Parallel, delayed
        res = Parallel(n_jobs=min(a.jobs, 4), backend="loky")(delayed(head_maps)(s) for s in HEADS)
        log(str(res))
    elif a.what == "group":
        sys.exit(0 if group() else 3)
    else:
        sys.exit(0 if check_v3() else 3)


if __name__ == "__main__":
    main()
