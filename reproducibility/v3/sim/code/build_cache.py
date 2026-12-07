"""Per-head-model precomputation (spec 3.2-3.5): cached once, reused by every simulation run.

Stage 'fsbase'  : fsaverage ico-4 source space (vertno, white/sphere.reg coords, adjacency).
Stage 'subject' : for each (subject, modality) with a valid operator
   - inverse kernels (MNE, dSPM with the shrunk cov; MNE with isotropic and empirical covs for Q2),
     expressed on the whitened-data subspace: Kt = K @ pinv(B), B = whitener @ proj (shrunk);
   - QC: B C B^T = I, Kt B = K, kernel == mne.apply_inverse (MNE and dSPM);
   - separate GENERATION forward: ico5 source space, jittered head->MRI transform (4 mm, 2 deg, seeded),
     fixed cortical-normal orientation, existing 3-layer BEM solution (avoids the inverse crime);
   - sites (HG, STG, IFG; lh aparc) and patches (5, 15 mm geodesic) on the generation space;
   - geodesic searchlight distances (<= 35 mm) between inverse sources on the full white mesh;
   - nearest-neighbour morph to fsaverage ico-4 via sphere.reg;
   - patch PSF envelopes from the resolution matrix K G (operator's own forward), per kernel.
Stage 'group'   : group truth regions on fsaverage, patch unions, PLE distance maps, sigma_bg.

Usage: python build_cache.py fsbase | subject [--jobs N] [--only E2:meg ...] | group
"""
import sys
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from simlib.common import (CFG, R, OPS, HMS, SUBJECTS_DIR, CACHE, RESULTS, utcnow, write_json, save_npz_atomic,
                           provenance, log, rng_for, choose_workers, ps_snapshot)
from simlib import geometry as geo

import json
import copy
import numpy as np
import scipy.sparse as sp
import mne
from mne.minimum_norm import read_inverse_operator, prepare_inverse_operator, make_inverse_operator, apply_inverse
from mne.minimum_norm.inverse import _assemble_kernel

mne.set_log_level("ERROR")
FS = "fsaverage"
SL_LIMIT_MM = max(CFG["q2"]["searchlight_radii_mm"] + [CFG["methods"]["searchlight_radius_mm"]])
KERNEL_NAMES_MAIN = ["MNE", "dSPM"]
SITES = ["HG", "STG", "IFG"]
RADII = CFG["patch_radii_mm"]


# ----------------------------------------------------------------------------------------------
def build_fsbase():
    src = mne.setup_source_space(FS, spacing="ico4", subjects_dir=SUBJECTS_DIR, add_dist=False, n_jobs=1)
    vertno = [np.asarray(s["vertno"]) for s in src]
    white, sph, curv = [], [], []
    tris_full = {}
    for h, hn in enumerate(["lh", "rh"]):
        rr_w, tri_w = mne.read_surface(SUBJECTS_DIR / FS / "surf" / f"{hn}.white")
        rr_s, _ = mne.read_surface(SUBJECTS_DIR / FS / "surf" / f"{hn}.sphere.reg")
        white.append(rr_w[vertno[h]])
        sph.append(rr_s[vertno[h]])
        tris_full[hn] = tri_w
    adj = mne.spatial_src_adjacency(src, verbose=False).tocsr()
    labels = mne.read_labels_from_annot(FS, parc="aparc", subjects_dir=SUBJECTS_DIR)
    lab = np.full(sum(len(v) for v in vertno), "", dtype=object)
    off = [0, len(vertno[0])]
    for L in labels:
        h = 0 if L.hemi == "lh" else 1
        m = np.isin(vertno[h], L.vertices)
        lab[off[h] + np.nonzero(m)[0]] = L.name
    save_npz_atomic(CACHE / "fsbase.npz",
                    vertno_lh=vertno[0], vertno_rh=vertno[1],
                    xyz=np.vstack(white).astype(np.float64), sphere=np.vstack(sph).astype(np.float64),
                    hemi=np.r_[np.zeros(len(vertno[0]), int), np.ones(len(vertno[1]), int)],
                    adj_data=adj.data, adj_indices=adj.indices, adj_indptr=adj.indptr, adj_shape=np.array(adj.shape),
                    aparc=lab.astype(str))
    log(f"fsbase: {len(vertno[0])}+{len(vertno[1])} vertices, adjacency nnz {adj.nnz}")


def load_fsbase():
    d = np.load(CACHE / "fsbase.npz", allow_pickle=False)
    adj = sp.csr_matrix((d["adj_data"], d["adj_indices"], d["adj_indptr"]), shape=tuple(d["adj_shape"]))
    return {k: d[k] for k in d.files} | {"adj": adj}


# ----------------------------------------------------------------------------------------------
def kernel_from_inv(inv, method):
    ip = prepare_inverse_operator(inv, nave=CFG["inverse"]["nave"], lambda2=CFG["inverse"]["lambda2"], method=method, verbose=False)
    K, noise_norm, vertno, _ = _assemble_kernel(ip, None, method, CFG["inverse"]["pick_ori"], use_cps=True)
    if noise_norm is not None:
        K = noise_norm * K
    return np.asarray(K, float), ip, vertno


def reorder_cols(K, names_from, names_to):
    idx = [names_from.index(n) for n in names_to]
    return K[:, idx]


def eeg_info_for(sub, inv):
    """Full Info for the EEG channels of the inverse (needed by make_forward_solution)."""
    if sub == "E1":
        info = mne.io.read_info(OPS / sub / f"{sub}_eeg-info.fif")
    else:
        prop = json.loads((R / "qa/EEG_six_conditional_bounded_source_frozen_inputs_PROPOSAL_ONLY_v2.json").read_text())["subjects"][sub]
        info = mne.io.read_info(prop["runs"][0]["cache"])
    return info


def build_subject(sub, mod):
    t0 = utcnow()
    out_npz = CACHE / f"hm_{sub}_{mod}.npz"
    qc = {"subject": sub, "modality": mod}
    d = OPS / sub
    inv = read_inverse_operator(d / f"{sub}_{mod}_shrunk-inv.fif")
    inv_iso = read_inverse_operator(d / f"{sub}_{mod}_isotropic-inv.fif")
    cov = mne.read_cov(d / f"{sub}_{mod}_shrunk-cov.fif")
    fwd_inv = mne.read_forward_solution(d / f"{sub}_{mod}-fwd.fif")
    ch_names = list(inv["noise_cov"]["names"])
    nch = len(ch_names)

    # ---------------- kernels and whitener ----------------
    kern = {}
    K_mne, ip_mne, vertno = kernel_from_inv(inv, "MNE")
    K_dspm, _, _ = kernel_from_inv(inv, "dSPM")
    kern["MNE"], kern["dSPM"] = K_mne, K_dspm
    K_iso, ip_iso, vertno_iso = kernel_from_inv(inv_iso, "MNE")
    assert all(np.array_equal(a, b) for a, b in zip(vertno, vertno_iso))
    kern["MNE_iso"] = reorder_cols(K_iso, list(inv_iso["noise_cov"]["names"]), ch_names)
    emp_p = CACHE / "emp_cov" / f"{sub}_{mod}_empirical-cov.fif"
    qc["empirical_cov"] = str(emp_p) if emp_p.exists() else None
    B_full = np.asarray(ip_mne["whitener"] @ ip_mne["proj"], float)     # (nch, nch), rank r (MNE keeps zero rows)
    Uw, Sw, _ = np.linalg.svd(B_full, full_matrices=False)
    r = int((Sw > Sw.max() * 1e-6).sum())
    B = Uw[:, :r].T @ B_full                                             # (r, nch): same row space, whitens C to I_r
    Bp = np.linalg.pinv(B)                                                # (nch, r)
    # DV-B2: the measured covariance = the one embedded in the existing shrunk inverse (generation and inversion consistent)
    C = np.asarray(inv["noise_cov"]["data"], float)
    Cfile = cov.data[np.ix_([cov.ch_names.index(n) for n in ch_names], [cov.ch_names.index(n) for n in ch_names])]
    qc["cov_file_vs_inverse_relerr"] = float(np.linalg.norm(Cfile - C) / np.linalg.norm(C))
    qc["rank"] = int(r)
    qc["whitener_identity_err"] = float(np.abs(B @ C @ B.T - np.eye(r)).max())
    qc["Kt_B_vs_K_relerr"] = float(np.linalg.norm(K_mne @ Bp @ B - K_mne) / np.linalg.norm(K_mne))

    # ---------------- inversion forward (normal orientation) ----------------
    fwd_fix = mne.convert_forward_solution(fwd_inv, surf_ori=True, force_fixed=True, use_cps=True)
    G_inv = fwd_fix["sol"]["data"][[fwd_fix["sol"]["row_names"].index(n) for n in ch_names]]   # (nch, nsrc)
    src_inv = inv["src"]
    nsrc = sum(len(v) for v in vertno)
    hemi_src = np.r_[np.zeros(len(vertno[0]), int), np.ones(len(vertno[1]), int)]

    # info for forward / QC / Q2 inverse
    if mod == "meg":
        info_full = mne.io.read_info(d / f"{sub}_meg-info.fif")
    else:
        info_full = eeg_info_for(sub, inv)
    info_fwd = mne.pick_info(info_full, [info_full["ch_names"].index(n) for n in ch_names])
    if mod == "eeg":
        locs_inv = np.array([inv["info"]["chs"][inv["info"]["ch_names"].index(n)]["loc"][:3] for n in ch_names])
        locs_info = np.array([info_fwd["chs"][i]["loc"][:3] for i in range(nch)])
        qc["eeg_loc_max_diff_mm"] = float(np.abs(locs_inv - locs_info).max() * 1000)
    with info_fwd._unlock():
        info_fwd["projs"] = copy.deepcopy(inv["projs"])
        info_fwd["bads"] = []

    # QC: kernel == apply_inverse
    try:
        rng_qc = np.random.default_rng(0)
        x = G_inv[:, :50] @ rng_qc.standard_normal((50, 3)) * 1e-8
        ev = mne.EvokedArray(x, info_fwd, tmin=0.0, nave=1)
        for meth, K in (("MNE", K_mne), ("dSPM", K_dspm)):
            stc = apply_inverse(ev, inv, lambda2=CFG["inverse"]["lambda2"], method=meth, pick_ori="normal", verbose=False)
            mine = K @ x
            qc[f"apply_inverse_relerr_{meth}"] = float(np.linalg.norm(stc.data - mine) / np.linalg.norm(stc.data))
    except Exception as e:
        qc["apply_inverse_qc_error"] = repr(e)[:300]

    # empirical-cov inverse (Q2), if the covariance could be built
    if emp_p.exists():
        cov_emp = mne.read_cov(emp_p)
        inv_emp = make_inverse_operator(info_fwd, fwd_inv, cov_emp, loose=0.2, depth=0.8, rank={mod: int(r)}, use_cps=True, verbose=False)
        K_emp, _, vertno_emp = kernel_from_inv(inv_emp, "MNE")
        assert all(np.array_equal(a, b) for a, b in zip(vertno, vertno_emp))
        kern["MNE_emp"] = reorder_cols(K_emp, list(inv_emp["noise_cov"]["names"]), ch_names)

    # ---------------- geometry: inverse sources on the white surface ----------------
    white, sphreg, graphs, nverts = {}, {}, {}, {}
    for hn in ("lh", "rh"):
        rr, tri = mne.read_surface(SUBJECTS_DIR / sub / "surf" / f"{hn}.white")
        rs, _ = mne.read_surface(SUBJECTS_DIR / sub / "surf" / f"{hn}.sphere.reg")
        white[hn], sphreg[hn], graphs[hn], nverts[hn] = rr, rs, geo.mesh_graph(rr, tri), rr.shape[0]
    src_xyz = np.vstack([white["lh"][vertno[0]], white["rh"][vertno[1]]])
    # searchlight geodesics
    blocks = []
    for h, hn in enumerate(("lh", "rh")):
        blocks.append(geo.sparse_geodesic_among(graphs[hn], vertno[h], SL_LIMIT_MM))
    Dsl = sp.block_diag(blocks, format="csr").astype(np.float32)
    # morph: for each fsaverage ico4 vertex, nearest subject inverse source on sphere.reg (within hemisphere)
    fsb = load_fsbase()
    morph = []
    off = 0
    for h, hn in enumerate(("lh", "rh")):
        fs_sph = fsb["sphere"][fsb["hemi"] == h]
        i, _ = geo.nearest(fs_sph, sphreg[hn][vertno[h]])
        morph.append(off + i)
        off += len(vertno[h])
    morph = np.concatenate(morph).astype(np.int32)

    # ---------------- generation forward (ico5, jittered trans) ----------------
    src_gen = mne.setup_source_space(sub, spacing=CFG["generation"]["spacing"], subjects_dir=SUBJECTS_DIR, add_dist="patch", n_jobs=1)
    rng_j, seed_j = rng_for("trans_jitter", sub)
    axis, tdir = geo.random_unit(rng_j), geo.random_unit(rng_j)
    J = geo.rigid(axis, CFG["generation"]["trans_jitter_rotation_deg"], tdir * CFG["generation"]["trans_jitter_translation_mm"] / 1000.0)
    T_orig = np.asarray(fwd_inv["mri_head_t"]["trans"])
    T_jit = J @ T_orig
    trans_jit = mne.transforms.Transform("mri", "head", T_jit)
    bem = mne.read_bem_solution(HMS / sub / f"{sub}-3layer-bem.fif")
    fwd_gen = mne.make_forward_solution(info_fwd, trans=trans_jit, src=src_gen, bem=bem, meg=(mod == "meg"), eeg=(mod == "eeg"),
                                        mindist=CFG["generation"]["mindist_mm"], n_jobs=1, verbose=False)
    fwd_gen = mne.convert_forward_solution(fwd_gen, surf_ori=True, force_fixed=True, use_cps=True)
    G_gen = fwd_gen["sol"]["data"][[fwd_gen["sol"]["row_names"].index(n) for n in ch_names]]
    gvert = [np.asarray(s["vertno"]) for s in fwd_gen["src"]]
    gen_hemi = np.r_[np.zeros(len(gvert[0]), int), np.ones(len(gvert[1]), int)]
    gen_xyz = np.vstack([white["lh"][gvert[0]], white["rh"][gvert[1]]])
    BGt = (B @ G_gen * 1e-9).astype(np.float32)                         # whitened units per nAm
    bg_norm2 = float(np.mean(np.sum(BGt.astype(np.float64) ** 2, axis=0)))
    qc["n_gen_sources"] = int(G_gen.shape[1])
    qc["trans_jitter"] = {"seed": seed_j, "axis": axis, "t_dir": tdir, "translation_mm": float(np.linalg.norm(J[:3, 3]) * 1000),
                          "rotation_deg": CFG["generation"]["trans_jitter_rotation_deg"]}
    # inverse-crime check: whitened column correlation between generation and inversion forward at matched locations
    gi, gd = geo.nearest(src_xyz, gen_xyz)
    a = B @ G_inv
    b = B @ G_gen[:, gi]
    cc = np.sum(a * b, 0) / (np.linalg.norm(a, axis=0) * np.linalg.norm(b, axis=0) + 1e-30)
    qc["gen_vs_inv_forward_corr"] = {"median": float(np.median(cc)), "p05": float(np.percentile(cc, 5)), "match_dist_mm_median": float(np.median(gd))}

    # ---------------- sites and patches ----------------
    labels = {L.name.split("-")[0]: L for L in mne.read_labels_from_annot(sub, parc="aparc", hemi=CFG["sites"]["hemi"], subjects_dir=SUBJECTS_DIR)}
    hn = CFG["sites"]["hemi"]
    h = 0 if hn == "lh" else 1
    gidx_h = np.nonzero(gen_hemi == h)[0]
    arrays = {}
    site_info = {}
    for site in SITES:
        sc = CFG["sites"][site]
        L = labels[sc["label"]]
        in_lab = np.isin(gvert[h], L.vertices)
        cand = gidx_h[in_lab]
        if sc["rule"] == "nearest_gen_vertex_to_label_centroid":
            cen = white[hn][L.vertices].mean(0)
            j = cand[np.argmin(np.linalg.norm(gen_xyz[cand] - cen, axis=1))]
        elif sc["rule"] == "mid_lateral":
            yy = white[hn][L.vertices][:, 1]
            ymid = 0.5 * (yy.min() + yy.max())
            band = cand[np.abs(gen_xyz[cand, 1] - ymid) <= sc["ap_band_mm"]]
            j = band[np.argmin(gen_xyz[band, 0])] if hn == "lh" else band[np.argmax(gen_xyz[band, 0])]
        else:
            raise ValueError(sc["rule"])
        site_vert = int(gvert[h][j - (0 if h == 0 else len(gvert[0]))])
        dist_full = geo.geodesic_from(graphs[hn], site_vert, limit=max(RADII) + 1.0)
        dgen = dist_full[gvert[h]]
        centre_src = int(np.nonzero(hemi_src == h)[0][np.argmin(np.linalg.norm(src_xyz[hemi_src == h] - gen_xyz[j], axis=1))])
        site_info[site] = {"gen_idx": int(j), "white_vertex": site_vert, "xyz_mm": gen_xyz[j], "centre_src_idx": centre_src,
                           "label_n_vertices": int(len(L.vertices))}
        arrays[f"site_{site}_centre_src"] = np.array([centre_src])
        for rad in RADII:
            pk = f"{site}_{int(rad)}"
            sel = np.nonzero(dgen <= rad)[0]
            pg = gidx_h[sel]                                         # indices into generation sources
            arrays[f"patch_{pk}_gen"] = pg.astype(np.int32)
            arrays[f"patch_{pk}_dist"] = dgen[sel].astype(np.float32)
            # nearest inverse sources (for the PSF)
            isrc_h = np.nonzero(hemi_src == h)[0]
            ni, _ = geo.nearest(gen_xyz[pg], src_xyz[isrc_h])
            u, cnt = np.unique(isrc_h[ni], return_counts=True)
            arrays[f"patch_{pk}_srcidx"] = u.astype(np.int32)
            arrays[f"patch_{pk}_srcw"] = cnt.astype(np.float32)
            # fsaverage vertices of the patch (sphere.reg nearest fsaverage ico4 vertex)
            fs_sph_h = fsb["sphere"][fsb["hemi"] == h]
            fs_off = 0 if h == 0 else int((fsb["hemi"] == 0).sum())
            fi, _ = geo.nearest(sphreg[hn][gvert[h][sel]], fs_sph_h)
            arrays[f"patch_{pk}_fs"] = np.unique(fi + fs_off).astype(np.int32)
            site_info[site][f"n_patch_{int(rad)}"] = int(len(pg))
            site_info[site][f"n_patch_src_{int(rad)}"] = int(len(u))
            # PSF envelopes per kernel
            for kn, K in kern.items():
                Rcols = K @ G_inv[:, u]
                env = np.sqrt((Rcols ** 2) @ cnt.astype(float))
                env = env / env.max()
                arrays[f"psf_{kn}_{pk}"] = env.astype(np.float32)
                arrays[f"psffs_{kn}_{pk}"] = env[morph].astype(np.float32)

    # ---------------- kernels in whitened-data coordinates, scaled to O(1) ----------------
    kscale = {}
    for kn, K in kern.items():
        Kt = K @ Bp
        s = float(np.median(np.linalg.norm(Kt, axis=1)))
        kscale[kn] = s
        arrays[f"Kt_{kn}"] = (Kt / s).astype(np.float32)
    qc["kernel_scale"] = kscale
    qc["kernels"] = list(kern.keys())
    qc["sites"] = site_info
    qc["n_sources"] = int(nsrc)
    rows_sl = np.repeat(np.arange(Dsl.shape[0]), np.diff(Dsl.indptr))
    sizes = {int(rad): np.bincount(rows_sl[Dsl.data <= rad], minlength=Dsl.shape[0]) for rad in CFG["q2"]["searchlight_radii_mm"]}
    qc["searchlight_sizes"] = {k: {"median": float(np.median(v)), "max": int(v.max()), "min": int(v.min())} for k, v in sizes.items()}

    save_npz_atomic(out_npz,
                    ch_names=np.array(ch_names), rank=np.array([r]), Bp=Bp.astype(np.float32),
                    vertno_lh=vertno[0], vertno_rh=vertno[1], hemi_src=hemi_src.astype(np.int8), src_xyz=src_xyz.astype(np.float32),
                    sl_data=Dsl.data, sl_indices=Dsl.indices, sl_indptr=Dsl.indptr, sl_shape=np.array(Dsl.shape),
                    morph=morph, BGt=BGt, gen_hemi=gen_hemi.astype(np.int8), gen_xyz=gen_xyz.astype(np.float32),
                    gen_vertno_lh=gvert[0], gen_vertno_rh=gvert[1], bg_norm2=np.array([bg_norm2]),
                    trans_orig=T_orig, trans_jit=T_jit, **arrays)
    qc["bg_mean_col_norm2"] = bg_norm2
    qc["provenance"] = provenance(__file__, start=t0, inputs=[d / f"{sub}_{mod}_shrunk-inv.fif", d / f"{sub}_{mod}_isotropic-inv.fif",
                                                              d / f"{sub}_{mod}-fwd.fif", d / f"{sub}_{mod}_shrunk-cov.fif",
                                                              HMS / sub / f"{sub}-3layer-bem.fif"])
    write_json(CACHE / f"hm_{sub}_{mod}.json", qc)
    log(f"{sub} {mod}: r={r} nsrc={nsrc} ngen={G_gen.shape[1]} qc whitener={qc['whitener_identity_err']:.2e} "
        f"apply_inv={qc.get('apply_inverse_relerr_MNE')},{qc.get('apply_inverse_relerr_dSPM')} fwdcorr={qc['gen_vs_inv_forward_corr']['median']:.3f}")
    return str(out_npz)


# ----------------------------------------------------------------------------------------------
def build_group():
    """Group truth regions (fsaverage), patch unions, PLE distance maps, global sigma_bg."""
    t0 = utcnow()
    inv = json.loads((RESULTS / "B0_inventory.json").read_text())
    groups = inv["virtual_groups"]
    fsb = load_fsbase()
    nfs = fsb["xyz"].shape[0]
    graphs = {}
    for h, hn in enumerate(("lh", "rh")):
        rr, tri = mne.read_surface(SUBJECTS_DIR / FS / "surf" / f"{hn}.white")
        graphs[h] = (geo.mesh_graph(rr, tri), rr)
    vno = [fsb["vertno_lh"], fsb["vertno_rh"]]
    off = [0, len(vno[0])]
    out = {}
    summary = {"truth": {}, "sigma_bg": {}}
    # sigma_bg: per MEG subject sigma s.t. whitened bg power = ratio * rank; global = median (nAm)
    ratio = CFG["generation"]["bg_to_sensor_whitened_power"]
    nbg = CFG["generation"]["n_background_dipoles"]
    sig = {}
    for mod in ("meg", "eeg"):
        for sub in groups[mod]:
            c = np.load(CACHE / f"hm_{sub}_{mod}.npz")
            rnk = int(c["rank"][0])
            sig[(sub, mod)] = float(np.sqrt(ratio * rnk / (nbg * float(c["bg_norm2"][0]))))
    sigma_bg = float(np.median([v for (s, m), v in sig.items() if m == "meg"]))
    out["sigma_bg_nAm"] = np.array([sigma_bg])
    summary["sigma_bg"] = {"global_nAm": sigma_bg, "per_subject_nAm": {f"{s}_{m}": v for (s, m), v in sig.items()},
                           "achieved_bg_to_sensor_ratio": {f"{s}_{m}": (sigma_bg / v) ** 2 * ratio for (s, m), v in sig.items()}}
    for mod in ("meg", "eeg"):
        subs = groups[mod]
        caches = [np.load(CACHE / f"hm_{s}_{mod}.npz") for s in subs]
        kernels = [k[3:] for k in caches[0].files if k.startswith("Kt_")]
        kernels = [k for k in kernels if all(f"Kt_{k}" in c.files for c in caches)]
        summary["truth"][mod] = {"kernels": kernels}
        for site in SITES:
            for rad in RADII:
                pk = f"{site}_{int(rad)}"
                union = np.unique(np.concatenate([c[f"patch_{pk}_fs"] for c in caches]))
                out[f"patchfs_{mod}_{pk}"] = union.astype(np.int32)
                centroid = fsb["xyz"][union].mean(0)
                out[f"centroid_{mod}_{pk}"] = centroid
                # PLE distance maps (Euclidean and geodesic on fsaverage white) to the nearest patch vertex
                eu = np.min(np.linalg.norm(fsb["xyz"][:, None, :] - fsb["xyz"][union][None, :, :], axis=2), axis=1)
                ge = np.full(nfs, CFG["outcomes"]["ple_cross_hemisphere_geodesic_mm"])
                for h in (0, 1):
                    uh = union[fsb["hemi"][union] == h]
                    if len(uh) == 0:
                        continue
                    g, rr = graphs[h]
                    dd = geo.geodesic_from(g, vno[h][uh - off[h]])
                    ge[off[h]:off[h] + len(vno[h])] = dd[vno[h]]
                out[f"dist_eu_{mod}_{pk}"] = eu.astype(np.float32)
                out[f"dist_geo_{mod}_{pk}"] = ge.astype(np.float32)
                for kn in kernels:
                    psfs = np.stack([c[f"psffs_{kn}_{pk}"] for c in caches])          # (nsub, nfs), each max-normalised
                    mean_psf = psfs.mean(0)
                    region = (mean_psf >= 0.5 * mean_psf.max())
                    region[union] = True
                    out[f"truth_{mod}_{kn}_{pk}"] = region
                    out[f"psfmean_{mod}_{kn}_{pk}"] = mean_psf.astype(np.float32)
                    per_sub = psfs >= 0.5
                    summary["truth"][mod][f"{kn}_{pk}"] = {
                        "n_truth_vertices": int(region.sum()), "n_patch_union": int(len(union)),
                        "truth_max_eu_extent_mm": float(eu[region].max()),
                        "per_subject_halfmax_n_median": float(np.median(per_sub.sum(1))),
                        "patch_centroid_fs_mm": centroid}
    save_npz_atomic(CACHE / "group.npz", **out)
    summary["provenance"] = provenance(__file__, start=t0)
    write_json(CACHE / "group.json", summary)
    log(f"group cache written; sigma_bg = {sigma_bg:.3f} nAm")


def _job(sub, mod):
    import traceback
    try:
        return build_subject(sub, mod)
    except Exception:
        return "ERROR " + sub + " " + mod + "\n" + traceback.format_exc()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["fsbase", "subject", "group"])
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--only", nargs="*", default=None)
    a = ap.parse_args()
    if a.stage == "fsbase":
        build_fsbase()
    elif a.stage == "group":
        build_group()
    else:
        inv = json.loads((RESULTS / "B0_inventory.json").read_text())
        todo = [(s, m) for m in ("meg", "eeg") for s in inv["virtual_groups"][m]]
        if a.only:
            todo = [tuple(x.split(":")) for x in a.only]
        n, info = choose_workers(a.jobs)
        log(f"building {len(todo)} head-model caches with {n} workers ({info})")
        from joblib import Parallel, delayed
        res = Parallel(n_jobs=n, backend="loky")(delayed(_job)(s, m) for s, m in todo)
        for r_ in res:
            log(r_ if r_.startswith("ERROR") else f"ok {r_}")


if __name__ == "__main__":
    main()
