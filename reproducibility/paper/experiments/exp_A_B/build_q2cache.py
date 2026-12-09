"""Experiment A/B caches and QC gates (plan v4 section 3, "联合算子 QC").

Stage 'head' (per head model, E1 E9 E10 E18):
  1. Rebuild the MEG and EEG single-modality MNE operators with the SAME build function used for the joint operator
     (make_inverse_operator: loose 0.2, depth 0.8, use_cps, explicit rank) from the stored forward, the inverse-embedded
     noise covariance (DV-B2) and the inverse projectors; compare kernels with the existing operators.
  2. Joint MEG+EEG operator: merged stored forwards (identical source space and head<->MRI transform, checked),
     block-diagonal noise covariance (no MEG-EEG cross-covariance; matches the independent sensor-noise draws),
     projectors = MEG inverse projectors + EEG inverse projectors, rank {'meg': r_M, 'eeg': r_E}.
     QC: apply_inverse agreement, whitening identity, joint rank, depth prior recorded, row-space consistency with the
     block-whitened coordinates [z_M; z_E] of the v3 caches; kernel Kt_JOINT = K_J @ blockdiag(Bp_M, Bp_E).
  3. EEG generation forward (ico5, jittered transform, mindist 2 mm; v3 recipe): (a) rebuilt with the stored BEM
     solution (must reproduce the cached v3 BGt), (b) BEM re-solved from its surfaces at the default conductivity
     (conductivity-only path check), (c) BEM re-solved with the perturbed skull conductivity (Experiment A generation).
Stage 'group': 4-head patch unions, distance maps, truth regions (MEG, EEG, JOINT operators), per-head patch distances,
  EEG 32/16 farthest-point channel subsets and per-head subset whiteners.

Usage: build_q2cache.py head [--jobs 4] [--only E1 ...] | group | qc
"""
import sys
import copy
import json
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import q2common as qc_
from q2common import (HEADS, SITES, PATCH_RADIUS, CACHE, RESULTS, V3_CACHE, utcnow, write_json, save_npz_atomic, log,
                      provenance, md5_file, SIGMA_DEFAULT, SIGMA_PERTURBED)

import numpy as np
import scipy.sparse as sp
import mne
from mne.minimum_norm import read_inverse_operator, make_inverse_operator, apply_inverse, prepare_inverse_operator

from simlib.common import OPS, HMS, SUBJECTS_DIR, CFG          # v3, read-only
from simlib import geometry as geo
import build_cache as bc                                         # v3, read-only (kernel_from_inv, eeg_info_for)

mne.set_log_level("ERROR")
LAMBDA2 = CFG["inverse"]["lambda2"]
MODS = ("meg", "eeg")


def _info_fwd(sub, mod, inv):
    """Channel-picked measurement info with the inverse projectors (v3 build_cache recipe)."""
    ch = list(inv["noise_cov"]["names"])
    full = mne.io.read_info(OPS / sub / f"{sub}_meg-info.fif") if mod == "meg" else bc.eeg_info_for(sub, inv)
    info = mne.pick_info(full, [full["ch_names"].index(n) for n in ch])
    with info._unlock():
        info["projs"] = copy.deepcopy(inv["projs"])
        info["bads"] = []
    return info


def _cov_from_inv(inv):
    nc = inv["noise_cov"]
    return mne.Covariance(np.asarray(nc["data"], float), list(nc["names"]), bads=[], projs=[], nfree=int(nc["nfree"]))


def _rank(inv):
    return int((np.asarray(inv["noise_cov"]["eig"]) > 0).sum())


def build_operator(info, fwd, cov, rank):
    """THE build function (single-modality rebuilds and the joint operator)."""
    return make_inverse_operator(info, fwd, cov, loose=0.2, depth=0.8, rank=rank, use_cps=True, verbose=False)


def _whitener_basis(inv):
    """v3 recipe: rank-r whitener rows B (r x nch) spanning whitener@proj; Bp = pinv(B)."""
    ip = prepare_inverse_operator(inv, nave=1, lambda2=LAMBDA2, method="MNE", verbose=False)
    B_full = np.asarray(ip["whitener"] @ ip["proj"], float)
    Uw, Sw, _ = np.linalg.svd(B_full, full_matrices=False)
    r = int((Sw > Sw.max() * 1e-6).sum())
    B = Uw[:, :r].T @ B_full
    return B, np.linalg.pinv(B), r


def _fixed_gain(fwd, ch):
    f = mne.convert_forward_solution(fwd, surf_ori=True, force_fixed=True, use_cps=True)
    G = f["sol"]["data"][[f["sol"]["row_names"].index(n) for n in ch]]
    return np.asarray(G, float), f


def _rowcorr(A, B):
    a = A - A.mean(1, keepdims=True)
    b = B - B.mean(1, keepdims=True)
    return np.sum(a * b, 1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-300)


def _apply_inverse_relerr(inv, info, K, G, seed=0):
    rng = np.random.default_rng(seed)
    x = G[:, :50] @ rng.standard_normal((50, 3)) * 1e-8
    ev = mne.EvokedArray(x, info, tmin=0.0, nave=1, verbose=False)
    stc = apply_inverse(ev, inv, lambda2=LAMBDA2, method="MNE", pick_ori="normal", verbose=False)
    return float(np.linalg.norm(stc.data - K @ x) / np.linalg.norm(stc.data))


def _merge_info(info_m, info_e, projs):
    im, ie = info_m.copy(), info_e.copy()
    with ie._unlock():
        ie["sfreq"] = im["sfreq"]
        ie["highpass"], ie["lowpass"] = im["highpass"], im["lowpass"]
    raw = mne.io.RawArray(np.zeros((len(im["ch_names"]), 1)), im, verbose=False)
    raw.add_channels([mne.io.RawArray(np.zeros((len(ie["ch_names"]), 1)), ie, verbose=False)], force_update_info=True)
    info = raw.info.copy()
    with info._unlock():
        info["projs"] = copy.deepcopy(projs)
        info["bads"] = []
    return info


def _merge_fwd(fwd_m, fwd_e, info_j):
    from mne.forward.forward import _merge_fwds
    fm, fe = fwd_m.copy(), fwd_e.copy()
    for k in ("source_ori", "nsource", "coord_frame", "surf_ori"):
        assert fm[k] == fe[k], k
    assert np.array_equal(fm["source_rr"], fe["source_rr"]) and np.array_equal(fm["source_nn"], fe["source_nn"])
    assert np.array_equal(fm["mri_head_t"]["trans"], fe["mri_head_t"]["trans"])
    f = _merge_fwds({"meg": fm, "eeg": fe})
    f["info"] = mne.pick_info(info_j, [info_j["ch_names"].index(n) for n in f["sol"]["row_names"]])
    return f


def _gen_forward(info, trans, src, bem, ch, B):
    fwd = mne.make_forward_solution(info, trans=trans, src=copy.deepcopy(src), bem=bem, meg=False, eeg=True,
                                    mindist=CFG["generation"]["mindist_mm"], n_jobs=1, verbose=False)
    G, f = _fixed_gain(fwd, ch)
    gv = [np.asarray(s["vertno"]) for s in f["src"]]
    return (B @ G * 1e-9).astype(np.float32), gv


def _bem_with_sigma(bem_file, sigma):
    surfs = mne.read_bem_surfaces(bem_file, verbose=False)
    ids = [s["id"] for s in surfs]
    order = {mne.io.constants.FIFF.FIFFV_BEM_SURF_ID_BRAIN: 0, mne.io.constants.FIFF.FIFFV_BEM_SURF_ID_SKULL: 1,
             mne.io.constants.FIFF.FIFFV_BEM_SURF_ID_HEAD: 2}
    for s in surfs:
        s["sigma"] = float(sigma[order[s["id"]]])
    return mne.make_bem_solution(surfs, verbose=False), ids, [float(s["sigma"]) for s in surfs]


def build_head(sub):
    t0 = utcnow()
    d = OPS / sub
    qc = {"subject": sub}
    inv = {m: read_inverse_operator(d / f"{sub}_{m}_shrunk-inv.fif", verbose=False) for m in MODS}
    fwd = {m: mne.read_forward_solution(d / f"{sub}_{m}-fwd.fif", verbose=False) for m in MODS}
    v3c = {m: np.load(V3_CACHE / f"hm_{sub}_{m}.npz") for m in MODS}
    ch = {m: list(inv[m]["noise_cov"]["names"]) for m in MODS}
    assert ch["meg"] == v3c["meg"]["ch_names"].tolist() and ch["eeg"] == v3c["eeg"]["ch_names"].tolist()
    info = {m: _info_fwd(sub, m, inv[m]) for m in MODS}
    rank = {m: _rank(inv[m]) for m in MODS}
    out = {}

    # ---------- original kernels, whitener bases (v3 recipe; must equal the cached v3 arrays) ----------
    K, Bw, Bpw, G = {}, {}, {}, {}
    for m in MODS:
        K[m], _, vertno = bc.kernel_from_inv(inv[m], "MNE")
        Bw[m], Bpw[m], r = _whitener_basis(inv[m])
        assert r == rank[m] == int(v3c[m]["rank"][0]), (m, r, rank[m])
        G[m], _ = _fixed_gain(fwd[m], ch[m])
        s = float(json.loads((V3_CACHE / f"hm_{sub}_{m}.json").read_text())["kernel_scale"]["MNE"])
        qc[f"{m}_v3cache_Bp_equal_float32"] = bool(np.array_equal(Bpw[m].astype(np.float32), v3c[m]["Bp"]))
        qc[f"{m}_v3cache_Kt_equal_float32"] = bool(np.array_equal(((K[m] @ Bpw[m]) / s).astype(np.float32), v3c[m]["Kt_MNE"]))
        qc[f"{m}_v3cache_Kt_max_abs_diff"] = float(np.abs(((K[m] @ Bpw[m]) / s).astype(np.float32) - v3c[m]["Kt_MNE"]).max())
        qc[f"{m}_rank"] = rank[m]

    # ---------- 1. rebuild single-modality operators with the joint build function ----------
    for m in MODS:
        inv_r = build_operator(info[m], fwd[m], _cov_from_inv(inv[m]), {m: rank[m]})
        Kr, _, _ = bc.kernel_from_inv(inv_r, "MNE")
        rc = _rowcorr(Kr, K[m])
        qc[f"rebuild_{m}"] = {"kernel_relerr_fro": float(np.linalg.norm(Kr - K[m]) / np.linalg.norm(K[m])),
                              "row_corr_min": float(rc.min()), "row_corr_median": float(np.median(rc)),
                              "apply_inverse_relerr": _apply_inverse_relerr(inv_r, info[m], Kr, G[m]),
                              "depth_prior_max_abs_diff_vs_original": float(np.abs(inv_r["depth_prior"]["data"] - inv[m]["depth_prior"]["data"]).max()),
                              "source_cov_max_rel_diff_vs_original": float(np.max(np.abs(inv_r["source_cov"]["data"] - inv[m]["source_cov"]["data"]) / inv[m]["source_cov"]["data"]))}
        qc[f"original_{m}_apply_inverse_relerr"] = _apply_inverse_relerr(inv[m], info[m], K[m], G[m])

    # ---------- 2. joint operator ----------
    projs_j = copy.deepcopy(inv["meg"]["projs"]) + copy.deepcopy(inv["eeg"]["projs"])
    info_j = _merge_info(info["meg"], info["eeg"], projs_j)
    ch_j = ch["meg"] + ch["eeg"]
    assert info_j["ch_names"] == ch_j
    fwd_j = _merge_fwd(fwd["meg"], fwd["eeg"], info_j)
    nm, ne = len(ch["meg"]), len(ch["eeg"])
    Cj = np.zeros((nm + ne, nm + ne))
    Cj[:nm, :nm] = np.asarray(inv["meg"]["noise_cov"]["data"], float)
    Cj[nm:, nm:] = np.asarray(inv["eeg"]["noise_cov"]["data"], float)
    cov_j = mne.Covariance(Cj, ch_j, bads=[], projs=[], nfree=int(min(inv["meg"]["noise_cov"]["nfree"], inv["eeg"]["noise_cov"]["nfree"])))
    inv_j = build_operator(info_j, fwd_j, cov_j, {"meg": rank["meg"], "eeg": rank["eeg"]})
    Kj, _, vertno_j = bc.kernel_from_inv(inv_j, "MNE")
    assert all(np.array_equal(a, b) for a, b in zip(vertno, vertno_j))
    assert list(inv_j["noise_cov"]["names"]) == ch_j
    Gj = np.vstack([G["meg"], G["eeg"]])
    # joint whitener basis per channel-type block (a single relative singular-value threshold is invalid across
    # T and V units: EEG whitener rows are ~1e-7 of the MEG rows), each block with the v3 recipe
    ipj = prepare_inverse_operator(inv_j, nave=1, lambda2=LAMBDA2, method="MNE", verbose=False)
    Wf = np.asarray(ipj["whitener"] @ ipj["proj"], float)
    blocks_b, rblk = [], []
    for a_, b_ in ((0, nm), (nm, nm + ne)):
        Ub, Sb, _ = np.linalg.svd(Wf[a_:b_, a_:b_], full_matrices=False)
        rb = int((Sb > Sb.max() * 1e-6).sum())
        blocks_b.append(Ub[:, :rb].T @ Wf[a_:b_, a_:b_])
        rblk.append(rb)
    Bj = np.zeros((sum(rblk), nm + ne))
    Bj[:rblk[0], :nm] = blocks_b[0]
    Bj[rblk[0]:, nm:] = blocks_b[1]
    rj = sum(rblk)
    Ug, Sg, _ = np.linalg.svd(Wf, full_matrices=False)
    qc_wf = {"whitener_offdiag_block_max_abs_rel": float(max(np.abs(Wf[:nm, nm:]).max(), np.abs(Wf[nm:, :nm]).max()) / np.abs(Wf).max()),
             "rank_blocks_meg_eeg": rblk, "rank_mne_noise_cov_eig_pos": int((np.asarray(inv_j["noise_cov"]["eig"]) > 0).sum()),
             "rank_single_global_threshold_1e-6_not_used": int((Sg > Sg.max() * 1e-6).sum())}
    Cj_prep = np.asarray(inv_j["noise_cov"]["data"], float)
    Bblk = np.zeros((rank["meg"] + rank["eeg"], nm + ne))
    Bblk[:rank["meg"], :nm] = Bw["meg"]
    Bblk[rank["meg"]:, nm:] = Bw["eeg"]
    Bpblk = np.zeros((nm + ne, rank["meg"] + rank["eeg"]))
    Bpblk[:nm, :rank["meg"]] = Bpw["meg"]
    Bpblk[nm:, rank["meg"]:] = Bpw["eeg"]
    dp_j, dp_m, dp_e = (inv_j["depth_prior"]["data"], inv["meg"]["depth_prior"]["data"], inv["eeg"]["depth_prior"]["data"])
    qc["joint"] = {
        "n_channels": nm + ne, "rank_joint": rj, "rank_meg": rank["meg"], "rank_eeg": rank["eeg"], **qc_wf,
        "rank_ok_133_136": bool(133 <= rj <= 136 and rj == rank["meg"] + rank["eeg"] == qc_wf["rank_mne_noise_cov_eig_pos"]
                                and rblk == [rank["meg"], rank["eeg"]]),
        "apply_inverse_relerr": _apply_inverse_relerr(inv_j, info_j, Kj, Gj),
        "whitening_identity_max_abs_err_mne_whitener": float(np.abs(Bj @ Cj_prep @ Bj.T - np.eye(rj)).max()),
        "whitening_identity_max_abs_err_block_whitener": float(np.abs(Bblk @ Cj_prep @ Bblk.T - np.eye(Bblk.shape[0])).max()),
        "prepared_cov_offdiag_block_max_abs_rel": float(np.abs(Cj_prep[:nm, nm:]).max() / np.abs(Cj_prep).max()),
        "rowspace_K_Bp_B_relerr": float(np.linalg.norm(Kj @ Bpblk @ Bblk - Kj) / np.linalg.norm(Kj)),
        "projs": [p["desc"] for p in inv_j["projs"]],
        "depth_prior": {"definition": "MNE make_inverse_operator depth=0.8 -> depth_mne defaults (exp 0.8, limit 10, limit_depth_chs True: gradiometers only when present)",
                        "joint_vs_meg_max_abs_diff": float(np.abs(dp_j - dp_m).max()),
                        "joint_vs_eeg_max_abs_diff": float(np.abs(dp_j - dp_e).max()),
                        "joint_min_max": [float(dp_j.min()), float(dp_j.max())]},
        "source_cov_scale_joint_over_meg_median": float(np.median(inv_j["source_cov"]["data"] / inv["meg"]["source_cov"]["data"])),
        "orient_prior_unique": np.unique(np.round(inv_j["orient_prior"]["data"], 6)).tolist(),
        "n_sing": int(len(inv_j["sing"])),
    }
    Ktj = Kj @ Bpblk
    sj = float(np.median(np.linalg.norm(Ktj, axis=1)))
    out["Kt_JOINT"] = (Ktj / sj).astype(np.float32)
    out["kernel_scale_JOINT"] = np.array([sj])
    out["K_MEG"], out["K_EEG"], out["K_JOINT"] = K["meg"], K["eeg"], Kj
    out["G_inv_MEG"], out["G_inv_EEG"] = G["meg"], G["eeg"]
    out["B_MEG"], out["B_EEG"], out["Bp_MEG"], out["Bp_EEG"] = Bw["meg"], Bw["eeg"], Bpw["meg"], Bpw["eeg"]
    # joint PSF envelopes of the 15 mm patches (v3 recipe: R = K G_inv, multiplicity weights)
    morph = v3c["meg"]["morph"]
    for site in SITES:
        pk = f"{site}_{PATCH_RADIUS}"
        u, w = v3c["meg"][f"patch_{pk}_srcidx"], v3c["meg"][f"patch_{pk}_srcw"].astype(float)
        env = np.sqrt(((Kj @ Gj[:, u]) ** 2) @ w)
        env = env / env.max()
        out[f"psf_JOINT_{pk}"] = env.astype(np.float32)
        out[f"psffs_JOINT_{pk}"] = env[morph].astype(np.float32)
    # source geometry (head frame) and inner-skull / scalp surfaces for Experiment B
    _, ffix = _fixed_gain(fwd["meg"], ch["meg"])
    out["source_rr_head_m"] = np.asarray(ffix["source_rr"], float)
    out["source_nn_head"] = np.asarray(ffix["source_nn"], float)
    T_mh = np.asarray(fwd["meg"]["mri_head_t"]["trans"], float)
    bem_file = HMS / sub / f"{sub}-3layer-bem.fif"
    for s in mne.read_bem_surfaces(bem_file, verbose=False):
        name = {mne.io.constants.FIFF.FIFFV_BEM_SURF_ID_BRAIN: "inner_skull", mne.io.constants.FIFF.FIFFV_BEM_SURF_ID_SKULL: "outer_skull",
                mne.io.constants.FIFF.FIFFV_BEM_SURF_ID_HEAD: "scalp"}[s["id"]]
        assert s["coord_frame"] == mne.io.constants.FIFF.FIFFV_COORD_MRI
        out[f"{name}_rr_head_m"] = (s["rr"] @ T_mh[:3, :3].T + T_mh[:3, 3]).astype(float)
        out[f"{name}_tris"] = s["tris"].astype(np.int32)
    out["eeg_loc_head_m"] = np.array([info["eeg"]["chs"][i]["loc"][:3] for i in range(ne)], float)

    # ---------- 3. EEG generation forwards ----------
    src_gen = mne.setup_source_space(sub, spacing=CFG["generation"]["spacing"], subjects_dir=SUBJECTS_DIR, add_dist="patch",
                                     n_jobs=1, verbose=False)
    trans_jit = mne.transforms.Transform("mri", "head", np.asarray(v3c["eeg"]["trans_jit"], float))
    bem0 = mne.read_bem_solution(bem_file, verbose=False)
    qc["bem_file_sigma"] = [float(x) for x in bem0["sigma"]]
    BGt_a, gv = _gen_forward(info["eeg"], trans_jit, src_gen, bem0, ch["eeg"], Bw["eeg"])
    assert np.array_equal(gv[0], v3c["eeg"]["gen_vertno_lh"]) and np.array_equal(gv[1], v3c["eeg"]["gen_vertno_rh"])
    bem_b, ids, sig_b = _bem_with_sigma(bem_file, SIGMA_DEFAULT)
    BGt_b, _ = _gen_forward(info["eeg"], trans_jit, src_gen, bem_b, ch["eeg"], Bw["eeg"])
    bem_c, _, sig_c = _bem_with_sigma(bem_file, SIGMA_PERTURBED)
    BGt_c, _ = _gen_forward(info["eeg"], trans_jit, src_gen, bem_c, ch["eeg"], Bw["eeg"])
    ref = v3c["eeg"]["BGt"]
    nref = float(np.abs(ref).max())

    def colstats(A, Bm):
        a, b = A.astype(float), Bm.astype(float)
        cc = np.sum(a * b, 0) / (np.linalg.norm(a, axis=0) * np.linalg.norm(b, axis=0) + 1e-30)
        nr = np.linalg.norm(a, axis=0) / (np.linalg.norm(b, axis=0) + 1e-30)
        return {"col_corr_median": float(np.median(cc)), "col_corr_p05": float(np.percentile(cc, 5)), "col_corr_min": float(cc.min()),
                "norm_ratio_median": float(np.median(nr)), "norm_ratio_p05": float(np.percentile(nr, 5)), "norm_ratio_p95": float(np.percentile(nr, 95))}
    qc["eeg_generation"] = {
        "a_stored_solution_vs_v3_cache": {"bit_identical": bool(np.array_equal(BGt_a, ref)),
                                          "max_abs_diff_rel_to_max": float(np.abs(BGt_a - ref).max() / nref)},
        "b_resolved_default_sigma_vs_v3_cache": {"sigma": sig_b, "surface_ids": ids,
                                                 "max_abs_diff_rel_to_max": float(np.abs(BGt_b - ref).max() / nref),
                                                 **colstats(BGt_b, ref)},
        "c_perturbed_vs_v3_cache": {"sigma": sig_c, **colstats(BGt_c, ref)},
        "n_gen_sources": int(ref.shape[1]),
    }
    out["BGt_EEG_pert"] = BGt_c
    out["sigma_perturbed"] = np.array(sig_c)
    out["meta_subject"] = np.array(sub)
    save_npz_atomic(CACHE / f"q2_head_{sub}.npz", **out)
    qc["provenance"] = provenance(__file__, start=t0, inputs=[d / f"{sub}_{m}_shrunk-inv.fif" for m in MODS] +
                                  [d / f"{sub}_{m}-fwd.fif" for m in MODS] + [V3_CACHE / f"hm_{sub}_{m}.npz" for m in MODS] + [bem_file])
    write_json(CACHE / f"q2_head_{sub}.json", qc)
    log(f"{sub}: joint rank {rj}, rebuild relerr meg {qc['rebuild_meg']['kernel_relerr_fro']:.2e} eeg {qc['rebuild_eeg']['kernel_relerr_fro']:.2e}, "
        f"gen a identical {qc['eeg_generation']['a_stored_solution_vs_v3_cache']['bit_identical']}")
    return sub


# ----------------------------------------------------------------------------------------------------------------- group
def fps_order(pos, start):
    """Greedy farthest-point sampling order over the rows of pos (Euclidean), starting at index start; ties -> lowest index."""
    n = len(pos)
    order = [int(start)]
    dmin = np.linalg.norm(pos - pos[start], axis=1)
    for _ in range(n - 1):
        dmin_masked = dmin.copy()
        dmin_masked[order] = -1.0
        j = int(np.argmax(dmin_masked))
        order.append(j)
        dmin = np.minimum(dmin, np.linalg.norm(pos - pos[j], axis=1))
    return order


def subset_transform(Bp, sel, tol=1e-10):
    """Unwhiten -> select -> re-average-reference -> rewhiten. Physical noise covariance of the simulated EEG = Bp Bp^T
    (the measured shrunk covariance restricted to its whitened subspace). Returns T (rank x n) with z_sub = T x[sel],
    the re-referencing matrix H (n x n), and the rank."""
    n = len(sel)
    H = np.eye(n) - np.ones((n, n)) / n
    Cphys = Bp @ Bp.T
    Cs = H @ Cphys[np.ix_(sel, sel)] @ H
    lam, U = np.linalg.eigh(Cs)
    keep = lam > lam.max() * tol
    W = (U[:, keep] / np.sqrt(lam[keep])).T
    return W @ H, H, int(keep.sum()), lam


def build_group():
    t0 = utcnow()
    fsb = bc.load_fsbase()
    xyz, hemi = fsb["xyz"], fsb["hemi"]
    nfs = xyz.shape[0]
    vno = [fsb["vertno_lh"], fsb["vertno_rh"]]
    off = [0, len(vno[0])]
    graphs = {}
    for h, hn in enumerate(("lh", "rh")):
        rr, tri = mne.read_surface(SUBJECTS_DIR / "fsaverage" / "surf" / f"{hn}.white")
        graphs[h] = geo.mesh_graph(rr, tri)
    v3c = {s: np.load(V3_CACHE / f"hm_{s}_meg.npz") for s in HEADS}
    v3e = {s: np.load(V3_CACHE / f"hm_{s}_eeg.npz") for s in HEADS}
    q2h = {s: np.load(CACHE / f"q2_head_{s}.npz") for s in HEADS}
    out, summ = {}, {"truth": {}, "patch": {}}
    for site in SITES:
        pk = f"{site}_{PATCH_RADIUS}"
        for s in HEADS:
            assert np.array_equal(v3c[s][f"patch_{pk}_fs"], v3e[s][f"patch_{pk}_fs"])
        union = np.unique(np.concatenate([v3c[s][f"patch_{pk}_fs"] for s in HEADS]))
        out[f"patchfs_{pk}"] = union.astype(np.int32)
        out[f"centroid_{pk}"] = xyz[union].mean(0)
        out[f"dist_eu_{pk}"] = np.min(np.linalg.norm(xyz[:, None, :] - xyz[union][None, :, :], axis=2), axis=1).astype(np.float32)
        ge = np.full(nfs, CFG["outcomes"]["ple_cross_hemisphere_geodesic_mm"])
        for h in (0, 1):
            uh = union[hemi[union] == h]
            if len(uh):
                dd = geo.geodesic_from(graphs[h], vno[h][uh - off[h]])
                ge[off[h]:off[h] + len(vno[h])] = dd[vno[h]]
        out[f"dist_geo_{pk}"] = ge.astype(np.float32)
        for s in HEADS:
            ps = v3c[s][f"patch_{pk}_fs"]
            out[f"dist_eu_{s}_{pk}"] = np.min(np.linalg.norm(xyz[:, None, :] - xyz[ps][None, :, :], axis=2), axis=1).astype(np.float32)
        summ["patch"][pk] = {"n_union": int(len(union)), "n_per_head": {s: int(len(v3c[s][f"patch_{pk}_fs"])) for s in HEADS}}
        for op in ("MEG", "EEG", "JOINT"):
            if op == "MEG":
                psfs = np.stack([v3c[s][f"psffs_MNE_{pk}"] for s in HEADS])
            elif op == "EEG":
                psfs = np.stack([v3e[s][f"psffs_MNE_{pk}"] for s in HEADS])
            else:
                psfs = np.stack([q2h[s][f"psffs_JOINT_{pk}"] for s in HEADS])
            pm = psfs.astype(np.float64).mean(0)
            region = pm >= 0.5 * pm.max()
            region[union] = True
            out[f"psfmean_{op}_{pk}"] = pm.astype(np.float32)
            out[f"truth_{op}_{pk}"] = region
            summ["truth"][f"{op}_{pk}"] = {"n_truth_vertices": int(region.sum()), "max_eu_extent_mm": float(out[f"dist_eu_{pk}"][region].max())}
    # EEG subsets: farthest-point sampling on the mean (over the 4 heads) head-frame electrode positions
    locs = np.stack([q2h[s]["eeg_loc_head_m"] for s in HEADS])
    names = v3e[HEADS[0]]["ch_names"].tolist()
    for s in HEADS:
        assert v3e[s]["ch_names"].tolist() == names
    pos = locs.mean(0)
    start = int(np.argmax(pos[:, 2]))
    order = fps_order(pos, start)
    # the lists used are the DV-C16 frozen story-data lists (identical 64 channel names); the simulation's own FPS order on
    # the 4 heads is recorded for comparison only
    story_md5 = md5_file(qc_.STORY_SUBSETS_FILE)
    assert story_md5 == qc_.STORY_SUBSETS_MD5, story_md5
    story = json.loads(qc_.STORY_SUBSETS_FILE.read_text())
    assert story["channel_names_all"] == names, "channel names differ between the story-data file and the simulation EEG cache"
    summ["eeg_subsets"] = {"rule": "DV-C16 frozen farthest-point lists of the story-data arm: " + story["rule"] + "; positions: " + story["positions"],
                           "source_file": str(qc_.STORY_SUBSETS_FILE), "source_md5": story_md5, "start_channel": story["start_channel"],
                           "sequence_names": story["sequence_names"],
                           "simulation_own_fps_not_used": {"rule": "same rule on the mean head-frame positions of the 4 simulation heads",
                                                           "start_channel": names[start], "fps_order": [names[i] for i in order],
                                                           "max_pos_sd_over_heads_mm": float(locs.std(0).max() * 1000)}}
    for tag, n in qc_.EEG_SUBSETS.items():
        sub_names = story["subsets"][str(n)]["names"]
        assert len(sub_names) == n and sub_names == story["sequence_names"][:n]
        sel = sorted(names.index(c) for c in sub_names)
        summ["eeg_subsets"].setdefault("overlap_with_simulation_own_fps", {})[tag] = len(set(sel) & set(order[:n]))
        out[f"subset_{tag}_idx"] = np.array(sel, np.int32)
        summ["eeg_subsets"][tag] = [names[i] for i in sel]
        for s in HEADS:
            T, H, rk, lam = subset_transform(q2h[s]["Bp_EEG"], sel)
            out[f"subset_{tag}_{s}_T"] = T
            out[f"subset_{tag}_{s}_H"] = H
            summ["eeg_subsets"].setdefault(f"{tag}_rank", {})[s] = rk
            summ["eeg_subsets"].setdefault(f"{tag}_eig_ratio_kept_min", {})[s] = float(np.sort(lam)[::-1][rk - 1] / lam.max())
            # identity check: whitened subset noise covariance
            Cphys = q2h[s]["Bp_EEG"] @ q2h[s]["Bp_EEG"].T
            Ii = T @ Cphys[np.ix_(sel, sel)] @ T.T
            summ["eeg_subsets"].setdefault(f"{tag}_whitening_identity_err", {})[s] = float(np.abs(Ii - np.eye(rk)).max())
    out["eeg_ch_names"] = np.array(names)
    save_npz_atomic(CACHE / "q2_group.npz", **out)
    summ["provenance"] = provenance(__file__, start=t0, inputs=[CACHE / f"q2_head_{s}.npz" for s in HEADS] +
                                    [V3_CACHE / f"hm_{s}_{m}.npz" for s in HEADS for m in MODS] + [V3_CACHE / "fsbase.npz",
                                                                                                    qc_.STORY_SUBSETS_FILE])
    write_json(CACHE / "q2_group.json", summ)
    log("group cache written")


# ----------------------------------------------------------------------------------------------------------------- QC gate
def qc_gate():
    """Collect the joint-operator QC gates (all must pass) into results/QC_cache_gates.json."""
    t0 = utcnow()
    res = {"gates": {}, "heads": {}}
    ok_all = True
    for s in HEADS:
        q = json.loads((CACHE / f"q2_head_{s}.json").read_text())
        g = {}
        for m in MODS:
            rb = q[f"rebuild_{m}"]
            g[f"rebuild_{m}_relerr_le_1e-5"] = rb["kernel_relerr_fro"] <= 1e-5
            g[f"rebuild_{m}_rowcorr_ge_0.99999"] = rb["row_corr_min"] >= 0.99999
            g[f"rebuild_{m}_apply_inverse_le_1e-10"] = rb["apply_inverse_relerr"] <= 1e-10
            g[f"v3cache_{m}_Bp_identical"] = q[f"{m}_v3cache_Bp_equal_float32"]
        j = q["joint"]
        g["joint_apply_inverse_le_1e-10"] = j["apply_inverse_relerr"] <= 1e-10
        g["joint_whitening_identity_le_1e-6"] = (j["whitening_identity_max_abs_err_mne_whitener"] <= 1e-6 and
                                                 j["whitening_identity_max_abs_err_block_whitener"] <= 1e-6)
        g["joint_rank_133_136"] = j["rank_ok_133_136"]
        g["joint_rowspace_block_whitened_le_1e-6"] = j["rowspace_K_Bp_B_relerr"] <= 1e-6
        g["joint_depth_prior_recorded"] = "depth_prior" in j
        g["eeg_generation_a_reproduces_v3_cache"] = q["eeg_generation"]["a_stored_solution_vs_v3_cache"]["max_abs_diff_rel_to_max"] <= 1e-6
        g["eeg_generation_b_default_sigma_path_le_1e-4"] = q["eeg_generation"]["b_resolved_default_sigma_vs_v3_cache"]["max_abs_diff_rel_to_max"] <= 1e-4
        res["heads"][s] = {k: bool(v) for k, v in g.items()}
        ok_all &= all(g.values())
    res["all_cache_gates_pass"] = bool(ok_all)
    res["note"] = ("Readout bit-identity gates (MEG readout and default-conductivity EEG readout equal to the v3 single-modality path) "
                   "are run by run_q2.py qc-identity and recorded in results/QC_identity.json.")
    res["provenance"] = provenance(__file__, start=t0, inputs=[CACHE / f"q2_head_{s}.json" for s in HEADS])
    write_json(RESULTS / "QC_cache_gates.json", res)
    log(f"cache gates: {'PASS' if ok_all else 'FAIL'}")
    return ok_all


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["head", "group", "qc"])
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--only", nargs="*", default=None)
    a = ap.parse_args()
    if a.stage == "head":
        todo = a.only or HEADS
        from joblib import Parallel, delayed

        def job(s):
            import traceback
            try:
                return build_head(s)
            except Exception:
                return "ERROR " + s + "\n" + traceback.format_exc()
        res = Parallel(n_jobs=min(a.jobs, len(todo)), backend="loky")(delayed(job)(s) for s in todo)
        bad = [r for r in res if r.startswith("ERROR")]
        for r in res:
            log(r[:3000])
        sys.exit(2 if bad else 0)
    elif a.stage == "group":
        build_group()
    else:
        sys.exit(0 if qc_gate() else 3)


if __name__ == "__main__":
    main()
