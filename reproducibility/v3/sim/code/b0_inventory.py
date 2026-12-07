"""B0 inventory (spec 3.1) -> sim/results/B0_inventory.json

Read-only scan of head models, MEG/EEG operators, covariances, BEMs, transforms, surfaces,
empty-room recordings and noise inputs for the virtual-group simulation.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from simlib.common import (CFG, R, OPS, HMS, SUBJECTS_DIR, RESULTS, utcnow, write_json, provenance, log)

import json
import numpy as np
import mne
from mne.minimum_norm import read_inverse_operator, prepare_inverse_operator
from mne.minimum_norm.inverse import _assemble_kernel

mne.set_log_level("ERROR")
T0 = utcnow()


def cov_rank(C, tol=1e-8):
    ev = np.linalg.eigvalsh(0.5 * (C + C.T))
    return int((ev > ev.max() * tol).sum())


def trans_diff(t1, t2):
    """Translation (mm) and rotation (deg) between two 4x4 transforms of the same direction."""
    d = np.linalg.inv(t1) @ t2
    tr = float(np.linalg.norm(d[:3, 3]) * 1000)
    cosang = np.clip((np.trace(d[:3, :3]) - 1) / 2, -1, 1)
    return tr, float(np.degrees(np.arccos(cosang)))


def sss_info(info):
    out = []
    for ph in info.get("proc_history", []) or []:
        mi = ph.get("max_info", {})
        si = mi.get("sss_info", {})
        st = mi.get("max_st", {})
        out.append({"sss_nfree": si.get("nfree"), "in_order": si.get("in_order"), "out_order": si.get("out_order"),
                    "tsss_buflen_s": st.get("buflen"), "tsss_subspcorr": st.get("subspcorr")})
    return out


def check_modality(sub, mod):
    d = OPS / sub
    files = {
        "fwd": d / f"{sub}_{mod}-fwd.fif",
        "inv_shrunk": d / f"{sub}_{mod}_shrunk-inv.fif",
        "inv_isotropic": d / f"{sub}_{mod}_isotropic-inv.fif",
        "cov_shrunk": d / f"{sub}_{mod}_shrunk-cov.fif",
        "cov_isotropic": d / f"{sub}_{mod}_isotropic-cov.fif",
        "info": d / f"{sub}_{mod}-info.fif",
    }
    rec = {"files": {k: (str(v.resolve()) if v.exists() else None) for k, v in files.items()}}
    required = ["fwd", "inv_shrunk", "cov_shrunk", "inv_isotropic", "cov_isotropic"]
    if not all(files[k].exists() for k in ["fwd", "inv_shrunk", "cov_shrunk"]):
        rec["valid"] = False
        rec["reason"] = "missing fwd/inv_shrunk/cov_shrunk"
        return rec
    try:
        fwd = mne.read_forward_solution(files["fwd"])
        inv = read_inverse_operator(files["inv_shrunk"])
        cov = mne.read_cov(files["cov_shrunk"])
        rec["n_channels"] = int(inv["nchan"])
        rec["n_sources"] = int(inv["nsource"])
        rec["source_space"] = {"kind": inv["src"].kind, "n_per_hemi": [int(len(s["vertno"])) for s in inv["src"]],
                               "full_surface_np": [int(s["np"]) for s in inv["src"]], "spacing_label": "ico4 (v2 operators)"}
        op = inv["orient_prior"]["data"] if inv["orient_prior"] is not None else None
        rec["orientation"] = {"inverse_source_ori": "free(loose)" if inv["source_ori"] == 2 else "fixed",
                              "loose": float(np.min(op)) if op is not None else None,
                              "depth_prior": inv["depth_prior"] is not None,
                              "forward_columns": int(fwd["sol"]["data"].shape[1]),
                              "pick_ori_used": "normal"}
        fwd_v = [np.asarray(s["vertno"]) for s in fwd["src"]]
        inv_v = [np.asarray(s["vertno"]) for s in inv["src"]]
        rec["fwd_inv_vertices_equal"] = bool(all(np.array_equal(a, b) for a, b in zip(fwd_v, inv_v)))
        rec["cov_shrunk"] = {"method": cov.get("method"), "nfree": int(cov["nfree"]), "rank": cov_rank(cov.data),
                             "projs": [p["desc"] for p in cov["projs"]], "bads": list(cov["bads"])}
        if files["cov_isotropic"].exists():
            ci = mne.read_cov(files["cov_isotropic"])
            rec["cov_isotropic"] = {"rank": cov_rank(ci.data), "nfree": int(ci["nfree"])}
        rec["inverse_projs"] = [p["desc"] for p in inv["projs"]]
        # kernel assembles?
        ip = prepare_inverse_operator(inv, nave=1, lambda2=CFG["inverse"]["lambda2"], method="MNE", verbose=False)
        K, _, _, _ = _assemble_kernel(ip, None, "MNE", "normal", use_cps=True)
        rec["kernel_shape"] = list(K.shape)
        rec["kernel_finite"] = bool(np.isfinite(K).all())
        if files["inv_isotropic"].exists():
            inv_i = read_inverse_operator(files["inv_isotropic"])
            rec["isotropic_inverse_vertices_equal"] = bool(all(np.array_equal(np.asarray(a["vertno"]), np.asarray(b["vertno"]))
                                                               for a, b in zip(inv_i["src"], inv["src"])))
        if files["info"].exists():
            info = mne.io.read_info(files["info"])
            rec["info_sfreq"] = float(info["sfreq"])
            rec["maxfilter"] = sss_info(info)
        rec["mri_head_t"] = np.asarray(fwd["mri_head_t"]["trans"]).tolist()
        rec["valid"] = bool(rec["kernel_finite"] and rec["fwd_inv_vertices_equal"]
                            and all(files[k].exists() for k in required))
        if not rec["valid"]:
            rec["reason"] = "kernel/vertex/isotropic check failed"
    except Exception as e:  # pragma: no cover
        rec["valid"] = False
        rec["reason"] = f"load error: {e!r}"
    return rec


def main():
    stage1 = json.loads((R / "revision_20261104_v2_experiments/results/stage1_cohort_operators_manifest.json").read_text())
    stage1_by = stage1 if isinstance(stage1, dict) else {}
    subjects = CFG["subjects_candidate"]
    inv_out = {"generated_utc": T0, "subjects": {}}
    for sub in subjects:
        log(f"inventory {sub}")
        s = {}
        hm = HMS / sub
        bem_p, src_p, trans_p = hm / f"{sub}-3layer-bem.fif", hm / f"{sub}-ico4-src.fif", hm / f"{sub}-trans.fif"
        s["head_model_files"] = {"bem": str(bem_p.resolve()) if bem_p.exists() else None,
                                 "src": str(src_p.resolve()) if src_p.exists() else None,
                                 "trans": str(trans_p.resolve()) if trans_p.exists() else None}
        st = stage1_by.get(sub, {}) if isinstance(stage1_by.get(sub, {}), dict) else {}
        s["v2_bem_valid"] = st.get("bem_valid")
        s["v2_bem_note"] = st.get("bem_status_note")
        if bem_p.exists():
            try:
                b = mne.read_bem_solution(bem_p)
                s["bem"] = {"type": "solution", "n_layers": len(b["surfs"]),
                            "sigma": [float(x["sigma"]) for x in b["surfs"]], "ntri": [int(x["ntri"]) for x in b["surfs"]]}
            except Exception as e:
                s["bem"] = {"type": "unreadable_as_solution", "err": repr(e)[:200]}
        sd = SUBJECTS_DIR / sub
        surf_ok = {f: (sd / "surf" / f).exists() for f in ["lh.white", "rh.white", "lh.sphere", "rh.sphere", "lh.sphere.reg", "rh.sphere.reg"]}
        s["freesurfer"] = {"dir": str(sd), "surfaces": surf_ok, "aparc": (sd / "label/lh.aparc.annot").exists() and (sd / "label/rh.aparc.annot").exists()}
        if src_p.exists() and surf_ok["lh.white"]:
            src = mne.read_source_spaces(src_p)
            dev = []
            for h, hn in enumerate(["lh", "rh"]):
                rr_w, _ = mne.read_surface(sd / "surf" / f"{hn}.white")
                v = src[h]["vertno"]
                dev.append(float(np.max(np.linalg.norm(src[h]["rr"][v] * 1000 - rr_w[v], axis=1))))
            s["src_vs_white_max_mm"] = dev
            s["src_coord_frame"] = int(src[0]["coord_frame"])
        s["meg"] = check_modality(sub, "meg")
        s["eeg"] = check_modality(sub, "eeg")
        if trans_p.exists():
            t_hm = mne.read_trans(trans_p)
            t_hm_mh = np.linalg.inv(t_hm["trans"]) if t_hm["from"] == 4 else t_hm["trans"]
            for mod in ("meg", "eeg"):
                if s[mod].get("mri_head_t") is not None:
                    tr, rot = trans_diff(np.asarray(s[mod]["mri_head_t"]), t_hm_mh)
                    s[mod]["trans_vs_head_models_trans"] = {"translation_mm": tr, "rotation_deg": rot}
        # dense generation forward feasibility
        s["dense_forward_feasible"] = bool(s.get("bem", {}).get("type") == "solution" and surf_ok["lh.white"] and surf_ok["lh.sphere"]
                                           and (s["meg"].get("valid") or s["eeg"].get("valid")))
        # empty room
        er = sorted((R / "data" / f"sub-{sub}" / "meg").glob("*emptyroom*_meg.fif")) if (R / "data" / f"sub-{sub}" / "meg").exists() else []
        if er:
            try:
                info_er = mne.io.read_info(er[0])
                raw_er = mne.io.read_raw_fif(er[0], preload=False)
                s["empty_room"] = {"path": str(er[0]), "sfreq": float(info_er["sfreq"]), "duration_s": float(raw_er.times[-1]),
                                   "maxfilter": sss_info(info_er), "n_meg": len(mne.pick_types(info_er, meg=True))}
            except Exception as e:
                s["empty_room"] = {"path": str(er[0]), "err": repr(e)[:200]}
        else:
            s["empty_room"] = None
        # empirical covariance source (for Q2)
        emp = {}
        bnd = R / f"derivatives/EEG_noise_only_stageA_v2_remaining16"
        cand = sorted(bnd.glob(f"{sub}_run*/noise_diagnostic_arrays.npz"))
        if s["eeg"].get("valid") and cand:
            emp["eeg"] = {"source": "training_covariance_V2 in " + str(cand[0]), "status": "saved_by_upstream_noise_pipeline"}
        meg_qa = sorted((R / f"derivatives/{sub}/modality_meg_source_v1").glob("operators*/run*_meg_operators_v1/MEG_noise_qa.json"))
        if s["meg"].get("valid"):
            emp["meg"] = {"source": [str(p) for p in meg_qa] if meg_qa else "derivatives/E1/... run2 noise intervals",
                          "status": "re-estimable from the 200 Hz preprocessed cache + recorded noise intervals (build_empirical_cov.py verifies by reproducing the saved shrunk cov)"}
        s["empirical_cov_source"] = emp
        inv_out["subjects"][sub] = s
    meg_ok = [k for k, v in inv_out["subjects"].items() if v["meg"].get("valid")]
    eeg_ok = [k for k, v in inv_out["subjects"].items() if v["eeg"].get("valid")]
    inv_out["virtual_groups"] = {"meg": meg_ok, "eeg": eeg_ok, "N_meg": len(meg_ok), "N_eeg": len(eeg_ok)}
    inv_out["source_space_summary"] = "individual ico4 surface source spaces (2 x 2562 minus mindist-excluded), loose=0.2 inverse, pick_ori=normal, depth=0.8"
    inv_out["covariance_variants"] = {"shrunk": "existing measured (MNE 'shrunk', rank = data rank)", "isotropic": "existing v2 (v2_01 make_isotropic_covariance / EEG support-trace isotropic)",
                                      "empirical": "see empirical_cov_source per subject; built by build_empirical_cov.py if reproducible"}
    inv_out["meg_data_note"] = ("MEG recordings were MaxFiltered (proc_history sss_nfree, see maxfilter): the measured MEG noise covariances have rank ~70-74, "
                                "not 305; simulated data are confined to the measured-noise subspace via the shrunk whitener.")
    inv_out["eeg_noise_source_decision"] = {
        "resting_or_inter_run_segments": "No resting-state runs. Quiet non-playback background segments inside the task runs exist and were already used to estimate the measured EEG covariance (EEG_noise_only_stageA_v2 / g3 operators).",
        "decision": "Sensor noise = Gaussian draws from the subject's measured (shrunk) noise covariance, for MEG and EEG alike (spec 3.2 primary). This is the declared fallback for EEG: no independent EEG noise recordings are used as time series.",
        "meg_empty_room_variant": "optional, not run (spec: optional)"}
    inv_out["provenance"] = provenance(__file__, start=T0)
    write_json(RESULTS / "B0_inventory.json", inv_out)
    log(f"MEG N={len(meg_ok)} {meg_ok}; EEG N={len(eeg_ok)} {eeg_ok}")


if __name__ == "__main__":
    main()
