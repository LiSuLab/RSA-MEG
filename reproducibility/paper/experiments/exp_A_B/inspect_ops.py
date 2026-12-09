"""Read-only inspection of the MEG/EEG operators, forwards and v3 caches for the 4 dual-modality heads."""
import os, sys, json
for v in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","VECLIB_MAXIMUM_THREADS"): os.environ[v]="2"
import numpy as np, mne
from mne.minimum_norm import read_inverse_operator
mne.set_log_level("ERROR")
R=__import__("os").environ["RSA_MEEG_ROOT"]
OPS=f"{R}/revision_20261104_v2_experiments/operators"
CACHE=f"{R}/revision_20261204_v3/sim/cache"
out={}
for sub in ["E1","E9","E10","E18"]:
    o={}
    invs={}; fwds={}
    for mod in ("meg","eeg"):
        inv=read_inverse_operator(f"{OPS}/{sub}/{sub}_{mod}_shrunk-inv.fif")
        fwd=mne.read_forward_solution(f"{OPS}/{sub}/{sub}_{mod}-fwd.fif")
        invs[mod]=inv; fwds[mod]=fwd
        nc=inv["noise_cov"]
        d={"nchan":inv["nchan"],"nsource":inv["nsource"],"source_ori":int(inv["source_ori"]),"coord_frame":int(inv["coord_frame"]),
           "methods":int(inv["methods"]),"n_eig_pos":int((nc["eig"]>0).sum()) if nc.get("eig") is not None else None,
           "cov_names_n":len(nc["names"]),"projs":[p["desc"] for p in inv["projs"]],
           "noise_cov_projs":[p["desc"] for p in nc["projs"]],
           "source_cov_minmax":[float(inv["source_cov"]["data"].min()),float(inv["source_cov"]["data"].max())],
           "orient_prior_unique":np.unique(np.round(inv["orient_prior"]["data"],6)).tolist() if inv.get("orient_prior") is not None else None,
           "depth_prior_present": inv.get("depth_prior") is not None,
           "sing_n":int(len(inv["sing"])),"sing_max":float(inv["sing"].max()),
           "fwd_nchan":int(fwd["nchan"]),"fwd_nsource":int(fwd["nsource"]),"fwd_surf_ori":bool(fwd["surf_ori"]),
           "fwd_source_ori":int(fwd["source_ori"]),"fwd_coord_frame":int(fwd["coord_frame"]),
           "fwd_bem":str(fwd["info"].get("description")),"fwd_mri_head_t":np.asarray(fwd["mri_head_t"]["trans"]).tolist(),
           "inv_mri_head_t":np.asarray(inv["mri_head_t"]["trans"]).tolist(),
           "vertno_lh_n":len(inv["src"][0]["vertno"]),"vertno_rh_n":len(inv["src"][1]["vertno"])}
        if inv.get("depth_prior") is not None:
            dp=inv["depth_prior"]["data"]; d["depth_prior_minmax"]=[float(dp.min()),float(dp.max())]
        d["chs_kinds"]=sorted(set(mne.channel_type(inv["info"],i) for i in range(len(inv["info"]["ch_names"]))))
        o[mod]=d
    # cross-modality consistency
    o["inv_vertno_equal"]=all(np.array_equal(a["vertno"],b["vertno"]) for a,b in zip(invs["meg"]["src"],invs["eeg"]["src"]))
    o["fwd_vertno_equal"]=all(np.array_equal(a["vertno"],b["vertno"]) for a,b in zip(fwds["meg"]["src"],fwds["eeg"]["src"]))
    o["fwd_inv_vertno_equal_meg"]=all(np.array_equal(a["vertno"],b["vertno"]) for a,b in zip(fwds["meg"]["src"],invs["meg"]["src"]))
    o["fwd_inv_vertno_equal_eeg"]=all(np.array_equal(a["vertno"],b["vertno"]) for a,b in zip(fwds["eeg"]["src"],invs["eeg"]["src"]))
    o["mri_head_t_equal_fwd"]=bool(np.allclose(fwds["meg"]["mri_head_t"]["trans"],fwds["eeg"]["mri_head_t"]["trans"]))
    o["mri_head_t_maxdiff_fwd"]=float(np.abs(np.asarray(fwds["meg"]["mri_head_t"]["trans"])-np.asarray(fwds["eeg"]["mri_head_t"]["trans"])).max())
    o["src_rr_maxdiff_mm"]=float(max(np.abs(a["rr"][a["vertno"]]-b["rr"][b["vertno"]]).max() for a,b in zip(fwds["meg"]["src"],fwds["eeg"]["src"]))*1000)
    o["src_nn_maxdiff"]=float(max(np.abs(a["nn"][a["vertno"]]-b["nn"][b["vertno"]]).max() for a,b in zip(fwds["meg"]["src"],fwds["eeg"]["src"])))
    o["src_patchinfo_meg"]=invs["meg"]["src"][0].get("patch_inds") is not None
    o["src_patchinfo_eeg"]=invs["eeg"]["src"][0].get("patch_inds") is not None
    # v3 caches
    cm=np.load(f"{CACHE}/hm_{sub}_meg.npz"); ce=np.load(f"{CACHE}/hm_{sub}_eeg.npz")
    same={}
    for k in cm.files:
        if k in ce.files and not k.startswith(("Kt_","psf","Bp","BGt","ch_names","rank","bg_norm2")):
            same[k]=bool(np.array_equal(cm[k],ce[k]))
    o["cache_equal_keys"]={k:v for k,v in same.items() if not v} or "all_equal"
    o["cache_n_equal_checked"]=len(same)
    o["cache_rank"]={"meg":int(cm["rank"][0]),"eeg":int(ce["rank"][0])}
    o["BGt_shapes"]={"meg":list(cm["BGt"].shape),"eeg":list(ce["BGt"].shape)}
    o["eeg_ch_names"]=ce["ch_names"].tolist()
    o["meg_n_ch"]=len(cm["ch_names"])
    out[sub]=o
print(json.dumps(out,indent=1,default=str))
