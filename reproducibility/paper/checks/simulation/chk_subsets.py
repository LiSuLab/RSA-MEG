"""CHK-SIM: EEG 32/16 subsets used by the sim == DV-C16 frozen story-data lists; subset whiteners are exact (own check)."""
import json, sys, hashlib
import numpy as np
V = (__import__("os").environ["RSA_MEEG_ROOT"] + "/revision_20261204_v3")
f = V + "/real/q2mod/results/c16/eeg_fps_channels.json"
md5 = hashlib.md5(open(f, "rb").read()).hexdigest()
st = json.load(open(f))
g = np.load(V + "/sim/q2mod/cache/q2_group.npz")
names = g["eeg_ch_names"].tolist()
out = {"story_file_md5": md5, "story_keys": list(st.keys())}
for n, tag in ((32, "EEG32"), (16, "EEG16")):
    sel = g[f"subset_{tag}_idx"]
    sim_names = sorted(names[i] for i in sel)
    story = sorted(st["subsets"][str(n)]["names"])
    out[tag] = {"equal_to_story": sim_names == story, "n": len(sim_names), "prefix_of_sequence": sorted(st["sequence_names"][:n]) == story}
    for s in ("E1", "E9", "E10", "E18"):
        ce = np.load(V + f"/sim/cache/hm_{s}_eeg.npz")
        assert ce["ch_names"].tolist() == names
        Bp = np.load(V + f"/sim/q2mod/cache/q2_head_{s}.npz")["Bp_EEG"]
        T, H = g[f"subset_{tag}_{s}_T"], g[f"subset_{tag}_{s}_H"]
        C = (Bp @ Bp.T)[np.ix_(sel, sel)]
        I = T @ C @ T.T
        ones = np.ones(len(sel))
        out[tag][s] = {"whiten_identity_err": float(np.abs(I - np.eye(I.shape[0])).max()), "rank": int(T.shape[0]),
                       "T_kills_constant": float(np.abs(T @ ones).max()), "H_is_avg_ref": bool(np.allclose(H, np.eye(len(sel)) - 1 / len(sel)))}
print(json.dumps(out, indent=1))
json.dump(out, open(sys.argv[1], "w"), indent=1)
