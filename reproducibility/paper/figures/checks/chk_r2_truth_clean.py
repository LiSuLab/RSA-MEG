#!/usr/bin/env python3
"""CHK-FIG round 2: the display-only truth clean-up (MINOR-4) recomputed independently on the ico4 mesh
(chk_r2_cortex_lines.clean: single-vertex holes filled, pieces <= 3 vertices dropped) from my own truth
(chk_fig2e_ratios.npz), compared with (a) the counts in out/fig2e_proto_<mod>.json -> truth_display and (b) the
indicator MATLAB actually contoured (work/fig2e_rendered_<mod>.mat -> tdisp, HDF5).
Writes $V/figures/chk_fig/out_r2/chk_r2_truth_clean.json"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import h5py  # noqa: E402
import numpy as np  # noqa: E402
from scipy.sparse import coo_matrix  # noqa: E402
from scipy.sparse.csgraph import connected_components  # noqa: E402

import chk_cortex as cc  # noqa: E402
import chk_cortex_interp as ci  # noqa: E402
from chk_r2_cortex_lines import clean  # noqa: E402

M = cc.V / "figures/matlab_v4"


def pieces(t, tris):
    n = t.size
    A = coo_matrix((np.ones(3 * len(tris)), (tris[:, [0, 1, 2]].ravel(), tris[:, [1, 2, 0]].ravel())), shape=(n, n)).tocsr()
    A = ((A + A.T) > 0).astype(int)
    idx = np.flatnonzero(t)
    if not idx.size:
        return []
    _, lab = connected_components(A[idx][:, idx], directed=False)
    return sorted(np.bincount(lab).tolist(), reverse=True)


def main():
    import mne
    src = mne.read_source_spaces(ci.SRC, verbose=False)
    tris = {"lh": np.asarray(src[0]["use_tris"]), "rh": np.asarray(src[1]["use_tris"])}
    Z = np.load(cc.OUT / "chk_fig2e_ratios.npz")
    res = {}
    for mod in ("meg", "eeg"):
        J = json.loads((M / f"out/fig2e_proto_{mod}.json").read_text())
        with h5py.File(M / f"work/fig2e_rendered_{mod}.mat", "r") as f:
            td = np.asarray(f["tdisp"]).astype(bool)
        if td.shape[0] != 4:
            td = td.T
        for i, c in enumerate(cc.CELLS):
            tr = Z[f"{mod}__{c.replace('|', '__')}__truth"] > 0.5
            key = c.replace("|", "_")
            for k, h in enumerate(("lh", "rh")):
                t = tr[k * 2562:(k + 1) * 2562]
                mine = clean(t, tris[h])
                jd = J["truth_display"][key][h]
                o = {"n_truth": int(t.sum()), "mine_n_displayed": int(mine.sum()), "json_n_displayed": jd["n_truth_displayed"],
                     "mine_pieces_before": pieces(t, tris[h]), "json_pieces_before": jd["piece_sizes_before"],
                     "mine_pieces_kept": pieces(mine, tris[h]), "json_pieces_kept": jd["piece_sizes_kept"],
                     "matlab_tdisp_equals_mine": bool(np.array_equal(td[i, k * 2562:(k + 1) * 2562], mine)),
                     "n_filled_mine": int((mine & ~t).sum()), "n_dropped_mine": int((t & ~mine).sum())}
                o["counts_match"] = bool(o["mine_n_displayed"] == o["json_n_displayed"]
                                         and o["mine_pieces_kept"] == list(np.atleast_1d(o["json_pieces_kept"]))
                                         and o["mine_pieces_before"] == list(np.atleast_1d(o["json_pieces_before"])))
                res[f"{mod}|{c}|{h}"] = o
    res["_all_tdisp_equal"] = all(v["matlab_tdisp_equals_mine"] for k, v in res.items() if not k.startswith("_"))
    res["_all_counts_match"] = all(v["counts_match"] for k, v in res.items() if not k.startswith("_"))
    (cc.V / "figures/chk_fig/out_r2").mkdir(exist_ok=True)
    (cc.V / "figures/chk_fig/out_r2/chk_r2_truth_clean.json").write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps(res, indent=1, default=str))


if __name__ == "__main__":
    main()
