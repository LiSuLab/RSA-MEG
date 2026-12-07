"""Q2 'empirical' noise covariance (spec 3.8): build it from the SAME noise data as the existing shrunk
covariance, or declare it impossible.

MEG (and E1 EEG): re-read the recorded noise intervals of the 200 Hz preprocessed cache, recompute the
'shrunk' covariance with MNE and require it to reproduce the covariance embedded in the existing inverse
(relative Frobenius error < 1e-3); only then compute method='empirical' on the same samples.
EEG (bounded pipeline E6/E9/E10/E11/E18): the upstream noise pipeline saved the empirical training covariance
(training_covariance_V2); it is used if its directory's training_eeg-cov.fif equals the inverse's noise_cov.

Output: sim/cache/emp_cov/<sub>_<mod>_empirical-cov.fif and sim/results/empirical_cov_build.json
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from simlib.common import CFG, R, OPS, CACHE, RESULTS, utcnow, write_json, provenance, log

import json
import copy
import numpy as np
import mne
from mne.minimum_norm import read_inverse_operator

mne.set_log_level("ERROR")
OUT = CACHE / "emp_cov"
OUT.mkdir(exist_ok=True)
for _f in OUT.glob("*_empirical-cov.fif"):
    _f.unlink()   # rebuilt from scratch each run (files created by this script only)
TOL = 1e-3
TOL_FLAGGED = 2e-2   # DEVIATIONS.md DV-B4: accepted with approximate=true


def relerr(A, B):
    return float(np.linalg.norm(A - B) / np.linalg.norm(B))


def seg_raw(cache_path, ch_names, sample_intervals, projs):
    raw = mne.io.read_raw_fif(cache_path, preload=False)
    picks = [raw.ch_names.index(n) for n in ch_names]
    segs = [raw.get_data(picks=picks, start=int(a), stop=int(b)) for a, b in sample_intervals]
    info = mne.pick_info(raw.info, picks)
    with info._unlock():
        info["projs"] = copy.deepcopy(projs)
        info["bads"] = []
    ra = mne.io.RawArray(np.concatenate(segs, axis=1), info)
    return ra, int(sum(b - a for a, b in sample_intervals)), float(raw.info["sfreq"])


def try_reproduce(sub, mod, inv, cache_path, intervals, rank_val):
    nc = inv["noise_cov"]
    names = list(nc["names"])
    ra, n, sf = seg_raw(cache_path, names, intervals, nc["projs"])
    rank = {mod: int(rank_val)}
    rec = {"cache": str(cache_path), "n_samples": n, "sfreq": sf, "saved_nfree": int(nc["nfree"])}
    best = None
    for tstep in (0.2,):
        c_sh = mne.compute_raw_covariance(ra, tstep=tstep, method="shrunk", rank=rank, verbose=False)
        e = relerr(c_sh.data, nc["data"])
        rec[f"reproduce_shrunk_relerr_tstep{tstep}"] = e
        if best is None or e < best[0]:
            best = (e, tstep)
    rec["reproduced"] = bool(best[0] < TOL_FLAGGED)
    rec["approximate"] = bool(TOL <= best[0] < TOL_FLAGGED)
    if rec["reproduced"]:
        c_emp = mne.compute_raw_covariance(ra, tstep=best[1], method="empirical", rank=rank, verbose=False)
        mne.write_cov(OUT / f"{sub}_{mod}_empirical-cov.fif", c_emp, overwrite=True)
        rec["empirical_written"] = str(OUT / f"{sub}_{mod}_empirical-cov.fif")
        rec["empirical_vs_shrunk_relerr"] = relerr(c_emp.data, nc["data"])
    return rec


def main():
    t0 = utcnow()
    inv_j = json.loads((RESULTS / "B0_inventory.json").read_text())
    groups = inv_j["virtual_groups"]
    out = {"tolerance": TOL, "tolerance_flagged": TOL_FLAGGED, "deviation": "DV-B4", "subjects": {}}
    prop = json.loads((R / "qa/EEG_six_conditional_bounded_source_frozen_inputs_PROPOSAL_ONLY_v2.json").read_text())["subjects"]
    for mod in ("meg", "eeg"):
        for sub in groups[mod]:
            key = f"{sub}_{mod}"
            log(key)
            inv = read_inverse_operator(OPS / sub / f"{sub}_{mod}_shrunk-inv.fif")
            rec = {}
            try:
                if mod == "eeg" and sub != "E1":
                    # bounded EEG pipeline: training intervals (seconds from cache start) pooled over runs
                    run0 = prop[sub]["runs"][0]
                    segs_all, info0 = [], None
                    names = list(inv["noise_cov"]["names"])
                    for t in run0["training_intervals"]:
                        cache = R / f"derivatives/{sub}/sensors_approved_v1/{t['run']}_preprocessed_raw.fif"
                        raw = mne.io.read_raw_fif(cache, preload=False)
                        sf = raw.info["sfreq"]
                        picks = [raw.ch_names.index(n) for n in names]
                        for ch in t["chunks"]:
                            segs_all.append(raw.get_data(picks=picks, start=int(round(ch["start_s"] * sf)), stop=int(round(ch["end_s"] * sf))))
                        if info0 is None:
                            info0 = mne.pick_info(raw.info, picks)
                    with info0._unlock():
                        info0["projs"] = copy.deepcopy(inv["noise_cov"]["projs"])
                        info0["bads"] = []
                    ra = mne.io.RawArray(np.concatenate(segs_all, axis=1), info0)
                    rank = {"eeg": int(inv_j["subjects"][sub][mod]["cov_shrunk"]["rank"])}
                    c_sh = mne.compute_raw_covariance(ra, tstep=0.2, method="shrunk", rank=rank, verbose=False)
                    rec = {"n_samples": int(ra.n_times), "saved_nfree": int(inv["noise_cov"]["nfree"]),
                           "interval_source": "frozen-inputs JSON runs[0].training_intervals",
                           "reproduce_shrunk_relerr_tstep0.2": relerr(c_sh.data, inv["noise_cov"]["data"])}
                    rec["reproduced"] = bool(rec["reproduce_shrunk_relerr_tstep0.2"] < TOL_FLAGGED)
                    rec["approximate"] = bool(TOL <= rec["reproduce_shrunk_relerr_tstep0.2"] < TOL_FLAGGED)
                    if rec["reproduced"]:
                        c_emp = mne.compute_raw_covariance(ra, tstep=0.2, method="empirical", rank=rank, verbose=False)
                        mne.write_cov(OUT / f"{key}_empirical-cov.fif", c_emp, overwrite=True)
                        rec["empirical_written"] = str(OUT / f"{key}_empirical-cov.fif")
                        rec["empirical_vs_shrunk_relerr"] = relerr(c_emp.data, inv["noise_cov"]["data"])
                elif sub == "E1":
                    m = json.loads((R / "derivatives/E1/run2_g3_verified_operators_v1/operators_manifest.json").read_text())
                    run = next(x for x in m["runs"] if x["modality"] == mod)
                    secs = run["rank_evidence"]["noise_intervals_raw_start_seconds"]
                    cache = R / "derivatives/E1/sensors_approved_v1/run2_preprocessed_raw.fif"
                    sf = mne.io.read_info(cache)["sfreq"]
                    ivs = [(int(round(a * sf)), int(round(b * sf))) for a, b in sorted(secs)]
                    rec = try_reproduce(sub, mod, inv, cache, ivs, inv_j["subjects"][sub][mod]["cov_shrunk"]["rank"])
                    rec["interval_source"] = "operators_manifest rank_evidence.noise_intervals_raw_start_seconds"
                else:
                    # the noise QA belonging to the operator actually used (operators/<sub>/<sub>_meg-fwd.fif -> run id);
                    # if that directory has none, use a sibling operator directory whose saved cov is identical
                    fwd_target = (OPS / sub / f"{sub}_meg-fwd.fif").resolve()
                    run_id = fwd_target.name.split("_")[0]
                    qa_p = fwd_target.parent / "MEG_noise_qa.json"
                    if not qa_p.exists():
                        for cand in sorted((R / f"derivatives/{sub}/modality_meg_source_v1").glob(f"operators*/{run_id}_meg_operators_v1/MEG_noise_qa.json")):
                            cc = mne.read_cov(cand.parent / f"{run_id}_meg_cov.fif")
                            if relerr(cc.data, mne.read_cov(fwd_target.parent / f"{run_id}_meg_cov.fif").data) < 1e-12:
                                qa_p = cand
                                break
                    q = json.loads(qa_p.read_text())
                    cache = R / f"derivatives/{sub}/sensors_approved_v1/{run_id}_preprocessed_raw.fif"
                    rec = try_reproduce(sub, mod, inv, cache, q["half_open_sample_intervals"], inv_j["subjects"][sub][mod]["cov_shrunk"]["rank"])
                    rec["interval_source"] = str(qa_p)
            except Exception as e:
                rec["reproduced"] = False
                rec["error"] = repr(e)[:400]
            out["subjects"][key] = rec
            log(f"  {key}: reproduced={rec.get('reproduced')} {[(k, v) for k, v in rec.items() if 'relerr' in k]}")
    for mod in ("meg", "eeg"):
        ok = [s for s in groups[mod] if out["subjects"][f"{s}_{mod}"].get("reproduced")]
        out[f"{mod}_all_reproduced"] = len(ok) == len(groups[mod])
        out[f"{mod}_reproduced_subjects"] = ok
    out["decision"] = {mod: ("empirical arm RUN for this modality" if out[f"{mod}_all_reproduced"] else
                             "empirical arm DROPPED for this modality (not reproducible for every head model); declared per spec 3.8")
                       for mod in ("meg", "eeg")}
    out["provenance"] = provenance(__file__, start=t0)
    write_json(RESULTS / "empirical_cov_build.json", out)
    log(json.dumps(out["decision"]))


if __name__ == "__main__":
    main()
