"""QC figure of the pilot calibration (spec 3.2): detection rate vs Q with the fitted logistic curves, the frozen
levels and the descriptive verification points. Output: sim/figures_qc/pilot_calibration.png"""
import sys
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from simlib.common import RESULTS, FIGQC

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

p = json.loads((RESULTS / "pilot_calibration.json").read_text())
lv = json.loads((RESULTS / "snr_levels.json").read_text())
vf = RESULTS / "pilot_verification.json"
ver = json.loads(vf.read_text()) if vf.exists() else None
q = np.array([r["Q_nAm"] for r in p["sweep"]])
fig, axs = plt.subplots(1, 2, figsize=(10, 3.6))
ax = axs[0]
qq = np.exp(np.linspace(np.log(q.min()), np.log(q.max()), 300))
curves = {}
for m, col in (("U1", "C0"), ("M2", "C1")):
    a, b = p["logistic_fits"][m]["a"], p["logistic_fits"][m]["b_per_logQ"]
    curves[m] = 1 / (1 + np.exp(-(a + b * np.log(qq))))
    ax.plot(qq, curves[m], col, lw=1, label=f"{m} fit")
    ax.plot(q, [r[f"rate_{m}"] for r in p["sweep"]], "o", color=col, ms=3, label=f"{m} pilot (R={p['sweep'][0]['n']})")
ax.plot(qq, (curves["U1"] + curves["M2"]) / 2, "k", lw=1.5, label="mean curve")
for lev, Q in lv["Q_nAm"].items():
    ax.axvline(Q, color="grey", ls=":", lw=0.8)
    ax.text(Q, 1.02, lev, fontsize=7, ha="center")
if ver:
    for lev, v in ver["levels"].items():
        ax.plot(v["Q_nAm"], v["rate_mean"], "ks", ms=5, mfc="none", label="verification mean (R=24)" if lev == "E1" else None)
ax.set_xscale("log"); ax.set_xlabel("Q (nAm, total patch source RMS)"); ax.set_ylabel("group detection rate")
ax.set_title("MEG, MNE, mixed, HG-15: pilot calibration", fontsize=8); ax.legend(fontsize=6)
ax = axs[1]
ax.plot(q, [r["snr_db_median"] for r in p["sweep"]], "o-", ms=3)
for lev, Q in lv["Q_nAm"].items():
    ax.axvline(Q, color="grey", ls=":", lw=0.8)
ax.axhline(lv["S2_snr_db"]["meg"], color="r", lw=0.8, label=f"S2 target MEG {lv['S2_snr_db']['meg']:.1f} dB")
ax.set_xscale("log"); ax.set_xlabel("Q (nAm)"); ax.set_ylabel("median single-trial whitened SNR (dB)")
ax.legend(fontsize=7); ax.set_title("achieved SNR (MEG)", fontsize=8)
fig.savefig(FIGQC / "pilot_calibration.png", dpi=150, bbox_inches="tight")
print("written", FIGQC / "pilot_calibration.png")
