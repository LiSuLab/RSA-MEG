"""DV-B8: solve the misspecification weight on the realised seeded draw (RDMs only) and freeze the design models.

  freeze_models.py --solve   prints w_true / w_indep solved by brentq (to be written into sim_config.json)
  freeze_models.py           verifies sim_config.json against the solve and writes sim/results/models.json
"""
import sys
import json
import hashlib
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from simlib.common import CFG, RESULTS, utcnow, write_json, provenance, log
from simlib import generator as gen

import numpy as np
from scipy.optimize import brentq

A = CFG["arms"]["misspec"]


def solve():
    f, _ = gen.features()
    g, _ = gen.misspec_independent_draw()
    fun = lambda w: gen.rdm_spearman(gen.misspec_combine(f, g, w, np.sqrt(1 - w * w)), f) - A["target_rho"]
    lo, hi = A["solve_bracket"]
    w = brentq(fun, lo, hi, xtol=1e-12)
    return float(w), float(np.sqrt(1 - w * w)), float(fun(w) + A["target_rho"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--solve", action="store_true")
    a = ap.parse_args()
    t0 = utcnow()
    w, wi, rho = solve()
    if a.solve:
        print(json.dumps({"w_true": w, "w_indep": wi, "rho": rho}))
        return
    if abs(w - A["w_true"]) > 1e-9 or abs(wi - A["w_indep"]) > 1e-9:
        raise SystemExit(f"config weights {A['w_true']}, {A['w_indep']} differ from the solve {w}, {wi}")
    f, fseed = gen.features()
    fm, mseed = gen.misspec_features(f)
    rdm, rdm_m = gen.model_rdm(f), gen.model_rdm(fm)
    _, hseed, folds = gen.cv_prediction_matrix(f, CFG["methods"]["U2_n_folds"])
    out = {"features_seed": fseed, "misspec_seed": mseed, "u2_folds_seed": hseed, "u2_folds": folds,
           "features_md5": hashlib.md5(np.ascontiguousarray(f).tobytes()).hexdigest(),
           "true_rdm_md5": hashlib.md5(np.ascontiguousarray(rdm).tobytes()).hexdigest(),
           "misspec_rdm_md5": hashlib.md5(np.ascontiguousarray(rdm_m).tobytes()).hexdigest(),
           "misspec_form": A["form"], "w_true": A["w_true"], "w_indep": A["w_indep"],
           "misspec_rdm_spearman_rho_achieved": gen.rdm_spearman(fm, f), "target_rho": A["target_rho"],
           "rho_with_spec_example_weights": gen.rdm_spearman(gen.misspec_combine(f, gen.misspec_independent_draw()[0], *A["spec_example_weights"]), f),
           "deviation": "DV-B8"}
    out["provenance"] = provenance(__file__, start=t0)
    write_json(RESULTS / "models.json", out)
    log(json.dumps({k: out[k] for k in ("w_true", "w_indep", "misspec_rdm_spearman_rho_achieved")}))


if __name__ == "__main__":
    main()
