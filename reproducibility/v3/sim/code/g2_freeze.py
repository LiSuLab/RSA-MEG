"""FIX-A6: freeze the G2 configuration. Writes sim/results/G2_FREEZE.json with the md5 of sim_config.json, of every
code file the G2 simulation uses and of the frozen inputs (levels, models, compute plan, caches). run_sim.py refuses to
start null / grid / two-source runs if any of these differ; G3 checks meta|provenance.config_md5 of every npz against it.
Refuses to overwrite an existing freeze unless --refreeze is given (each refreeze is recorded in history)."""
import sys
import json
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from simlib.common import CFG, CACHE, RESULTS, CONFIG_PATH, utcnow, write_json, md5_file, log

CODE = Path(__file__).resolve().parent
# Checked by run_sim.py before every G2 simulation step: everything that generates or stores G2 data.
CODE_FILES = ["run_sim.py", "simlib/common.py", "simlib/generator.py", "simlib/methods.py", "simlib/stats.py",
              "simlib/geometry.py", "simlib/api.py", "run_job.sh", "g2_run_all.sh"]
# Recorded only (not checked): evaluation code that Group B (REVIEW_SIM_G1 section 7) changes while G2 runs; S-SIM
# re-checks it before g2_evaluate.sh. New Group B statistics go into new modules, never into the frozen simlib files.
EVAL_FILES = ["evaluate.py", "hq1_verdict.py", "q2_pareto.py", "g2_evaluate.sh"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--refreeze", action="store_true")
    ap.add_argument("--reason", default="")
    a = ap.parse_args()
    p = RESULTS / "G2_FREEZE.json"
    hist = []
    if p.exists():
        if not a.refreeze:
            raise SystemExit("G2_FREEZE.json exists; use --refreeze --reason '...'")
        old = json.loads(p.read_text())
        hist = old.get("history", []) + [{k: old[k] for k in ("frozen_utc", "config_md5", "reason")}]
    groups = json.loads((RESULTS / "B0_inventory.json").read_text())["virtual_groups"]
    inputs = [RESULTS / n for n in ("snr_levels.json", "models.json", "compute_plan.json", "B0_inventory.json")]
    inputs += [CACHE / "group.npz", CACHE / "fsbase.npz"]
    inputs += [CACHE / f"hm_{s}_{m}.npz" for m in ("meg", "eeg") for s in groups[m]]
    out = {"frozen_utc": utcnow(), "reason": a.reason or "G1 round 2 (A1-A6, DV-B8..B11)",
           "config_md5": md5_file(CONFIG_PATH), "code_md5": {f: md5_file(CODE / f) for f in CODE_FILES},
           "eval_code_md5_at_freeze_not_checked": {f: md5_file(CODE / f) for f in EVAL_FILES},
           "inputs_md5": {str(x): md5_file(x) for x in inputs}, "history": hist}
    write_json(p, out)
    log(f"G2 freeze: config md5 {out['config_md5']}")


if __name__ == "__main__":
    main()
