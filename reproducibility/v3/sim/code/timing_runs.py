"""G1 timing: run representative virtual-group realisations and record per-stage timers.

Phase A (one worker, sequential): the heaviest and lightest task types per modality.
Phase B (n parallel workers): the same plain MEG task replicated, to measure per-task time under contention.
Outputs: sim/pilot/timing/<name>.npz and sim/results/timing_measured.json.
"""
import sys
import json
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from simlib.common import CFG, PILOT, RESULTS, utcnow, write_json, provenance, log, choose_workers, loadavg, free_mem_pct
import numpy as np
import run_sim

TD = PILOT / "timing"
Q_TIMING = CFG["amplitude"]["pilot_Q_grid_nAm"][len(CFG["amplitude"]["pilot_Q_grid_nAm"]) // 2]   # mid-grid; timing only


def task(name, **kw):
    t = {"r": 0, "cell_key": f"timing_{name}", "out": str(TD / f"{name}.npz")}
    t.update(kw)
    return t


def tasks_phase_a():
    out = []
    for mod in ("meg", "eeg"):
        sig = dict(kind="signal", modality=mod, code="mixed", site="HG", radius=15.0, Q=Q_TIMING)
        out.append(task(f"{mod}_signal_plain", kernels=["MNE", "dSPM"], signflip=True, **sig))
        out.append(task(f"{mod}_signal_q2_misspec", kernels=["MNE", "dSPM"], signflip=True, q2=True, misspec=True, **sig))
        out.append(task(f"{mod}_signal_mne_only", kernels=["MNE"], signflip=True, **sig))
        out.append(task(f"{mod}_signal_rep2", kernels=["MNE", "dSPM"], signflip=True, rep2=True, **sig))
        out.append(task(f"{mod}_null_full", kind="null", modality=mod, kernels=["MNE", "dSPM"], signflip=True, q2=True, misspec=True))
        out.append(task(f"{mod}_null_plain", kind="null", modality=mod, kernels=["MNE", "dSPM"], signflip=True))
        out.append(task(f"{mod}_two_source", kind="two_source", modality=mod, kernels=["MNE"], signflip=True,
                        Qstrong=Q_TIMING))
    out.append(task("meg_pilot_null", kind="pilot_null", modality="meg", kernels=["MNE"], signflip=False, methods_only=["U1", "M2"]))
    return out


def main():
    t0 = utcnow()
    TD.mkdir(parents=True, exist_ok=True)
    rec = {"Q_timing_nAm": Q_TIMING, "phase_a": {}, "phase_b": {}}
    for t in tasks_phase_a():
        name = Path(t["out"]).stem
        if t["kind"] == "two_source":
            continue   # needs frozen levels; timed in phase A only if snr_levels.json exists
        Path(t["out"]).unlink(missing_ok=True)
        w0 = time.perf_counter()
        _, status, el = run_sim.run_group(t)
        d = np.load(t["out"])
        rec["phase_a"][name] = {"wall_s": time.perf_counter() - w0, "timers": json.loads(str(d["meta|timers"])),
                                "status": status, "load_1min": loadavg()[0]}
        log(f"{name}: {rec['phase_a'][name]['wall_s']:.1f}s {rec['phase_a'][name]['timers']}")
    nb = int(sys.argv[1]) if len(sys.argv) > 1 else CFG["compute"]["max_workers"]
    n, info = choose_workers(nb)
    tb = []
    for i in range(n):
        tb.append(task(f"meg_plain_par{i:02d}", kind="signal", modality="meg", code="mixed", site="HG", radius=15.0, Q=Q_TIMING,
                       kernels=["MNE", "dSPM"], signflip=True))
        tb[-1]["r"] = 100 + i
        Path(tb[-1]["out"]).unlink(missing_ok=True)
    from joblib import Parallel, delayed
    w0 = time.perf_counter()
    res = Parallel(n_jobs=n, backend="loky", batch_size=1)(delayed(run_sim.run_group)(t) for t in tb)
    wall = time.perf_counter() - w0
    rec["phase_b"] = {"n_workers": n, "worker_choice": info, "wall_s": wall, "per_task_s": [r[2] for r in res],
                      "throughput_tasks_per_h": n * 3600.0 / wall, "load_1min_after": loadavg()[0], "free_mem_pct_after": free_mem_pct()}
    log(f"phase B: {n} workers, wall {wall:.1f}s, per-task {np.round([r[2] for r in res], 1).tolist()}")
    rec["provenance"] = provenance(__file__, n_workers=n, start=t0)
    write_json(RESULTS / "timing_measured.json", rec)


if __name__ == "__main__":
    main()
