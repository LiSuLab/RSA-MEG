"""Registry batch R3 (lead decision (d)): writes v4/results_remote/mirror_r3/MANIFEST.md -- for every Mac Studio file
R3 reads, the remote path, its md5 at the source (read-only `ssh ... md5 -q`) and the md5 of the local file R3 reads
(the mirrored copy under mirror_r3/, or the byte-identical copy that already sits in the v3 / v4 trees, which is then
not copied again). A differing md5 stops the run. Nothing is written on the remote.

Usage: python3 -I -B mirror_r3_manifest.py"""
import hashlib
import subprocess
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
HOST = __import__("os").environ["RSA_MEEG_HOST"]
V = (__import__("os").environ["RSA_MEEG_ROOT"] + "/revision_20261204_v3")
MIR = ROOT / "v4" / "results_remote" / "mirror_r3"
SUBS = ("E1", "E2", "E3", "E4", "E9", "E10", "E11", "E13", "E14", "E15", "E17", "E18", "E6", "E7")

# (remote path under V, local path under ROOT, how)
COPIED = [("figures/v4/maps/values/impulse_fwhm.json", "v4/results_remote/mirror_r3/figures/v4/maps/values/impulse_fwhm.json"),
          ("figures/v4/values_r3/r3_mat_values.json", "v4/results_remote/mirror_r3/figures/v4/values_r3/r3_mat_values.json")]
IDENTICAL = [("figures/v4/panels/Fig1/dvc18_example_listener.json", "v4/figures/values/Fig1/dvc18_example_listener.json"),
             ("real/results/group/group_sensor_sl.json", "v3/results_remote/real/group/group_sensor_sl.json"),
             ("figures/inputs/config_A.json", "v3/figures/inputs/config_A.json"),
             ("real/code/config_real.json", "v3/repo_release/v3/real/code/config_real.json"),
             ("real/results/group/sensor_searchlight_and_topo.npz",
              "v3/results_remote/real/group/sensor_searchlight_and_topo.npz"),
             ("real/results/group/C4_maps.npz", "v3/results_remote/real/group/C4_maps.npz"),
             ("real/results/group/theory_c4_maps.npz", "v3/results_remote/real/group/theory_c4_maps.npz"),
             ("real/results/group/group_theory_c4.json", "v3/results_remote/real/group/group_theory_c4.json"),
             ("real/results/group/srcregr_maps.npz", "v3/results_remote/real/group/srcregr_maps.npz"),
             ("sim/code/sim_config.json", "v3/repo_release/v3/sim/code/sim_config.json"),
             ("figures/inputs/fig2a_generator_example.json", "v3/figures/inputs/fig2a_generator_example.json")] + \
            [(f"real/results/subjects/{s}_sensorextras.npz", f"v3/repo_release/v3/real/results/subjects/{s}_sensorextras.npz")
             for s in SUBS]


def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def remote_md5(paths):
    cmd = "cd " + V + " && md5 -r " + " ".join(paths)
    r = subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=20", HOST, cmd], capture_output=True,
                       text=True, timeout=300)
    if r.returncode != 0:
        raise SystemExit("remote md5 failed: " + r.stderr.strip())
    out = {}
    for ln in r.stdout.splitlines():
        m, p = ln.split(" ", 1)
        out[p.strip()] = m
    return out


def main():
    t0 = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    rows = COPIED + IDENTICAL
    rm = remote_md5([r for r, _ in rows])
    lines = ["# mirror_r3: Mac Studio files read by registry batch R3", "",
             "Lead R3 decision (d): read-only pulls from `ssh $RSA_MEEG_HOST` (scp only); nothing written on the "
             "remote except `$V/figures/v4/values_r3/r3_mat_values.json`, the output of "
             "`v4/local_integrity/code/derive_r3/derive_r3_mat_remote.py` (run there, piped on stdin, `nice -n 10 "
             "python3 -I -B`). `$V` = " + V + ".", "",
             "## Copied into mirror_r3/", "", "| remote path ($V/...) | md5 at source | local path | md5 after copy |",
             "|---|---|---|---|"]
    bad = []
    for r, loc in COPIED:
        lm = md5(ROOT / loc)
        bad += [r] if lm != rm[r] else []
        lines.append(f"| {r} | {rm[r]} | {loc} | {lm} |")
    lines += ["", "## Not copied: a byte-identical copy already in the trees (R3 reads that copy)", "",
              "| remote path ($V/...) | md5 at source | local path read by R3 | local md5 |", "|---|---|---|---|"]
    for r, loc in IDENTICAL:
        lm = md5(ROOT / loc)
        bad += [r] if lm != rm[r] else []
        lines.append(f"| {r} | {rm[r]} | {loc} | {lm} |")
    if bad:
        raise SystemExit("md5 differs between the Mac Studio and the local copy: " + ", ".join(bad))
    me = Path(__file__).resolve()
    lines += ["", f"Written by {me.relative_to(ROOT)} (md5 {md5(me)}) at {t0}; every row: md5 at source == local md5.",
              ""]
    (MIR / "MANIFEST.md").write_text("\n".join(lines), encoding="utf-8")
    print("MANIFEST.md", md5(MIR / "MANIFEST.md"), len(rows), "files")


if __name__ == "__main__":
    main()
