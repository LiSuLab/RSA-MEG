#!/usr/bin/env python3
"""CHK-FIG: FieldTrip archive integrity (read-only).
  * SHA-256 of tools/_archive/fieldtrip-20251218.tar.gz vs the .sha256 file
  * member paths: absolute, '..', links, devices
  * every regular file in the archive vs the extracted tree (sha256), plus files present only on disk
Writes $V/figures/chk_fig/out/chk_ft_archive.json
"""
import hashlib
import json
import os
import random
import tarfile
import time
from pathlib import Path

V = Path((__import__("os").environ["RSA_MEEG_ROOT"] + "/revision_20261204_v3"))
A = V / "tools/_archive/fieldtrip-20251218.tar.gz"
T = V / "tools"
OUT = V / "figures/chk_fig/out"


def sha(fobj):
    h = hashlib.sha256()
    for b in iter(lambda: fobj.read(1 << 20), b""):
        h.update(b)
    return h.hexdigest()


def main():
    t0 = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    res = {}
    with open(A, "rb") as f:
        res["archive_sha256"] = sha(f)
    res["archive_bytes"] = A.stat().st_size
    shafile = [p for p in A.parent.iterdir() if p.name.endswith(".sha256")]
    res["sha256_files"] = {p.name: p.read_text().strip() for p in shafile}
    res["sha256_matches_file"] = any(res["archive_sha256"] in v for v in res["sha256_files"].values())
    n = 0
    bad_paths, links, specials = [], [], []
    reg = {}
    with tarfile.open(A, "r:gz") as tf:
        for m in tf:
            n += 1
            name = m.name
            if name.startswith("/") or ".." in Path(name).parts:
                bad_paths.append(name)
            if m.issym() or m.islnk():
                links.append([name, m.linkname])
            if m.ischr() or m.isblk() or m.isfifo() or m.isdev():
                specials.append(name)
            if m.isfile():
                reg[name] = sha(tf.extractfile(m))
    res["n_entries"] = n
    res["n_regular_files"] = len(reg)
    res["absolute_or_dotdot_paths"] = bad_paths
    res["links"] = links[:50]
    res["n_links"] = len(links)
    res["special_files"] = specials
    tops = sorted({k.split("/")[0] for k in reg})
    res["top_level_dirs"] = tops
    mism, missing = [], []
    for k, h in reg.items():
        p = T / k
        if not p.is_file():
            missing.append(k)
            continue
        with open(p, "rb") as f:
            if sha(f) != h:
                mism.append(k)
    res["n_files_compared"] = len(reg) - len(missing)
    res["missing_on_disk"] = missing[:50]
    res["n_missing_on_disk"] = len(missing)
    res["sha_mismatch"] = mism[:50]
    res["n_sha_mismatch"] = len(mism)
    random.seed(20261208)
    res["random_sample_60_all_match"] = all((k not in mism and k not in missing) for k in random.sample(sorted(reg), 60))
    disk = []
    for root, dirs, files in os.walk(T / tops[0]):
        for fn in files:
            rel = os.path.relpath(os.path.join(root, fn), T)
            if rel not in reg:
                disk.append(rel)
    res["n_files_only_on_disk"] = len(disk)
    res["files_only_on_disk"] = disk[:50]
    res["provenance"] = {"script": str(Path(__file__).resolve()), "start_utc": t0, "end_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    (OUT / "chk_ft_archive.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items()}, indent=1))


if __name__ == "__main__":
    main()
