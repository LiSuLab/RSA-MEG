"""Byte-identity check of the frozen v3 analysis modules (`rsa_meeg.integrity`)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Dict, Iterable, Optional

PACKAGE_DIR = Path(__file__).resolve().parent
MANIFEST = PACKAGE_DIR / "v3core" / "MANIFEST_v3core.json"


def _digests(p: Path) -> Dict[str, str]:
    b = p.read_bytes()
    return {"md5": hashlib.md5(b).hexdigest(), "sha256": hashlib.sha256(b).hexdigest()}


def load_manifest() -> dict:
    return json.loads(MANIFEST.read_text())


def verify_v3core(repo_root: Optional[str] = None, original_roots: Iterable[str] = (),
                  package_dir: Optional[str] = None) -> dict:
    """Check the md5 and sha256 of every module in rsa_meeg/v3core against MANIFEST_v3core.json.

    repo_root: also compare with the copies under <repo_root>/reproducibility/v3/.
    original_roots: folders holding the v3 run tree ('sim/code/...', 'real/code/...'); each file found there is
    compared too. Returns {'all_identical': bool, 'files': [...]}; a copy that is not found is reported as
    None and counts as not identical. package_dir: check another copy of the rsa_meeg package (default: this one)."""
    man = load_manifest()
    base = PACKAGE_DIR if package_dir is None else Path(package_dir)
    rows, ok = [], True
    for e in man["files"]:
        rel = e["package_path"].split("python/rsa_meeg/", 1)[1]
        pkg = base / rel
        d = _digests(pkg)
        row = {"package_path": e["package_path"], "md5": d["md5"], "manifest_md5": e["md5"],
               "package_matches_manifest": d == {"md5": e["md5"], "sha256": e["sha256"]}}
        ok &= row["package_matches_manifest"]
        if repo_root is not None:
            q = Path(repo_root) / e["repository_copy"]
            row["repository_copy_identical"] = (q.read_bytes() == pkg.read_bytes()) if q.exists() else None
            ok &= bool(row["repository_copy_identical"])
        for root in original_roots:
            sub = e["repository_copy"].split("reproducibility/v3/", 1)[1]
            q = Path(root) / sub
            row.setdefault("originals", {})[str(q)] = (q.read_bytes() == pkg.read_bytes()) if q.exists() else None
            ok &= bool(row["originals"][str(q)])
        rows.append(row)
    return {"all_identical": bool(ok), "n_files": len(rows), "files": rows}
