#!/usr/bin/env python3
"""scan_words_v4.py (EXEC-FIG, stage 1): banned-word scan of MAP_SPEC_V4 r4 section 1.7.

Scans every *.json, *.md and *.txt under the given folders (recursively). JSON files are walked: every key and every
string value is tested, with its JSON path. Markdown / text files are tested line by line. Case-insensitive,
whole words (word boundaries at both ends of each term). Writes <out.json> with every hit (file, path or line, term,
text) and exits 1 if there is any hit.
Terms: brief r2 section 3.2 list, plus \\bP[1-5]\\b, "distant", "not", "no longer", "does not" (MAP_SPEC_V4 1.7), and
"full-resolution" (the json text says "163,842-vertex surface").
Usage: scan_words_v4.py <out.json> <folder or file> [...]
"""
import hashlib
import json
import re
import sys
from pathlib import Path

TERMS = ["super-resolution", "dissociation", "complementary", "sharper", "resolution", "P1-like", "N1", "N100", "M100",
         "N1m", "T-complex", "fronto-central positivity", "matched-FWER", "matched", "as often as", "mostly", "independent",
         "doubling", "pre-registered", "free of false clusters", "clean", "GFP 0.15", "weak", "moderate", "radial",
         "tangential", "orientation", "feature regression", "vertex-wise ANOVA map", "distant", "not", "no longer",
         "does not", "full-resolution"]
PATS = [(t, re.compile(r"(?<![\w-])" + re.escape(t) + r"(?![\w])", re.I)) for t in TERMS]
PATS.append(("P[1-5]", re.compile(r"(?<![\w-])P[1-5](?![\w])")))


def test(s):
    return [t for t, p in PATS if p.search(s)]


def walk(o, path, out):
    if isinstance(o, dict):
        for k, v in o.items():
            for t in test(str(k)):
                out.append({"path": f"{path}/{k} (key)", "term": t, "text": str(k)[:300]})
            walk(v, f"{path}/{k}", out)
    elif isinstance(o, list):
        for i, v in enumerate(o):
            walk(v, f"{path}[{i}]", out)
    elif isinstance(o, str):
        for t in test(o):
            out.append({"path": path or "/", "term": t, "text": o[:300]})


def main():
    out_p = Path(sys.argv[1])
    files = []
    for a in sys.argv[2:]:
        p = Path(a)
        files += sorted(q for q in p.rglob("*") if q.suffix in (".json", ".md", ".txt")) if p.is_dir() else [p]
    hits, scanned = [], []
    for f in files:
        scanned.append({"file": str(f), "md5": hashlib.md5(f.read_bytes()).hexdigest()})
        if f.suffix == ".json":
            h = []
            walk(json.loads(f.read_text(encoding="utf-8")), "", h)
        else:
            h = [{"path": f"line {i + 1}", "term": t, "text": ln[:300]}
                 for i, ln in enumerate(f.read_text(encoding="utf-8").splitlines()) for t in test(ln)]
        for x in h:
            x["file"] = str(f)
        hits += h
    res = {"terms": TERMS + ["P[1-5]"], "rule": "case-insensitive whole words (P[1-5] case-sensitive)", "n_files": len(files),
           "n_hits": len(hits), "hits": hits, "files": scanned,
           "script_md5": hashlib.md5(Path(__file__).read_bytes()).hexdigest()}
    out_p.write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(f"{len(files)} files, {len(hits)} hits")
    for x in hits[:60]:
        print(f"  {Path(x['file']).name} {x['path']} [{x['term']}]: {x['text'][:140]}")
    sys.exit(1 if hits else 0)


if __name__ == "__main__":
    main()
