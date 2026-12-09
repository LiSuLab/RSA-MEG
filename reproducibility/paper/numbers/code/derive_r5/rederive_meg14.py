"""rederive_meg14.py -- registry batch R5 (E6/E7 MEG extension, PI decision 2026-12-09), step 1: re-runs the four
frozen v3 derive scripts (derive_q3.py, derive_main.py, derive_methods.py, supp derive_supp.py) unchanged on the
N = 14 real-data results. EXEC-PIPE. (2026-12-09, later the same day: the N = 14 Fig S6 caption facts join REPLACE.)

How: the derive scripts read every input as V3 / <relative path>. A shadow copy of the v3 inputs they read
(results_remote/, local_integrity/config_A.json, figures/out/*.caption_facts.json, manuscript/derived/*.json,
manuscript/supp/derived/*.json) is made with APFS clones (cp -c) under OUT/v3_shadow; the real-data files rerun at
N = 14 replace their v3 counterparts there (REPLACE, read from the local mirror v4/results_remote/v4/real_meg14/);
each script is then loaded from its v3 path (never edited, md5 recorded), its module global V3 (and that of
derive_main when derive_supp imports it) is set to the shadow, and its main() runs with --out inside the shadow,
in the frozen order q3 -> main -> methods -> supp (supp reads the new q3 / main derived files). The outputs are
copied to OUT/<name>_derived.json. Nothing under v3/ is written.

Modes:
  python3 -I -B rederive_meg14.py            the R5 run (with REPLACE) -> v4/local_integrity/derived_r5/
  python3 -I -B rederive_meg14.py --selftest DIR
        the same machinery with no replacement, into DIR; every value and check must equal the v3 derived files
        (exit 1 otherwise). This is the wrapper's reproduction test.
OUT/REDERIVE_MANIFEST.json records: script paths + md5, every replaced file (v3 md5 -> mirror md5), the shadow
inputs, per-script exit state and failed checks, and the value differences against the v3 derived files.
"""
import argparse
import hashlib
import importlib.util
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__import__("os").environ["RSA_MEEG_NUMBERS_ROOT"])
V3 = ROOT / "v3"
M14 = ROOT / "v4" / "results_remote" / "v4" / "real_meg14"
OUT = ROOT / "v4" / "local_integrity" / "derived_r5"
SCRIPTS = (("q3", V3 / "manuscript/derived/derive_q3.py", "manuscript/derived/q3_derived.json"),
           ("main", V3 / "manuscript/derived/derive_main.py", "manuscript/derived/main_derived.json"),
           ("methods", V3 / "manuscript/derived/derive_methods.py", "manuscript/derived/methods_derived.json"),
           ("supp", V3 / "manuscript/supp/derived/derive_supp.py", "manuscript/supp/derived/supp_derived.json"))
SHADOW_PARTS = ("results_remote", "local_integrity/config_A.json", "figures/out", "manuscript/derived",
                "manuscript/supp/derived")
GROUP_RERUN = ("group_sensor.json", "group_sensor_sl.json", "group_fig3b.json", "group_fusion.json", "group_c4.json",
               "group_source.json", "group_srcregr.json", "group_theory_models.json")
MIR_OUT = ROOT / "v4" / "results_remote" / "v4" / "mirror_m14" / "figures" / "v4" / "out_m14"
# The supp derive checks the Fig S6 caption facts (fusion, real data) against group_fusion.json: the N = 14 render of
# Fig S6 (frozen figS6.py run by the N = 14 figure runner; local mirror) replaces the v3 facts (absolute source path).
REPLACE = {**{f"results_remote/real/group/{f}": f"results/group/{f}" for f in GROUP_RERUN},
           "results_remote/real/qc/dvc13_diag_presence.json": "qc/dvc13_diag_presence.json",
           "figures/out/FigS6.caption_facts.json": str(MIR_OUT / "FigS6.caption_facts.json")}


def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def utc():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def make_shadow(shadow, replace):
    """Fresh shadow of the v3 derive inputs (APFS clones), with the replacements applied. Returns the record."""
    if shadow.exists():
        if shadow.name != "v3_shadow" or not str(shadow).startswith(("/private/tmp/", str(OUT))):
            raise SystemExit(f"refusing to remove {shadow}")
        shutil.rmtree(shadow)
    shadow.mkdir(parents=True)
    for part in SHADOW_PARTS:
        src, dst = V3 / part, shadow / part
        dst.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["cp", "-c", "-R", "-p", str(src), str(dst)], check=True)
    rec = {}
    for rel, mrel in (replace or {}).items():
        src, dst = (Path(mrel) if Path(mrel).is_absolute() else M14 / mrel), shadow / rel
        if not src.exists() or not dst.exists():
            raise SystemExit(f"replacement missing: {src} or {dst}")
        rec[rel] = {"v3_md5": md5(dst), "mirror": str(src), "mirror_md5": md5(src)}
        dst.unlink()
        shutil.copy2(src, dst)
    return rec


def run_one(name, shadow):
    """Child process: load the frozen script, point V3 at the shadow, run main() with --out in the shadow."""
    script, rel = {n: (s, r) for n, s, r in SCRIPTS}[name]
    sys.dont_write_bytecode = True
    spec = importlib.util.spec_from_file_location(script.stem, script)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[script.stem] = mod
    spec.loader.exec_module(mod)
    patched = []
    for mname, m in list(sys.modules.items()):
        f = getattr(m, "__file__", None)
        if f and Path(f).resolve().parent in (V3 / "manuscript/derived", V3 / "manuscript/supp/derived") and \
                hasattr(m, "V3"):
            setattr(m, "V3", shadow)
            patched.append(mname)
    sys.argv = [str(script), "--out", str(shadow / rel)]
    code = 0
    try:
        mod.main()
    except SystemExit as e:
        code = 0 if e.code in (None, 0) else e.code
    print("PATCHED_V3", json.dumps(sorted(patched)))
    sys.exit(code)


def compare(new, old):
    """Value and check differences between a re-derived file and its v3 original."""
    nv, ov = new["values"], old["values"]
    diff = {k: {"v3": ov.get(k, {}).get("value"), "new": nv.get(k, {}).get("value")}
            for k in sorted(set(nv) | set(ov)) if nv.get(k, {}).get("value") != ov.get(k, {}).get("value")}
    nc = {c["claim"]: c["pass"] for c in new.get("checks", [])}
    oc = {c["claim"]: c["pass"] for c in old.get("checks", [])}
    cdiff = {k: {"v3": oc.get(k), "new": nc.get(k)} for k in sorted(set(nc) | set(oc)) if nc.get(k) != oc.get(k)}
    return diff, cdiff


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", metavar="DIR")
    ap.add_argument("--one", nargs=2, metavar=("NAME", "SHADOW"), help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.one:
        return run_one(a.one[0], Path(a.one[1]))
    out = Path(a.selftest) if a.selftest else OUT
    out.mkdir(parents=True, exist_ok=True)
    shadow = out / "v3_shadow"
    t0 = utc()
    replaced = make_shadow(shadow, None if a.selftest else REPLACE)
    man = {"what": "frozen v3 derive scripts re-run on the N = 14 real-data results (registry batch R5)" if not
           a.selftest else "SELFTEST: frozen v3 derive scripts re-run on an unmodified shadow (reproduction test)",
           "wrapper": str(Path(__file__).resolve()), "wrapper_md5": md5(Path(__file__).resolve()),
           "shadow": str(shadow), "shadow_parts": list(SHADOW_PARTS), "replaced": replaced, "start_utc": t0,
           "scripts": {}}
    bad = False
    for name, script, rel in SCRIPTS:
        p = subprocess.run([sys.executable, "-I", "-B", str(Path(__file__).resolve()), "--one", name, str(shadow)],
                           capture_output=True, text=True)
        res = json.loads((shadow / rel).read_text())
        diff, cdiff = compare(res, json.loads((V3 / rel).read_text()))
        dst = out / Path(rel).name
        shutil.copy2(shadow / rel, dst)
        patched = [ln for ln in p.stdout.splitlines() if ln.startswith("PATCHED_V3")]
        man["scripts"][name] = {"script": str(script), "script_md5": md5(script), "exit": p.returncode,
                                "patched_V3": json.loads(patched[-1].split(" ", 1)[1]) if patched else None,
                                "output": str(dst), "output_md5": md5(dst), "n_values": len(res["values"]),
                                "failed_checks": [c for c in res.get("checks", []) if not c["pass"]],
                                "n_values_changed_vs_v3": len(diff), "values_changed_vs_v3": diff,
                                "checks_changed_vs_v3": cdiff, "stderr_tail": p.stderr[-1500:]}
        if not patched or (p.returncode not in (0, 1)):
            bad = True
        if a.selftest and (diff or cdiff):
            bad = True
    man["end_utc"] = utc()
    man["ok"] = not bad
    (out / "REDERIVE_MANIFEST.json").write_text(json.dumps(man, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps({n: {k: s[k] for k in ("exit", "n_values", "n_values_changed_vs_v3", "patched_V3")} |
                      {"failed_checks": len(s["failed_checks"]), "checks_changed": len(s["checks_changed_vs_v3"])}
                      for n, s in man["scripts"].items()}, indent=1))
    sys.exit(0 if not bad else 1)


if __name__ == "__main__":
    main()
