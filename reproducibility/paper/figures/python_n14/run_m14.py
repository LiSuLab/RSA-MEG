#!/usr/bin/env python3
"""run_m14.py -- EXEC-PIPE 2026-12-09 (E6/E7 MEG extension, figure owner). Runs one figure-stage script against the
N = 14 tree. No frozen or original file is modified; every change is made at run time and recorded.

Usage: python -I -B run_m14.py MODE SCRIPT [--registry-md5 MD5] [script args...]
  MODE v4       v4figlib (figures/v4/code, file unchanged): REAL -> real_meg14/results, GROUP -> real_meg14/results/
                group, OUT -> figures/v4/out_m14, PANELS -> panels_m14, MAPS -> maps_m14, REGISTRY_MD5 -> the
                --registry-md5 value (the R5 pin; 'PENDING_R5' before R5 exists). Fig4.save renames each registry
                key of the figure to its R5 name (r5map.mapped) and keeps the old key in 'key_pre_r5'.
  MODE v3       v3 figlib (figures/code, unchanged): REAL/GROUP -> real_meg14, OUT -> figures/v4/out_m14 (Fig S1, S6).
  MODE example  frozen common.CONFIG_PATH -> real_meg14/config_real_meg14.json (the example-participant copy).
Writes figures/v4/logs_m14/RUN_<script stem>[_<tag>].json: runner and script md5, patches, argv, UTC start/end, ok."""
import sys
sys.dont_write_bytecode = True
import datetime  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import runpy  # noqa: E402
from pathlib import Path  # noqa: E402

R = Path(__import__("os").environ["RSA_MEEG_ROOT"])
V = R / "revision_20261204_v3"
F4 = V / "figures" / "v4"
C14 = F4 / "code_m14"
N14 = V / "real_meg14"
CFG = N14 / "config_real_meg14.json"


def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def now():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def patch(mod, rec, **kw):
    for k, v in kw.items():
        if not hasattr(mod, k):
            raise SystemExit(f"{mod.__name__} has no attribute {k}")
        rec[f"{mod.__name__}.{k}"] = [str(getattr(mod, k)), str(v)]
        setattr(mod, k, v)


def main():
    mode, script, rest = sys.argv[1], Path(sys.argv[2]).resolve(), sys.argv[3:]
    reg = "PENDING_R5"
    if rest[:1] == ["--registry-md5"]:
        reg, rest = rest[1], rest[2:]
    tag = os.environ.get("M14_TAG", "")
    rec = {"runner": str(Path(__file__).resolve()), "runner_md5": md5(Path(__file__).resolve()), "mode": mode,
           "script": str(script), "script_md5": md5(script), "args": rest, "registry_md5": reg,
           "WC_MODELS_FROZEN": os.environ.get("WC_MODELS_FROZEN"), "start_utc": now(), "patched": {}}
    sys.path.insert(0, str(C14))
    import r5map
    assert r5map._selftest()
    rec["r5map_md5"] = md5(Path(r5map.__file__))
    if mode == "v4":
        sys.path.insert(0, str(F4 / "code"))
        import v4figlib as FL
        rec["v4figlib_md5"] = md5(Path(FL.__file__))
        patch(FL, rec["patched"], REAL=N14 / "results", GROUP=N14 / "results" / "group", OUT=F4 / "out_m14",
              PANELS=F4 / "panels_m14", MAPS=F4 / "maps_m14", REGISTRY_MD5=reg)
        orig_save = FL.Fig4.save

        def save(self, fig, extra=None):
            n = 0
            for e in self.numbers:
                k = e.get("key")
                if k and k != "NEEDS_KEY":
                    m = r5map.mapped(k)
                    if m != k:
                        e["key_pre_r5"], e["key"] = k, m
                        n += 1
            ex = {"m14_runner": rec["runner"], "m14_runner_md5": rec["runner_md5"], "r5map_md5": rec["r5map_md5"],
                  "m14_patches": rec["patched"], "keys_renamed_to_r5": n}
            if extra:
                ex.update(extra)
            rec["keys_renamed_to_r5"] = n
            return orig_save(self, fig, ex)
        FL.Fig4.save = save
    elif mode == "v3":
        sys.path.insert(0, str(V / "figures" / "code"))
        import figlib as FL
        rec["figlib_md5"] = md5(Path(FL.__file__))
        patch(FL, rec["patched"], REAL=N14 / "results", GROUP=N14 / "results" / "group", OUT=F4 / "out_m14")
    elif mode == "example":
        sys.path.insert(0, str(V / "real" / "code"))
        import common
        rec["common_md5"] = md5(Path(common.__file__))
        patch(common, rec["patched"], CONFIG_PATH=CFG)
    else:
        raise SystemExit(f"unknown mode {mode}")
    sys.argv = [str(script)] + rest
    ok = False
    try:
        runpy.run_path(str(script), run_name="__main__")
        ok = True
    except SystemExit as e:
        ok = e.code in (None, 0)
        rec["system_exit"] = str(e.code)
        if not ok:
            raise
    finally:
        rec["end_utc"], rec["ok"] = now(), ok
        (F4 / "logs_m14").mkdir(parents=True, exist_ok=True)
        (F4 / "logs_m14" / f"RUN_{script.stem}{'_' + tag if tag else ''}.json").write_text(json.dumps(rec, indent=1) + "\n")


if __name__ == "__main__":
    main()
