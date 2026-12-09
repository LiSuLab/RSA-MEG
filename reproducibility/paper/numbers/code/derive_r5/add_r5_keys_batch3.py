"""add_r5_keys_batch3.py -- EXEC-PIPE 2026-12-09, registry batch R5 amendment 3 (coordinator request, 2026-12-09).

1. real.group_fusion.{partial,plain}.clusters.0.p_fwer: p_test.sided = two, with the source of the sidedness. The
   Fig S6 clusters come from group_extras.fusion_section, which calls stats_real.cluster_test_graph ('Two-sided
   sign-flip cluster-mass test'); the stats_real.py and group_extras.py md5s are those listed in the provenance of
   the N = 14 group_fusion.json, and the file's own 'test' field says two-sided. Checked here from the files.
2. real.dvc19.extraction_date: format hint 'date' (v4common.fmt_text_v4: '2026-12-09' -> '9 December 2026').
Refuses a spec other than the recorded one (after add_r5_keys_batch2.py).
Usage: python3 -I -B add_r5_keys_batch3.py
"""
import hashlib
import json
import re
import time
from collections import OrderedDict
from pathlib import Path

HERE = Path(__file__).resolve().parent
LI = HERE.parents[1]
ROOT = LI.parents[1]
SPEC = LI / "code" / "r5_spec_v4.json"
KMAP = LI / "R5_KEY_MAP.json"
SPEC_MD5 = "cc0c978a51c40198d20ed2d3683184e4"   # after add_r5_keys_batch2.py
GF = ROOT / "v4/results_remote/v4/real_meg14/results/group/group_fusion.json"
CODE = ROOT / "v3/repo_release/v3/real/code"     # the frozen real/code (released copy)
REQ = "coordinator 2026-12-09 (R5 amendment 3)"


def md5(p):
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


def main():
    t0 = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    if md5(SPEC) != SPEC_MD5:
        raise SystemExit("spec is not the recorded version (after add_r5_keys_batch2.py)")
    g = json.loads(GF.read_text())
    cm = g["provenance"]["code_md5"]
    sr, ge = CODE / "stats_real.py", CODE / "group_extras.py"
    st, gx = sr.read_text(), ge.read_text()
    fs = gx[gx.index("def fusion_section"):]
    fs = fs[:fs.find("\ndef ", 1)] if fs.find("\ndef ", 1) > 0 else fs   # fusion_section may be the last def
    doc = st[st.index("def cluster_test_graph"):]
    checks = {"stats_real.py md5 = group_fusion.json provenance": md5(sr) == cm["stats_real.py"],
              "group_extras.py md5 = group_fusion.json provenance": md5(ge) == cm["group_extras.py"],
              "fusion_section calls cluster_test_graph": "st.cluster_test_graph(" in fs,
              "cluster_test_graph docstring two-sided": "Two-sided sign-flip cluster-mass test" in doc[:400],
              "group_fusion.json test two-sided": str(g["test"]).startswith("two-sided")}
    if not all(checks.values()):
        raise SystemExit(f"sidedness not established: {checks}")
    src = (f"two-sided: the Fig S6 fusion clusters come from group_extras.fusion_section (group_extras.py md5 "
           f"{cm['group_extras.py']}), which calls stats_real.cluster_test_graph (stats_real.py md5 "
           f"{cm['stats_real.py']}, both listed in group_fusion.json provenance.code_md5; docstring 'Two-sided "
           f"sign-flip cluster-mass test'); group_fusion.json test: '{g['test']}'")
    spec = json.loads(SPEC.read_text(), object_pairs_hook=OrderedDict)
    have = {e["key"]: e for e in spec["entries"]}
    for c in ("partial", "plain"):
        e = have[f"real.group_fusion.{c}.clusters.0.p_fwer"]
        assert "p_sided" not in e
        e["p_sided"] = OrderedDict(sided="two", source=src)
    d = have["real.dvc19.extraction_date"]
    assert d.get("hint") in (None, "s")
    d["hint"] = "date"
    me = Path(__file__).resolve()
    rec = OrderedDict(script=str(me.relative_to(ROOT)), script_md5=md5(me), request=REQ,
                      changed=["real.group_fusion.partial.clusters.0.p_fwer: p_sided two",
                               "real.group_fusion.plain.clusters.0.p_fwer: p_sided two",
                               "real.dvc19.extraction_date: hint date"],
                      checks=checks, spec_before_md5=SPEC_MD5, start_utc=t0,
                      end_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    spec.setdefault("additions", []).append(rec)
    SPEC.write_text(json.dumps(spec, indent=1, ensure_ascii=False))
    km = json.loads(KMAP.read_text(), object_pairs_hook=OrderedDict)
    km["spec_md5"] = md5(SPEC)
    km.setdefault("additions", []).append(OrderedDict(rec, spec_after_md5=md5(SPEC)))
    KMAP.write_text(json.dumps(km, indent=1, ensure_ascii=False))
    print(json.dumps({"spec_md5": md5(SPEC), "key_map_md5": md5(KMAP), "checks": checks}))


if __name__ == "__main__":
    main()
