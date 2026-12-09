"""add_r5_keys_cgrp4.py -- EXEC-PIPE 2026-12-09, registry batch R5 addition (coordinator request, 2026-12-09).

The N = 14 Q3 derive finds four HuBERT crossnobis time groups (c_grp1..c_grp4); the R5 spec carried the three the
printed text named at N = 12. This script appends the fourth group's three values to the R5 spec as keys new at
N = 14 (replaces null), built from the c_grp3 entry (same file, same verified_by), and adds them to R5_KEY_MAP.json
under 'replaced' with status 'new at N = 14'. Values are read from derived_r5/q3_derived.json, never typed.
Refuses to run on a spec or map other than the recorded ones, or when the keys are already there.
Usage: python3 -I -B add_r5_keys_cgrp4.py
"""
import hashlib
import json
import time
from collections import OrderedDict
from pathlib import Path

HERE = Path(__file__).resolve().parent
LI = HERE.parents[1]                 # v4/local_integrity
ROOT = LI.parents[1]                 # the tree holding v3/ and v4/
SPEC = LI / "code" / "r5_spec_v4.json"
KMAP = LI / "R5_KEY_MAP.json"
Q3 = LI / "derived_r5" / "q3_derived.json"
V3Q3 = ROOT / "v3" / "manuscript" / "derived" / "q3_derived.json"
SPEC_MD5 = "8b1c5e9c4f9bfe366a4baed282291b06"   # the spec of R5 8fb9da31
KMAP_MD5 = "9df3dd33c51d196b0203bb94f53fa7d9"
NEW = ("c_grp4_nlayers", "c_grp4_start", "c_grp4_end")
TEMPLATE = {"c_grp4_nlayers": "c_grp3_nlayers", "c_grp4_start": "c_grp3_start", "c_grp4_end": "c_grp3_end"}
REQUEST = "coordinator 2026-12-09: register the fourth HuBERT crossnobis time group of the N = 14 derive"


def md5(p):
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


def load(p):
    return json.loads(Path(p).read_text(), object_pairs_hook=OrderedDict)


def main():
    t0 = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    if md5(SPEC) != SPEC_MD5 or md5(KMAP) != KMAP_MD5:
        raise SystemExit("spec or key map is not the recorded R5 version")
    spec, kmap, q3 = load(SPEC), load(KMAP), load(Q3)["values"]
    v3 = load(V3Q3)["values"]
    have = {e["key"]: e for e in spec["entries"]}
    for K in NEW:
        if K not in q3 or K in v3:
            raise SystemExit(f"{K}: not a key new at N = 14 in {Q3}")
        if "real.q3." + K in have:
            raise SystemExit(f"real.q3.{K} already in the spec")
    added = []
    for K in NEW:
        tpl = have["real.q3." + TEMPLATE[K]]
        assert tpl["file"] == "v4/local_integrity/derived_r5/q3_derived.json", tpl["file"]
        e = OrderedDict(key="real.q3." + K, layer=tpl["layer"], kind=tpl["kind"], file=tpl["file"],
                        json_path=["values", K, "value"], replaces=None, verified_by=tpl["verified_by"],
                        description=f"N = 14 value of derived manuscript/derived/q3_derived.json:values/{K}/value "
                                    f"(frozen derive script re-run); {REQUEST}")
        spec["entries"].append(e)
        added.append(e)
        kmap["replaced"].append(OrderedDict(old_key=None, new_key=e["key"], status="new at N = 14", old_value=None,
                                            new_value=q3[K]["value"], value_changed=None,
                                            family="derived (new at N = 14)", printed_in=[], pids=[], drawn_in=[]))
    spec["n"] = len(spec["entries"])
    me = Path(__file__).resolve()
    rec = OrderedDict(script=str(me.relative_to(ROOT)), script_md5=md5(me), request=REQUEST,
                      keys=[e["key"] for e in added], spec_before_md5=SPEC_MD5, key_map_before_md5=KMAP_MD5,
                      q3_derived=str(Q3.relative_to(ROOT)), q3_derived_md5=md5(Q3), start_utc=t0,
                      end_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    spec.setdefault("additions", []).append(rec)
    SPEC.write_text(json.dumps(spec, indent=1, ensure_ascii=False))
    kmap["counts"]["r5_keys"] += len(added)
    kmap["counts"]["new_at_n14"] += len(added)
    kmap["spec_md5"] = md5(SPEC)
    kmap.setdefault("additions", []).append(OrderedDict(rec, spec_after_md5=md5(SPEC)))
    KMAP.write_text(json.dumps(kmap, indent=1, ensure_ascii=False))
    print(json.dumps({"added": rec["keys"], "values": [q3[K]["value"] for K in NEW], "spec_md5": md5(SPEC),
                      "key_map_md5": md5(KMAP)}))


if __name__ == "__main__":
    main()
