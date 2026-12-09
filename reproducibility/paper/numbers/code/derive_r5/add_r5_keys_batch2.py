"""add_r5_keys_batch2.py -- EXEC-PIPE 2026-12-09, registry batch R5 amendment 2 (coordinator request, 2026-12-09,
pinned together with add_r5_keys_cgrp4.py).

1. Q3 Table P row 23 (magnetometers, partial rho, correlation, C L12): start, end and p of the N = 14 derive, keys new
   at N = 14 (the R5 row rule took only Table D / Y rows). Template: the real.q3.tabP_r22_* entries.
2. Fig S6 fusion clusters at N = 8 (partial and plain, the first significant cluster): n_nodes and p_fwer from the
   N = 14 group_fusion.json (r5map key rule), cross-checked against the Fig S6 caption facts of the final render.
3. DV-C19 design facts (kind design): extraction date of the E6/E7 MEG arrays, the old and the new exhaustive
   sign-flip cap. DV_FACTS_E6E7.md is the register's source; the registry reads the JSON files that file names
   (the registry reads JSON only), each with a cross-check.
4. Table S2 first-group time: the R5 keys real.methods.first_group_hh / _mm are removed from the spec (the N = 14
   re-derive gives the time of the extension run, 20:09); the old keys stay, listed as 'unchanged (protocol
   timeline)' in R5_KEY_MAP.json, so no R5 key can print there.
5. R5_KEY_MAP.json gets a note that table-row keys (tabP_r*, tabD_r*, tabY_*_c*) pair table slots, not clusters.
Values are read from files, never typed. Refuses a spec or map other than the recorded ones.
Usage: python3 -I -B add_r5_keys_batch2.py
"""
import hashlib
import json
import re
import time
from collections import OrderedDict
from pathlib import Path

HERE = Path(__file__).resolve().parent
LI = HERE.parents[1]                 # v4/local_integrity
ROOT = LI.parents[1]                 # the tree holding v3/ and v4/
SPEC = LI / "code" / "r5_spec_v4.json"
KMAP = LI / "R5_KEY_MAP.json"
SPEC_MD5 = "c2c1b945979e0078314ed71816a2ec27"   # after add_r5_keys_cgrp4.py
KMAP_MD5 = "36b0c743aeb2a6f85bbf1fb27f95aea4"
REQ = "coordinator 2026-12-09 (R5 re-pin with c_grp4)"
Q3 = "v4/local_integrity/derived_r5/q3_derived.json"
GF = "v4/results_remote/v4/real_meg14/results/group/group_fusion.json"
GF_V3 = "v3/results_remote/real/group/group_fusion.json"
S6 = "v4/results_remote/v4/mirror_m14/figures/v4/out_m14/FigS6.caption_facts.json"
DVF = "v4/results_remote/v4/real_meg14/DV_FACTS_E6E7.md"
CFG_OLD = "v3/repo_release/v3/real/code/config_real.json"       # the frozen config (md5 named in DV_FACTS_E6E7.md)
CFG_NEW = "v4/results_remote/v4/real_meg14/config_real_meg14.json"
WRAP_E6 = "v4/results_remote/v4/real_meg14/status/WRAP_m14_epochs_E6.json"
WRAP_E7 = "v4/results_remote/v4/real_meg14/status/WRAP_m14_epochs_E7.json"
WRAP_GF = "v4/results_remote/v4/real_meg14/status/WRAP_m14_group_fusion.json"
PATCH = ["patched", "stats_real.signflip_one_sided.__defaults__"]
DATE = {"pattern": r"^(\d{4}-\d{2}-\d{2})T", "type": "text", "group": 1}
TIMELINE = ("unchanged (protocol timeline): Table S2 reports the 2026-12-04 protocol timeline; the N = 14 re-derive "
            "of first_group gives the time of the extension run, so no R5 key replaces it (" + REQ + ")")
SLOT_NOTE = ("Table-row keys (tabP_r*, tabD_r*, tabY_*_c*) and time-group keys (c_grp*) pair table slots, not clusters: "
             "clusters are numbered by onset in each run, so a slot can hold a different cluster at N = 14 than at "
             "N = 12. A row's label is read from the N = 14 derived row (its source json_path), never from the old row.")


def md5(p):
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


def load(p):
    return json.loads((ROOT / p if not Path(p).is_absolute() else Path(p)).read_text(), object_pairs_hook=OrderedDict)


def get(d, jp):
    for s in jp:
        d = d[int(s)] if isinstance(d, list) else d[s]
    return d


def main():
    t0 = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    if md5(SPEC) != SPEC_MD5 or md5(KMAP) != KMAP_MD5:
        raise SystemExit("spec or key map is not the recorded version (after add_r5_keys_cgrp4.py)")
    spec, kmap = load(SPEC), load(KMAP)
    have = {e["key"]: e for e in spec["entries"]}
    new, rows = [], []

    def add(e, old_key, old_value, family):
        if e["key"] in have:
            raise SystemExit(f"{e['key']} already in the spec")
        f = e.get("file")
        v = get(load(f), e["json_path"]) if f else None
        new.append(e)
        rows.append(OrderedDict(old_key=old_key, new_key=e["key"], status="replaced" if old_key else "new at N = 14",
                                old_value=old_value, new_value=v, value_changed=(None if old_key is None else
                                                                                 old_value != v),
                                family=family, printed_in=[], pids=[], drawn_in=[]))

    # 1. Table P row 23
    q3 = load(Q3)["values"]
    assert re.search(r"olc/mag/prho_correlation_C_L12", json.dumps(q3["tabP_r23_p"]["sources"])), "row 23 identity"
    for f in ("start", "end", "p"):
        tpl = have[f"real.q3.tabP_r22_{f}"]
        K = f"tabP_r23_{f}"
        e = OrderedDict(key="real.q3." + K, layer=tpl["layer"], kind=tpl["kind"], file=Q3,
                        json_path=["values", K, "value"], replaces=None, verified_by=tpl["verified_by"],
                        description=f"N = 14 value of derived manuscript/derived/q3_derived.json:values/{K}/value "
                                    f"(frozen derive script re-run; Table P row 23: magnetometers, partial rho, "
                                    f"correlation, C L12); {REQ}")
        if tpl.get("hint"):
            e["hint"] = tpl["hint"]
        add(e, None, None, "derived (new at N = 14)")
    # 2. Fig S6 fusion clusters at N = 8
    tpl = have["real.group_fusion.n"]
    gf3 = load(GF_V3)
    for c in ("partial", "plain"):
        for f, hint in (("n_nodes", "d"), ("p_fwer", ".4f")):
            jp = [c, "clusters", 0, f]
            old_key = f"num:results_remote/real/group/group_fusion.json:{c}/clusters/0/{f}"
            e = OrderedDict(key=f"real.group_fusion.{c}.clusters.0.{f}", layer=tpl["layer"], kind="result", file=GF,
                            json_path=jp, replaces=old_key, hint=hint, verified_by=tpl["verified_by"],
                            crosscheck=OrderedDict(file=S6, json_path=["panels", "S6", "clusters", c,
                                                                       "significant_clusters", 0, f],
                                                   role="Fig S6 caption facts of the final N = 14 render (frozen "
                                                        "figS6.py on the N = 14 group file)"),
                            description=f"N = 14 value of results_remote/real/group/group_fusion.json:{c}/clusters/0/"
                                        f"{f} (Exp C fusion, N = 8; the first significant cluster, Fig S6 legend); "
                                        f"{REQ}")
            add(e, old_key, get(gf3, jp), "group file (cluster slot)")
    # 3. DV-C19 design facts
    vby = (f"DV-C19 register facts: {DVF} (md5 {md5(ROOT / DVF)}) names this value and its file; the value is read "
           f"from that file ({{f}} md5 {{m}}) and cross-checked ({{x}}); EXEC-PIPE, E6/E7 MEG extension 2026-12-09")
    dv = [OrderedDict(key="real.dvc19.extraction_date", layer="real_r5", kind="design", op="regex",
                      inputs=[[WRAP_E6, ["start_utc"]]], param=DATE, replaces=None,
                      crosscheck=OrderedDict(op="regex", inputs=[[WRAP_E7, ["start_utc"]]], param=DATE,
                                             role="E7 extraction record (same date)"),
                      verified_by=vby.format(f=WRAP_E6, m=md5(ROOT / WRAP_E6), x=f"E7 record {WRAP_E7}"),
                      description="date the MEG sensor arrays of E6 and E7 were extracted with the frozen extraction "
                                  "rule (DV-C19; start_utc of the extraction run)"),
          OrderedDict(key="real.dvc19.exhaustive_cap_old", layer="real_r5", kind="design", file=CFG_OLD,
                      json_path=["cluster", "exhaustive_max_n"], replaces=None, hint="d",
                      crosscheck=OrderedDict(file=WRAP_GF, json_path=PATCH + [0, 0],
                                             role="frozen stats_real default asserted before the run-time setting"),
                      verified_by=vby.format(f=CFG_OLD, m=md5(ROOT / CFG_OLD), x=f"{WRAP_GF} patched, before"),
                      description="exhaustive sign-flip cap of the frozen configuration (largest N with all sign "
                                  "patterns; DV-C19)"),
          OrderedDict(key="real.dvc19.exhaustive_cap_new", layer="real_r5", kind="design", file=CFG_NEW,
                      json_path=["cluster", "exhaustive_max_n"], replaces=None, hint="d",
                      crosscheck=OrderedDict(file=WRAP_GF, json_path=PATCH + [1, 0],
                                             role="stats_real default set at run time"),
                      verified_by=vby.format(f=CFG_NEW, m=md5(ROOT / CFG_NEW), x=f"{WRAP_GF} patched, after"),
                      description="exhaustive sign-flip cap of the N = 14 configuration (DV-C19)")]
    for e in dv:
        if "op" in e:
            s_ = get(load(e["inputs"][0][0]), e["inputs"][0][1])
            v = re.search(DATE["pattern"], s_).group(1)
            if e["key"] in have:
                raise SystemExit(f"{e['key']} already in the spec")
            new.append(e)
            rows.append(OrderedDict(old_key=None, new_key=e["key"], status="new at N = 14", old_value=None,
                                    new_value=v, value_changed=None, family="design (DV-C19)", printed_in=[],
                                    pids=[], drawn_in=[]))
        else:
            add(e, None, None, "design (DV-C19)")
    spec["entries"].extend(new)
    # 4. Table S2 first-group time: no R5 key
    drop = ["real.methods.first_group_hh", "real.methods.first_group_mm"]
    assert all(k in have for k in drop)
    spec["entries"] = [e for e in spec["entries"] if e["key"] not in drop]
    moved = [r for r in kmap["replaced"] if r["new_key"] in drop]
    assert len(moved) == 2
    kmap["replaced"] = [r for r in kmap["replaced"] if r["new_key"] not in drop] + rows
    for r in moved:
        kmap["unchanged"].append(OrderedDict(old_key=r["old_key"], new_key=None, status="unchanged", reason=TIMELINE,
                                             printed_in=r["printed_in"], pids=r["pids"],
                                             r5_rederive_value=r["new_value"]))
    spec["n"] = len(spec["entries"])
    me = Path(__file__).resolve()
    rec = OrderedDict(script=str(me.relative_to(ROOT)), script_md5=md5(me), request=REQ,
                      keys_added=[e["key"] for e in new], keys_removed=drop, spec_before_md5=SPEC_MD5,
                      key_map_before_md5=KMAP_MD5, start_utc=t0,
                      end_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    spec.setdefault("additions", []).append(rec)
    SPEC.write_text(json.dumps(spec, indent=1, ensure_ascii=False))
    c = kmap["counts"]
    c["r5_keys"] += len(new) - len(drop)
    c["new_at_n14"] += sum(1 for r in rows if r["old_key"] is None)
    c["printed_replaced"] -= len(drop)
    c["value_changed"] += sum(1 for r in rows if r["value_changed"]) - len(drop)
    c["unchanged_printed"] += len(drop)
    kmap["slot_note"] = SLOT_NOTE
    kmap["spec_md5"] = md5(SPEC)
    kmap.setdefault("additions", []).append(OrderedDict(rec, spec_after_md5=md5(SPEC)))
    KMAP.write_text(json.dumps(kmap, indent=1, ensure_ascii=False))
    print(json.dumps({"added": [(r["new_key"], r["new_value"]) for r in rows], "removed": drop,
                      "spec_md5": md5(SPEC), "key_map_md5": md5(KMAP)}))


if __name__ == "__main__":
    main()
