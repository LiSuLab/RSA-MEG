#!/usr/bin/env python3
"""apply_table_s1_m14.py -- EXEC-PIPE 2026-12-09 (E6/E7 MEG extension; W-SUPP follow-up 3). Puts the N = 14 builder
cells (build_table_s1_m14.py -> v4/manuscript/supp_table_S1_m14/) into the final v4 source src/supp_table_S1.md:
the table rows (header + one row per participant) are replaced by the builder's labels, with the ruled header edits of
the provenance applied, and cell texts; nothing else of the file changes (pids, key paragraph). Two ruled header edits
are added (coordinator, W-SUPP follow-up 3: no version labels in reviewer-facing text): 'v3 repetitions per word,
minimum (sensor)' -> 'repetitions per word, minimum (sensor)' and 'v3 MEG source playbacks' -> 'MEG source playbacks'.
The provenance record is updated (builder cells / markdown -> the N = 14 build, wrapper, source md5). Afterwards
v4common.generated_table_errors(src, new cells) must be empty. Usage: python3 -I -B apply_table_s1_m14.py"""
import hashlib
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]   # the tree holding this file (lead item 30: no fixed roots)
sys.path.insert(0, str(ROOT / "v4" / "local_integrity" / "code"))
import v4common as V  # noqa: E402

SRC = ROOT / "v4" / "manuscript" / "src" / "supp_table_S1.md"
PROV = SRC.with_name("supp_table_S1.provenance.json")
NEW = ROOT / "v4" / "manuscript" / "supp_table_S1_m14"
CELLS, MD = NEW / "supp_table_S1.json", NEW / "supp_table_S1.md"
RULING = ("coordinator 2026-12-09, W-SUPP follow-ups with the E6/E7 MEG extension, item 3: Table S1 header "
          "'v3 repetitions per word, minimum (sensor)' -> 'repetitions per word, minimum (sensor)'; also fix "
          "'v3 MEG source playbacks' (no version labels in reviewer-facing text)")
NEW_EDITS = [("v3 repetitions per word, minimum (sensor)", "repetitions per word, minimum (sensor)"),
             ("v3 MEG source playbacks", "MEG source playbacks")]


def md5(p):
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


def main():
    t0 = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    J = json.loads(CELLS.read_text())
    assert J["checks_all_pass"] is True and J.get("wrapper"), "N = 14 cell file not built by build_table_s1_m14.py"
    P = json.loads(PROV.read_text())
    before = {"source_md5": md5(SRC), "provenance_md5": md5(PROV)}
    edits = P.setdefault("ruled_header_edits", [])
    for b, a in NEW_EDITS:
        if not any(e["before"] == b for e in edits):
            edits.append({"pid": "SUPP-TABS1-02", "line": 8, "before": b, "after": a, "ruling": RULING,
                          "by": "EXEC-PIPE, E6/E7 MEG extension 2026-12-09"})
    PROV.write_text(json.dumps(P, indent=1, ensure_ascii=False) + "\n")
    labels, herr = V.generated_table_header(SRC, J)
    assert not herr, herr
    head = "| Participant | " + " | ".join(labels) + " |"
    rows = ["| " + r["participant"] + " | " + " | ".join(r["cells"][c["key"]]["text"] for c in J["columns"]) + " |"
            for r in J["rows"]]
    lines = SRC.read_text(encoding="utf-8").split("\n")
    tab = [i for i, ln in enumerate(lines) if ln.strip().startswith("|")]
    assert tab == list(range(tab[0], tab[-1] + 1)) and len(tab) == len(rows) + 2, "table block not contiguous"
    assert re.fullmatch(r"\|(---\|)+", lines[tab[1]].strip()), "second table line is not the rule"
    lines[tab[0]] = head
    lines[tab[2]:tab[-1] + 1] = rows
    SRC.write_text("\n".join(lines), encoding="utf-8")
    errs = V.generated_table_errors(SRC, CELLS)
    assert not errs, errs
    P = json.loads(PROV.read_text())
    note = ("; 2026-12-09 (E6/E7 MEG extension): rows rebuilt from the N = 14 builder run "
            "(build_table_s1_m14.py: the frozen builder with the N = 14 sensor group file) by "
            "apply_table_s1_m14.py, header edits as ruled")
    if note not in P["what"]:  # a rerun records itself in updates[] only
        P["what"] = P["what"] + note
    P.update({"source_md5": md5(SRC), "builder_markdown": str(MD.relative_to(ROOT)), "builder_markdown_md5": md5(MD),
              "builder_cells": str(CELLS.relative_to(ROOT)), "builder_cells_md5": md5(CELLS),
              "builder_wrapper": J["wrapper"]["script"].replace(str(ROOT) + "/", ""),
              "builder_wrapper_md5": J["wrapper"]["script_md5"], "builder_checks_all_pass": True,
              "generated_errors_now": errs,
              "use": "export: --doc supp_table_S1=v4/manuscript/src/supp_table_S1.md:"
                     "v4/manuscript/supp_table_S1_m14/supp_table_S1.json; assembly config: generated_cells "
                     "{supp_table_S1: v4/manuscript/supp_table_S1_m14/supp_table_S1.json}"})
    me = Path(__file__).resolve()
    P.setdefault("updates", []).append({"script": str(me.relative_to(ROOT)), "script_md5": md5(me), "before": before,
                                        "after_source_md5": md5(SRC), "start_utc": t0,
                                        "end_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
    PROV.write_text(json.dumps(P, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps({"source_md5": md5(SRC), "provenance_md5": md5(PROV), "errors": errs}))


if __name__ == "__main__":
    main()
