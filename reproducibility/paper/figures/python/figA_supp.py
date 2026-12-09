"""figA_supp.py -- EXEC-FIGD v4: whole-figure composition of the A-only Supplementary figures (FigS2, S7, S8, S9).
Each figure is one EXEC-FIG map package ($F/maps/<stem>/spec.json) placed with mv4_compose.draw_spec at (0, 0) on a page
of the package's own size (S1 m14; the host never uses bbox_inches='tight'); Fig.save then cuts the page to the
content height when the empty bottom band exceeds 5 mm (lead ruling 2026-12-09; FigS9 keeps the v3 layout). The
package's number ledger (values.json 'numbers', EXEC-FIG keys) is carried into the caption facts; nothing is drawn
by this script.
Usage: figA_supp.py <stem> [<stem> ...]"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v4figlib as FL  # noqa: E402

STEMS = ("FigS2", "FigS7", "FigS8", "FigS9")
# FigS8 is the EEG companion of Fig 2c (Fig 2 relabelled in reading order; lead ruling on CHK-FIG part B F5)
COMPANION = {"FigS8": {"companion_of": "Fig 2c", "companion_note": "Supplementary Fig S8 is the Fig 2c companion (EEG)"}}


def compose(stem):
    assert stem in STEMS, stem
    spec = FL.MAPS / stem / "spec.json"
    sp = json.loads(spec.read_text())
    assert sp["schema"] == "mv4-panel-spec-1" and sp["panel_id"] == stem
    F = FL.Fig4(stem, __file__, {stem[3:]: "A"})
    fig = FL.figure(float(sp["W_mm"]), float(sp["H_mm"]))
    res = FL.place_map(fig, F, stem, 0.0, 0.0)
    assert res is not None, f"{stem}: package not composed"
    vj = spec.parent / "values.json"
    v = json.loads(vj.read_text()) if vj.is_file() else {}
    F.panel(stem[3:], family="A", executor="EXEC-FIG", package=f"$F/maps/{stem}", composed=True,
            package_size_mm=[sp["W_mm"], sp["H_mm"]], quantity=v.get("quantity"), definition=v.get("definition"),
            readme=FL.rel(spec.parent / "README.md"), **COMPANION.get(stem, {}))
    F.save(fig)


def main():
    for s in sys.argv[1:] or STEMS:
        compose(s)


if __name__ == "__main__":
    main()
