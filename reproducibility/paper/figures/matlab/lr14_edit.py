"""lr14_edit.py (EXEC-FIG, lead ruling 14): exact string replacements in the figure code; each old string must occur
exactly once on its stated line. Usage: lr14_edit.py <code dir>"""
import sys
from pathlib import Path

D = Path(sys.argv[1])
EDITS = [
    ("fig4.py", 228, '"recorded with\\nMEG and EEG"', '"MEG and EEG\\nsensor data"'),
    ("fig4.py", 294, '"listeners recorded with MEG and EEG."', '"listeners with MEG and EEG sensor data."'),
    ("figS10.py", 87, '"recorded with MEG and EEG"', '"MEG and EEG sensor data"'),
    ("figS10.py", 97, '"diamonds mark the listeners recorded with MEG and EEG."', '"diamonds mark the listeners with MEG and EEG sensor data."'),
    ("fig3.py", 275, "N = 6 listeners recorded with both systems;", "N = 6 listeners with MEG and EEG sensor data;"),
    ("prep_fig1.py", 89, '"the 6 listeners recorded with both systems (E1, E9, E10, E11, E13, E18)"',
     '"the 6 listeners with MEG and EEG sensor data (E1, E9, E10, E11, E13, E18)"'),
]
for fn, ln, a, b in EDITS:
    p = D / fn
    s = p.read_text(encoding="utf-8")
    assert s.count(a) == 1, (fn, a)
    lines = s.split("\n")
    assert a in lines[ln - 1], (fn, ln, lines[ln - 1])
    lines[ln - 1] = lines[ln - 1].replace(a, b)
    p.write_text("\n".join(lines), encoding="utf-8")
    print(fn, ln, "ok")
