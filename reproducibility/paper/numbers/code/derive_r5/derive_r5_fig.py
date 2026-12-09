#!/usr/bin/env python3
"""derive_r5_fig.py -- EXEC-PIPE 2026-12-09, registry batch R5 (E6/E7 MEG extension). The two R3 derivations of the Fig 1
example listener, applied unchanged to the N = 14 figure stage: the functions fig1b_example and dvc18 of
derive_r3/derive_r3_local.py are called as they are, with only their input locations pointed at the local mirror of
figures/v4/panels_m14 (module globals FIGV and FIGC) and the example file name following the DV-C18 winner of the
N = 14 run. Writes derived_r5/fig1b_example_m14.json and derived_r5/dvc18_m14.json (same layout as derived_r3).
Usage: python3 -I -B derive_r5_fig.py"""
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "derive_r3"))
import derive_r3_local as D  # noqa: E402

ROOT = D.ROOT
P14 = ROOT / "v4" / "results_remote" / "v4" / "mirror_m14" / "figures" / "v4" / "panels_m14"
OUT = ROOT / "v4" / "local_integrity" / "derived_r5"


class _FigV:
    """FIGV / 'Fig1' / 'C2C6_example_E13.npz' (the literal of fig1b_example) resolves to the winner's file."""

    def __init__(self, base, winner):
        self.base, self.winner = Path(base), winner

    def __truediv__(self, part):
        return _Sub(self.base / part, self.winner)


class _Sub:
    def __init__(self, p, winner):
        self.p, self.winner = p, winner

    def __truediv__(self, name):
        if name == "C2C6_example_E13.npz":
            name = f"C2C6_example_{self.winner}.npz"
        return self.p / name


def main():
    winner = json.loads((P14 / "Fig1" / "dvc18_example_listener.json").read_text())["winner"]
    D.FIGV = P14                       # dvc18(): FIGV / "Fig1" / "dvc18_example_listener.json"
    jobs = [("dvc18_m14", D.dvc18)]
    me = Path(__file__).resolve()
    for name, fn in jobs + [("fig1b_example_m14", D.fig1b_example)]:
        if name == "fig1b_example_m14":
            D.FIGV = _FigV(P14, winner)
            D.FIGC = P14 / "Fig1"      # the copy that wrote the npz (its md5 is checked against the npz provenance)
        t0 = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        r = D.Run()
        res = fn(r)
        res = {"what": fn.__doc__.split("\n")[0].strip() + " (N = 14 figure stage)", "rule": " ".join(fn.__doc__.split()),
               "winner_file": f"C2C6_example_{winner}.npz", "values": res,
               "provenance": {"script": D.rel(me), "script_md5": D.md5(me), "r3_functions_from": D.rel(Path(D.__file__)),
                              "r3_functions_md5": D.md5(Path(D.__file__)), "npy_reader": D.rel(HERE.parent / "derive_r3" / "r3_npy.py"),
                              "npy_reader_md5": D.md5(HERE.parent / "derive_r3" / "r3_npy.py"),
                              "inputs_md5": dict(sorted(r.inputs.items())), "start_utc": t0,
                              "end_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}}
        p = OUT / f"{name}.json"
        p.write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        print(name, D.md5(p), json.dumps(res["values"])[:200])


if __name__ == "__main__":
    main()
