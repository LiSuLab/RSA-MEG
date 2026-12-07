"""Contact sheet of every rendered figure (main Figs 1-6, Supplementary S1-S7) for the layout check.
Reads the PNGs in figures/out/ and tiles them; no data values are involved."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.image as mpimg  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

import figlib as FL  # noqa: E402

STEMS = [f"Fig{i}" for i in range(1, 7)] + [f"FigS{i}" for i in range(1, 8)]
LAYOUT = {"ncol": 4, "tile_in": 6.0, "dpi": 110, "pad": 0.25}


def main():
    FL.style()
    n = len(STEMS)
    nrow = -(-n // LAYOUT["ncol"])
    fig, axes = plt.subplots(nrow, LAYOUT["ncol"], figsize=(LAYOUT["ncol"] * LAYOUT["tile_in"], nrow * LAYOUT["tile_in"]))
    for ax in axes.ravel():
        ax.axis("off")
    for ax, stem in zip(axes.ravel(), STEMS):
        img = mpimg.imread(FL.OUT / f"{stem}.png")
        ax.imshow(img, interpolation="antialiased")
        ax.set_title(stem, fontsize=FL.STYLE["fs_letter"], fontweight="bold")
        ax.axis("on")
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_edgecolor(FL.STYLE["hair"])
    fig.tight_layout(pad=LAYOUT["pad"])
    out = FL.OUT / "contact_sheet.png"
    fig.savefig(out, dpi=LAYOUT["dpi"])
    print("contact sheet", out, FL.md5(out))


if __name__ == "__main__":
    main()
