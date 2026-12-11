"""Draw the study design from the sequence, split and cohort definitions."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle


def draw(outdir):
    ink, teal, ochre = "#173342", "#116C70", "#995232"
    fig, ax = plt.subplots(figsize=(7.5, 3.02))
    fig.subplots_adjust(left=.005, right=.995, bottom=.015, top=.99)
    ax.set(xlim=(0, 12), ylim=(0, 5.1))
    ax.axis("off")

    def card(x, y, w, h, heading, body, accent, tone):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.01,rounding_size=0.06",
                                    ec="#B8C9CE", fc=tone, lw=.65))
        ax.add_patch(Rectangle((x+.15, y+h-.38), .053, .22, ec="none", fc=accent))
        ax.text(x+.28, y+h-.14, heading, fontsize=8.6, fontweight="bold", color=accent, va="top")
        ax.text(x+.28, y+h-.57, body, fontsize=7.65, color=ink, va="top", linespacing=1.36)

    def arrow(points):
        for (x, y), (x2, y2) in zip(points[:-2], points[1:-1]):
            ax.plot((x, x2), (y, y2), lw=.95, color="#546C76")
        ax.add_patch(FancyArrowPatch(points[-2], points[-1], arrowstyle="-|>",
                                     mutation_scale=9, color="#546C76", lw=.95, shrinkA=0, shrinkB=0))

    card(.10, 3.04, 3.70, 1.91, "Canonical proteins",
         "UniProt sequences for 17,768 genes\nMMseqs2 connected components\n30% identity, 80% coverage both ways", ink, "#F0F4F5")
    card(4.16, 3.04, 3.70, 1.91, "Gene representations",
         "Composition, length and Pfam domains\nFrozen ESM-2 (8M–650M)\nFrozen ProtT5-XL-U50", teal, "#EFF7F6")
    card(8.22, 3.04, 3.68, 1.91, "Prediction models",
         "Ridge and two-layer neural heads\nNearest neighbours and ensembles\nCell covariates for residual prediction", ink, "#F0F4F5")
    arrow([(3.81, 4.02), (4.12, 4.02)])
    arrow([(7.87, 4.02), (8.18, 4.02)])
    arrow([(10.08, 3.02), (10.08, 2.66), (2.98, 2.66), (2.98, 2.33)])

    card(.10, .17, 5.70, 2.10, "24Q4  |  Held-out genes",
         "1,103 development cell models\nFive outer component folds with inner model selection\nCompare gene means, cell residuals and random splits",
         teal, "#EFF7F6")
    card(6.19, .17, 5.71, 2.10, "26Q3  |  Later cell-model cohort",
         "Fixed predictions for previously evaluated genes\n258 models outside development, including 183 absent\nfrom 24Q4 gene effects. Score the new cohort means.",
         ochre, "#FAF3EE")
    arrow([(5.81, 1.20), (6.15, 1.20)])
    for ext in ("pdf", "png"):
        fig.savefig(outdir / f"fig1_design.{ext}", dpi=320, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    plt.rcParams.update({"pdf.fonttype": 42, "font.family": "DejaVu Sans"})
    draw(Path(__file__).resolve().parent)

