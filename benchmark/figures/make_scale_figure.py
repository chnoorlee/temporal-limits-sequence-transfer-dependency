#!/usr/bin/env python3
"""Draw the ESM-2 representation-scale figure from its published input table."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

METHOD_COLOR = "#1f5a8a"
BASELINE_COLOR = "#c25b2a"
STATIC_COLOR = "#7b6ca8"
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8,
    "axes.titlesize": 9,
    "axes.labelsize": 8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": "#dddddd",
    "grid.linewidth": 0.5,
    "legend.frameon": False,
})

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--outdir", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)

    with (args.data_dir / "scale_plot_data.tsv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    if [r["size_m"] for r in rows] != ["8", "35", "150", "650"]:
        raise ValueError("Expected the four ESM-2 sizes in ascending order")
    x = np.arange(len(rows), dtype=float)
    labels = [row["size_m"] + "M" for row in rows]

    def values(column: str) -> np.ndarray:
        return np.asarray([float(row[column]) for row in rows], dtype=float)

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.95))
    fig.subplots_adjust(left=.09, right=.985, top=.87, bottom=.32, wspace=.30)
    ax = axes[0]
    method = values("adaptive_r2")
    baseline = values("baseline_r2")
    static = values("static_r2")
    ax.plot(x-.10, method, "o-", color=METHOD_COLOR, label="Adaptive ensemble", ms=4, lw=1.25)
    ax.plot(x, baseline, "s:", color=BASELINE_COLOR, label="Selected baseline", ms=4, lw=1.25)
    ax.plot(x+.10, static, "^--", color=STATIC_COLOR, label="Static ensemble", ms=4, lw=1.25)
    ax.set_xticks(x, labels)
    ax.set_xlabel("ESM-2 parameters")
    ax.set_ylabel(r"gene-mean $R^2$")
    ax.set_xlim(-.36, 3.36)
    ax.set_title("A   Gene-mean prediction", loc="left", fontweight="bold")
    ax.legend(fontsize=6.6, loc="upper center", bbox_to_anchor=(.50,-.38), ncol=2,
              columnspacing=.8, borderaxespad=0, handlelength=1.4)

    ax = axes[1]
    delta_base, low_base, high_base = (values(c) for c in ("delta_baseline", "low_baseline", "high_baseline"))
    delta_static, low_static, high_static = (values(c) for c in ("delta_static", "low_static", "high_static"))
    offset = 0.11
    ax.axhline(0, color="#444444", lw=0.8)
    ax.errorbar(x-offset, delta_base,
                yerr=[delta_base - low_base, high_base - delta_base],
                fmt="o-", color=METHOD_COLOR, capsize=3, ms=4,
                label="vs selected baseline")
    ax.errorbar(x+offset, delta_static,
                yerr=[delta_static - low_static, high_static - delta_static],
                fmt="^--", color=STATIC_COLOR, capsize=3, ms=3.5, lw=0.9,
                label="vs static ensemble")
    ax.set_xlim(-.36, 3.36)
    ax.set_xticks(x, labels)
    ax.set_xlabel("ESM-2 parameters")
    ax.set_ylabel(r"Adaptive minus comparator $R^2$")
    ax.set_title("B   Paired differences", loc="left", fontweight="bold")
    ax.legend(fontsize=6.6, loc="upper center", bbox_to_anchor=(.50,-.38), ncol=2,
              columnspacing=.8, borderaxespad=0, handlelength=1.4)
    fig.savefig(args.outdir / "fig6_scale.pdf")
    fig.savefig(args.outdir / "fig6_scale.png", dpi=300)
    print("wrote", args.outdir / "fig6_scale.pdf")


if __name__ == "__main__":
    main()
