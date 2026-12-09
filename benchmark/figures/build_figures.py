"""Render Figures 2 and 4 from the accompanying tab-separated source data."""
import csv
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.ticker import MultipleLocator, StrMethodFormatter

OUT = Path(__file__).resolve().parent

INK = "#152c39"
MUTED = "#445762"
GRID = "#dfe7ea"
TEAL = "#167c80"
ORANGE = "#d26834"
PLUM = "#514984"

def read_plot_data(name, integer_fields, float_fields):
    with (OUT / name).open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    for row in rows:
        for key in integer_fields:
            row[key] = int(row[key])
        for key in float_fields:
            if row[key]:
                row[key] = float(row[key])
    return rows


def stamp_figure(fig, title, subtitle):
    fig.text(0.04, 0.961, title, fontsize=19, color=INK, weight="bold", va="top")
    fig.text(0.04, 0.915, subtitle, fontsize=10, color=MUTED, va="top")


def bench_axis(ax, title, subtitle, xlabel, step):
    ax.set_title(title, loc="left", pad=36, color=INK, fontsize=13, weight="bold")
    ax.text(0, 1.058, subtitle, transform=ax.transAxes, color=MUTED, fontsize=9)
    ax.set_xlabel(xlabel, labelpad=6)
    ax.xaxis.set_major_locator(MultipleLocator(step))
    ax.xaxis.set_major_formatter(StrMethodFormatter("{x:.2f}"))
    ax.grid(axis="x", color=GRID, linewidth=0.85)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0, pad=7)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(GRID)


def plot_intervals(ax, rows, color):
    for index, row in enumerate(rows):
        estimate = row["delta_r2"]
        ax.errorbar(
            estimate, index,
            xerr=[[estimate - row["ci95_lower"]], [row["ci95_upper"] - estimate]],
            fmt="o", color=color, markersize=5.2, linewidth=1.6, capsize=3, zorder=3,
        )
    ax.axvline(0, color=MUTED, linewidth=1, linestyle=(0, (4, 3)), zorder=2)


def benchmark():
    rows = read_plot_data(
        "benchmark_plot_data.tsv", ("n_genes", "n_components"),
        ("r2_component", "r2_random", "delta_r2", "ci95_lower", "ci95_upper"),
    )
    rows_a, rows_b, rows_c, rows_d = ([row for row in rows if row["panel"] == panel] for panel in "ABCD")
    split_counts = rows_a[0]
    match_counts = rows_c[0]
    fig, axs = plt.subplots(2, 2, figsize=(13.5, 8.6))
    fig.subplots_adjust(left=0.216, right=0.957, top=0.785, bottom=0.129, hspace=0.89, wspace=0.63)
    stamp_figure(
        fig, "Gene-mean prediction under different split and feature choices",
        "DepMap 24Q4 · 1,103 cell models · gene-mean Chronos score",
    )
    a, b, c, d = axs.flat
    split_sizes = f"{split_counts['n_genes']:,} genes · {split_counts['n_components']:,} sequence components"
    matched_sizes = f"{match_counts['n_genes']:,} genes · {match_counts['n_components']:,} sequence components"
    bench_axis(a, "A   Split sensitivity", split_sizes, "Absolute out-of-fold R²", 0.10)
    bench_axis(b, "B   Matched split differences", "Rows aligned with panel A", "Random minus component R²", 0.01)
    bench_axis(c, "C   Matched representation comparison", matched_sizes, "Component-disjoint out-of-fold R²", 0.10)
    bench_axis(d, "D   Matched representation differences", "Common Ridge model and gene set in panel C", "Paired difference in R²", 0.10)

    for index, row in enumerate(rows_a):
        component = row["r2_component"]
        random = row["r2_random"]
        a.hlines(index, component, random, linewidth=2, color="#82949a")
        a.scatter(component, index, s=33, color=TEAL, linewidths=0, zorder=3)
        a.scatter(random, index, s=45, color=ORANGE, marker="D", linewidths=0, zorder=3)
    a.scatter([], [], s=33, color=TEAL, label="Component-disjoint")
    a.scatter([], [], s=40, color=ORANGE, marker="D", label="Random gene")
    a.legend(
        loc="upper left", bbox_to_anchor=(0, -0.26), frameon=False,
        ncol=2, fontsize=9, handletextpad=0.2, borderaxespad=0,
    )
    a.set_yticks(range(len(rows_a)), [row["display_label"] for row in rows_a])
    a.set_ylim(len(rows_a) - 0.45, -0.55)
    a.set_xlim(0, 0.405)

    plot_intervals(b, rows_b, PLUM)
    b.set_yticks(range(len(rows_b)), [])
    b.set_ylim(a.get_ylim())
    b.set_xlim(-0.003, 0.041)

    for index, row in enumerate(rows_c):
        score = row["r2_component"]
        c.hlines(index, 0, score, linewidth=1.1, color=GRID)
        c.scatter(score, index, s=40, color=TEAL, linewidths=0, zorder=3)
    c.set_yticks(range(len(rows_c)), [row["display_label"] for row in rows_c])
    c.set_ylim(len(rows_c) - 0.42, -0.58)
    c.set_xlim(a.get_xlim())

    plot_intervals(d, rows_d, PLUM)
    d.set_yticks(range(len(rows_d)), [row["display_label"] for row in rows_d])
    d.set_ylim(len(rows_d) - 0.45, -0.55)
    d.set_xlim(-0.012, 0.325)
    fig.text(
        0.04, 0.072,
        "Absolute R² is shown as a point estimate. Differences use paired 95% intervals from 5,000 sequence-component bootstrap draws.\n"
        "Panels A–B and C–D use separate cohorts and fits. In panel D, composition includes dipeptides, amino-acid composition and length.\n"
        "The 8M recipes with and without composition in panel A use different feature preprocessing.",
        fontsize=9, color=MUTED, linespacing=1.4, va="top",
    )
    save(fig, "benchmark")


def go_plot():
    rows = read_plot_data(
        "go_s10_plot_data.tsv", ("selected_with_term", "selected_total"),
        ("signed_log2_odds_ratio", "neg_log10_bh_q"),
    )
    fig, axes = plt.subplots(1, 2, figsize=(16.3, 9.3))
    fig.subplots_adjust(left=0.236, right=0.965, top=0.798, bottom=0.224, wspace=1.03)
    stamp_figure(
        fig, "GO biological processes in the largest gene-mean errors",
        "DepMap 24Q4 · 17,768 residuals · 15,898 genes with GO BP annotation · 30 entries from Table S10",
    )
    cmap = LinearSegmentedColormap.from_list("q_value", ["#8eabb8", "#408786", "#51417e"])
    scaled_q = Normalize(0, 38)
    collections = []
    axis_specs = (
        ("underpredicted", "A   Negative residuals", "Stronger predicted dependency", (-6.25, 0.1)),
        ("overpredicted", "B   Positive residuals", "Weaker predicted dependency", (-0.1, 6.25)),
    )
    for ax, (key, title, description, xlim) in zip(axes, axis_specs):
        terms = [row for row in rows if row["tail"] == key]
        assert len({row["selected_total"] for row in terms}) == 1
        annotated = terms[0]["selected_total"]
        ax.set_title(title, loc="left", pad=31, color=INK, fontsize=13, weight="bold")
        ax.text(
            0, 1.037, f"{description}  ·  {annotated}/500 annotated",
            transform=ax.transAxes, color=MUTED, fontsize=9.5,
        )
        for index in range(0, len(terms), 2):
            ax.axhspan(index - 0.5, index + 0.5, color="#f1f5f6", alpha=0.75, zorder=0)
        dots = ax.scatter(
            [row["signed_log2_odds_ratio"] for row in terms],
            range(len(terms)),
            s=[4.4 * row["selected_with_term"] for row in terms],
            c=[row["neg_log10_bh_q"] for row in terms],
            cmap=cmap, norm=scaled_q, edgecolors=INK, linewidths=0.55, zorder=3,
        )
        collections.append(dots)
        ax.axvline(0, color=MUTED, linewidth=1, linestyle=(0, (4, 3)))
        ax.set_xlim(xlim)
        ax.set_ylim(len(terms) - 0.46, -0.54)
        ax.set_yticks(
            range(len(terms)), [textwrap.fill(row["go_name"], width=43) for row in terms],
            fontsize=9.1,
        )
        ax.tick_params(axis="y", length=0, pad=8)
        ax.xaxis.set_major_locator(MultipleLocator(2))
        ax.set_xlabel("Signed log₂(odds ratio)", labelpad=8)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)

    cax = fig.add_axes([0.247, 0.121, 0.178, 0.015])
    colorbar = fig.colorbar(collections[0], cax=cax, orientation="horizontal", ticks=[0, 10, 20, 30, 38])
    colorbar.outline.set_visible(False)
    colorbar.ax.tick_params(length=2, color=MUTED, labelsize=8)
    fig.text(0.234, 0.129, "−log₁₀(BH q)", color=MUTED, fontsize=9, ha="right", va="center")
    hits = [5, 20, 50]
    handles = [
        axes[0].scatter([], [], s=4.4 * hit, color="#8eabb8", edgecolor=INK, linewidths=0.55)
        for hit in hits
    ]
    fig.legend(
        handles, [str(hit) for hit in hits], title="Annotated tail genes with term",
        frameon=False, loc="center", bbox_to_anchor=(0.768, 0.131), ncol=3, fontsize=9,
        title_fontsize=9, handletextpad=0.3, columnspacing=1.8,
    )
    fig.text(
        0.04, 0.069,
        "Residual = predicted minus observed Chronos. The sign marks the residual tail. Odds ratios compare that tail with other annotated genes.\n"
        "One-sided Fisher enrichment. Benjamini–Hochberg adjustment was applied within each tail across all eligible tested terms before Table S10 selection.",
        fontsize=9, color=MUTED, linespacing=1.45, va="top",
    )
    save(fig, "go_bp")


def save(fig, stem):
    for extension in ("pdf", "png"):
        fig.savefig(OUT / f"{stem}.{extension}", dpi=220, facecolor="white")
    plt.close(fig)


def main():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9.5, "text.color": INK,
        "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": INK, "pdf.fonttype": 42,
    })
    benchmark()
    go_plot()


if __name__ == "__main__":
    main()
