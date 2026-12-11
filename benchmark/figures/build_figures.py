"""Render Figures 2 and 4 from the accompanying tab-separated source data."""
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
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
    match_counts = rows_c[0]
    fig, axs = plt.subplots(2, 2, figsize=(13.5, 9.3))
    fig.subplots_adjust(left=0.216, right=0.957, top=0.785, bottom=0.129, hspace=0.89, wspace=0.63)
    stamp_figure(
        fig, "Gene-mean prediction under different split and feature choices",
        "DepMap 24Q4 · 1,103 cell models · gene-mean Chronos score",
    )
    a, b, c, d = axs.flat
    split_sizes = "17,768 genes for ESM-2 and composition · 17,765 for ProtT5"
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
    a.set_xlim(0, 0.50)

    plot_intervals(b, rows_b, PLUM)
    b.set_yticks(range(len(rows_b)), [])
    b.set_ylim(a.get_ylim())
    b.set_xlim(-0.003, 0.055)

    for index, row in enumerate(rows_c):
        score = row["r2_component"]
        c.hlines(index, 0, score, linewidth=1.1, color=GRID)
        c.scatter(score, index, s=40, color=TEAL, linewidths=0, zorder=3)
    c.set_yticks(range(len(rows_c)), [row["display_label"] for row in rows_c])
    c.set_ylim(len(rows_c) - 0.42, -0.58)
    c.set_xlim(0, 0.405)

    plot_intervals(d, rows_d, PLUM)
    d.set_yticks(range(len(rows_d)), [row["display_label"] for row in rows_d])
    d.set_ylim(len(rows_d) - 0.45, -0.55)
    d.set_xlim(-0.012, 0.325)
    fig.text(
        0.04, 0.072,
        "Absolute R² is shown as a point estimate. Differences use paired 95% intervals from 5,000 sequence-component bootstrap draws.\n"
        "Panels C–D compare Ridge on the same 17,765 genes. Composition includes dipeptides, amino-acid composition and length.\n"
        "The 8M recipes with and without composition in panel A use different feature preprocessing.",
        fontsize=9, color=MUTED, linespacing=1.4, va="top",
    )
    save(fig, "benchmark")


def go_plot():
    with (OUT / "go_matched_plot_data.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    styles = [("8M three-base", TEAL, "o"), ("ProtT5 MLP", PLUM, "D")]
    fig = plt.figure(figsize=(7.75, 4.85))
    fig.subplots_adjust(left=.30, right=.98, bottom=.12, top=.90, hspace=.60, wspace=.10)
    grid = fig.add_gridspec(2, 2, width_ratios=[1.15, 1.12])
    for panel, (direction, heading) in enumerate([
        ("negative", "A   Stronger predicted dependency"),
        ("positive", "B   Weaker predicted dependency"),
    ]):
        panel_rows = [row for row in rows if row["direction"] == direction]
        terms = list(dict.fromkeys(row["go_id"] for row in panel_rows))
        lookup = {(row["go_id"], row["model"]): row for row in panel_rows}
        ax = fig.add_subplot(grid[panel, 0])
        table = fig.add_subplot(grid[panel, 1])
        fig.text(.035, ax.get_position().y1+.041, heading, fontsize=10.5,
                 weight="bold", color=INK, va="bottom")
        positions = list(range(len(terms)))
        n_by_model = {}
        for j, (model, color, marker) in enumerate(styles):
            n_by_model[model], = {int(r["selected_total"]) for r in panel_rows if r["model"] == model}
            for y, term in enumerate(terms):
                r = lookup[(term, model)]
                q = float(r["q_value"])
                y_point = y + (j-.5)*.36
                ax.scatter(float(r["odds_ratio"]), y_point, marker=marker, s=27,
                           facecolor=color if q < .05 else "white", edgecolor=color,
                           linewidth=1.1, zorder=3)
                table.text(.025+.50*j, y, f"{r['selected_with_term']:>2}   {q:.1e}" if q < .01
                           else f"{r['selected_with_term']:>2}   {q:.3f}",
                           fontsize=7.3, color=INK, va="center", family="DejaVu Sans Mono")
            table.text(.025+.50*j, 1.035, f"{model}\n$n$ / {n_by_model[model]}     BH $q$",
                       transform=table.transAxes, fontsize=7.25, color=color, weight="bold",
                       ha="left", va="bottom", linespacing=1.12)
        for axis in (ax, table):
            axis.set_ylim(len(terms)-.45, -.55)
            for y in positions[::2]:
                axis.axhspan(y-.46, y+.46, color="#F1F5F6", lw=0, zorder=0)
        ax.set_xscale("log", base=2)
        ax.set_xlim(.85, 58)
        ax.set_xticks([1, 2, 4, 8, 16, 32], ["1", "2", "4", "8", "16", "32"])
        ax.set_yticks(positions, [lookup[(term, styles[0][0])]["go_name"] for term in terms],
                      fontsize=7.7)
        ax.tick_params(axis="y", pad=10, length=0)
        ax.tick_params(axis="x", labelsize=7, pad=2, length=2)
        ax.grid(axis="x", color=GRID, lw=.6)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
        table.set_xlim(0, 1)
        table.axis("off")
        if panel == 1:
            ax.set_xlabel("Enrichment odds ratio (log scale)", fontsize=8)
    from matplotlib.lines import Line2D
    keys = [Line2D([], [], marker=marker, lw=0, color=color, label=name, markersize=5)
            for name, color, marker in styles]
    keys.append(Line2D([], [], marker="D", lw=0, color=PLUM, markerfacecolor="white",
                       label="Open symbol, BH q ≥ 0.05", markersize=5))
    fig.legend(handles=keys, loc="lower center", bbox_to_anchor=(.5, -.004), ncol=3,
               frameon=False, fontsize=7.2, columnspacing=1.4, handletextpad=.25)
    save(fig, "go_bp")


def save(fig, stem):
    for extension in ("pdf", "png"):
        fig.savefig(OUT / f"{stem}.{extension}", dpi=320, facecolor="white")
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
