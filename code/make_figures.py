"""Build the proposal figures from saved results.

Kept separate from the experiments so figures can be restyled without
re-running anything.  Sized to the LaTeX text width (6.3 in) so they embed
1:1 and the labels stay legible.

Every figure renders its provenance.  A results file whose provenance says
"synthetic" stops the build: reporting synthetic numbers as findings is the
specific failure this project already made once.

Run:  python code/make_figures.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
FIGURES = HERE / "figures"

INK = "#1f4e79"
ERR = "#7f9db9"
FLAG = "#b84f1e"
QUIET = "#6b7385"
ACCENT = "#2e7d5b"

WIDTH = 6.3

plt.rcParams.update(
    {
        "font.size": 8,
        "axes.labelsize": 8.5,
        "axes.titlesize": 9,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 7.5,
        "figure.dpi": 150,
    }
)


def load(name: str) -> dict | None:
    path = RESULTS / name
    if not path.exists():
        print(f"  ! {name} missing; skipping its figure", flush=True)
        return None
    with open(path) as fh:
        data = json.load(fh)
    provenance = str(data.get("provenance", ""))
    if "synthetic" in provenance.lower():
        raise SystemExit(
            f"REFUSING TO BUILD: {name} has provenance {provenance!r}. "
            "Synthetic numbers must not reach the write-up."
        )
    return data


def decimal_log_axis(ax, values) -> None:
    """Label a log axis with the actual sample sizes.

    Matplotlib's default minor tick labels on a short log range collide
    into an unreadable smear; the values we swept are the only labels
    worth showing.
    """
    from matplotlib.ticker import FixedLocator, NullFormatter, ScalarFormatter

    ax.set_xscale("log")
    ax.xaxis.set_major_locator(FixedLocator(list(values)))
    ax.xaxis.set_major_formatter(ScalarFormatter())
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.tick_params(axis="x", which="minor", length=0)


def save(fig, stem: str, provenance: str = "", reserve: float = 0.045) -> None:
    """Write the figure.  `reserve` is the fraction of height kept free at
    the bottom, for the provenance line and anything placed below the axes
    such as a shared legend."""
    FIGURES.mkdir(parents=True, exist_ok=True)
    if provenance:
        fig.text(0.005, 0.005, provenance, fontsize=6, color=QUIET, va="bottom")
        fig.tight_layout(pad=0.6, rect=(0, reserve, 1, 1))
        return _write(fig, stem)
    fig.tight_layout(pad=0.6)
    return _write(fig, stem)


def _write(fig, stem: str) -> None:
    for ext in ("pdf", "png"):
        fig.savefig(FIGURES / f"{stem}.{ext}", dpi=300)
    plt.close(fig)
    print(f"  wrote figures/{stem}.pdf", flush=True)


def figure_resolution_gap(p0: dict) -> None:
    """The opening figure: validated at one resolution, used at another."""
    order = [
        ("cell_type", "cell type\n(validation granularity)"),
        ("cell_type_x_tissue", "cell type x tissue\n(deployment granularity)"),
        ("cell_type_x_tissue_x_donor", "cell type x tissue x donor"),
    ]
    rows = [(label, p0["groupings"][key]) for key, label in order if key in p0["groupings"]]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(WIDTH, 2.7))

    labels = [label for label, _ in rows]
    medians = [row["median"] for _, row in rows]
    positions = np.arange(len(rows))

    ax1.barh(positions, medians, color=[INK, FLAG, QUIET][: len(rows)], height=0.6)
    ax1.set_yticks(positions)
    ax1.set_yticklabels(labels)
    ax1.invert_yaxis()
    ax1.set_xscale("log")
    ax1.set_xlabel("median cells per group")
    ax1.axvline(1025, linestyle="--", linewidth=1.2, color=ACCENT)
    # Sits in the empty gap between the lower two bars, left of the line:
    # anywhere below the bottom bar collides with the x tick labels.
    ax1.text(
        1025 * 0.88,
        1.5,
        "n = 2d+1 = 1025\n(exact correction needs this)",
        fontsize=6.8,
        color=ACCENT,
        va="center",
        ha="right",
    )
    for pos, median in zip(positions, medians):
        ax1.text(median * 1.15, pos, f"{median:,.0f}", va="center", fontsize=7.5)
    ax1.set_title("A.  Cells per group", loc="left", fontweight="bold")

    fractions = [row["frac_below"]["1025"] * 100 for _, row in rows]
    ax2.barh(positions, fractions, color=[INK, FLAG, QUIET][: len(rows)], height=0.6)
    ax2.set_yticks(positions)
    ax2.set_yticklabels([])
    ax2.invert_yaxis()
    ax2.set_xlim(0, 105)
    ax2.set_xlabel("% of groups below 1025 cells")
    for pos, frac in zip(positions, fractions):
        ax2.text(frac + 2, pos, f"{frac:.0f}%", va="center", fontsize=7.5)
    ax2.set_title(
        "B.  Below correctable threshold", loc="left", fontweight="bold"
    )

    save(fig, "fig1_resolution_gap", p0["provenance"])


def figure_floor(p1: dict, p2: dict | None) -> None:
    """The null floor against sample size and against dimension."""
    n_panels = 2 if p2 else 1
    fig, axes = plt.subplots(1, n_panels, figsize=(WIDTH, 2.7))
    axes = np.atleast_1d(axes)

    rows = p1["rows"]
    ns = np.array([r["n"] for r in rows], dtype=float)
    ys = np.array([r["mean"] for r in rows], dtype=float)
    es = np.array([r["std"] for r in rows], dtype=float)

    ax = axes[0]
    ax.errorbar(
        ns, ys, yerr=es, marker="o", markersize=4, linewidth=1.5,
        capsize=2.5, color=INK, ecolor=ERR,
    )
    decimal_log_axis(ax, ns)
    ax.set_yscale("log")
    ax.set_xlabel("cells per sample, $n$")
    ax.set_ylabel("scFID")
    ax.set_title(
        f"A.  Against sample size ($d={p1['embedding_dim']}$)",
        loc="left", fontweight="bold",
    )
    ax.grid(True, which="both", linewidth=0.4, alpha=0.35)
    # y = 0 cannot be drawn on a log axis, so state it instead.
    ax.annotate(
        f"true value $=0$ everywhere\nslope {p1['loglog_slope']:.2f} (theory $-1$)",
        xy=(0.04, 0.06), xycoords="axes fraction", fontsize=7.5, color=FLAG,
    )

    if p2:
        rows2 = p2["rows"]
        ds = np.array([r["d"] for r in rows2], dtype=float)
        ys2 = np.array([r["mean"] for r in rows2], dtype=float)
        es2 = np.array([r["std"] for r in rows2], dtype=float)
        deficient = np.array([r["rank_deficient"] for r in rows2])

        ax = axes[1]
        ax.errorbar(
            ds, ys2, yerr=es2, marker="o", markersize=4, linewidth=1.5,
            capsize=2.5, color=INK, ecolor=ERR, label="measured",
        )
        if deficient.any():
            ax.plot(
                ds[deficient], ys2[deficient], "s", markersize=8,
                markerfacecolor="none", markeredgecolor=FLAG,
                markeredgewidth=1.4, linestyle="none",
                label=r"$\Sigma$ rank-deficient",
            )
        ax.axvline(p2["n_cells_per_sample"], linestyle=":", linewidth=1.1, color=QUIET)
        decimal_log_axis(ax, ds)
        ax.set_yscale("log")
        ax.set_xlabel("embedding dimension, $d$")
        ax.set_ylabel("scFID")
        ax.set_title(
            f"B.  Against dimension ($n={p2['n_cells_per_sample']}$)",
            loc="left", fontweight="bold",
        )
        ax.grid(True, which="both", linewidth=0.4, alpha=0.35)
        ax.legend(frameon=False, loc="upper left")
        ax.annotate(
            f"effective dim. {p2['effective_dimension']:.0f}",
            xy=(0.04, 0.06), xycoords="axes fraction", fontsize=7.5, color=FLAG,
        )

    save(fig, "fig2_floor", p1["provenance"])


def figure_bias_spread(p3b: dict, p3: dict | None) -> None:
    """RQ1b: the floor does not cancel, and collapse can beat perfection."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(WIDTH, 2.7))

    rows = p3b["rows"]
    ns = np.array([r["n"] for r in rows], dtype=float)

    # Panel A: true-null generators at each n, showing their spread.
    for row in rows:
        nulls = [
            v["mean"] for k, v in row["per_generator"].items() if k.startswith("null_")
        ]
        ax1.plot(
            [row["n"]] * len(nulls), nulls, "o", markersize=4,
            color=INK, alpha=0.65,
        )
    collapsed = []
    for row in rows:
        value = row["per_generator"].get("collapse_0.25", {}).get("mean")
        if value is not None:
            collapsed.append((row["n"], value))
    if collapsed:
        cn, cv = zip(*collapsed)
        ax1.plot(
            cn, cv, "^-", markersize=5, linewidth=1.4, color=FLAG,
            label="mode-collapsed generator",
        )
    ax1.plot([], [], "o", color=INK, label="perfect generators (true distance 0)")

    # Shade the sample sizes where a corrupted generator actually outscores
    # every perfect one -- the claim the panel title makes.
    inverted = [r["n"] for r in rows if r.get("beats_perfect_generator")]
    if inverted:
        ax1.axvspan(
            min(inverted) * 0.88, max(inverted) * 1.14,
            color=FLAG, alpha=0.1, zorder=0,
        )
        ax1.annotate(
            "collapse scores\nbetter than perfect",
            xy=(0.04, 0.07), xycoords="axes fraction",
            fontsize=7, color=FLAG,
        )
    decimal_log_axis(ax1, ns)
    ax1.set_yscale("log")
    ax1.set_xlabel("cells per sample, $n$")
    ax1.set_ylabel("scFID")
    ax1.set_title("A.  Collapse can beat perfection", loc="left", fontweight="bold")
    ax1.grid(True, which="both", linewidth=0.4, alpha=0.35)
    # Opaque box: the swatches sit over the data region and a borderless
    # legend makes them read as stray points.
    ax1.legend(
        loc="upper right", fontsize=6.8, frameon=True, framealpha=1.0,
        edgecolor="none", facecolor="white",
    )

    # Panel B: the spread across true-null generators, which is the MRD.
    spreads = np.array([r["null_spread"] for r in rows], dtype=float)
    ax2.plot(ns, spreads, "o-", markersize=4, linewidth=1.5, color=INK)
    decimal_log_axis(ax2, ns)
    ax2.set_yscale("log")
    ax2.set_xlabel("cells per sample, $n$")
    ax2.set_ylabel("spread, identical generators")
    ax2.set_title(
        "B.  The floor does not cancel", loc="left", fontweight="bold"
    )
    ax2.grid(True, which="both", linewidth=0.4, alpha=0.35)
    ax2.annotate(
        "four generators, all with\ntrue distance exactly 0",
        xy=(0.04, 0.08), xycoords="axes fraction", fontsize=7.5, color=FLAG,
    )

    save(fig, "fig3_bias_spread", p3b["provenance"])


def figure_normalised(p3: dict) -> None:
    """The dimensionless ratio: floor as a fraction of biological signal."""
    rows = p3["rows"]
    if not rows:
        return
    ns = np.array([r["n"] for r in rows], dtype=float)
    ratios = np.array([r["normalised_floor"] for r in rows], dtype=float)

    fig, ax = plt.subplots(figsize=(WIDTH / 2, 2.5))
    ax.plot(ns, ratios * 100, "o-", markersize=4, linewidth=1.5, color=INK)
    decimal_log_axis(ax, ns)
    ax.set_yscale("log")
    ax.set_xlabel("cells per group, $n$")
    ax.set_ylabel("floor as % of between-group signal")
    ax.grid(True, which="both", linewidth=0.4, alpha=0.35)
    ax.set_title("Floor-normalised ratio", loc="left", fontweight="bold")
    save(fig, "fig4_normalised_floor", p3["provenance"])


def figure_dose(p4: dict, p1: dict | None = None) -> None:
    """Dose-response monotonicity at matched n.

    One panel per sample size, so the ten curves do not overplot, with the
    null floor at that same n drawn in.  The floor is the point of the
    figure: most of the height of every curve is estimator error, not dose.
    """
    curves = p4.get("curves", [])
    if not curves:
        return

    floors = {}
    if p1:
        floors = {row["n"]: row["mean"] for row in p1.get("rows", [])}

    sizes = sorted({entry["n"] for entry in curves})
    drugs = sorted({entry["drug"] for entry in curves})
    colours = plt.get_cmap("tab10").colors
    by_drug = {drug: colours[i % 10] for i, drug in enumerate(drugs)}

    doses = [row["dose"] for row in curves[0]["curve"]]
    tick_labels = [f"{float(d):g}" for d in doses]

    fig, axes = plt.subplots(
        1, len(sizes), figsize=(WIDTH, 2.5), sharex=True, sharey=True
    )
    axes = np.atleast_1d(axes)

    for ax, n in zip(axes, sizes):
        for entry in (e for e in curves if e["n"] == n):
            values = [row["scfid"] for row in entry["curve"]]
            ax.plot(
                range(len(values)), values, "o-", markersize=3.2, linewidth=1.2,
                color=by_drug[entry["drug"]], label=entry["drug"], alpha=0.9,
            )
        if n in floors:
            ax.axhline(
                floors[n], linestyle="--", linewidth=1.1, color="0.35", zorder=0
            )
            ax.text(
                len(doses) - 1, floors[n], " null floor ", fontsize=6,
                color="0.35", va="bottom", ha="right",
            )
        ax.set_xticks(range(len(doses)))
        ax.set_xticklabels(tick_labels)
        ax.set_xlabel("dose (nM)")
        ax.set_title(f"$n = {n}$ cells per dose", loc="left", fontsize=8.5)
        ax.grid(True, linewidth=0.4, alpha=0.3)
    axes[0].set_ylabel("scFID to vehicle")
    axes[0].set_ylim(bottom=0)

    handles = [
        plt.Line2D([], [], color=by_drug[d], marker="o", markersize=3.2,
                   linewidth=1.2, label=d)
        for d in drugs
    ]
    fig.legend(
        handles=handles, frameon=False, fontsize=6.5, ncol=len(drugs),
        loc="lower center", bbox_to_anchor=(0.5, 0.055),
    )
    save(fig, "fig5_dose_response", p4["provenance"], reserve=0.17)


def main() -> int:
    print("building figures ...", flush=True)
    p0 = load("p0_condition_counts.json")
    p1 = load("p1_floor_vs_n.json")
    p2 = load("p2_floor_vs_dim.json")
    p3 = load("p3_normalised_floor.json")
    p3b = load("p3b_bias_spread.json")
    p4 = load("p4_dose_response.json")

    if p0:
        figure_resolution_gap(p0)
    if p1:
        figure_floor(p1, p2)
    if p3b:
        figure_bias_spread(p3b, p3)
    if p3:
        figure_normalised(p3)
    if p4:
        figure_dose(p4, p1)

    print("done.", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
