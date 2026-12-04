"""Scored results, markdown/CSV reports and the Pareto plot."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, cast

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from gec_scorer import ScoreResult
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.text import Annotation, Text
from matplotlib.ticker import FuncFormatter, LogLocator, NullLocator
from matplotlib.transforms import Bbox

from gec_benchmark.datasets import Dataset
from gec_benchmark.tuning import TunedParams


@dataclass(frozen=True)
class ModelResult:
    name: str
    params: TunedParams
    scores: dict[str, ScoreResult]
    tokens_per_second: float

    def f05(self, dataset: str) -> float:
        return self.scores[dataset].f_beta

    @property
    def mean_f05(self) -> float:
        return sum(result.f_beta for result in self.scores.values()) / len(self.scores)


def percent(value: float) -> str:
    return f"{value * 100:.2f}"


def pareto_frontier(results: list[ModelResult], dataset: Dataset) -> list[ModelResult]:
    """Checkpoints no other one beats on F0.5 and throughput at once."""

    def axes(result: ModelResult) -> tuple[float, float]:
        return result.f05(dataset.name), result.tokens_per_second

    frontier = []
    for candidate in results:
        candidate_f05, candidate_speed = axes(candidate)
        dominated = False
        for other in results:
            if other is candidate:
                continue
            other_f05, other_speed = axes(other)
            if (
                other_f05 >= candidate_f05
                and other_speed >= candidate_speed
                and (other_f05 > candidate_f05 or other_speed > candidate_speed)
            ):
                dominated = True
                break
        if not dominated:
            frontier.append(candidate)
    return frontier


def markdown_table(results: list[ModelResult], datasets: tuple[Dataset, ...]) -> str:
    header = ["checkpoint", "tok/s"]
    for dataset in datasets:
        header += [
            f"{dataset.name} P",
            f"{dataset.name} R",
            f"{dataset.name} F0.5",
        ]

    lines = [
        "| " + " | ".join(header) + " |",
        "| --- |" + " ---: |" * (len(header) - 1),
    ]
    for result in results:
        cells = [result.name, f"{result.tokens_per_second:.0f}"]
        for dataset in datasets:
            metrics = result.scores[dataset.name]
            cells += [
                percent(metrics.precision),
                percent(metrics.recall),
                percent(metrics.f_beta),
            ]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def tuning_table(results: list[ModelResult]) -> str:
    lines = [
        "| model | keep_confidence | min_error_prob | tuning F0.5 |",
        "| --- | ---: | ---: | ---: |",
    ]
    for result in results:
        params = result.params
        lines.append(
            f"| {result.name} | {params.keep_confidence:.2f} "
            f"| {params.min_error_prob:.2f} | {percent(params.f05)} |"
        )
    return "\n".join(lines)


def render_markdown(
    results: list[ModelResult],
    frontiers: dict[str, list[ModelResult]],
    datasets: tuple[Dataset, ...],
    tuning_data: str,
    speed_note: str,
) -> str:
    metrics = ", ".join(f"{dataset.name} ({dataset.metric})" for dataset in datasets)
    lines = [
        "# GEC tagger benchmark",
        "",
        f"Precision, recall and F0.5 in percent, scored with {metrics}.",
        "",
        f"Thresholds were tuned per checkpoint on {tuning_data} and reused unchanged.",
    ]
    if tuning_data in {dataset.name for dataset in datasets}:
        lines.append(f"{tuning_data} F0.5 is tuned in-sample.")
    lines += [
        "",
        speed_note,
        "",
        markdown_table(results, datasets),
        "",
        "## Tuned inference parameters",
        "",
        tuning_table(results),
        "",
        "## Pareto frontier",
        "",
        "Checkpoints no other one beats on F0.5 without being slower:",
        "",
    ]
    for dataset in datasets:
        lines += [f"**{dataset.name}** ({dataset.metric})", ""]
        for result in frontiers[dataset.name]:
            lines.append(
                f"- {result.name}: {percent(result.f05(dataset.name))} "
                f"at {result.tokens_per_second:.0f} tokens/s"
            )
        lines.append("")
    return "\n".join(lines).rstrip("\n") + "\n"


def write_csv(
    results: list[ModelResult], path: Path, datasets: tuple[Dataset, ...]
) -> None:
    header = [
        "model",
        "keep_confidence",
        "min_error_prob",
        "tuning_f0.5",
        "tokens_per_second",
    ]
    for dataset in datasets:
        header += [
            f"{dataset.name}_precision",
            f"{dataset.name}_recall",
            f"{dataset.name}_f0.5",
        ]

    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        for result in results:
            row = [
                result.name,
                f"{result.params.keep_confidence:.2f}",
                f"{result.params.min_error_prob:.2f}",
                f"{result.params.f05:.6f}",
                f"{result.tokens_per_second:.2f}",
            ]
            for dataset in datasets:
                metrics = result.scores[dataset.name]
                row += [
                    f"{metrics.precision:.6f}",
                    f"{metrics.recall:.6f}",
                    f"{metrics.f_beta:.6f}",
                ]
            writer.writerow(row)


PLOT_STYLE: dict[Any, Any] = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Roboto", "Inter", "Helvetica Neue", "Arial", "DejaVu Sans"],
    "font.size": 11,
    "axes.edgecolor": "#b8c0cc",
    "axes.labelcolor": "#212529",
    "axes.labelsize": 12,
    "axes.linewidth": 1.1,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titlecolor": "#111827",
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "figure.dpi": 200,
    "legend.fontsize": 10.5,
    "xtick.color": "#b8c0cc",
    "xtick.labelcolor": "#374151",
    "xtick.labelsize": 11,
    "ytick.color": "#b8c0cc",
    "ytick.labelcolor": "#374151",
    "ytick.labelsize": 11,
}

FRONTIER_COLOR = "#0e6b63"
DOMINATED_COLOR = "#9ca3af"
GRID_COLOR = "#f3f4f6"
LABEL_COLOR = "#1f2937"
LEADER_COLOR = "#9ca3af"

HorizontalAlignment = Literal["left", "center", "right"]
VerticalAlignment = Literal["bottom", "top", "center"]

LABEL_RADII = (16, 32)
LABEL_DIRECTIONS: tuple[tuple[int, float, VerticalAlignment], ...] = (
    (1, 0.75, "bottom"),
    (-1, 0.75, "bottom"),
    (1, -0.85, "top"),
    (-1, -0.85, "top"),
    (1, 0.1, "center"),
    (-1, 0.1, "center"),
)
LABEL_OFFSETS: tuple[tuple[int, int, HorizontalAlignment, VerticalAlignment], ...] = (
    tuple(
        (
            round(side * radius),
            round(height * radius),
            "left" if side > 0 else "right",
            vertical_alignment,
        )
        for radius in LABEL_RADII
        for side, height, vertical_alignment in LABEL_DIRECTIONS
    )
)


def place_labels(ax: Axes, annotations: list[Annotation]) -> None:
    figure = ax.figure
    figure.canvas.draw()
    renderer = cast(FigureCanvasAgg, figure.canvas).get_renderer()
    bounds = ax.bbox.padded(-2)

    points = [ax.transData.transform(annotation.xy) for annotation in annotations]
    markers = [Bbox.from_extents(x - 9, y - 9, x + 9, y + 9) for x, y in points]

    def text_box(annotation: Annotation) -> Bbox:
        return Text.get_window_extent(annotation, renderer).padded(1)

    placed: list[Bbox] = []
    for index, annotation in enumerate(annotations):
        blockers = [box for other, box in enumerate(markers) if other != index]
        for dx, dy, alignment, vertical_alignment in LABEL_OFFSETS:
            annotation.set_position((dx, dy))
            annotation.set_horizontalalignment(alignment)
            annotation.set_verticalalignment(vertical_alignment)
            box = text_box(annotation)
            if (
                bounds.x0 <= box.x0
                and box.x1 <= bounds.x1
                and bounds.y0 <= box.y0
                and box.y1 <= bounds.y1
                and not any(box.overlaps(other) for other in placed + blockers)
            ):
                break
        else:
            dx, dy, alignment, vertical_alignment = LABEL_OFFSETS[0]
            annotation.set_position((dx, dy))
            annotation.set_horizontalalignment(alignment)
            annotation.set_verticalalignment(vertical_alignment)
        placed.append(text_box(annotation))


def plot_pareto(
    results: list[ModelResult],
    frontier: list[ModelResult],
    dataset: Dataset,
    path: Path,
) -> None:
    frontier_names = {result.name for result in frontier}
    optimal = [result for result in results if result.name in frontier_names]
    dominated = [result for result in results if result.name not in frontier_names]
    line = sorted(optimal, key=lambda result: result.tokens_per_second)

    def speeds(group: list[ModelResult]) -> list[float]:
        return [result.tokens_per_second for result in group]

    def scores(group: list[ModelResult]) -> list[float]:
        return [result.f05(dataset.name) * 100 for result in group]

    with plt.rc_context(PLOT_STYLE):
        fig, ax = plt.subplots(figsize=(6.2, 3.5))
        ax.set_axisbelow(True)
        ax.grid(color=GRID_COLOR, linewidth=1.0)
        ax.tick_params(length=3, pad=5)

        ax.scatter(
            speeds(dominated),
            scores(dominated),
            s=50,
            facecolor="white",
            edgecolor=DOMINATED_COLOR,
            linewidth=1.3,
            zorder=3,
            label="dominated",
        )
        ax.plot(
            speeds(line),
            scores(line),
            color=FRONTIER_COLOR,
            linewidth=2.0,
            alpha=0.65,
            solid_capstyle="round",
            solid_joinstyle="round",
            marker="o",
            markersize=8,
            markerfacecolor=FRONTIER_COLOR,
            markeredgecolor="white",
            markeredgewidth=1.4,
            zorder=4,
            label="Pareto frontier",
        )

        ax.set_xscale("log")
        ax.xaxis.set_major_locator(
            LogLocator(base=10, subs=(1.0, 2.0, 5.0), numticks=10)
        )
        ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:,.0f}"))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.margins(x=0.10, y=0.12)
        ax.set_xlabel("Inference throughput (tokens/s, log scale)", labelpad=6)
        ax.set_ylabel(r"Correction accuracy $F_{0.5}$ (%)", labelpad=6)

        ax.set_title(
            f"{dataset.name.upper()} Benchmark",
            loc="left",
            pad=10,
        )

        annotations = []
        for result in sorted(results, key=lambda result: -result.f05(dataset.name)):
            is_frontier = result.name in frontier_names

            ann = ax.annotate(
                result.name,
                (result.tokens_per_second, result.f05(dataset.name) * 100),
                xytext=LABEL_OFFSETS[0][:2],
                textcoords="offset points",
                fontsize=10.0,
                fontweight="semibold" if is_frontier else "normal",
                va="center",
                color=FRONTIER_COLOR if is_frontier else LABEL_COLOR,
                bbox={
                    "facecolor": "white",
                    "edgecolor": "none",
                    "pad": 1.2,
                    "alpha": 0.85,
                },
                arrowprops={
                    "arrowstyle": "-",
                    "color": LEADER_COLOR,
                    "linewidth": 0.8,
                    "shrinkA": 2,
                    "shrinkB": 4,
                },
            )
            annotations.append(ann)

        place_labels(ax, annotations)

        ax.legend(
            loc="upper right",
            frameon=True,
            facecolor="white",
            edgecolor="#e5e7eb",
            framealpha=0.9,
            handletextpad=0.5,
            labelspacing=0.4,
            borderaxespad=0.3,
        )
        fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
        plt.close(fig)
