"""Scored results, markdown/CSV reports and the Pareto plot."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402

from gec_scorer import ScoreResult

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


def pareto_frontier(
    results: list[ModelResult], datasets: tuple[Dataset, ...]
) -> list[ModelResult]:
    """Checkpoints no other one beats on both F0.5 scores."""
    first, second = datasets[0].name, datasets[1].name
    ordered = sorted(results, key=lambda r: (-r.f05(first), -r.f05(second)))
    frontier = []
    best_second = float("-inf")
    for result in ordered:
        if result.f05(second) > best_second:
            frontier.append(result)
            best_second = result.f05(second)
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
    frontier: list[ModelResult],
    datasets: tuple[Dataset, ...],
    tune_dataset: Dataset,
    speed_note: str,
) -> str:
    lines = [
        "# GEC tagger benchmark",
        "",
        "Precision, recall and F0.5 in percent. BEA-2019 is scored with ERRANT "
        "and CoNLL-2014 with the MaxMatch scorer.",
        "",
        f"Thresholds were tuned per checkpoint on {tune_dataset.name}, so its "
        "F0.5 is tuned in-sample.",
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
        "Checkpoints no other one beats on both F0.5 scores:",
        "",
    ]
    for result in frontier:
        lines.append(
            f"- {result.name}: {datasets[0].name} "
            f"{percent(result.f05(datasets[0].name))}, "
            f"{datasets[1].name} {percent(result.f05(datasets[1].name))}"
        )
    lines.append("")
    return "\n".join(lines)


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


def plot_pareto(
    results: list[ModelResult],
    frontier: list[ModelResult],
    path: Path,
    datasets: tuple[Dataset, ...],
) -> None:
    x, y = datasets[0], datasets[1]
    fig, ax = plt.subplots(figsize=(7.5, 7))
    ax.scatter(
        [result.f05(x.name) * 100 for result in results],
        [result.f05(y.name) * 100 for result in results],
        s=45,
        color="tab:blue",
        zorder=3,
    )

    line = sorted(frontier, key=lambda result: result.f05(x.name))
    ax.plot(
        [result.f05(x.name) * 100 for result in line],
        [result.f05(y.name) * 100 for result in line],
        color="tab:red",
        linewidth=1.4,
        zorder=2,
    )

    for result in results:
        ax.annotate(
            result.name.removesuffix("-clang8"),
            (result.f05(x.name) * 100, result.f05(y.name) * 100),
            xytext=(5, 4),
            textcoords="offset points",
            fontsize=8,
        )

    ax.set_xlabel(f"{x.name} F0.5 (%)")
    ax.set_ylabel(f"{y.name} F0.5 (%)")
    ax.set_title("F0.5 Pareto frontier")
    ax.grid(color="0.85", linewidth=0.6)
    ax.margins(0.18)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
