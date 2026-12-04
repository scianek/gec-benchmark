"""Command line interface: tune thresholds, then benchmark checkpoints."""

from __future__ import annotations

import argparse
from pathlib import Path

from gec_scorer import METRICS, load_m2, score

from gec_benchmark.checkpoints import find_checkpoints
from gec_benchmark.datasets import Dataset, collect_datasets
from gec_benchmark.inference import InferenceTiming, run_inference
from gec_benchmark.report import (
    ModelResult,
    markdown_table,
    pareto_frontier,
    percent,
    plot_pareto,
    render_markdown,
    write_csv,
)
from gec_benchmark.tuning import (
    KEEP_CONFIDENCE_GRID,
    MIN_ERROR_PROB_GRID,
    TunedParams,
    load_tuning,
    tune_checkpoint,
    write_tuning,
)


def run_tune(
    args: argparse.Namespace,
    tuning_dataset: Dataset,
    checkpoints: list[Path],
) -> None:
    tuning_path = args.output / "tuning.json"

    tuned: dict[str, TunedParams] = {}
    stored = None if args.retune else load_tuning(tuning_path)
    if stored is not None:
        stored_on, params = stored
        if stored_on == tuning_dataset.name:
            tuned = params
        else:
            print(
                f"{tuning_path} was tuned on {stored_on}, not "
                f"{tuning_dataset.name}; retuning",
                flush=True,
            )

    pending = [checkpoint for checkpoint in checkpoints if checkpoint.name not in tuned]
    if not pending:
        print(f"all checkpoints already tuned in {tuning_path}", flush=True)
        return

    def report(trial) -> None:
        print(
            f"  keep_confidence={trial.keep_confidence:.2f} "
            f"min_error_prob={trial.min_error_prob:.2f} "
            f"F0.5={percent(trial.result.f_beta)}",
            flush=True,
        )

    trials = len(KEEP_CONFIDENCE_GRID) * len(MIN_ERROR_PROB_GRID)
    print(
        f"tuning {len(pending)} checkpoint(s) on {tuning_dataset.name}: "
        f"{trials} trials each",
        flush=True,
    )
    for checkpoint in pending:
        print(checkpoint.name, flush=True)
        tuned[checkpoint.name] = tune_checkpoint(
            checkpoint, tuning_dataset, args.batch_size, on_trial=report
        )
        write_tuning(tuning_path, tuning_dataset.name, tuned)


def run_benchmark(
    args: argparse.Namespace,
    datasets: tuple[Dataset, ...],
    checkpoints: list[Path],
) -> None:
    tuning_path = args.output / "tuning.json"
    stored = load_tuning(tuning_path)
    if stored is None:
        raise SystemExit(f"no tuned thresholds at {tuning_path}; run 'tune' first")

    tuning_data, tuned = stored
    missing = [
        checkpoint.name for checkpoint in checkpoints if checkpoint.name not in tuned
    ]
    if missing:
        raise SystemExit(
            f"{tuning_path} has no thresholds for {', '.join(missing)}; run 'tune' first"
        )

    sources = {dataset.name: load_m2(dataset.m2)[0] for dataset in datasets}
    for dataset in datasets:
        print(f"{dataset.name}: {len(sources[dataset.name])} sentences")

    # Throughput is measured on the first corpus; every corpus is corrected in
    # batches padded to the same length, so one rate describes the checkpoint.
    speed_reference = datasets[0].name
    speed_note = ""
    reused_timing = False

    results = []
    for checkpoint in checkpoints:
        params = tuned[checkpoint.name]
        scores = {}
        timings: dict[str, InferenceTiming] = {}
        for dataset in datasets:
            print(f"{checkpoint.name} / {dataset.name}", flush=True)
            hypotheses, timings[dataset.name] = run_inference(
                checkpoint,
                sources[dataset.name],
                args.cache
                / f"{checkpoint.name}.{dataset.name}.{params.cache_suffix()}.txt",
                params,
                force=args.force,
                batch_size=args.batch_size,
            )
            scores[dataset.name] = score(
                hypotheses,
                dataset.m2,
                metric=dataset.metric,
                reextract_gold=dataset.reextract_gold,
            )
            if not speed_note:
                timing = timings[dataset.name]
                speed_note = (
                    f"Throughput is word tokens per second on the {speed_reference} "
                    f"sentences, measured on {timing.device} at batch size "
                    f"{timing.batch_size}, excluding model loading and scoring."
                )
            reused_timing = reused_timing or timings[dataset.name].reused
        speed = timings[speed_reference].tokens_per_second
        results.append(ModelResult(checkpoint.name, params, scores, speed))
        print(
            "  "
            + "  ".join(
                f"{dataset.name} F0.5 {percent(scores[dataset.name].f_beta)}"
                for dataset in datasets
            )
            + f"  {speed:.0f} tok/s",
            flush=True,
        )

    if reused_timing:
        speed_note += (
            " Cached corrections reuse the timing measured when they were produced."
        )

    results.sort(key=lambda result: result.mean_f05, reverse=True)
    frontiers = {
        dataset.name: pareto_frontier(results, dataset) for dataset in datasets
    }

    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "results.md").write_text(
        render_markdown(results, frontiers, datasets, tuning_data, speed_note),
        encoding="utf-8",
    )
    write_csv(results, args.output / "results.csv", datasets)
    written = ["results.md", "results.csv"]
    for dataset in datasets:
        name = f"pareto-{dataset.name}.png"
        plot_pareto(results, frontiers[dataset.name], dataset, args.output / name)
        written.append(name)

    print()
    print(markdown_table(results, datasets))
    print()
    print("Pareto frontier:")
    for dataset in datasets:
        print(f"  {dataset.name}:")
        for result in frontiers[dataset.name]:
            print(
                f"    {result.name}: {percent(result.f05(dataset.name))} "
                f"at {result.tokens_per_second:.0f} tokens/s"
            )
    print(f"\nwrote {', '.join(written)} in {args.output}")


def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--checkpoints",
        type=Path,
        required=True,
        help="directory holding one trained run per checkpoint",
    )
    common.add_argument(
        "--output", type=Path, default=Path("results"), help="results directory"
    )
    common.add_argument("--batch-size", type=int, default=128)

    parser = argparse.ArgumentParser(
        description="Benchmark GEC tagger checkpoints across M2 corpora."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    tune_parser = subparsers.add_parser(
        "tune", parents=[common], help="grid search inference thresholds"
    )
    tune_parser.add_argument(
        "--tuning-data",
        dest="tuning_data",
        nargs=3,
        metavar=("NAME", "GOLD_M2", "METRIC"),
        required=True,
        help=f"corpus the thresholds are tuned on (METRIC: {', '.join(METRICS)})",
    )
    tune_parser.add_argument(
        "--retune", action="store_true", help="ignore stored thresholds"
    )

    benchmark_parser = subparsers.add_parser(
        "benchmark", parents=[common], help="score corpora with tuned thresholds"
    )
    benchmark_parser.add_argument(
        "--data",
        nargs=3,
        action="append",
        metavar=("NAME", "GOLD_M2", "METRIC"),
        required=True,
        help=f"corpus to score, repeatable (METRIC: {', '.join(METRICS)})",
    )
    benchmark_parser.add_argument(
        "--cache",
        type=Path,
        default=Path("cache/hypotheses"),
        help="directory for cached corrections",
    )
    benchmark_parser.add_argument(
        "--force", action="store_true", help="ignore cached corrections"
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()

    if args.command == "tune":
        tuning_dataset = collect_datasets([args.tuning_data])[0]
        datasets = (tuning_dataset,)
    else:
        datasets = collect_datasets(args.data)

    if not args.checkpoints.is_dir():
        raise SystemExit(f"checkpoints directory not found: {args.checkpoints}")

    checkpoints = find_checkpoints(args.checkpoints)
    if not checkpoints:
        raise SystemExit(f"no checkpoints found under {args.checkpoints}")

    if args.command == "tune":
        run_tune(args, datasets[0], checkpoints)
    else:
        run_benchmark(args, datasets, checkpoints)


if __name__ == "__main__":
    main()
