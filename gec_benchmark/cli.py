"""Command line interface: tune thresholds, then benchmark checkpoints."""

from __future__ import annotations

import argparse
from pathlib import Path

from gec_scorer import load_m2, score

from gec_benchmark.checkpoints import find_checkpoints
from gec_benchmark.datasets import Dataset
from gec_benchmark.inference import run_inference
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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoints",
        type=Path,
        required=True,
        help="directory holding one trained run per checkpoint",
    )
    parser.add_argument(
        "--bea", type=Path, required=True, help="BEA-2019 dev M2 gold file"
    )
    parser.add_argument(
        "--conll", type=Path, required=True, help="CoNLL-2014 M2 gold file"
    )
    parser.add_argument("--output", type=Path, required=True, help="results directory")
    parser.add_argument(
        "--cache", type=Path, required=True, help="directory for cached corrections"
    )
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument(
        "--retune", action="store_true", help="ignore stored thresholds"
    )
    parser.add_argument("--force", action="store_true", help="ignore cached corrections")
    return parser


def main() -> None:
    args = build_parser().parse_args()

    bea = Dataset("bea", args.bea, "errant")
    conll = Dataset("conll", args.conll, "m2")
    datasets = (bea, conll)

    if not args.checkpoints.is_dir():
        raise SystemExit(f"checkpoints directory not found: {args.checkpoints}")
    for dataset in datasets:
        if not dataset.m2.is_file():
            raise SystemExit(f"dataset not found: {dataset.m2}")

    checkpoints = find_checkpoints(args.checkpoints)
    if not checkpoints:
        raise SystemExit(f"no checkpoints found under {args.checkpoints}")

    tuning_path = args.output / "tuning.json"
    tuned: dict[str, TunedParams] = {} if args.retune else load_tuning(tuning_path)
    pending = [checkpoint for checkpoint in checkpoints if checkpoint.name not in tuned]
    if pending:
        def report(trial) -> None:
            print(
                f"  keep_confidence={trial.keep_confidence:.2f} "
                f"min_error_prob={trial.min_error_prob:.2f} "
                f"F0.5={percent(trial.result.f_beta)}",
                flush=True,
            )

        trials = len(KEEP_CONFIDENCE_GRID) * len(MIN_ERROR_PROB_GRID)
        print(
            f"tuning {len(pending)} checkpoint(s) on {bea.name}: "
            f"{trials} trials each",
            flush=True,
        )
        for checkpoint in pending:
            print(checkpoint.name, flush=True)
            tuned[checkpoint.name] = tune_checkpoint(
                checkpoint, bea, args.batch_size, on_trial=report
            )
            write_tuning(tuning_path, tuned)
    else:
        print(f"all checkpoints already tuned in {tuning_path}", flush=True)

    sources = {dataset.name: load_m2(dataset.m2)[0] for dataset in datasets}
    for dataset in datasets:
        print(f"{dataset.name}: {len(sources[dataset.name])} sentences")

    results = []
    for checkpoint in checkpoints:
        params = tuned[checkpoint.name]
        scores = {}
        for dataset in datasets:
            print(f"{checkpoint.name} / {dataset.name}", flush=True)
            hypotheses, _ = run_inference(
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
        results.append(ModelResult(checkpoint.name, params, scores))
        print(
            "  " + "  ".join(
                f"{dataset.name} F0.5 {percent(scores[dataset.name].f_beta)}"
                for dataset in datasets
            ),
            flush=True,
        )

    results.sort(key=lambda result: result.mean_f05, reverse=True)
    frontier = pareto_frontier(results, datasets)

    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "results.md").write_text(
        render_markdown(results, frontier, datasets), encoding="utf-8"
    )
    write_csv(results, args.output / "results.csv", datasets)
    plot_pareto(results, frontier, args.output / "pareto.png", datasets)

    print()
    print(markdown_table(results, datasets))
    print()
    print("Pareto frontier:")
    for result in frontier:
        print(
            f"  {result.name}: {datasets[0].name} "
            f"{percent(result.f05(datasets[0].name))}, "
            f"{datasets[1].name} {percent(result.f05(datasets[1].name))}"
        )
    print(f"\nwrote {args.output}/results.md, results.csv and pareto.png")


if __name__ == "__main__":
    main()
