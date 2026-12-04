"""Tests for the benchmark glue: discovery, thresholds, tables, caching, CLI."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from gec_scorer import ScoreResult

from gec_benchmark import cli, inference, tuning
from gec_benchmark.checkpoints import find_checkpoints
from gec_benchmark.datasets import Dataset, collect_datasets
from gec_benchmark.inference import run_inference
from gec_benchmark.report import (
    ModelResult,
    markdown_table,
    pareto_frontier,
    plot_pareto,
    render_markdown,
    tuning_table,
    write_csv,
)
from gec_benchmark.tuning import TunedParams, load_tuning, write_tuning


def dataset(name: str, metric: str = "m2") -> Dataset:
    return Dataset(name, Path(f"{name}.m2"), metric)


def timing_file(directory: Path, cache_name: str) -> Path:
    """The timing record sitting next to a cached hypothesis file."""
    return (directory / cache_name).with_suffix(".meta.json")


def scored(name: str, speed: float = 500.0, **scores: float) -> ModelResult:
    metrics = {
        key: ScoreResult(precision=0.5, recall=0.4, f_beta=value, beta=0.5)
        for key, value in scores.items()
    }
    return ModelResult(name, TunedParams(0.2, 0.1, 0.5), metrics, speed)


def test_find_checkpoints_uses_model_weights(tmp_path: Path) -> None:
    for name, weight in (
        ("a", "model.safetensors"),
        ("b", "pytorch_model.bin"),
        ("c", None),
    ):
        (tmp_path / name).mkdir()
        if weight:
            (tmp_path / name / weight).write_text("w")

    found = [path.name for path in find_checkpoints(tmp_path)]

    assert found == ["a", "b"]


def test_pareto_frontier_trades_f05_against_speed() -> None:
    bea = dataset("bea")
    results = [
        scored("fast", speed=800.0, bea=0.50),
        scored("balanced", speed=300.0, bea=0.55),
        scored("accurate", speed=100.0, bea=0.60),
        scored("dominated", speed=200.0, bea=0.50),
    ]

    frontier = {result.name for result in pareto_frontier(results, bea)}

    assert frontier == {"fast", "balanced", "accurate"}


def test_pareto_frontier_drops_a_slower_equally_accurate_checkpoint() -> None:
    bea = dataset("bea")
    results = [
        scored("quick", speed=600.0, bea=0.55),
        scored("slow", speed=150.0, bea=0.55),
    ]

    frontier = [result.name for result in pareto_frontier(results, bea)]

    assert frontier == ["quick"]


def test_pareto_frontier_is_computed_per_corpus() -> None:
    bea, conll = dataset("bea"), dataset("conll")
    results = [
        scored("quick", speed=600.0, bea=0.50, conll=0.40),
        scored("careful", speed=300.0, bea=0.45, conll=0.60),
    ]

    assert [result.name for result in pareto_frontier(results, bea)] == ["quick"]
    assert len(pareto_frontier(results, conll)) == 2


def test_pareto_frontier_keeps_equal_checkpoints() -> None:
    bea = dataset("bea")
    results = [
        scored("x", speed=400.0, bea=0.5),
        scored("y", speed=400.0, bea=0.5),
    ]

    assert len(pareto_frontier(results, bea)) == 2


def test_tuning_round_trip(tmp_path: Path) -> None:
    path = tmp_path / "tuning.json"
    tuned = {
        "a": TunedParams(0.2, 0.1, 0.51),
        "b": TunedParams(0.0, 0.3, 0.48),
    }

    write_tuning(path, "bea", tuned)
    stored = load_tuning(path)
    assert stored is not None
    stored_on, loaded = stored

    assert stored_on == "bea"
    assert loaded == tuned
    assert load_tuning(tmp_path / "missing.json") is None


@pytest.mark.parametrize(("metric", "reextract"), [("errant", True), ("m2", False)])
def test_tuning_scores_like_the_tagger_cli(
    metric: str, reextract: bool, monkeypatch
) -> None:
    seen = {}

    def fake_tune(predictor, m2, **kwargs):
        seen.update(kwargs)
        best = SimpleNamespace(f_beta=0.5)
        return SimpleNamespace(keep_confidence=0.1, min_error_prob=0.2, best=best)

    monkeypatch.setattr(tuning.Predictor, "from_pretrained", lambda *a, **k: None)
    monkeypatch.setattr(tuning, "tune_inference_params", fake_tune)

    tuning.tune_checkpoint(Path("checkpoint"), dataset("bea", metric), 8)

    assert seen["reextract_gold"] is reextract


def test_cached_corrections_skip_inference_but_reuse_their_timing(
    tmp_path: Path, monkeypatch
) -> None:
    cache = tmp_path / "a.bea.kc0.2.mep0.1.txt"
    cache.write_text("one\ntwo\n", encoding="utf-8")
    timing_file(tmp_path, cache.name).write_text(
        '{"sentences": 2, "tokens": 2, "seconds": 0.25, '
        '"batch_size": 8, "device": "cuda:0"}\n',
        encoding="utf-8",
    )

    def fail(*args, **kwargs):
        pytest.fail("cached corrections should not be recomputed")

    monkeypatch.setattr(inference.Predictor, "from_pretrained", fail)

    hypotheses, timing = run_inference(
        Path("checkpoint"),
        ["one", "two"],
        cache,
        TunedParams(0.2, 0.1, 0.5),
        force=False,
        batch_size=8,
    )

    assert hypotheses == ["one", "two"]
    assert timing.reused is True
    assert timing.device == "cuda:0"
    assert timing.tokens_per_second == pytest.approx(8.0)


class EchoPredictor:
    device = "cpu"

    def correct(self, sources, pretokenized=False):
        return [SimpleNamespace(corrected=source) for source in sources]


@pytest.mark.parametrize("stored", [None, "batch_size"])
def test_cache_timing_that_does_not_fit_is_remeasured(
    tmp_path: Path, monkeypatch, stored: str | None
) -> None:
    monkeypatch.setattr(
        inference.Predictor, "from_pretrained", lambda *args, **kwargs: EchoPredictor()
    )
    cache = tmp_path / "e.txt"
    cache.write_text("one\n", encoding="utf-8")
    if stored is not None:
        timing_file(tmp_path, cache.name).write_text(
            '{"sentences": 1, "tokens": 1, "seconds": 0.5, '
            '"batch_size": 64, "device": "cuda:0"}\n',
            encoding="utf-8",
        )

    _, timing = run_inference(
        Path("checkpoint"),
        ["one"],
        cache,
        TunedParams(0.2, 0.1, 0.5),
        force=False,
        batch_size=8,
    )

    assert timing.reused is False
    assert timing.batch_size == 8
    written = json.loads(timing_file(tmp_path, cache.name).read_text(encoding="utf-8"))
    assert written["batch_size"] == 8


def test_stale_cache_with_wrong_length_is_rejected(tmp_path: Path) -> None:
    cache = tmp_path / "c.txt"
    cache.write_text("one\n", encoding="utf-8")

    with pytest.raises(ValueError, match="--force"):
        run_inference(
            Path("checkpoint"),
            ["one", "two"],
            cache,
            TunedParams(0.2, 0.1, 0.5),
            force=False,
            batch_size=8,
        )


def test_force_reruns_inference_and_rewrites_cache(tmp_path: Path, monkeypatch) -> None:
    calls = []

    class FakePredictor:
        def correct(self, sources, pretokenized=False):
            calls.append(list(sources))
            return [SimpleNamespace(corrected=source + "!") for source in sources]

    monkeypatch.setattr(
        inference.Predictor, "from_pretrained", lambda *args, **kwargs: FakePredictor()
    )
    cache = tmp_path / "d.txt"
    cache.write_text("old\n", encoding="utf-8")

    hypotheses, timing = run_inference(
        Path("checkpoint"),
        ["a", "b"],
        cache,
        TunedParams(0.0, 0.0, 0.0),
        force=True,
        batch_size=8,
    )

    assert hypotheses == ["a!", "b!"]
    assert calls == [["a", "b"]]
    assert cache.read_text(encoding="utf-8").splitlines() == ["a!", "b!"]
    assert timing.reused is False
    assert timing.sentences == 2 and timing.tokens == 2
    assert timing.tokens_per_second > 0
    stored = json.loads(timing_file(tmp_path, cache.name).read_text(encoding="utf-8"))
    assert stored["seconds"] > 0
    assert stored["batch_size"] == 8


def test_collect_datasets_builds_corpora(tmp_path: Path) -> None:
    bea = tmp_path / "bea.m2"
    bea.write_text("S\n", encoding="utf-8")
    conll = tmp_path / "conll.m2"
    conll.write_text("S\n", encoding="utf-8")

    datasets = collect_datasets(
        [["bea", str(bea), "errant"], ["conll", str(conll), "m2"]]
    )

    assert [(d.name, d.m2, d.metric) for d in datasets] == [
        ("bea", bea, "errant"),
        ("conll", conll, "m2"),
    ]


@pytest.mark.parametrize(
    ("specs", "message"),
    [
        ([["x", "a.m2", "m2"], ["x", "b.m2", "m2"]], "duplicate"),
        ([["x", "a.m2", "bleu"]], "unknown metric"),
        ([["x", "missing.m2", "m2"]], "not found"),
        ([["x/y", "a.m2", "m2"]], "corpus name"),
    ],
)
def test_collect_datasets_rejects_bad_specs(tmp_path: Path, specs, message) -> None:
    for name in ("a.m2", "b.m2"):
        (tmp_path / name).write_text("S\n", encoding="utf-8")
    specs = [[label, str(tmp_path / path), metric] for label, path, metric in specs]

    with pytest.raises(SystemExit, match=message):
        collect_datasets(specs)


def test_benchmark_requires_at_least_one_corpus() -> None:
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(["benchmark", "--checkpoints", "runs"])


def test_benchmark_accepts_repeated_corpora() -> None:
    args = cli.build_parser().parse_args(
        [
            "benchmark",
            "--checkpoints",
            "runs",
            "--data",
            "bea",
            "bea.m2",
            "errant",
            "--data",
            "conll",
            "conll.m2",
            "m2",
        ]
    )

    assert args.data == [["bea", "bea.m2", "errant"], ["conll", "conll.m2", "m2"]]
    assert args.output == Path("results")
    assert args.cache == Path("cache/hypotheses")


def test_tune_takes_a_single_corpus() -> None:
    args = cli.build_parser().parse_args(
        [
            "tune",
            "--checkpoints",
            "runs",
            "--tuning-data",
            "bea",
            "bea.m2",
            "errant",
        ]
    )

    assert args.tuning_data == ["bea", "bea.m2", "errant"]
    assert args.output == Path("results")
    assert args.retune is False


def test_table_and_csv_have_a_block_per_corpus(tmp_path: Path) -> None:
    datasets = (dataset("bea"), dataset("conll"))
    results = [scored("m", bea=0.5, conll=0.4)]

    table = markdown_table(results, datasets)
    assert table.splitlines()[0] == (
        "| checkpoint | tok/s | bea P | bea R | bea F0.5 "
        "| conll P | conll R | conll F0.5 |"
    )
    assert table.splitlines()[2].startswith("| m | 500 |")

    path = tmp_path / "results.csv"
    write_csv(results, path, datasets)
    assert (
        path.read_text(encoding="utf-8")
        .splitlines()[0]
        .startswith(
            "model,keep_confidence,min_error_prob,tuning_f0.5,tokens_per_second,bea_precision,"
        )
    )


def test_render_markdown_includes_tuning_and_frontier() -> None:
    bea = dataset("bea")
    results = [scored("m", bea=0.5)]
    frontiers = {"bea": results}

    text = render_markdown(results, frontiers, (bea,), "bea", "Speed note.")

    assert "bea F0.5 is tuned in-sample." in text
    assert tuning_table(results).splitlines()[0] == (
        "| model | keep_confidence | min_error_prob | tuning F0.5 |"
    )
    assert "Speed note." in text
    assert "- m: 50.00 at 500 tokens/s" in text


def test_plot_pareto_writes_png(tmp_path: Path) -> None:
    bea = dataset("bea")
    results = [
        scored("fast-clang8", speed=800.0, bea=0.50),
        scored("balanced-v2", speed=300.0, bea=0.55),
        scored("accurate", speed=100.0, bea=0.60),
    ]

    path = tmp_path / "pareto-bea.png"
    plot_pareto(results, pareto_frontier(results, bea), bea, path)

    assert path.is_file()
    assert path.stat().st_size > 0
