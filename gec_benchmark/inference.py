"""Correction inference."""

from __future__ import annotations

from pathlib import Path

from gec_tagger import Predictor

from gec_benchmark.tuning import TunedParams


def run_inference(
    checkpoint: Path,
    sources: list[str],
    params: TunedParams,
    batch_size: int,
) -> list[str]:
    predictor = Predictor.from_pretrained(
        str(checkpoint),
        batch_size=batch_size,
        keep_confidence=params.keep_confidence,
        min_error_prob=params.min_error_prob,
    )
    results = predictor.correct(list(sources), pretokenized=True)
    return [result.corrected for result in results]
