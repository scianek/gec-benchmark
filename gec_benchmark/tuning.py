"""Grid search over inference thresholds."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from gec_tagger import Predictor, tune_inference_params

from gec_benchmark.datasets import Dataset

#: Uniform 0.1 steps from 0.0 to 0.6 for both thresholds.
KEEP_CONFIDENCE_GRID = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6)
MIN_ERROR_PROB_GRID = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6)


@dataclass(frozen=True)
class TunedParams:
    keep_confidence: float
    min_error_prob: float
    f05: float


def tune_checkpoint(
    checkpoint: Path,
    dataset: Dataset,
    batch_size: int,
    on_trial: Callable[..., None] | None = None,
) -> TunedParams:
    predictor = Predictor.from_pretrained(str(checkpoint), batch_size=batch_size)
    result = tune_inference_params(
        predictor,
        dataset.m2,
        metric=dataset.metric,
        keep_confidence_grid=KEEP_CONFIDENCE_GRID,
        min_error_prob_grid=MIN_ERROR_PROB_GRID,
        reextract_gold=dataset.reextract_gold,
        on_trial=on_trial,
    )
    return TunedParams(result.keep_confidence, result.min_error_prob, result.best.f_beta)
