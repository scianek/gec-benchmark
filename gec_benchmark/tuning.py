"""Grid search over inference thresholds and how they are stored."""

from __future__ import annotations

import json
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

    def as_dict(self) -> dict[str, float]:
        return {
            "keep_confidence": self.keep_confidence,
            "min_error_prob": self.min_error_prob,
            "f05": round(self.f05, 6),
        }

    def cache_suffix(self) -> str:
        return f"kc{self.keep_confidence:g}.mep{self.min_error_prob:g}"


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
    return TunedParams(
        result.keep_confidence, result.min_error_prob, result.best.f_beta
    )


def load_tuning(path: Path) -> tuple[str, dict[str, TunedParams]] | None:
    """The tuning corpus name and thresholds of an earlier run."""
    if not path.is_file():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    tuned = {name: TunedParams(**entry) for name, entry in data["checkpoints"].items()}
    return data["tuning_data"], tuned


def write_tuning(path: Path, tuning_data: str, tuned: dict[str, TunedParams]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "tuning_data": tuning_data,
        "checkpoints": {name: params.as_dict() for name, params in tuned.items()},
    }
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
