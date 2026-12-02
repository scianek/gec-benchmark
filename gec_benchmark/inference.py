"""Correction inference with a per-threshold cache and a throughput measurement."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import torch
from gec_scorer import load_hypotheses
from gec_tagger import Predictor

from gec_benchmark.tuning import TunedParams

#: Sentences pushed through before the clock starts, so that CUDA
#: initialisation and lazy kernel loading stay out of the measurement.
WARMUP_SENTENCES = 8


@dataclass(frozen=True)
class InferenceTiming:
    sentences: int
    tokens: int
    seconds: float
    batch_size: int
    device: str
    reused: bool

    @property
    def tokens_per_second(self) -> float:
        return self.tokens / self.seconds if self.seconds > 0 else 0.0


def _meta_path(cache_path: Path) -> Path:
    return cache_path.with_suffix(".meta.json")


def _count_tokens(sources: list[str]) -> int:
    """Word tokens the tagger sees; M2 sources arrive pretokenized."""
    return sum(len(source.split()) for source in sources)


def _read_timing(
    cache_path: Path, sentences: int, tokens: int, batch_size: int
) -> InferenceTiming | None:
    """The timing stored beside a cached run, when it still describes it."""
    meta = _meta_path(cache_path)
    if not meta.is_file():
        print(
            f"{cache_path.name}: no timing record, correcting again to time it",
            flush=True,
        )
        return None
    stored = json.loads(meta.read_text(encoding="utf-8"))
    if stored["batch_size"] != batch_size:
        print(
            f"{cache_path.name}: timed at batch size {stored['batch_size']}, "
            f"correcting again at {batch_size}",
            flush=True,
        )
        return None
    return InferenceTiming(
        sentences=sentences,
        tokens=tokens,
        seconds=stored["seconds"],
        batch_size=stored["batch_size"],
        device=stored["device"],
        reused=True,
    )


def run_inference(
    checkpoint: Path,
    sources: list[str],
    cache_path: Path,
    params: TunedParams,
    *,
    force: bool,
    batch_size: int,
) -> tuple[list[str], InferenceTiming]:
    """Correct ``sources``, returning the hypotheses and how fast they came out.

    The timing covers the correction passes only: model loading, the warmup and
    scoring are excluded.
    """
    tokens = _count_tokens(sources)
    if cache_path.is_file() and not force:
        hypotheses = load_hypotheses(cache_path)
        if len(hypotheses) != len(sources):
            raise ValueError(
                f"{cache_path} holds {len(hypotheses)} sentences but the dataset has "
                f"{len(sources)}; rerun with --force"
            )
        timing = _read_timing(cache_path, len(sources), tokens, batch_size)
        if timing is not None:
            return hypotheses, timing

    predictor = Predictor.from_pretrained(
        str(checkpoint),
        batch_size=batch_size,
        keep_confidence=params.keep_confidence,
        min_error_prob=params.min_error_prob,
    )
    if len(sources) > WARMUP_SENTENCES:
        predictor.correct(list(sources[:WARMUP_SENTENCES]), pretokenized=True)
    _synchronize()
    start = time.perf_counter()
    results = predictor.correct(list(sources), pretokenized=True)
    _synchronize()
    seconds = time.perf_counter() - start

    hypotheses = [result.corrected for result in results]
    timing = InferenceTiming(
        sentences=len(sources),
        tokens=tokens,
        seconds=seconds,
        batch_size=batch_size,
        device=str(getattr(predictor, "device", "unknown")),
        reused=False,
    )

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(
        "".join(f"{sentence}\n" for sentence in hypotheses), encoding="utf-8"
    )
    _meta_path(cache_path).write_text(
        json.dumps(
            {
                "sentences": timing.sentences,
                "tokens": timing.tokens,
                "seconds": seconds,
                "batch_size": timing.batch_size,
                "device": timing.device,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return hypotheses, timing


def _synchronize() -> None:
    """Wait for queued CUDA work so the wall clock covers it."""
    if torch.cuda.is_available():
        torch.cuda.synchronize()
