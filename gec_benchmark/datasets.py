"""Gold corpora and the ``NAME GOLD_M2 METRIC`` command line form."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from gec_scorer import METRICS

#: Corpus names end up in file names and table headers, so keep them simple.
DATASET_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]*")


@dataclass(frozen=True)
class Dataset:
    name: str
    m2: Path
    metric: str

    @property
    def reextract_gold(self) -> bool:
        """ERRANT reads the reference edits off the target sentences, as the
        published BEA-2019 numbers do; MaxMatch ignores the flag."""
        return self.metric == "errant"


def collect_datasets(specs: list[list[str]]) -> tuple[Dataset, ...]:
    """Turn ``NAME GOLD_M2 METRIC`` triples into datasets."""
    datasets = []
    seen = set()
    for name, m2, metric in specs:
        if not DATASET_NAME.fullmatch(name):
            raise SystemExit(
                f"corpus name {name!r} must be letters, digits, '_' or '-'"
            )
        if metric not in METRICS:
            raise SystemExit(
                f"unknown metric {metric!r} for {name}; choose from "
                f"{', '.join(METRICS)}"
            )
        if name in seen:
            raise SystemExit(f"duplicate corpus name {name!r}")
        seen.add(name)
        path = Path(m2)
        if not path.is_file():
            raise SystemExit(f"gold M2 file not found for {name}: {path}")
        datasets.append(Dataset(name, path, metric))
    return tuple(datasets)
