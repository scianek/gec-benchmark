"""Gold corpora."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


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
