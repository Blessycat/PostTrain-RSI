# SPDX-License-Identifier: Apache-2.0
"""Comparable measurements. Only the task chooses the objective and its direction."""
from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class MetricSet:
    """One positive ratio-scale objective. Other observations stay on the evidence row.

    Both ratios are oriented so that values above one always mean improvement.
    A task with signed measurements must provide its own comparison semantics.
    """

    name: str = "primary_score"
    direction: str = "max"
    unit: str = "ratio"

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("an objective name is required")
        if self.direction not in ("max", "min"):
            raise ValueError("expected max or min objective")
        if not isinstance(self.unit, str):
            raise ValueError("invalid objective unit")

    def compute(self, row: dict) -> float:
        value = row.get(self.name) if isinstance(row, dict) else None
        if type(value) in (float, int) and 0 < value < math.inf:
            try:
                return float(value)
            except OverflowError:
                pass
        raise ValueError(f"expected a finite positive {self.name}")

    def ratio(self, reference: dict, candidate: dict) -> float:
        before, after = self.compute(reference), self.compute(candidate)
        value = after / before if self.direction == "max" else before / after
        if not 0 < value < math.inf:
            raise ValueError("objective ratio is outside the measurable range")
        return value

    def compare(self, baseline: dict, incumbent: dict, candidate: dict) -> dict:
        return dict(value=self.compute(candidate),
                    relative_score=self.ratio(baseline, candidate),
                    incremental_ratio=self.ratio(incumbent, candidate))
