# SPDX-License-Identifier: Apache-2.0
"""Bind an immutable run reference without copying an evaluator's full evidence."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

from ..kernel.storage import dump
from .evaluator import verify_receipt


def baseline_digest(run: Path) -> str:
    path = run / "baseline.json"
    if path.is_symlink() or not path.is_file():
        raise RuntimeError("baseline missing or linked")
    return hashlib.sha256(path.read_bytes()).hexdigest()


@dataclass(frozen=True)
class Baseline:
    """The checkpoint pins bytes. The evaluator owns the contents of baseline.json."""

    sha256: str

    @classmethod
    def capture(cls, run: Path, result: dict) -> Baseline:
        verify_receipt(result, "baseline", None)
        path = run / "baseline.json"
        if not path.exists() and not path.is_symlink():
            dump(path, result, "x")
        return cls(baseline_digest(run))

    def verify(self, run: Path) -> None:
        if baseline_digest(run) != self.sha256:
            raise RuntimeError("baseline changed since the last checkpoint")
