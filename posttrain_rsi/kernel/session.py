"""A bounded, per-campaign conversation, separate from the external experience bank."""
from __future__ import annotations

from collections import deque
from threading import Lock


class TaskSession:
    """Only the owning campaign checkpoints these messages. Never share a process global."""

    def __init__(self, messages=(), *, limit=32):
        self._log = deque(maxlen=limit)
        self._lock = Lock()
        for message in messages:
            self.publish(**message)

    def publish(self, agent: str, text: str, *, step: int, kind: str) -> None:
        if not isinstance(text, str) or not text.strip():
            return
        with self._lock:
            self._log.append(dict(agent=agent, step=step, kind=kind, text=text[:1200]))

    def read(self, *, step: int | None = None, kind: str | None = None) -> list[dict]:
        with self._lock:
            return [row.copy() for row in self._log if (step is None or row["step"] == step)
                    and (kind is None or row["kind"] == kind)]
