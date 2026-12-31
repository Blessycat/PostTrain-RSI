"""Deterministic, model-free search over one small, owner-approved binary space."""
from __future__ import annotations

from itertools import combinations
import math


class SwitchSearch:
    """Visit increasing Hamming distance from the frozen baseline; rank within a level.

    A score is meaningful only for a quality-approved full evaluation. Prefer combinations
    backed by more such neighbors, then the larger mean. Never ban interactions just because
    a single switch lost. Round indices in 'parents' identify the actual evidence used.
    """

    def __init__(self, initial: dict, history: list, *, priority=()):
        if not initial or any(type(v) is not int or v not in (0, 1) for v in initial.values()):
            raise ValueError("search requires binary initial settings")
        self.initial = {k: initial[k] for k in sorted(initial)}
        if priority and (set(priority) != set(initial) or len(priority) != len(initial)):
            raise ValueError("the switch prior must order the exact declared space")
        self.priority = tuple(priority or self.initial)
        self.history = history
        self.visited = {}
        for i, row in enumerate(history, 1):
            self._index(row, i)

    def _index(self, row, step):
        settings = row["settings"]
        if (settings.keys() != self.initial.keys() or
                any(type(v) is not int or v not in (0, 1) for v in settings.values())):
            raise ValueError("invalid switch search settings")
        delta = frozenset(k for k, v in self.initial.items() if settings[k] != v)
        score = row.get("score")
        eligible = row["outcome"] in ("promote", "below_margin")
        if (not delta or delta in self.visited or eligible != ("score" in row)
                or eligible and (type(score) not in (int, float) or not math.isfinite(score) or score <= 0)):
            raise ValueError("invalid or duplicate switch observation")
        self.visited[delta] = (step, score)

    @property
    def exhausted(self):
        return len(self.visited) == (1 << len(self.initial)) - 1

    def propose(self):
        if self.exhausted:
            return None
        for distance in range(1, len(self.initial) + 1):
            best = None
            order = self.priority if distance == 1 else self.initial
            for keys in combinations(order, distance):
                delta = frozenset(keys)
                if delta in self.visited:
                    continue
                neighbors = [self.visited.get(delta - {k}) for k in keys]
                ranked = [(row[0], row[1]) for row in neighbors if row and row[1] is not None]
                # For equal support, comparing sums is equivalent to comparing means.
                rank = (len(ranked), sum(score for _, score in ranked))
                if best is None or rank > best[0]:
                    best = rank, delta, sorted(step for step, _ in ranked)
            if best is not None:
                _, delta, parents = best
                settings = {k: v ^ (k in delta) for k, v in self.initial.items()}
                return dict(settings=settings, parents=parents)
        return None

    def observe(self, proposal, outcome, score=None):
        if proposal is None or proposal != self.propose():
            raise ValueError("observation does not match pending switch proposal")
        row = dict(proposal, outcome=outcome)
        if score is not None:
            row["score"] = score
        self._index(row, len(self.history) + 1)
        self.history.append(row)
        return row
