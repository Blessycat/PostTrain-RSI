# SPDX-License-Identifier: Apache-2.0
# Derived from RedRSI-RL/evaluation/plan_agent.py and core/controller.py (ad8ba7b).
# PostTrain-RSI validates against a frozen task contract instead of built-in gate names.
"""Validate proposals at the boundary between language and program state."""
from __future__ import annotations

from copy import deepcopy
import re


def _normalize_agent_stages(raw_stages, final_subgates):
    """Reject a whole plan if any step weakens an earlier requirement or omits the final set."""
    if not isinstance(raw_stages, (list, tuple)) or not 1 <= len(raw_stages) <= 16:
        raise ValueError("a stage plan needs 1..16 stages")
    out, seen, previous = [], set(), set()
    for idx, item in enumerate(raw_stages):
        if not isinstance(item, dict):
            raise ValueError("invalid stage")
        identifier = item.get("id", f"stage_{idx+1}")
        if not isinstance(identifier, str):
            raise ValueError("invalid stage ID")
        sid = re.sub(r"[^a-zA-Z0-9_]+", "_", identifier.lower()).strip("_")
        req = item.get("required_subgates", final_subgates)
        if (not sid or len(sid) > 64 or sid in seen or not isinstance(req, (list, tuple))
                or not all(isinstance(v, str) and v for v in req)
                or len(set(req)) != len(req) or not previous <= set(req) <= set(final_subgates)
                or (final_subgates and not req)):
            raise ValueError("invalid stage identity or subgate progression")
        seen.add(sid)
        previous = set(req)
        name = str(item.get("name") or item.get("title") or sid)[:120]
        out.append(dict(id=sid, name=name, objective=str(item.get("objective") or name)[:800],
                        required_subgates=list(req)))
    if previous != set(final_subgates):
        raise ValueError("final stage must require the complete evaluation contract")
    return out


class StageManager:
    """The agent may propose order or focus. Only measured results can justify advancement."""

    def __init__(self, stages, *, final_subgates=(), index=0, rounds=0):
        self.final_subgates = tuple(final_subgates)
        self.stages = _normalize_agent_stages(stages, self.final_subgates)
        if type(index) is not int or not 0 <= index < len(self.stages):
            raise ValueError("invalid active stage")
        if type(rounds) is not int or rounds < 0:
            raise ValueError("invalid stage round count")
        self.index, self.rounds = index, rounds

    @property
    def active(self):
        return deepcopy(self.stages[self.index])

    def snapshot(self):
        return dict(stages=deepcopy(self.stages), index=self.index, rounds=self.rounds)

    def replace_plan(self, stages):
        """An initial proposal or replan must preserve every active requirement."""
        proposed = _normalize_agent_stages(stages, self.final_subgates)
        if not set(self.active["required_subgates"]) <= set(proposed[0]["required_subgates"]):
            raise ValueError("cannot replan to a weaker stage")
        self.stages = proposed
        self.index = self.rounds = 0

    def apply(self, suggestion: dict, *, passed: bool) -> dict:
        self.rounds += 1
        before = self.active
        if not isinstance(suggestion, dict):
            suggestion = {}
        decision = suggestion.get("decision", "stay")
        record = dict(requested=decision if isinstance(decision, str) else "invalid",
                      applied="stay", stage=before["id"], reason=str(suggestion.get("reason", ""))[:400])
        if decision == "advance" and passed is True and self.index + 1 < len(self.stages):
            self.index += 1
            self.rounds = 0
            record["applied"] = "advance"
        elif decision == "replan":
            try:
                self.replace_plan(suggestion.get("new_stages"))
                record["applied"] = "replan"
            except ValueError as exc:
                record["refused"] = str(exc)
        elif decision == "evolve_gate":
            # A change to the measuring instrument needs a new baseline and task contract.
            record["gate_feedback"] = str(suggestion.get("gate_feedback") or record["reason"])[:400]
            record["refused"] = "evaluation is frozen for this campaign"
        record["next_stage"] = self.active["id"]
        return record
