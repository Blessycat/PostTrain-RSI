# SPDX-License-Identifier: Apache-2.0
# Adapted from RedRSI-RL/evaluation/plan_agent.py and core/controller.py (ad8ba7b).
# PostTrain-RSI sends only compact evidence and uses task-defined checks.
"""Read-only stage proposals. Invalid text is an abstention, never an authorization."""
from __future__ import annotations

import json


def _proposal(text: str) -> dict:
    start_idx, end_idx = text.find("{"), text.rfind("}")
    if start_idx >= 0 and end_idx > start_idx:
        try:
            obj = json.loads(text[start_idx:end_idx + 1])
            if isinstance(obj, dict):
                return obj
        except (ValueError, RecursionError):
            pass
    return {}


class StagePlanner:
    def __init__(self, client):
        self.client = client

    def _ask(self, agent, prompt, cwd):
        answer = self.client.complete(prompt, agent_id=agent, cwd=cwd,
                                      include_history=False, write_access=False)
        return _proposal(answer.content)

    def initialize(self, *, goal, baseline, stages, cwd):
        prompt = (
            "Read only. Select the stages for this optimization. Do not edit files or run trials. "
            "Use cumulative required_subgates from the supplied contract. The last stage must "
            "contain every check. Never invent a new requirement. Return only JSON "
            '{"stages":[{"id":"...", "objective":"...", "required_subgates":[]}]}.\n'
            f"Goal: {goal}\nBaseline: {json.dumps(baseline)}\nContract: {json.dumps(stages)}"
        )
        return self._ask("stage_architect", prompt, cwd).get("stages")

    def evolve(self, *, plan, evidence, cwd):
        prompt = (
            "Read only. Review this round. Choose stay, advance after a passed stage, or replan. "
            "You may report a broken evaluation with evolve_gate. It will be recorded for review. "
            'Return only JSON {"decision":"stay","reason":"...", "new_stages":[],"gate_feedback":""}.\n'
            f"Plan: {json.dumps(plan)}\nEvidence: {json.dumps(evidence)}"
        )
        return self._ask("stage_evolver", prompt, cwd)
