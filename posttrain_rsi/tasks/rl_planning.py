# SPDX-License-Identifier: Apache-2.0
# Adapted from HV-RSI/verl_rsi/planning.py and RedRSI-RL/core/controller.py
# (redai-studio, ad8ba7b). PostTrain-RSI owns RL prompts and bounded policies here.
"""Compose RL planning from adapter scopes and task-independent agent nodes."""
from __future__ import annotations

import json

from posttrain_rsi.agents.client import validate_agent as validate_provider
from posttrain_rsi.agents.explorer import Explorer, in_scope
from posttrain_rsi.agents.planner import Planner
from posttrain_rsi.kernel.storage import dump
from ..adapters import binding, scopes
from verl_rsi.diagnostics import evidence_for_planner
from .rl_worker import read_knobs


def validate_agent(cfg):
    """Resolve a provider only for model-driven modes."""
    if cfg["agent"] == "search":
        if cfg["model"] or cfg["allow_source_edits"]:
            raise ValueError("search does not accept --model or --allow-source-edits")
        return ""
    if cfg["agent"] == "grid":
        if cfg["rounds"] != 1 or cfg["model"] or cfg["allow_source_edits"]:
            raise ValueError("grid requires --rounds 1, no --model and no --allow-source-edits")
        return ""
    return validate_provider(cfg)


def observations(metrics):
    phases = metrics.get("details", {}).get("phase_seconds", {})
    return {"tokens_per_s": metrics.get("tokens_per_s"), "step_time_s": metrics.get("step_time_s"),
            "phase_seconds": phases, "largest_reported_phase": max(phases, key=phases.get) if phases else None,
            "profile": metrics.get("details", {}).get("profile", {})}


class RLPlanner(Planner):
    def __init__(self, cfg):
        self.cfg = cfg
        self.adapter = binding(cfg)
        super().__init__(f"{self.adapter.description(cfg)} {cfg.get('goal', '')}".strip())

    def propose(self, context) -> dict:
        cfg, branches = self.cfg, scopes(self.cfg)
        seen = observations(context.best)
        if cfg.get("profile_base"):
            seen["original_baseline_diagnostic"] = evidence_for_planner(cfg["profile_base"])
        if cfg["agent"] == "search":
            i = cfg["switch_search"]["branch"]
            proposal = context.proposal
            if not proposal or set(proposal["settings"]) != set(branches[i].switches):
                raise ValueError("switch search cannot change the declared scope")
            proposals = {f"explore_{i}": proposal["settings"]}
            return {"plan_response": json.dumps(proposals), "hits": [], "observations": seen,
                    "search": proposal}
        if cfg["agent"] == "grid":
            proposals = {f"explore_{i}": b.grid for i, b in enumerate(branches) if b.grid is not None}
            return {"plan_response": json.dumps(proposals), "hits": [], "observations": seen}

        hints = " ".join(f"{b.role} can tune {', '.join(b.knobs)}." for b in branches)
        if cfg.get("allow_source_edits"):
            hints += " " + " ".join(f"{b.role} may edit Python under {', '.join(b.source_dirs)}."
                                     for b in branches if b.source_dirs)
        details = (
            f"Current best: {json.dumps(seen)}. These optional timers can overlap, do not sum them.\n"
            f"Current settings: {json.dumps(read_knobs(context.worktree, cfg))}. "
            f"Workload: {json.dumps(cfg['workload'])}.\n"
            f"Devices: {cfg['policy']['devices']}. Full evaluation: {cfg['policy']['steps']} steps. "
            f"Probes: {cfg['probe_steps']} steps. Minimum probe speedup: {cfg['probe_min_speedup']}.\n"
            "Propose one concrete, distinct optimization for each available branch, and why it could help. "
            "Use measured timings where available. Avoid repeating rejected proposals. "
            "Use the profile to predict which operation or wait the change will alter. "
            f"{hints} {self.adapter.hints(cfg)}"
        )
        return self._plan(context, seen, details, query_hint=seen["largest_reported_phase"] or "")


def branch_for(cfg, node_id):
    name, _, index = node_id.rpartition("_")
    branches = scopes(cfg)
    if (name not in ("explore", "probe") or not index.isascii() or not index.isdecimal()
            or int(index) >= len(branches) or str(int(index)) != index):
        raise ValueError("unknown Explorer branch")
    return branches[int(index)]


class RLExplorer:
    """Assign one adapter scope per call so parallel branches share no mutable state."""

    def __init__(self, cfg):
        self.cfg = cfg

    def _editor(self, branch):
        cfg = self.cfg
        goal = f"{binding(cfg).description(cfg)}. Device: {cfg.get('device', 'cuda')}. Goal: {cfg.get('goal', '')}"
        edits = cfg.get("allow_source_edits") is True and cfg.get("agent") not in ("grid", "search", "demo")
        return Explorer(goal, source_dirs=branch.source_dirs, allow_source_edits=edits)

    def allowed(self, node, changed: list[str]) -> bool:
        try:
            branch = branch_for(self.cfg, node.id)
        except ValueError:
            return False
        editor = self._editor(branch)
        return all(in_scope(node, name) if name == branch.filename else editor.allowed(node, [name])
                   for name in changed)

    def explore(self, context, plan_response: str) -> dict:
        cfg, node, worktree = self.cfg, context.node, context.worktree
        branch = branch_for(cfg, node.id)
        filename, definitions = branch.filename, branch.knobs
        values = read_knobs(worktree, cfg)
        current = {key: type(default)(values[var]) for key, (var, default, _, _) in definitions.items()}

        def settings(changes):
            if not isinstance(changes, dict) or not changes.keys() <= definitions.keys():
                raise ValueError("Explorer changed an unsupported key")
            for key, value in changes.items():
                _, default, low, high = definitions[key]
                if type(value) is not type(default) or not low <= value <= high:
                    raise ValueError(f"{key} must be {type(default).__name__} in [{low}, {high}]")
            if not changes or current | changes == current:
                return {}
            return {filename: json.dumps(current | changes, indent=2, ensure_ascii=False, allow_nan=False) + "\n"}

        if cfg["agent"] in ("grid", "search"):
            changes = json.loads(plan_response)[node.id]
            if node.type != "explore" or not in_scope(node, filename):
                raise ValueError("settings outside Explorer scope")
            if cfg["agent"] == "search" and set(changes) != set(branch.switches):
                raise ValueError("switch search cannot change the declared scope")
            if cfg["agent"] == "grid" and changes != branch.grid:
                raise ValueError("grid differs from the declared proposal")
            settings(changes)
            dump(worktree / filename, current | changes)
            read_knobs(worktree, cfg)
            return {"summary": json.dumps(changes)}

        bounds = {key: [lower, upper] for key, (_, _, lower, upper) in definitions.items()}
        instructions = (
            f"Your only config is {filename}. Current values: {json.dumps(current)}. "
            f"Allowed inclusive ranges: {json.dumps(bounds)}. Preserve the numeric type of each current value. "
            "Preserve unmodified settings, training workload and backend identity."
        )
        cli = context.client.resolve_backend() == "cli"
        if cli:
            instructions += f" Directly edit the flat JSON object {filename} in the worktree root, creating it if needed."
        out = self._editor(branch).explore(context, plan_response, instructions=instructions, settings=settings)
        if not cli:
            read_knobs(worktree, cfg)
        return out
