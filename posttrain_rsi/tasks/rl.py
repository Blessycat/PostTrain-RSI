# SPDX-License-Identifier: Apache-2.0
# Reorganized from HV-RSI/verl_rsi/tasks/rl.py and runner.py.
"""Assemble the RL task. All resource names, prompts, quality rules and engine choices end here."""
from __future__ import annotations

from copy import deepcopy
from functools import partial
from pathlib import Path

from verl_rsi.devices import selection
from verl_rsi.report import refresh_report

from ..adapters import binding, scopes
from ..agents.client import AgentClient, agent_config
from ..agents.memory import MemoryBank
from ..agents.stage_planner import StagePlanner
from ..kernel.strategy import LoopPolicy, SwitchSearch
from ..task import Task, TaskBuilder, Scope
from .rl_evaluation import RLEvaluator
from .rl_fidelity import plan_fidelity
from .rl_planning import RLExplorer, RLPlanner
from .rl_worker import read_knobs


def workflow_builder(cfg: dict) -> TaskBuilder:
    """Bind the adapter's authorized edit sets to a reusable graph template."""
    adapter = binding(cfg)
    _, ids = selection(cfg)
    entries = []
    for i, branch in enumerate(scopes(cfg)):
        if cfg["agent"] == "grid" and branch.grid is None:
            continue
        if cfg["agent"] == "search" and i != cfg["switch_search"]["branch"]:
            continue
        paths = (branch.filename,)
        if cfg["allow_source_edits"]:
            paths += tuple(d + "**/*.py" for d in branch.source_dirs)
        entries.append(Scope(i, branch.role, paths))
    if not entries:
        raise ValueError("no active tuning scope")
    name = "_".join(("hv_rsi", adapter.name, adapter.algorithm.lower(),
                     cfg["rollout_backend"], adapter.training_backend))
    return TaskBuilder(tuple(entries), tuple(map(int, ids.split(","))), timeout=cfg["timeout"],
                       name=name, adaptive=cfg["adaptive"], evolve=cfg["evolve"],
                       verify_role=f"{adapter.algorithm} parity and throughput")


def build_rl_task(cfg: dict, run: Path, *, client=None, runtime=None) -> Task:
    """One binding for real runs, resumes, deterministic search and the offline tutorial."""
    cfg = deepcopy(cfg)
    adapter = binding(cfg)
    device, _ = selection(cfg)
    if client is None and cfg["agent"] not in ("grid", "search"):
        client = AgentClient(agent_config(cfg, run))
    path = run / "demo_memory.json" if cfg.get("simulation") else adapter.bank_path(run.parent, cfg)
    indexes = cfg.get("indexes", {})
    memory = MemoryBank(path, run, references=adapter.references, engines=tuple(adapter.rollouts),
                        indexes={kind: Path(data["path"]) for kind, data in indexes.items()})
    if memory.index_digests != {kind: data["sha256"] for kind, data in indexes.items()}:
        raise ValueError("external reference index changed since launch")

    def search(state):
        history = state.setdefault("search_history", [])
        if len(history) != state["current_step"]:
            raise ValueError("search history differs from completed round count")
        if "search_prior" not in state:
            state["search_prior"] = adapter.switch_prior(cfg, state["baseline_metrics"])
        return SwitchSearch(cfg["switch_search"]["initial"], history,
                            priority=state["search_prior"].get("order", ()))

    def summary(baseline, best, repo):
        return dict(warnings=baseline["details"].get("warnings", []),
                    baseline_tps=baseline["tokens_per_s"], best_tps=best["tokens_per_s"], speedup=best["speedup"],
                    best_settings=read_knobs(repo, cfg))

    loop = LoopPolicy(max_steps=cfg["rounds"], confirm_pairs=cfg.get("confirm_pairs", 0),
                      min_gain=cfg.get("min_gain", 0.0), search=search if cfg["agent"] == "search" else None)
    return workflow_builder(cfg).build(
        label=adapter.description(cfg), goal=cfg.get("goal") or adapter.description(cfg), loop=loop,
        planner=RLPlanner(cfg), explorer=RLExplorer(cfg), client=client, memory=memory,
        stage_planner=StagePlanner(client) if cfg.get("agent_stages") else None,
        evaluator=RLEvaluator(cfg, adapter, device, runtime=runtime),
        settings_files=tuple(branch.filename for branch in scopes(cfg)),
        device=device, metadata=adapter.metadata(cfg), revision=str(adapter.revision),
        tags=(device, adapter.name, cfg["rollout_backend"], adapter.training_backend, adapter.algorithm.lower()),
        fidelity=partial(plan_fidelity, cfg), refresh=refresh_report, summary=summary)
