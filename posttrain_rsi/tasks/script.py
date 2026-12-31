# SPDX-License-Identifier: Apache-2.0
"""Compose a Recipe + Gate into the existing controller. No RL binding required."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import tempfile

from ..agents.client import AgentClient, agent_config, validate_agent
from ..agents.explorer import Explorer, MAX_FILES, matches_globs
from ..agents.gate import stage_gate
from ..agents.memory import MemoryBank
from ..agents.planner import Planner
from ..evaluation.script import ScriptEvaluator, pinned_gate
from ..execution.checkout import prepare_target
from ..kernel.controller import RSIController
from ..kernel.storage import dump
from ..kernel.strategy import LoopPolicy
from ..recipe import normalize
from ..report import refresh
from ..task import Scope, TaskBuilder


class Replay:
    """Reproduce specified edits, never replay a claimed measurement."""

    def __init__(self, cfg):
        self.batches = cfg["candidates"]
        self.protected = cfg["protected"]
        for batch in self.batches:
            if not isinstance(batch, list) or not 0 < len(batch) <= MAX_FILES:
                raise ValueError("expected a nonempty batch of file edits")
            seen = set()
            for edit in batch:
                if (not isinstance(edit, dict) or set(edit) not in ({"path", "content"}, {"path", "old", "new"})
                        or not all(isinstance(v, str) for v in edit.values())):
                    raise ValueError("expected a text edit with path and content or old/new")
                name = edit["path"]
                if (name in seen or name in self.protected or
                        sum(matches_globs(paths, name) for paths in cfg["scopes"].values()) != 1):
                    raise ValueError(f"candidate needs exactly one authorized scope: {name}")
                seen.add(name)

    def propose(self, context):
        return {"plan_response": f"Apply the declared edits for round {context.step}."}

    def explore(self, context, plan_response):
        edits = [edit for edit in self.batches[context.step - 1]
                 if self.allowed(context.node, [edit["path"]])]
        return Explorer._apply(context, edits)

    def allowed(self, node, changed):
        return all(name not in self.protected and matches_globs(node.resources.scope_globs, name)
                   for name in changed)


def _builder(cfg):
    scopes = tuple(Scope(i, role, tuple(paths)) for i, (role, paths) in enumerate(cfg["scopes"].items()))
    return TaskBuilder(scopes, tuple(cfg["resources"]), name="recipe", timeout=cfg["timeout"],
                       adaptive=cfg["adaptive"], evolve=cfg["evolve"])


def _task(cfg, run, client):
    evaluator = ScriptEvaluator(cfg)
    if cfg["candidates"]:
        planner = explorer = Replay(cfg)
    else:
        goal = (f"{cfg['goal']}. Metric: {cfg['metric']}. Constraints: {cfg['constraints']}. "
                f"Editable scopes: {cfg['scopes']}.")
        planner = Planner(goal, evidence=lambda ctx: evaluator.selected(ctx.best))
        explorer = Explorer(goal, allow_source_edits=True, scoped_files=True, protected=cfg["protected"])
    memory = MemoryBank(run / "lessons.json", run,
                        indexes={k: Path(v["path"]) for k, v in cfg["indexes"].items()})
    if memory.index_digests != {k: v["sha256"] for k, v in cfg["indexes"].items()}:
        raise ValueError("external reference index changed since launch")

    def summary(baseline, best, repo):
        return dict(baseline_value=evaluator.metrics.compute(baseline),
                    best_value=evaluator.metrics.compute(best), report=str(run / "report.html"))

    return _builder(cfg).build(
        label=cfg["name"], goal=cfg["goal"], planner=planner, explorer=explorer,
        loop=LoopPolicy(max_steps=cfg["rounds"], confirm_pairs=cfg["confirm_pairs"], min_gain=cfg["min_gain"]),
        client=client, evaluator=evaluator, device=cfg["device"], memory=memory, summary=summary,
        refresh=refresh, metadata={"task": "recipe", "gate_mode": cfg["measurement"]["mode"]})


def _client(cfg, run, *, baseline_only=False):
    if cfg["candidates"]:
        return None
    if not baseline_only or cfg["measurement"]["mode"] == "goal":
        validate_agent(cfg)
    return AgentClient(agent_config(cfg, run))


def launch(job, directory, *, check_only=False, baseline_only=False, allow_generated_gate=False,
           recipe_path=None):
    cfg = normalize(job, directory)
    repo = Path(cfg["repo"])
    if recipe_path is not None and recipe_path.resolve().is_relative_to(repo):
        cfg["protected"].append(recipe_path.resolve().relative_to(repo).as_posix())
    if cfg["candidates"]:
        Replay(cfg)
    workflow = _builder(cfg).workflow()
    # Use the same clean checkout requirement for a preflight and a real launch.
    def git(*args):
        return subprocess.check_output(["git", "--no-optional-locks", "-c", "core.hooksPath=/dev/null",
                                        *args], cwd=repo, text=True).strip()

    if git("status", "--porcelain"):
        raise ValueError("the input repository must be clean")
    cfg["base"] = git("rev-parse", "--verify", "HEAD")
    mode = cfg["measurement"]["mode"]
    if check_only:
        return dict(task="recipe", mode=mode, metric=cfg["metric"], base=cfg["base"],
                    resources=cfg["resources"], nodes=[n["id"] for n in workflow["nodes"]])
    out = Path(cfg["out"])
    out.mkdir(parents=True, exist_ok=True)
    run = Path(tempfile.mkdtemp(dir=out, prefix="recipe-"))
    client = _client(cfg, run, baseline_only=baseline_only)
    prepare_target(repo, run, expected=cfg["base"])
    staged = stage_gate(run, cfg, client)
    if mode == "goal" and not allow_generated_gate:
        return dict(status="gate_draft", run=str(run), gate=str(staged), sha256=cfg["measurement"]["sha256"],
                    next="Review the script, then pass its path to up with --gate.")
    task = _task(cfg, run, client)
    dump(run / "recipe.json", cfg, "x")
    return RSIController(run, config=cfg).run(task, pause_after=0 if baseline_only else cfg["pause_after"])


def resume(run: Path, rounds=None):
    path = run / "recipe.json"
    if path.is_symlink() or not path.is_file():
        raise ValueError("missing or linked recipe")
    cfg = json.loads(path.read_bytes())
    if cfg.get("kind") != "recipe" or cfg.get("version") != 1:
        raise ValueError("unsupported frozen recipe")
    if cfg["candidates"] and rounds is not None and rounds > len(cfg["candidates"]):
        raise ValueError("resume would exceed the declared candidate batches")
    if cfg["measurement"]["mode"] != "cmd":
        pinned_gate(run, cfg["measurement"])
    client = _client(cfg, run)
    return RSIController(run, config=cfg).run(_task(cfg, run, client), resume=True, max_steps=rounds)
