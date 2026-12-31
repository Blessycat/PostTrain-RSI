# SPDX-License-Identifier: Apache-2.0
# Adapted from RedRSI-RL/core/redrsi_cli.py (ad8ba7b). An external gate,
# a command with measured outputs, or a goal, in descending priority.
"""Load a portable job without importing a training framework or executing its code."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import re
import shlex

from .agents.memory import read_index
from .evaluation.evaluator import _unique
from .evaluation.metrics import MetricSet
from .execution.resources import VALID_GPU_COUNTS
from .workflows.yaml_lite import _load_lite


def read(path: Path) -> dict:
    text = path.read_text(encoding="utf-8")
    # Consistent, duplicate-rejecting subset regardless of optional PyYAML.
    data = json.loads(text, object_pairs_hook=_unique) if text.lstrip().startswith("{") else _load_lite(text)
    if not isinstance(data, dict):
        raise ValueError("expected a recipe mapping")
    return data


def _mapping(value, fields, label):
    if not isinstance(value, dict) or not all(isinstance(k, str) for k in value):
        raise ValueError(f"expected {label} mapping")
    extra = value.keys() - set(fields.split())
    if extra:
        raise ValueError(f"unsupported {label} fields: {sorted(extra)}")
    return value


def _text(value, label):
    if not isinstance(value, str) or not value.strip() or "\0" in value:
        raise ValueError(f"expected nonempty {label}")
    return value


def _integer(value, key, minimum=1):
    if type(value) is not int or value < minimum:
        raise ValueError(f"invalid {key}, expected an integer >= {minimum}")
    return value


def _number(value, key):
    if type(value) not in (float, int) or not -math.inf < value < math.inf:
        raise ValueError(f"invalid {key}, expected a finite number")
    return value


def _metric_id(name):
    if not re.fullmatch(r"[a-zA-Z_][a-zA-Z0-9_./-]{0,95}", _text(name, "metric name")) or name in {
        "accepted", "returncode", "rung", "details", "stderr", "phase", "eval_wall_s",
        "passed_subgates", "final_accepted", "stage_accepted", "failed", "smoke_ok", "parity_ok",
    }:
        raise ValueError(f"invalid or reserved metric: {name}")
    return name


def _constraints(raw):
    if not isinstance(raw, dict):
        raise ValueError("constraints must map metric names to numeric bounds")
    for name, limits in raw.items():
        _metric_id(name)
        _mapping(limits, "min max max_abs_delta max_drop max_rel_delta", "constraint")
        for key, value in limits.items():
            if _number(value, key) < 0 and key in ("max_drop", "max_abs_delta", "max_rel_delta"):
                raise ValueError(f"{key} must be nonnegative")
        if not limits or limits.get("min", -math.inf) > limits.get("max", math.inf):
            raise ValueError(f"empty or inconsistent constraint on {name}")
    return raw


def _resources(hw):
    _mapping(hw, "gpus npus", "hardware")
    if not hw:
        return "cpu", []
    if len(hw) != 1:
        raise ValueError("choose gpus or npus")
    key, ids = next(iter(hw.items()))
    if isinstance(ids, str) and re.fullmatch(r"\d+(,\d+)*", ids):
        ids = list(map(int, ids.split(",")))
    if (not isinstance(ids, list) or not ids or len(ids) not in VALID_GPU_COUNTS
            or any(type(i) is not int or i < 0 for i in ids) or len(ids) != len(set(ids))):
        raise ValueError("invalid hardware device IDs")
    return ("cuda" if key == "gpus" else "npu"), ids


def _scopes(raw):
    if not isinstance(raw, dict) or not raw:
        raise ValueError("scopes must map branch roles to editable file globs")
    for role, patterns in raw.items():
        _text(role, "scope role")
        if not isinstance(patterns, list) or not patterns:
            raise ValueError("each scope needs at least one file or glob")
        for pattern in patterns:
            if any(not re.fullmatch(r"[A-Za-z0-9_*?][A-Za-z0-9_.*?-]*", part)
                   for part in _text(pattern, "glob").split("/")):
                raise ValueError(f"invalid relative scope: {pattern}")
    return raw


def normalize(job: dict, directory: Path) -> dict:
    _mapping(job, "repo out name goal agent rounds timeout pause_after hardware eval metric scopes "
             "candidates min_gain confirm_pairs adaptive fixed_workflow skill_index knowledge_index", "recipe")
    repo = (directory / _text(job.get("repo"), "repo")).resolve(strict=True)
    out = (directory / _text(job.get("out", "runs"), "out")).resolve()
    if not (repo / ".git").exists() or out.is_relative_to(repo):
        raise ValueError("use a Git checkout and an output directory outside it")
    spec = _mapping(job.get("eval", {}), "gate cmd constraints rule window", "eval")
    metric = job.get("metric", {})
    if isinstance(metric, str):
        metric = {"name": metric}
    _mapping(metric, "name direction unit", "metric")
    objective = MetricSet(_metric_id(metric.get("name", "primary_score")),
                          _text(metric.get("direction", "max"), "direction"), metric.get("unit", ""))
    device, ids = _resources(job.get("hardware", {}))
    protected = []
    if "gate" in spec:
        path = directory / _text(spec["gate"], "eval.gate")
        if path.suffix not in (".sh", ".py") or path.is_symlink() or not path.is_file():
            raise ValueError("eval.gate must be an existing .py or .sh file")
        path = path.resolve()
        if path.is_relative_to(repo):
            protected.append(path.relative_to(repo).as_posix())
        measurement = dict(mode="gate", source=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    elif "cmd" in spec:
        cmd = spec["cmd"]
        argv = shlex.split(cmd) if isinstance(cmd, str) else cmd
        if not isinstance(argv, list) or not argv:
            raise ValueError("eval.cmd must be a command or an argument list")
        for arg in argv:
            _text(arg, "command argument")
            if str(repo) in arg:
                raise ValueError("eval.cmd must address the candidate checkout using relative paths")
            if len(arg) < 240 and not arg.startswith("-") and not Path(arg).is_absolute():
                file = (repo / arg).resolve()
                if file.is_relative_to(repo) and file.is_file():
                    protected.append(file.relative_to(repo).as_posix())
        measurement = dict(mode="cmd", argv=argv)
    else:
        _text(job.get("goal"), "goal when no gate or command is supplied")
        measurement = dict(mode="goal")
    if "window" in spec:
        if measurement["mode"] != "cmd" or not spec.get("constraints"):
            raise ValueError("a training window needs eval.cmd and explicit quality constraints")
        window = _mapping(spec["window"], "steps warmup numerator denominator", "window").copy()
        count = _integer(window.get("steps"), "window.steps")
        if _integer(window.setdefault("warmup", 0), "warmup", 0) >= count:
            raise ValueError("warmup must leave at least one measured step")
        if {"numerator", "denominator"} & window.keys():
            keys = {_metric_id(window.get(k)) for k in ("numerator", "denominator")}
            if len(keys) != 2:
                raise ValueError("use different numerator and denominator fields")
        measurement["window"] = window
    if "rule" in spec:
        _text(spec["rule"], "eval.rule")
        if measurement["mode"] != "goal":
            raise ValueError("use numeric eval.constraints or a script to enforce a rule with gate/cmd")
    candidates = job.get("candidates")
    if "candidates" in job and (not isinstance(candidates, list) or not candidates):
        raise ValueError("candidates must be a nonempty list of edit batches")
    agent = job.get("agent", "replay" if candidates else "cli")
    if isinstance(agent, str):
        agent = {"backend": agent}
    _mapping(agent, "backend model", "agent")
    backend = agent.get("backend", "cli")
    model = agent.get("model", "")
    if backend not in ("cli", "codex", "openai", "anthropic", "replay") or not isinstance(model, str):
        raise ValueError("unsupported agent backend or model")
    if (backend == "replay") != bool(candidates) or (candidates and measurement["mode"] == "goal"):
        raise ValueError("offline replay requires candidates and an explicit gate or cmd")
    rounds = _integer(job.get("rounds", len(candidates) if candidates else 1), "rounds")
    if candidates and len(candidates) != rounds:
        raise ValueError("supply one candidate batch per round")
    if "pause_after" in job and _integer(job["pause_after"], "pause_after") > rounds:
        raise ValueError("pause_after exceeds rounds")
    if _number(job.get("min_gain", 0), "min_gain") < 0:
        raise ValueError("min_gain must be nonnegative")
    for key in ("adaptive", "fixed_workflow"):
        if key in job and type(job[key]) is not bool:
            raise ValueError(f"{key} must be boolean")
    if job.get("adaptive") and job.get("fixed_workflow"):
        raise ValueError("adaptive and fixed_workflow conflict")
    indexes = {}
    for kind in ("skill", "knowledge"):
        if kind + "_index" in job:
            path = directory / _text(job[kind + "_index"], "reference index")
            raw, _ = read_index(path, kind)
            indexes[kind] = dict(path=str(path.resolve()), sha256=hashlib.sha256(raw).hexdigest())

    return dict(kind="recipe", version=1, repo=str(repo), out=str(out), device=device, resources=ids,
                name=_text(job.get("name", repo.name), "name"),
                goal=_text(job.get("goal", f"Optimize {objective.name} ({objective.direction})"), "goal"),
                agent="cli" if backend == "codex" else backend, model=model,
                rounds=rounds, pause_after=job.get("pause_after"), indexes=indexes,
                adaptive=job.get("adaptive", False), evolve=not job.get("fixed_workflow", False),
                timeout=_integer(job.get("timeout", 3600), "timeout"),
                confirm_pairs=_integer(job.get("confirm_pairs", 0), "confirm_pairs", 0),
                min_gain=job.get("min_gain", 0), metric=vars(objective),
                measurement=measurement, constraints=_constraints(spec.get("constraints", {})),
                rule=spec.get("rule", ""), protected=protected, candidates=candidates,
                scopes=_scopes(job.get("scopes", {"source": ["**/*.py"]})))


def init(path, npus=None):
    hardware = ""
    if npus is not None:
        _resources({"npus": npus})
        hardware = f'hardware:\n  npus: "{npus}"\n'
    with path.open("x", encoding="utf-8") as fp:
        fp.write("""# Paths are relative to this recipe. Use --check-only for a preflight.
repo: ./project
out: ./runs
goal: Increase throughput without changing the workload or quality
metric: {name: tokens_per_s, direction: max, unit: tokens/s}
eval:
  gate: ./gate.py
scopes:
  engine: [src/**/*.py]
rounds: 3
confirm_pairs: 1
""" + hardware)
    return {"recipe": str(path.resolve())}
