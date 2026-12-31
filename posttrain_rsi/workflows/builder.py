# SPDX-License-Identifier: Apache-2.0
# Adapted from PostTrain-RSI's campaign profile and RedRSI-RL's default_workflow.yaml.
# Modified to bind arbitrary task scopes, without interpreting agent-generated text.
"""Instantiate the program-owned workflow before the planner runs."""
from __future__ import annotations

from collections.abc import Sequence
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

from .scheduler import parse_graph
from .yaml_lite import load_yaml_file


@dataclass(frozen=True)
class Scope:
    """Stable task index, role and allowed paths for one explorer and its probe."""

    index: int
    role: str
    paths: tuple[str, ...]


def build_workflow(scopes: Sequence[Scope], *, devices: int, timeout: int,
                   name: str = "posttrain_rsi", adaptive: bool = False, evolve: bool = True,
                   verify_role: str = "Verify candidate") -> dict:
    """Bind task scopes to the packaged topology. No node depends on a model response yet."""
    if not scopes or any(type(s.index) is not int or s.index < 0 for s in scopes):
        raise ValueError("At least one scope with a nonnegative integer index is required")
    if len(set(s.index for s in scopes)) != len(scopes):
        raise ValueError("Scope indices must be distinct")
    if any(not isinstance(s.paths, (list, tuple)) or not s.paths for s in scopes):
        raise ValueError("Each scope must declare the paths it may edit")
    workflow = load_yaml_file(Path(__file__).with_name("templates") / "default.yaml")
    workflow["name"] = name
    width = len(scopes)
    workflow["evolution_policy"].update(min_fork_width=1 if adaptive else width,
                                        max_fork_width=width, plateau_expand_fork=adaptive,
                                        enable_self_evolution=evolve)
    template = {node["type"]: node for node in workflow["nodes"]}
    nodes = [template["plan"]]
    for kind in ("explore", "probe"):
        for scope in scopes:
            node = deepcopy(template[kind])
            node.update(id=f"{kind}_{scope.index}", role=f"{scope.role} {kind}",
                        branch_id=f"branch_{scope.index}", scope_globs=list(scope.paths))
            if kind == "probe":
                node["depends_on"] = [f"explore_{scope.index}"]
            nodes.append(node)
    template["merge"]["depends_on"] = [n["id"] for n in nodes if n["type"] == "probe"]
    template["verify"]["role"] = verify_role
    nodes.extend(template[k] for k in ("merge", "verify", "evolve"))
    paths = list(dict.fromkeys(path for scope in scopes for path in scope.paths))
    for node in nodes:
        if node["type"] in ("plan", "merge", "verify"):
            node["scope_globs"] = paths.copy()
        if node["type"] in ("probe", "verify"):
            node["resources"].update(gpus=devices, affinity="full_node" if devices else "none",
                                     timeout_s=timeout, mem_gb=devices * 40 if devices else 4)
    workflow["nodes"] = nodes
    parse_graph(workflow)
    return workflow
