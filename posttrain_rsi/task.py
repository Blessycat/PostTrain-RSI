"""The composition boundary. A task binds trusted code to a resource-constrained workflow."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Callable, Protocol
from pathlib import Path

from .kernel.stage import StageManager
from .kernel.strategy import LoopPolicy
from .workflows.builder import Scope, build_workflow
from .workflows.scheduler import parse_graph

if TYPE_CHECKING:
    from .agents.client import AgentClient
    from .agents.memory import MemoryBank
    from .agents.stage_planner import StagePlanner
    from .evaluation.evaluator import Evaluator
    from .kernel.session import TaskSession
    from .workflows.scheduler import DAGNode


@dataclass(frozen=True)
class NodeContext:
    """Agent inputs for a single DAG node. The controller never exposes its mutable state."""
    step: int
    node: DAGNode
    worktree: Path
    best: dict
    working: dict
    stage: dict
    recent: list[str]
    session: TaskSession
    client: AgentClient | None
    memory: MemoryBank | None
    proposal: dict | None = None


class Planning(Protocol):
    def propose(self, context: NodeContext) -> dict: ...


class Exploration(Protocol):
    def explore(self, context: NodeContext, plan_response: str) -> dict: ...
    def allowed(self, node: DAGNode, changed: list[str]) -> bool: ...


@dataclass(frozen=True, kw_only=True)
class Task:
    """Every task supplies a loop policy, an evaluator with metrics and an initial DAG.

    A task may enable incremental working commits with a cumulative, named checklist.
    Publisher hooks receive a run path or immutable copies, never promotion authority.
    """
    label: str
    goal: str
    loop: LoopPolicy
    planner: Planning
    explorer: Exploration
    evaluator: Evaluator
    workflow: dict
    resources: tuple[int, ...] = ()
    device: str = "cpu"
    settings_files: tuple[str, ...] = ()
    stages: tuple[dict, ...] = ()
    allow_working: bool = False
    stage_planner: StagePlanner | None = None
    client: AgentClient | None = None
    memory: MemoryBank | None = None
    metadata: dict = field(default_factory=dict)
    tags: tuple[str, ...] = ()
    fidelity: Callable[[dict, int], dict] | None = None
    refresh: Callable[[Path], None] | None = None
    summary: Callable[[dict, dict, Path], dict] | None = None
    revision: str = "1"

    @property
    def metrics(self):
        return self.evaluator.metrics

    @property
    def stage_contract(self):
        return self.stages or (dict(id="optimize", objective=self.goal, required_subgates=[]),)

    @property
    def final_subgates(self):
        return tuple(self.stage_contract[-1].get("required_subgates", ()))

    def __post_init__(self):
        if not self.label or not self.goal or not self.revision:
            raise ValueError("task label, goal and revision are required")
        if (any(type(i) is not int or i < 0 for i in self.resources)
                or len(set(self.resources)) != len(self.resources)):
            raise ValueError("expected distinct nonnegative resource IDs")
        StageManager(self.stage_contract, final_subgates=self.final_subgates)
        if self.allow_working and not self.final_subgates:
            raise ValueError("working versions require an explicit final checklist")
        nodes = parse_graph(self.workflow)
        for node in nodes:
            if node.resources.gpus > len(self.resources):
                raise ValueError(f"insufficient resources for {node.id}")
            if node.type == "verify" and node.resources.gpus != len(self.resources):
                raise ValueError("verification must match the task resource group")

    def contract(self) -> dict:
        """Persist only comparable settings, never provider credentials or Python objects."""
        def identity(obj):
            cls = type(obj)
            return f"{cls.__module__}.{cls.__qualname__}"

        return dict(label=self.label, goal=self.goal, revision=self.revision, device=self.device,
                    evaluation=dict(implementation=identity(self.evaluator),
                                    rules=self.evaluator.contract(), metrics=identity(self.metrics)),
                    resources=list(self.resources), settings_files=list(self.settings_files),
                    stages=list(self.stage_contract), allow_working=self.allow_working,
                    agent_stages=self.stage_planner is not None,
                    confirm_pairs=self.loop.confirm_pairs, min_gain=self.loop.min_gain,
                    metric=dict(name=self.metrics.name, direction=self.metrics.direction, unit=self.metrics.unit),
                    metadata=self.metadata, workflow=self.workflow)


@dataclass(frozen=True)
class TaskBuilder:
    """Expand task scopes into the packaged graph. Custom workflows may use Task directly."""
    scopes: tuple[Scope, ...]
    resources: tuple[int, ...] = ()
    timeout: int = 300
    adaptive: bool = False
    evolve: bool = True
    name: str = "posttrain_rsi"
    verify_role: str = "Verify candidate"

    def workflow(self) -> dict:
        return build_workflow(self.scopes, devices=len(self.resources), timeout=self.timeout,
                              adaptive=self.adaptive, evolve=self.evolve, name=self.name,
                              verify_role=self.verify_role)

    def build(self, **components) -> Task:
        return Task(workflow=self.workflow(), resources=self.resources, **components)
