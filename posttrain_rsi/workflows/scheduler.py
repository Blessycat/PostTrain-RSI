# SPDX-License-Identifier: Apache-2.0
# Original work copyright RedRSI-RL contributors (redai-studio/RedRSI-RL, ad8ba7b).
# Modified for PostTrain-RSI: typed branch wiring, bounded workers and task-neutral telemetry.
"""Critical-path scheduling over a validated, task-supplied execution DAG."""
from __future__ import annotations

from collections import Counter, deque
import concurrent.futures
import dataclasses
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from ..execution.resources import BuddyGPUAllocator, ExecutionNamespace, ResourceTuple
from ..execution.workspace import Workspace, valid_identifier

VALID_NODE_TYPES = ("plan", "explore", "probe", "merge", "verify", "evolve")


@dataclass
class DAGNode:
    r"""Single node $v \in V_t$ in the multi-agent execution DAG."""

    id: str
    role: str
    type: str
    depends_on: list[str]
    resources: ResourceTuple
    branch_id: str | None = None

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "DAGNode":
        if not isinstance(raw, dict):
            raise ValueError("Each workflow node must be a mapping")
        ntype = raw.get("type")
        if ntype not in VALID_NODE_TYPES:
            raise ValueError(f"Node {raw.get('id')}: invalid type {ntype!r}")
        res_raw = raw.get("resources", {})
        if not isinstance(res_raw, dict):
            raise ValueError("Node resources must be a mapping")
        gpus = res_raw.get("gpus", 0)
        if type(gpus) is not int:
            raise ValueError("gpus must be a nonnegative integer")
        deps, paths = raw.get("depends_on", []), raw.get("scope_globs", [])
        if not isinstance(deps, list) or not all(valid_identifier(d) for d in deps) or len(deps) != len(set(deps)):
            raise ValueError("depends_on must be a list of distinct node IDs")
        if not isinstance(paths, list) or any(
            not isinstance(p, str) or not p or Path(p).is_absolute()
            or ".." in Path(p).parts or ".git" in Path(p).parts for p in paths
        ):
            raise ValueError("scope_globs must be relative to the workspace")
        affinity = str(res_raw.get("affinity", "none"))
        if gpus == 2 and affinity == "none":
            affinity = "nvlink_pair"
        elif gpus == 4 and affinity == "none":
            affinity = "socket_quad"
        elif gpus in (8, 16) and affinity == "none":
            affinity = "full_node"
        rt = ResourceTuple(
            gpus=gpus,
            affinity=affinity,
            mem_gb=float(res_raw.get("mem_gb", 4.0 if gpus == 0 else gpus * 20.0)),
            est_duration_s=float(res_raw.get("est_duration_s", 2.0)),
            timeout_s=res_raw.get("timeout_s", 180),
            scope_globs=paths.copy(),
        )
        rt.validate()
        node_id = raw.get("id")
        branch_id = raw.get("branch_id")
        if not valid_identifier(node_id) or (branch_id is not None and not valid_identifier(branch_id)):
            raise ValueError("Invalid workflow node or branch ID")
        if branch_id is None and "_" in node_id and ntype == "explore":
            suffix = node_id.rsplit("_", 1)[-1]
            if suffix.isdigit():
                branch_id = f"branch_{suffix}"
        return cls(
            id=node_id,
            role=str(raw.get("role", node_id)),
            type=ntype,
            depends_on=deps.copy(),
            resources=rt,
            branch_id=branch_id,
        )


@dataclass
class SchedulerTelemetry:
    """Closed-loop scheduler telemetry vector $\\mathbf{\\Psi}_t$ fed to `WorkflowEvolver`."""

    step: int
    step_wall_s: float
    gang_wait_s: float
    gang_wait_ratio: float
    gpu_fragmentation: float
    cpu_to_gpu_bubble_s: float
    mvcc_conflict_rate: float
    mvcc_conflicts: int
    mvcc_merged_branches: int
    rung_abort_rate: float
    rung_aborted_probes: int
    total_probes: int
    conflicting_files: list[str] = field(default_factory=list)
    measured_probes: int = 0
    probe_outcomes: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


def _validate_acyclic(nodes: list[DAGNode]) -> None:
    id_map = {n.id: n for n in nodes}
    if len(id_map) != len(nodes):
        raise ValueError("Duplicate node IDs in workflow DAG")
    indeg: dict[str, int] = {n.id: 0 for n in nodes}
    children: dict[str, list[str]] = {n.id: [] for n in nodes}
    for n in nodes:
        for dep in n.depends_on:
            if dep not in id_map:
                raise ValueError(f"Node {n.id!r} depends on unknown node {dep!r}")
            indeg[n.id] += 1
            children[dep].append(n.id)

    queue = deque(nid for nid, d in indeg.items() if d == 0)
    visited = 0
    while queue:
        cur = queue.popleft()
        visited += 1
        for ch in children[cur]:
            indeg[ch] -= 1
            if indeg[ch] == 0:
                queue.append(ch)
    if visited != len(nodes):
        raise ValueError("Cycle detected in workflow.yaml DAG")


def parse_graph(workflow: dict[str, Any]) -> list[DAGNode]:
    """Check new, evolved and resumed graphs against one execution contract."""
    if not isinstance(workflow, dict) or not isinstance(workflow.get("nodes"), list) or not workflow["nodes"]:
        raise ValueError("Workflow needs a nonempty list of nodes")
    nodes = [DAGNode.from_dict(raw) for raw in workflow["nodes"]]
    _validate_acyclic(nodes)
    by_type = {kind: [n for n in nodes if n.type == kind] for kind in VALID_NODE_TYPES}
    plans = by_type["plan"]
    explorers = {n.id: n for n in by_type["explore"]}
    probes, merges, checks, tails = (by_type[k] for k in ("probe", "merge", "verify", "evolve"))
    if len(plans) != 1 or plans[0].depends_on:
        raise ValueError("Expected a single root plan")
    if not explorers or any(n.depends_on != [plans[0].id] for n in explorers.values()):
        raise ValueError("Each explorer must consume the root plan")
    branches = [n.branch_id or n.id for n in explorers.values()]
    if len(set(branches)) != len(branches) or {"merged_candidate", "incumbent"}.intersection(branches):
        raise ValueError("Explorers must use distinct, non-reserved branch IDs")
    if (any(len(n.depends_on) != 1 for n in probes) or len(probes) != len(explorers)
            or {n.depends_on[0] for n in probes} != explorers.keys()):
        raise ValueError("Each explorer needs one probe")
    for probe in probes:
        source = explorers[probe.depends_on[0]]
        branch = source.branch_id or source.id
        if probe.branch_id is not None and probe.branch_id != branch:
            raise ValueError("Probe must use the associated explorer branch")
        probe.branch_id = branch
    if len(merges) != 1 or set(merges[0].depends_on) != {n.id for n in probes}:
        raise ValueError("Merge must depend on all probes")
    if len(checks) != 1 or checks[0].depends_on != [merges[0].id]:
        raise ValueError("Mandatory verification must follow merge")
    if len(tails) > 1 or (tails and tails[0].depends_on != [checks[0].id]):
        raise ValueError("Workflow evolution must follow verification")
    return nodes


NodeExecutorFn = Callable[[DAGNode, ExecutionNamespace, dict[str, dict[str, Any]]], dict[str, Any]]


class Scheduler:
    """Executes $G_t = (V_t, E_t)$ with 2D Buddy GPU allocation, MVCC, and telemetry."""

    def __init__(
        self,
        *,
        target_repo: Path,
        run_dir: Path,
        gpu_pool: list[int] | None = None,
        max_parallel_agents: int = 4,
        base_master_port: int = 29500,
        base_worker_port: int = 31000,
        settings_files: tuple[str, ...] | None = None,
    ) -> None:
        self.target_repo = target_repo.resolve()
        self.run_dir = run_dir.resolve()
        self.gpu_pool = list(gpu_pool or ())
        self.max_parallel_agents = max(1, max_parallel_agents)
        self.base_master_port = base_master_port
        self.base_worker_port = base_worker_port
        self.mvcc = Workspace(self.target_repo, self.run_dir / "worktrees", settings_files=settings_files)
        self._slot_counter = 0
        self._slot_lock = threading.Lock()

    def parse_workflow(self, workflow_dict: dict[str, Any]) -> list[DAGNode]:
        nodes = parse_graph(workflow_dict)
        for node in nodes:
            if node.resources.gpus > len(self.gpu_pool):
                raise ValueError(f"{node.id}: insufficient GPUs in scheduler pool")
        return nodes

    def _compute_bottom_level_priority(self, nodes: list[DAGNode]) -> dict[str, float]:
        """Critical-path bottom-level $\\hat{d}(v)$ priority for list scheduling."""
        id_map = {n.id: n for n in nodes}
        children: dict[str, list[str]] = {n.id: [] for n in nodes}
        for n in nodes:
            for dep in n.depends_on:
                children[dep].append(n.id)

        memo: dict[str, float] = {}

        def dfs(nid: str) -> float:
            if nid in memo:
                return memo[nid]
            node = id_map[nid]
            best_child = max((dfs(c) for c in children[nid]), default=0.0)
            memo[nid] = node.resources.est_duration_s + best_child
            return memo[nid]

        return {n.id: dfs(n.id) for n in nodes}

    def _allocate_namespace(
        self,
        step: int,
        node: DAGNode,
        gpu_ids: list[int],
        *,
        blocked: bool = False,
    ) -> ExecutionNamespace:
        with self._slot_lock:
            self._slot_counter += 1
            slot = self._slot_counter

        master_port = self.base_master_port + (slot % 200)
        port_min = self.base_worker_port + (slot % 200) * 16
        port_max = port_min + 15
        triton_dir = self.run_dir / "triton_cache" / f"s{step:03d}_{node.id}"
        triton_dir.mkdir(parents=True, exist_ok=True)

        # Only the scheduler assigns paths. A model's output cannot redirect a trial.
        if blocked:
            wt_path = self.target_repo
        elif node.type in ("explore", "probe"):
            wt_path = self.mvcc.ensure_branch_worktree(step, node.branch_id or node.id)
        elif node.type in ("merge", "verify"):
            wt_path = self.mvcc.ensure_branch_worktree(step, "merged_candidate")
        else:
            wt_path = self.target_repo

        cuda_str = ",".join(str(g) for g in gpu_ids)
        ns = ExecutionNamespace(
            slot_id=slot,
            gpu_ids=gpu_ids,
            cuda_visible_devices=cuda_str,
            master_port=master_port,
            port_min=port_min,
            port_max=port_max,
            triton_cache_dir=str(triton_dir),
            worktree_path=str(wt_path),
        )
        node.resources.namespace = ns
        return ns

    def execute(
        self,
        *,
        step: int,
        workflow_dict: dict[str, Any],
        executor_fn: NodeExecutorFn,
        should_pause_fn: Callable[[], bool] | None = None,
        needs_devices: Callable[[DAGNode, dict], bool] | None = None,
    ) -> dict[str, Any]:
        """Schedule and execute all nodes in $G_t$, returning node results, Gantt, and $\\mathbf{\\Psi}_t$."""
        nodes = self.parse_workflow(workflow_dict)
        priorities = self._compute_bottom_level_priority(nodes)
        allocator = BuddyGPUAllocator(self.gpu_pool)

        step_t0 = time.monotonic()
        pending: dict[str, DAGNode] = {n.id: n for n in nodes}
        running: dict[concurrent.futures.Future[dict[str, Any]], tuple[DAGNode, ExecutionNamespace, float]] = {}
        completed: dict[str, dict[str, Any]] = {}
        gantt_records: list[dict[str, Any]] = []

        first_gpu_active_t: float | None = None
        paused_early = False

        max_workers = self.max_parallel_agents + len(self.gpu_pool) + 1
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
            while pending or running:
                if should_pause_fn and should_pause_fn():
                    paused_early = True
                if paused_early and not running:
                    break

                # Find ready nodes sorted by critical-path priority (and full-gang priority)
                ready = [
                    n
                    for n in pending.values()
                    if all(dep in completed for dep in n.depends_on)
                ]
                ready.sort(
                    key=lambda n: (n.resources.affinity == "full_node", priorities[n.id]),
                    reverse=True,
                )

                launched_any = False
                if not paused_early:
                    for node in ready:
                        if len(running) >= max_workers:
                            break
                        if node.type in ("explore", "plan"):
                            active_agents = sum(n.type in ("explore", "plan") for n, _, _ in running.values())
                            if active_agents >= self.max_parallel_agents:
                                continue
                        upstream = {dep: completed[dep] for dep in node.depends_on}
                        # Empty branches and a merge with no survivors must not queue for the whole device group.
                        blocked = any(r.get("status") == "failed" for r in upstream.values())
                        if blocked or (node.resources.gpus and needs_devices and not needs_devices(node, upstream)):
                            node.resources.gpus = 0
                            node.resources.affinity = "none"
                        gpu_slice = allocator.try_acquire(node.resources.gpus, node.resources.affinity)
                        if gpu_slice is None:
                            continue

                        now = time.monotonic()
                        if node.resources.gpus > 0 and first_gpu_active_t is None:
                            first_gpu_active_t = now

                        ns = self._allocate_namespace(step, node, gpu_slice, blocked=blocked)
                        del pending[node.id]
                        if blocked:
                            fut = concurrent.futures.Future()
                            fut.set_result({"status": "failed", "error": "upstream node failed"})
                        else:
                            fut = pool.submit(executor_fn, node, ns, upstream)
                        running[fut] = (node, ns, now)
                        launched_any = True

                if not running:
                    if not pending:
                        break
                    time.sleep(0.02)
                    continue

                done, _ = concurrent.futures.wait(
                    list(running.keys()),
                    timeout=0.04 if not launched_any else 0.01,
                    return_when=concurrent.futures.FIRST_COMPLETED,
                )
                for fut in done:
                    node, ns, start_ts = running.pop(fut)
                    end_ts = time.monotonic()
                    allocator.release(ns.gpu_ids)
                    try:
                        res = fut.result()
                        if not isinstance(res, dict):
                            raise TypeError("Node execution must return a dictionary")
                    except Exception as exc:
                        res = {
                            "status": "failed",
                            "error": str(exc),
                            "worktree_path": ns.worktree_path,
                        }

                    if node.type in ("explore", "probe") and res.get("status") != "failed":
                        mod_files = self.mvcc.compute_modified_files(Path(ns.worktree_path))
                        node.resources.modified_files = mod_files
                        res["modified_files"] = mod_files
                    if res.get("status") == "failed":
                        res["rung_aborted"] = True
                    res["worktree_path"] = ns.worktree_path
                    completed[node.id] = res

                    gantt_records.append(
                        {
                            "step": step,
                            "node_id": node.id,
                            "role": node.role,
                            "type": node.type,
                            "depends_on": node.depends_on,
                            "gpus_requested": node.resources.gpus,
                            "affinity": node.resources.affinity,
                            "gpu_ids": ns.gpu_ids,
                            "master_port": ns.master_port,
                            "worker_ports": f"{ns.port_min}-{ns.port_max}",
                            "triton_cache_dir": ns.triton_cache_dir,
                            "worktree_path": ns.worktree_path,
                            "modified_files": res.get("modified_files", []),
                            "start_offset_s": round(start_ts - step_t0, 4),
                            "end_offset_s": round(end_ts - step_t0, 4),
                            "duration_s": round(end_ts - start_ts, 4),
                            "status": res.get("status", "ok"),
                            "rung_aborted": bool(res.get("rung_aborted", False)),
                            "relative_score": res.get("relative_score", res.get("speedup")),
                            "speedup": res.get("speedup"),  # Historical Gantt field
                        }
                    )

        step_wall_s = max(round(time.monotonic() - step_t0, 4), 1e-4)
        gang_wait_s, gpu_frag = allocator.metrics()
        cpu_bubble_s = (
            round(first_gpu_active_t - step_t0, 4)
            if first_gpu_active_t is not None
            else 0.0  # No scheduled device work means no wait for a first device trial.
        )

        probe_results = [
            completed[n.id] for n in nodes if n.type == "probe" and n.id in completed
        ]
        total_probes = len(probe_results)
        outcomes = Counter(r["probe_outcome"] for r in probe_results if "probe_outcome" in r)
        measured = sum(outcomes[k] for k in ("passed", "quality", "screen", "veto"))
        attempted = [r for r in probe_results if r.get("status") != "skipped"]
        aborted_probes = sum(1 for r in attempted if r.get("rung_aborted", False))
        rung_abort_rate = round(aborted_probes / len(attempted), 4) if attempted else 0.0

        merge_res = next(
            (completed[n.id] for n in nodes if n.type == "merge" and n.id in completed),
            {},
        )
        mvcc_info = merge_res.get("mvcc", {})

        telemetry = SchedulerTelemetry(
            step=step,
            step_wall_s=step_wall_s,
            gang_wait_s=gang_wait_s,
            gang_wait_ratio=round(min(1.0, gang_wait_s / step_wall_s), 4),
            gpu_fragmentation=gpu_frag,
            cpu_to_gpu_bubble_s=cpu_bubble_s,
            mvcc_conflict_rate=float(mvcc_info.get("mvcc_conflict_rate", 0.0)),
            mvcc_conflicts=int(mvcc_info.get("conflicting_pairs", 0)),
            mvcc_merged_branches=len(mvcc_info.get("merged_branches", [])),
            rung_abort_rate=rung_abort_rate,
            rung_aborted_probes=aborted_probes,
            total_probes=total_probes,
            measured_probes=measured,
            probe_outcomes=dict(outcomes),
            conflicting_files=list(mvcc_info.get("conflicting_files", [])),
        )

        return {
            "paused_early": paused_early,
            "completed_nodes": completed,
            "gantt": gantt_records,
            "telemetry": telemetry,
        }

    execute_step = execute


DAGResourceScheduler = Scheduler
