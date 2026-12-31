# SPDX-License-Identifier: Apache-2.0
# Original work copyright RedRSI-RL contributors (redai-studio/RedRSI-RL, ad8ba7b).
# Modified for PostTrain-RSI: task-defined scopes, normalized objective and checkpoint recovery.
"""Adjust a DAG after each round using scheduler observations and verified scores."""
from __future__ import annotations

from copy import deepcopy
import math
from pathlib import Path
import time
from typing import Any

from .scheduler import SchedulerTelemetry, parse_graph
from ..kernel.storage import dump
from .yaml_lite import save_yaml_file


class WorkflowEvolver:
    """Keep branch templates, accepted best topology and streaks across checkpoints."""

    def __init__(self, workflow_path: Path, repo_history_dir: Path, run_history_dir: Path,
                 target_repo: Path | None = None) -> None:
        self.workflow_path = workflow_path.resolve()
        self.repo_history_dir = repo_history_dir.resolve()
        self.run_history_dir = run_history_dir.resolve()
        self.target_repo = target_repo
        self._seed: list[dict] = []
        self._best_workflow: dict | None = None
        self._best_yield = -1.0
        self._plateau_streak = 0
        self._regression_streak = 0

    def state_dict(self) -> dict:
        return deepcopy(dict(seed=self._seed, best_workflow=self._best_workflow,
                             best_yield=self._best_yield, plateau_streak=self._plateau_streak,
                             regression_streak=self._regression_streak))

    def load_state_dict(self, state: dict) -> None:
        self._seed = deepcopy(state.get("seed", []))
        self._best_workflow = deepcopy(state.get("best_workflow"))
        self._best_yield = float(state.get("best_yield", -1))
        self._plateau_streak = int(state.get("plateau_streak", 0))
        self._regression_streak = int(state.get("regression_streak", 0))

    @staticmethod
    def _validate_workflow_structure(wf: dict[str, Any]) -> tuple[bool, str]:
        """Every surviving explorer must feed a probe, then the merge, then verification."""
        try:
            parse_graph(wf)
        except (TypeError, KeyError, ValueError) as exc:
            return False, str(exc)
        return True, "ok"

    def _resize(self, nodes: list[dict], width: int) -> list[dict]:
        # Re-enable original branches rather than manufacturing unrelated roles, file
        # paths or resource limits. Keep earlier adjustments on still-active nodes.
        current = {n["id"]: n for n in nodes}
        explore = [n["id"] for n in self._seed if n["type"] == "explore"][:width]
        probes = [n["id"] for n in self._seed if n["type"] == "probe" and n["depends_on"][0] in explore]
        result = []
        for template in self._seed:
            if template["type"] in ("explore", "probe") and template["id"] not in explore + probes:
                continue
            node = deepcopy(current.get(template["id"], template))
            if node["type"] == "merge":
                node["depends_on"] = probes
            result.append(node)
        return result

    @staticmethod
    def _partition_scopes(nodes: list[dict]) -> bool:
        """Resolve overlapping ownership without giving a branch any new paths."""
        explorers = [n for n in nodes if n["type"] == "explore"]
        allocated: dict[str, list] = {n["id"]: [] for n in explorers}
        declared = {n["id"]: n.get("scope_globs", []) for n in explorers}
        for pattern in dict.fromkeys(g for paths in declared.values() for g in paths):
            candidates = [k for k, paths in declared.items() if pattern in paths]
            owner = min(candidates, key=lambda k: (len(allocated[k]), len(declared[k])))
            allocated[owner].append(pattern)
        # Preserve each branch's declared order so a no-op does not bump the version.
        allocated = {k: [g for g in declared[k] if g in owned] for k, owned in allocated.items()}
        if not all(allocated.values()) or allocated == declared:
            return False
        for node in nodes:
            if node["type"] == "explore":
                node["scope_globs"] = allocated[node["id"]]
            if node["type"] == "probe":
                node["scope_globs"] = list(allocated[node["depends_on"][0]])
        return True

    def _remerge_coupled_scopes(self, nodes: list[dict]) -> bool:
        """On a plateau, recover only shared paths allowed by each original scope."""
        grants = {n["id"]: n.get("scope_globs", []) for n in self._seed}
        changed = False
        for node in nodes:
            if node["type"] in ("explore", "probe"):
                allowed = grants[node["id"]]
                if set(node.get("scope_globs", [])) < set(allowed):
                    node["scope_globs"] = list(allowed)
                    changed = True
        return changed

    def evolve(self, *, step: int, current_workflow: dict[str, Any], telemetry: SchedulerTelemetry,
               eval_metrics: dict[str, Any], improved: bool) -> tuple[dict, dict]:
        parse_graph(current_workflow)
        policy = current_workflow.get("evolution_policy", {})
        nxt = deepcopy(current_workflow)
        nodes = nxt["nodes"]
        if not self._seed:
            self._seed = deepcopy(nodes)
        width = sum(n["type"] == "explore" for n in nodes)
        capacity = sum(n["type"] == "explore" for n in self._seed)
        low = int(policy.get("min_fork_width", capacity))
        high = min(capacity, int(policy.get("max_fork_width", capacity)))
        if not 1 <= low <= high:
            raise ValueError(f"Invalid fork width range {low}..{high} for {capacity} declared branches")
        raw_score = eval_metrics.get("relative_score", eval_metrics.get("speedup"))
        score = None if raw_score is None else float(raw_score)
        if score is not None and not math.isfinite(score):
            raise ValueError("relative_score must be finite")
        version = int(current_workflow.get("version", 1))
        changes = []
        diff = dict(step=step, timestamp=time.time(), from_version=version, to_version=version,
                    mutated=False, node_count_before=len(nodes), node_count_after=len(nodes),
                    telemetry=telemetry.to_dict(), relative_score=score, round_speedup=score, improved=improved,
                    mutations=changes)

        def record(rule, trigger, action):
            changes.append(dict(rule=rule, trigger=trigger, action=action))

        if not policy.get("enable_self_evolution", True):
            diff["reason"] = "enable_self_evolution is false"
            self._persist_snapshots(step, nxt, diff)
            return nxt, diff

        # An unscored stage can inform scheduling but cannot win or regress a topology.
        passed = eval_metrics.get("accepted") is True and score is not None
        self._plateau_streak = 0 if improved else self._plateau_streak + 1
        if passed and (self._best_workflow is None or score >= self._best_yield):
            self._best_workflow = deepcopy(current_workflow)
            self._best_yield = score
        regressed = (score is not None and self._best_workflow is not None
                     and (not passed or score < self._best_yield - 0.05 * abs(self._best_yield)))
        self._regression_streak = self._regression_streak + 1 if regressed else 0
        if self._regression_streak >= 2 and self._best_workflow["nodes"] != nodes:
            nodes = deepcopy(self._best_workflow["nodes"])
            self._regression_streak = 0
            diff["reverted_to_best"] = True
            record("revert_to_best_topology", "two consecutive regressions",
                   f"Restore best accepted topology (relative score {self._best_yield:.4f})")
        else:
            # A smaller probe is valid only if the task explicitly permits it.
            if (policy.get("allow_probe_downsize", False)
                    and telemetry.gang_wait_ratio > float(policy.get("gang_wait_probe_threshold", 0.18))):
                for node in nodes:
                    res = node.get("resources", {})
                    if (node["type"] == "probe" and res.get("affinity") != "full_node"
                            and 1 < res.get("gpus", 0) < 8):
                        res.update(gpus=1, affinity="none",
                                   est_duration_s=round(float(res.get("est_duration_s", 3.0)) * 0.75, 2))
                        record("downsize_probe_gpus_on_gang_wait", "gang wait", f"Reduce {node['id']} to one device")

            if telemetry.mvcc_conflict_rate > 0 or telemetry.conflicting_files:
                if policy.get("mvcc_partition_on_conflict", True) and self._partition_scopes(nodes):
                    record("partition_mvcc_scopes", "conflicting edits", "Split overlapping globs within declared scopes")
            elif self._plateau_streak >= 2 and width >= 2 and self._remerge_coupled_scopes(nodes):
                record("remerge_coupled_scopes_on_saturation", "plateau", "Restore originally shared paths")

            # A full_node probe must keep all devices used by the baseline. Relieve
            # pressure by reducing trial count only if the seed permits a narrower DAG.
            # Only repeated low-yield screens justify shrinking a healthy device group.
            # A numerical failure calls for different proposals, not fewer cards.
            outcomes = telemetry.probe_outcomes
            if outcomes:
                low_yield = (telemetry.measured_probes >= 2
                             and outcomes.get("screen", 0) / telemetry.measured_probes > 0.70)
            else:
                low_yield = telemetry.rung_abort_rate > 0.70  # legacy telemetry
            pressure = telemetry.gpu_fragmentation > 0.45 or low_yield
            if pressure and width > low:
                nodes = self._resize(nodes, width - 1)
                record("contract_fork_width_on_contention", "fragmentation or unproductive screens",
                       f"Reduce fork width from {width} to {width - 1}")
            # A single rejected trial has a 100% abort rate. On a plateau restore
            # an original branch when capacity permits.
            elif (self._plateau_streak and telemetry.gpu_fragmentation < 0.35
                  and width < high and policy.get("plateau_expand_fork", True)):
                nodes = self._resize(nodes, width + 1)
                record("expand_fork_width_on_plateau", "no improvement and spare capacity",
                       f"Restore fork width from {width} to {width + 1}")

            if telemetry.cpu_to_gpu_bubble_s > float(policy.get("bubble_prune_threshold_s", 2.0)):
                for node in nodes:
                    if node["type"] != "plan":
                        continue
                    resources = node.setdefault("resources", {})
                    previous = int(resources.get("timeout_s", 90))
                    if previous > 30:
                        resources["timeout_s"] = max(30, int(previous * 0.75))
                        resources["est_duration_s"] = round(max(0.5, float(resources.get("est_duration_s", 1.5)) * 0.75), 2)
                        record("compress_planner_bubble", "delayed first GPU trial",
                               f"Reduce planner budget from {previous}s to {resources['timeout_s']}s")

        # Limits also apply when a checkpoint resumes with updated policy bounds.
        count = sum(n["type"] == "explore" for n in nodes)
        bounded = min(high, max(low, count))
        if bounded != count:
            nodes = self._resize(nodes, bounded)
            record("bound_fork_width", f"policy [{low}, {high}]", f"Set width to {bounded}")

        if nodes != current_workflow["nodes"]:
            nxt["nodes"] = nodes
            valid, reason = self._validate_workflow_structure(nxt)
            if valid:
                nxt["version"] = version + 1
                diff.update(mutated=True, to_version=version + 1, node_count_after=len(nodes))
            else:
                nxt = deepcopy(current_workflow)
                diff["reverted_to_best"] = False
                record("reject_invalid_mutation", reason, "Preserve current DAG")
        self._persist_snapshots(step, nxt, diff)
        return nxt, diff

    def _persist_snapshots(self, step: int, workflow: dict, diff: dict) -> None:
        save_yaml_file(self.workflow_path, workflow)
        for root in {self.repo_history_dir, self.run_history_dir}:
            save_yaml_file(root / f"workflow_step_{step:03d}.yaml", workflow)
            dump(root / f"workflow_diff_{step:03d}.json", diff)
