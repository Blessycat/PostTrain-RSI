# SPDX-License-Identifier: Apache-2.0
# Adapted from redai-studio/RedRSI-RL/core/controller.py::_make_node_executor (ad8ba7b)
# and the HV-RSI campaign controller. Keep task-specific proposals and gates outside the DAG.
"""Dispatch typed nodes. Agent output is advice or an edit, never a worktree, score or edge."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import time

from ..agents.explorer import in_scope
from ..evaluation.evaluator import rejected
from ..execution.trials import Trials
from ..kernel.storage import append, dump
from ..task import NodeContext


class NodeExecutor:
    def __init__(self, root, task, workspace, state, nodes, session, stage, *, ledger, proposal=None):
        self.root, self.task, self.workspace = root, task, workspace
        self.state, self.session, self.stage, self.proposal = state, session, stage, proposal
        self.step = state["current_step"] + 1
        self.nodes = {n.id: n for n in nodes}
        count = sum(n.type == "probe" for n in nodes)
        self.fidelity = (task.fidelity(deepcopy(state["baseline_metrics"]), count)
                         if task.fidelity else {"route": "staged"})
        self.direct = self.fidelity["route"] == "direct"
        if self.direct and count != 1:
            raise ValueError("unmeasured branches cannot be combined")
        self.trials = Trials(root, task, workspace, state, stage, ledger=ledger, direct=self.direct)

    def _context(self, node, path):
        return NodeContext(self.step, deepcopy(node), path, deepcopy(self.state["best_metrics"]),
                           deepcopy(self.state["working_metrics"]), deepcopy(self.stage),
                           list(self.state["recent"]), self.session, self.task.client,
                           self.task.memory, deepcopy(self.proposal))

    def needs_devices(self, node, upstream):
        parent = next(iter(upstream.values()), {})
        if node.type == "probe":
            return not self.direct and bool(parent.get("modified_files")) and parent.get("allowed", False)
        if node.type == "verify":
            return bool(parent.get("mvcc", {}).get("merged_branches"))
        return True

    def run(self, node, ns, upstream):
        event = dict(step=self.step, node_id=node.id, gpu_ids=list(ns.gpu_ids))
        append(self.root / "events.jsonl", dict(event, event="started", timestamp=time.time()))
        try:
            out = self._dispatch(node, ns, upstream)
        except Exception:
            append(self.root / "events.jsonl", dict(event, event="failed", timestamp=time.time()))
            raise
        out.setdefault("status", "ok")
        out["worktree_path"] = ns.worktree_path
        append(self.root / "events.jsonl", dict(event, event=out["status"], timestamp=time.time()))
        return out

    def _dispatch(self, node, ns, upstream):
        path = Path(ns.worktree_path)
        parent = next(iter(upstream.values()), {})
        if node.type == "plan":
            plan = self.task.planner.propose(self._context(node, path))
            self.trials.require_parent()
            if not isinstance(plan, dict) or not isinstance(plan.get("plan_response"), str):
                raise ValueError("a planner must return plan_response text")
            # Preserve explanations, but never forward control fields provided by a planner.
            out = {k: plan[k] for k in ("plan_response", "hits", "observations", "search") if k in plan}
            if "search_prior" in self.state:
                out["search_prior"] = self.state["search_prior"]
            dump(self.root / f"plan_{self.step:03d}.json", out)
            self.session.publish(node.id, out["plan_response"], step=self.step, kind="plan")
            return out
        if node.type == "explore":
            result = self.task.explorer.explore(self._context(node, path), parent["plan_response"])
            summary = result.get("summary", "") if isinstance(result, dict) else ""
            self.session.publish(node.id, summary, step=self.step, kind="proposal")
            changed = self.workspace.compute_modified_files(path)
            return dict(modified_files=changed, branch_id=node.branch_id or node.id,
                        allowed=self._allowed(node, changed))
        if node.type == "merge":
            return self._merge(upstream)
        if node.type in ("probe", "verify"):
            return self._evaluate(node, ns, path, parent)
        if node.type == "evolve":
            # The controller evolves the next graph after receiving the *whole* telemetry vector.
            return {}
        raise ValueError(f"unrecognized workflow node {node.type}")

    def _allowed(self, node, changed):
        return bool(changed and all(in_scope(node, p) for p in changed)
                    and self.task.explorer.allowed(node, changed))

    def _evaluate(self, node, ns, path, parent):
        probe = node.type == "probe"
        changed = self.workspace.compute_modified_files(path)
        branch = node.branch_id or node.id
        snapshot = {}
        if not probe and not parent["mvcc"]["merged_branches"]:
            result = rejected("no eligible branch to verify", short_circuited=True)
        elif probe and not changed:
            result = rejected("no candidate edits proposed", short_circuited=True)
        elif probe and (not parent["allowed"] or changed != parent["modified_files"]
                        or not self._allowed(self.nodes[node.depends_on[0]], changed)):
            result = rejected("out-of-scope branch edit")
        elif probe and self.direct:
            if not set(changed) <= set(self.task.settings_files):
                raise RuntimeError("only configuration changes may defer screening")
            return dict(status="skipped", probe_outcome="deferred", modified_files=changed,
                        branch_id=branch, snapshot=self.trials.snapshot(path))
        else:
            if not probe and set(changed) - set(parent["mvcc"]["merged_files"]):
                raise RuntimeError("unexpected files in merged candidate")
            if not probe and tuple(ns.gpu_ids) != tuple(self.task.resources):
                raise RuntimeError("verification requires the complete task resource group")
            if len(ns.gpu_ids) != node.resources.gpus:
                raise RuntimeError("measurement requires the requested resources")
            result, snapshot = self.trials.measure(path, ns, probe=probe,
                                                    phase="direct" if self.direct else None,
                                                    expected_snapshot=parent.get("merged_snapshot"))
        accepted = result.get("accepted") is True
        intermediate = self.task.allow_working and result.get("final_accepted") is False
        score = None
        if accepted and not intermediate:
            comparison = self.task.metrics.compare(self.state["baseline_metrics"], self.state["best_metrics"], result)
            score = comparison["relative_score"]
        out = dict(eval=result, branch_id=branch, modified_files=changed, snapshot=snapshot,
                   relative_score=score, rung_aborted=not accepted and probe,
                   status="ok" if accepted else ("preempted" if probe else "rejected"))
        if result.get("short_circuited"):
            out.update(status="skipped", rung_aborted=False)
        if probe:
            out["probe_outcome"] = ("no_edit" if out["status"] == "skipped"
                                    else self.task.evaluator.probe_outcome(result))
        else:
            decision, winner = self.trials.review(self.step, ns, result, snapshot)
            out.update(decision=decision, winner=winner)
            if winner is not None:
                out["relative_score"] = decision["relative_score"]
            elif out["status"] != "skipped" and decision["status"] not in ("below_margin", "working"):
                out["status"] = "rejected"
        return out

    def _merge(self, upstream):
        # Report refresh stays outside every timed window.
        if self.task.refresh:
            self.task.refresh(self.root)
        self.trials.require_parent()
        candidates = []
        for proposal in upstream.values():
            path = Path(proposal["worktree_path"])
            if proposal.get("probe_outcome") == "deferred":
                if not self.direct or self.trials.snapshot(path) != proposal["snapshot"]:
                    raise RuntimeError("unexpected change to a deferred candidate")
            elif proposal["eval"].get("accepted") is True:
                self.trials.verify(path, proposal["eval"], proposal["snapshot"], self.state["working_commit"])
            else:
                continue
            candidates.append(dict(branch_id=proposal["branch_id"], score=proposal.get("relative_score") or 0,
                                   modified_files=proposal["modified_files"], worktree_path=str(path)))
        merged = self.workspace.merge_candidates(self.step, candidates)
        return {"mvcc": merged, "merged_snapshot": self.trials.snapshot(Path(merged["merge_worktree"]))}
