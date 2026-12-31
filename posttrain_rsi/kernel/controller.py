# SPDX-License-Identifier: Apache-2.0
# Adapted from redai-studio/RedRSI-RL/core/controller.py (ad8ba7b) and HV-RSI.
# PostTrain-RSI injects a task, separates the node executor and judge, and journals promotion.
"""One controller owns the baseline, iteration budget, workflow evolution and final delivery."""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import subprocess
import time

from ..evaluation import Baseline, verify_receipt
from ..execution.checkout import prepare_target
from ..execution.trials import TrialLedger
from ..task import Task
from ..workflows.executor import NodeExecutor
from ..workflows.evolver import WorkflowEvolver
from ..workflows.scheduler import Scheduler
from ..workflows.yaml_lite import save_yaml_file
from .control import read_commands
from .judge import baseline_certified
from .session import TaskSession
from .stage import StageManager
from .state import RunStore
from .storage import dump, locked


class RSIController:
    """Run one private target per directory. Resume only at a committed round boundary."""

    def __init__(self, run: Path, *, config: dict | None = None):
        self.root = Path(run).resolve()
        self.target = self.root / "target"
        self.store = RunStore(self.root)
        self.config = deepcopy(config or {})

    def run(self, task: Task, *, repo: Path | None = None, resume=False,
            pause_after=None, max_steps=None) -> dict:
        self.task = task
        self.contract = json.loads(json.dumps(task.contract(), allow_nan=False))
        self.max_steps = task.loop.max_steps if max_steps is None else max_steps
        if type(self.max_steps) is not int or self.max_steps < 1:
            raise ValueError("round budget must be a positive integer")
        if resume and repo is not None:
            raise ValueError("resume uses the saved private target")
        if repo is not None and self.root.is_relative_to(repo.resolve()):
            raise ValueError("run directory must be outside the source checkout")
        self.root.mkdir(parents=True, exist_ok=True)
        with locked(self.root / ".run.lock"):
            if repo is not None:
                prepare_target(repo, self.root)
            self._open(resume)
            try:
                if not resume:
                    self._baseline()
                return self._loop(pause_after)
            except (Exception, KeyboardInterrupt) as exc:
                self.store.fail(self.state, exc)
                raise
            finally:
                self._refresh()

    def _require_contract(self):
        # A frozen Task may still hold mutable providers. Recheck what they declare
        # before spending resources, after evaluation and before publishing results.
        if json.loads(json.dumps(self.task.contract(), allow_nan=False)) != self.contract:
            raise ValueError("task contract changed during the campaign")

    def _open(self, resume):
        self.scheduler = Scheduler(target_repo=self.target, run_dir=self.root,
                                   gpu_pool=list(self.task.resources), settings_files=self.task.settings_files)
        self.workspace = self.scheduler.mvcc
        history = self.root / "workflow_history"
        self.evolver = WorkflowEvolver(self.root / "workflow.yaml", history, history, self.target)
        if resume:
            cp = self.store.load(self.workspace, config=self.config, contract=self.contract)
            self.state = cp["state"]
            self.state.setdefault("base", self.config.get("base"))
            self.workflow, self.gantt = cp["workflow"], cp["gantt"]
            self.evolver.load_state_dict(cp["evolver"])
            self.session = TaskSession(cp.get("session", ()))
            stage = cp.get("stage_plan") or {"stages": self.task.stage_contract}
            self.stages = StageManager(final_subgates=self.task.final_subgates, **stage)
            if self.task.client is not None:
                for text in self.state["directives"]:
                    self.task.client.inject_steering(text, sticky=True)
        else:
            if any((self.root / name).exists() for name in ("checkpoint.json", "baseline.json", "steps.jsonl")):
                raise ValueError("campaign already exists, use resume")
            base = self.workspace.get_head_commit()
            self.workspace.require_head(self.config.get("base", base))
            self.workflow = deepcopy(self.task.workflow)
            self.gantt, self.session = [], TaskSession()
            self.state = dict(self.task.metadata, current_step=0, base=base,
                              baseline_metrics={}, best_metrics={}, working_metrics={},
                              verified_best_commit=None, working_commit=base,
                              measured_candidates=0, reference_repeats=0, cursor=0, directives=[], recent=[])
            if self.config.get("simulation"):
                self.state["simulation"] = True
            (self.root / "trials").mkdir(exist_ok=True)
            save_yaml_file(self.root / "profile.yaml", self.workflow)
        self.scheduler.parse_workflow(self.workflow)
        save_yaml_file(self.root / "workflow.yaml", self.workflow)

    def _baseline(self):
        self._persist("running", "baseline")
        result = self.task.evaluator.evaluate(self.root, self.target)
        if result.get("accepted") is not True:
            raise RuntimeError(f"baseline failed: {result.get('stderr') or result.get('details')}")
        verify_receipt(result, "baseline", self.state["base"])
        self.task.metrics.compute(result)
        self.task.evaluator.verify(self.target, result)
        self.workspace.require_head(self.state["base"])
        self._require_contract()
        certified = baseline_certified(result, self.task.final_subgates)
        baseline = Baseline.capture(self.root, result)
        self.state.update(baseline_metrics=result, best_metrics=deepcopy(result),
                          working_metrics=deepcopy(result), baseline_sha256=baseline.sha256,
                          verified_best_commit=self.state["base"] if certified else None)
        default = StageManager(self.task.stage_contract, final_subgates=self.task.final_subgates)
        self.stages = default
        if self.task.stage_planner is not None:
            # Checkpoint the expensive baseline before any optional model invocation.
            self._persist("running", "baseline_complete", checkpoint=True)
            proposal = self.task.stage_planner.initialize(
                goal=self.task.goal, baseline=self.task.evaluator.selected(result),
                stages=default.snapshot()["stages"], cwd=self.target)
            if proposal:
                try:
                    self.stages.replace_plan(proposal)
                except ValueError:
                    self.state["stage_fallback"] = "invalid agent proposal"
        self._persist("running", "baseline_complete", checkpoint=True)

    def _refresh(self):
        if self.task.refresh:
            self.task.refresh(self.root)

    def _usage(self):
        if self.task.client is not None:
            return self.task.client.get_usage_summary()
        return dict(call_count=0, total_tokens=0)

    def _snapshot(self, status, phase):
        self.state.update(status=status, current_phase=phase, max_steps=self.max_steps,
                          workflow_version=self.workflow["version"], updated_at=time.time(),
                          best_commit=self.state["verified_best_commit"],
                          agent=self.config.get("agent", "task"), device=self.task.device,
                          codex_usage=self._usage())
        if hasattr(self, "stages"):
            self.state["active_stage"] = self.stages.active["id"]

    def _checkpoint(self):
        return dict(kernel_format=1, state=self.state, workflow=self.workflow,
                    evolver=self.evolver.state_dict(), gantt=self.gantt, config=self.config,
                    contract=self.contract, stage_plan=self.stages.snapshot(), session=self.session.read())

    def _persist(self, status, phase, *, checkpoint=False):
        self._snapshot(status, phase)
        self.store.save(self.state, checkpoint=self._checkpoint() if checkpoint else None)
        if checkpoint:
            dump(self.root / "stage_plan.json", self.stages.snapshot())
        if status == "running" and (checkpoint or phase == "baseline"):
            self._refresh()

    def _commands(self):
        items, self.state["cursor"] = read_commands(self.root, self.state["cursor"])
        action = None
        for item in items:
            if item["action"] == "direct" and self.task.client is not None:
                self.state["directives"].append(item["text"])
                self.task.client.inject_steering(item["text"], sticky=True)
            elif item["action"] == "stop":
                action = "stopped"
            elif item["action"] == "pause" and action is None:
                action = "paused"
        return action

    def _loop(self, pause_after):
        self.ledger = TrialLedger(self.root, baseline=self.state["baseline_metrics"],
                                  prior_rows=self.store.rows())
        search = None
        if self.task.loop.search is not None:
            # A strategy owns its history, never the reference records it optimizes against.
            search_state = deepcopy(self.state)
            search = self.task.loop.search(search_state)
            for key in ("search_prior", "search_history"):
                if key in search_state:
                    self.state[key] = search_state[key]
        # The same checkpoint can start optimization later without measuring twice.
        status = "paused" if pause_after == 0 and not self.state["current_step"] else self._commands()
        reason = self.task.loop.should_stop(self.state, search) if not status else None
        while not status and not reason and self.state["current_step"] < self.max_steps:
            proposal = search.propose() if search else None
            if search and proposal is None:
                self.state["stop_reason"] = "search_exhausted"
                break
            step = self.state["current_step"] + 1
            try:
                self._round(step, search, proposal)
            finally:
                self.workspace.cleanup_step_worktrees(step)
            status = self._commands()
            reason = self.task.loop.should_stop(self.state, search)
            if not reason and pause_after == step and step < self.max_steps and status is None:
                status = "paused"
        if reason:
            self.state["stop_reason"] = reason
        if not status and not self.state["measured_candidates"] and not self.state.get("stop_reason"):
            raise RuntimeError(f"no complete candidate measurements, inspect {self.root}/steps.jsonl")
        status = status or "completed"
        summary = self._summary(status)
        self._persist(status, status, checkpoint=True)
        return summary

    def _round(self, step, search, proposal):
        self._require_contract()
        self._persist("running", "search")
        previous = self.state["working_commit"]
        executed_version = self.workflow["version"]
        nodes = self.scheduler.parse_workflow(self.workflow)
        executor = NodeExecutor(self.root, self.task, self.workspace, self.state, nodes,
                                self.session, self.stages.active, ledger=self.ledger, proposal=proposal)
        executor.trials.require_parent()
        schedule = self.scheduler.execute(step=step, workflow_dict=self.workflow,
                                          executor_fn=executor.run, needs_devices=executor.needs_devices)
        done, telemetry = schedule["completed_nodes"], schedule["telemetry"]
        self.gantt.append(dict(step=step, workflow_version=executed_version,
                               telemetry=telemetry.to_dict(), nodes=schedule["gantt"]))
        for key, node in done.items():
            if node["status"] == "failed":
                raise RuntimeError(f"{key}: {node.get('error', 'execution failed')}")
        verify = next(done[n.id] for n in nodes if n.type == "verify")
        result, decision, winner = verify["eval"], verify["decision"], verify["winner"]
        self._require_contract()
        improved = winner is not None
        accepted = improved or decision["status"] == "below_margin"
        working = decision["status"] == "working"
        commit = self._prepare_version(step, executor, verify) if improved or working else None
        stage = self._advance_stage(verify, telemetry, passed=accepted or working)
        feedback = dict(accepted=accepted, relative_score=verify["relative_score"])
        self.workflow, diff = self.evolver.evolve(step=step, current_workflow=self.workflow,
            telemetry=telemetry, eval_metrics=feedback, improved=improved)
        self.scheduler.parse_workflow(self.workflow)
        verdict = ("promoted" if improved else "working" if working else "accepted" if accepted else "rejected")
        self.state["measured_candidates"] += executor.trials.confirmations
        self.state["reference_repeats"] += executor.trials.references
        summary = self._record_lesson(step, done, verify)
        self.state["current_step"] = step
        record = dict(step=step, timestamp=time.time(), eval_metrics=result, improved=improved,
                      accepted=accepted, decision=decision, committed_sha=commit,
                      working_commit=self.state["working_commit"], verified_best=self.state["verified_best_commit"],
                      telemetry=telemetry.to_dict(), stage=stage, best_speedup=self._relative_best(),
                      workflow_version=self.workflow["version"], executed_workflow_version=executed_version,
                      next_workflow_version=self.workflow["version"], workflow_mutations=diff["mutations"],
                      codex_usage=self._usage(), fidelity=executor.fidelity,
                      probes={n.id: done[n.id]["eval"] for n in nodes if n.type == "probe" and "eval" in done[n.id]})
        if improved:
            record["selected_metrics"] = self.task.evaluator.selected(winner)
        if search:
            score = verify["relative_score"] if accepted else None
            record["search"] = search.observe(proposal, decision["status"], score)
        self._require_contract()
        self._snapshot("running", "round_complete")
        self.store.commit_round(self.workspace, previous=previous, checkpoint=self._checkpoint(), record=record)
        dump(self.root / "stage_plan.json", self.stages.snapshot())
        if self.task.memory:
            self.task.memory.write_lesson(step=step, task_name=self.task.label,
                title=f"Round {step} {verdict} {self.task.label}", summary=summary, outcome=verdict,
                speedup=verify["relative_score"] if accepted else None, tags=[*self.task.tags, verdict])
        self._refresh()

    def _prepare_version(self, step, executor, verify):
        result = verify["winner"] or verify["eval"]
        path = Path(verify["worktree_path"])
        executor.trials.require_parent()
        executor.trials.verify(path, result, verify["snapshot"], self.state["working_commit"])
        message = f"PostTrain-RSI round {step}: {verify['decision']['status']}"
        commit = self.workspace.prepare_commit(path, message)
        if not commit:
            raise RuntimeError("no promotable measured change")
        self.state.update(working_commit=commit, working_metrics=result)
        if verify["winner"] is not None:
            self.state.update(verified_best_commit=commit, best_metrics=deepcopy(result))
        return commit

    def _advance_stage(self, verify, telemetry, *, passed):
        decision = verify["decision"]
        if self.task.stage_planner:
            feedback = dict(status=decision["status"], relative_score=verify["relative_score"],
                            passed_subgates=verify["eval"].get("passed_subgates", []),
                            probe_outcomes=telemetry.probe_outcomes, stage_accepted=passed)
            suggestion = self.task.stage_planner.evolve(plan=self.stages.snapshot(), evidence=feedback,
                                                        cwd=self.target)
        else:
            suggestion = {"decision": "advance" if passed else "stay"}
        return self.stages.apply(suggestion, passed=passed)

    def _record_lesson(self, step, completed, verify):
        decision = verify["decision"]
        # Keep the final verdict first, even when detailed probe descriptions are truncated.
        observations = ["verification " + decision["status"]]
        if "min_pair_ratio" in decision:
            observations.append(f"min pair {decision['min_pair_ratio']:.4f}x")
        if verify["winner"] is not None:
            observations.append(f"selected {verify['relative_score']:.4f}x")
        for node_id, info in completed.items():
            if "eval" not in info:
                continue
            result = info["eval"]
            details = result["details"]
            if self.task.evaluator.measured(result):
                self.state["measured_candidates"] += 1
            knobs = ",".join(details.get("strategies", []))
            reason = details.get("failed") or ("pass" if result["accepted"] else "reject")
            if details.get("error"):
                # Keep control messages compact. Do not send arbitrary stderr to the memory service.
                reason = next((m for m in ("no change", "no candidate edits", "no eligible branch",
                                          "out-of-scope", "Gate timed out", "invalid keys")
                               if m in details["error"]), "measurement failed")
            score = info.get("relative_score")
            ratio = f"{score:.4f}x" if score else "unscored"
            observations.append(f"{node_id} {knobs} {reason} {ratio}")
        summary = " | ".join(observations)
        self.state["recent"] = [*self.state["recent"][-2:], summary]
        self.session.publish("judge", summary, step=step, kind="verdict")
        return summary

    def _relative_best(self):
        baseline = self.state["baseline_metrics"]
        return self.task.metrics.compare(baseline, baseline, self.state["best_metrics"])["relative_score"]

    def _summary(self, status):
        self._require_contract()
        state, base = self.state, self.state["base"]
        best = state["verified_best_commit"]
        self.workspace.require_head(state["working_commit"])
        Baseline(state["baseline_sha256"]).verify(self.root)
        extra = {}
        if self.task.summary:
            target = self.target
            if state["working_commit"] != (best or base):
                target = self.workspace.ensure_branch_worktree(0, "incumbent", base_commit=best or base)
            try:
                extra = self.task.summary(deepcopy(state["baseline_metrics"]), deepcopy(state["best_metrics"]), target)
                self._require_contract()
                self.workspace.require_head(state["working_commit"])
                Baseline(state["baseline_sha256"]).verify(self.root)
            finally:
                self.workspace.cleanup_step_worktrees(0)
        patch = None
        if best and best != base:
            patch = self.root / "best.patch"
            if patch.is_symlink():
                raise RuntimeError("linked patch destination")
            content = subprocess.check_output(["git", "-C", str(self.target), "diff", "--no-ext-diff",
                                               "--binary", base, best, "--"])
            if not content:
                raise RuntimeError("verified version contains no change from the baseline")
            patch.write_bytes(content)
        summary = dict(**self.task.metadata, run=str(self.root), status=status, device=self.task.device,
                       agent=state["agent"], base=base, verified_best=best, working_commit=state["working_commit"],
                       improved=bool(patch), measured_candidates=state["measured_candidates"],
                       reference_repeats=state["reference_repeats"],
                       best_trial_id=state["best_metrics"]["details"].get("trial_id") if best else None,
                       objective=self.contract["metric"], relative_score=self._relative_best() if best else None,
                       patch=str(patch) if patch else None, **extra)
        if state.get("stop_reason"):
            summary["stop_reason"] = state["stop_reason"]
        if state.get("simulation"):
            summary["simulation"] = True
        dump(self.root / "summary.json", summary)
        return summary
