# SPDX-License-Identifier: Apache-2.0
# Adapted from RedRSI-RL/core/controller.py. HV-RSI implements the campaign
# controller, round checkpoints, fixed numerical gates and verified-only promotion.
"""The campaign state machine. Workers train in isolated, disposable worktrees."""
from __future__ import annotations

from dataclasses import replace
import hashlib
import random
from pathlib import Path
import subprocess
import time

from ..agents.client import CodexClient, CodexConfig
from ..tasks import task_for
from .control import read_commands
from .dag_scheduler import DAGResourceScheduler
from .fidelity import plan_fidelity
from .judge import decide
from .search import SwitchSearch
from .task import TuningTask, rejected
from .storage import append, dump
from .workflow_evolver import WorkflowEvolver
from .yaml_lite import load_yaml_file, save_yaml_file


def agent_config(cfg, run=None):
    return CodexConfig(mode=cfg["agent"], model=cfg["model"],
                       session_file=run / "session_history.jsonl" if run else None)


def validate_agent(cfg):
    """Resolve the planner before spending device time."""
    if cfg["agent"] == "search":
        if cfg["model"] or cfg["allow_source_edits"]:
            raise ValueError("search does not accept --model or --allow-source-edits")
        return ""
    if cfg["agent"] == "grid":
        if cfg["rounds"] != 1 or cfg["model"] or cfg["allow_source_edits"]:
            raise ValueError("grid requires --rounds 1, no --model and no --allow-source-edits")
        return ""
    provider = agent_config(cfg)
    provider.validate()
    return provider.model


class RSIController:
    def __init__(self, run: Path, cfg: dict, checkpoint=None, *, client=None, task: TuningTask | None = None):
        self.root = run
        self.cfg = cfg
        self.max_steps = cfg["rounds"]
        self.target = run / "target"
        self.task = task if task is not None else task_for(cfg)
        self.device = self.task.device
        self.memory = self.task.memory(run)
        self.client = client
        if cfg["agent"] not in ("grid", "search") and client is None:
            self.client = CodexClient(agent_config(cfg, run))
        self.scheduler = DAGResourceScheduler(target_repo=self.target, run_dir=run,
                                              gpu_pool=self.task.resources, settings_files=self.task.settings_files)
        self.mvcc = self.scheduler.mvcc
        history = run / "workflow_history"
        self.evolver = WorkflowEvolver(run / "workflow.yaml", history, history, self.target)
        self.workflow = load_yaml_file(run / "profile.yaml")
        self.state = dict(current_step=0, best_metrics={}, baseline_metrics={}, measured_candidates=0,
                          verified_best_commit=cfg["base"], cursor=0, directives=[], recent=[], reference_repeats=0)
        if cfg.get("simulation"):
            self.state["simulation"] = True
        self.gantt = []
        if checkpoint is not None:
            self.state.update(checkpoint["state"])
            self.workflow = checkpoint["workflow"]
            self.evolver.load_state_dict(checkpoint["evolver"])
            self.gantt = checkpoint["gantt"]
            for text in self.state["directives"]:
                self.client.inject_steering(text, sticky=True)
            if self.mvcc.get_head_commit() != self.state["verified_best_commit"]:
                raise RuntimeError("target changed since the last committed round")
            if self.mvcc.compute_modified_files(self.target):
                raise RuntimeError("cannot resume a modified target")
            if self._baseline_hash() != self.state["baseline_sha256"]:
                raise RuntimeError("baseline changed since the last checkpoint")
        self.search = None
        save_yaml_file(run / "workflow.yaml", self.workflow)

    def _initialize_search(self):
        if self.cfg["agent"] != "search":
            return
        history = self.state.setdefault("search_history", [])
        if len(history) != self.state["current_step"]:
            raise ValueError("search history differs from completed round count")
        if "search_prior" not in self.state:
            self.state["search_prior"] = self.task.switch_prior(self.state["baseline_metrics"])
        self.search = SwitchSearch(self.cfg["switch_search"]["initial"], history,
                                   priority=self.state["search_prior"].get("order", ()))

    def _baseline_hash(self):
        return hashlib.sha256((self.root / "baseline.json").read_bytes()).hexdigest()

    def _usage(self):
        return self.client.get_usage_summary() if self.client is not None else dict(call_count=0, total_tokens=0)

    def _persist(self, status, phase, *, checkpoint=False):
        self.state.update(status=status, current_phase=phase, max_steps=self.max_steps,
                          workflow_version=self.workflow["version"], updated_at=time.time(),
                          best_commit=self.state["verified_best_commit"],
                          agent=self.cfg["agent"], device=self.device, codex_usage=self._usage(), **self.task.metadata)
        dump(self.root / "state.json", self.state)
        if checkpoint:
            dump(self.root / "checkpoint.json", dict(state=self.state, workflow=self.workflow,
                 evolver=self.evolver.state_dict(), gantt=self.gantt, config=self.cfg))
            if status == "running":
                self.task.refresh(self.root)

    def _commands(self):
        items, self.state["cursor"] = read_commands(self.root, self.state["cursor"])
        action = None
        for item in items:
            if item["action"] == "direct" and self.client is not None:
                self.state["directives"].append(item["text"])
                self.client.inject_steering(item["text"], sticky=True)
            elif item["action"] == "stop":
                action = "stopped"
            elif item["action"] == "pause" and action is None:
                action = "paused"
        return action

    def _needs_devices(self, node, upstream):
        parent = next(iter(upstream.values()), {})
        if node.type == "probe":
            return self.fidelity["route"] != "direct" and bool(parent.get("modified_files"))
        if node.type == "verify":
            return bool(parent.get("mvcc", {}).get("merged_branches"))
        return True

    def _judge(self, step, ns, result):
        """Keep the verification lease until the judge declines or finishes its paired repeats."""
        pairs = []
        parent = self.state["verified_best_commit"]
        proposed = Path(ns.worktree_path)
        order = ["reference", "confirm"]
        if random.Random(f"{self.cfg['base']}:{step}").getrandbits(1):
            order.reverse()
        while True:
            decision, winner = decide(result, best=self.state["best_metrics"], parent=parent,
                                      pairs=pairs, required=self.cfg.get("confirm_pairs", 0),
                                      min_gain=self.cfg.get("min_gain", 0.0))
            if decision["status"] != "needs_pair":
                return decision, winner
            incumbent = self.mvcc.ensure_branch_worktree(step, "incumbent")
            pair = {"order": []}
            for role in order:
                if (self.mvcc.get_head_commit() != parent or
                        self._baseline_hash() != self.state["baseline_sha256"]):
                    raise RuntimeError("comparison parent or baseline changed during verification")
                self.task.verify(proposed, result)
                path = incumbent if role == "reference" else proposed
                phase = "confirm_direct" if role == "confirm" and self.fidelity["route"] == "direct" else role
                cache = Path(ns.triton_cache_dir) / f"{role}_{len(pairs)}"
                cache.mkdir(parents=True, exist_ok=True)
                slot = replace(ns, worktree_path=str(path), triton_cache_dir=str(cache))
                arm = self.task.evaluate(self.root, path, namespace=slot, phase=phase)
                pair["order"].append(role)
                pair[role] = arm
                if arm["details"].get("log"):
                    counter = "reference_repeats" if role == "reference" else "measured_candidates"
                    self.state[counter] += 1
                if not arm["accepted"]:
                    break
            else:
                pair["failed"] = self.task.check_pair(self.root, pair["reference"], pair["confirm"])
            pairs.append(pair)
            order.reverse()

    def _execute(self, node, ns, upstream):
        step = self.state["current_step"] + 1
        worktree = Path(ns.worktree_path)
        event = dict(step=step, node_id=node.id, timestamp=time.time(), gpu_ids=ns.gpu_ids)
        append(self.root / "events.jsonl", {**event, "event": "started"})
        if any(r.get("status") == "failed" for r in upstream.values()):
            return {"status": "failed", "error": "upstream node failed", "rung_aborted": True}
        parent = next(iter(upstream.values()), {})
        out = dict(worktree_path=str(worktree), status="ok")
        if node.type == "plan":
            options = {"proposal": self.proposal} if self.search else {}
            out.update(self.task.plan(self.client, self.memory, self.target, step,
                                     self.state["best_metrics"], self.state["recent"],
                                     node.resources.timeout_s, **options))
            if self.search:
                out["search_prior"] = self.state["search_prior"]
            dump(self.root / f"plan_{step:03d}.json", out)
        elif node.type == "explore":
            out.update(self.task.explore(self.client, node, worktree, step, parent["plan_response"]))
        elif node.type in ("probe", "verify"):
            probe = node.type == "probe"
            changed = self.mvcc.compute_modified_files(worktree)
            if not probe and not parent["mvcc"]["merged_branches"]:
                result = rejected("no eligible branch to verify", short_circuited=True)
            elif probe and not changed:
                result = rejected("no candidate edits proposed", short_circuited=True)
            elif probe and not self.task.allowed(node.id, changed):
                result = rejected("out-of-scope branch edit")
            elif probe and self.fidelity["route"] == "direct":
                if not set(changed) <= set(self.task.settings_files):
                    raise RuntimeError("only configuration changes may defer screening")
                # No measurement, no provisional score, no device lease. Recheck after copying.
                append(self.root / "events.jsonl", {**event, "event": "skipped", "timestamp": time.time()})
                return dict(out, status="skipped", probe_outcome="deferred", modified_files=changed,
                            branch_id=node.branch_id or node.id)
            elif ns.gpu_ids != self.task.resources:
                raise RuntimeError("measurement requires the complete campaign device group")
            elif self._baseline_hash() != self.state["baseline_sha256"]:
                raise RuntimeError("baseline changed during the campaign")
            else:
                if self.fidelity["route"] == "direct":
                    result = self.task.evaluate(self.root, worktree, namespace=ns, phase="direct")
                else:
                    result = self.task.evaluate(self.root, worktree, probe=probe, namespace=ns)
            if result["accepted"]:
                self.task.verify(worktree, result)
            out.update(eval=result, speedup=result.get("speedup", 0), branch_id=node.branch_id or node.id,
                       modified_files=changed, rung_aborted=not result["accepted"] and probe,
                       status="ok" if result["accepted"] else ("preempted" if probe else "rejected"))
            if result.get("short_circuited"):
                out.update(status="skipped", rung_aborted=False)
            if probe:
                if out["status"] == "skipped":
                    out["probe_outcome"] = "no_edit"
                elif result["accepted"]:
                    out["probe_outcome"] = "passed"
                elif not result["details"].get("log"):
                    out["probe_outcome"] = "error"
                elif not result["parity_ok"]:
                    out["probe_outcome"] = "quality"
                elif result["details"].get("failed") == ["probe_min_speedup"]:
                    out["probe_outcome"] = "screen"
                else:
                    out["probe_outcome"] = "veto"
            else:
                decision, winner = self._judge(step, ns, result)
                out.update(decision=decision, winner=winner)
                if winner is not None:
                    out["speedup"] = winner["speedup"]
                elif decision["status"] not in ("below_margin", "rejected"):
                    out["status"] = "rejected"
        elif node.type == "merge":
            # The probe barrier is outside every measured training window.
            self.task.refresh(self.root)
            candidates = []
            for proposal in upstream.values():
                if proposal.get("probe_outcome") == "deferred":
                    if self.fidelity["route"] != "direct" or len(upstream) != 1:
                        raise RuntimeError("unmeasured branches cannot be combined")
                elif proposal["eval"]["accepted"]:
                    self.task.verify(Path(proposal["worktree_path"]), proposal["eval"])
                else:
                    continue
                candidates.append({"branch_id": proposal["branch_id"], "score": proposal.get("speedup", 0),
                                   "modified_files": proposal["modified_files"],
                                   "worktree_path": proposal["worktree_path"]})
            merged = self.mvcc.merge_candidates(step, candidates)
            out.update(mvcc=merged, worktree_path=merged["merge_worktree"])
        elif node.type != "evolve":
            raise ValueError(f"unrecognized workflow node {node.type}")
        append(self.root / "events.jsonl", {**event, "event": out["status"], "timestamp": time.time()})
        return out

    def _record_lesson(self, step, completed, verdict):
        verify = completed["verify_full"]
        decision = verify["decision"]
        # Keep the final verdict first, even when detailed probe descriptions are truncated.
        observations = ["verification " + decision["status"]]
        if "min_pair_ratio" in decision:
            observations.append(f"min pair {decision['min_pair_ratio']:.4f}x")
        if verify["winner"] is not None:
            observations.append(f"selected {verify['speedup']:.4f}x")
        for node_id, info in completed.items():
            if "eval" not in info:
                continue
            result = info["eval"]
            details = result["details"]
            if details.get("log"):
                self.state["measured_candidates"] += 1
            knobs = ",".join(details.get("strategies", []))
            reason = details.get("failed") or ("pass" if result["accepted"] else "reject")
            if details.get("error"):
                # Keep control messages compact. Do not send arbitrary stderr to the memory service.
                reason = next((m for m in ("no change", "no candidate edits", "no eligible branch",
                                          "out-of-scope", "training exited", "Gate timed out", "invalid keys")
                               if m in details["error"]), "measurement failed")
            observations.append(f"{node_id} {knobs} {reason} {result.get('speedup', 0):.4f}x")
        summary = " | ".join(observations)
        self.state["recent"] = [*self.state["recent"][-2:], summary]
        self.memory.write_lesson(step=step, task_name=self.task.label,
                                 title=f"Round {step} {verdict} {self.task.label}",
                                 summary=summary, outcome=verdict,
                                 speedup=verify["speedup"] if verdict != "rejected" else None,
                                 tags=[*self.task.tags, verdict])

    def _round(self, step):
        self._persist("running", "search")
        executed_version = self.workflow["version"]
        branches = sum(n["type"] == "probe" for n in self.workflow["nodes"])
        self.fidelity = plan_fidelity(self.cfg, self.state["baseline_metrics"], branches)
        schedule = self.scheduler.execute_step(step=step, workflow_dict=self.workflow,
                                               executor_fn=self._execute, needs_devices=self._needs_devices)
        done = schedule["completed_nodes"]
        telemetry = schedule["telemetry"]
        self.gantt.append(dict(step=step, workflow_version=self.workflow["version"],
                               telemetry=telemetry.to_dict(), nodes=schedule["gantt"]))
        dump(self.root / "dag_gantt.json", {"steps": self.gantt})
        for key, node in done.items():
            if node["status"] == "failed":
                raise RuntimeError(f"{key}: {node.get('error', 'execution failed')}")
        verify = done["verify_full"]
        result = verify["eval"]
        decision, winner = verify["decision"], verify["winner"]
        improved = winner is not None
        accepted = improved or decision["status"] == "below_margin"
        commit = None
        if improved:
            wt = Path(verify["worktree_path"])
            if (self.mvcc.get_head_commit() != decision["parent"] or
                    self._baseline_hash() != self.state["baseline_sha256"]):
                raise RuntimeError("comparison parent or baseline changed before promotion")
            self.task.verify(wt, winner)
            commit = self.mvcc.promote_worktree_to_target(wt, f"HV-RSI round {step}: {winner['speedup']:.4f}x")
            if not commit:
                raise RuntimeError("no promotable verified change")
            self.state.update(verified_best_commit=commit, best_metrics=winner)
        self.workflow, diff = self.evolver.evolve(step=step, current_workflow=self.workflow,
            telemetry=telemetry, eval_metrics=winner or dict(result, accepted=accepted), improved=improved)
        verdict = "promoted" if improved else ("accepted" if accepted else "rejected")
        self._record_lesson(step, done, verdict)
        record = dict(step=step, timestamp=time.time(), eval_metrics=result, improved=improved,
                      accepted=accepted, decision=decision, committed_sha=commit, telemetry=telemetry.to_dict(),
                      best_speedup=self.state["best_metrics"]["speedup"], workflow_version=self.workflow["version"],
                      executed_workflow_version=executed_version, next_workflow_version=self.workflow["version"],
                      workflow_mutations=diff["mutations"], codex_usage=self._usage(),
                      fidelity=self.fidelity,
                      probes={k: v["eval"] for k, v in done.items() if k.startswith("probe_") and "eval" in v})
        if improved:
            record["selected_metrics"] = {k: winner[k] for k in ("speedup", "tokens_per_s", "step_time_s") if k in winner}
        if self.search:
            score = (winner or result)["primary_score"] if accepted else None
            record["search"] = self.search.observe(self.proposal, decision["status"], score)
        append(self.root / "steps.jsonl", record)
        self.state["current_step"] = step
        self._persist("running", "round_complete", checkpoint=True)

    def _summary(self, status):
        best = self.state["verified_best_commit"]
        patch = None
        if best != self.cfg["base"]:
            patch = self.root / "best.patch"
            patch.write_bytes(subprocess.check_output(["git", "-C", str(self.target), "diff", "--binary",
                                                        self.cfg["base"], best, "--"]))
        summary = dict(**self.task.metadata, run=str(self.root), status=status,
                       agent=self.cfg["agent"], device=self.device,
                       base=self.cfg["base"], verified_best=best, improved=bool(patch),
                       measured_candidates=self.state["measured_candidates"],
                       reference_repeats=self.state["reference_repeats"],
                       best_trial_id=self.state["best_metrics"]["details"].get("trial_id"),
                       speedup=self.state["best_metrics"]["speedup"], patch=str(patch) if patch else None,
                       **self.task.summary(self.state["baseline_metrics"], self.state["best_metrics"], self.target))
        if self.state.get("stop_reason"):
            summary["stop_reason"] = self.state["stop_reason"]
        if self.cfg.get("simulation"):
            summary["simulation"] = True
        dump(self.root / "summary.json", summary)
        return summary

    def run(self, pause_after=None, max_steps=None):
        if max_steps is not None:
            self.max_steps = max_steps
        try:
            if not self.state["baseline_metrics"]:
                self._persist("running", "baseline")
                result = self.task.evaluate(self.root, self.target)
                if not result["accepted"]:
                    raise RuntimeError(f"baseline failed: {result.get('stderr') or result['details']}")
                self.state.update(baseline_metrics=result, best_metrics=result, baseline_sha256=self._baseline_hash())
                self._persist("running", "baseline_complete", checkpoint=True)
            self._initialize_search()
            status = self._commands()
            while not status and self.state["current_step"] < self.max_steps:
                if self.search:
                    self.proposal = self.search.propose()
                    if self.proposal is None:
                        self.state["stop_reason"] = "search_exhausted"
                        break
                step = self.state["current_step"] + 1
                try:
                    self._round(step)
                finally:
                    self.mvcc.cleanup_step_worktrees(step)
                status = self._commands()
                if self.search and self.search.exhausted:
                    self.state["stop_reason"] = "search_exhausted"
                    break
                if pause_after == step and step < self.max_steps and status is None:
                    status = "paused"
            if not status and not self.state["measured_candidates"]:
                raise RuntimeError(f"no complete candidate measurements, inspect {self.root}/steps.jsonl")
            status = status or "completed"
            summary = self._summary(status)
            self._persist(status, status, checkpoint=True)
            return summary
        except (Exception, KeyboardInterrupt) as exc:
            self.state["error"] = str(exc)[:600]
            self._persist("failed", "failed")
            raise
        finally:
            self.task.refresh(self.root)
