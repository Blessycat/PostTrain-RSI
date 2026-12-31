# SPDX-License-Identifier: Apache-2.0
# Adapted from HV-RSI and RedRSI-RL/core/controller.py (ad8ba7b).
# Separate device-bound evidence gathering from the pure admission decision.
"""Execute paired repeats within the verification node's original resource lease."""
from __future__ import annotations

from dataclasses import replace
import hashlib
import json
from threading import Lock
from pathlib import Path
import random

from ..evaluation import Baseline, verify_receipt
from ..kernel.judge import Judge
from ..kernel.storage import append


class TrialLedger:
    """One consumption per trial for the whole run, including vetoed pairs and interrupted attempts."""

    def __init__(self, run, *, baseline, prior_rows=()):
        self.path = run / ".trial-ids.jsonl"
        if self.path.is_symlink():
            raise ValueError("linked trial ledger")
        self._lock = Lock()
        self.seen = {baseline["details"]["trial_id"]}
        if self.path.is_file():
            with self.path.open(encoding="utf-8") as source:
                self.seen.update(json.loads(line)["trial_id"] for line in source)
        # Also cover runs created before the ledger was introduced.
        for row in prior_rows:
            for trial in [row.get("eval_metrics", {}), *row.get("probes", {}).values()]:
                self.seen.add(trial.get("details", {}).get("trial_id"))
            for pair in row.get("decision", {}).get("pairs", []):
                self.seen.update((pair.get("reference"), pair.get("confirm")))

    def claim(self, result, step):
        name = result.get("details", {}).get("trial_id")
        if name is None:
            return
        if not isinstance(name, str) or not name or len(name) > 128:
            raise ValueError("invalid trial ID")
        with self._lock:
            if name in self.seen:
                raise RuntimeError(f"reused trial ID {name!r}")
            append(self.path, dict(step=step, trial_id=name))
            self.seen.add(name)


class Trials:
    def __init__(self, run, task, workspace, state, stage, *, ledger, direct=False):
        self.run, self.task, self.workspace = run, task, workspace
        self.state, self.stage, self.direct = state, stage, direct
        self.ledger = ledger
        self.evaluator = task.evaluator
        self.baseline = Baseline(state["baseline_sha256"])
        self.judge = Judge(task.metrics)
        self.references = self.confirmations = 0

    def require_parent(self):
        self.baseline.verify(self.run)
        self.workspace.require_head(self.state["working_commit"])

    def snapshot(self, path: Path) -> dict:
        """Independently pin every changed byte, including files the evaluator did not score."""
        files = {}
        for name in self.workspace.compute_modified_files(path):
            source = path / name
            if source.resolve() != source or source.is_symlink():
                raise RuntimeError("linked candidate file")
            if not source.exists():
                files[name] = None
            elif not source.is_file():
                raise RuntimeError("candidate must contain regular files")
            else:
                files[name] = (source.stat().st_mode, hashlib.sha256(source.read_bytes()).hexdigest())
        return files

    def verify(self, path, result, snapshot, parent):
        if self.workspace.worktree_head(path) != parent or self.snapshot(path) != snapshot:
            raise RuntimeError("candidate changed after measurement")
        self.evaluator.verify(path, result)

    def measure(self, path, ns, *, probe=False, phase=None, parent=None, expected_snapshot=None):
        self.require_parent()
        parent = parent or self.state["working_commit"]
        if self.workspace.worktree_head(path) != parent:
            raise RuntimeError("candidate does not match its assigned parent")
        snapshot = self.snapshot(path)
        if expected_snapshot is not None and snapshot != expected_snapshot:
            raise RuntimeError("merged candidate changed before verification")
        required = self.stage["required_subgates"]
        if phase in ("reference", "confirm", "confirm_direct"):
            required = self.task.final_subgates
        result = self.evaluator.evaluate(self.run, path, namespace=ns, probe=probe,
                                         phase=phase, required_subgates=tuple(required))
        self.ledger.claim(result, self.state["current_step"] + 1)
        self.baseline.verify(self.run)
        if result.get("accepted") is True:
            verify_receipt(result, phase or ("probe" if probe else "full"), parent)
            self.verify(path, result, snapshot, parent)
        return result, snapshot

    def review(self, step, ns, result, snapshot):
        state, task = self.state, self.task
        parent = state["working_commit"]
        reference = state["verified_best_commit"] or state["base"]
        proposed = Path(ns.worktree_path)
        # Jitter can make a byte-for-byte reversion look faster. No repeat can
        # certify a new candidate if its tree is already the base or incumbent.
        prior = {state["base"], reference} - {parent}
        if (snapshot and prior and result.get("accepted") is True
                and self.workspace.matches_revision(proposed, prior, snapshot)):
            return dict(status="unchanged", parent=parent, pairs=[],
                        required_pairs=task.loop.confirm_pairs, min_gain=task.loop.min_gain), None
        pairs = []
        order = ["reference", "confirm"]
        if random.Random(f"{state['base']}:{step}").getrandbits(1):
            order.reverse()
        while True:
            decision, winner = self.judge.review(
                result, baseline=state["baseline_metrics"], best=state["best_metrics"],
                working=state["working_metrics"], parent=parent, reference_parent=reference,
                pairs=pairs, required=task.loop.confirm_pairs, min_gain=task.loop.min_gain,
                required_subgates=self.stage["required_subgates"], final_subgates=task.final_subgates,
                allow_working=task.allow_working, has_diff=bool(snapshot))
            if decision["status"] != "needs_pair":
                return decision, winner
            incumbent = self.workspace.ensure_branch_worktree(step, "incumbent", base_commit=reference)
            pair = {"order": []}
            for role in order:
                self.verify(proposed, result, snapshot, parent)
                path = incumbent if role == "reference" else proposed
                if role == "reference" and self.snapshot(path):
                    raise RuntimeError("reference worktree changed before measurement")
                phase = "confirm_direct" if role == "confirm" and self.direct else role
                cache = Path(ns.triton_cache_dir) / f"{role}_{len(pairs)}"
                cache.mkdir(parents=True, exist_ok=True)
                slot = replace(ns, worktree_path=str(path), triton_cache_dir=str(cache))
                arm, _ = self.measure(path, slot, phase=phase,
                                      parent=reference if role == "reference" else parent)
                pair["order"].append(role)
                pair[role] = arm
                if self.evaluator.measured(arm):
                    if role == "reference":
                        self.references += 1
                    else:
                        self.confirmations += 1
                if not arm["accepted"]:
                    break
            else:
                pair["failed"] = self.evaluator.check_pair(self.run, pair["reference"], pair["confirm"])
            pairs.append(pair)
            order.reverse()
