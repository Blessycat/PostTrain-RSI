# SPDX-License-Identifier: Apache-2.0
# Adapted from RedRSI-RL/core/controller.py (ad8ba7b) and HV-RSI checkpoints.
# PostTrain-RSI serializes the round receipt and head update in a recoverable transaction.
"""Save and recover only whole rounds. An evaluation is never repeated to finish a commit."""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import time

from ..evaluation.baseline import Baseline
from .judge import baseline_certified
from .storage import dump


def _read(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"missing or linked run file: {path.name}")
    return json.loads(path.read_text(encoding="utf-8"))


def _checksum(checkpoint):
    body = {k: v for k, v in checkpoint.items() if k != "checksum"}
    payload = json.dumps(body, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode()).hexdigest()


def _versions(checkpoint, rows):
    """Replay only accepted version transitions. Neither a working edit nor a probe is a deliverable."""
    state = checkpoint["state"]
    base = state.get("base") or checkpoint["config"].get("base")
    baseline = state["baseline_metrics"]
    plan = checkpoint.get("contract", {}).get("stages") or [{}]
    certified = baseline_certified(baseline, plan[-1].get("required_subgates", []))
    best = base if certified else None
    trial = baseline["details"].get("trial_id")
    working = base
    if len(rows) != state["current_step"] or not base:
        raise RuntimeError("step log diverged from checkpoint")
    for number, row in enumerate(rows, 1):
        decision = row.get("decision", {})
        commit = row.get("committed_sha")
        if row.get("step") != number or decision.get("parent", working) != working:
            raise RuntimeError("invalid round lineage")
        if row.get("improved"):
            if not commit or decision.get("status", "promote") != "promote":
                raise RuntimeError("invalid verified transition")
            best = working = commit
            trial = decision.get("selected_trial") or row["eval_metrics"]["details"].get("trial_id")
        elif commit:
            if decision.get("status") != "working" or not checkpoint["contract"]["allow_working"]:
                raise RuntimeError("invalid working transition")
            working = commit
        if row.get("working_commit", working) != working or row.get("verified_best", best) != best:
            raise RuntimeError("step log version mismatch")
    if (state.get("working_commit", state["verified_best_commit"]) != working
            or state["verified_best_commit"] != best
            or state["best_metrics"]["details"].get("trial_id") != trial):
        raise RuntimeError("checkpoint does not match verified history")


class RunStore:
    def __init__(self, run: Path):
        self.root = run
        self.journal = run / ".pending-round.json"

    def load(self, workspace, *, config: dict, contract: dict) -> dict:
        if self.journal.exists():
            self._finish(workspace, config=config, contract=contract)
        checkpoint = _read(self.root / "checkpoint.json")
        self._check(checkpoint, config, contract)
        _versions(checkpoint, self.rows())
        state = checkpoint["state"]
        # v0.5 checkpoints only advanced verified versions.
        state.setdefault("working_commit", state["verified_best_commit"])
        state.setdefault("working_metrics", deepcopy(state["best_metrics"]))
        workspace.require_head(state["working_commit"])
        return checkpoint

    def _check(self, checkpoint, config, contract):
        if checkpoint["config"] != config:
            raise ValueError("experiment configuration differs from checkpoint")
        if "kernel_format" in checkpoint:
            if checkpoint["kernel_format"] != 1 or checkpoint.get("contract") != contract:
                raise ValueError("task contract changed since checkpoint")
            if checkpoint.get("checksum") != _checksum(checkpoint):
                raise RuntimeError("checkpoint changed since the last committed round")
        elif ("contract" in checkpoint or "working_commit" in checkpoint["state"]
              or config.get("format_version") not in (2, 3)):
            raise ValueError("unrecognized checkpoint format")
        Baseline(checkpoint["state"]["baseline_sha256"]).verify(self.root)

    def fail(self, live_state, exc):
        """Never display a provisional HEAD as already committed after an interrupt."""
        path = self.root / "checkpoint.json"
        state = _read(path)["state"] if path.is_file() else dict(live_state)
        state.update(status="failed", current_phase="failed", error=str(exc)[:600],
                     pending_round=self.journal.exists(), updated_at=time.time())
        dump(self.root / "state.json", state)

    def save(self, state, *, checkpoint=None):
        state["updated_at"] = time.time()
        if checkpoint is not None:
            checkpoint["checksum"] = _checksum(checkpoint)
            dump(self.root / "checkpoint.json", checkpoint)
        dump(self.root / "state.json", state)

    def commit_round(self, workspace, *, previous, checkpoint, record):
        """Write intent before moving HEAD. Recover idempotently across a process interruption."""
        if self.journal.exists():
            raise RuntimeError("unrecovered round")
        checkpoint["checksum"] = _checksum(checkpoint)
        dump(self.journal, dict(previous=previous, checkpoint=checkpoint, record=record))
        self._finish(workspace, config=checkpoint["config"], contract=checkpoint["contract"])

    def _finish(self, workspace, *, config, contract):
        intent = _read(self.journal)
        checkpoint, record = intent["checkpoint"], intent["record"]
        self._check(checkpoint, config, contract)
        prior = _read(self.root / "checkpoint.json")
        self._check(prior, config, contract)
        state = checkpoint["state"]
        old_head, new_head = intent["previous"], state["working_commit"]
        step = record["step"]
        previous = prior["state"]
        if (step != state["current_step"] or previous["current_step"] not in (step - 1, step)
                or previous.get("working_commit", previous["verified_best_commit"])
                != (old_head if previous["current_step"] < step else new_head)):
            raise RuntimeError("round intent is inconsistent with the saved version")
        if (record.get("working_commit") != new_head
                or record.get("verified_best") != state["verified_best_commit"]
                or record.get("committed_sha") != (new_head if new_head != old_head else None)):
            raise RuntimeError("round intent version mismatch")
        rows = self.rows()
        if rows and rows[-1] == record:
            rows.pop()
        if len(rows) != step - 1:
            raise RuntimeError("step log diverged from checkpoint")
        _versions(checkpoint, [*rows, record])
        if old_head != new_head:
            workspace.activate_commit(old_head, new_head)
        else:
            workspace.require_head(old_head)
        self._record_once(record)
        dump(self.root / "dag_gantt.json", {"steps": checkpoint["gantt"]})
        self.save(state, checkpoint=checkpoint)
        self.journal.unlink()

    def rows(self):
        path = self.root / "steps.jsonl"
        if path.is_symlink():
            raise ValueError("linked step log")
        if not path.exists():
            return []
        with path.open(encoding="utf-8") as source:
            return [json.loads(line) for line in source]

    def _check_log(self, record):
        path = self.root / "steps.jsonl"
        if path.is_symlink():
            raise ValueError("linked step log")
        content = path.read_text(encoding="utf-8") if path.exists() else ""
        last = json.loads(content.rstrip().split("\n")[-1]) if content else {"step": 0}
        if last["step"] == record["step"] and last == record:
            return None
        if last["step"] != record["step"] - 1:
            raise RuntimeError("step log diverged from checkpoint")
        return content

    def _record_once(self, record):
        content = self._check_log(record)
        if content is None:
            return
        path = self.root / "steps.jsonl"
        tmp = self.root / ".steps.pending"
        if tmp.is_symlink():
            raise ValueError("linked step staging file")
        tmp.write_text(content + json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n",
                       encoding="utf-8")
        tmp.replace(path)
