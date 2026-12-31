# SPDX-License-Identifier: Apache-2.0
"""Drive a caller-owned RSIPod lab. See docs/rsipod.md for its optional dependency.

This is an in-process transaction, not a subprocess launcher or checkpoint loader.
The task owns patch construction, output validation and metric definitions.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import math
from threading import Lock
from typing import Callable, Protocol


class LiveLab(Protocol):
    """The five runtime verbs from hao-ai-lab/rsipod core/INTERFACE.md."""

    def status(self) -> dict: ...
    def reset(self, kind: str = "state") -> dict: ...
    def install(self, patch: dict) -> dict: ...
    def check(self, workload: dict | None = None) -> dict: ...
    def uninstall(self, id: str | None = None) -> dict: ...


class PodRejected(RuntimeError):
    """A candidate failed a gate. The runtime checked rollback before returning control."""

    def __init__(self, reason: str, receipt: dict):
        super().__init__(reason)
        self.receipt = receipt


class PodRecoveryRequired(RuntimeError):
    """Do not schedule more work on this lab until its owner recovers it."""


@dataclass(frozen=True)
class PodExecution:
    metrics: dict
    check: dict
    install: dict | None
    rollback: dict | None
    base_fingerprint: str


class PodRuntime:
    """Serialize checks on one warm lab. The caller must give it exclusive ownership."""

    def __init__(self, lab: LiveLab, *, participants=()):
        if not all(callable(getattr(lab, name, None))
                   for name in ("status", "reset", "install", "check", "uninstall")):
            raise TypeError("expected a running RSIPod lab with all five runtime verbs")
        self._lab = lab
        self._required = frozenset(participants)
        if isinstance(participants, str) or any(not isinstance(p, str) or not p for p in self._required):
            raise ValueError("expected a collection of participant names")
        self._lock = Lock()
        self._fingerprint = None
        self._broken = False

    def _require(self, condition, reason):
        if not condition:
            self._broken = True
            raise PodRecoveryRequired(reason)

    def _control(self, verb, *args):
        # No retry after an uncertain install. A retry could stack a second
        # transaction or an untargeted uninstall could discard somebody else's.
        try:
            result = verb(*args)
        except BaseException as exc:
            self._broken = True
            if not isinstance(exc, Exception):
                raise
            raise PodRecoveryRequired("RSIPod control call failed") from exc
        self._require(isinstance(result, dict), "malformed RSIPod control reply")
        return result

    def _status(self, txn=None):
        status = self._control(self._lab.status)
        edited = txn is not None
        self._require(status.get("ok") is True and (status.get("poison") is False or status.get("poison") == [])
                      and not status.get("recovery_required")
                      and status.get("state") == ("edited" if edited else "base")
                      and status.get("txns") == ([txn] if edited else []),
                      "unexpected RSIPod transaction stack or poisoned state")
        if not edited:
            current = status.get("fingerprint")
            self._require(isinstance(current, str) and current
                          and self._fingerprint in (None, current), "RSIPod base identity changed")
            self._fingerprint = current

    def _reset(self):
        reply = self._control(self._lab.reset, "state")
        self._require(reply.get("ok") is True and isinstance(reply.get("reset"), list)
                      and reply["reset"], "volatile state reset not confirmed")

    def _restore(self, txn):
        self._status(txn)
        rollback = None
        if txn is not None:
            rollback = deepcopy(self._control(self._lab.uninstall, txn))
            self._require(rollback.get("ok") is True and rollback.get("state") == "base"
                          and rollback.get("undone") == [txn] and not rollback.get("recovery_required"),
                          "RSIPod rollback not confirmed")
        self._reset()
        self._status()
        return rollback

    def _witnessed(self, check, txn):
        witness = check.get("witness")
        proof = check.get("proven_by_txn")
        return (check.get("proven") is True and isinstance(witness, dict) and bool(witness)
                and self._required <= witness.keys()
                and (proof is None or isinstance(proof, dict) and proof.get(txn) is True)
                and all(isinstance(row, dict) and row and all(type(n) is int and n > 0 for n in row.values())
                        for row in witness.values()))

    def execute(self, patch: dict | None = None, *, workload: dict | None = None,
                validate: Callable[[dict], bool], measure: Callable[[dict], dict]) -> PodExecution:
        """Run a base (patch=None) or candidate check. Always undo a committed edit.

        Both callbacks consume separate copies of the same check receipt. A
        witness proves execution only. The validator must also check output.
        """
        if not callable(validate) or not callable(measure):
            raise ValueError("supply trusted output validation and measurement callbacks")
        if patch is not None:
            files = patch.get("files") if isinstance(patch, dict) else None
            if (not isinstance(files, dict) or not files or set(patch) - {"files", "accept", "undo_resets"}
                    or not all(isinstance(name, str) and all(part.isidentifier() for part in name.split("."))
                               and isinstance(text, str) for name, text in files.items())
                    or not all(isinstance(patch[key], list) and all(isinstance(s, str) for s in patch[key])
                               for key in ("accept", "undo_resets") if key in patch)):
                raise ValueError("expected a trusted RSIPod files patch keyed by module name")
        with self._lock:
            self._require(not self._broken, "RSIPod lab is quarantined")
            self._status()
            self._reset()
            txn, install = None, None
            try:
                if patch is not None:
                    install = self._control(self._lab.install, deepcopy(patch))
                    outcome = install.get("outcome")
                    if outcome in ("refused", "aborted", "rolled_back"):
                        raise PodRejected(f"RSIPod install {outcome}", install)
                    txn = install.get("id")
                    self._require(outcome == "committed" and isinstance(txn, str) and txn,
                                  "RSIPod commit outcome or transaction ID unknown")
                    if install.get("ok") is not True:
                        raise PodRejected("inconsistent RSIPod install receipt", install)
                    self._status(txn)
                # A lab may recycle its own reply buffers during reset.
                check = deepcopy(self._lab.check(deepcopy(workload)))
                if not isinstance(check, dict) or check.get("ok") is not True or "output" not in check:
                    raise PodRejected("RSIPod workload failed", check if isinstance(check, dict) else {})
                if txn is not None and not self._witnessed(check, txn):
                    raise PodRejected("missing live execution witness", check)
                if txn is None and check.get("proven") is not None:
                    raise PodRejected("baseline unexpectedly reports a live edit", check)
                if validate(deepcopy(check)) is not True:
                    raise PodRejected("task output validation failed", check)
                metrics = measure(deepcopy(check))
                if (not isinstance(metrics, dict) or not metrics or
                        not all(isinstance(k, str) and k and type(v) in (int, float) and math.isfinite(v)
                                for k, v in metrics.items())):
                    raise ValueError("measurement must return finite numeric metrics")
                install = deepcopy(install)
            finally:
                if not self._broken:
                    rollback = self._restore(txn)
            return PodExecution(metrics, check, install, rollback, self._fingerprint)
