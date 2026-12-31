# SPDX-License-Identifier: Apache-2.0
# Adapted from RedRSI-RL/evaluation/gate_runner.py (redai-studio, ad8ba7b)
# and HV-RSI. Separate trusted gate orchestration from task-specific checks.
"""The evaluator translates evidence. The gate runner owns process and veto semantics."""
from __future__ import annotations

import hashlib
import json
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from ..runtimes.process import ProcessRuntime, Runtime
from .metrics import MetricSet


def rejected(message: str, **context) -> dict:
    return dict(accepted=False, stderr=message[-800:], details={"error": message[-800:]}, **context)


def verify_receipt(result: dict, role: str, parent: str | None) -> None:
    """Require an unambiguous receipt for an accepted trial.

    A direct run still produces a full receipt. A repeated direct run produces
    a confirmation receipt. Only probes can use a shortened window.
    """
    expected = {"direct": "full", "confirm_direct": "confirm"}.get(role, role)
    if expected not in ("baseline", "probe", "full", "reference", "confirm"):
        raise ValueError("unknown trial role")
    if not isinstance(result, dict) or not isinstance(result.get("details"), dict):
        raise ValueError("missing trial evidence")
    details = result["details"]
    trial = details.get("trial_id")
    if (result.get("accepted") is not True or result.get("stage_accepted", True) is not True
            or result.get("rung") != ("probe" if expected == "probe" else "full")
            or type(result.get("returncode")) is not int or result["returncode"] != 0
            or details.get("failed") != [] or not isinstance(details.get("files"), dict)
            or not isinstance(trial, str) or not re.fullmatch(expected + "-[a-zA-Z0-9_-]{1,64}", trial)
            or not isinstance(details.get("parent"), str) or not details["parent"]
            or (parent is not None and details["parent"] != parent)):
        raise ValueError("trial receipt does not match its execution")


class Evaluator:
    """Implement evaluate for a task. Override evidence checks where the task needs more."""

    verify_receipt = staticmethod(verify_receipt)

    def __init__(self, metrics: MetricSet | None = None):
        self.metrics = metrics if metrics is not None else MetricSet()

    def contract(self) -> dict:
        """Return JSON-safe inputs, windows and tolerances to pin across restarts."""
        return {}

    def evaluate(self, run: Path, repo: Path, *, probe=False, namespace=None,
                 phase=None, required_subgates=()) -> dict:
        raise NotImplementedError

    @staticmethod
    def measured(result: dict) -> bool:
        return bool(result.get("details", {}).get("trial_id"))

    def selected(self, result: dict) -> dict:
        return {self.metrics.name: self.metrics.compute(result)}

    def probe_outcome(self, result: dict) -> str:
        if result["accepted"]:
            return "passed"
        return "veto" if self.measured(result) else "error"

    @staticmethod
    def fingerprints(repo: Path, names) -> dict[str, str]:
        """Hash the declared files, rejecting traversal and symlink substitution."""
        root = repo.resolve()
        fingerprints = {}
        for name in names:
            relative = Path(name)
            path = root / relative
            if (relative.is_absolute() or ".." in relative.parts
                    or any(part.lower() == ".git" for part in relative.parts)
                    or path.resolve() != path or not path.is_file()):
                raise RuntimeError(f"missing or linked candidate file: {name}")
            fingerprints[str(name)] = hashlib.sha256(path.read_bytes()).hexdigest()
        return fingerprints

    def verify(self, repo: Path, result: dict) -> None:
        files = result["details"]["files"]
        if not isinstance(files, dict) or self.fingerprints(repo, files) != files:
            raise RuntimeError("candidate changed after measurement")

    def check_pair(self, run: Path, reference: dict, candidate: dict) -> list[str]:
        """Additional task-specific vetoes. The judge always checks lineage and scores."""
        return []


@dataclass(frozen=True)
class Veto:
    """A pinned user check can reject a result but cannot replace the measurement."""

    path: Path
    sha256: str
    arguments: tuple[str, ...]
    cwd: Path

    def command(self) -> list[str]:
        script = self.path
        if (script.suffix not in (".py", ".sh") or script.is_symlink()
                or script.parent.is_symlink() or not script.is_file()
                or hashlib.sha256(script.read_bytes()).hexdigest() != self.sha256):
            raise RuntimeError("acceptance check changed after launch")
        return ["bash" if script.suffix == ".sh" else sys.executable, str(script), *self.arguments]


@dataclass(frozen=True)
class GateExecution:
    result: dict
    stdout: str
    checks_s: float


def _unique(pairs):
    values = {}
    for key, value in pairs:
        if key in values:
            raise ValueError(f"duplicate gate field: {key}")
        values[key] = value
    return values


class GateRunner:
    """One authoritative measurement followed by mandatory, veto-only checks."""

    def __init__(self, runtime: Runtime | None = None):
        self.runtime = runtime if runtime is not None else ProcessRuntime()

    @staticmethod
    def parse(stdout, stderr, code, *, validate=None) -> dict:
        records = [line[len("GATE_METRIC "):] for line in stdout.splitlines()
                   if line.startswith("GATE_METRIC ")]
        if len(records) != 1:
            return rejected(stderr or "expected one explicit GATE_METRIC object")
        try:
            row = json.loads(records[0], object_pairs_hook=_unique)
            if not isinstance(row, dict) or not isinstance(row.get("details"), dict):
                raise ValueError("invalid gate details")
            if row.get("accepted") is True:
                if type(code) is not int or code != 0 or row["details"].get("failed") != []:
                    raise ValueError("gate failed")
                if validate is not None:
                    validate(row)
            else:
                row.update(accepted=False, stderr=stderr[-800:])
            json.dumps(row, allow_nan=False)
            return row
        except (TypeError, ValueError, OverflowError) as exc:
            return rejected(f"invalid gate result: {exc}")

    def execute(self, command: list[str], *, env: dict, timeout: float, cwd: Path,
                rung="full", phase="auto", validate=None, checks=(), check_env=None) -> GateExecution:
        started = time.monotonic()
        code, stdout, stderr = self.runtime.run(command, env, timeout, cwd)
        result = self.parse(stdout, stderr, code, validate=validate)
        checks_s = 0.0
        if result["accepted"]:
            for check in checks:
                args = check.command()
                overrides = check_env(result) if check_env is not None else {}
                check_start = time.monotonic()
                code, _, err = self.runtime.run(args, env | overrides, timeout, check.cwd)
                checks_s += time.monotonic() - check_start
                if type(code) is not int or code != 0:
                    result.update(accepted=False, stderr=err[-500:])
                    result["details"]["failed"].append(check.path.name)
                    break
        result.update(returncode=code, rung=rung, phase=phase, eval_wall_s=time.monotonic() - started)
        return GateExecution(result, stdout, checks_s)
