# SPDX-License-Identifier: Apache-2.0
# Adapted from RedRSI-RL/evaluation/gate_runner.py (ad8ba7b).
# Measurements belong to the script. Identity, comparison and adoption stay in the program.
"""Measure a candidate using the frozen script or training command in a recipe."""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from ..agents.explorer import matches_globs
from ..kernel.storage import dump
from .evaluator import Evaluator, GateRunner, _unique, rejected
from .metrics import MetricSet
from .window import compare, summarize


def _decode(text, mode):
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    records = [line[len("GATE_METRIC"):].strip() for line in lines
               if line.split(None, 1)[0] == "GATE_METRIC"]
    if not records and mode == "cmd" and lines:
        records = [lines[-1]]
    if len(records) != 1:
        raise ValueError("expected one GATE_METRIC record")
    data = records[0]
    if data.startswith("{"):
        row = json.loads(data, object_pairs_hook=_unique)
    else:
        fields = [item.partition("=") for item in data.split()]
        if not fields or any(not name or not sep for name, sep, _ in fields):
            raise ValueError("expected JSON or key=value metrics")
        row = _unique((name, json.loads(value)) for name, _, value in fields)
    if not isinstance(row, dict):
        raise ValueError("expected a metric mapping")
    json.dumps(row, allow_nan=False)
    return row


class MeasurementRunner(GateRunner):
    """Strict Gate output, with a smaller input contract than an internal trial receipt."""

    def __init__(self, config, trial, reference, runtime=None):
        super().__init__(runtime)
        self.config, self.trial, self.reference = config, trial, reference

    def parse(self, stdout, stderr, code, *, validate=None):
        for name, text in (("stdout", stdout), ("stderr", stderr)):
            with (self.trial / (name + ".log")).open("x", encoding="utf-8") as fp:
                fp.write(text)
        if code != 0:
            return rejected(f"measurement exited {code}, see {self.trial.name}/stderr.log")
        mode = self.config["measurement"]["mode"]
        rules = self.config["constraints"]
        metric = self.config["metric"]["name"]
        try:
            if "window" in self.config["measurement"]:
                details = summarize(stdout, self.config)
                failed = compare(rules, self.reference or details, details)
                details["failed"] = failed
                return {"accepted": not failed, metric: details["observations"][metric], "details": details}
            raw = _decode(stdout, mode)
            if "accepted" not in raw and (mode != "cmd" or not rules):
                raise ValueError("measurement requires accepted or explicit command constraints")
            flags = ("accepted", "smoke_ok", "parity_ok", "stage_accepted", "final_accepted")
            if any(type(raw.get(flag, True)) is not bool for flag in flags):
                raise ValueError("expected boolean gate verdicts")
            details = raw.get("details", {})
            if not isinstance(details, dict) or raw.get("returncode", 0) != 0:
                raise ValueError("contradictory gate result")
            failed = [flag for flag in flags if raw.get(flag) is False]
            if details.get("failed", []) != [] or raw.get("failed", []) != []:
                failed.append("gate")
            if failed and metric not in raw:
                return {"accepted": False, "details": {"failed": failed}}
            values = {name: raw.get(name) for name in [metric, *rules]}
            for key, value in values.items():
                if type(value) not in (float, int) or not math.isfinite(value):
                    raise ValueError(f"missing or invalid {key}")
            if values[metric] <= 0:
                raise ValueError("objective must be positive")
            observed = {"observations": values}
            failed.extend(compare(rules, self.reference or observed, observed))
            # Never trust a script's parent, trial ID, decision, speedup or file hashes.
            return {"accepted": not failed, metric: values[metric],
                    "details": {"failed": failed, "observations": values}}
        except (TypeError, ValueError, OverflowError) as exc:
            return rejected(f"invalid measurement: {exc}")


def _git(path, *args):
    return subprocess.check_output(["git", "-c", "core.hooksPath=/dev/null", *args],
                                   cwd=path, text=True)


def _env(config, run, repo, trial, role, namespace):
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("CODEX_", "ANTHROPIC_", "OPENAI_", "HV_RSI_MEMORY_", "GIT_"))
           and not k.upper().endswith(("_TOKEN", "_SECRET", "_PASSWORD", "_API_KEY"))}
    for key in ("PYTHONHOME", "PYTHONPATH", "BASH_ENV", "ENV", "GH_TOKEN"):
        env.pop(key, None)
    rung = "probe" if role == "probe" else "full"
    env.update(REDRSI_REPO_PATH=str(repo), REDRSI_TARGET_REPO=str(run / "target"),
               REDRSI_RUN_DIR=str(run), REDRSI_RUNG=rung, RSI_TRIAL_DIR=str(trial),
               RSI_PHASE=role, PYTHONDONTWRITEBYTECODE="1")
    ids = ",".join(map(str, config["resources"]))
    env["CUDA_VISIBLE_DEVICES"] = ids if config["device"] == "cuda" else ""
    env["ASCEND_RT_VISIBLE_DEVICES"] = ids if config["device"] == "npu" else ""
    if namespace is not None:
        env.update(namespace.to_env_overrides(config["device"]))
    return env


def pinned_gate(run, spec):
    path = run / "gates" / spec["file"]
    if (path.parent != run / "gates" or path.resolve() != path or not path.is_file()
            or hashlib.sha256(path.read_bytes()).hexdigest() != spec["sha256"]):
        raise RuntimeError("pinned gate changed or missing")
    return path


class ScriptEvaluator(Evaluator):
    def __init__(self, config, runtime=None):
        super().__init__(MetricSet(**config["metric"]))
        self.config, self.runtime = config, runtime
        self.patterns = [pattern for paths in config["scopes"].values() for pattern in paths]

    def contract(self):
        return {k: self.config[k] for k in ("measurement", "constraints", "protected", "scopes")}

    def _files(self, repo):
        # Fingerprint the same editable set for clean incumbents and dirty candidates.
        names = _git(repo, "ls-files", "--cached", "--others", "-z").split("\0")
        return self.fingerprints(repo, sorted({n for n in names if matches_globs(self.patterns, n)
                                              and (repo / n).exists()}))

    def evaluate(self, run: Path, repo: Path, *, probe=False, namespace=None, phase=None, required_subgates=()):
        if required_subgates:
            raise ValueError("the external gate must always run all quality checks")
        role = phase or ("baseline" if namespace is None else "probe" if probe else "full")
        trial = Path(tempfile.mkdtemp(prefix=role + "-", dir=run / "trials"))
        env = _env(self.config, run, repo, trial, role, namespace)
        rung = env["REDRSI_RUNG"]
        spec = self.config["measurement"]
        if spec["mode"] == "cmd":
            command = spec["argv"]
        else:
            path = pinned_gate(run, spec)
            command = ["bash" if path.suffix == ".sh" else sys.executable, str(path), str(repo), rung]
        baseline = run / "baseline.json"
        if role == "baseline" and (baseline.exists() or baseline.is_symlink()):
            raise ValueError("baseline already exists")
        reference = None if role == "baseline" else json.loads(baseline.read_bytes())["details"]
        head = _git(repo, "rev-parse", "--verify", "HEAD").strip()
        files = self._files(repo)
        runner = MeasurementRunner(self.config, trial, reference, self.runtime)
        execution = runner.execute(command, env=env, timeout=self.config["timeout"], cwd=repo,
                                   rung=rung, phase=role)
        if spec["mode"] != "cmd":
            pinned_gate(run, spec)
        if role == "baseline" and (baseline.exists() or baseline.is_symlink()):
            raise RuntimeError("gate wrote the protected baseline")
        if head != _git(repo, "rev-parse", "--verify", "HEAD").strip() or files != self._files(repo):
            raise RuntimeError("gate changed the measured source")
        result = execution.result
        result["details"].update(trial_id=trial.name, parent=head, files=files)
        dump(trial / "receipt.json", result, "x")
        return result

    def measured(self, result):
        return "observations" in result.get("details", {})

    def probe_outcome(self, result):
        if result["accepted"]:
            return "passed"
        return "quality" if result.get("details", {}).get("failed") else "error"

    def selected(self, result):
        return dict(result["details"]["observations"])

    def check_pair(self, run, reference, candidate):
        return compare(self.config["constraints"], reference["details"], candidate["details"])
