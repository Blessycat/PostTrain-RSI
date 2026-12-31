# SPDX-License-Identifier: Apache-2.0
# Extracted from HV-RSI/verl_rsi/tasks/rl.py and core/controller.py.
"""RL-specific worker binding, scope verification and independent pair checks."""
from __future__ import annotations

import json

from ..evaluation import Evaluator, GateRunner, MetricSet
from .rl_gates import execute_single_gate, receipt_path
from .rl_score import Policy, compare, measure
from .rl_worker import validate_tree


class RLEvaluator(Evaluator):
    """Every accepted RL window must pass the full fixed quality policy."""

    def __init__(self, cfg, adapter, device, *, runtime=None):
        # The gate compares each probe with the corresponding baseline prefix.
        super().__init__(MetricSet(name="primary_score", direction="max", unit="ratio"))
        self.cfg = cfg
        self.adapter = adapter
        self.device = device
        self.runner = GateRunner(runtime)

    def contract(self):
        return {name: self.cfg.get(name) for name in
                ("policy", "workload", "probe_steps", "probe_min_speedup", "checks", "paired_sampling")}

    def evaluate(self, run, repo, *, probe=False, namespace=None, phase=None, required_subgates=()):
        if required_subgates:
            raise ValueError("RL quality checks are mandatory and cannot be staged")
        overrides = None
        if namespace is not None:
            overrides = namespace.to_env_overrides(self.device) | self.adapter.worker_env(self.cfg, namespace)
        if phase is None:
            phase = "auto" if repo == run / "target" and not probe else "perf"
        return execute_single_gate(run, repo, self.cfg, "probe" if probe else "full",
                                   phase, overrides, runner=self.runner)

    @staticmethod
    def measured(result):
        return bool(result["details"].get("log"))

    @staticmethod
    def selected(result):
        return {k: result[k] for k in ("speedup", "tokens_per_s", "step_time_s") if k in result}

    def probe_outcome(self, result):
        if result["accepted"]:
            return "passed"
        if not self.measured(result):
            return "error"
        if not result["parity_ok"]:
            return "quality"
        if result["details"].get("failed") == ["probe_min_speedup"]:
            return "screen"
        return "veto"

    def verify(self, repo, result):
        trial = result["details"]["trial_id"]
        _, files = validate_tree(repo, self.cfg, trial.startswith("baseline-"),
                                 incumbent=trial.startswith("reference-"))
        if files != result["details"]["files"]:
            raise RuntimeError("candidate changed after measurement")

    def check_pair(self, run, reference, candidate):
        """Re-read the two independent training windows, including all warmup rows."""
        policy = Policy(**self.cfg["policy"])

        def read(metrics):
            path = receipt_path(run, metrics)
            receipt = json.loads(path.read_text())
            raw = measure(path.with_name("train.log"), policy, parser=self.adapter.parse)
            stats = receipt["stats"]
            if (receipt["metrics"] != metrics or raw["rows"] != stats["rows"]
                    or raw["tokens_per_s"] != metrics["tokens_per_s"]):
                raise RuntimeError("confirmation evidence changed after measurement")
            return raw, stats.get("sampling_digests")

        base, streams = read(reference)
        trial, repeated = read(candidate)
        if self.cfg.get("paired_sampling") and (not streams or len(streams) != policy.steps or streams != repeated):
            return ["sampling"]
        return compare(base, trial, policy)["details"]["failed"]
