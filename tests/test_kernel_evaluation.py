"""Synthetic evidence only. No framework, accelerator or model service is needed."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

from posttrain_rsi.evaluation import Baseline, Evaluator, GateRunner, MetricSet, Veto
from posttrain_rsi.kernel.judge import Judge


def row(trial, latency, *, parent="base", gates=(), version="A"):
    return dict(accepted=True, latency=latency, rung="full", returncode=0,
                passed_subgates=list(gates),
                details=dict(trial_id=trial, parent=parent, failed=[], files={"index": version}))


class Comparison(unittest.TestCase):
    def setUp(self):
        self.metric = MetricSet("latency", "min", "ms")
        self.judge = Judge(self.metric)
        self.baseline = row("baseline-first", 20)
        self.best = row("full-previous", 10)
        self.full = row("full-new", 8, version="B")

    def review(self, full=None, **overrides):
        config = dict(parent="base", baseline=self.baseline, best=self.best, pairs=[], required=0, min_gain=0.0)
        return self.judge.review(self.full if full is None else full, **(config | overrides))

    def test_direction_and_separate_references(self):
        comparison = self.metric.compare(self.baseline, self.best, self.full)
        self.assertEqual(comparison, dict(value=8, relative_score=2.5, incremental_ratio=1.25))
        self.assertEqual(MetricSet("latency").ratio(self.best, self.full), 0.8)
        decision, winner = self.review()
        self.assertIs(winner, self.full)
        self.assertEqual(decision["relative_score"], 2.5)
        self.assertEqual(decision["incremental_ratio"], 1.25)
        decision, winner = self.review(row("full-no", 15))
        self.assertEqual(decision["status"], "below_margin")
        self.assertIsNone(winner)

    def test_invalid_inputs_fail_closed(self):
        for invalid in (None, 0, True, -1, 10**1000, "1", float("nan"), float("inf")):
            with self.subTest(value=invalid):
                decision, winner = self.review(row("full-invalid", invalid))
                self.assertEqual(decision["status"], "rejected")
                self.assertIsNone(winner)
        for invalid in ({"name": ""}, {"direction": "auto"}, {"unit": 3}):
            with self.assertRaises(ValueError):
                MetricSet(**invalid)
        with self.assertRaises(ValueError):
            self.metric.ratio(row("baseline-first", 1e300), row("full-overflow", 1e-300))

    def test_current_working_commit_differs_from_verified_reference(self):
        proposed = row("full-edit", 6, parent="working", version="B")
        pair = dict(order=["confirm", "reference"], failed=[],
                    reference=row("reference-a", 9),
                    confirm=row("confirm-a", 8, parent="working", version="B"))
        args = dict(required=1, parent="working", reference_parent="base")
        self.assertEqual(self.review(proposed, **args)[0]["status"], "needs_pair")
        decision, winner = self.review(proposed, pairs=[pair], **args)
        self.assertEqual(decision["status"], "promote")
        self.assertEqual(decision["relative_score"], 2.5)
        self.assertEqual(decision["min_pair_ratio"], 9 / 8)
        self.assertIs(winner, pair["confirm"])  # largest measured latency is conservative
        pair["reference"]["details"]["parent"] = "working"
        self.assertEqual(self.review(proposed, pairs=[pair], **args)[0]["status"], "stale_parent")

    def test_intermediate_evidence_can_only_advance_working_state(self):
        gates = ("loads", "roundtrip", "verified")
        previous = row("full-step1", 14, gates=gates[:1])
        current = row("full-step2", 13, gates=gates[:2])
        args = dict(working=previous, final_subgates=gates, required_subgates=gates[:2], allow_working=True)
        decision, winner = self.review(current, **args)
        self.assertEqual(decision["status"], "working")
        self.assertIsNone(winner)
        for change in ({"allow_working": False}, {"has_diff": False}, {"working": current},
                       {"pairs": [{}]}, {"required_subgates": gates}):
            with self.subTest(change=change):
                self.assertEqual(self.review(current, **(args | change))[0]["status"], "rejected")
        for change in ({"accepted": False}, {"stage_accepted": False}, {"rung": "probe"},
                       {"latency": 0}, {"latency": float("nan")}, {"passed_subgates": ["loads", "loads"]},
                       {"passed_subgates": ["roundtrip"]}, {"passed_subgates": ["loads", "roundtrip", "other"]},
                       {"details": current["details"] | {"failed": ["veto"]}}):
            with self.subTest(change=change):
                self.assertEqual(self.review(current | change, **args)[0]["status"], "rejected")
        final = row("full-step3", 9, gates=gates)
        self.assertEqual(self.review(final, **args, required=1)[0]["status"], "needs_pair")
        self.assertEqual(self.review(final, **args, min_gain=0.2)[0]["status"], "below_margin")
        self.assertEqual(self.review(final, **args)[0]["status"], "promote")

    def test_explicit_working_version_does_not_invent_a_score(self):
        args = dict(allow_working=True, required_subgates=("loads",),
                    final_subgates=("loads", "timed"), working=self.best)
        partial = row("full-load", 1, gates=["loads"])
        del partial["latency"]
        self.assertEqual(self.review(partial, **args)[0]["status"], "rejected")
        partial["final_accepted"] = False
        decision, winner = self.review(partial, **args)
        self.assertEqual(decision["status"], "working")
        self.assertIsNone(winner)
        self.assertNotIn("relative_score", decision)
        self.assertNotIn("latency", partial)
        self.assertEqual(self.review(partial | {"latency": float("nan")}, **args)[0]["status"], "rejected")
        self.assertEqual(self.review(partial, **(args | {"allow_working": False}))[0]["status"], "rejected")
        partial.update(passed_subgates=["loads", "timed"], final_accepted=True)
        self.assertEqual(self.review(partial, **args)[0]["status"], "rejected")

    def test_trial_role_is_independent_of_protocol_phase(self):
        for role, actual in [("baseline", "baseline"), ("probe", "probe"), ("full", "full"),
                             ("direct", "full"), ("reference", "reference"),
                             ("confirm", "confirm"), ("confirm_direct", "confirm")]:
            trial = row(actual + "-id", 10)
            if role == "probe":
                trial["rung"] = "probe"
            Evaluator.verify_receipt(trial, role, "base")
            with self.assertRaises(ValueError):
                Evaluator.verify_receipt(trial, role, "wrong-parent")
            with self.assertRaises(ValueError):
                Evaluator.verify_receipt(trial, "full" if role == "probe" else "probe", "base")

    def test_malformed_or_replayed_trial_does_not_advance(self):
        for full in (self.best, self.full | {"accepted": 1}, self.full | {"returncode": False},
                     self.full | {"details": self.full["details"] | {"failed": ["policy"]}}):
            self.assertEqual(self.review(full)[0]["status"], "rejected")


class Evidence(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.run_dir = Path(tmp.name).resolve()
        self.baseline = row("baseline-first", 20)

    def test_raw_baseline_and_snapshot_stay_distinct(self):
        path = self.run_dir / "baseline.json"
        path.write_bytes(b'{"durations":[19,21]}\n')
        original = path.read_bytes()
        baseline = Baseline.capture(self.run_dir, self.baseline)
        baseline.verify(self.run_dir)
        self.assertEqual(path.read_bytes(), original)
        path.write_bytes(b"{}")
        with self.assertRaisesRegex(RuntimeError, "baseline changed"):
            baseline.verify(self.run_dir)

    def test_new_baseline_requires_an_accepted_full_run(self):
        for bad in ({"accepted": False}, {"rung": "probe"}, {"returncode": True},
                    {"details": self.baseline["details"] | {"trial_id": "full-replay"}},
                    {"details": self.baseline["details"] | {"failed": ["invalid"]}}):
            with self.assertRaises(ValueError):
                Baseline.capture(self.run_dir, self.baseline | bad)
        path = self.run_dir / "baseline.json"
        self.assertFalse(path.exists())
        Baseline.capture(self.run_dir, self.baseline)
        self.assertEqual(json.loads(path.read_text()), self.baseline)

    def test_recheck_files_without_a_backend(self):
        path = self.run_dir / "index"
        path.write_text("v1")
        evaluator = Evaluator(metrics=MetricSet("latency", "min", "ms"))
        files = evaluator.fingerprints(self.run_dir, ["index"])
        trial = row("full-next", 5)
        trial["details"]["files"] = files
        evaluator.verify(self.run_dir, trial)
        self.assertEqual(evaluator.selected(trial), {"latency": 5})
        self.assertTrue(evaluator.measured(trial))
        self.assertEqual(evaluator.probe_outcome(trial), "passed")
        path.write_text("v2")
        with self.assertRaises(RuntimeError):
            evaluator.verify(self.run_dir, trial)
        (self.run_dir / "alias").symlink_to(path)
        for invalid in ("alias", "../sibling", str(path)):
            with self.assertRaises(RuntimeError):
                evaluator.fingerprints(self.run_dir, [invalid])

    def test_generic_runner_uses_injected_runtime_and_rejects_ambiguous_results(self):
        record = "GATE_METRIC " + json.dumps(self.baseline)

        class Worker:
            def run(self, command, env, timeout, cwd):
                return 0, record, ""

        output = GateRunner(Worker()).execute(["measure"], env={}, timeout=1, cwd=self.run_dir)
        self.assertEqual(output.result["latency"], 20)
        self.assertTrue(output.result["accepted"])
        self.assertNotIn("primary_score", output.result)
        for code, stdout in [(0, ""), (0, record + "\n" + record), (1, record),
                             (0, 'GATE_METRIC {"accepted":false,"accepted":true,"details":{"failed":[]}}'),
                             (0, 'GATE_METRIC {"accepted":true,"details":{"failed":["veto"]}}')]:
            self.assertFalse(GateRunner.parse(stdout, "", code)["accepted"])

    def test_real_process_veto_cannot_replace_the_score(self):
        path = self.run_dir / "check.py"
        path.write_text("print('GATE_METRIC {}')\nraise SystemExit(1)\n")
        check = Veto(path, hashlib.sha256(path.read_bytes()).hexdigest(), (), self.run_dir)
        line = "GATE_METRIC " + json.dumps(self.baseline)
        cmd = [sys.executable, "-I", "-B", "-c", f"print({line!r})"]
        kwargs = dict(env={}, timeout=10, cwd=self.run_dir, checks=[check])
        output = GateRunner().execute(cmd, **kwargs)
        self.assertFalse(output.result["accepted"])
        self.assertEqual(output.result["details"]["failed"], [path.name])
        self.assertEqual(output.result["latency"], 20)
        path.write_text("raise SystemExit(0)\n")
        with self.assertRaisesRegex(RuntimeError, "check changed"):
            GateRunner().execute(cmd, **kwargs)

    def test_failed_or_timed_out_process_cannot_promote_stdout(self):
        line = "GATE_METRIC " + json.dumps(self.baseline)
        cmd = [sys.executable, "-I", "-B", "-c",
               f"import time; print({line!r}, flush=True); time.sleep(5)"]
        outcome = GateRunner().execute(cmd, env={}, timeout=0.05, cwd=self.run_dir)
        self.assertEqual(outcome.result["returncode"], 124)
        self.assertFalse(outcome.result["accepted"])
        self.assertIn("timed out", outcome.result["stderr"])

    def test_rl_task_preserves_quality_when_a_runtime_is_injected(self):
        from types import SimpleNamespace
        from unittest.mock import patch

        from posttrain_rsi.tasks.rl_evaluation import RLEvaluator

        cfg = dict(device="cuda", gpus="0", rollout_backend="sample", timeout=5)
        adapter = SimpleNamespace(name="example", worker_env=lambda *args: {})
        (self.run_dir / "adapter.json").write_text(json.dumps(cfg))
        calls = []

        class Worker:
            def run(self, command, env, timeout, cwd):
                calls.append((command, env))
                result = dict(accepted=True, smoke_ok=True, parity_ok=False,
                              primary_score=20, speedup=20, tokens_per_s=20, step_time_s=1,
                              details={"failed": []})
                return 0, "GATE_METRIC " + json.dumps(result), ""

        evaluator = RLEvaluator(cfg, adapter, "cuda", runtime=Worker())
        with (patch("posttrain_rsi.tasks.rl_gates.binding", return_value=adapter),
              patch.dict("os.environ", {"OPENAI_API_KEY": "test-only"})):
            result = evaluator.evaluate(self.run_dir, self.run_dir / "target")
        self.assertFalse(result["accepted"])
        self.assertEqual(result["primary_score"], 0)
        self.assertFalse(evaluator.measured(result))
        self.assertEqual(len(calls), 1)
        self.assertNotIn("OPENAI_API_KEY", calls[0][1])
        with self.assertRaisesRegex(ValueError, "mandatory"):
            evaluator.evaluate(self.run_dir, self.run_dir / "target", required_subgates=["partial"])
