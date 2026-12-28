"""CPU-only integration cases for optional screening and independent confirmation."""
import json
from pathlib import Path
import unittest

import test_adapter_contract


def read(path):
    return json.loads(path.read_text())


class Decisions(unittest.TestCase):
    setUp = test_adapter_contract.AdapterContract.setUp
    commit = test_adapter_contract.AdapterContract.commit
    cli = test_adapter_contract.AdapterContract.cli
    job = test_adapter_contract.AdapterContract.job

    def replace_trainer(self, change):
        path = self.repo / "sample.py"
        path.write_text(change(path.read_text()))
        self.commit()

    def test_baseline_accounts_for_what_the_clock_can_actually_explain(self):
        # Synthetic step durations exceed elapsed time. They cannot justify a cost estimate.
        run = Path(self.job()["run"])
        ref = read(next((run / "trials").glob("baseline-*/result.json")))["metrics"]
        self.assertIn("timing", ref["details"])
        clock = ref["details"]["timing"]
        self.assertEqual(clock["warmup_s"], 6)
        self.assertEqual(clock["timed_s"], 12)
        self.assertGreater(clock["process_s"], 0)
        self.assertIsNone(clock["outside_steps_s"])
        self.assertIsNone(clock["estimated_probe_ratio"])
        self.assertAlmostEqual(clock["gate_s"] + clock["process_s"] + clock["checks_s"], ref["eval_wall_s"])

    def test_token_drift_hidden_by_the_tail_still_fails_a_direct_run(self):
        # First scored step is 20% light, last step 20% heavy. The full total matches.
        self.replace_trainer(lambda s: s.replace("6 / width", "0.00001 / width").replace(
            "step, 0.00001 / width, score", "step, 0.00001 / width, score, 120 if width == 1 else step * 48"))
        result = self.job("--direct-full-at", "0.75")
        self.assertFalse(result["improved"])
        step = read(Path(result["run"]) / "steps.jsonl")
        self.assertEqual(step["eval_metrics"]["details"]["errors"]["token_drift"], 0)
        self.assertIn("prefix_token_drift", step["eval_metrics"]["details"]["failed"])
        from test_offline_report import payload
        trial = payload((Path(result["run"]) / "report.html").read_text())["campaigns"][0]["trials"][-1]
        self.assertIn("prefix_token_drift", trial["failed"])
        self.assertFalse(trial["other_veto"])

    def test_expensive_optional_screen_runs_full_once(self):
        # The fixture reports very short steps. Most wall time is process overhead.
        self.replace_trainer(lambda s: s.replace("6 / width", "0.00001 / width"))
        result = self.job("--direct-full-at", "0.8")
        run = Path(result["run"])
        step = read(run / "steps.jsonl")
        self.assertTrue(result["improved"])
        self.assertEqual(result["measured_candidates"], 1)
        self.assertEqual(step["fidelity"]["route"], "direct")
        self.assertGreaterEqual(step["fidelity"]["estimated_probe_ratio"], 0.8)
        self.assertEqual(step["telemetry"]["probe_outcomes"], {"deferred": 1})
        self.assertEqual(step["probes"], {})
        self.assertFalse(list((run / "trials").glob("probe-*")))
        self.assertEqual(len(list((run / "trials").glob("full-*/result.json"))), 1)
        self.assertEqual(step["eval_metrics"]["details"]["prefix"]["steps"], 2)
        self.assertTrue(step["eval_metrics"]["details"]["prefix"]["accepted"])
        self.assertFalse(next(n["gpu_ids"] for n in read(run / "dag_gantt.json")["steps"][0]["nodes"]
                              if n["type"] == "probe"))

    def test_no_cost_guess_when_logged_steps_exceed_wall_time(self):
        run = Path(self.job("--direct-full-at", "0.8")["run"])
        step = read(run / "steps.jsonl")
        self.assertEqual(step["fidelity"]["route"], "staged")
        self.assertEqual(len(list((run / "trials").glob("probe-*"))), 1)

    def test_direct_screen_checks_the_prefix_and_the_last_step(self):
        self.replace_trainer(lambda s: s.replace("6 / width", "0.00001 / width"))
        cfg = self.root / "late.json"
        cfg.write_text('{"mode":"late"}')
        result = self.job("--direct-full-at", "0.75", "--adapter-config", cfg)
        run = Path(result["run"])
        self.assertFalse(result["improved"])
        self.assertEqual(result["verified_best"], result["base"])
        self.assertFalse(list((run / "trials").glob("probe-*")))
        trial = read(next((run / "trials").glob("full-*/result.json")))
        self.assertEqual(len(trial["stats"]["rows"]), 3)
        self.assertTrue(trial["metrics"]["details"]["prefix"]["accepted"])
        self.assertIn("reward_drop", trial["metrics"]["details"]["failed"])

    def test_probe_threshold_and_extra_checks_cannot_be_skipped(self):
        check = self.root / "check.py"
        check.write_text('import sys\nsys.exit(int(sys.argv[2] == "probe"))\n')
        for flags in [("--probe-min-speedup", "3"), ("--check", check)]:
            with self.subTest(flags=flags):
                result = self.job("--probe-steps", "3", "--direct-full-at", "1", *flags)
                run = Path(result["run"])
                self.assertFalse(result["improved"])
                self.assertEqual(read(run / "steps.jsonl")["fidelity"]["route"], "staged")
                self.assertEqual(len(list((run / "trials").glob("probe-*"))), 1)
                self.assertFalse(list((run / "trials").glob("full-*")))

    def test_invalid_cost_gate_fails_before_spending_devices(self):
        for threshold in ("0", "1.1", "nan"):
            with self.subTest(threshold=threshold):
                self.assertIn("direct-full-at", self.job("--direct-full-at", threshold, "--check-only", code=2))
        self.assertFalse(self.out.exists())

    def test_alternating_pairs_publish_a_measured_conservative_result(self):
        # The first full run is 2x. Repeated candidate measurements reproduce only 1.6x.
        self.replace_trainer(lambda s: s.replace("6 / width",
            '3.75 if os.environ["FIXTURE_TRIAL"].startswith("confirm-") else 6 / width'))
        result = self.job("--confirm-pairs", "2", "--min-gain", "0.05")
        self.assertTrue(result["improved"])
        self.assertAlmostEqual(result["speedup"], 1.6)
        self.assertAlmostEqual(result["best_tps"], 32)
        run = Path(result["run"])
        choice = read(run / "steps.jsonl")["decision"]
        self.assertEqual(choice["status"], "promote")
        self.assertEqual(choice["parent"], result["base"])
        self.assertEqual(choice["selected_trial"], result["best_trial_id"])
        self.assertTrue(result["best_trial_id"].startswith("confirm-"))
        self.assertAlmostEqual(choice["min_pair_ratio"], 1.6)
        first, second = choice["pairs"]
        self.assertEqual(set(first["order"]), {"reference", "confirm"})
        self.assertEqual(first["order"][::-1], second["order"])
        ids = {p[k] for p in choice["pairs"] for k in ("reference", "confirm")}
        self.assertEqual(len(ids), 4)
        self.assertEqual(result["measured_candidates"], 4)
        self.assertEqual(result["reference_repeats"], 2)
        for trial in ids:
            measured = read(run / "trials" / trial / "result.json")
            self.assertEqual(measured["metrics"]["rung"], "full")
            self.assertTrue(measured["metrics"]["accepted"])
            self.assertEqual(len(measured["stats"]["rows"]), 3)
        self.assertEqual(read(run / "baseline.json")["tokens_per_s"], 20)
        self.assertTrue((run / "best.patch").is_file())
        status = self.cli("status", run)
        self.assertEqual(status["last_round"].get("decision", {}).get("status"), "promote")
        self.assertEqual(status["best_trial_id"], result["best_trial_id"])
        from test_offline_report import payload
        exported = payload((run / "report.html").read_text())["campaigns"][0]
        self.assertEqual(exported["summary"]["best_trial_id"], result["best_trial_id"])
        repeats = [t for t in exported["trials"] if t["kind"] in ("reference", "confirm")]
        self.assertEqual({t["id"] for t in repeats}, ids)
        self.assertTrue(all(t["step"] == 1 for t in repeats))
        self.assertEqual(exported["rounds"][0]["speedup"], 1.6)
        lesson = read(run / "memory_bank_writes.jsonl")
        self.assertEqual(lesson["speedup"], 1.6)
        self.assertIn("selected 1.6000x", lesson["summary"])

    def test_faster_original_result_cannot_beat_a_fresh_faster_incumbent(self):
        self.replace_trainer(lambda s: s.replace("6 / width",
            '2.5 if os.environ["FIXTURE_TRIAL"].startswith("reference-") else 6 / width'))
        result = self.job("--confirm-pairs", "1")
        run = Path(result["run"])
        self.assertFalse(result["improved"])
        self.assertEqual(result["speedup"], 1)
        self.assertEqual(result["verified_best"], result["base"])
        self.assertFalse((run / "best.patch").exists())
        step = read(run / "steps.jsonl")
        self.assertTrue(step["eval_metrics"]["accepted"])  # original gate evidence is immutable
        self.assertAlmostEqual(step["decision"]["min_pair_ratio"], 2.5 / 3)
        self.assertEqual(step["decision"]["status"], "not_reproduced")
        lesson = read(run / "memory_bank_writes.jsonl")
        self.assertEqual(lesson["outcome"], "rejected")
        self.assertIsNone(lesson["speedup"])
        self.assertIn("not_reproduced", lesson["summary"])
        self.assertIn("min pair 0.8333x", lesson["summary"])

    def test_fresh_pair_must_match_quality_against_each_other(self):
        # Both arms are within 0.15 of the initial reward. Their difference is 0.20.
        self.replace_trainer(lambda s: s.replace("    print(\"SAMPLE\"",
            '    score = {"reference": 1.1, "confirm": 0.9}.get(os.environ["FIXTURE_TRIAL"].split("-")[0], score)\n'
            '    print("SAMPLE"'))
        result = self.job("--confirm-pairs", "1")
        run = Path(result["run"])
        self.assertFalse(result["improved"])
        verdict = read(run / "steps.jsonl")["decision"]
        self.assertEqual(verdict["status"], "pair_quality")
        self.assertIn("reward_drop", verdict["pairs"][0]["failed"])

    def test_extra_veto_applies_to_confirmations_and_stops_further_spending(self):
        check = self.root / "veto.py"
        check.write_text('import os, sys\nfrom pathlib import Path\n'
                         'trial = Path(os.environ["HV_RSI_RESULT"]).parent.name\n'
                         'sys.exit(1 if trial.startswith("confirm-") else 0)\n')
        result = self.job("--confirm-pairs", "3", "--check", check)
        run = Path(result["run"])
        self.assertFalse(result["improved"])
        self.assertEqual(len(list((run / "trials").glob("confirm-*"))), 1)
        self.assertEqual(read(run / "steps.jsonl")["decision"]["status"], "pair_rejected")

    def test_minimal_useful_gain_is_relative_to_incumbent_and_strict(self):
        result = self.job("--min-gain", "1", "--confirm-pairs", "2")
        run = Path(result["run"])
        self.assertFalse(result["improved"])
        self.assertFalse(list((run / "trials").glob("confirm-*")))
        self.assertFalse(list((run / "trials").glob("reference-*")))
        self.assertEqual(read(run / "steps.jsonl")["decision"]["status"], "below_margin")

    def test_rejected_screen_never_spends_confirmations(self):
        (self.repo / "mode").write_text("bad")
        self.commit()
        result = self.job("--confirm-pairs", "2", "--direct-full-at", "1", "--probe-steps", "3")
        run = Path(result["run"])
        self.assertFalse(result["improved"])
        self.assertEqual(len(list((run / "trials").glob("*/result.json"))), 2)
        self.assertEqual(read(run / "steps.jsonl")["decision"]["status"], "rejected")

    def test_reject_invalid_confirmation_policy_before_launch(self):
        for flag, value in [("--min-gain", "-0.1"), ("--min-gain", "inf"), ("--confirm-pairs", "-1")]:
            with self.subTest(flag=flag):
                self.assertIn(flag[2:], self.job(flag, value, "--check-only", code=2))
        self.assertFalse(self.out.exists())
