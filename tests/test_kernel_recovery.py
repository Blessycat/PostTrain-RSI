"""Interrupt a CPU campaign at the write-ahead journal's actual durability boundaries."""
from collections import Counter
from dataclasses import replace
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from posttrain_rsi.evaluation import Evaluator, MetricSet
from posttrain_rsi.execution.workspace import Workspace
from posttrain_rsi.kernel.controller import RSIController
from posttrain_rsi.kernel.state import RunStore
from posttrain_rsi.kernel.strategy import LoopPolicy
from posttrain_rsi.task import TaskBuilder
from posttrain_rsi.workflows.builder import Scope


def git(path, *args):
    return subprocess.check_output(["git", "-C", str(path), *args], text=True).strip()


def read(path):
    return json.loads(path.read_text())


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


class Shorten:
    """Remove one redundant space in each round, without changing the words."""

    def propose(self, context):
        return {"plan_response": "Remove one extra space."}

    def explore(self, context, plan_response):
        path = context.worktree / "payload.txt"
        path.write_text(path.read_text().replace("  ", " ", 1))
        return {"summary": "Removed one space"}

    def allowed(self, node, changed):
        return changed == ["payload.txt"]


class ByteCount(Evaluator):
    """Record every measurement on disk, surviving fresh controller and evaluator instances."""

    def __init__(self, *, staged=False):
        super().__init__(MetricSet("size", "min", "bytes"))
        self.staged = staged

    def evaluate(self, run, repo, *, probe=False, namespace=None, phase=None, required_subgates=()):
        data = (repo / "payload.txt").read_bytes()
        if data.split() != [b"one", b"two"]:
            raise RuntimeError("changed the task input")
        role = "baseline" if namespace is None else "probe" if probe else phase or "full"
        ledger = run / "measurements.jsonl"
        number = len(rows(ledger)) + 1 if ledger.exists() else 1
        details = dict(trial_id=f"{role}-{number}", parent=git(repo, "rev-parse", "HEAD"),
                       files=self.fingerprints(repo, ["payload.txt"]), failed=[])
        result = dict(accepted=True, rung="probe" if probe else "full", returncode=0,
                      size=len(data), details=details)
        if self.staged:
            result.update(passed_subgates=list(required_subgates), final_accepted="compact" in required_subgates)
            if required_subgates == ("words",):
                del result["size"]  # The intermediate gate checks semantics only.
        with ledger.open("a") as out:
            out.write(json.dumps(dict(role=role, result=result)) + "\n")
        return result


def task(rounds=1):
    return TaskBuilder((Scope(4, "Text", ("payload.txt",)),)).build(
        label="text", goal="Preserve words in fewer bytes", loop=LoopPolicy(rounds, confirm_pairs=1),
        evaluator=ByteCount(), planner=Shorten(), explorer=Shorten())


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        root = Path(folder.name).resolve()
        self.run_dir = root / "run"
        self.target = self.run_dir / "target"
        self.source = root / "source"
        self.source.mkdir()
        git(self.source, "init", "-q")
        git(self.source, "config", "user.name", "Test")
        git(self.source, "config", "user.email", "test@localhost")
        self.payload = self.source / "payload.txt"
        self.payload.write_bytes(b"one    two\n")
        git(self.source, "add", "payload.txt")
        git(self.source, "commit", "-qm", "fixed input")
        self.base = git(self.source, "rev-parse", "HEAD")
        self.modified = self.payload.stat().st_mtime_ns
        self.journal = self.run_dir / ".pending-round.json"
        self.log = self.run_dir / "steps.jsonl"
        self.ledger = self.run_dir / "measurements.jsonl"
        self.checkpoint = self.run_dir / "checkpoint.json"

    def tearDown(self):
        self.assertEqual(git(self.source, "rev-parse", "HEAD"), self.base)
        self.assertEqual(git(self.source, "status", "--porcelain", "--ignored"), "")
        self.assertEqual(self.payload.read_bytes(), b"one    two\n")
        self.assertEqual(self.payload.stat().st_mtime_ns, self.modified)

    def interrupt_before_activation(self):
        with patch.object(Workspace, "activate_commit", side_effect=KeyboardInterrupt("before activation")):
            with self.assertRaisesRegex(KeyboardInterrupt, "before activation"):
                RSIController(self.run_dir).run(task(), repo=self.source)
        pending = read(self.journal)
        self.assertEqual(pending["previous"], self.base)
        self.assertEqual(read(self.checkpoint)["state"]["current_step"], 0)
        self.assertEqual(git(self.target, "rev-parse", "HEAD"), self.base)
        # A pending version is not a published best, even on the failed run's dashboard.
        state = read(self.run_dir / "state.json")
        self.assertIs(state.get("pending_round"), True)
        self.assertEqual(state["current_step"], 0)
        self.assertEqual(state["working_commit"], self.base)
        self.assertEqual(state["verified_best_commit"], self.base)
        self.assertFalse(self.log.exists())
        self.assertEqual(len(rows(self.ledger)), 5)
        return pending

    def assert_consistent(self, rounds, result):
        checkpoint = read(self.checkpoint)
        state = checkpoint["state"]
        steps = rows(self.log)
        expected = list(range(1, rounds + 1))
        self.assertEqual([s["step"] for s in steps], expected)
        self.assertEqual([g["step"] for g in checkpoint["gantt"]], expected)
        self.assertEqual(read(self.run_dir / "dag_gantt.json")["steps"], checkpoint["gantt"])
        self.assertEqual(read(self.run_dir / "stage_plan.json"), checkpoint["stage_plan"])
        self.assertEqual([m["step"] for m in checkpoint["session"] if m["kind"] == "verdict"], expected)
        self.assertEqual(state, read(self.run_dir / "state.json"))
        self.assertEqual(state["current_step"], rounds)
        self.assertFalse(state.get("pending_round"))
        self.assertEqual(result["verified_best"], git(self.target, "rev-parse", "HEAD"))
        self.assertEqual(result["working_commit"], steps[-1]["committed_sha"])
        self.assertEqual(result["verified_best"], state["verified_best_commit"])
        self.assertEqual(result["measured_candidates"], 3 * rounds)
        self.assertEqual(result["reference_repeats"], rounds)
        self.assertEqual(Counter(row["role"] for row in rows(self.ledger)),
                         {"baseline": 1, "probe": rounds, "full": rounds, "reference": rounds, "confirm": rounds})
        self.assertEqual(git(self.target, "rev-list", "--count", f"{self.base}..HEAD"), str(rounds))
        self.assertEqual(git(self.target, "remote"), "")
        self.assertEqual(git(self.target, "status", "--porcelain", "--ignored"), "")
        self.assertEqual((self.target / "payload.txt").stat().st_size, self.payload.stat().st_size - rounds)
        self.assertEqual(Path(result["patch"]).read_text().strip(),
                         git(self.target, "diff", "--binary", self.base, result["verified_best"], "--"))
        self.assertFalse(self.journal.exists())

    def test_repeated_interruptions_after_intent_after_head_after_log_and_after_checkpoint(self):
        pending = self.interrupt_before_activation()
        measured = self.ledger.read_bytes()
        journal = self.journal.read_bytes()
        commit = pending["record"]["committed_sha"]
        self.assertNotEqual(commit, self.base)
        self.assertEqual(git(self.target, "rev-parse", f"{commit}^"), self.base)

        # First replay advances HEAD. No step has reached the log yet.
        with patch.object(RunStore, "_record_once", side_effect=KeyboardInterrupt("after activation")):
            with self.assertRaisesRegex(KeyboardInterrupt, "after activation"):
                RSIController(self.run_dir).run(task(), resume=True)
        self.assertEqual(git(self.target, "rev-parse", "HEAD"), commit)
        self.assertFalse(self.log.exists())
        self.assertEqual(read(self.checkpoint)["state"]["current_step"], 0)

        # Second replay writes the receipt, then stops before checkpoint replacement.
        with patch.object(RunStore, "save", side_effect=KeyboardInterrupt("after receipt")):
            with self.assertRaisesRegex(KeyboardInterrupt, "after receipt"):
                RSIController(self.run_dir).run(task(), resume=True)
        self.assertEqual(rows(self.log), [pending["record"]])
        self.assertEqual(read(self.checkpoint)["state"]["current_step"], 0)

        # Third replay replaces the checkpoint, then stops before deleting the journal.
        save = RunStore.save

        def save_and_interrupt(store, *args, **kwargs):
            save(store, *args, **kwargs)
            raise KeyboardInterrupt("after checkpoint")

        with patch.object(RunStore, "save", save_and_interrupt):
            with self.assertRaisesRegex(KeyboardInterrupt, "after checkpoint"):
                RSIController(self.run_dir).run(task(), resume=True)
        self.assertEqual(read(self.checkpoint)["state"]["current_step"], 1)
        self.assertEqual(self.journal.read_bytes(), journal)
        self.assertEqual(self.ledger.read_bytes(), measured)

        result = RSIController(self.run_dir).run(task(), resume=True)
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["verified_best"], commit)
        self.assertEqual(rows(self.log), [pending["record"]])
        self.assertEqual(self.ledger.read_bytes(), measured)
        self.assert_consistent(1, result)

    def test_recovery_rejects_contract_baseline_or_target_drift_before_moving_head(self):
        self.interrupt_before_activation()
        measured = self.ledger.read_bytes()
        journal = self.journal.read_bytes()
        with self.assertRaisesRegex(ValueError, "contract"):
            RSIController(self.run_dir).run(replace(task(), revision="changed"), resume=True)
        baseline = self.run_dir / "baseline.json"
        original = baseline.read_bytes()
        baseline.write_bytes(original + b"\n")
        with self.assertRaisesRegex(RuntimeError, "baseline changed"):
            RSIController(self.run_dir).run(task(), resume=True)
        baseline.write_bytes(original)
        # A divergent receipt must be detected before activating a pending commit.
        divergent = json.dumps({"step": 999}) + "\n"
        self.log.write_text(divergent)
        with self.assertRaisesRegex(RuntimeError, "step log"):
            RSIController(self.run_dir).run(task(), resume=True)
        self.assertEqual(git(self.target, "rev-parse", "HEAD"), self.base)
        self.assertEqual(self.log.read_text(), divergent)
        self.log.unlink()
        stray = self.target / "unrelated"
        stray.write_text("preserve")
        with self.assertRaisesRegex(RuntimeError, "Target changed"):
            RSIController(self.run_dir).run(task(), resume=True)
        self.assertEqual(stray.read_text(), "preserve")
        self.assertEqual(git(self.target, "rev-parse", "HEAD"), self.base)
        self.assertEqual(self.journal.read_bytes(), journal)
        self.assertEqual(self.ledger.read_bytes(), measured)
        self.assertFalse(self.log.exists())
        stray.unlink()
        result = RSIController(self.run_dir).run(task(), resume=True)
        self.assert_consistent(1, result)

    def test_no_promotion_replays_the_receipt_without_publishing_a_patch(self):
        strict = replace(task(), loop=LoopPolicy(1, min_gain=1.0))
        with patch.object(RunStore, "_record_once", side_effect=KeyboardInterrupt("before receipt")):
            with self.assertRaisesRegex(KeyboardInterrupt, "before receipt"):
                RSIController(self.run_dir).run(strict, repo=self.source)
        measured = self.ledger.read_bytes()
        pending = read(self.journal)
        self.assertIsNone(pending["record"]["committed_sha"])
        result = RSIController(self.run_dir).run(strict, resume=True)
        self.assertEqual(rows(self.log), [pending["record"]])
        self.assertEqual(rows(self.log)[0]["decision"]["status"], "below_margin")
        self.assertEqual(self.ledger.read_bytes(), measured)
        self.assertEqual(result["verified_best"], self.base)
        self.assertEqual(git(self.target, "rev-parse", "HEAD"), self.base)
        self.assertFalse(result["improved"])
        self.assertIsNone(result["patch"])
        self.assertFalse((self.run_dir / "best.patch").exists())
        self.assertFalse(self.journal.exists())

    def test_paused_working_version_resumes_without_claiming_an_unmeasured_gain(self):
        stages = ({"id": "words", "required_subgates": ["words"]},
                  {"id": "compact", "required_subgates": ["words", "compact"]})
        staged = replace(task(), loop=LoopPolicy(2), allow_working=True, stages=stages,
                         evaluator=ByteCount(staged=True))
        first = RSIController(self.run_dir).run(staged, repo=self.source, pause_after=1)
        self.assertEqual(first["status"], "paused")
        self.assertNotEqual(first["working_commit"], self.base)
        self.assertIsNone(first["verified_best"])
        self.assertFalse(first["improved"])
        self.assertIsNone(first["patch"])
        self.assertEqual(rows(self.log)[0]["decision"]["status"], "working")
        self.assertNotIn("size", rows(self.log)[0]["eval_metrics"])
        diff = read(self.run_dir / "workflow_history/workflow_diff_001.json")
        self.assertIsNone(diff["relative_score"])
        self.assertIsNone(diff.get("round_speedup"))
        self.assertIsNone(read(self.checkpoint)["evolver"]["best_workflow"])
        second = RSIController(self.run_dir).run(staged, resume=True)
        self.assertEqual(second["status"], "completed")
        self.assertTrue(second["improved"])
        self.assertEqual(second["verified_best"], git(self.target, "rev-parse", "HEAD"))
        self.assertEqual(git(self.target, "rev-parse", "HEAD^"), first["working_commit"])
        self.assertEqual(rows(self.log)[1]["decision"]["status"], "promote")
        self.assertEqual(len(rows(self.ledger)), 5)

    def test_resume_starts_at_next_round_and_reuses_the_original_baseline(self):
        first = RSIController(self.run_dir).run(task(2), repo=self.source, pause_after=1)
        self.assertEqual(first["status"], "paused")
        self.assert_consistent(1, first)
        original = (self.run_dir / "baseline.json").read_bytes()
        measured = self.ledger.read_bytes()
        first_record = rows(self.log)[0]
        second = RSIController(self.run_dir).run(task(2), resume=True)
        self.assertEqual(second["status"], "completed")
        self.assert_consistent(2, second)
        self.assertEqual((self.run_dir / "baseline.json").read_bytes(), original)
        self.assertTrue(self.ledger.read_bytes().startswith(measured))
        self.assertEqual(rows(self.log)[0], first_record)
        self.assertEqual(rows(self.log)[1]["decision"]["parent"], first["verified_best"])
