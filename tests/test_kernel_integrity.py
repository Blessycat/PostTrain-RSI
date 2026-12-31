"""Integrity regressions on private byte-count fixtures. No training backend is used."""
from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest

from examples.staged_task import SETTINGS, git, task as staged_task
from posttrain_rsi import Evaluator, LoopPolicy, MetricSet, RSIController, Scope, TaskBuilder
from posttrain_rsi.kernel.judge import Judge


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def steps(run):
    return [json.loads(line) for line in (run / "steps.jsonl").read_text().splitlines()]


class Edit:
    def __init__(self, change):
        self.change = change

    def propose(self, context):
        return {"plan_response": self.change}

    def explore(self, context, plan_response):
        path = context.worktree / SETTINGS
        raw = path.read_bytes()
        if plan_response == "toggle" and context.step == 2:
            path.write_bytes(raw[:-1])
        else:
            path.write_bytes(raw.rstrip() if plan_response == "strip" else raw + b" ")

    def allowed(self, node, changed):
        return changed == [SETTINGS]


class Size(Evaluator):
    def __init__(self, *, trim=False, metric=MetricSet):
        super().__init__(metric("size", "min", "bytes"))
        self.trim = trim

    def contract(self):
        return {"trim": self.trim}

    def count(self, raw):
        return len(raw.rstrip() if self.trim else raw)

    def evaluate(self, run, repo, *, probe=False, namespace=None, phase=None, required_subgates=()):
        role = "baseline" if namespace is None else "probe" if probe else phase or "full"
        folder = Path(tempfile.mkdtemp(prefix=f"{role}-", dir=run / "trials"))
        return dict(
            accepted=True, rung="probe" if probe else "full", returncode=0,
            size=self.count((repo / SETTINGS).read_bytes()),
            details=dict(trial_id=folder.name, parent=git(repo, "rev-parse", "HEAD"),
                         failed=[], files=self.fingerprints(repo, [SETTINGS])),
        )


class ChecklistSize(Size):
    def __init__(self, passed, **extra):
        super().__init__()
        self.passed, self.extra = passed, extra

    def evaluate(self, run, repo, *, namespace=None, required_subgates=(), **options):
        row = super().evaluate(run, repo, namespace=namespace, **options)
        if namespace is None:
            row.update(passed_subgates=self.passed, **self.extra)
        else:
            row["passed_subgates"] = list(required_subgates)
        return row


class CompactView(Size):
    def count(self, raw):
        return len(json.dumps(json.loads(raw), separators=(",", ":")).encode())


class OtherMetric(MetricSet):
    """Same public metadata, a different implementation."""


class NoisyTimer(Size):
    """Synthetic jitter makes a reversion appear faster without changing its bytes."""

    def __init__(self):
        super().__init__()
        self.metrics = MetricSet("elapsed", "min", "ms")

    def evaluate(self, run, repo, *, phase=None, namespace=None, **options):
        result = super().evaluate(run, repo, phase=phase, namespace=namespace, **options)
        original = (repo / SETTINGS).read_bytes().endswith(b"\n")
        if original:
            result["elapsed"] = 10 if namespace is None or phase == "reference" else 8
        else:
            result["elapsed"] = 9
        return result


class CachedConfirmation(Size):
    """Simulate a backend returning a previously rejected confirmation for the same files."""

    def evaluate(self, run, repo, *, phase=None, **options):
        cache = run / "cached-confirmation.json"
        if phase == "confirm" and cache.exists():
            return read(cache)
        row = super().evaluate(run, repo, phase=phase, **options)
        if phase == "confirm":
            cache.write_text(json.dumps(row), encoding="utf-8")
        return row

    def check_pair(self, run, reference, candidate):
        return [] if (run / "steps.jsonl").exists() else ["quality"]


def task(evaluator, *, change="append", loop=None):
    edit = Edit(change)
    return TaskBuilder((Scope(0, "Whitespace", (SETTINGS,)),)).build(
        label="storage", goal="minimize bytes", planner=edit, explorer=edit,
        evaluator=evaluator, loop=loop or LoopPolicy(2))


class Integrity(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name).resolve()
        self.source, self.run_dir = root / "source", root / "run"
        self.source.mkdir()
        git(self.source, "init", "-q")
        self.original = b'{"ensure_ascii": true, "indented": true}\n'
        (self.source / SETTINGS).write_bytes(self.original)
        git(self.source, "add", SETTINGS)
        git(self.source, "-c", "user.name=Test", "-c", "user.email=test@localhost", "commit", "-qm", "seed")
        self.base = git(self.source, "rev-parse", "HEAD")
        self.checkpoint = self.run_dir / "checkpoint.json"

    def tearDown(self):
        self.assertEqual(git(self.source, "rev-parse", "HEAD"), self.base)
        self.assertEqual((self.source / SETTINGS).read_bytes(), self.original)
        self.assertEqual(git(self.source, "status", "--porcelain"), "")

    def test_baseline_gate_names_must_be_distinct_declared_checks(self):
        cases = [
            (["codec"], {"codec": False}, {}),
            (["x"], "x", {}),
            (["codec"], ["codec", "codec"], {}),
            (["codec"], ["codec", "unregistered"], {}),
            (["codec"], [False], {}),
            (["codec"], ["codec"], {"final_accepted": 1}),
            ([], ["unregistered"], {}),
        ]
        for index, (required, passed, extra) in enumerate(cases):
            with self.subTest(required=required, passed=passed, extra=extra):
                run = self.run_dir / str(index)
                stage = dict(id="final", required_subgates=required)
                campaign = replace(task(ChecklistSize(passed, **extra)), stages=(stage,))
                with self.assertRaisesRegex(ValueError, "subgate"):
                    RSIController(run).run(campaign, repo=self.source)
                self.assertFalse((run / "checkpoint.json").exists())
                self.assertFalse((run / "summary.json").exists())
                self.assertFalse((run / "steps.jsonl").exists())
                baseline, = list((run / "trials").iterdir())
                self.assertTrue(baseline.name.startswith("baseline-"))

    def test_partial_baseline_is_a_reference_without_becoming_the_verified_best(self):
        stage = dict(id="final", required_subgates=["codec", "lossless"])
        campaign = replace(task(ChecklistSize(["codec"]), loop=LoopPolicy(1)), stages=(stage,))
        summary = RSIController(self.run_dir).run(campaign, repo=self.source)
        self.assertEqual(read(self.run_dir / "baseline.json")["passed_subgates"], ["codec"])
        self.assertEqual(steps(self.run_dir)[0]["decision"]["status"], "below_margin")
        self.assertIsNone(summary["verified_best"])
        self.assertIsNone(summary["best_trial_id"])
        self.assertIsNone(summary["relative_score"])
        self.assertIsNone(RSIController(self.run_dir).run(campaign, resume=True)["verified_best"])

    def test_resume_cannot_publish_an_unverified_working_head(self):
        paused = RSIController(self.run_dir).run(staged_task(), repo=self.source, pause_after=1)
        self.assertIsNone(paused["verified_best"])
        self.assertEqual(steps(self.run_dir)[0]["decision"]["status"], "working")
        cp = read(self.checkpoint)
        cp["state"]["verified_best_commit"] = cp["state"]["working_commit"]
        self.checkpoint.write_text(json.dumps(cp), encoding="utf-8")
        with self.assertRaisesRegex(RuntimeError, "checkpoint"):
            RSIController(self.run_dir).run(staged_task(), resume=True, max_steps=1)
        self.assertFalse((self.run_dir / "best.patch").exists())
        self.assertIsNone(read(self.run_dir / "summary.json")["verified_best"])

    def test_local_search_unit_conversion_cannot_modify_the_incumbent(self):
        def search(state):
            state["best_metrics"]["size"] *= 8  # bytes to bits in the strategy's copy
            return None

        campaign = task(Size(), loop=LoopPolicy(1, search=search))
        summary = RSIController(self.run_dir).run(campaign, repo=self.source)
        self.assertFalse(summary["improved"])
        self.assertEqual(read(self.checkpoint)["state"]["best_metrics"]["size"], len(self.original))
        self.assertEqual(steps(self.run_dir)[0]["decision"]["status"], "below_margin")

    def test_score_must_beat_the_original_reference_even_with_a_weaker_incumbent(self):
        def row(trial, size):
            return dict(accepted=True, size=size, rung="full", returncode=0,
                        details=dict(trial_id=trial, parent=self.base, files={}, failed=[]))

        judge = Judge(MetricSet("size", "min", "bytes"))
        config = dict(parent=self.base, baseline=row("baseline-1", 41), best=row("full-old", 328), min_gain=0)
        pair = dict(reference=row("reference-1", 48), confirm=row("confirm-1", 42),
                    order=["reference", "confirm"], failed=[])
        for value, pairs in [(42, []), (38, [pair])]:
            with self.subTest(value=value):
                decision, winner = judge.review(row("full-new", value), required=len(pairs), pairs=pairs, **config)
                self.assertNotEqual(decision["status"], "promote")
                self.assertIsNone(winner)

    def test_live_search_cannot_reverse_the_frozen_optimization_direction(self):
        evaluator = Size()

        def search(state):
            evaluator.metrics = MetricSet("size", "max", "bytes")
            return None

        campaign = task(evaluator, loop=LoopPolicy(1, search=search))
        with self.assertRaisesRegex(ValueError, "contract"):
            RSIController(self.run_dir).run(campaign, repo=self.source)
        self.assertEqual(read(self.checkpoint)["state"]["verified_best_commit"], self.base)
        self.assertFalse((self.run_dir / "steps.jsonl").exists())
        self.assertFalse((self.run_dir / "best.patch").exists())
        resumed = RSIController(self.run_dir).run(task(Size(), loop=LoopPolicy(1)), resume=True)
        self.assertFalse(resumed["improved"])
        self.assertEqual(resumed["relative_score"], 1.0)

    def test_live_evaluation_policy_drift_cannot_publish_a_winner(self):
        class ChangingSize(Size):
            def evaluate(self, *args, **kwargs):
                row = super().evaluate(*args, **kwargs)
                if row["details"]["trial_id"].startswith("full-"):
                    self.trim = True
                return row

        campaign = task(ChangingSize(), change="strip", loop=LoopPolicy(1))
        with self.assertRaisesRegex(ValueError, "contract"):
            RSIController(self.run_dir).run(campaign, repo=self.source)
        self.assertEqual(git(self.run_dir / "target", "rev-parse", "HEAD"), self.base)
        self.assertFalse((self.run_dir / "steps.jsonl").exists())
        self.assertFalse((self.run_dir / "best.patch").exists())

    def test_live_contract_must_still_hold_at_export(self):
        for when in ("stop", "summary"):
            with self.subTest(when=when):
                run = self.run_dir / when
                evaluator = Size()

                def stop(state):
                    if state["current_step"] and when == "stop":
                        evaluator.metrics = MetricSet("size", "max", "bytes")
                        return True
                    return False

                def summary(baseline, best, target):
                    if when == "summary":
                        evaluator.metrics = MetricSet("size", "max", "bytes")
                    return {}

                campaign = task(evaluator, change="strip", loop=LoopPolicy(1, stop_when=stop))
                with self.assertRaisesRegex(ValueError, "contract"):
                    RSIController(run).run(replace(campaign, summary=summary), repo=self.source)
                self.assertFalse((run / "summary.json").exists())
                self.assertFalse((run / "best.patch").exists())

    def test_contract_freezes_evaluator_metric_and_policy_before_resuming(self):
        RSIController(self.run_dir).run(task(Size()), repo=self.source, pause_after=1)
        trials = set((self.run_dir / "trials").iterdir())
        for evaluator in (CompactView(), Size(trim=True), Size(metric=OtherMetric)):
            with self.subTest(evaluator=evaluator), self.assertRaisesRegex(ValueError, "contract"):
                RSIController(self.run_dir).run(task(evaluator), resume=True)
            self.assertEqual(trials, set((self.run_dir / "trials").iterdir()))
            self.assertEqual(len(steps(self.run_dir)), 1)

    def check_replay(self, resume, *, historical=False):
        def campaign():
            return task(CachedConfirmation(), change="strip", loop=LoopPolicy(2, confirm_pairs=1))

        if resume:
            RSIController(self.run_dir).run(campaign(), repo=self.source, pause_after=1)
            if historical:
                # Older campaigns only persisted the trial references in steps.jsonl.
                ledger = self.run_dir / ".trial-ids.jsonl"
                ledger.rename(self.run_dir / "saved-trial-ids.jsonl")
        with self.assertRaisesRegex(RuntimeError, "reused trial"):
            RSIController(self.run_dir).run(campaign(), resume=resume, repo=None if resume else self.source)
        first, = steps(self.run_dir)
        self.assertEqual(first["decision"]["status"], "pair_quality")
        trial = read(self.run_dir / "cached-confirmation.json")["details"]["trial_id"]
        self.assertEqual(first["decision"]["pairs"][0]["confirm"], trial)
        self.assertEqual(read(self.checkpoint)["state"]["verified_best_commit"], self.base)
        self.assertFalse((self.run_dir / "best.patch").exists())

    def test_rejected_confirmation_cannot_be_reused_in_a_later_round(self):
        self.check_replay(False)

    def test_rejected_confirmation_cannot_be_reused_after_restart(self):
        self.check_replay(True)

    def test_step_history_blocks_replayed_trials_without_a_separate_ledger(self):
        self.check_replay(True, historical=True)

    def test_reverting_to_the_baseline_tree_cannot_earn_a_second_promotion(self):
        campaign = task(NoisyTimer(), change="toggle", loop=LoopPolicy(2, confirm_pairs=1))
        summary = RSIController(self.run_dir).run(campaign, repo=self.source)
        first, last = steps(self.run_dir)
        self.assertEqual(first["decision"]["status"], "promote")
        self.assertEqual(last["decision"]["status"], "unchanged")
        self.assertEqual(summary["best_trial_id"], first["decision"]["selected_trial"])
        self.assertAlmostEqual(summary["relative_score"], 10 / 9)
        self.assertEqual(summary["verified_best"], first["verified_best"])
        self.assertEqual(summary["working_commit"], first["working_commit"])
        self.assertEqual(summary["reference_repeats"], 1)
        self.assertEqual(len(list((self.run_dir / "trials").glob("confirm-*"))), 1)
        self.assertGreater(Path(summary["patch"]).stat().st_size, 0)
