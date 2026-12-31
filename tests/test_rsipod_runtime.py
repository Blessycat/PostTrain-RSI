# SPDX-License-Identifier: Apache-2.0
"""Deterministic failure-path contracts plus a real, optional two-rank CPU check."""
from __future__ import annotations

import unittest
from unittest.mock import Mock

from posttrain_rsi.runtimes.rsipod import PodRecoveryRequired, PodRejected, PodRuntime


PATCH = {"files": {"toy.ops": "def scale(x):\n    return x * 2\n"}}


class Lab:
    """Strict five-verb stand-in for errors that should not be induced on hardware."""

    def __init__(self):
        self.calls = []
        self.fingerprint = "original"
        self.txns = []
        self.proof = {"proven": True, "witness": {"rank0": {"fn": 2}, "rank1": {"fn": 1}}}

    def status(self):
        return {"ok": True, "state": "edited" if self.txns else "base", "txns": list(self.txns),
                "fingerprint": "edited" if self.txns else self.fingerprint, "poison": []}

    def reset(self, kind="state"):
        self.calls.append(("reset", kind))
        return {"ok": True, "reset": ["cache"]}

    def install(self, patch):
        self.calls.append(("install", patch))
        self.txns.append("t1")
        return {"ok": True, "outcome": "committed", "id": "t1"}

    def check(self, workload=None):
        self.calls.append(("check", workload))
        result = dict(ok=True, seconds=0.5, cost_s=9.5, output=[1, 2], proven=None, witness={})
        if self.txns:
            result.update(self.proof)
        return result

    def uninstall(self, id=None):
        self.calls.append(("uninstall", id))
        self.txns.remove(id)
        return {"ok": True, "state": "base", "undone": [id]}


class PodRuntimeTests(unittest.TestCase):
    def setUp(self):
        self.lab = Lab()
        self.runtime = PodRuntime(self.lab, participants=("rank0", "rank1"))
        self.check = dict(workload={"inputs": [1, 2]}, validate=lambda c: c["output"] == [1, 2],
                          measure=lambda c: {"count_per_s": len(c["output"]) / c["seconds"]})

    def test_same_observation_for_output_and_timing_and_exact_transaction_undo(self):
        base = self.runtime.execute(**self.check)
        self.assertIsNone(base.install)
        self.assertIsNone(base.rollback)
        self.lab.calls.clear()
        trial = self.runtime.execute(PATCH, **self.check)
        self.assertEqual(self.lab.calls, [
            ("reset", "state"), ("install", PATCH), ("check", self.check["workload"]),
            ("uninstall", "t1"), ("reset", "state"),
        ])
        self.assertEqual(trial.metrics, {"count_per_s": 4.0})
        self.assertEqual(trial.base_fingerprint, base.base_fingerprint)
        self.assertEqual(trial.install["id"], trial.rollback["undone"][0])

    def test_zero_missing_or_wrong_witness_never_scores(self):
        measure = self.check["measure"] = Mock()
        for proof in ({"proven": False}, {"witness": {}}, {"witness": {"rank0": {"fn": 1}}},
                      {"witness": {"rank0": {"fn": 0}, "rank1": {"fn": 1}}},
                      {"witness": {"rank0": {"fn": True}, "rank1": {"fn": 1}}},
                      {"proven_by_txn": {"some-other-transaction": True}}):
            self.lab.proof = Lab().proof | proof
            with self.subTest(proof=proof), self.assertRaisesRegex(PodRejected, "witness"):
                self.runtime.execute(PATCH, **self.check)
            self.assertEqual(self.lab.txns, [])
        measure.assert_not_called()

    def test_undo_even_when_quality_fails_or_task_callback_raises(self):
        self.check["measure"] = Mock()
        with self.assertRaisesRegex(PodRejected, "output"):
            self.runtime.execute(PATCH, **(self.check | {"validate": lambda _: False}))
        self.check["measure"].assert_not_called()
        self.check["measure"].side_effect = RuntimeError("task error")
        with self.assertRaisesRegex(RuntimeError, "task error"):
            self.runtime.execute(PATCH, **self.check)
        self.assertEqual(self.lab.txns, [])
        self.assertEqual(self.lab.calls.count(("uninstall", "t1")), 2)

    def test_install_refused_is_recoverable_without_blind_uninstall(self):
        self.lab.install = Mock(return_value={"ok": False, "outcome": "refused", "id": "not-installed"})
        with self.assertRaisesRegex(PodRejected, "refused"):
            self.runtime.execute(PATCH, **self.check)
        self.assertFalse(any(name in ("check", "uninstall") for name, _ in self.lab.calls))
        self.runtime.execute(**self.check)

    def test_uncertain_state_or_failed_rollback_quarantines_the_lab(self):
        for method, reply in (("install", {"ok": False, "outcome": "in-doubt"}),
                              ("install", {"ok": True, "outcome": "committed", "id": None}),
                              ("uninstall", {"ok": True, "state": "base", "undone": ["another"]}),
                              ("uninstall", {"ok": False, "state": "poisoned"}),
                              ("reset", {"ok": False})):
            lab = Lab()
            runtime = PodRuntime(lab)
            setattr(lab, method, Mock(return_value=reply))
            with self.subTest(method=method, reply=reply):
                with self.assertRaises(PodRecoveryRequired):
                    runtime.execute(PATCH, **self.check)
                with self.assertRaisesRegex(PodRecoveryRequired, "quarantined"):
                    runtime.execute(**self.check)

    def test_foreign_edits_and_identity_drift_are_never_accepted(self):
        self.lab.txns.append("unrelated")
        with self.assertRaises(PodRecoveryRequired):
            self.runtime.execute(PATCH, **self.check)
        self.assertEqual(self.lab.calls, [])
        self.lab.txns.clear()
        wrapper = PodRuntime(self.lab)
        self.check["measure"] = lambda _: setattr(self.lab, "fingerprint", "changed") or {"count": 1}
        with self.assertRaisesRegex(PodRecoveryRequired, "identity"):
            wrapper.execute(PATCH, **self.check)
        self.assertEqual(self.lab.txns, [])

    def test_malformed_patch_rejected_before_touching_lab_and_metrics_must_be_finite(self):
        for patch in ({}, {"files": {}}, {"files": {"../x": "s"}}, PATCH | {"diff": "unapproved"}):
            with self.assertRaises(ValueError):
                self.runtime.execute(patch, **self.check)
        self.assertFalse(self.lab.calls)
        for v in (float("nan"), float("inf"), True, "10"):
            with self.assertRaises(ValueError):
                self.runtime.execute(PATCH, **(self.check | {"measure": lambda _: {"rate": v}}))
            self.assertEqual(self.lab.txns, [])


class UpstreamToyTests(unittest.TestCase):
    def test_actual_rsipod_cpu_lab(self):
        try:
            from kernel.toy_lab import ToyLab
        except ModuleNotFoundError as exc:
            if exc.name in ("kernel", "kernel.toy_lab"):
                self.skipTest("optional RSIPod CPU lab is not installed")
            raise

        lab = ToyLab()
        self.addCleanup(lab.close)
        runtime = PodRuntime(lab, participants=lab.ranks)
        golden = {rank: [13, 15, 17] for rank in lab.ranks}
        options = dict(workload={"inputs": [1, 2, 3]}, validate=lambda c: c["output"] == golden,
                       measure=lambda c: {"outputs": sum(map(len, c["output"].values()))})
        baseline = runtime.execute(**options)
        patches = lab.patches()
        same = runtime.execute(patches["noop"], **options)
        self.assertEqual(same.metrics, {"outputs": 6})
        self.assertEqual(set(same.check["witness"]), set(lab.ranks))
        self.assertEqual(same.install["id"], same.rollback["undone"][0])

        # The visible edit executes on both ranks but must fail numerical validation.
        with self.assertRaisesRegex(PodRejected, "output") as altered:
            runtime.execute(patches["visible"], **options)
        self.assertIs(altered.exception.receipt["proven"], True)
        with self.assertRaisesRegex(PodRejected, "witness"):
            runtime.execute(patches["unreached"], **options)
        with self.assertRaisesRegex(PodRejected, "install"):
            runtime.execute(patches["refused"]["syntax"], **options)
        self.assertEqual(lab.status()["state"], "base")
        self.assertEqual(lab.status()["fingerprint"], baseline.base_fingerprint)
        self.assertEqual(runtime.execute(**options).check["output"], golden)

        # Upstream can undo a partial apply, but a crashed worker poisons the
        # session. Only the lab owner may respawn and establish a fresh base.
        self.assertTrue(lab.inject("fail_apply", after=1)["ok"])
        with self.assertRaises(PodRejected) as partial:
            runtime.execute(patches["multi"], **options)
        self.assertEqual(partial.exception.receipt["outcome"], "rolled_back")
        self.assertEqual(runtime.execute(**options).check["output"], golden)
        self.assertTrue(lab.inject("crash")["ok"])
        with self.assertRaises(PodRecoveryRequired):
            runtime.execute(patches["noop"], **options)
        self.assertEqual(lab.status()["state"], "poisoned")
        with self.assertRaisesRegex(PodRecoveryRequired, "quarantined"):
            runtime.execute(**options)
