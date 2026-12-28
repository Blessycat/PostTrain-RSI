"""A winning number alone is never enough to move the verified target."""
import unittest

from verl_rsi.core import judge


def measurement(name="full-initial", score=1.2, **other):
    return dict(accepted=True, smoke_ok=True, parity_ok=True, rung="full", returncode=0,
                primary_score=score, details=dict(trial_id=name, parent="abc", failed=[], files={"cfg": "v1"})) | other


class Judge(unittest.TestCase):
    def decision(self, result, pairs=(), count=0):
        return judge.decide(result, best=measurement("baseline-init", 1), parent="abc",
                            pairs=pairs, required=count, min_gain=.02)

    def test_full_check_needs_intact_evidence(self):
        for result in (measurement(rung="probe"), measurement(returncode=1), measurement(accepted=False),
                       measurement(parity_ok=False), measurement(smoke_ok=False), measurement(score=float("inf")),
                       measurement(score=float("nan")), measurement(score=True), measurement(details={})):
            with self.subTest(result=result):
                decision, winner = self.decision(result)
                self.assertNotEqual(decision["status"], "promote")
                self.assertIsNone(winner)

    def test_incomplete_comparison_is_rejected_without_promoting_or_crashing(self):
        ref = measurement("reference-a", 1)
        ok = dict(reference=ref, confirm=measurement("confirm-a"), order=["reference", "confirm"], failed=[])
        for pair in ({}, dict(order=["confirm", "reference"], reference=ref),
                     dict(ok, confirm=None), dict(ok, order=None), dict(ok, order=["confirm", {}]),
                     dict(ok, reference=measurement("reference-a", details=None)),
                     dict(ok, confirm=measurement("confirm-", 1.1))):
            with self.subTest(pair=pair):
                verdict, winner = self.decision(measurement(), [pair], 1)
                self.assertEqual(verdict["status"], "pair_rejected")
                self.assertIsNone(winner)
        for full in (measurement(details=None), measurement(returncode=False), measurement(name="full-")):
            with self.subTest(full=full):
                self.assertEqual(self.decision(full)[0]["status"], "rejected")

    def test_bad_threshold_does_not_relax_verification(self):
        for required, threshold in [(True, 0), (0, -.5), (0, float("nan")), (-1, .02)]:
            with self.subTest(required=required, threshold=threshold), self.assertRaises(ValueError):
                judge.decide(measurement(), best=measurement("baseline-init", 1), parent="abc",
                             pairs=[], required=required, min_gain=threshold)

    def test_obsolete_parent_never_advances(self):
        result = measurement()
        result["details"]["parent"] = "old"
        verdict, winner = self.decision(result)
        self.assertEqual(verdict["status"], "stale_parent")
        self.assertIsNone(winner)

    def test_disallow_reused_measurement_or_changed_files(self):
        ref = measurement("reference-a", 1)
        changed = measurement("confirm-c")
        changed["details"]["files"]["cfg"] = "v2"
        for trial in (changed, measurement("full-initial"), measurement("confirm-b", rung="probe")):
            pair = dict(reference=ref, confirm=trial, order=["reference", "confirm"], failed=[])
            verdict, winner = self.decision(measurement(), [pair], 1)
            self.assertNotEqual(verdict["status"], "promote")
            self.assertIsNone(winner)

    def test_require_independent_pairs_and_the_requested_margin(self):
        pair = dict(reference=measurement("reference-a", 1), confirm=measurement("confirm-a", 1.1),
                    order=["reference", "confirm"], failed=[])
        verdict, winner = self.decision(measurement(), [pair], 2)
        self.assertEqual(verdict["status"], "needs_pair")
        self.assertIsNone(winner)
        verdict, winner = self.decision(measurement(), [pair, pair], 2)
        self.assertNotEqual(verdict["status"], "promote")
        self.assertIsNone(winner)
        pair["confirm"] = measurement("confirm-margin", 1.02)
        verdict, winner = self.decision(measurement(), [pair], 1)
        self.assertEqual(verdict["status"], "not_reproduced")
        self.assertIsNone(winner)
