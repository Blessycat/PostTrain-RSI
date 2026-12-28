"""The planner chooses experiments. It does not decide whether a result is admissible."""
import json
import unittest
from unittest.mock import patch

from verl_rsi.adapters import Branch, scopes


class Scope(unittest.TestCase):
    def test_search_requires_declared_integer_switches(self):
        for knobs, keys in (({"x": ("XY", 0, 0, 2)}, ("x",)),
                            ({"x": ("XY", 0.0, 0, 1)}, ("x",)),
                            ({"x": ("XY", 0, 0, 1)}, ("y",)),
                            ({"x": ("XY", 0, 0, 1)}, ("x", "x"))):
            with self.subTest(knobs=knobs, keys=keys), patch("verl_rsi.adapters.binding") as binding:
                binding.return_value.branches.return_value = (Branch("x.json", "x", knobs, switches=keys),)
                with self.assertRaisesRegex(ValueError, "switch"):
                    scopes({})


class VeRLPriority(unittest.TestCase):
    def order(self, phases, trace=None, graph=0, initial=0):
        from verl_rsi.adapters import resolve
        switches = dict(fast_poll=0, sglang_npu_graph=initial, sglang_resident=0)
        cfg = dict(switch_search=dict(initial=switches))
        if trace is not None:
            cfg["profile_base"] = dict(trace=trace, knobs={"VRSI_NPU_GRAPH": graph})
        return resolve("verl").switch_prior(cfg, dict(details=dict(phase_seconds=phases)))

    def test_use_baseline_phases_without_summing_overlapping_timers(self):
        prior = self.order(dict(gen=6, switch_to_rollout=4, switch_to_trainer=4))
        self.assertEqual(prior["order"], ["fast_poll", "sglang_npu_graph", "sglang_resident"])
        self.assertEqual(self.order(dict(gen=2, switch_to_rollout=5))["order"][0], "sglang_resident")
        self.assertEqual(self.order({})["evidence"], {})

    def test_independent_trace_can_only_break_a_tie_with_positive_evidence(self):
        diagnostic = dict(launch_calls=1200, replay_calls=0)
        gen = dict(gen=2)
        self.assertEqual(self.order(gen, diagnostic)["order"][0], "sglang_npu_graph")
        self.assertEqual(self.order(dict(gen=2, switch_to_trainer=5), diagnostic)["order"][0],
                         "sglang_resident")
        for partial, graph, initial in (({}, 0, 0), (dict(launch_calls=20), 0, 0),
                                        (dict(coverage=.1), 0, 0), (diagnostic, 1, 0), (diagnostic, 0, 1),
                                        (dict(launch_calls=20, replay_calls=3), 0, 0)):
            self.assertEqual(self.order(gen, partial, graph, initial)["order"][0], "fast_poll")


class Switches(unittest.TestCase):
    def search(self, initial=None, history=None):
        from verl_rsi.core.search import SwitchSearch
        return SwitchSearch(initial or dict(a=0, b=0, c=0), history if history is not None else [])

    def singles(self, scores):
        history = []
        for score in scores:
            # Rehydrate each round, including the exact ordering evidence.
            search = self.search(history=history)
            proposal = search.propose()
            self.assertEqual(proposal["parents"], [])
            self.assertEqual(sum(proposal["settings"].values()), 1)
            search.observe(proposal, "rejected" if score is None else "below_margin", score)
            history = json.loads(json.dumps(history, allow_nan=False))
        return history

    def test_prior_only_orders_the_single_switch_rounds(self):
        from verl_rsi.core.search import SwitchSearch
        initial = dict(a=0, b=0, c=0)
        with self.assertRaises(ValueError):
            SwitchSearch(initial, [], priority=["unknown"])
        search = SwitchSearch(initial, [], priority=["c", "b", "a"])
        for key, score in zip("cba", (.2, .8, .9)):
            plan = search.propose()
            self.assertEqual(plan["settings"][key], 1)
            search.observe(plan, "below_margin", score)
        self.assertEqual(search.propose()["parents"], [2, 3])

    def test_ranking_changes_with_the_observations(self):
        for scores, expected, parents in (([.8, .6, .7], "ac", [1, 3]), ([.1, .9, .8], "bc", [2, 3])):
            history = self.singles(scores)
            plan = self.search(history=history).propose()
            self.assertEqual([k for k, v in plan["settings"].items() if v], list(expected))
            self.assertEqual(plan["parents"], parents)

    def test_rejected_point_has_no_score_and_does_not_exclude_combinations(self):
        history = self.singles([.95, None, .6])
        self.assertNotIn("score", history[1])
        search = self.search(history=history)
        self.assertEqual(search.propose()["parents"], [1, 3])
        for _ in range(4):
            search.observe(search.propose(), "rejected", None)
        self.assertIsNone(search.propose())
        self.assertEqual(len({tuple(x["settings"].items()) for x in history}), 7)

    def test_initial_settings_define_distance_even_after_promotion(self):
        search = self.search({"b": 1, "a": 0})
        for point in ({"a": 1, "b": 1}, {"a": 0, "b": 0}, {"a": 1, "b": 0}):
            plan = search.propose()
            self.assertEqual(plan["settings"], point)
            search.observe(plan, "promote", 1.2)
        self.assertIsNone(search.propose())

    def test_ineligible_or_wrong_point_cannot_seed_the_ranking(self):
        search = self.search()
        plan = search.propose()
        for outcome, score in (("pair_quality", 2), ("promote", None), ("promote", float("nan"))):
            with self.assertRaises(ValueError):
                search.observe(plan, outcome, score)
        search.observe(plan, "promote", 1.2)
        with self.assertRaises(ValueError):
            search.observe(plan, "promote", 1.2)
