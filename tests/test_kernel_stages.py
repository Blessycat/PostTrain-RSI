"""Stage suggestions, private sessions and a complete CLI round on CPU fixtures."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import unittest

import test_campaign
from verl_rsi import recipe
from posttrain_rsi.agents.planner import prior_outcomes
from posttrain_rsi.agents.stage_planner import StagePlanner
from posttrain_rsi.kernel.session import TaskSession
from posttrain_rsi.kernel.stage import StageManager


def stage(name, *checks):
    return dict(id=name, required_subgates=list(checks))


class Stages(unittest.TestCase):
    def setUp(self):
        self.required = ("load", "match", "measure")
        self.plan = [stage("read", "load"), stage("compare", *self.required[:2]),
                     stage("finish", *self.required)]
        self.manager = StageManager(self.plan, final_subgates=self.required)

    def test_progress_is_program_controlled(self):
        advance = {"decision": "advance", "score": 999, "passed": True}
        refused = self.manager.apply(advance, passed=False)
        self.assertEqual(refused["applied"], "stay")
        self.assertEqual(self.manager.rounds, 1)
        advanced = self.manager.apply(advance, passed=True)
        self.assertEqual(advanced["next_stage"], "compare")
        self.assertEqual(self.manager.rounds, 0)
        restored = StageManager(final_subgates=self.required, **self.manager.snapshot())
        self.assertEqual(restored.active["id"], "compare")
        self.assertEqual(restored.apply(advance, passed=True)["next_stage"], "finish")
        self.assertEqual(restored.apply(advance, passed=True)["applied"], "stay")

    def test_invalid_or_weaker_plan_cannot_replace_a_contract(self):
        finish = self.plan[-1]
        for proposal in ([stage("first", "match"), finish], [self.plan[0]],
                         [stage("first", "invented"), finish], [finish, finish],
                         [stage("first", "load", "load"), finish], [stage({}, "load"), finish],
                         [self.plan[1], self.plan[0], finish], [], None):
            with self.subTest(proposal=proposal), self.assertRaises(ValueError):
                self.manager.replace_plan(proposal)
        self.assertEqual(self.manager.active["id"], "read")
        self.manager.apply({"decision": "advance"}, passed=True)
        rejected = self.manager.apply({"decision": "replan", "new_stages": self.plan}, passed=False)
        self.assertEqual(rejected["applied"], "stay")
        self.assertIn("weaker", rejected["refused"])
        approved = self.manager.apply({"decision": "replan", "new_stages": self.plan[1:]}, passed=True)
        self.assertEqual(approved["applied"], "replan")
        self.assertEqual(len(self.manager.stages), 2)

    def test_gate_rewrite_is_feedback_only(self):
        record = self.manager.apply(dict(decision="evolve_gate", gate_feedback="drop match",
                                         new_stages=[self.plan[0]]), passed=True)
        self.assertIn("frozen", record["refused"])
        self.assertEqual(record["gate_feedback"], "drop match")
        self.assertEqual(self.manager.final_subgates, self.required)
        self.assertEqual(self.manager.apply(None, passed=True)["applied"], "stay")

    def test_malformed_model_text_abstains_and_never_requests_writes(self):
        calls = []

        def complete(prompt, **kwargs):
            calls.append(kwargs)
            return SimpleNamespace(content="I changed it. {not JSON}")

        planner = StagePlanner(SimpleNamespace(complete=complete))
        self.assertIsNone(planner.initialize(goal="test", baseline={}, stages=self.plan, cwd=Path(".")))
        self.assertEqual(planner.evolve(plan={}, evidence={}, cwd=Path(".")), {})
        self.assertEqual([r["agent_id"] for r in calls], ["stage_architect", "stage_evolver"])
        self.assertTrue(all(not r["write_access"] and not r["include_history"] for r in calls))

    def test_bounded_concurrent_session_and_visible_evidence(self):
        session = TaskSession(limit=5)

        def publish(i):
            session.publish("explorer", str(i), step=1, kind="proposal")

        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(publish, range(32)))
        self.assertEqual(len(session.read()), 5)
        session.publish("judge", "prior", step=1, kind="verdict")
        session.publish("judge", "future", step=3, kind="verdict")
        saved = session.read()
        restored = TaskSession(saved)
        saved[-2]["text"] = "overwritten"
        self.assertEqual(prior_outcomes(SimpleNamespace(step=2, session=restored)), ["prior"])
        self.assertEqual(TaskSession().read(), [])


STAGE_AGENT = """
if 'Select the stages' in task or 'Review this round' in task:
    assert 'read-only' in sys.argv
    reply = ({'stages': [{'id':'discover','objective':'probe the fixture'},
                         {'id':'refine','objective':'verify the fixture'}]}
             if 'Select the stages' in task else {'decision':'advance', 'passed':True})
    print(json.dumps({'type':'agent_message', 'text':json.dumps(reply)}))
    sys.exit(0)
if 'You are Explorer ' in task:
    assert 'probe the fixture' in task
"""


class AgentStages(unittest.TestCase):
    setUp = test_campaign.Campaign.setUp
    campaign = test_campaign.Campaign.campaign
    command = test_campaign.Campaign.command

    def test_recipe_resolves_named_indexes_and_omits_them_for_baseline(self):
        config = self.root / "job.yaml"
        config.write_text('repo: source\ngpus: "0"\nagent_stages: true\n'
                          'skill_index: skill.json\nknowledge_index: knowledge.json\n')
        flags = recipe.arguments(config)
        self.assertIn("--agent-stages", flags)
        for kind in ("skill", "knowledge"):
            self.assertIn(f"--{kind}-index={self.root.resolve()}/{kind}.json", flags)
        baseline = recipe.arguments(config, baseline_only=True)
        self.assertFalse(any("-index=" in item or item == "--agent-stages" for item in baseline))

    def test_read_only_indexes_are_used_and_pinned_across_resume(self):
        files = {}
        args = []
        for kind in ("skill", "knowledge"):
            path = self.root / f"{kind}.json"
            raw = json.dumps({"records": [dict(id="same", title="fixture-retrieval",
                             summary="fixture-retrieval", tags=["fixture"])]}).encode()
            path.write_bytes(raw)
            files[kind] = (path, raw)
            args.extend([f"--{kind}-index", str(path)])
        check_prompt = """if 'Plan round ' in task:
    assert '[skill:same]' in task and '[knowledge:same]' in task
"""
        stub = test_campaign.AGENT.replace("backend = os.environ", check_prompt + "backend = os.environ")
        (self.root / "test-agent").write_text(stub, encoding="utf-8")
        run = self.campaign("good", "run", "--goal", "fixture-retrieval", "--rounds", "2",
                            "--pause-after", "1", *args)
        plan = json.loads((run / "plan_001.json").read_text())
        pinned = json.loads((run / "adapter.json").read_text())["indexes"]
        for kind, (path, raw) in files.items():
            self.assertIn(f"{kind}:same", plan["hits"])
            self.assertEqual(pinned[kind]["sha256"], hashlib.sha256(raw).hexdigest())
            self.assertEqual(path.read_bytes(), raw)
        path, raw = files["skill"]
        path.write_bytes(raw + b" ")
        before = set((run / "trials").iterdir())
        self.assertIn("index changed", self.command("resume", run, expected=2))
        self.assertEqual(before, set((run / "trials").iterdir()))
        path.write_bytes(raw)
        self.assertEqual(self.command("resume", run)["status"], "completed")
        self.assertTrue(all(path.read_bytes() == data for path, data in files.values()))

    def test_cli_suggestion_advances_only_after_real_fixture_gate(self):
        stub = test_campaign.AGENT.replace("backend = os.environ", STAGE_AGENT + "backend = os.environ")
        (self.root / "test-agent").write_text(stub, encoding="utf-8")
        for case, expected in (("good", "refine"), ("bad", "discover")):
            with self.subTest(case=case):
                run = self.campaign(case, "run", "--agent-stages")
                cp = json.loads((run / "checkpoint.json").read_text())
                step = json.loads((run / "steps.jsonl").read_text())
                self.assertTrue(cp["contract"]["agent_stages"])
                self.assertEqual(cp["state"]["active_stage"], expected)
                self.assertEqual(step["stage"]["requested"], "advance")
                self.assertEqual(step["stage"]["next_stage"], expected)
                self.assertEqual((run / "best.patch").exists(), case == "good")
                self.assertEqual(len(list((run / "trials").glob("baseline-*"))), 1)
                self.assertEqual(cp["session"][-1]["kind"], "verdict")
