"""Search integration uses the normal Ascend launch path with a synthetic CPU trainer only."""
import json
import os
from pathlib import Path
import subprocess
import sys
import unittest

import test_ascend
import test_campaign
from verl_rsi.gate import ROOT, git


class SearchCampaign(unittest.TestCase):
    add_version = test_ascend.Ascend.add_version

    def setUp(self):
        test_campaign.Campaign.setUp(self)
        self.add_version()
        trainer = self.repo / "verl/trainer/main_ppo.py"
        trainer.write_text(trainer.read_text().replace("time = 10 - 2 * rollout - actor", """
bits = ''.join(os.environ.get('VRSI_NPU_' + k, '0') for k in ('GRAPH', 'RESIDENT', 'FAST_POLL'))
# The all-on setting is not optimal. This response surface lives only in this test.
time = {'000':10, '100':9, '010':8, '001':11, '110':6, '101':9, '011':12, '111':7}[bits]
"""))
        git(self.repo, "-c", "user.name=test", "-c", "user.email=test@localhost", "commit", "-qam", "fixture")
        self.jobs = self.root / "jobs"
        self.args = ["run", "--agent", "search", "--npus", "0,1", "--steps", "3",
                     "--verl", str(self.repo), "--out", str(self.jobs), "--direct-full-at", "0.8"]

    def cli(self, *args, error=False):
        data = str(self.root / "data.parquet")
        env = dict(PATH=os.environ["PATH"], HOME=str(self.root), TMPDIR=str(self.root),
                   ASCEND_VISIBLE_DEVICES="4,5", TEST_BACKEND="sglang", TEST_CASE="good",
                   MODEL_PATH=str(self.root), TRAIN_FILE=data, VAL_FILE=data,
                   CODEX_BIN="must-not-run-an-agent", HV_RSI_MEMORY_SKILL_CMD="must-not-run-retrieval")
        proc = subprocess.run([sys.executable, "-B", "-m", "verl_rsi", *map(str, args)],
                              env=env, cwd=ROOT, capture_output=True, text=True, timeout=90)
        self.assertEqual(proc.returncode, 2 if error else 0, proc.stderr + proc.stdout)
        return proc.stderr if error else json.loads(proc.stdout)

    def test_observed_rank_restarts_without_replaying_and_checks_fresh_incumbent(self):
        paused = self.cli(*self.args, "--npu-resident", "--npu-graph", "--npu-fast-poll",
                          "--rounds", "10", "--pause-after", "3", "--confirm-pairs", "1")
        self.assertEqual(paused["status"], "paused")
        run = Path(paused["run"])
        before = (run / "baseline.json").read_bytes()
        result = self.cli("resume", run)
        self.assertEqual(result["status"], "completed")
        self.assertEqual((run / "baseline.json").read_bytes(), before)
        self.assertEqual(result["stop_reason"], "search_exhausted")
        steps = [json.loads(line) for line in (run / "steps.jsonl").read_text().splitlines()]
        self.assertEqual(len(steps), 7)
        triples = [tuple(s["search"]["settings"][k] for k in
                         ("sglang_npu_graph", "sglang_resident", "fast_poll")) for s in steps]
        self.assertEqual(set(triples[:3]), {(0,0,1), (0,1,0), (1,0,0)})
        self.assertEqual(triples[3], (1,1,0))  # two strongest compatible singles before the other pairs
        self.assertEqual(len(set(triples)), 7)
        self.assertNotIn((0,0,0), triples)
        self.assertEqual(result["best_settings"]["VRSI_NPU_FAST_POLL"], "0")
        self.assertAlmostEqual(result["speedup"], 10 / 6)
        self.assertEqual(result["verified_best"], steps[3]["committed_sha"])
        self.assertEqual(steps[3]["decision"]["parent"], steps[2]["committed_sha"])
        self.assertAlmostEqual(steps[3]["decision"]["min_pair_ratio"], 8 / 6)
        self.assertEqual(self.cli("status", run)["agent_calls"], 0)
        self.assertFalse((run / "session_history.jsonl").exists())
        self.assertEqual(git(self.repo, "status", "--porcelain"), "")

    def test_trace_can_change_the_first_proposal_but_cannot_become_a_score(self):
        profile = self.root / "profile.json"
        profile.write_text(json.dumps(dict(source="torch_npu", steps=[], knobs={"VRSI_NPU_GRAPH": 0},
            trace=dict(kernel_span_ms=11, kernel_union_ms=2, device_kernels=14, requested_forwards=4,
                       launch_calls=10, replay_calls=0))))
        result = self.cli(*self.args, "--npu-fast-poll", "--npu-graph", "--profile-base", profile)
        run = Path(result["run"])
        row = json.loads((run / "steps.jsonl").read_text())
        self.assertEqual(row["search"]["settings"], {"fast_poll": 0, "sglang_npu_graph": 1})
        plan = json.loads((run / "plan_001.json").read_text())
        self.assertEqual(plan["search_prior"]["tie_break"], "eager_dispatch")
        self.assertAlmostEqual(result["speedup"], 10 / 9)
        self.assertEqual(len(list((run / "trials").iterdir())), 2)

    def test_only_owner_enabled_switches_and_no_model(self):
        result = self.cli(*self.args, "--npu-fast-poll", "--rounds", "5")
        self.assertFalse(result["improved"])
        self.assertEqual(result["measured_candidates"], 1)
        root = Path(result["run"])
        step = json.loads((root / "steps.jsonl").read_text())
        self.assertEqual(step["search"]["settings"], {"fast_poll": 1})
        self.assertEqual(step["search"]["outcome"], "below_margin")

    def test_an_exhausted_space_does_not_pause_for_nonexistent_work(self):
        result = self.cli(*self.args, "--npu-graph", "--rounds", "3", "--pause-after", "1")
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result.get("stop_reason"), "search_exhausted")
        self.assertEqual(self.cli("status", result["run"])["current_step"], 1)

    def paired_fixture(self, *, drift=False):
        # Scale down *both* CPU fixtures' synthetic per-step times so the cost estimate is defined.
        src = self.repo / "verl/trainer/main_ppo.py"
        code = src.read_text().replace("if case == 'slow':", "time *= 0.00001\nif case == 'slow':")
        code += r"""
from verl_rsi.seed_plugin import record
kind = Path(os.environ['VERL_RSI_OUTPUT_DIR']).name.split('-')[0]
assert os.environ['VRSI_PAIRED_SAMPLING'] == '1'
assert ('actor_rollout_ref.rollout.enforce_eager=false' in sys.argv) == (bits[0] == '1')
assert ('trainer.v1.sampler.poll_interval=0.2' in sys.argv) == (bits[2] == '1')
for s in range(1, int(os.environ['TOTAL_STEPS']) + 1):
    offset = 10000 if kind == 'confirm' and DRIFT else 0
    record('sent', (f'{s} {offset + s*100 + i}\n' for i in range(32)))
    record('bound', (f'{offset + s*100 + i}\n' for i in range(32)))
record('used', ['1\n'])
""".replace("DRIFT", str(drift))
        src.write_text(code)
        git(self.repo, "-c", "user.name=test", "-c", "user.email=test@localhost", "commit", "-qam", "paired")
        return self.args[:self.args.index("--steps")] + [
            "--repo", str(self.repo), "--out", str(self.jobs), "--steps", "6", "--warmup", "2",
            "--probe-steps", "4", "--confirm-pairs", "2", "--min-gain", "0.02", "--paired-sampling"]

    def test_direct_saves_only_redundant_launches_on_the_same_fixture(self):
        args = self.paired_fixture() + ["--npu-graph", "--npu-fast-poll", "--rounds", "3"]
        staged = self.cli(*args)
        direct = self.cli(*args, "--direct-full-at", ".85")
        roots = [Path(r["run"]) for r in (staged, direct)]
        for key in ("base", "best_settings", "best_tps", "improved", "speedup", "reference_repeats"):
            self.assertEqual(staged[key], direct[key])
        for file in ("baseline.json", "best.patch"):
            self.assertEqual((roots[0] / file).read_bytes(), (roots[1] / file).read_bytes())

        def measurements(run):
            rows = [json.loads(line) for line in (run / "steps.jsonl").read_text().splitlines()]
            windows = []
            for trial in (run / "trials").iterdir():
                if trial.name.startswith("probe-"):
                    continue
                stats = json.loads((trial / "result.json").read_text())["stats"]
                knobs = json.loads((trial / "settings.json").read_text())["knobs"]
                self.assertEqual(len(stats["sampling_digests"]), 6)
                windows.append((trial.name.split("-")[0], json.dumps([knobs, stats], sort_keys=True)))
            return [row["search"] for row in rows], sorted(windows)

        self.assertEqual(measurements(roots[0]), measurements(roots[1]))
        self.assertEqual([len(list((run / "trials").iterdir())) for run in roots], [11, 8])
        self.assertEqual([len(list((run / "trials").glob("probe-*"))) for run in roots], [3, 0])

    def test_drift_on_confirmation_alone_prevents_promotion(self):
        result = self.cli(*self.paired_fixture(drift=True), "--npu-graph", "--direct-full-at", ".85")
        run = Path(result["run"])
        self.assertFalse(result["improved"])
        self.assertFalse((run / "best.patch").exists())
        row = json.loads((run / "steps.jsonl").read_text())
        self.assertTrue(row["eval_metrics"]["accepted"])
        self.assertEqual(row["decision"]["status"], "pair_rejected")
        self.assertNotIn("score", row["search"])

    def test_reject_empty_space_and_model_before_launch(self):
        for extra in ([], ["--npu-graph", "--model", "unused"]):
            with self.subTest(extra=extra):
                error = self.cli(*self.args, *extra, error=True)
                self.assertIn("search", error)
                self.assertNotIn("invalid choice", error)
                self.assertFalse(self.jobs.exists())
