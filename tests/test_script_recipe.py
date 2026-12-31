"""Integration contract for an unrelated project with no installed adapter or model."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import zipfile
from unittest.mock import patch

from posttrain_rsi.cli import dispatch, parser


GATE = """\
from pathlib import Path
import json, os, sys
assert Path(sys.argv[1]).resolve() == Path.cwd()
assert sys.argv[2] == os.environ['REDRSI_RUNG']
assert 'OPENAI_API_KEY' not in os.environ
text = Path('settings.txt').read_text().strip()
print('GATE_METRIC ' + json.dumps(dict(accepted=True, size=len(text),
                                      items=len(text.replace(' ', '')))))
"""


class Campaign(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.repo = self.root / "unregistered"
        self.repo.mkdir()
        self.gate = self.root / "quality gate.py"
        self.gate.write_text(GATE)
        self.recipe = self.root / "example.yaml"
        self.before = "a  b   c"
        (self.repo / "settings.txt").write_text(self.before)
        self.git("init", "-q")
        self.git("add", "settings.txt")
        self.git("-c", "user.name=Fixture", "-c", "user.email=test@example.org",
                 "-c", "commit.gpgsign=false", "commit", "-qm", "fixture")
        self.job = dict(repo="./unregistered", out="runs", goal="Preserve content, remove spaces",
                        eval={"gate": self.gate.name, "constraints": {"items": {"max_abs_delta": 0}}},
                        metric={"name": "size", "direction": "min", "unit": "bytes"},
                        scopes={"layout": ["settings.txt"]}, confirm_pairs=1, rounds=2,
                        candidates=[[{"path": "settings.txt", "content": s}] for s in ("a b c", "abc")])

    def git(self, *args):
        return subprocess.check_output(["git", *args], cwd=self.repo, text=True).strip()

    def cli(self, *args):
        return dispatch(parser().parse_args([str(arg) for arg in args]))

    def up(self, *options):
        self.recipe.write_text(json.dumps(self.job))
        return self.cli("up", self.recipe, *options)

    def test_resume_frozen_baseline_remeasurement_and_export(self):
        with patch.dict(os.environ, OPENAI_API_KEY="do-not-include"):
            state = self.up("--baseline-only")
        run = Path(state["run"])
        self.assertEqual(state["status"], "paused")
        self.assertEqual(state["baseline_value"], len(self.before))
        self.assertFalse(state["improved"])
        baseline = (run / "baseline.json").read_bytes()
        self.assertTrue((run / "report.html").is_file())
        self.gate.unlink()
        self.recipe.unlink()
        result = self.cli("resume", run)
        self.assertEqual(result["best_value"], 3)
        self.assertAlmostEqual(result["relative_score"], len(self.before) / 3)
        self.assertEqual(result["reference_repeats"], 2)
        self.assertEqual(baseline, (run / "baseline.json").read_bytes())
        self.assertEqual(len(list((run / "trials").glob("baseline-*"))), 1)
        self.assertIn("+abc", (run / "best.patch").read_text())
        self.assertEqual(self.git("status", "--porcelain"), "")
        self.assertEqual((self.repo / "settings.txt").read_text(), self.before)
        self.assertEqual(self.cli("status", run)["best_value"], 3)
        out = self.root / "offline.html"
        self.cli("export", run, "--out", out)
        self.assertIn("size", out.read_text())
        self.assertNotIn(str(self.root), out.read_text())
        self.assertNotIn("do-not-include", (run / "recipe.json").read_text())

    def test_command_and_quality_veto(self):
        script = self.repo / "score.py"
        script.write_text(GATE.replace("assert Path(sys.argv[1]).resolve() == Path.cwd()", "")
                              .replace("assert sys.argv[2] == os.environ['REDRSI_RUNG']", "")
                              .replace("'GATE_METRIC ' + ", "").replace("accepted=True, ", ""))
        self.git("add", "score.py")
        self.git("-c", "user.name=Fixture", "-c", "user.email=test@example.org",
                 "-c", "commit.gpgsign=false", "commit", "-qm", "add training command")
        self.job["eval"].pop("gate")
        self.job["eval"]["cmd"] = [sys.executable, "score.py"]
        self.job.update(rounds=1, candidates=[[{"path": "settings.txt", "content": "ab"}]])
        result = self.up()
        run = Path(result["run"])
        self.assertFalse(result["improved"])
        self.assertFalse((run / "best.patch").exists())
        self.assertEqual(result["best_value"], len(self.before))
        row = json.loads((run / "steps.jsonl").read_text())
        self.assertIn("items", row["probes"]["probe_0"]["details"]["failed"])

    def test_dry_run_without_files_or_processes(self):
        self.gate.write_text("raise AssertionError('no process')")
        result = self.up("--check-only")
        self.assertEqual(result["mode"], "gate")
        self.assertFalse((self.root / "runs").exists())

    def test_gate_has_precedence_and_yaml_is_portable(self):
        self.recipe.write_text("""repo: ./unregistered
goal: Make the output compact
metric: {name: size, direction: min, unit: bytes}
eval:
  cmd: this-command-must-never-run
  gate: quality gate.py
scopes:
  layout: [settings.txt]
candidates:
  - [{path: settings.txt, content: abc}]
""")
        result = self.cli("up", self.recipe)
        self.assertEqual(result["best_value"], 3)
        self.assertTrue(result["improved"])

    def test_changed_staged_gate_stops_resume(self):
        run = Path(self.up("--baseline-only")["run"])
        (run / "gates" / "gate.py").chmod(0o600)
        (run / "gates" / "gate.py").write_text("raise AssertionError()")
        with self.assertRaisesRegex((ValueError, RuntimeError), "gate|Gate"):
            self.cli("resume", run)
        self.assertFalse((run / "best.patch").exists())

    def test_nonzero_and_ambiguous_measurements_fail_closed(self):
        for tail in ("raise SystemExit(2)", "print('GATE_METRIC {}')"):
            with self.subTest(tail=tail):
                self.gate.write_text(GATE + "\n" + tail)
                with self.assertRaisesRegex(RuntimeError, "baseline failed"):
                    self.up()

    def test_out_of_scope_candidate_rejected_before_execution(self):
        self.job["candidates"][0][0]["path"] = "unsafe.py"
        with self.assertRaisesRegex(ValueError, "scope"):
            self.up()
        self.assertFalse((self.root / "runs").exists())

    def test_agent_gate_draft_then_explicit_opt_in_two_branches(self):
        (self.repo / "other.txt").write_text(self.before)
        self.git("add", "other.txt")
        self.git("-c", "user.name=Fixture", "-c", "user.email=test@example.org",
                 "-c", "commit.gpgsign=false", "commit", "-qm", "add another branch")
        script = GATE.replace("size=len(text)", "size=len(text)+len(Path('other.txt').read_text())")
        self.job.pop("candidates")
        self.job["eval"].pop("gate")
        self.job["scopes"]["second"] = ["other.txt"]
        self.job["rounds"] = 1
        actions = []

        def agent(config, prompt, cwd, writable, timeout):
            if "Design a Python 3 measurement gate" in prompt and "[TASK]\nDesign" in prompt:
                self.assertFalse(writable)
                actions.append("author")
                return json.dumps({"python": script}), {}
            if writable:
                name = "settings.txt" if "Explorer `explore_0`" in prompt else "other.txt"
                (Path(cwd) / name).write_text("abc")
                actions.append(name)
                return "Removed spaces", {}
            return "Compact both texts", {}

        with patch.dict(os.environ, CODEX_BIN=sys.executable), patch("posttrain_rsi.agents.client._cli", agent):
            draft = self.up()
            self.assertEqual(draft["status"], "gate_draft")
            self.assertFalse((Path(draft["run"]) / "trials").exists())
            self.assertEqual(actions, ["author"])
            actions.clear()
            result = self.up("--allow-generated-gate")
        self.assertCountEqual(actions, ["author", "settings.txt", "other.txt"])
        self.assertEqual(result["best_value"], 6)
        self.assertEqual(result["reference_repeats"], 1)
        run = Path(result["run"])
        self.assertEqual((run / "gates/gate.py").read_text(), script)
        self.assertEqual(len(json.loads((run / "steps.jsonl").read_text())["probes"]), 2)
        self.assertEqual((run / "best.patch").read_text().count("diff --git"), 2)

    def test_shell_gate_and_command_line_only(self):
        sh = self.root / "gate with spaces.sh"
        sh.write_text("test \"$PWD\" = \"$1\" && test \"$2\" = full || exit 3\n"
                      "echo GATE_METRIC accepted=true size=$(wc -c < settings.txt | tr -d ' ')\n")
        args = ["up", "--repo", self.repo, "--out", self.root / "output", "--metric", "size",
                "--direction", "min", "--gate", sh, "--baseline-only"]
        result = self.cli(*args)
        self.assertEqual(result["baseline_value"], len(self.before))
        output = self.root / "portable.zip"
        self.cli("export", result["run"], "--out", output)
        with zipfile.ZipFile(output) as archive:
            self.assertEqual(set(archive.namelist()), {"report.html", "status.json"})

    def test_pair_can_reject_a_better_first_measurement(self):
        self.gate.write_text(GATE.replace("accepted=True", "accepted=os.environ['RSI_PHASE'] != 'confirm'"))
        self.job.update(candidates=self.job["candidates"][:1], rounds=1)
        result = self.up()
        row = json.loads((Path(result["run"]) / "steps.jsonl").read_text())
        self.assertFalse(result["improved"])
        self.assertTrue(row["decision"]["pairs"])
        self.assertEqual(result["best_value"], len(self.before))

    def test_frozen_rules_survive_modification_of_recipe_and_protect_checkpoint(self):
        self.job["pause_after"] = 1
        run = Path(self.up()["run"])
        self.assertEqual(self.cli("status", run)["best_value"], 5)
        cp = run / "recipe.json"
        config = json.loads(cp.read_bytes())
        config["constraints"]["items"]["max_abs_delta"] = 100
        cp.write_text(json.dumps(config))
        with self.assertRaisesRegex(ValueError, "checkpoint"):
            self.cli("resume", run)
        self.assertEqual(len((run / "steps.jsonl").read_text().splitlines()), 1)

    def test_gate_cannot_fake_parent_or_replace_quality_evidence(self):
        self.gate.write_text(GATE.replace(
            "accepted=True", "accepted=True, details={'trial_id': 'fake', 'parent': 'fake'}, speedup=500"))
        result = self.up("--baseline-only")
        baseline = json.loads((Path(result["run"]) / "baseline.json").read_bytes())
        self.assertEqual(baseline["details"]["parent"], self.git("rev-parse", "HEAD"))
        self.assertTrue(baseline["details"]["trial_id"].startswith("baseline-"))
        self.assertNotIn("speedup", baseline)

    def test_different_priorities_no_agent_needed_for_cmd_and_baseline(self):
        self.job.pop("candidates")
        self.job["eval"] = {"cmd": [sys.executable, "-c",
                            "print('size=11 items=3')"], "constraints": {"items": {"min": 3}}}
        with patch.dict(os.environ, CODEX_BIN="missing-for-a-reason"):
            self.assertEqual(self.up("--baseline-only")["baseline_value"], 11)

    def test_reject_bad_scopes_duplicate_fields_and_invalid_metrics(self):
        for data in ("repo: x\nrepo: y", '{"repo":"x","repo":"y"}',
                     "repo: ./unregistered\ngoal: g\neval: {gate: one, gate: two}"):
            self.recipe.write_text(data)
            with self.assertRaisesRegex(ValueError, "uplicate"):
                self.cli("up", self.recipe, "--check-only")
        for field, value in (("metric", "accepted"), ("hardware", {"gpus": [1, 1]}),
                             ("scopes", {"x": ["../input.txt"]}), ("timeout", False),
                             ("min_gain", float("nan")), ("metric", {"direction": "unknown"})):
            with self.subTest(field=field), patch.dict(self.job, {field: value}), self.assertRaises(ValueError):
                self.up("--check-only")

    def test_autogate_rejects_invalid_missing_or_false_metrics(self):
        for line in ('{"size":0,"accepted":true}', '{"size":1,"accepted":false}',
                     '{"size":true,"accepted":true}', '{"size":1,"size":2,"accepted":true}',
                     '{"size":NaN,"accepted":true}', '{"size":1}', '{"size":3,"accepted":true,"parity_ok":false}'):
            self.job["eval"] = {"cmd": [sys.executable, "-c", f"print({line!r})"]}
            with self.subTest(line=line), self.assertRaisesRegex(RuntimeError, "baseline failed"):
                self.up("--baseline-only")

    def test_training_command_preserves_warmup_quality_and_uses_weighted_rate(self):
        # A structural test fixture. No model, device or claimed training speedup.
        trainer = self.repo / "train.py"
        trainer.write_text("""from pathlib import Path
import json
variant = Path("settings.txt").read_text().strip()
for i, (tokens, elapsed) in enumerate([(10, 10), (30, 1), (90, 2)], 1):
    loss = 2 if variant == 'bad' and i == 1 else 1
    print(f"=> step {i}: {dict(loss=loss)}")
    if variant == 'good' and i > 1:
        elapsed /= 2
    print(f"=> perf {i}: " + json.dumps(dict(tokens=tokens, elapsed=elapsed)))
""")
        self.git("add", "train.py")
        self.git("-c", "user.name=Fixture", "-c", "user.email=test@example.org",
                 "-c", "commit.gpgsign=false", "commit", "-qm", "add log fixture")
        self.job.update(metric="tokens_per_s", candidates=[[{"path": "settings.txt", "content": v}]
                                                           for v in ("bad", "good")])
        self.job["eval"] = {"cmd": [sys.executable, "train.py"],
                            "window": dict(steps=3, warmup=1, numerator="tokens", denominator="elapsed"),
                            "constraints": {"loss": {"max_abs_delta": 0.1}, "tokens": {"max_rel_delta": 0}}}
        result = self.up()
        run = Path(result["run"])
        self.assertEqual((result["baseline_value"], result["best_value"]), (40, 80))
        rows = [json.loads(s) for s in (run / "steps.jsonl").read_text().splitlines()]
        self.assertEqual(rows[0]["probes"]["probe_0"]["details"]["failed"], ["loss"])
        self.assertEqual(rows[1]["decision"]["status"], "promote")
        self.assertEqual(result["reference_repeats"], 1)

    def test_generic_command_does_not_load_verl(self):
        cmd = "import sys; from posttrain_rsi.cli import parser; parser(); assert 'verl_rsi' not in sys.modules"
        subprocess.run([sys.executable, "-B", "-c", cmd], check=True)

    def test_scoped_source_cannot_rewrite_its_gate(self):
        inside = self.repo / "decide.py"
        inside.write_text(GATE)
        self.job["eval"]["gate"] = "unregistered/decide.py"
        self.job["scopes"] = {"all": ["**/*.py"]}
        self.job.update(rounds=1, candidates=[[{"path": "decide.py", "content": "pass"}]])
        with self.assertRaisesRegex(ValueError, "authorized scope"):
            self.up("--check-only")

    def test_no_agent_prompt_or_code_in_zip(self):
        result = self.up("--baseline-only")
        output = self.root / "review.zip"
        self.cli("export", result["run"], "--out", output)
        with zipfile.ZipFile(output) as archive:
            for entry in archive.namelist():
                data = archive.read(entry)
                for secret in (self.job["goal"], "settings.txt", "quality gate", str(self.root)):
                    self.assertNotIn(secret.encode(), data)


class Window(unittest.TestCase):
    def setUp(self):
        self.cfg = {"measurement": {"window": {"steps": 2, "warmup": 1}},
                    "constraints": {"loss": {"max_drop": 1}}, "metric": {"name": "rate"}}
        self.first = 'GATE_CURVE {"step":1,"loss":0.8,"rate":10}\n'
        self.last = 'GATE_CURVE {"step":2,"loss":0.7,"rate":12}\n'

    def test_explicit_curve(self):
        from posttrain_rsi.evaluation.window import summarize
        result = summarize(self.first + self.last, self.cfg)
        self.assertEqual(result["observations"]["rate"], 12)
        self.assertEqual(len(result["curve"]), 2)

    def test_partial_ambiguous_or_invalid_windows_are_never_scored(self):
        from posttrain_rsi.evaluation.window import summarize
        for data in ("", self.first * 2, self.last.replace("12", "true"),
                     self.last.replace("12", "NaN"), self.last.replace("12", "0"),
                     self.last.replace("12", '12, "rate": 99'), self.last.replace("2,", "3,"),
                     self.last.replace('"loss"', '"other"'), self.last + "GATE_METRIC {}",
                     self.last + '=> perf 2: {"rate":12}'):
            with self.subTest(data=data), self.assertRaises(ValueError):
                summarize(self.first + data, self.cfg)
