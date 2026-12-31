"""Run the two-stage example in a fresh interpreter without any training packages."""
from collections import Counter
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from examples import staged_task


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


class StagedTask(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve() / "example"
        self.run = self.root / "run"

    def test_unscored_pause_then_independent_checked_reduction(self):
        isolated = """
import runpy, sys
class NoTraining:
    @staticmethod
    def find_spec(name, path=None, target=None):
        if name.startswith(("verl_rsi", "posttrain_rsi.tasks", "posttrain_rsi.adapters")):
            raise ImportError(f"unexpected training dependency: {name}")
sys.meta_path.insert(0, NoTraining)
runpy.run_module("examples.staged_task", run_name="__main__")
"""
        output = subprocess.check_output([sys.executable, "-B", "-c", isolated, "--out", str(self.root)],
                                         cwd=Path(__file__).resolve().parents[1], text=True, timeout=60)
        summary = json.loads(output)
        self.assertEqual(summary["decisions"], ["working", "promote"])
        self.assertEqual(summary["confirmation_pairs"], 1)
        self.assertGreater(summary["bytes_saved"], 0)
        first, last = [json.loads(line) for line in (self.run / "steps.jsonl").read_text().splitlines()]
        self.assertNotIn("output_bytes", first["eval_metrics"])
        self.assertFalse(first["eval_metrics"]["final_accepted"])
        self.assertEqual(first["eval_metrics"]["passed_subgates"], ["decode"])
        self.assertFalse(first["improved"])
        self.assertIsNone(first["verified_best"])
        self.assertEqual(last["decision"]["parent"], first["working_commit"])
        self.assertEqual(last["verified_best"], last["working_commit"])
        self.assertEqual(last["decision"]["reference_parent"], first["decision"]["parent"])
        self.assertEqual(last["selected_metrics"], {"output_bytes": summary["verified"]})

        trials = {}
        for path in (self.run / "trials").iterdir():
            result = read(path / "result.json")
            self.assertEqual(result["details"]["trial_id"], path.name)
            payload = path / "output.json"
            self.assertEqual(read(payload), staged_task.DOCUMENT)
            if "output_bytes" in result:
                self.assertEqual(result["output_bytes"], payload.stat().st_size)
            trials[path.name] = result
        self.assertEqual(Counter(name.split("-")[0] for name in trials),
                         {"baseline": 1, "probe": 2, "full": 2, "reference": 1, "confirm": 1})
        pair, = last["decision"]["pairs"]
        self.assertEqual(trials[pair["reference"]]["output_bytes"], summary["baseline"])
        self.assertEqual(trials[pair["confirm"]]["output_bytes"], summary["verified"])
        self.assertAlmostEqual(pair["ratio"], summary["baseline"] / summary["verified"])
        for role in ("reference", "confirm"):
            self.assertTrue(trials[pair[role]]["final_accepted"])
        source, target = self.root / "source", self.run / "target"
        self.assertEqual(read(source / staged_task.SETTINGS), {"ensure_ascii": True, "indented": True})
        self.assertEqual(read(target / staged_task.SETTINGS), {"ensure_ascii": False, "indented": False})
        self.assertEqual(staged_task.git(source, "status", "--porcelain"), "")
        self.assertEqual(staged_task.git(target, "remote"), "")
        staged_task.git(source, "apply", "--check", str(self.run / "best.patch"))

    def test_fewer_bytes_cannot_hide_missing_fields(self):
        original = staged_task.encode

        def lossy(repo):
            return original(repo) if read(repo / staged_task.SETTINGS)["indented"] else b"{}"

        self.root.mkdir()
        with (patch.object(staged_task, "encode", lossy),
              self.assertRaisesRegex(RuntimeError, "did not pass verification")):
            staged_task.run_example(self.root)
        summary = read(self.run / "summary.json")
        self.assertIsNone(summary["verified_best"])
        self.assertFalse(summary["improved"])
        self.assertFalse((self.run / "best.patch").exists())
        self.assertFalse(list((self.run / "trials").glob("confirm-*")))
        trials = [read(path) for path in (self.run / "trials").glob("probe-*/result.json")]
        self.assertTrue(any(row["details"]["failed"] == ["lossless"] for row in trials))
