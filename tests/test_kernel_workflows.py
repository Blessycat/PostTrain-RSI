"""Exercise the generic scheduler without training, network access or a model."""
from copy import deepcopy
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from posttrain_rsi.workflows import yaml_lite
from posttrain_rsi.workflows.builder import Scope, build_workflow
from posttrain_rsi.workflows.evolver import WorkflowEvolver
from posttrain_rsi.workflows.scheduler import Scheduler, SchedulerTelemetry, parse_graph


SCOPES = (Scope(3, "Compute", ("engine.py", "shared.py")),
          Scope(7, "Storage", ("io.py", "shared.py")))


def graph():
    return build_workflow(SCOPES, devices=0, timeout=20, adaptive=True)


def of_type(wf, kind):
    return [n for n in wf["nodes"] if n["type"] == kind]


class GraphTests(unittest.TestCase):
    def test_template_preserves_sparse_indices_and_round_trips_without_yaml(self):
        with patch.object(yaml_lite, "_pyyaml", None):
            wf = graph()
            self.assertEqual(yaml_lite.load_yaml(yaml_lite.dump_yaml(wf)), wf)
        self.assertEqual(of_type(wf, "merge")[0]["depends_on"], ["probe_3", "probe_7"])
        self.assertEqual(of_type(wf, "probe")[1]["depends_on"], ["explore_7"])
        self.assertTrue(all(n.resources.gpus == 0 for n in parse_graph(wf)))
        screened = build_workflow([SCOPES[1]], devices=2, timeout=7)
        self.assertEqual(of_type(screened, "merge")[0]["depends_on"], ["probe_7"])
        self.assertEqual(of_type(screened, "verify")[0]["resources"]["gpus"], 2)

    def test_untrusted_scope_and_resource_declarations(self):
        for scopes in ([], [SCOPES[0], SCOPES[0]], [Scope(1, "X", ("../outside",))],
                       [Scope(-1, "X", ("x",))], [Scope(1, "X", (".git/config",))]):
            with self.subTest(scopes=scopes), self.assertRaises(ValueError):
                build_workflow(scopes, devices=0, timeout=20)
        for count, timeout in ((True, 2), (0, 0), (1.5, 20), (-1, 20)):
            with self.subTest(count=count, timeout=timeout), self.assertRaises(ValueError):
                build_workflow(SCOPES, devices=count, timeout=timeout)

    def test_bad_graph_fails_before_execution_and_after_evolution(self):
        for kind, changes in [
            ("plan", {"depends_on": ["verify_full"]}),
            ("explore", {"branch_id": "incumbent"}),
            ("explore", {"depends_on": []}),
            ("probe", {"branch_id": "branch_7"}),
            ("probe", {"depends_on": ["explore_7"]}),
            ("merge", {"depends_on": ["probe_3"]}),
            ("merge", {"depends_on": ["probe_3", "probe_3", "probe_7"]}),
            ("verify", {"depends_on": ["probe_3"]}),
            ("evolve", {"depends_on": []}),
        ]:
            wf = graph()
            of_type(wf, kind)[0].update(changes)
            with self.subTest(kind=kind, changes=changes):
                with self.assertRaises(ValueError):
                    parse_graph(wf)
                self.assertFalse(WorkflowEvolver._validate_workflow_structure(wf)[0])

    def test_evolution_reopens_only_originally_shared_paths(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            ev = WorkflowEvolver(root / "workflow.yaml", root, root)
            wf = graph()
            t = SchedulerTelemetry(1, 2.0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 2)
            wf2, _ = ev.evolve(step=1, current_workflow=wf, telemetry=t,
                               eval_metrics={"accepted": True, "relative_score": 1.5}, improved=False)
            self.assertNotEqual(wf2["nodes"], wf["nodes"])
            checkpoint = json.loads(json.dumps(ev.state_dict()))
            other = WorkflowEvolver(root / "workflow.yaml", root, root)
            other.load_state_dict(checkpoint)
            t.mvcc_conflict_rate = 0
            restored, diff = other.evolve(step=2, current_workflow=wf2, telemetry=t,
                                         eval_metrics={"accepted": False, "relative_score": 9.0},
                                         improved=False)
            self.assertEqual(restored["nodes"], wf["nodes"])
            self.assertEqual(other.state_dict()["best_yield"], 1.5)
            self.assertIn("remerge_coupled_scopes_on_saturation", [m["rule"] for m in diff["mutations"]])

    def test_probe_reduction_requires_permission_and_respects_full_node(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            ev = WorkflowEvolver(root / "workflow.yaml", root, root)
            wf = build_workflow(SCOPES, devices=2, timeout=20)
            of_type(wf, "probe")[0]["resources"]["affinity"] = "nvlink_pair"
            t = SchedulerTelemetry(1, 2.0, 1.9, 0.95, 0, 0, 0, 0, 2, 0, 0, 2)
            for step, allow in enumerate((False, True), 1):
                wf["evolution_policy"]["allow_probe_downsize"] = allow
                result, _ = ev.evolve(step=step, current_workflow=wf, telemetry=t,
                                      eval_metrics={"accepted": True, "relative_score": 1.1}, improved=True)
                self.assertEqual([n["resources"]["gpus"] for n in of_type(result, "probe")],
                                 [1 if allow else 2, 2])
                self.assertEqual(of_type(result, "verify"), of_type(wf, "verify"))


class IsolatedWorkflowTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.target = self.root / "target"
        self.target.mkdir()
        self.git("init", "-q")
        self.git("config", "user.name", "Fixture")
        self.git("config", "user.email", "fixture@localhost")
        (self.target / "engine.py").write_text("old\n")
        (self.target / "io.py").write_text("old\n")
        self.git("add", ".")
        self.git("commit", "-qm", "initialize isolated fixture")
        self.scheduler = Scheduler(target_repo=self.target, run_dir=self.root, gpu_pool=[])
        self.ws = self.scheduler.mvcc
        for step in (1, 2):
            self.addCleanup(self.ws.cleanup_step_worktrees, step)

    def git(self, *args):
        return subprocess.check_output(["git", *args], cwd=self.target, text=True).strip()

    def candidate(self, branch, score):
        path = self.ws.ensure_branch_worktree(1, branch)
        return dict(branch_id=branch, score=score, worktree_path=str(path),
                    modified_files=self.ws.compute_modified_files(path))

    def test_renamed_nodes_use_real_edits_and_ignore_model_worktree_claims(self):
        wf = graph()
        names = {n["id"]: f"x{index}" for index, n in enumerate(wf["nodes"])}
        for n in wf["nodes"]:
            n.update(id=names[n["id"]], depends_on=[names[d] for d in n["depends_on"]])
        original = deepcopy(wf)

        def execute(node, ns, parents):
            self.assertEqual(ns.gpu_ids, [])
            path = Path(ns.worktree_path)
            if node.type == "explore":
                (path / node.resources.scope_globs[0]).write_text("changed\n")
                return {"modified_files": [], "worktree_path": str(self.target)}
            if node.type == "probe":
                source = parents[node.depends_on[0]]
                self.assertEqual(source["worktree_path"], str(path))
                self.assertEqual(source["modified_files"], [node.resources.scope_globs[0]])
                return {"branch_id": node.branch_id, "score": 1, "probe_outcome": "passed"}
            if node.type == "merge":
                return {"mvcc": self.ws.merge_candidates(1, list(parents.values()))}
            if node.type == "verify":
                self.assertNotEqual(path, self.target)
                for file in ("engine.py", "io.py"):
                    self.assertEqual((path / file).read_text(), "changed\n")
            return {}

        result = self.scheduler.execute(step=1, workflow_dict=wf, executor_fn=execute)
        self.assertEqual(result["telemetry"].mvcc_merged_branches, 2)
        self.assertEqual(result["telemetry"].measured_probes, 2)
        self.assertEqual(result["telemetry"].cpu_to_gpu_bubble_s, 0)
        self.assertFalse([r for r in result["completed_nodes"].values() if r.get("status") == "failed"])
        self.assertEqual(self.git("status", "--porcelain"), "")
        self.assertEqual(wf, original)

    def test_move_and_edit_are_atomic_and_verified_ref_survives_working_progress(self):
        verified = self.ws.get_head_commit()
        upper = self.ws.ensure_branch_worktree(1, "priority")
        (upper / "engine.py").rename(upper / "v2.py")
        (upper / "io.py").write_text("new\n")
        lower = self.ws.ensure_branch_worktree(1, "other")
        (lower / "engine.py").write_text("lower\n")
        (lower / "extra.py").write_text("must not leak\n")
        result = self.ws.merge_candidates(1, [self.candidate("other", 1), self.candidate("priority", 2)])
        self.assertEqual(result["merged_branches"], ["priority"])
        self.assertEqual(result["conflicting_files"], ["engine.py"])
        working = self.ws.promote_worktree_to_target(Path(result["merge_worktree"]), "working only")
        self.ws.require_head(working)
        self.assertNotEqual(working, verified)
        current = self.ws.ensure_branch_worktree(2, "continue")
        self.assertFalse((current / "engine.py").exists())
        self.assertFalse((current / "extra.py").exists())
        self.assertEqual((current / "v2.py").read_text(), "old\n")
        self.assertEqual((current / "io.py").read_text(), "new\n")
        incumbent = self.ws.ensure_branch_worktree(2, "incumbent", base_commit=verified)
        self.assertEqual((incumbent / "engine.py").read_text(), "old\n")
        self.assertFalse((incumbent / "v2.py").exists())
        with self.assertRaisesRegex(RuntimeError, "parent"):
            self.ws.ensure_branch_worktree(2, "incumbent", base_commit=working)
        self.ws.require_head(working)

    def test_stale_or_redirected_worktree_cannot_be_merged(self):
        source = self.ws.ensure_branch_worktree(1, "trial")
        (source / "engine.py").write_text("change\n")
        candidate = self.candidate("trial", 1)
        with self.assertRaisesRegex(ValueError, "Unregistered"):
            self.ws.merge_candidates(1, [dict(candidate, worktree_path=str(self.target))])
        (source / "late.py").write_text("late\n")
        with self.assertRaisesRegex(RuntimeError, "file set"):
            self.ws.merge_candidates(1, [candidate])
        (source / "link.py").symlink_to(self.target / "io.py")
        with self.assertRaisesRegex(ValueError, "Invalid worktree"):
            self.ws.merge_candidates(1, [self.candidate("trial", 1)])
        self.assertEqual(self.git("status", "--porcelain"), "")

    def test_activation_after_restart_is_idempotent_and_cannot_skip_a_parent(self):
        base = self.ws.get_head_commit()
        candidate = self.ws.ensure_branch_worktree(1, "trial")
        (candidate / "engine.py").write_text("trial 1\n")
        first = self.ws.prepare_commit(candidate, "prepared in isolation")
        self.ws.require_head(base)
        self.assertEqual(self.ws.worktree_head(candidate), first)
        self.ws.cleanup_step_worktrees(1)
        refs = ("for-each-ref", "--format=%(objectname)", "refs/posttrain-rsi/prepared")
        self.assertEqual(self.git(*refs), first)
        resumed = Scheduler(target_repo=self.target, run_dir=self.root).mvcc
        resumed.activate_commit(base, first)
        resumed.activate_commit(base, first)
        resumed.require_head(first)
        self.assertEqual(self.git(*refs), "")
        (self.target / "unrecorded").write_text("drift")
        with self.assertRaisesRegex(RuntimeError, "Target changed"):
            resumed.activate_commit(base, first)
        (self.target / "unrecorded").unlink()
        candidate = self.ws.ensure_branch_worktree(2, "trial")
        (candidate / "engine.py").write_text("trial 2\n")
        second = self.ws.prepare_commit(candidate, "second child")
        with self.assertRaisesRegex(RuntimeError, "direct child"):
            resumed.activate_commit(base, second)
        with self.assertRaisesRegex(ValueError, "full commit"):
            resumed.activate_commit(first, "HEAD")
        resumed.require_head(first)
        resumed.activate_commit(first, second)
        resumed.require_head(second)

    def test_failed_planner_blocks_descendants(self):
        calls = []

        def fail(node, namespace, upstream):
            calls.append(node.type)
            raise RuntimeError("planner unavailable")

        scheduler = Scheduler(target_repo=self.target, run_dir=self.root, gpu_pool=[0])
        result = scheduler.execute(step=1, workflow_dict=build_workflow(SCOPES, devices=1, timeout=5),
                                   executor_fn=fail)
        self.assertEqual(calls, ["plan"])
        self.assertTrue(all(not row["gpu_ids"] for row in result["gantt"]))
        self.assertFalse(list((self.root / "worktrees").iterdir()))
        self.assertTrue(all(n["status"] == "failed" for n in result["completed_nodes"].values()))
