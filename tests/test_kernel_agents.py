# SPDX-License-Identifier: Apache-2.0
"""Offline planner/explorer contract tests. No service, CLI login or accelerator."""
from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

from posttrain_rsi.agents import AgentClient, CodexConfig, Explorer, Planner
from posttrain_rsi.agents.explorer import MAX_FILE_BYTES, MAX_FILES
from posttrain_rsi.kernel.session import TaskSession
from posttrain_rsi.tasks.rl_planning import RLExplorer, RLPlanner, validate_agent
from verl_rsi.agents import CodexClient


def node(name, *globs):
    return NS(id=name, type=name.split("_")[0], role="worker",
              resources=NS(scope_globs=list(globs), timeout_s=77))


class Agents(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.tree = self.root / "candidate"
        (self.tree / "src").mkdir(parents=True)
        self.first = self.tree / "src/op.py"
        self.first.write_text("limit = 8\n")
        self.client = Mock()
        self.client.resolve_backend.return_value = "http"
        self.ctx = NS(client=self.client, memory=None, worktree=self.tree, step=2,
                      node=node("explore_0", "src/**/*.py"), best={"rate": 5, "details": {"log": "private"}},
                      working={}, recent=[], proposal=None, stage={"name": "speed", "objective": "reduce waits"},
                      session=TaskSession())
        self.ctx.session.publish("worker", "private", step=1, kind="proposal")
        self.editor = Explorer("reduce latency", source_dirs=("src/",), allow_source_edits=True)

    def respond(self, body, editor=None):
        text = body if isinstance(body, str) else json.dumps(body)
        self.client.complete.return_value = NS(content=text)
        return (editor or self.editor).explore(self.ctx, "first try batching")

    def test_free_form_plan_stays_read_only_and_cites_memory(self):
        self.ctx.node = node("plan_root")
        bank = self.ctx.memory = Mock()
        bank.query.return_value = [{"id": "lesson-1", "kind": "rsi_lesson", "summary": "an old idea"},
                                   {"id": "lesson-2", "kind": "rsi_lesson", "summary": "unused"}]
        bank.format_prompt_context.return_value = "lesson-1"
        text = "Use lesson-1. Change two files, then compare the latency."
        self.client.complete.return_value = NS(content=text)
        result = Planner("minimize latency").propose(self.ctx)
        self.assertEqual(result["plan_response"], text)
        self.assertEqual(result["observations"], {"rate": 5})
        bank.mark_cited.assert_called_once_with(2, "plan_root", ["lesson-1"])
        call = self.client.complete.call_args
        self.assertFalse(call.kwargs["write_access"])
        self.assertEqual(call.kwargs["timeout_s"], 77)
        self.assertIn("reduce waits", call.args[0])
        self.assertNotIn("private", call.args[0])

    def test_cli_receives_plan_and_edits_the_assigned_worktree(self):
        self.client.resolve_backend.return_value = "cli"

        def local(prompt, **kwargs):
            self.assertIn("first try batching", prompt)
            self.assertTrue(kwargs["write_access"])
            self.assertEqual(kwargs["cwd"], self.tree)
            (kwargs["cwd"] / "src/op.py").write_text("limit = 16")
            (kwargs["cwd"] / "src/helper.py").write_text("flag = 1")
            return NS(content="updated both files")

        self.client.complete.side_effect = local
        result = self.editor.explore(self.ctx, "first try batching")
        self.assertEqual(result, {"summary": "updated both files"})
        self.assertEqual(self.first.read_text(), "limit = 16")
        self.assertEqual((self.tree / "src/helper.py").read_text(), "flag = 1")

    def test_custom_explorer_id_does_not_grant_rights_to_other_node_types(self):
        self.ctx.node = node("tune-op", "src/**/*.py")
        self.ctx.node.type = "explore"
        self.client.resolve_backend.return_value = "cli"
        self.respond("done")
        call = self.client.complete.call_args.kwargs
        self.assertTrue(call["agent_id"].startswith("explore_"))
        self.assertTrue(call["write_access"])
        self.assertIn("tune-op", call["agent_id"])
        self.assertEqual(self.ctx.node.id, "tune-op")
        self.ctx.node = node("explore_0", "src/**/*.py")
        for kind in ("probe", "plan", "verify", "merge"):
            self.ctx.node.type = kind
            with self.assertRaises(ValueError):
                self.respond("ignored")
        self.client.complete.assert_called_once()

    def test_http_applies_multiple_edits_without_sending_source(self):
        result = self.respond({"file_edits": [{"path": "src/op.py", "old": "limit = 8", "new": "limit = 16"},
                                               {"path": "src/deep/helper.py", "content": "batch = 8\n"}]})
        self.assertEqual(self.first.read_text(), "limit = 16\n")
        self.assertEqual((self.tree / "src/deep/helper.py").read_text(), "batch = 8\n")
        call = self.client.complete.call_args
        self.assertFalse(call.kwargs["write_access"])
        self.assertFalse(call.kwargs["include_history"])
        self.assertNotIn("limit = 8", call.args[0])
        self.assertNotIn("limit = 16", str(result))
        self.assertTrue(self.respond({"file_edits": [{"path": "src/op.py", "content": "limit = 16\n"}]})
                        ["abstained"])

    def test_intersect_task_authority_and_node_scope(self):
        disabled = Explorer("speed", source_dirs=("src/",))
        with self.assertRaises(ValueError):
            self.respond({"file_edits": []}, disabled)
        self.client.complete.assert_not_called()
        self.ctx.node = node("explore_0", "src/sub/*.py", "other/**/*.py")
        self.assertTrue(self.editor.allowed(self.ctx.node, ["src/sub/foo.py"]))
        for name in ("src/op.py", "src/sub/x/y.py", "other/op.py", "src/sub/foo.json"):
            self.assertFalse(self.editor.allowed(self.ctx.node, [name]))
        self.ctx.node = node("plan_root", "src/**/*.py")
        with self.assertRaises(ValueError):
            self.editor.explore(self.ctx, "request")
        self.ctx.node = node("explore_0")
        with self.assertRaises(ValueError):
            self.editor.explore(self.ctx, "request")
        self.client.complete.assert_not_called()

    def test_unsafe_or_oversize_batch_leaves_every_file_intact(self):
        outside = self.root / "existing.py"
        outside.write_text("unchanged")
        (self.tree / "src/linked.py").symlink_to(outside)
        (self.tree / "src/link").symlink_to(self.root, target_is_directory=True)
        (self.tree / "src/missing.py").symlink_to(self.root / "not-there.py")
        os.link(outside, self.tree / "src/hardlink.py")
        good = {"path": "src/op.py", "content": "should not be applied"}
        invalid = [
            {"path": name, "content": "new"} for name in (
                str(outside), "../existing.py", "src/../../existing.py", "src//x.py", "src/./op.py",
                "src/.git/hook.py", "src/linked.py", "src/link/existing.py", "src/hardlink.py",
                "src/missing.py", "src/evil.sh", "src\\evil.py", "srcX/op.py", "src/op.py",
            )
        ] + [
            {"path": "src/new.py", "old": "", "new": "empty"},
            {"path": "src/new.py", "content": "x" * (MAX_FILE_BYTES + 1)},
            {"path": "src/new.py", "content": "\0"}, {"path": "src/bad.py", "content": 1},
            {"path": "src/new.py", "content": "new", "old": "ignored"}, "bad entry", {},
        ]
        for i, bad in enumerate(invalid):
            with self.subTest(i=i), self.assertRaises(ValueError):
                self.respond({"file_edits": [good, bad]})
        for bad in ({"file_edits": [good] * (MAX_FILES + 1)}, {"file_edits": {}},
                    '{"file_edits":[],"file_edits":[]}', {"file_edits": [], "command": "ignored"}):
            with self.assertRaises(ValueError):
                self.respond(bad)
        self.assertEqual(outside.read_text(), "unchanged")
        self.assertEqual(self.first.read_text(), "limit = 8\n")
        self.assertFalse((self.tree / "src/new.py").exists())

    def test_unique_target_and_rollback_on_failed_write(self):
        self.first.write_text("AAAA")
        for old in ("AAA", "absent", ""):
            with self.assertRaises(ValueError):
                self.respond({"file_edits": [{"path": "src/op.py", "old": old, "new": "B"}]})
        replace = os.replace

        def fail_second(src, dest):
            if dest.name == "new.py":
                raise OSError("write failed")
            replace(src, dest)

        with patch("posttrain_rsi.agents.explorer.os.replace", side_effect=fail_second), self.assertRaises(OSError):
            self.respond({"file_edits": [{"path": "src/op.py", "content": "replace me"},
                                         {"path": "src/new.py", "content": "new"}]})
        self.assertEqual(self.first.read_text(), "AAAA")
        self.assertEqual(list(self.first.parent.iterdir()), [self.first])

    def test_http_edits_are_not_echoed_into_history(self):
        self.assertIs(CodexClient, AgentClient)
        history = self.root / "session.jsonl"
        client = AgentClient(CodexConfig(mode="openai", model="fixture", api_key="fake", session_file=history))
        body = '{"file_edits":[{"path":"src/code.py","content":"private proposed code"}]}'
        with patch("posttrain_rsi.agents.client._http", return_value=(body, {})) as send:
            self.assertEqual(client.complete("edit", agent_id="explore_0").content, body)
            client.complete("follow-up", agent_id="explore_0")
        self.assertNotIn("private proposed code", history.read_text())
        self.assertNotIn("private proposed code", str(send.call_args))
        self.assertEqual(client.get_usage_summary()["call_count"], 2)

    def test_rl_http_settings_and_source_are_independently_authorized(self):
        cfg = dict(agent="openai", rollout_backend="sglang", goal="speed")
        directory, filename = "verl/workers/engine/megatron/", "verl_rsi_actor.json"
        self.ctx.node = node("explore_1", filename, directory + "**/*.py")
        change = {"path": directory + "new.py", "content": "k = 1\n"}
        payload = {"knobs": {"ppo_max_token_len_per_gpu": 8192}, "file_edits": [change]}
        with self.assertRaises(ValueError):
            self.respond(payload, RLExplorer(cfg))
        editor = RLExplorer(cfg | {"allow_source_edits": True})
        for bad in (payload | {"knobs": {"ppo_max_token_len_per_gpu": True}},
                    payload | {"knobs": {"other": 1}},
                    payload | {"file_edits": [{"path": filename, "content": "{}"}]},
                    payload | {"file_edits": [{"path": "other.py", "content": "k = 2"}]}):
            with self.assertRaises(ValueError):
                self.respond(bad, editor)
            self.assertFalse((self.tree / filename).exists())
            self.assertFalse((self.tree / change["path"]).exists())
        self.respond(payload, editor)
        self.assertEqual(json.loads((self.tree / filename).read_text())["ppo_max_token_len_per_gpu"], 8192)
        self.assertEqual((self.tree / change["path"]).read_text(), "k = 1\n")
        self.assertTrue(editor.allowed(self.ctx.node, [filename, change["path"]]))
        self.ctx.node = node("explore_1", filename)
        self.assertFalse(editor.allowed(self.ctx.node, [change["path"]]))
        with self.assertRaises(ValueError):
            self.respond(payload, editor)

    def test_grid_and_search_stay_in_task_policy(self):
        cfg = dict(agent="grid", rollout_backend="sglang", rounds=1, model="", allow_source_edits=False)
        self.assertEqual(validate_agent(cfg), "")
        self.ctx.node = node("plan_root")
        proposal = RLPlanner(cfg).propose(self.ctx)
        self.assertIn("explore_0", json.loads(proposal["plan_response"]))
        search = cfg | {"agent": "search", "switch_search": {"branch": 0}}
        self.ctx.proposal = {"settings": {"unauthorized": 1}}
        with self.assertRaises(ValueError):
            RLPlanner(search).propose(self.ctx)
        self.client.complete.assert_not_called()
