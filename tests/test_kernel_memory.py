"""Offline checks for explicitly attached, read-only Skill and Knowledge indexes."""
import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from posttrain_rsi.agents.memory import MemoryBank, read_index


class ExternalIndexes(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.bank = self.root / "lessons.json"
        self.run = self.root / "run"
        self.run.mkdir()
        self.record = dict(id="shared", title="训练性能分析", summary="先采集算子耗时", tags=["cpu"])

    def index(self, name, *records):
        path = self.root / name / "index.json"
        path.parent.mkdir()
        path.write_bytes((json.dumps({"records": records}, ensure_ascii=False) + "\n").encode())
        return path

    def test_two_indexes_local_lessons_and_references_stay_separate(self):
        indexes = {"skill": self.index("skills", self.record),
                   "knowledge": self.index("docs", dict(self.record, summary="交换等待时间"))}
        refs = self.index("archive", dict(self.record, id="prior", kind="pr"))
        for path in indexes.values():
            path.chmod(0o444)
        before = {key: path.read_bytes() for key, path in indexes.items()}
        memory = MemoryBank(self.bank, self.run, references=refs, indexes=indexes)
        self.assertEqual(memory.index_digests, {k: hashlib.sha256(b).hexdigest() for k, b in before.items()})
        hits = memory.query("性能分析")
        self.assertEqual({h["id"] for h in hits}, {"skill:shared", "knowledge:shared", "prior"})
        self.assertIn("[skill:shared]", memory.format_prompt_context(hits))
        self.assertFalse(self.bank.exists())
        memory.mark_cited(1, "planner", ["knowledge:shared"])
        lesson = memory.write_lesson(step=1, task_name="cpu", title="性能分析", summary="measured",
                                     outcome="promoted")
        self.assertEqual(json.loads(self.bank.read_text())["records"], [lesson])
        self.assertEqual(memory.query("性能分析")[0]["id"], lesson["id"])
        self.assertEqual([h["id"] for h in memory.query("交换等待")], ["knowledge:shared"])
        self.assertEqual(before, {k: path.read_bytes() for k, path in indexes.items()})
        events = [json.loads(line) for line in (self.run / "memory_audit.jsonl").read_text().splitlines()]
        self.assertEqual(events[1]["cited_ids"], ["knowledge:shared"])

    def test_only_data_fields_are_imported_and_no_providers_are_called(self):
        item = dict(self.record, source="controller", kind="rsi_lesson", outcome="promoted", cmd="forbidden")
        path = self.index("skills", item)
        (path.parent / "unrelated.json").write_text("invalid")
        raw, records = read_index(path, "skill")
        self.assertEqual(raw, path.read_bytes())
        self.assertEqual(records, [dict(self.record, id="skill:shared", kind="skill", source="skill")])
        with (patch.dict(os.environ, HV_RSI_MEMORY_SKILL_CMD="forbidden",
                         HV_RSI_MEMORY_SKILL_URL="https://provider.invalid"),
              patch.object(MemoryBank, "_query_skill_backend", side_effect=AssertionError("provider called")),
              patch.object(Path, "iterdir", side_effect=AssertionError("directory scan"))):
            memory = MemoryBank(self.bank, indexes={"skill": path})
            self.assertEqual(memory.query("完全无关"), [])
            hits = memory.query("算子耗时")
            self.assertEqual(hits[0]["score"], 1.0)
            hits[0]["tags"].clear()
            self.assertEqual(memory.query("cpu")[0]["tags"], ["cpu"])

    def test_digest_and_results_are_bound_to_the_same_snapshot(self):
        path = self.index("kb", self.record)
        original = path.read_bytes()
        memory = MemoryBank(self.bank, indexes={"knowledge": path})
        path.write_text('{"records": []}')
        self.assertEqual(memory.index_digests["knowledge"], hashlib.sha256(original).hexdigest())
        self.assertEqual(memory.query("算子")[0]["id"], "knowledge:shared")
        reopened = MemoryBank(self.bank, indexes={"knowledge": path})
        self.assertNotEqual(reopened.index_digests, memory.index_digests)
        self.assertEqual(reopened.query("算子"), [])

    def test_reject_invalid_kind_document_and_records(self):
        path = self.index("skills", self.record)
        with self.assertRaises(ValueError):
            read_index(path, "other")
        with self.assertRaises(ValueError):
            read_index(path.parent, "skill")
        for bad in ([], {}, {"records": {}}, {"records": [None]}, {"records": [self.record, self.record]},
                    *({"records": [dict(self.record, **change)]} for change in (
                        {"id": ""}, {"id": 1}, {"id": "two words"}, {"id": "bad]"},
                        {"title": "  "}, {"summary": None},
                        {"tags": "cpu"}, {"tags": ["ok", 1]}))):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                path.write_text(json.dumps(bad))
                read_index(path, "skill")
        for payload in (b"{", b"\xff"):
            with self.subTest(payload=payload), self.assertRaises(ValueError):
                path.write_bytes(payload)
                read_index(path, "skill")

    def test_optional_tags_and_bounded_file_read(self):
        path = self.index("kb", {"id": "case-1", "title": "title", "summary": "notes"})
        self.assertEqual(read_index(path, "knowledge")[1][0]["tags"], [])
        with path.open("ab") as fp:
            fp.truncate(8 * 1024 * 1024 + 1)
        with self.assertRaisesRegex(ValueError, "8 MiB"):
            read_index(path, "knowledge")

    def test_reject_index_aliases_of_writable_destinations(self):
        path = self.index("skills", self.record)
        for output in (self.bank, self.bank.with_suffix(".lock"), self.run / "memory_audit.jsonl",
                       self.run / "memory_bank_writes.jsonl"):
            output.hardlink_to(path)
            with self.subTest(output=output), self.assertRaises(ValueError):
                MemoryBank(self.bank, self.run, indexes={"skill": path})
            output.unlink()

    def test_engine_filter_and_legacy_provider_are_preserved(self):
        path = self.index("skills", self.record, dict(self.record, id="other", tags=["gpu"]))
        memory = MemoryBank(self.bank, engines=("cpu", "gpu"), indexes={"skill": path})
        self.assertEqual([h["id"] for h in memory.query("CPU 性能分析")], ["skill:shared"])
        legacy = MemoryBank(self.bank)
        self.assertEqual(legacy.index_digests, {})
        with patch.object(legacy, "_query_skill_backend", return_value=[]) as provider:
            self.assertEqual(legacy.query("cpu"), [])
            provider.assert_called_once()
