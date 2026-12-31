# SPDX-License-Identifier: Apache-2.0
# Adapted from RedRSI-RL/core/controller.py (redai-studio, ad8ba7b), explore node.
# PostTrain-RSI: explicit write capability, intersected scopes and validated HTTP edits.
"""Apply code edits to a candidate. The executor independently measures the real diff."""
from __future__ import annotations

import json
import os
import re
import stat
import tempfile
from fnmatch import fnmatchcase
from pathlib import Path

from .planner import prior_outcomes, stage_hint

MAX_FILES = 16
MAX_FILE_BYTES = 512 * 1024
MAX_BATCH_BYTES = 2 * 1024 * 1024


def _relative(name) -> bool:
    return (isinstance(name, str) and 0 < len(name) <= 512 and
            all(re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_.-]*", p) for p in name.split("/")))


def in_scope(node, name: str) -> bool:
    return matches_globs(node.resources.scope_globs, name)


def matches_globs(patterns, name: str) -> bool:
    """Match whole components. A recursive glob also covers files directly inside a directory."""
    def match(parts, patterns):
        if not patterns:
            return not parts
        if patterns[0] == "**":
            return any(match(parts[i:], patterns[1:]) for i in range(len(parts) + 1))
        return bool(parts and fnmatchcase(parts[0], patterns[0]) and match(parts[1:], patterns[1:]))

    return _relative(name) and any(match(name.split("/"), p.split("/")) for p in patterns)


def _response(text: str) -> dict:
    def unique(items):
        data = dict(items)
        if len(data) != len(items):
            raise ValueError("duplicate HTTP Explorer field")
        return data

    if len(text.encode()) > MAX_BATCH_BYTES:
        raise ValueError("HTTP Explorer response too large")
    obj = json.loads(text, object_pairs_hook=unique)
    if not isinstance(obj, dict) or not obj:
        raise ValueError("expected an HTTP Explorer object")
    return obj


def _read(path: Path) -> bytes | None:
    # The worktree is exclusively held by this branch. Reject symlinks in
    # every path component, including a dangling link or non-file destination.
    if path.resolve() != path:
        raise ValueError("linked candidate path")
    if not path.exists():
        return None
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size > MAX_FILE_BYTES:
        raise ValueError("unsafe or oversized candidate file")
    return path.read_bytes()


def _write(path: Path, data: bytes):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.resolve() != path:
        raise ValueError("linked candidate path")
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
        try:
            stream.write(data)
            stream.flush()
            if path.exists():
                tmp.chmod(path.stat().st_mode & 0o777)
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)


def _replacement(edit: dict, before: bytes | None) -> bytes:
    if set(edit) == {"path", "content"}:
        text = edit["content"]
    elif set(edit) == {"path", "old", "new"} and before is not None:
        old, new = edit["old"], edit["new"]
        source = before.decode()
        if (not isinstance(old, str) or not old or old not in source or source.find(old) != source.rfind(old)
                or not isinstance(new, str)):
            raise ValueError("HTTP replacement needs a unique, nonempty old string and a new string")
        text = source.replace(old, new, 1)
    else:
        raise ValueError("expected path + content or an existing path + old + new")
    if not isinstance(text, str) or "\0" in text or len(text.encode()) > MAX_FILE_BYTES:
        raise ValueError("expected bounded text edits")
    return text.encode()


class Explorer:
    """Run one Explorer in its own assigned worktree. Source access defaults to off.

    A task may additionally supply a settings callback. It validates its own
    typed knobs and returns {relative_filename: serialized_text}, never commands.
    """

    def __init__(self, goal: str, *, source_dirs=(), suffixes=(".py",), allow_source_edits=False,
                 scoped_files=False, protected=()):
        self.goal = goal
        if isinstance(source_dirs, str):
            source_dirs = (source_dirs,)
        self.source_dirs = tuple(d.rstrip("/") + "/" for d in source_dirs)
        self.suffixes = (suffixes,) if isinstance(suffixes, str) else tuple(suffixes)
        if any(not _relative(d[:-1]) for d in self.source_dirs) or any(
            not re.fullmatch(r"\.[A-Za-z0-9_]+", s) for s in self.suffixes
        ):
            raise ValueError("expected relative source directories and file suffixes")
        # External recipes grant explicit file globs, including root-level files.
        self.scoped_files = scoped_files is True
        self.protected = frozenset(protected)
        self.writable = allow_source_edits is True and (self.scoped_files or bool(self.source_dirs and self.suffixes))

    def allowed(self, node, changed: list[str]) -> bool:
        return all(self.writable and in_scope(node, name) and name not in self.protected and
                   (self.scoped_files or (name.startswith(self.source_dirs) and name.endswith(self.suffixes)))
                   for name in changed)

    def explore(self, context, plan_response: str, *, instructions: str = "", settings=None) -> dict:
        node, client = context.node, context.client
        if node.type != "explore" or not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*", node.id):
            raise ValueError("only an Explorer node can request edits")
        # Keep the existing client role guard. A colon cannot occur in a DAG
        # identifier, so custom and canonical node IDs cannot share a session.
        agent_id = node.id if node.id.startswith("explore_") else f"explore_node:{node.id}"
        if not self.writable and settings is None:
            raise ValueError("no authorized edit scope")
        if not node.resources.scope_globs or Path(context.worktree).is_symlink():
            raise ValueError("expected a scoped candidate worktree")
        cli = client.resolve_backend() == "cli"
        prompt = (
            f"You are Explorer `{node.id}` ({node.role}), round {context.step}. Optimize {self.goal}.\n"
            f"{stage_hint(context)}Planner advice:\n{plan_response[:5000]}\n{instructions}\n"
            f"Previous measured outcomes: {json.dumps(prior_outcomes(context), ensure_ascii=False)}\n"
            "Keep the workload, verification rules and metrics intact. Do not run experiments or commit. "
            "Skip changes lacking a credible mechanism."
        )
        fields = {}
        if settings is not None:
            fields["knobs"] = {"key": "value"}
        if self.writable:
            if self.scoped_files:
                prompt += (f"\nEditable paths: {node.resources.scope_globs}. "
                           f"Never edit protected files: {sorted(self.protected)}.")
            else:
                prompt += (f"\nAllowed source directories: {', '.join(self.source_dirs)}. "
                           f"Suffixes: {', '.join(self.suffixes)}. Respect node scope: {node.resources.scope_globs}.")
            fields["file_edits"] = [{"path": "relative/path.py", "old": "unique text", "new": "replacement"}]
        if cli:
            prompt += "\nInspect and edit files directly in this worktree. Summarize the mechanism briefly."
        else:
            prompt += f"\nReturn only JSON with one or more of the allowed fields: {json.dumps(fields)}."
            if self.writable:
                prompt += (' Whole files may use {"path":"relative/path.py","content":"file text"}. '
                           'Do not guess existing source. Abstain with {"file_edits":[]} when uncertain.')
        reply = client.complete(prompt, agent_id=agent_id, cwd=context.worktree, write_access=cli,
                                include_history=False, timeout_s=node.resources.timeout_s)
        if cli:
            # Only the executor's diff is authoritative. Do not circulate a raw patch.
            text = reply.content
            if "file_edits" in text or "```" in text or "diff --git" in text:
                text = "Explorer finished. Inspect the isolated diff."
            return {"summary": text[:1000]}
        body = _response(reply.content)
        if not body.keys() <= fields.keys():
            raise ValueError("unsupported HTTP Explorer field")
        edits = body.get("file_edits", [])
        if not isinstance(edits, list) or len(edits) > MAX_FILES:
            raise ValueError("expected a bounded file_edits list")
        for edit in edits:
            if not isinstance(edit, dict) or not self.allowed(node, [edit.get("path")]):
                raise ValueError("source edit outside authorized node scope")
        if "knobs" in body:
            if not isinstance(body["knobs"], dict):
                raise ValueError("expected a knobs object")
            for name, content in settings(body["knobs"]).items():
                if not in_scope(node, name):
                    raise ValueError("settings file outside node scope")
                edits.append({"path": name, "content": content})
        return self._apply(context, edits)

    @staticmethod
    def _apply(context, edits) -> dict:
        """Validate the entire batch before changing the isolated candidate."""
        root = Path(context.worktree).resolve(strict=True)
        pending = {}
        size = 0
        for edit in edits:
            path = root / edit["path"]
            if path in pending:
                raise ValueError("duplicate candidate path")
            before = _read(path)
            after = _replacement(edit, before)
            size += len(after)
            if size > MAX_BATCH_BYTES:
                raise ValueError("candidate edits too large")
            pending[path] = (before, after)
        applied = []
        try:
            for path, (before, after) in pending.items():
                if before == after:
                    continue
                if _read(path) != before:
                    raise ValueError("candidate changed during edit validation")
                _write(path, after)
                applied.append(path)
                if _read(path) != after:
                    raise ValueError("candidate write could not be verified")
        except Exception:
            for path in reversed(applied):
                before = pending[path][0]
                if before is None:
                    path.unlink()
                else:
                    _write(path, before)
            raise
        if not applied:
            return {"summary": "No changes proposed", "abstained": True}
        return {"summary": f"Applied {len(applied)} candidate file changes"}
