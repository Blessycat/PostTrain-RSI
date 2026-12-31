# SPDX-License-Identifier: Apache-2.0
# Original work copyright RedRSI-RL contributors (redai-studio/RedRSI-RL, ad8ba7b).
# Modified for PostTrain-RSI: registered, revision-bound worktrees and atomic conflict handling.
"""Git worktree isolation and three-way candidate merging."""
from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
import tempfile
import threading
from pathlib import Path
from typing import Any

_COMMIT = re.compile(r"[0-9a-f]{40}(?:[0-9a-f]{24})?")
_IDENTIFIER = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]*")


def valid_identifier(value: object) -> bool:
    return isinstance(value, str) and _IDENTIFIER.fullmatch(value) is not None


class Workspace:
    """Isolate edits and merge candidate branches in descending probe score order."""

    def __init__(self, target_repo: Path, worktree_root: Path, *, settings_files=None) -> None:
        self.settings_files = frozenset(settings_files or ())
        self.target_repo = target_repo.resolve()
        if worktree_root.is_symlink():
            raise ValueError("Linked worktree roots are not allowed")
        self.worktree_root = worktree_root.resolve()
        self.worktree_root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._branch_worktrees: dict[str, Path] = {}
        self._gitlinks: dict[Path, bytes] = {}

    def _git(self, *args: str, cwd: Path | None = None, index: Path | None = None) -> str:
        path = cwd or self.target_repo
        link = path / ".git"
        if path.resolve() != path or not link.exists() or link.is_symlink():
            raise RuntimeError("Missing or redirected worktree")
        if path != self.target_repo and (not link.is_file() or self._gitlinks.get(path) != link.read_bytes()):
            raise ValueError("Unregistered or redirected worktree")
        env = os.environ.copy()
        for key in ("GIT_DIR", "GIT_COMMON_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE", "GIT_OBJECT_DIRECTORY"):
            env.pop(key, None)
        if index is not None:
            env["GIT_INDEX_FILE"] = str(index)
        proc = subprocess.run(
            ["git", "-c", "core.hooksPath=/dev/null", "--no-replace-objects", "--literal-pathspecs", *args],
            cwd=path, env=env,
            capture_output=True,
            text=True,
        )
        if proc.returncode:
            raise RuntimeError(f"git {args[0]} failed: {proc.stderr.strip()}")
        return proc.stdout

    def worktree_head(self, path: Path) -> str:
        """Read a registered worktree's actual HEAD, including detached revisions."""
        return self._git("rev-parse", "--verify", "HEAD", cwd=Path(path)).strip()

    def get_head_commit(self) -> str:
        return self.worktree_head(self.target_repo)

    def _clean_head(self) -> str:
        """Read the revision and check ignored, staged and unstaged edits in one process."""
        status = self._git("status", "--porcelain=v2", "--branch", "--ignored", "--untracked-files=all", "-z")
        rows = status.rstrip("\0").split("\0")
        head = next((s.removeprefix("# branch.oid ") for s in rows if s.startswith("# branch.oid ")), "")
        if not _COMMIT.fullmatch(head) or any(not row.startswith("# ") for row in rows):
            raise RuntimeError("Target changed since the trial started")
        return head

    def require_head(self, expected: str) -> None:
        if self._clean_head() != expected:
            raise RuntimeError("Target changed since the trial started")

    def ensure_branch_worktree(self, step: int, branch_id: str, *, base_commit: str | None = None) -> Path:
        """Fork the active revision, or explicitly pin a previously verified revision."""
        if type(step) is not int or step < 0 or not valid_identifier(branch_id):
            raise ValueError(f"Invalid step or branch ID {branch_id!r}")
        if base_commit is not None and (not isinstance(base_commit, str) or not _COMMIT.fullmatch(base_commit)):
            raise ValueError("base_commit must be a full commit ID")
        key = f"s{step:03d}_{branch_id}"
        with self._lock:
            if not (self.target_repo / ".git").exists():
                raise RuntimeError("Cannot create worktree outside a Git checkout")
            if key in self._branch_worktrees:
                path = self._branch_worktrees[key]
                expected = base_commit or self.get_head_commit()
                if self.worktree_head(path) != expected:
                    raise RuntimeError("Worktree revision does not match its requested parent")
                return path
            path = self.worktree_root / key
            if path.exists() or path.is_symlink():
                # Preserve an interrupted attempt for inspection.
                path = Path(tempfile.mkdtemp(prefix=key + "-", dir=self.worktree_root))
            self._git("worktree", "add", "--detach", str(path), base_commit or "HEAD")
            self._gitlinks[path] = (path / ".git").read_bytes()
            self._branch_worktrees[key] = path
            return path

    def compute_modified_files(self, worktree_path: Path) -> list[str]:
        """Use the gate's file set relative to this round, including ignored new files."""
        diff = self._git("diff", "--name-only", "--no-renames", "-z", "HEAD", "--", cwd=worktree_path)
        new = self._git("ls-files", "--others", "-z", cwd=worktree_path)
        return sorted(set((diff + new).split("\0")) - {""})

    @staticmethod
    def _file(root: Path, name: str) -> Path:
        rel = Path(name)
        path = root / rel
        if (not name or str(rel) != name or rel.is_absolute() or ".." in rel.parts
                or any(part.lower() == ".git" for part in rel.parts)
                or path.resolve() != path or (path.exists() and not path.is_file())):
            raise ValueError(f"Invalid worktree file: {name}")
        return path

    @staticmethod
    def _merge_settings(base: Path, ours: Path, theirs: Path) -> bytes | None:
        """Three-way merge flat tuning dictionaries. Conflicts reject the lower-ranked branch."""
        before = json.loads(base.read_bytes()) if base.exists() else {}
        left, right = json.loads(ours.read_bytes()), json.loads(theirs.read_bytes())
        if not all(isinstance(obj, dict) for obj in (before, left, right)):
            return None
        missing = object()
        result = {}
        for key in sorted(before.keys() | left.keys() | right.keys()):
            old = before.get(key, missing)
            a, b = left.get(key, missing), right.get(key, missing)
            if a != b and a != old and b != old:
                return None
            value = b if a == old else a
            if value is not missing:
                result[key] = value
        return (json.dumps(result, indent=2, allow_nan=False) + "\n").encode()

    def _merge_file(self, name: str, ours: Path, theirs: Path) -> bytes | None:
        base = self._file(self.target_repo, name)
        if ours.read_bytes() == theirs.read_bytes():
            return ours.read_bytes()
        if name in self.settings_files:
            return self._merge_settings(base, ours, theirs)
        if not base.exists():
            return None
        proc = subprocess.run(["git", "merge-file", "-p", str(ours), str(base), str(theirs)],
                              cwd=self.target_repo, capture_output=True)
        if proc.returncode == 0:
            return proc.stdout
        if 0 < proc.returncode <= 127:
            return None
        raise RuntimeError(f"Cannot merge {name}")

    def merge_candidates(self, step: int, candidates: list[dict[str, Any]]) -> dict[str, Any]:
        """Commit a branch to the merged candidate only after all its files merge."""
        if any(not math.isfinite(float(c.get("score", 0))) for c in candidates):
            raise ValueError("Candidate scores must be finite")
        if len({c["branch_id"] for c in candidates}) != len(candidates):
            raise ValueError("Duplicate candidate branch")
        merged = self.ensure_branch_worktree(step, "merged_candidate")
        parent = self._clean_head()
        if self.compute_modified_files(merged):
            raise RuntimeError("Merge worktree must start clean")
        ranked = sorted(candidates, key=lambda c: float(c.get("score", 0)), reverse=True)
        owners: dict[str, set[str]] = {}
        conflicts: set[str] = set()
        pairs: set[tuple[str, str]] = set()
        accepted, rejected = [], []
        for candidate in ranked:
            branch = str(candidate["branch_id"])
            source = Path(candidate["worktree_path"])
            if self._branch_worktrees.get(f"s{step:03d}_{branch}") != source or source == merged:
                raise ValueError(f"Unregistered candidate worktree: {source}")
            self.ensure_branch_worktree(step, branch, base_commit=parent)
            modified = self.compute_modified_files(source)
            if modified != sorted(candidate.get("modified_files", [])):
                raise RuntimeError("Candidate file set changed after probing")
            pending: dict[str, tuple[Path, Path, bytes | None]] = {}
            blocked = False
            for name in modified:
                src, dst = self._file(source, name), self._file(merged, name)
                # Renames are a deletion and an addition. Task policy may forbid either.
                # Mixed edit/delete conflicts veto this entire lower-ranked branch.
                if name not in owners or not (src.exists() or dst.exists()):
                    pending[name] = (src, dst, src.read_bytes() if src.exists() else None)
                    continue
                data = self._merge_file(name, dst, src) if src.exists() and dst.exists() else None
                if data is None:
                    conflicts.add(name)
                    pairs.update((owner, branch) for owner in owners[name])
                    blocked = True
                else:
                    pending[name] = (src, dst, data)
            if blocked:
                rejected.append(dict(candidate))
                continue
            if not pending:
                continue
            for name, (src, dst, data) in pending.items():
                if data is None:
                    dst.unlink(missing_ok=True)
                else:
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    dst.write_bytes(data)
                    shutil.copymode(src, dst)
                owners.setdefault(name, set()).add(branch)
            accepted.append(branch)
        total_pairs = len(ranked) * (len(ranked) - 1) // 2
        return {
            "merge_worktree": str(merged), "merged_branches": accepted, "fallback_branches": rejected,
            "total_pairs": total_pairs, "conflicting_pairs": len(pairs),
            "mvcc_conflict_rate": round(len(pairs) / max(total_pairs, 1), 4),
            "conflicting_files": sorted(conflicts), "merged_files": sorted(owners),
        }

    def matches_revision(self, path: Path, revisions, changes) -> bool:
        """Compare the proposed tree, including additions, deletions and modes, without staging it."""
        if path not in self._gitlinks:
            raise ValueError("Comparison requires an isolated candidate worktree")
        refs = sorted(set(revisions))
        if not refs:
            return False
        if any(not isinstance(ref, str) or not _COMMIT.fullmatch(ref) for ref in refs):
            raise ValueError("Comparison requires full commit IDs")
        for name in changes:
            self._file(path, name)
        with tempfile.TemporaryDirectory(dir=self.worktree_root) as scratch:
            index = Path(scratch) / "index"
            self._git("read-tree", "HEAD", cwd=path, index=index)
            if changes:
                self._git("add", "--force", "--all", "--", *changes, cwd=path, index=index)
            tree = self._git("write-tree", cwd=path, index=index).strip()
        candidates = self._git("rev-parse", *(ref + "^{tree}" for ref in refs), cwd=path)
        return tree in candidates.splitlines()

    def prepare_commit(self, source_worktree: Path, commit_message: str) -> str | None:
        """Commit measured paths in isolation, leaving the private target unchanged."""
        if source_worktree not in self._gitlinks:
            raise ValueError("Promotion requires an isolated candidate worktree")
        modified = self.compute_modified_files(source_worktree)
        if not modified:
            return None
        trial_base = self.worktree_head(source_worktree)
        self.require_head(trial_base)
        for name in modified:
            self._file(source_worktree, name)
            self._file(self.target_repo, name)
        # Stage the measured paths even under a global ignore rule. Commit only
        # those paths so unrelated staged data never enters the promoted tree.
        self._git("add", "--force", "--all", "--", *modified, cwd=source_worktree)
        self._git("commit", "--only", "-m", commit_message, "--", *modified, cwd=source_worktree)
        commit = self.worktree_head(source_worktree)
        # Cleanup may remove the detached worktree before a recovery journal is replayed.
        self._git("update-ref", f"refs/posttrain-rsi/prepared/{commit}", commit)
        return commit

    def activate_commit(self, expected: str, commit: str) -> None:
        """Replay a journaled promotion exactly once, checking lineage on every call."""
        if not all(isinstance(sha, str) and _COMMIT.fullmatch(sha) for sha in (expected, commit)):
            raise ValueError("Activation requires full commit IDs")
        lineage = self._git("rev-list", "--parents", "-n", "1", commit, "--").split()
        if lineage != [commit, expected]:
            raise RuntimeError("Candidate must be a direct child of the expected commit")
        head = self._clean_head()
        if head != commit:
            if head != expected:
                raise RuntimeError("Target changed since the trial started")
            self._git("merge", "--ff-only", commit)
            self.require_head(commit)
        self._git("update-ref", "-d", f"refs/posttrain-rsi/prepared/{commit}")

    def promote_worktree_to_target(self, source_worktree: Path, commit_message: str) -> str | None:
        """Advance the working HEAD. The judge tracks the verified SHA separately."""
        parent = self.get_head_commit()
        commit = self.prepare_commit(source_worktree, commit_message)
        if commit is not None:
            self.activate_commit(parent, commit)
        return commit

    def cleanup_step_worktrees(self, step: int) -> None:
        prefix = f"s{step:03d}_"
        with self._lock:
            for key in list(self._branch_worktrees):
                if key.startswith(prefix):
                    path = self._branch_worktrees[key]
                    self._git("worktree", "remove", "--force", str(path))
                    del self._branch_worktrees[key]
                    del self._gitlinks[path]


WorktreeMVCC = Workspace
