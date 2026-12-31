"""Prepare the private target used by the existing worktree scheduler."""
from __future__ import annotations

from pathlib import Path
import subprocess


def _git(repo: Path, *args: str) -> str:
    proc = subprocess.run(["git", "-c", "core.hooksPath=/dev/null", *args],
                          cwd=repo, capture_output=True, text=True)
    if proc.returncode:
        raise RuntimeError(f"git {args[0]} failed: {proc.stderr.strip()}")
    return proc.stdout.strip()


def prepare_target(repo: Path, run: Path, *, expected: str | None = None) -> str:
    """Create a detached local clone with no push remote. Never edit the input tree."""
    repo, run = repo.resolve(), run.resolve()
    if run.is_relative_to(repo) or not (repo / ".git").exists():
        raise ValueError("a run must be outside the source Git checkout")
    if _git(repo, "status", "--porcelain"):
        raise ValueError("the input repository must be clean")
    base = _git(repo, "rev-parse", "--verify", "HEAD")
    if expected is not None and base != expected:
        raise RuntimeError("source revision changed during preparation")
    run.mkdir(parents=True, exist_ok=True)
    target = run / "target"
    if target.exists() or target.is_symlink():
        raise FileExistsError(target)
    _git(repo, "clone", "-q", "--no-hardlinks", "--no-checkout", "--", str(repo), str(target))
    _git(target, "checkout", "-q", "--detach", base)
    _git(target, "remote", "remove", "origin")
    _git(target, "config", "user.email", "posttrain-rsi@localhost")
    _git(target, "config", "user.name", "PostTrain-RSI")
    _git(target, "config", "commit.gpgsign", "false")
    return base
