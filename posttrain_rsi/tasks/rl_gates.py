# SPDX-License-Identifier: Apache-2.0
# Adapted from RedRSI-RL/evaluation/gate_runner.py (redai-studio, ad8ba7b)
# and HV-RSI. Retain the RL protocol and reporting, use the shared GateRunner.
"""The RL task owns worker settings, mandatory quality checks and raw curves."""
from __future__ import annotations

import json
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

from verl_rsi.devices import selection, training_paths, validate_npus, visibility

from ..adapters import binding
from ..evaluation.evaluator import GateRunner, Veto
from ..kernel.storage import dump

PACKAGE_ROOT = Path(__file__).resolve().parents[2]


def _extract_training_curve_from_stdout(stdout_text: str) -> dict[str, list[list[float]]]:
    """Extract per-step training curves (loss, mtp_loss, reward, grad_norm, etc.) from gate stdout.

    Supports:
      1. Explicit `GATE_CURVE {json}` lines (single-step dict or bulk `{"steps": [...], "train/loss": [...]}`)
      2. Historical Megatron log lines `=> step <k>: {'train/loss': ..., 'train/reward': ..., ...}`
    Returns `{metric_name: [[step, value], ...]}` sorted by step.
    """
    import ast
    import math

    series_map: dict[str, dict[int, float]] = {}

    def _add_point(metric: str, step_idx: int, raw_val: Any) -> None:
        try:
            step_idx = int(step_idx)
            v = float(raw_val)
        except (TypeError, ValueError, OverflowError):
            return
        if not math.isfinite(v):
            return
        series_map.setdefault(metric, {})[int(step_idx)] = round(v, 6)

    for line in stdout_text.splitlines():
        stripped = line.strip()
        if "GATE_CURVE" in stripped:
            idx = stripped.find("GATE_CURVE")
            payload_str = stripped[idx + len("GATE_CURVE") :].strip()
            if payload_str.startswith("{"):
                try:
                    obj = json.loads(payload_str)
                except Exception:
                    obj = None
                if isinstance(obj, dict):
                    if isinstance(obj.get("steps"), list):
                        steps_list = obj["steps"]
                        for k, vals in obj.items():
                            if k == "steps" or not isinstance(vals, list):
                                continue
                            for s_idx, v in zip(steps_list, vals):
                                _add_point(str(k), s_idx, v)
                    elif "step" in obj:
                        s_idx = obj["step"]
                        for k, v in obj.items():
                            if k != "step":
                                _add_point(str(k), s_idx, v)
        elif "=> step " in stripped and "{" in stripped:
            m = re.search(r"=> step (\d+): (\{[^\n]+\})", stripped)
            if m:
                s_idx = int(m.group(1))
                try:
                    rec = ast.literal_eval(m.group(2))
                except Exception:
                    rec = None
                if isinstance(rec, dict):
                    for k, v in rec.items():
                        if any(
                            tok in str(k).lower()
                            for tok in ("loss", "reward", "grad_norm", "acceptance", "kl", "entropy", "score")
                        ):
                            _add_point(str(k), s_idx, v)

    return {
        metric: [[float(s), val] for s, val in sorted(pts.items())]
        for metric, pts in series_map.items()
        if pts
    }


def _persist_training_curve(
    run_dir: Path | None,
    *,
    gate_name: str,
    rung: str,
    worktree: Path,
    accepted: bool,
    speedup: float,
    max_abs_err: float,
    step_time_s: float,
    tokens_per_s: float,
    series: dict[str, list[list[float]]],
) -> None:
    if run_dir is None or not series:
        return
    try:
        curves_file = run_dir / "training_curves.jsonl"
        curves_file.parent.mkdir(parents=True, exist_ok=True)
        # Derive a readable label from worktree name (e.g. s016_merged_candidate -> Step 16 (full))
        wt_name = worktree.name
        m = re.match(r"s(\d+)_(.+)", wt_name)
        if m:
            step_num = int(m.group(1))
            branch = m.group(2)
            label = f"Step {step_num} ({'full' if rung == 'full' else branch})"
        else:
            step_num = 0
            label = f"Baseline ({rung})"
        rec = {
            "timestamp": time.time(),
            "step": step_num,
            "label": label,
            "rung": rung,
            "gate_name": gate_name,
            "worktree": wt_name,
            "accepted": bool(accepted),
            "speedup": round(float(speedup), 4),
            "max_abs_err": round(float(max_abs_err), 6),
            "step_time_s": round(float(step_time_s), 4),
            "tokens_per_s": round(float(tokens_per_s), 2),
            "series": series,
        }
        with curves_file.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    except OSError as exc:
        print(f"Cannot record training curve: {exc}", file=sys.stderr)


def quality_passed(row):
    return row.get("smoke_ok") is True and row.get("parity_ok") is True


def _validate(row):
    if not quality_passed(row):
        raise ValueError("gate failed")
    for key in ("tokens_per_s", "step_time_s", "speedup", "primary_score"):
        if type(row.get(key)) not in (int, float) or not 0 < row[key] < math.inf:
            raise ValueError(f"invalid {key}")
    if row["speedup"] != row["primary_score"]:
        raise ValueError("inconsistent RL objective")


def _normalize(row):
    if not row["accepted"]:
        row["primary_score"] = 0.0
        row.setdefault("smoke_ok", False)
        row.setdefault("parity_ok", False)
        row.setdefault("speedup", 0.0)
    return row


def _parse(stdout, stderr, code):
    return _normalize(GateRunner.parse(stdout, stderr, code, validate=_validate))


def receipt_path(run: Path, row: dict) -> Path:
    """Do not follow an unexpected worker log or receipt path."""
    details = row["details"]
    trial = details.get("trial_id")
    if not isinstance(trial, str) or not re.fullmatch(r"[a-z]+-[a-zA-Z0-9_-]{1,64}", trial):
        raise RuntimeError("invalid trial identity")
    root = run.resolve() / "trials" / trial
    log = root / "train.log"
    receipt = root / "result.json"
    if (root.resolve() != root or log.is_symlink() or not log.is_file()
            or receipt.is_symlink() or not receipt.is_file() or str(log) != details.get("log")):
        raise RuntimeError("invalid trial evidence")
    return receipt


def execute_single_gate(run: Path, repo: Path, cfg: dict, rung="full", phase="auto",
                        env_overrides=None, *, runner: GateRunner | None = None) -> dict:
    """Run the RL evaluator, then let the user checks veto the result."""
    adapter = binding(cfg)
    if cfg != json.loads((run / "adapter.json").read_text()):
        raise RuntimeError("experiment configuration changed during the campaign")
    env = dict(os.environ)
    for name in tuple(env):
        if (name.startswith(("CODEX_", "ANTHROPIC_", "OPENAI_", "HV_RSI_MEMORY_"))
                or name.upper().endswith(("_TOKEN", "_SECRET", "_PASSWORD", "_API_KEY"))):
            env.pop(name)
    for name in ("PYTHONPATH", "GH_TOKEN", "GITHUB_TOKEN", "BASH_ENV", "PYTHONHOME"):
        env.pop(name, None)
    device, ids = selection(cfg)
    if device == "npu":
        validate_npus(ids)
        env.pop("CUDA_VISIBLE_DEVICES", None)
        env.pop("CUDA_DEVICE_MAX_CONNECTIONS", None)
        env["VRSI_TRAIN_PYTHONPATH"] = training_paths(True)
    env.pop("VRSI_ROLLOUT_BACKEND", None)
    env.pop("SGLANG_PORT_RANGE", None)
    env.update(adapter.worker_env(cfg, None))
    env.update(VRSI_PYTHON=sys.executable, VRSI_RUN_DIR=str(run), VRSI_DEVICE=device,
               HV_RSI_ROLLOUT=cfg["rollout_backend"], HV_RSI_ADAPTER=adapter.name,
               HV_RSI_TARGET=str(run / "target"))
    env[visibility(device)] = ids
    env.update(env_overrides or {})
    command = [sys.executable, "-B", "-m", "posttrain_rsi.tasks.rl_worker", str(repo), rung, phase]
    check_phase = "perf" if phase in ("reference", "confirm", "confirm_direct") else phase
    checks = []
    for check, digest in cfg.get("checks", {}).items():
        if Path(check).name != check:
            raise RuntimeError("invalid acceptance check path")
        checks.append(Veto(run / "checks" / check, digest, (str(repo), rung, check_phase), run))

    def validate(row):
        _validate(row)
        receipt = json.loads(receipt_path(run, row).read_text())
        if receipt["metrics"] != row:
            raise RuntimeError("gate output differs from recorded measurement")

    gate = runner if runner is not None else GateRunner()
    output = gate.execute(command, env=env, timeout=cfg["timeout"], cwd=PACKAGE_ROOT,
                          rung=rung, phase=phase, validate=validate, checks=checks,
                          check_env=lambda row: {"HV_RSI_RESULT": str(receipt_path(run, row))})
    result = _normalize(output.result)
    checks_s = output.checks_s
    if cfg != json.loads((run / "adapter.json").read_text()):
        raise RuntimeError("experiment configuration changed during the campaign")
    if result["details"].get("log"):
        path = receipt_path(run, result)
        snapshot = json.loads(path.read_text())
        if (result["details"]["trial_id"].startswith("baseline-")
                and json.loads((run / "baseline.json").read_text()) != snapshot["stats"]):
            raise RuntimeError("baseline evidence changed during validation")
        clock = result["details"]["timing"]
        gate_s = result["eval_wall_s"] - clock["process_s"] - checks_s
        clock.update(checks_s=checks_s, gate_s=gate_s, estimated_probe_ratio=None)
        if rung == "full" and gate_s >= 0 and clock["outside_steps_s"] is not None:
            # Cost model: only the missing suffix is avoided on a fresh, shorter launch.
            clock["estimated_probe_ratio"] = 1 - clock["tail_s"] / result["eval_wall_s"]
        snapshot["metrics"] = result
        dump(path, snapshot)
    _persist_training_curve(run, gate_name=adapter.name, rung=rung, worktree=repo,
                            accepted=result["accepted"], speedup=result.get("speedup", 0),
                            max_abs_err=result.get("max_abs_err", 0),
                            step_time_s=result.get("step_time_s", 0), tokens_per_s=result.get("tokens_per_s", 0),
                            series=_extract_training_curve_from_stdout(output.stdout))
    return result
