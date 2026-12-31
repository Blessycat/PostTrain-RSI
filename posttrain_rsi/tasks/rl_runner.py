"""Prepare isolated RL campaigns. No upstream checkout or runtime import is needed."""
from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import shutil
import sys
import tempfile

from ..adapters import DEFAULT, binding, resolve, scopes
from verl_rsi.devices import validate_npus
from ..kernel.controller import RSIController
from ..execution.checkout import prepare_target
from .rl import build_rl_task, workflow_builder
from .rl_planning import validate_agent
from verl_rsi.core.metrics_schema import build_metrics_schema, save_metrics_schema
from ..kernel.storage import dump, locked
from ..workflows.yaml_lite import save_yaml_file
from .rl_gates import execute_single_gate
from .rl_worker import git, read_knobs

RESOURCES = Path(__file__).resolve().parents[2] / "verl_rsi" / "resources"


def select(args):
    adapter = resolve(getattr(args, "adapter", DEFAULT))
    args.repo = (getattr(args, "repo", None) or args.verl).resolve()
    if adapter.name == DEFAULT:
        args.verl = args.repo  # legacy preflight and quickstart
    if args.rollout_backend is None:
        args.rollout_backend = next(iter(adapter.rollouts))
    if args.rollout_backend not in adapter.rollouts:
        raise ValueError(f"unsupported rollout backend for {adapter.name}")
    for key in ("paired_sampling", "profile_base", "npu_graph", "npu_resident", "npu_fast_poll", "adapter_config"):
        if getattr(args, key, None) and key not in adapter.supported_flags:
            raise ValueError(f"unsupported option for {adapter.name}: {key}")
    if getattr(args, "adapter_config", None) is not None:
        args.adapter_config = args.adapter_config.resolve()
        if not args.adapter_config.is_file():
            raise ValueError("adapter configuration must be an existing file")
    return adapter


def profile(cfg, run):
    """Freeze the launch graph independently of any future plan response."""
    save_yaml_file(run / "profile.yaml", workflow_builder(cfg).workflow())


def reference_indexes(args):
    """Pin explicit external dependencies without copying their content into a campaign."""
    indexes = {}
    for kind in ("skill", "knowledge"):
        source = getattr(args, kind + "_index", None)
        if source is None:
            continue
        if args.agent not in ("cli", "openai", "anthropic"):
            raise ValueError("external indexes require a model-driven agent")
        from ..agents.memory import read_index
        raw, _ = read_index(source, kind)
        indexes[kind] = {"path": str(source.resolve()), "sha256": hashlib.sha256(raw).hexdigest()}
    return indexes


def prepare(args, policy, *, simulation=False):
    adapter = select(args)
    repo = args.repo
    if not (repo / ".git").exists():
        raise ValueError("expected a Git checkout at --repo")
    if simulation and adapter.name != DEFAULT:
        raise ValueError("simulation is restricted to the built-in fixture")
    if (repo / ".hv-rsi-simulation").exists() != simulation:
        raise ValueError("Quick Start fixtures can only run inside the offline simulation")
    if args.out.is_relative_to(repo):
        raise ValueError("--out must be outside the target checkout")
    if git(repo, "status", "--porcelain"):
        raise ValueError("target tree is dirty. Commit your changes first or use a clean checkout.")
    if args.timeout < 1 or args.rounds < 1:
        raise ValueError("timeout and rounds must be positive")
    probe_steps = args.probe_steps if args.probe_steps is not None else policy.steps
    if not policy.warmup < probe_steps <= policy.steps:
        raise ValueError("need warmup < probe-steps <= steps")
    if not math.isfinite(args.probe_min_speedup) or args.probe_min_speedup < 0:
        raise ValueError("probe-min-speedup must be finite and nonnegative")
    if args.agent not in ("cli", "openai", "anthropic") and args.allow_source_edits:
        raise ValueError("source edits require an explicit coding agent")
    if getattr(args, "agent_stages", False) and args.agent in ("grid", "search"):
        raise ValueError("--agent-stages requires a model-driven agent")
    for script in args.check:
        if not script.is_file() or script.suffix not in (".sh", ".py"):
            raise ValueError("each --check must be a trusted .sh or .py file")
    base = git(repo, "rev-parse", "HEAD").strip()
    devices = dict(device="cuda", gpus=args.gpus)
    if args.npus is not None:
        validate_npus(args.npus)
        devices = dict(device="npu", npus=args.npus)
    setup = adapter.setup(args, policy)
    metadata = adapter.metadata({"format_version": 3, "rollout_backend": args.rollout_backend})
    cfg = dict(format_version=3, **metadata, **devices, base=base, policy=asdict(policy), inputs=setup.inputs,
               workload=setup.workload,
               timeout=args.timeout, probe_steps=probe_steps, probe_min_speedup=args.probe_min_speedup,
               direct_full_at=getattr(args, "direct_full_at", None),
               confirm_pairs=getattr(args, "confirm_pairs", 0), min_gain=getattr(args, "min_gain", 0.0),
               rounds=args.rounds, goal=args.goal, adaptive=args.adaptive, evolve=not args.fixed_workflow,
               agent=args.agent, model=args.model, allow_source_edits=args.allow_source_edits, checks={})
    if getattr(args, "agent_stages", False):
        cfg["agent_stages"] = True
    indexes = reference_indexes(args)
    if indexes:
        cfg["indexes"] = indexes
    reserved = {"simulation", "checks", "switch_search", "agent_stages", "indexes"}
    if setup.options.keys() & (cfg.keys() | reserved):
        raise ValueError("adapter options may not override campaign policy")
    cfg.update(setup.options)
    adapter.validate_repo(repo, cfg)
    branches = scopes(cfg)
    if cfg["agent"] == "search":
        spaces = [(i, b) for i, b in enumerate(branches) if b.switches]
        if len(spaces) != 1:
            raise ValueError("search needs explicitly enabled binary switches in one adapter scope")
        index, branch = spaces[0]
        knobs = read_knobs(repo, cfg)
        initial = {key: int(knobs[branch.knobs[key][0]]) for key in branch.switches}
        cfg["switch_search"] = dict(branch=index, initial=initial)
    if cfg["agent"] == "grid":
        if not any(b.grid is not None for b in branches):
            raise ValueError("this adapter does not provide fixed grid proposals")
        if any(b.grid is None for b in branches):
            cfg.update(adaptive=False, evolve=False)
    if simulation:
        cfg.update(simulation=True, agent="demo", model="offline-rules")
    elif args.command == "run":
        cfg["model"] = validate_agent(cfg)

    args.out.mkdir(parents=True, exist_ok=True)
    run = Path(tempfile.mkdtemp(dir=args.out, prefix="demo-" if simulation else "hv-"))
    print(f"Run directory: {run}", file=sys.stderr, flush=True)
    prepare_target(repo, run, expected=base)
    (run / "trials").mkdir()
    (run / "checks").mkdir()
    for i, script in enumerate(args.check):
        name = f"{i:02d}_{script.name}"
        shutil.copyfile(script, run / "checks" / name)
        cfg["checks"][name] = hashlib.sha256((run / "checks" / name).read_bytes()).hexdigest()
    dump(run / "adapter.json", cfg)
    schema = build_metrics_schema(task_type="rl")
    tolerances = {"train/loss": policy.loss_tol, "reward/mean": policy.reward_drop, "train/kl": policy.kl_tol}
    for item in schema["metrics"]:
        if item["key"] in tolerances:
            item["parity_tol"] = tolerances[item["key"]]
    save_metrics_schema(run, schema)
    profile(cfg, run)
    return run, cfg


def launch(args, policy):
    run, cfg = prepare(args, policy)
    if args.command == "baseline":
        with locked(run / ".run.lock"):
            result = execute_single_gate(run, run / "target", cfg)
            dump(run / "state.json", dict(status="completed" if result["accepted"] else "failed",
                                          baseline_metrics=result))
            from verl_rsi.report import refresh_report
            refresh_report(run)
            if not result["accepted"]:
                raise RuntimeError("baseline failed: " + (result.get("stderr") or str(result["details"])))
            return dict(**binding(cfg).metadata(cfg), run=str(run), device=cfg["device"],
                        tokens_per_s=result["tokens_per_s"], per_device_tps=result["details"]["per_device_tps"],
                        step_time_s=result["step_time_s"], warnings=result["details"]["warnings"],
                        phase_seconds=result["details"]["phase_seconds"])
    task = build_rl_task(cfg, run)
    return RSIController(run, config=cfg).run(task, pause_after=args.pause_after)


def resume(run, rounds=None):
    """Resume at a durable round boundary without re-running the original baseline."""
    with locked(run / ".run.lock"):
        checkpoint = json.loads((run / "checkpoint.json").read_text())
        cfg = json.loads((run / "adapter.json").read_text())
        if cfg.get("simulation"):
            raise ValueError("Quick Start is a fixed offline exercise. Run quickstart again to replay it.")
        pending = (run / ".pending-round.json").is_file()
        if cfg["agent"] == "grid" and (not pending or rounds not in (None, 1)):
            raise ValueError("grid has one fixed round and cannot resume. Start a new run.")
        if cfg != checkpoint.get("config") or cfg.get("format_version") not in (2, 3):
            raise ValueError("experiment configuration differs from checkpoint")
        adapter = binding(cfg)
        adapter.validate_inputs(cfg["inputs"])
        adapter.validate_repo(run / "target", cfg)
        if cfg.get("device") == "npu":
            validate_npus(cfg["npus"])
        validate_agent(cfg)
        budget = rounds if rounds is not None else checkpoint["state"]["max_steps"]
        if not pending and budget <= checkpoint["state"]["current_step"]:
            raise ValueError("use --rounds to set a larger total round budget")
        # Leave the original adapter.json immutable. A resumed budget belongs to the checkpoint.
    task = build_rl_task(cfg, run)
    return RSIController(run, config=cfg).run(task, resume=True, max_steps=budget)
