"""Two-stage local example: shrink a fixed JSON document without losing information.

Run from the repository root with python -m examples.staged_task. Pass --out DIR
to retain a new directory containing the source fixture, receipts and final patch.
Only Python's standard library and a local Git executable are needed. The planner
is deterministic. This measures UTF-8 bytes, not model or training performance.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import tempfile

from posttrain_rsi import Evaluator, LoopPolicy, MetricSet, RSIController, Scope, TaskBuilder


DOCUMENT = {"name": "雨量", "unit": "毫米", "stations": ["北京", "上海", "深圳"], "readings": [1, 4, 7]}
SETTINGS = "encoder.json"
STAGES = (
    {"id": "unicode", "required_subgates": ["decode"]},
    {"id": "compact", "required_subgates": ["decode", "lossless"]},
)


def git(repo: Path, *args: str) -> str:
    return subprocess.check_output(
        ["git", "-C", str(repo), "-c", "core.hooksPath=/dev/null", "-c", "commit.gpgSign=false", *args],
        text=True,
    ).strip()


def encode(repo: Path) -> bytes:
    options = json.loads((repo / SETTINGS).read_text(encoding="utf-8"))
    if set(options) != {"ensure_ascii", "indented"} or any(type(v) is not bool for v in options.values()):
        raise ValueError("unexpected encoder settings")
    layout = {"indent": 2} if options["indented"] else {"separators": (",", ":")}
    return json.dumps(DOCUMENT, ensure_ascii=options["ensure_ascii"], **layout).encode("utf-8")


class EncodingPlan:
    """The first edit must survive the pause for both changes to reach the final output."""

    def propose(self, context):
        key = {"unicode": "ensure_ascii", "compact": "indented"}[context.stage["id"]]
        return {"plan_response": key}

    def explore(self, context, plan_response):
        path = context.worktree / SETTINGS
        options = json.loads(path.read_text(encoding="utf-8"))
        options[plan_response] = False
        path.write_text(json.dumps(options) + "\n", encoding="utf-8")
        return {"summary": f"Disabled {plan_response}"}

    def allowed(self, node, changed):
        return changed == [SETTINGS]


class EncodedSize(Evaluator):
    def __init__(self):
        super().__init__(MetricSet("output_bytes", "min", "bytes"))

    def evaluate(self, run, repo, *, probe=False, namespace=None, phase=None, required_subgates=()):
        role = "baseline" if namespace is None else "probe" if probe else phase or "full"
        trial = Path(tempfile.mkdtemp(prefix=f"{role}-", dir=run / "trials"))
        payload = trial / "output.json"
        payload.write_bytes(encode(repo))
        passed = []
        if "decode" in required_subgates:
            decoded = json.loads(payload.read_bytes())
            passed.append("decode")
            if ("lossless" in required_subgates
                    and json.dumps(decoded, sort_keys=True) == json.dumps(DOCUMENT, sort_keys=True)):
                passed.append("lossless")
        failed = sorted(set(required_subgates) - set(passed))
        final = set(passed) == set(STAGES[-1]["required_subgates"])
        result = dict(
            accepted=not failed, passed_subgates=passed, final_accepted=final,
            rung="probe" if probe else "full", returncode=int(bool(failed)),
            details=dict(trial_id=trial.name, parent=git(repo, "rev-parse", "HEAD"),
                         files=self.fingerprints(repo, [SETTINGS]), failed=failed),
        )
        # The initial size is a reference only. The first stage gives no score.
        # When comparing versions the kernel runs both arms with every check enabled.
        if role == "baseline" or final:
            result["output_bytes"] = payload.stat().st_size
        (trial / "result.json").write_text(json.dumps(result) + "\n", encoding="utf-8")
        return result


def task():
    plan = EncodingPlan()
    return TaskBuilder((Scope(0, "JSON encoder", (SETTINGS,)),)).build(
        label="json-size", goal="Reduce output bytes and preserve every field",
        loop=LoopPolicy(max_steps=2, confirm_pairs=1), planner=plan, explorer=plan,
        evaluator=EncodedSize(), stages=STAGES, allow_working=True,
    )


def run_example(root: Path) -> dict:
    source, run = root / "source", root / "run"
    source.mkdir()
    git(source, "init", "-q")
    (source / SETTINGS).write_text('{"ensure_ascii": true, "indented": true}\n', encoding="utf-8")
    git(source, "add", SETTINGS)
    git(source, "-c", "user.name=Example", "-c", "user.email=example@localhost", "commit", "-qm", "Input")

    first = RSIController(run).run(task(), repo=source, pause_after=1)
    if first["status"] != "paused" or first["verified_best"] or first["patch"]:
        raise RuntimeError("the intermediate version must remain unverified")
    finished = RSIController(run).run(task(), resume=True)
    if not finished["improved"] or not finished["verified_best"]:
        raise RuntimeError("the final version did not pass verification")
    steps = [json.loads(line) for line in (run / "steps.jsonl").read_text(encoding="utf-8").splitlines()]
    before, after = len(encode(source)), len(encode(run / "target"))
    return dict(task="JSON encoding", unit="UTF-8 bytes", baseline=before, verified=after,
                bytes_saved=before - after, decisions=[r["decision"]["status"] for r in steps],
                confirmation_pairs=len(steps[-1]["decision"]["pairs"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="Create this new directory and retain all evidence there")
    args = parser.parse_args()
    if args.out is None:
        with tempfile.TemporaryDirectory() as directory:
            result = run_example(Path(directory).resolve())
    else:
        try:
            args.out.mkdir(parents=True, exist_ok=False)
        except FileExistsError:
            parser.error("--out must identify a new directory")
        result = run_example(args.out.resolve())
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
