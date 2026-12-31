# SPDX-License-Identifier: Apache-2.0
# Based on the goal-to-gate path of RedRSI-RL. Generation has no workspace write role.
"""Build one reviewable measurement script before any baseline or search."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from ..evaluation.evaluator import _unique


def stage_gate(run: Path, cfg, client):
    spec = cfg["measurement"]
    if spec["mode"] == "cmd":
        return None
    generated = spec["mode"] == "goal"
    if generated:
        prompt = (
            "Design a Python 3 measurement gate for the checked-out project. Read only. "
            "Do not run training, write files or assume measurements. Return ONLY JSON "
            'of the form {"python":"..."} containing complete Python source. '
            "Use the candidate checkout (argv[1], also cwd) and rung (argv[2], probe or full). "
            "Write logs only to RSI_TRIAL_DIR. Run an actual measurement, enforce the goal's "
            "quality criteria, fail closed on missing data, and on success emit one stdout line "
            'GATE_METRIC {"accepted":true, "<objective>":number, ...} with positive raw objective '
            "and every constrained value. Do not use mock data, change the workload or score a ratio. "
            'If the measurement cannot be established, return {"error":"reason"}.\n'
            f"Goal: {cfg['goal']}\nRule: {cfg['rule']}\n"
            f"Objective: {json.dumps(cfg['metric'])}\nConstraints: {json.dumps(cfg['constraints'])}"
        )
        response = client.complete(prompt, agent_id="gate_author", cwd=run / "target",
                                   write_access=False, include_history=False, timeout_s=cfg["timeout"])
        body = json.loads(response.content, object_pairs_hook=_unique)
        if not isinstance(body, dict) or set(body) != {"python"} or not isinstance(body["python"], str):
            raise ValueError("agent could not build an executable gate, provide eval.gate")
        raw = body["python"].encode()
        name = "gate.py"
        if len(raw) > 256 * 1024 or b"GATE_METRIC" not in raw:
            raise ValueError("expected a bounded Python gate emitting GATE_METRIC")
        try:
            compile(raw, name, "exec")
        except SyntaxError as exc:
            raise ValueError("generated gate contains invalid Python") from exc
    else:
        path = Path(spec["source"])
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != spec["sha256"]:
            raise RuntimeError("gate changed during preparation")
        name = "gate" + path.suffix
    root = run / "gates"
    root.mkdir(mode=0o700)
    staged = root / name
    with staged.open("xb") as fp:
        fp.write(raw)
    staged.chmod(0o400)
    cfg["measurement"] = dict(mode="goal" if generated else "gate", file=name,
                              sha256=hashlib.sha256(raw).hexdigest())
    return staged
