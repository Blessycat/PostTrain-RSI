# SPDX-License-Identifier: Apache-2.0
# Adapted from the Auto-Gate in RedRSI-RL/core/redrsi_cli.py (ad8ba7b).
# Bind explicit measurement fields instead of guessing which timer or rate to optimize.
"""Compare fixed training windows, including quality on the warmup prefix."""
from __future__ import annotations

import ast
import json
import math
import re

from .evaluator import _unique


def violations(limits, reference, actual):
    failed = []
    for key, rule in limits.items():
        value = actual[key]
        base = reference[key]
        if (value < rule.get("min", -math.inf) or value > rule.get("max", math.inf)
                or abs(base - value) > rule.get("max_abs_delta", math.inf)
                or ("max_rel_delta" in rule and abs(base - value) > abs(base) * rule["max_rel_delta"])
                or base - value > rule.get("max_drop", math.inf)):
            failed.append(key)
    return failed


def compare(rules, reference, measured):
    # Reference and confirmation use the same checks as the initial comparison.
    if "curve" not in measured:
        return violations(rules, reference["observations"], measured["observations"])
    failures = []
    for base, row in zip(reference["curve"], measured["curve"], strict=True):
        failures.extend(violations(rules, base, row))
    return sorted(set(failures))


def _fields(text):
    # Some trainers emit Python numeric dicts with single-quoted keys.
    try:
        data = json.loads(text, object_pairs_hook=_unique)
    except json.JSONDecodeError:
        try:
            obj = ast.parse(text, mode="eval").body
            if not isinstance(obj, ast.Dict):
                raise ValueError("expected a step mapping")
            data = _unique((ast.literal_eval(k), ast.literal_eval(v)) for k, v in zip(obj.keys, obj.values))
        except (SyntaxError, TypeError) as exc:
            raise ValueError("invalid step record") from exc
    if not isinstance(data, dict):
        raise ValueError("expected a step mapping")
    return data


def summarize(text, config):
    window = config["measurement"]["window"]
    count = window["steps"]
    objective = config["metric"]["name"]
    rates = ("numerator" in window)
    inputs = [window["numerator"], window["denominator"]] if rates else [objective]
    required = set(inputs) | config["constraints"].keys()
    steps, seen = {}, set()
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("GATE_METRIC "):
            raise ValueError("cannot mix a summary score with step measurements")
        if line.startswith("GATE_CURVE "):
            data = _fields(line[len("GATE_CURVE "):])
            step = data.pop("step", None)
            kind = "curve"
        elif match := re.search(r"=>\s*(step|rollout|perf)\s+(\d+)\s*:\s*(.*)$", line):
            kind, index, record = match.groups()
            step = int(index)
            data = _fields(record)
            if "step" in data and data.pop("step") != step:
                raise ValueError("conflicting step numbers")
        else:
            continue
        if type(step) is not int or not 1 <= step <= count or (kind, step) in seen:
            raise ValueError("invalid or duplicate training step")
        seen.add((kind, step))
        row = steps.setdefault(step, {})
        for key in required & data.keys():
            value = data[key]
            if key in row or type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError(f"duplicate or invalid field {key} at step {step}")
            row[key] = value
        if any(data.get(flag, True) is not True for flag in ("accepted", "parity_ok", "smoke_ok")):
            raise ValueError(f"trainer rejected step {step}")
    if len(steps) != count or any(row.keys() != required for row in steps.values()):
        raise ValueError("missing steps or fields in measurement window")
    curve = [steps[i] for i in range(1, count + 1)]
    if any(row[key] <= 0 for key in inputs for row in curve):
        raise ValueError("non-positive performance measurement")
    measured = curve[window["warmup"]:]
    values = {key: math.fsum(row[key] for row in measured) / len(measured)
              for key in config["constraints"]}
    total = math.fsum(row[inputs[0]] for row in measured)
    divisor = math.fsum(row[inputs[1]] for row in measured) if rates else len(measured)
    values[objective] = total / divisor
    if not math.isfinite(values[objective]) or values[objective] <= 0:
        raise ValueError("invalid aggregate objective")
    return dict(curve=curve, observations=values)
