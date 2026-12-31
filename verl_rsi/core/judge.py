"""Pure promotion rules. Scores are positive and comparable to the immutable baseline."""
from __future__ import annotations

import math
import re


def _positive(value):
    return type(value) in (float, int) and math.isfinite(value) and value > 0


def _complete(row, role, seen):
    if not isinstance(row, dict) or not isinstance(row.get("details"), dict):
        return False
    details = row["details"]
    trial = details.get("trial_id")
    if (row.get("accepted") is not True or row.get("smoke_ok") is not True
            or row.get("parity_ok") is not True or row.get("rung") != "full"
            or type(row.get("returncode")) is not int or row["returncode"] != 0
            or details.get("failed") != []
            or not isinstance(details.get("files"), dict) or not _positive(row.get("primary_score"))
            or not isinstance(trial, str) or not re.fullmatch(role + "-[a-zA-Z0-9_-]{1,64}", trial)
            or trial in seen):
        return False
    seen.add(trial)
    return True


def decide(full: dict, *, best: dict, parent: str, pairs: list, required: int, min_gain: float):
    """Return a serializable decision and, only on promotion, one actual measurement.

    Every full window must be accepted by the task. A requested repeat must beat both
    the previous recorded score and its fresh incumbent by the requested margin.
    """
    if (type(required) is not int or required < 0 or type(min_gain) not in (float, int)
            or not math.isfinite(min_gain) or min_gain < 0):
        raise ValueError("invalid confirmation policy")
    evidence = dict(parent=parent, required_pairs=required, min_gain=min_gain, pairs=[])

    def hold(reason):
        return dict(evidence, status=reason), None

    seen = set()
    previous = best.get("primary_score") if isinstance(best, dict) else None
    if not _positive(previous) or not isinstance(best.get("details"), dict) or not _complete(full, "full", seen):
        return hold("rejected")
    if not parent or full["details"].get("parent") != parent:
        return hold("stale_parent")
    threshold = 1 + min_gain
    winner = full
    evidence["initial_ratio"] = full["primary_score"] / previous
    if evidence["initial_ratio"] <= threshold:
        return hold("below_margin")
    for pair in pairs:
        order = pair.get("order") if isinstance(pair, dict) else None
        if not isinstance(order, list) or any(role not in ("reference", "confirm") for role in order):
            return hold("pair_rejected")
        record = {"order": order, "failed": pair.get("failed", [])}
        evidence["pairs"].append(record)
        for role in order:
            arm = pair.get(role)
            if not isinstance(arm, dict) or not isinstance(arm.get("details"), dict):
                return hold("pair_rejected")
            record[role] = arm["details"].get("trial_id")
        if sorted(order) != ["confirm", "reference"]:
            return hold("pair_rejected")
        for role, expected in (("reference", best), ("confirm", full)):
            row = pair[role]
            if not _complete(row, role, seen):
                return hold("pair_rejected")
            if row["details"].get("parent") != parent:
                return hold("stale_parent")
            if row["details"]["files"] != expected["details"].get("files"):
                return hold("changed_files")
        if pair.get("failed") != []:
            return hold("pair_quality")
        repeat = pair["confirm"]
        ratio = repeat["primary_score"] / pair["reference"]["primary_score"]
        record["ratio"] = ratio
        evidence["min_pair_ratio"] = min(ratio, evidence.get("min_pair_ratio", ratio))
        if ratio <= threshold or repeat["primary_score"] / previous <= threshold:
            return hold("not_reproduced")
        if repeat["primary_score"] < winner["primary_score"]:
            winner = repeat
    if len(pairs) < required:
        return hold("needs_pair")
    if len(pairs) != required:
        return hold("pair_rejected")
    return dict(evidence, status="promote", selected_trial=winner["details"]["trial_id"],
                incremental_ratio=winner["primary_score"] / previous), winner
