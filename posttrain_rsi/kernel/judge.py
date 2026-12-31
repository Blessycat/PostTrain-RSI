# SPDX-License-Identifier: Apache-2.0
# Adapted from RedRSI-RL/core/controller.py (redai-studio, ad8ba7b) and HV-RSI.
# Separate verified and working progress, preserving HV-RSI's paired confirmations.
"""Pure promotion rules. The judge never launches a trial or writes a worktree."""
from __future__ import annotations

import math

from ..evaluation.evaluator import verify_receipt
from ..evaluation.metrics import MetricSet


def _gates(values):
    if (not isinstance(values, (list, tuple, set, frozenset))
            or any(not isinstance(v, str) or not v.strip() for v in values)):
        raise ValueError("expected named subgates")
    if len(set(values)) != len(values):
        raise ValueError("duplicate subgate")
    return set(values)


def baseline_certified(row, final_subgates):
    """Use the same named checks at baseline capture and on every resume."""
    passed = _gates(row.get("passed_subgates", ()))
    final = _gates(final_subgates)
    if not passed <= final:
        raise ValueError("baseline includes undeclared subgates")
    if type(row.get("final_accepted", True)) is not bool:
        raise ValueError("invalid subgate verdict")
    return passed == final and row.get("final_accepted", True)


class Judge:
    def __init__(self, metrics: MetricSet, *, eligible=None):
        self.metrics = metrics
        self.eligible = eligible

    def _complete(self, row, role, seen):
        try:
            verify_receipt(row, role, None)
        except ValueError:
            return False
        trial = row["details"]["trial_id"]
        if trial in seen or (self.eligible is not None and not self.eligible(row)):
            return False
        seen.add(trial)
        return True

    def review(self, full: dict, *, best: dict, parent: str, pairs: list,
               required: int, min_gain: float, baseline: dict | None = None,
               working: dict | None = None, required_subgates=(), final_subgates=(),
               allow_working=False, has_diff=True, reference_parent: str | None = None):
        """Return a serializable decision and, only on promotion, one actual measurement.

        A working commit can accumulate strictly new checks in an opt-in intermediate
        stage. It cannot replace a verified result, waive a repeat or lower the margin.
        """
        if (type(required) is not int or required < 0 or type(min_gain) not in (float, int)
                or not 0 <= min_gain < math.inf):
            raise ValueError("invalid confirmation policy")
        stage, final = _gates(required_subgates), _gates(final_subgates)
        if not stage <= final:
            raise ValueError("a stage cannot require undeclared subgates")
        evidence = dict(parent=parent, required_pairs=required, min_gain=min_gain, pairs=[])

        def hold(reason):
            return dict(evidence, status=reason), None

        if (not isinstance(best, dict) or not isinstance(best.get("details"), dict)
                or has_diff is not True or not isinstance(pairs, (list, tuple))):
            return hold("rejected")
        if baseline is None:
            baseline = best
        if reference_parent is None:
            reference_parent = parent
        elif reference_parent != parent:
            evidence["reference_parent"] = reference_parent
        seen = set()
        for prior in (baseline, best, working):
            if isinstance(prior, dict) and isinstance(prior.get("details"), dict):
                trial = prior["details"].get("trial_id")
                if isinstance(trial, str):
                    seen.add(trial)
        if not self._complete(full, "full", seen):
            return hold("rejected")
        if not parent or full["details"].get("parent") != parent:
            return hold("stale_parent")

        try:
            previous = _gates((best if working is None else working).get("passed_subgates", ()))
            passed = _gates(full.get("passed_subgates", ()))
        except (AttributeError, ValueError):
            return hold("rejected")
        if not (previous | stage) <= passed <= final:
            return hold("rejected")
        if final:
            if passed != final:
                if (allow_working is True and stage and previous < passed
                        and not pairs and full.get("final_accepted", False) is False):
                    # An explicitly intermediate stage may not have its final metric yet.
                    # Never substitute a synthetic score or accept a malformed supplied one.
                    if self.metrics.name in full or full.get("final_accepted") is not False:
                        try:
                            self.metrics.compute(full)
                        except ValueError:
                            return hold("rejected")
                    evidence["passed_subgates"] = sorted(passed)
                    return hold("working")
                return hold("rejected")
        if full.get("final_accepted", True) is not True:
            return hold("rejected")

        try:
            comparison = self.metrics.compare(baseline, best, full)
        except ValueError:
            return hold("rejected")
        threshold = 1 + min_gain
        winner = full
        evidence["initial_ratio"] = comparison["incremental_ratio"]
        if not all(type(value) in (int, float) and 0 < value < math.inf for value in
                   (comparison["relative_score"], comparison["incremental_ratio"])):
            return hold("rejected")
        if min(comparison["relative_score"], evidence["initial_ratio"]) <= threshold:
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
                if not self._complete(row, role, seen):
                    return hold("pair_rejected")
                if row["details"].get("parent") != (reference_parent if role == "reference" else parent):
                    return hold("stale_parent")
                if row["details"]["files"] != expected["details"].get("files"):
                    return hold("changed_files")
                if row.get("final_accepted", True) is not True:
                    return hold("pair_rejected")
                try:
                    if _gates(row.get("passed_subgates", ())) != final:
                        return hold("pair_rejected")
                except ValueError:
                    return hold("pair_rejected")
            if pair.get("failed") != []:
                return hold("pair_quality")
            repeat = pair["confirm"]
            try:
                ratio = self.metrics.compare(baseline, pair["reference"], repeat)["incremental_ratio"]
                repeated = self.metrics.compare(baseline, best, repeat)
            except ValueError:
                return hold("pair_rejected")
            record["ratio"] = ratio
            evidence["min_pair_ratio"] = min(ratio, evidence.get("min_pair_ratio", ratio))
            if not all(type(value) in (int, float) and threshold < value < math.inf
                       for value in (ratio, repeated["incremental_ratio"], repeated["relative_score"])):
                return hold("not_reproduced")
            if repeated["incremental_ratio"] < comparison["incremental_ratio"]:
                winner, comparison = repeat, repeated
        if len(pairs) < required:
            return hold("needs_pair")
        if len(pairs) != required:
            return hold("pair_rejected")
        return dict(evidence, status="promote", selected_trial=winner["details"]["trial_id"],
                    relative_score=comparison["relative_score"],
                    incremental_ratio=comparison["incremental_ratio"]), winner
