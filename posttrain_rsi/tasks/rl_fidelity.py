"""Choose whether a single configuration needs a separate screening process."""
from __future__ import annotations


def plan_fidelity(cfg: dict, baseline: dict, branches: int) -> dict:
    threshold = cfg.get("direct_full_at")
    ratio = baseline.get("details", {}).get("timing", {}).get("estimated_probe_ratio")
    if cfg.get("probe_steps") is not None and cfg["probe_steps"] == cfg.get("policy", {}).get("steps"):
        ratio = 1.0
    route = "staged"
    if threshold is None:
        reason = "default"
    elif branches != 1:
        reason = "branch_ranking"
    elif cfg.get("allow_source_edits") or cfg.get("checks") or cfg.get("probe_min_speedup"):
        reason = "required_probe"
    elif type(ratio) not in (float, int) or not 0 < ratio <= 1:
        reason, ratio = "unknown_cost", None
    elif ratio < threshold:
        reason = "cheaper_screen"
    else:
        route, reason = "direct", "expensive_screen"
    return dict(route=route, reason=reason, estimated_probe_ratio=ratio, threshold=threshold)
