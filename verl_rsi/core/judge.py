"""Compatibility for the legacy RL judgement API."""
from posttrain_rsi.evaluation.metrics import MetricSet
from posttrain_rsi.kernel.judge import Judge
from posttrain_rsi.tasks.rl_gates import quality_passed


def decide(full: dict, *, best: dict, parent: str, pairs: list, required: int, min_gain: float):
    judge = Judge(MetricSet(), eligible=quality_passed)
    return judge.review(full, best=best, parent=parent, pairs=pairs, required=required, min_gain=min_gain)
