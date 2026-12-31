"""Compatibility for the original RL gate and the process runner used by profiling."""
from posttrain_rsi.runtimes.process import ProcessRuntime
from posttrain_rsi.tasks.rl_gates import (
    PACKAGE_ROOT, _extract_training_curve_from_stdout, _parse, _persist_training_curve, execute_single_gate,
)

_invoke = ProcessRuntime.run

__all__ = ["PACKAGE_ROOT", "execute_single_gate", "_extract_training_curve_from_stdout",
           "_invoke", "_parse", "_persist_training_curve"]
