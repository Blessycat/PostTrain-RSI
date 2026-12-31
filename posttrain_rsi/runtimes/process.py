# SPDX-License-Identifier: Apache-2.0
# Adapted from redai-studio/RedRSI-RL evaluation/gate_runner.py and HV-RSI.
# PostTrain-RSI isolates process execution from evaluation and task-specific parsing.
"""Run an explicit worker command in a private process group."""
from __future__ import annotations

import math
import os
import signal
import subprocess
from pathlib import Path
from typing import Protocol


class Runtime(Protocol):
    def run(self, command: list[str], env: dict[str, str], timeout: float,
            cwd: Path) -> tuple[int, str, str]: ...


class ProcessRuntime:
    @staticmethod
    def run(command, env, timeout, cwd):
        """Reap children on timeout, cancellation and normal exit."""
        if type(timeout) not in (int, float) or not 0 < timeout < math.inf:
            raise ValueError("a gate needs a positive finite timeout")
        proc = subprocess.Popen(command, env=env, cwd=cwd, stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE, text=True, errors="replace",
                                start_new_session=True)
        try:
            stdout, stderr = proc.communicate(timeout=timeout)
            return proc.returncode, stdout, stderr
        except subprocess.TimeoutExpired:
            return 124, "", f"Gate timed out after {timeout}s"
        finally:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            if proc.poll() is None:
                proc.communicate(timeout=5)
