# SPDX-License-Identifier: Apache-2.0
# Original work copyright RedRSI-RL contributors (redai-studio/RedRSI-RL, ad8ba7b).
# Modified for PostTrain-RSI: task-supplied pools, CPU operation and device-specific visibility.
"""Per-node resource descriptions and bounded-drain device allocation."""
from __future__ import annotations

import dataclasses
import math
import threading
import time
from dataclasses import dataclass, field
from typing import Any

VALID_GPU_COUNTS = (0, 1, 2, 4, 8, 16)
VALID_AFFINITIES = ("none", "nvlink_pair", "socket_quad", "full_node")


@dataclass
class ExecutionNamespace:
    """Isolated runtime environment `ns(v)` assigned to a scheduled DAG node."""

    slot_id: int
    gpu_ids: list[int]
    cuda_visible_devices: str
    master_port: int
    port_min: int
    port_max: int
    triton_cache_dir: str
    worktree_path: str

    def to_env_overrides(self, device="cuda") -> dict[str, str]:
        overrides = {
            "MASTER_PORT": str(self.master_port),
            "TRITON_CACHE_DIR": self.triton_cache_dir,
        }
        if self.gpu_ids:
            visibility = {"cuda": "CUDA_VISIBLE_DEVICES", "npu": "ASCEND_RT_VISIBLE_DEVICES"}
            if device not in visibility:
                raise ValueError(f"Unknown device type {device!r}")
            overrides[visibility[device]] = self.cuda_visible_devices
        return overrides

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


@dataclass
class ResourceTuple:
    """Formal node resource specification `(g(v), tau_aff(v), m_peak(v), d_hat(v), ns(v), Delta_files(v))`."""

    gpus: int = 0
    affinity: str = "none"
    mem_gb: float = 4.0
    est_duration_s: float = 2.0
    timeout_s: int = 180
    scope_globs: list[str] = field(default_factory=list)
    modified_files: list[str] = field(default_factory=list)
    namespace: ExecutionNamespace | None = None

    def validate(self) -> None:
        if type(self.gpus) is not int or self.gpus not in VALID_GPU_COUNTS:
            raise ValueError(f"Invalid GPU cardinality g(v)={self.gpus}; expected {VALID_GPU_COUNTS}")
        if type(self.timeout_s) is not int or self.timeout_s <= 0:
            raise ValueError("timeout_s must be a positive integer")
        if not all(math.isfinite(v) and v >= 0 for v in (self.mem_gb, self.est_duration_s)):
            raise ValueError("mem_gb and est_duration_s must be finite and nonnegative")
        if self.affinity not in VALID_AFFINITIES:
            raise ValueError(f"Invalid affinity tau_aff(v)={self.affinity!r}; expected {VALID_AFFINITIES}")


class BuddyGPUAllocator:
    """Allocate aligned blocks in user-supplied device order and prioritize full-node jobs."""

    def __init__(self, gpu_pool: list[int] | None = None, drain_budget_s: float = 0.25) -> None:
        self.gpu_pool = list(gpu_pool or ())
        if (any(type(g) is not int or g < 0 for g in self.gpu_pool)
                or len(set(self.gpu_pool)) != len(self.gpu_pool)):
            raise ValueError("Expected distinct physical GPU IDs")
        self.total_gpus = len(self.gpu_pool)
        self.drain_budget_s = drain_budget_s
        self._lock = threading.Lock()
        self._in_use: set[int] = set()
        self._gang_waiting_since: float | None = None
        self._gang_wait_accum_s: float = 0.0
        self._frag_samples: list[float] = []

    def _candidate_blocks(self, count: int, affinity: str) -> list[list[int]]:
        """Generate topology-aligned buddy blocks of size `effective_count`."""
        eff = count
        if eff <= 0:
            return [[]]

        blocks: list[list[int]] = []
        step = eff if affinity in ("nvlink_pair", "socket_quad", "full_node") else 1
        for start in range(0, self.total_gpus - eff + 1, step):
            blocks.append(self.gpu_pool[start : start + eff])
        return blocks

    def try_acquire(self, gpus: int, affinity: str) -> list[int] | None:
        """Attempt to allocate a topology-aligned GPU buddy slice."""
        if type(gpus) is not int or gpus < 0 or affinity not in VALID_AFFINITIES:
            raise ValueError("Invalid device request")
        if gpus == 0:
            return []

        if gpus > self.total_gpus:
            raise ValueError(f"Requested {gpus} GPUs, but the pool has {self.total_gpus}")
        eff = self.total_gpus if affinity == "full_node" else gpus
        is_full_gang = eff == self.total_gpus

        with self._lock:
            now = time.monotonic()
            # Bounded-drain barrier: if a full-node task has waited past drain_budget_s,
            # prevent smaller sub-slices from starving the full-node gang barrier.
            if not is_full_gang and self._gang_waiting_since is not None:
                if (now - self._gang_waiting_since) >= self.drain_budget_s:
                    return None

            free_count = self.total_gpus - len(self._in_use)
            for block in self._candidate_blocks(eff, affinity):
                if all(g not in self._in_use for g in block):
                    for g in block:
                        self._in_use.add(g)
                    if is_full_gang and self._gang_waiting_since is not None:
                        self._gang_wait_accum_s += now - self._gang_waiting_since
                        self._gang_waiting_since = None
                    self._frag_samples.append(0.0)
                    return block

            # Could not allocate: check if external buddy fragmentation occurred
            if free_count >= eff:
                self._frag_samples.append(round((free_count - eff + 1) / max(self.total_gpus, 1), 4))
            elif 0 < free_count < eff:
                self._frag_samples.append(round(free_count / max(self.total_gpus, 1) * 0.5, 4))

            if is_full_gang and self._gang_waiting_since is None:
                self._gang_waiting_since = now
            return None

    def release(self, gpu_ids: list[int]) -> None:
        with self._lock:
            for g in gpu_ids:
                self._in_use.discard(g)

    def metrics(self) -> tuple[float, float]:
        with self._lock:
            frag = (
                sum(self._frag_samples) / len(self._frag_samples)
                if self._frag_samples
                else 0.0
            )
            return round(self._gang_wait_accum_s, 4), round(frag, 4)
