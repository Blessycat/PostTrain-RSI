"""Compatibility names and constructor defaults for historical direct callers."""
from posttrain_rsi.execution.resources import (
    BuddyGPUAllocator as Allocator, ExecutionNamespace, ResourceTuple,
    VALID_AFFINITIES, VALID_GPU_COUNTS,
)
from posttrain_rsi.execution.workspace import Workspace
from posttrain_rsi.workflows.scheduler import (
    DAGNode, NodeExecutorFn, Scheduler, SchedulerTelemetry, VALID_NODE_TYPES,
)
from .._compat import LEGACY_SETTINGS


class BuddyGPUAllocator(Allocator):
    def __init__(self, gpu_pool=None, drain_budget_s=0.25):
        super().__init__(list(range(8)) if gpu_pool is None else gpu_pool, drain_budget_s)


class WorktreeMVCC(Workspace):
    def __init__(self, target_repo, worktree_root, *, settings_files=None):
        defaults = LEGACY_SETTINGS if settings_files is None else settings_files
        super().__init__(target_repo, worktree_root, settings_files=defaults)


class DAGResourceScheduler(Scheduler):
    def __init__(self, *, gpu_pool=None, settings_files=None, **kwargs):
        super().__init__(gpu_pool=list(range(8)) if gpu_pool is None else gpu_pool,
                         settings_files=LEGACY_SETTINGS if settings_files is None else settings_files,
                         **kwargs)
