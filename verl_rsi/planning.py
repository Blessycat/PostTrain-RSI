# SPDX-License-Identifier: Apache-2.0
"""Legacy function signatures backed by PostTrain-RSI planning nodes."""
from types import SimpleNamespace

from posttrain_rsi.tasks.rl_planning import RLExplorer, RLPlanner, branch_for, observations

__all__ = ["plan", "explore", "check_scope", "observations"]


def plan(client, memory, cfg, target, step, best, recent, timeout_s, *, proposal=None):
    node = SimpleNamespace(id="plan_root", resources=SimpleNamespace(timeout_s=timeout_s))
    context = SimpleNamespace(client=client, node=node, worktree=target, memory=memory,
                              step=step, best=best, recent=recent, proposal=proposal)
    return RLPlanner(cfg).propose(context)


def explore(client, cfg, node, worktree, step, plan_response):
    if not node.resources.scope_globs:
        # Old callers did not declare scopes. Preserve settings access only.
        resources = SimpleNamespace(timeout_s=node.resources.timeout_s,
                                    scope_globs=[branch_for(cfg, node.id).filename])
        node = SimpleNamespace(id=node.id, type=node.type, role=node.role, resources=resources)
    context = SimpleNamespace(client=client, node=node, worktree=worktree, step=step)
    return RLExplorer(cfg).explore(context, plan_response)


def check_scope(cfg, branch, modified):
    try:
        spec = branch_for(cfg, branch)
    except ValueError:
        return False
    globs = [spec.filename, *(d + "**/*.py" for d in spec.source_dirs)]
    node = SimpleNamespace(id=branch, resources=SimpleNamespace(scope_globs=globs))
    return RLExplorer(cfg).allowed(node, modified)
