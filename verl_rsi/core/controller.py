"""Compatibility constructor. The only iteration loop lives in posttrain_rsi.kernel."""
from posttrain_rsi.agents.client import CodexClient, agent_config
from posttrain_rsi.kernel.controller import RSIController as Controller
from posttrain_rsi.tasks.rl_planning import validate_agent
from ..tasks import task_for


class RSIController:
    def __init__(self, run, cfg, checkpoint=None, *, client=None, task=None):
        self.engine = Controller(run, config=cfg)
        self.task = task if task is not None else task_for(cfg, run, client=client)
        self.resume = checkpoint is not None

    def run(self, pause_after=None, max_steps=None):
        return self.engine.run(self.task, resume=self.resume, pause_after=pause_after, max_steps=max_steps)
