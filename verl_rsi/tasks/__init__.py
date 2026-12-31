"""Legacy task selection for the 0.5 controller entry point."""


def task_for(cfg, run, *, client=None):
    if cfg.get("task", "rl") == "rl":
        from .rl import build_rl_task
        return build_rl_task(cfg, run, client=client)
    raise ValueError("unsupported optimization task")
