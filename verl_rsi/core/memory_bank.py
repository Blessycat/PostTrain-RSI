"""Preserve the historical default archive only for legacy callers."""
from posttrain_rsi.agents.memory import MemoryBank as _MemoryBank
from .._compat import LEGACY_ENGINES, REFERENCES


class MemoryBank(_MemoryBank):
    def __init__(self, *args, references=REFERENCES, engines=LEGACY_ENGINES, **kwargs):
        super().__init__(*args, references=references, engines=engines, **kwargs)
