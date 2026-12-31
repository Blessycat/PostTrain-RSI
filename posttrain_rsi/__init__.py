"""PostTrain-RSI. Importing this package never loads a training stack."""
from .evaluation import Evaluator, MetricSet
from .kernel.controller import RSIController
from .kernel.strategy import LoopPolicy
from .task import NodeContext, Task, TaskBuilder
from .workflows.builder import Scope

__version__ = "0.6.0"
__all__ = ["Evaluator", "LoopPolicy", "MetricSet", "NodeContext", "RSIController", "Scope",
           "Task", "TaskBuilder"]
