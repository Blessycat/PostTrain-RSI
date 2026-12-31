# 用 RSIPod 在驻留引擎中验证候选

[PodRuntime](../posttrain_rsi/runtimes/rsipod.py) 让任务的评价器在同一个驻留引擎上测量基线和候选。每次测量结束后，运行时撤销本次改动，并核对引擎是否恢复到原有代码版本。最终采纳哪份源码仍由 RSI 内核根据完整验收结果决定。

**目前已用上游 CPU ToyLab 验证了同一进程中的两个逻辑 rank。** 当前 veRL GRPO 配方继续使用进程执行。这里没有接通昇腾热更新、分布式训练或 GRPO 状态恢复，也没有测出训练性能收益。

## 从任务层接入

1. 由可信的任务代码创建并独占一个运行中的 Lab。每个 Lab 绑定一个 `PodRuntime`，明确列出需要见证的参与者。多个并行候选共用同一实例时会依次测量。
2. 评价器检查候选工作树的实际改动。按框架模块白名单，把文件转换为 `{"files": {"模块导入名": "完整源码"}}`。运行时每次回到原始基线，后续迭代要提交相对于该基线的**全部**改动，包括已经采纳的父版本。模型输出不能直接充当热补丁，`accept` 和 `undo_resets` 只能由可信任务代码配置。
3. 基线调用 `execute(None, ...)`，候选调用 `execute(patch, ...)`，两边使用同一份工作负载、输出校验规则和指标算法。`validate(check)` 必须明确返回 `True`，然后 `measure(check)` 才能从同一次运行的回执提取有限数值指标。
4. 评价器把 `PodExecution.metrics`、文件摘要、父版本、试次 ID 和见证信息纳入自己的试验记录，按 [Evaluator](../posttrain_rsi/evaluation/evaluator.py) 契约返回结果。`PodRuntime` 不会生成分数或替代内核的采纳决策。任务结束后，由创建 Lab 的代码调用 `lab.close()`。

热更新会在引擎进程内执行候选代码。运行实验时应隔离权限和凭据。若是有状态训练，任务还需证明两次测量从相同的权重、优化器、随机数和采样状态起步。引擎的 `reset("state")` 只能确认它声明清理的状态，单靠这个返回值无法证明训练可以公平重放。

## 一次测量怎样判断有效

| 环节 | 检查 | 失败处理 |
| --- | --- | --- |
| 进入测量 | `status()` 为干净基线，事务栈为空，指纹与本实例首次测量一致。再调用 `reset("state")` | 不接管已有事务，停止复用状态异常的 Lab |
| 安装候选 | `install(patch)` 返回 `committed`，事务 ID 唯一且与当前事务栈一致 | 已拒绝或已撤销的补丁不计分。提交状态不明时停用 Lab |
| 见证执行 | `check(workload)` 成功，候选 `proven` 为真，必要参与者齐全，见证计数为正 | 零调用、见证不全或对应错事务均被拒绝 |
| 校验和测量 | 先比对输出，再从本次回执获取指标。若引擎提供 `seconds`，它表示工作负载耗时。`cost_s` 还包括接口开销 | 无法取得目标指标时拒绝计分，不能用接口耗时补值 |
| 清理 | 按当前事务 ID 执行 `uninstall(id)`，清理易变状态并复核基线指纹 | 回滚无法确认时丢弃结果，禁止再使用当前运行时 |

`PodRejected` 表示候选未通过检查，可以记录失败原因。`PodRecoveryRequired` 表示当前运行时已经停用，任务应停止提交新候选，由引擎所有者处理恢复。恢复后应创建新实例并重新确认基线。回调自身的异常会在清理后继续抛出。

## CPU 验证

参考 [RSIPod 的五个接口](https://github.com/hao-ai-lab/rsipod/blob/bbfa77d08343294adf5d811f9d605b9cedc4d06d/core/INTERFACE.md) 和 [ToyLab 源码](https://github.com/hao-ai-lab/rsipod/blob/bbfa77d08343294adf5d811f9d605b9cedc4d06d/core/kernel/toy_lab.py)。上游依赖独立提供，需要 Python 3.11 或更高版本。ToyLab 只使用标准库。若已有该版本源码，可将 `RSIPOD_ROOT` 指向上游目录，在本仓库根目录执行以下测试。

```bash
PYTHONPATH="$RSIPOD_ROOT/core${PYTHONPATH:+:$PYTHONPATH}" python -m unittest discover -s tests -p test_rsipod_runtime.py -v
```

未提供 RSIPod 时，故障处理测试仍然运行，实际 ToyLab 用例会明确跳过。下面的例子验证等价改写，指标仅统计输出个数。

```python
from kernel.toy_lab import ToyLab
from posttrain_rsi.runtimes.rsipod import PodRuntime

lab = ToyLab()
try:
    runtime = PodRuntime(lab, participants=lab.ranks)
    golden = {rank: [13, 15, 17] for rank in lab.ranks}
    options = dict(
        workload={"inputs": [1, 2, 3]},
        validate=lambda check: check["output"] == golden,
        measure=lambda check: {"outputs": sum(map(len, check["output"].values()))},
    )
    base = runtime.execute(**options)
    trial = runtime.execute(lab.patches()["noop"], **options)
    assert trial.metrics == base.metrics == {"outputs": 6}
    assert trial.check["proven"] is True
    assert trial.rollback["undone"] == [trial.install["id"]]
    assert lab.status()["fingerprint"] == base.base_fingerprint
finally:
    lab.close()
```

[完整用例](../tests/test_rsipod_runtime.py) 还验证了两类容易误判的情况。`visible` 确实执行了改动，却改变了输出，任务校验将其拒绝。`unreached` 成功安装了改动，但工作负载没有执行相应函数，运行时据此拒绝计分。实际 CPU 用例还注入了部分安装失败和工作线程故障，分别检查能否继续使用已回滚的 Lab，以及能否阻止复用受污染的 Lab。
