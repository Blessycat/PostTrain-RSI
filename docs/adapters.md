# 可选的 RL 深度适配

**多数工程先用 [Recipe + Gate](recipe-gate.md)。** 直接给出目标仓库与验收脚本，或让内核从已有命令读取指标。只有需要复用内置 RL 工作进程、逐请求采样校验或特定引擎接口时，才需要这里的框架插件。

[查看通用内核、任务与框架适配器的调用关系](architecture.md)

| 要改变的内容 | 从哪里开始 |
| --- | --- |
| 使用现有 veRL、Megatron 和 MindSpeed 配方，调整训练参数范围 | [VeRLAdapter](../posttrain_rsi/adapters/verl.py) |
| 接入新的 RL 框架，沿用现有采样、训练窗口和质量规则 | 在 `posttrain_rsi/adapters/` 下实现一个 [RLAdapter](../posttrain_rsi/adapters/__init__.py) |
| 设计新任务，或异步训练有自己的验收标准 | 用 [Recipe + Gate](recipe-gate.md) 声明工作负载、测量与约束 |
| 在驻留引擎中热更新并验证候选 | 在任务评价器中接入相应运行时，参见 [RSIPod 的适用范围](rsipod.md) |

## 看一次实际调用

当前内置适配器名为 `verl`，使用 veRL 的 GRPO 流程、Megatron 训练后端以及默认的 SGLang 推理后端。昇腾环境通过 MindSpeed 适配，也保留 vLLM 配置入口。`adapters` 只列出已安装模块声明的能力，无法说明每个引擎与设备组合都已通过实机验证。

```bash
python3 -m posttrain_rsi adapters
python3 -m posttrain_rsi baseline --adapter verl --repo "$VERL_SRC" \
  --npus 0,1 --rollout-backend sglang --check-only
```

按 [README](../README.md) 设置 `VERL_SRC`、`MODEL_PATH`、`TRAIN_FILE`、`VAL_FILE` 和卡号。上例只做本地预检。移除 `--check-only` 才会测量基线。使用 `run` 时会在新运行目录中先测自己的基线，再进入迭代。旧的 `--verl` 参数和 YAML 的 `verl` 字段仍可使用。

1. [rl_runner.prepare](../posttrain_rsi/tasks/rl_runner.py) 通过 `resolve(name)` 找到已安装的适配器。调用 `setup` 固定输入、负载和后端，校验目标仓库后，在私有目录中保存 `adapter.json` 和起始工作流 `profile.yaml`。
2. [build_rl_task](../posttrain_rsi/tasks/rl.py) 读取适配器的 `branches(cfg)`，为每个启用的分支生成一组探索和初筛节点。它同时装配 [RLPlanner 与 RLExplorer](../posttrain_rsi/tasks/rl_planning.py)、[RLEvaluator](../posttrain_rsi/tasks/rl_evaluation.py)、搜索策略和指标。
3. [RSIController.run](../posttrain_rsi/kernel/controller.py) 推进循环，调度器分配资源，[NodeExecutor](../posttrain_rsi/workflows/executor.py) 处理节点间的数据。模型的计划作为文本交给 Explorer，程序根据工作树的实际变化决定后续试验。
4. [RL 评测进程](../posttrain_rsi/tasks/rl_worker.py) 校验环境和候选文件，执行 `adapter.command(trial)`，保存训练日志，再由 `adapter.parse(lines)` 取出逐步记录。[RL 评分逻辑](../posttrain_rsi/tasks/rl_score.py) 计算性能和质量差异。[Judge.review](../posttrain_rsi/kernel/judge.py) 独立判断能否采纳。

## 最少要实现哪些接口

在可信的源码包中新增 `posttrain_rsi/adapters/<name>.py`，导出 `RLAdapter` 子类的实例 `ADAPTER`。模块名与 `name` 相同，长度最多 48 个字符，使用小写字母开头，可包含小写字母、数字和下划线。内部辅助模块以 `_` 开头。声明 `framework`、`algorithm`、`training_backend`、有序的 `rollouts`、仓库标记文件 `marker` 和正整数 `revision`。第一个推理后端为默认值。

| 必需方法 | 输入与交付 |
| --- | --- |
| `check(args, policy, *, baseline_only)` | 只读预检，返回包含 `accepted` 的字典。不要在此启动训练。命令行 `--check-only` 单独调用此方法 |
| `setup(args, policy)` | 返回 `Setup(inputs, workload, options)`，保存固定的输入路径、实验条件和经过校验的选项。实际运行时独立检查关键条件，不依赖用户预先执行 `check` |
| `branches(cfg)` | 返回有序的 `tuple[Branch, ...]`，声明每个分支的配置文件、参数范围、固定候选、源码目录和可搜索开关 |
| `command(trial)` | 根据 `trial.policy.steps`、`trial.repo`、`trial.directory` 和已校验的 `trial.knobs` 构造非空参数列表。可在 `trial.env` 写入后端要求的变量。执行与日志采集由评测进程负责 |
| `parse(lines)` | 把原生训练日志转换为以正整数步号为键的字典，保留原始数值，拒绝冲突数据。采纳结论由框架根据这些数据计算 |

模块在加载时不要启动引擎或调用模型。0.6 优先在 `posttrain_rsi.adapters` 中发现同名模块，再兼容查找随安装包分发的 `verl_rsi.adapters`。运行目录与候选工作树不参与发现。发布为 wheel 时，应重新构建，并让控制器与评测进程使用同一份安装包。

### 声明分支与权限

下例展示一个训练分支。控制器允许模型调节 `micro_batch` 和 `prefetch`，固定方案只调整前者，开关搜索只探索后者。`ENGINE_PREFETCH` 必须由适配器或训练代码读取才会实际生效。

```python
from posttrain_rsi.adapters import Branch

branch = Branch(
    filename="actor_settings.json",
    role="actor",
    knobs={
        "micro_batch": ("ENGINE_MICRO_BATCH", 4, 1, 16),
        "prefetch": ("ENGINE_PREFETCH", 0, 0, 1),
    },
    grid={"micro_batch": 8},
    source_dirs=("engine/actor/",),
    switches=("prefetch",),
)
```

- 每项 `knobs` 依次声明环境变量、默认值、下界和上界。上下界均包含在内，默认值决定整数或浮点类型。各分支必须使用不同的根目录扁平 JSON 文件和不同的环境变量。可调参数不能覆盖固定输入、负载或设备选择。
- `grid=None` 表示该分支不参加固定方案测试。`--agent search` 只接受单个分支声明的一组 0/1 整数开关。可通过 `switch_prior(cfg, baseline)` 返回包含 `order` 的字典，指定单开关测试次序。详见[搜索与配对复测](decisions.md)。
- `source_dirs` 使用相对目录并以 `/` 结尾。只有显式启用 `--allow-source-edits` 后，该分支声明范围内的 Python 文件才有资格参加验收。CLI 与 HTTP 的权限和返回格式见[智能体接入](agents.md)。
- 需要额外配置时，在 `supported_flags` 中声明 `"adapter_config"`。命令行 `--adapter-config` 和 YAML 的 `adapter_config` 均指向文件。适配器在 `check` 和 `setup` 中校验字段及类型，保留经校验的值。不要把密钥、任意命令或可被候选修改的验收策略写进配置。

按需实现 `validate_inputs`、`validate_repo`、`worker_env`、`verify_sampling`、`diagnostics` 和 `hints`。默认经验库按适配器名称、版本、设备及两个后端隔离，veRL 沿用已有路径。`npu-profile` 和配套开关仍面向特定的昇腾 SGLang 配方，独立采样的分析数据只提供诊断线索。

## 怎样验证数据可比

`parse` 返回 `{step: row}`。步号必须完整覆盖 1 到 `trial.policy.steps`，以下六项都应为有限数值。

| 字段 | 口径 |
| --- | --- |
| `tokens` | 当前步所有参与设备合计处理的 token 数，必须为正 |
| `step_time_s` | 当前步端到端耗时，单位秒，必须为正 |
| `throughput` | 单设备每秒 token 数，必须为正。与 `tokens / step_time_s / devices` 按 1% 相对容差核对 |
| `loss`、`reward`、`kl` | 与基线同义的策略损失、平均奖励和 KL 项。缺少任何一项都会导致校验失败 |

预热步参与逐步质量检查。性能窗口排除预热，按窗口内总 token 数除以总秒数计算整体吞吐。初筛使用原始基线的等长前缀。质量检查包括逐步最大损失差、最大奖励下降、最大 KL 差和计时窗口 token 总数的相对偏差。

通过完整验收后，候选相对原始基线和当前最佳的增益都必须严格高于 `--min-gain`。若启用 `--confirm-pairs`，还需对当前最佳与候选做配对复测。一次通过短测无法证明长期收敛等价。

## 验证与兼容

```bash
python3 -m unittest discover -s tests -p test_adapter_contract.py -v
python3 -m unittest discover -s tests -v
```

[测试适配器](../tests/fixtures/fixture.py) 仅在测试中使用。[契约测试](../tests/test_adapter_contract.py) 在临时副本中移除 veRL 适配器、后端表、预检脚本、启动配方和历史库，再加入独立适配器。它使用样例日志检查模块发现、参数解析、初筛、完整复验、质量拒绝、报告与导出。这些结果不能作为硬件性能数据。

新 RL 运行使用 v3 配置。`binding(cfg)` 核对适配器版本、任务和后端。旧 v2 配置仍按原 veRL 约定解析，恢复时还需通过检查点和基线完整性校验。参数含义、日志口径或验收规则发生不兼容变化时，应递增 `revision` 并重新建立基线。

如果新任务无法按上述六项提供同义的逐步记录，可参考[通用任务示例](../examples/staged_task.py)。它自行组装 `LoopPolicy`、规划器、探索器、`Evaluator` 和 `MetricSet`，仍由同一个控制器推进阶段、暂停恢复、复测和采纳。新任务可以先使用 Python 接口，当前 `--adapter` 命令行入口专用于 RL 框架。
