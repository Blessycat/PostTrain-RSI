# 一轮优化如何产生可信的改进

新工程统一从 [Recipe + Gate](recipe-gate.md) 接入。Recipe 定义目标、预算、允许修改的文件和计量方法，Gate 在隔离副本上运行并返回观测。控制器只采纳证据完整且超过收益门槛的候选。

```text
up → 读取 Recipe → 选用 gate / cmd / goal → 固定脚本与规则
                                            ↓
                           通用 Planner、Explorer、ScriptEvaluator
                                            ↓
                        TaskBuilder.build → RSIController.run
                                            ↓
                           原有 DAG、实验隔离、采纳与恢复
```

[通用入口](../posttrain_rsi/tasks/script.py) 与[既有 RL 配方](../posttrain_rsi/tasks/rl.py) 共用控制器。[Task](../posttrain_rsi/task.py) 在内部绑定依赖，兼容已有 Python 调用。新工程无需实现 Task、Planner 或分框架的 Adapter。只有需要常驻引擎、专用采样见证等深入运行时的能力，才考虑额外插件。

[返回项目首页](../README.md) · [通用任务入口](recipe-gate.md) · [可选 RL 适配器](adapters.md) · [智能体权限](agents.md) · [搜索和复测](decisions.md) · [0.5 版架构图存档](architecture.svg)

## 1. 三个决定分别由谁做

| 决定 | 任务层交给内核的内容 | 程序负责的边界 |
| --- | --- | --- |
| 下一次尝试什么 | `LoopPolicy` 设置轮次、停止条件和可选的搜索器。`Planner.propose` 提供方向，`Explorer.explore` 产生改动 | `RSIController._loop` 控制实际轮次和中断点。搜索器只能观察结果和提交候选 |
| 这个试验是否有效 | `Evaluator.evaluate` 组织测量并判断质量，`verify` 核对证据，`check_pair` 可再否决一组复测 | `Trials.measure` 核对版本、文件和试次身份。`Judge.review` 检查验收是否完整 |
| 改进是否足够 | `Evaluator.metrics` 指定主指标、单位和方向。任务可通过 `Evaluator.contract()` 固定窗口、容差等规则 | `MetricSet.compare` 同时算相对初始基线和当前最优的比例。`Judge.review` 按最小收益和复测要求采纳 |

`Task.contract()` 保存任务版本、评价器与指标实现标识、声明的规则、工作流和资源。启动、恢复、执行轮次和导出时会核对这些值。任务作者需要在 `Evaluator.contract()` 里声明影响可比性的参数，修改未反映在字段中的实现时也应更新 `revision`。路径相同不保证数据内容相同，模型、数据、镜像等外部输入仍应使用固定版本。

## 2. 从启动到提交

```mermaid
sequenceDiagram
    participant T as 任务组装
    participant C as RSIController
    participant D as Scheduler 与 NodeExecutor
    participant A as Planner 与 Explorer
    participant V as Trials 与 Evaluator
    participant J as Judge
    participant S as RunStore
    T->>C: run(task, repo=source)
    C->>V: 在隔离副本上测一次基线
    V-->>C: 测量值与证据
    C->>S: 冻结基线与任务契约
    loop 每轮开始前检查预算和停止条件
        C->>D: execute(已校验的工作流)
        D->>A: 规划节点读取上轮结论
        A-->>D: plan_response 文本
        D->>A: 各探索节点在独立工作树实施改动
        A-->>D: 实际文件差异
        D->>V: 初筛，按结果合并，再做完整验收
        V->>J: review(完整验收结果与已收集的复测)
        opt 需要新的对照组
            J-->>V: needs_pair
            V->>V: 独立重测当前最优与候选
            V->>J: 追加真实回执并重新判断
        end
        J-->>D: 决策与被选中的实测结果
        D-->>C: 节点结果与调度统计
        C->>C: 决定下一阶段和下一轮工作流
        C->>S: commit_round(版本、试次、状态)
    end
    C-->>T: 已验证版本、累计补丁和摘要
```

[默认工作流](../posttrain_rsi/workflows/templates/default.yaml) 定义依赖关系。`TaskBuilder.workflow()` 在第一次调用模型前，把每个 `Scope` 展开成一对探索与初筛节点。`Scheduler.parse_workflow()` 检查依赖、环路、合并后验收以及资源请求。默认执行顺序如下。

```text
                         ┌─ explore_0 → probe_0 ─┐
plan_root ───────────────┤                       ├─ merge_mvcc → verify_full → evolve_dag
                         └─ explore_1 → probe_1 ─┘
```

**同一张图容纳不同规模的改动。** 规划节点可以写出“调整并发上限”，也可以说明如何跨多个文件改造引擎。下游 Explorer 收到计划文字，再通过编程客户端直接编辑工作树，或让程序检查并应用 HTTP 返回的结构化修改。`NodeExecutor` 只转交计划、检索记录、观测和搜索提案。任务层和节点声明的允许范围都要满足。实际差异由程序重新读取，模型声称“已完成”不能替代改动或测量。

[调度器](../posttrain_rsi/workflows/scheduler.py) 根据依赖和可用资源执行节点。两个 Explorer 可以同时写各自的副本。两个初筛若申请同一组卡，必须依次执行。[Workspace.merge_candidates](../posttrain_rsi/execution/workspace.py) 按合格的初筛结果排序，逐分支尝试三方合并。发生冲突时，整个较低优先级分支退出本次合并，避免只保留一半修改。组合效果一定要重新评测。

## 3. 内核里两种不同的反馈

| 可变内容 | 输入及调用 | 始终保持的条件 |
| --- | --- | --- |
| 探索重点 | 可选的 [StagePlanner.initialize / evolve](../posttrain_rsi/agents/stage_planner.py) 提出阶段目标，程序调用 [StageManager.apply](../posttrain_rsi/kernel/stage.py) | `advance` 需要本轮通过。`replan` 保留已有必检项。`evolve_gate` 只记反馈，变更验收规则需要另起基线 |
| 实际工作流 | [WorkflowEvolver.evolve](../posttrain_rsi/workflows/evolver.py) 读取整轮耗时、资源等待、冲突和验收结果，调整下一轮并记录差异 | 只能在已声明的分支和文件范围内调整。`--adaptive` 允许改变并行宽度，`--fixed-workflow` 可关闭演进 |

搜索模式下，[SwitchSearch](../posttrain_rsi/kernel/strategy.py) 用 `propose()` 选下一个组合，`observe()` 保存被验证或否决的事实。任务决定允许哪些开关和初始顺序。开关搜索和 `grid` 不调用模型。智能体模式下，单次运行的 [TaskSession](../posttrain_rsi/kernel/session.py) 最多保留 32 条短消息。下一轮默认共享最近两轮程序判定，私有对话不自动广播。重启恢复本任务会话，新任务从空会话开始。

[MemoryBank](../posttrain_rsi/agents/memory.py) 另外管理跨任务经验。可以分别挂载 Skill 和 Knowledge 的只读索引。两库都有相关条目且检索位置足够时，各保留一个匹配位置，余下按相关性补齐。外部条目可帮助形成假设。它们没有改动代码、设定分数或改变验收条件的权限。运行内产生的经验写到单独的输出目录。详见[索引契约](agents.md)。

## 4. 哪个版本可以交付

| 记录 | 含义 | 何时改变 |
| --- | --- | --- |
| `base`、`baseline.json` | 初始提交与基线证据，检查点保存 SHA-256 | 每次新实验建立一次。同一任务恢复时只读取 |
| `working_commit` | 下一轮从此版本开始探索 | 已验证晋级，或任务显式允许中间版本且新增必检项通过 |
| `verified_best_commit` | 当前通过最终验收的版本，对外摘要写为 `verified_best` | 初始版本满足全部条件时成为首个参照，否则留空。之后只有 `promote` 可以替换它 |

[Judge.review](../posttrain_rsi/kernel/judge.py) 是纯决策函数。它可以返回 `needs_pair`，由 [Trials.review](../posttrain_rsi/execution/trials.py) 在验收节点所持资源上补测并再次请求判定。每组都重测当前已验证版本与候选，按组交替顺序。首次完整测量和各候选复测都须超过原始基线与记录最优所要求的收益。每组还须超过同时重测的对照。通过后选候选中最保守的一次真实结果，保留同次测量的编号和其他指标。

默认指标适用于有限正数。最大化采用候选值除以参照值，最小化采用参照值除以候选值，比例大于 1 表示改进。质量约束独立否决。中间阶段可无分数，只能成为 `working`。文件树退回初始版本或与当前已验证版本相同，不能借计时波动获得新晋级。每个试次 ID 仅可消费一次，包括先前未通过的复测。

[RunStore.commit_round](../posttrain_rsi/kernel/state.py) 先保存待提交记录，再推进私有副本的版本，写逐轮结果和检查点。若进程在其中中断，恢复时先核对契约、基线、父提交及逐轮记录，幂等完成同一笔提交。尚未形成待提交记录的中断轮次可能重新执行。检查和摘要用于发现漂移与中断，无法抵御能同时改写所有运行文件的恶意进程。

`best.patch` 始终从 `base` 到 `verified_best` 生成。失败、中断或中间检查通过都不能把未验证改动变成最终补丁。RL 任务通过 `refresh_report` 持续更新 `report.html`，在没有看板服务时也能打开最近一次落盘的页面。

## 5. 接入两类任务

### 无训练框架的最小例子

在源码目录运行 `python3 -m examples.staged_task --out ./runs/encoding-case`，输出目录需尚未存在。[完整示例](../examples/staged_task.py) 只使用 Python、Git 和通用包。下面是其中的控制入口。

```python
from pathlib import Path
from examples.staged_task import run_example

root = Path("runs/another-encoding-case").resolve()
root.mkdir(parents=True, exist_ok=False)
result = run_example(root)
print(result["decisions"], result["bytes_saved"])
```

第一轮通过解码检查，保留工作版本并暂停。第二轮从检查点恢复，验证逐字段无损，按输出字节数比较并执行一组配对复测。[测试](../tests/test_staged_task.py) 显式禁止导入训练适配器和旧包，确保实际运行路径与训练栈解耦。

### veRL + Megatron 的 GRPO

[rl_runner.prepare](../posttrain_rsi/tasks/rl_runner.py) 固定训练输入和配置，创建无远端的本地副本。[build_rl_task](../posttrain_rsi/tasks/rl.py) 组装分支、规划器、探索器、验收器和终止策略。`RLPlanner` 按训练阶段读计时和可选的独立诊断摘要。`plan_fidelity` 只在满足条件的单个配置分支上允许省去独立初筛，完整验收始终保留。

[VeRLAdapter](../posttrain_rsi/adapters/verl.py) 提供框架能力、命令和日志解析。[RLEvaluator](../posttrain_rsi/tasks/rl_evaluation.py) 组织受信的 Gate，按固定窗口检查工作量、奖励、损失和 KL，配对时重读原始日志。`rl_score.measure` 用去预热后的总 token 除以总时间。设备 profiling 由对应工具独立完成，调优流程文件 `profile.yaml` 本身不会采集设备数据。RL 任务不允许以某一阶段通过为由跳过最终质量检查。

正式 GRPO 配方由 [ProcessRuntime](../posttrain_rsi/runtimes/process.py) 启动独立进程。[PodRuntime](rsipod.md) 是为驻留引擎提供的可选事务接口，任务作者还需要接通补丁、输出校验和训练状态重放。当前未验证昇腾 GRPO 热调优。

## 6. 代码沿用与取舍

依据 [RedRSI-RL 固定版本 ad8ba7b](https://github.com/redai-studio/RedRSI-RL/tree/ad8ba7bac6747e849553eeb49ab87dcdd6450c6e) 及 PostTrain-RSI 0.5 已移植的实现逐模块重构。来源见 [NOTICE](../NOTICE)。基础安装无 RedRSI-RL 运行时依赖。

| 原实现 | 现在的入口 | 如何处理 |
| --- | --- | --- |
| `core/dag_scheduler.py` | [Scheduler](../posttrain_rsi/workflows/scheduler.py)、[资源分配](../posttrain_rsi/execution/resources.py)、[Workspace](../posttrain_rsi/execution/workspace.py) | 保留关键路径优先级、资源释放和统计函数。工作树增加版本与路径校验 |
| `core/yaml_lite.py`、`workflow/default_workflow.yaml` | [yaml_lite](../posttrain_rsi/workflows/yaml_lite.py)、[builder](../posttrain_rsi/workflows/builder.py) | 复用解析和序列化函数，按声明范围生成分支 |
| `core/controller.py`、`evaluation/plan_agent.py` | [控制器](../posttrain_rsi/kernel/controller.py)、[节点执行](../posttrain_rsi/workflows/executor.py)、[阶段管理](../posttrain_rsi/kernel/stage.py) | 保留主循环和节点分发思路，把具体阶段条件移入任务，程序核对阶段提案 |
| `core/workflow_evolver.py` | [WorkflowEvolver](../posttrain_rsi/workflows/evolver.py) | 沿用冲突分区、停滞扩展、代价反馈和退化回退，限制在任务授权范围内 |
| `core/memory_bank.py`、`codex_api/client.py` | [MemoryBank](../posttrain_rsi/agents/memory.py)、[AgentClient](../posttrain_rsi/agents/client.py) | 保留检索、引用记录和客户端能力，分离短期会话、技能、经验与写入权限 |
| `evaluation/gate_runner.py` | [GateRunner](../posttrain_rsi/evaluation/evaluator.py)、[RL Gate](../posttrain_rsi/tasks/rl_gates.py) | 复用 Gate 执行模式，训练曲线和数值规则进入任务层。额外脚本只有否决权 |

三个有意保留的取舍如下。

- **保留旧入口，共用一个执行循环。** 维护两个独立控制器会让续跑行为与采纳规则逐渐分叉。旧包仍承载部分配方、设备工具和报告代码，尚未承诺所有内部类名不变。
- **任务代码定义证据，内核统一采纳。** 让每个任务自行提交最优版本会重复实现复测、恢复与版本管理。让内核直接识别奖励和 KL 又会把 RL 绑定带回公共路径。
- **把模型提案限制在可验证的边界内。** 预列所有优化操作会限制跨文件改造。执行模型任意生成的命令或判分逻辑会破坏实验可比性。因此允许在明确范围内产生源码差异，由程序调度和验收。
