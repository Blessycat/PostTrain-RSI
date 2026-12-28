# PostTrain-RSI 源码导读

通用控制器通过 [TuningTask](../verl_rsi/core/task.py) 调用任务逻辑。当前 [RLTask](../verl_rsi/tasks/rl.py) 复用指标校验和复验规则，由 [veRL 适配器](../verl_rsi/adapters/verl.py) 定义训练入口、参数、设备特有选项和日志解析。新增同类框架请看[适配器开发指南](adapters.md)。以下以首个适配器为例。

理解这个项目，先分清两次迭代。veRL 的一个 GRPO step 会生成样本、算奖励和优势、更新策略。HV-RSI 的一轮调优会启动几次这样的训练，对比候选方案。`--steps` 管一次训练跑多久，`--rounds` 管调优循环跑几轮。

![PostTrain-RSI 当前技术架构](architecture.svg)

## 一轮里谁在做决定

| 决策 | 接口 | 输入与输出 |
| --- | --- | --- |
| 先测什么 | [SwitchSearch.propose](../verl_rsi/core/search.py) 或 [planning.plan](../verl_rsi/planning.py) | 根据已开放的参数、阶段耗时和历史结果，产生本轮提案 |
| 如何验证 | [plan_fidelity](../verl_rsi/core/fidelity.py) 与 [execute_step](../verl_rsi/core/dag_scheduler.py) | 选择验证路径，按 DAG 依赖和设备占用启动试验 |
| 单次结果是否可比较 | [RLTask.evaluate](../verl_rsi/tasks/rl.py) 与 [compare](../verl_rsi/score.py) | 对齐训练窗口、工作量与数值阈值，返回本次验收和吞吐 |
| 能否替换最佳版本 | [judge.decide](../verl_rsi/core/judge.py) | 核对父版本、已通过的完整窗口和配对结果，要求复测、保留或晋级 |
| 下一轮如何变化 | [SwitchSearch.observe](../verl_rsi/core/search.py) 与 [WorkflowEvolver.evolve](../verl_rsi/core/workflow_evolver.py) | 分别更新配置排序和执行流程，保持数值阈值不变 |

默认的两个 Explorer 可以同时提方案。**同一卡组上的两次训练初筛仍须排队。** 每次训练都使用与基线相同的设备。增加智能体只能缩短部分提案时间，能否改善训练吞吐取决于改动是否触及实际瓶颈。

只验证已知配置可用 `grid`，在已授权开关内做多轮搜索可用 `search`。这两种模式不调用模型。详见[搜索、试验成本和晋级判据](decisions.md)。

### 1. 从命令行到基线

[__main__.py](../verl_rsi/__main__.py) 把 `up` 的 YAML 字段和 `run` 的命令行参数交给同一个入口。[runner.py](../verl_rsi/runner.py) 中的 `prepare` 检查模型、数据、卡号、工作树和阈值。它记录 veRL 的 Git 提交，在本轮运行目录里复制出 `target/`，移除副本的远端。原始 veRL 仓库不会接收自动提交。

`adapter.json` 保存本次任务实际使用的配置。`profile.yaml` 保存初始调优 DAG，`workflow.yaml` 保存最新 DAG。`metrics_schema.json` 记录观测指标。

[RSIController.run](../verl_rsi/core/controller.py) 首先在 `target/` 上测一次基线。若基线失败，控制器不会请求模型。基线成功后，初始最佳值就是本次基线，后面各轮都用这份原始测量计算加速比。

### 2. 哪些性能数据能改变计划

图中“性能分析技能库”对应现有的[负载诊断](../verl_rsi/diagnostics.py)、[独立采集](../verl_rsi/npu_profile.py)和[阶段指标解析](../verl_rsi/metrics.py)函数。此处表示一组已实现的能力，当前没有可动态安装任意技能的注册中心。独立采集依赖具体后端。`profile.yaml` 只描述调优流程，生成它不会触发设备采集。

[VeRLMegatron.switch_prior](../verl_rsi/adapters/verl.py) 把基线耗时和可选的设备诊断摘要转换成单项试验顺序。通用内核只接收允许的开关和顺序。[RLTask.check_pair](../verl_rsi/tasks/rl.py) 则在复测时重读两个训练进程的原始日志，检验数值和 token 量。采集窗口不进入吞吐评分。

[planning.py](../verl_rsi/planning.py) 从当前最佳结果读取整机 TPS 和阶段耗时。veRL 若上报 `timing_s/gen`、`timing_s/ref`、`timing_s/update_actor` 或 `timing_s/update_weights` 等字段，规划 Agent 会收到相应均值和用时最长的已报告阶段。计时可能重叠，不能直接相加。缺失的阶段会被省略。

[MemoryBank.query](../verl_rsi/core/memory_bank.py) 按任务、引擎、目标、阶段等关键词检索，优先考虑本地验证过的经验。规划 Agent 会收到至多 5 条检索结果和最近两轮摘要。每个 Explorer 收到共享计划、当前参数、自己负责的文件以及本角色的近期对话。会话与 token 用量由 [Agent 客户端](../verl_rsi/agents/client.py) 管理。

| 信息 | 持久化位置 | 如何使用 |
| --- | --- | --- |
| 274 条 veRL 历史提交线索 | [verl_history.json](../verl_rsi/resources/verl_history.json) | 从上游 300 条 veRL 记录中筛出带可识别短提交号的条目，只读。标题可供查找实现，不代表性能收益 |
| SGLang 任务记录 | 输出根目录 `experience_bank.json` | 记录配置、各分支结果、失败原因、复验结果和加速比 |
| vLLM 任务记录 | 输出根目录 `experience_bank.vllm.json` | 和 SGLang 的本地结果分开保存 |
| 单次任务的检索、引用、写入 | `memory_audit.jsonl` 和 `memory_bank_writes.jsonl` | 追踪计划引用了哪些经验，以及这一轮学到了什么 |

经验只给规划提供线索。即使同一配置曾经有效，仍要在本次模型、数据和卡组上重新验证。若两个实验的硬件或数据差异很大，可以选择不同的 `--out` 目录。

### 3. 候选怎么进入训练

[DAGResourceScheduler.execute_step](../verl_rsi/core/dag_scheduler.py) 按依赖关系和资源分配任务。每个 Explorer 都从最新的最佳提交创建一个独立 Git worktree。候选代码不能改动训练批量、数据集、卡数、验收器或后端选择。

| 负责范围 | 默认配置文件 | 启用 `--allow-source-edits` 后额外允许的目录 |
| --- | --- | --- |
| SGLang 生成 | `verl_rsi_rollout.json` | `verl/workers/rollout/sglang_rollout/` |
| vLLM 生成 | `verl_rsi_rollout.json` | `verl/workers/rollout/vllm_rollout/` |
| Megatron 训练 | `verl_rsi_actor.json` | `verl/workers/engine/megatron/` |

[gate.py](../verl_rsi/gate.py) 检查改动范围、配置类型、候选文件哈希和卡组。[训练配方](../verl_rsi/resources/grpo_megatron.sh) 从候选目录启动 `python -m verl.trainer.main_ppo`。`model_engine=megatron` 决定训练引擎，`actor_rollout_ref.rollout.name` 选择推理引擎。`MODEL_PATH` 是 GRPO 的初始权重，`--model` 是给调优 Agent 使用的模型。

`gpu_memory_utilization` 影响生成引擎的显存预算。`max_num_seqs` 在 SGLang 路径映射到 `max_running_requests`，在 vLLM 路径映射到 `max_num_seqs`。Megatron 一侧的两个参数分别控制策略更新和对数概率计算的单卡 token 预算。小批量下，提高上限可能没有任何效果。

### 4. 哪些改动可以留下

[evaluation/gate_runner.py](../verl_rsi/evaluation/gate_runner.py) 管理子进程、超时和结果协议。训练日志直接落入独立文件。外层只接收评测器输出的 `GATE_METRIC`，避免把训练进程打印的同名文本认作验收结论。

[metrics.py](../verl_rsi/metrics.py) 解析 veRL 日志。[score.py](../verl_rsi/score.py) 检查步数是否连续、指标是否有限、每步的吞吐是否与 token 数和耗时匹配。初筛可缩短窗口，基线也截取同样的前缀。数值比较包含预热步，计算吞吐时去掉预热步。

1. 默认先做独立初筛，按数值和数据量检查分支。可用 `--probe-min-speedup` 淘汰明显偏慢的候选。单配置分支显式启用 `--direct-full-at` 并符合条件时，直接复制到新工作树，在完整验证进程中追加前缀检查。
2. `WorktreeMVCC.merge_candidates` 把通过的改动放进新工作树。遇到无法三方合并的文件时，舍弃得分较低分支的全部改动，避免只应用半份方案。
3. `verify_full` 在相同后端和设备上跑满指定步数。首次完整验证超过历史最佳和设定的最小收益后，按 `--confirm-pairs` 决定是否交替复测当前最佳和候选。最终判定允许晋级时，控制器才提交并快进 `target/`。
4. 无改动、越界或无合格分支时跳过相应训练。候选全部测不出有效指标时，命令返回错误。有效测量未提速时，保留上一轮的最佳结果。

可重复指定 `--check /path/to/check.py` 或 `--check /path/to/check.sh` 追加受信任的检查脚本。每个脚本收到三个位置参数，依次是工作树目录、`full` 或 `probe`、`auto` 或 `perf`。`HV_RSI_RESULT` 指向当前结果文件。基线也会执行检查。退出码非零可否决候选，脚本无法让未通过内置规则的候选进入下一阶段。脚本会被复制并校验哈希，请使用独立脚本并在受控环境运行。

### 5. 下一轮为何会不同

第一层变化发生在被调优的 veRL 工作树。通过复验并提速的改动成为下一轮起点。另一个变化发生在调优流程本身。[WorkflowEvolver.evolve](../verl_rsi/core/workflow_evolver.py) 读取调度统计和验收结果，生成下一轮 DAG。每轮的工作流快照和变化原因保存在 `workflow_history/`。

- 默认保留生成和训练两个分支，允许按观测到的等待时间收紧规划预算。
- `--adaptive` 允许在一个和两个分支之间切换。多个实测分支初筛收益低或资源碎片较多时可先缩减到生成侧。没有改动、跳过筛选、用户脚本否决和数值检查失败都不计入吞吐未达标的数量。资源允许且没有进展时恢复另一个分支。保留的最佳工作流可用于连续退化后的回退。
- `--fixed-workflow` 固定拓扑和预算，仍会记录经验。适合对照实验。

工作流改变不影响卡数、后端、数值阈值或最终复验要求。`checkpoint.json` 保存已完成的轮数、工作流、历史最佳、基线摘要及控制指令位置。`resume` 会核对任务配置、基线哈希和最佳提交。恢复的是调优进度，每次实际训练仍然从指定模型开始。

## 与 RedRSI-RL 的对应关系

参考版本为 [ad8ba7b](https://github.com/redai-studio/RedRSI-RL/tree/ad8ba7bac6747e849553eeb49ab87dcdd6450c6e)。具体来源见 [NOTICE](../NOTICE)。

| 上游模块或能力 | HV-RSI 的处理 |
| --- | --- |
| DAG、资源分配、Git 工作树合并 | 移植到 `core/dag_scheduler.py`，调整同卡组比较、版本检查、配置合并和冲突处理 |
| 工作流演化、轻量 YAML、默认 DAG | 移植到 `core/` 和 `resources/`，限制演化范围，保留设备与后端约束 |
| 经验库、Agent 客户端、指标定义和评测器 | 改写为包内模块，按后端隔离经验、限制写入、处理真实 veRL 指标 |
| 控制器、配方入口、用户干预 | 按 veRL 实验周期重写，保留轮次恢复、指令和额外验收能力 |
| Relax 专用热更新、其他训练配方、由 Agent 生成和修改验收脚本 | 未移植。当前使用独立 veRL 进程、固定数值判据和用户提供的额外检查 |

这套实现没有运行时的上游路径、包导入或 Git 子模块。需要继续扩展训练配方时，应同时更新真实训练参数、指标解析和 [Hydra 配置测试](../tests/test_hydra.py)，避免只增加命令行选项而未传入 veRL。
