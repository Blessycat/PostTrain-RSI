# 让 PostTrain-RSI 调用调优智能体

在 veRL 的 GRPO 实验中，`MODEL_PATH` 指向要训练的权重，`--rollout-backend` 选择生成回答的 SGLang 或 vLLM，Megatron 负责更新参数。`--agent` 和 `--model` 单独选择谁来分析瓶颈、提出候选改动。更换调优模型不会更换训练模型。

| `--agent` | 谁提出改动 | 可以修改什么 |
| --- | --- | --- |
| `cli`，默认 | Codex CLI 可以读取候选工作树 | 默认仅接受配置变更。显式授权后可直接修改分支范围内的 Python 源码 |
| `openai`、`anthropic` | 兼容服务根据提示返回方案，本地程序检查和应用 | 默认只接收 `knobs`。显式授权后还可接收 `file_edits` |
| `grid` | 使用适配器定义的固定方案，运行一轮 | 仅配置。无需模型或密钥 |
| `search` | 根据已测结果搜索一组显式开放的二元开关 | 仅声明的开关。无需模型或密钥，见[搜索与复测](decisions.md) |

`grid` 和 `search` 也走实际验收流程，不能指定 `--model`、`--allow-source-edits`、`--agent-stages` 或外部索引。只想了解流程时可用[离线示例](quickstart.md)。

## 一轮里谁做什么

1. [任务层](../posttrain_rsi/tasks/rl.py) 从适配器声明的分支和[工作流模板](../posttrain_rsi/workflows/templates/default.yaml) 构建初始 DAG。控制器取得基线后，调度器按依赖关系启动节点。
2. [Planner.propose](../posttrain_rsi/agents/planner.py) 在规划节点只读分析当前指标、近期实测结论和检索到的经验。模型输出的 `plan_response` 是交给下游的文字建议。改变建议不会改写节点或依赖关系。
3. [Explorer.explore](../posttrain_rsi/agents/explorer.py) 接收计划，在独立工作树中生成候选。不同分支可以并行。需要大改训练引擎时，可以一次修改多个获准文件，程序无需解析算法的自然语言描述。
4. [节点执行器](../posttrain_rsi/workflows/executor.py) 重新扫描实际文件变化，核对分支权限，安排初筛、合并与完整复验。[Judge.review](../posttrain_rsi/kernel/judge.py) 按实测结果决定是否采纳。[工作流演进器](../posttrain_rsi/workflows/evolver.py) 根据调度和试验记录调整后续轮次。

`--agent-stages` 可额外启用[只读阶段规划](../posttrain_rsi/agents/stage_planner.py)。模型在基线后建议阶段，轮末建议停留、推进或重排。[阶段管理器](../posttrain_rsi/kernel/stage.py) 校验这些建议，修改验收规则的请求只留作反馈。RL 的损失、奖励、KL 和工作量检查始终生效。

## 接入模型服务

先按 [README](../README.md) 准备 `VERL_SRC`、`MODEL_PATH`、`TRAIN_FILE`、`VAL_FILE` 和训练环境。以下三组命令任选一组，示例使用两张 GPU。用已分配的逻辑卡号替换 `0,1`。在昇腾环境中改用 `--npus` 并参考[昇腾指南](ascend.md)。

给 `run` 加 `--check-only` 可以先做本地预检。去掉该选项会启动训练并调用所选模型。`baseline` 可以单独测量原始版本，无需配置调优模型。0.6 推荐使用 `python3 -m posttrain_rsi` 或已安装的 `posttrain-rsi` 命令，旧入口 `python3 -m verl_rsi` 和 `hv-rsi` 仍可用。

### Codex CLI

在执行账号下完成登录，确认 `codex` 在 `PATH` 中，或用 `CODEX_BIN` 指向可执行文件。

```bash
python3 -m posttrain_rsi run --adapter verl --repo "$VERL_SRC" --gpus 0,1 \
  --rollout-backend sglang --agent cli --rounds 1
```

[AgentClient](../posttrain_rsi/agents/client.py) 调用 `codex exec --json`。规划和阶段建议使用 `read-only`。Explorer 获得候选工作树的 `workspace-write` 权限。CLI 可能读取源码并将相关内容发给模型服务。工作树限制了版本变更的影响范围，文件级授权由程序在生成候选后复核。请在隔离环境运行，避免暴露其他项目、凭据或敏感数据。CLI 失败时客户端报告错误，不会绕过权限或伪造模型答复。

### OpenAI 兼容服务

从密钥管理工具注入 `OPENAI_API_KEY`，将 `CODEX_MODEL` 设为该服务支持的模型 ID。

```bash
export OPENAI_BASE_URL=https://api.openai.com/v1
export CODEX_ENDPOINT_STYLE=chat_completions
python3 -m posttrain_rsi run --adapter verl --repo "$VERL_SRC" --gpus 0,1 \
  --rollout-backend sglang --agent openai --model "$CODEX_MODEL" --rounds 1
```

默认使用 `/chat/completions`。服务支持 Responses 时改用 `CODEX_ENDPOINT_STYLE=responses`，客户端会请求 `/responses`。Responses 和 CLI 可通过 `CODEX_REASONING_EFFORT` 设置推理强度，默认 `high`。服务不支持时可置空。

使用内部网关时，`CODEX_BASE_URL` 优先于 `OPENAI_BASE_URL`，`CODEX_API_KEY` 优先于 `OPENAI_API_KEY`。请核对地址和密钥属于同一服务。地址中不要包含凭据、查询参数或片段。

### Anthropic 兼容服务

注入 `ANTHROPIC_API_KEY`，将 `ANTHROPIC_MODEL` 设为实际模型 ID。系统指令与对话消息分开发送。

```bash
export ANTHROPIC_BASE_URL=https://api.anthropic.com/v1
python3 -m posttrain_rsi run --adapter verl --repo "$VERL_SRC" --gpus 0,1 \
  --rollout-backend sglang --agent anthropic --model "$ANTHROPIC_MODEL" --rounds 1
```

该模式默认追加 `/messages`，读取 `ANTHROPIC_VERSION` 和 `ANTHROPIC_MAX_TOKENS`，默认值分别为 `2023-06-01` 和 `8192`。两种 HTTP 模式都可以通过 `CODEX_PROXY` 指定代理。

## HTTP Explorer 的输出协议

服务不能自行浏览本地工作树。它只接收客户端构造的消息。默认只允许当前分支的参数，生成侧可以返回下列 JSON。

```json
{"knobs": {"gpu_memory_utilization": 0.45, "max_num_seqs": 128}}
```

训练侧开放 `ppo_max_token_len_per_gpu` 和 `log_prob_max_token_len_per_gpu`。未指定的值保持不变。参数名、类型和上下界由[适配器](../posttrain_rsi/adapters/verl.py) 声明。没有可信建议时可返回 `{"knobs": {}}`。

只有在明确允许执行候选源码时，才给 `run` 加 `--allow-source-edits`。此时 HTTP Explorer 可以单独返回 `file_edits`，也可以同时返回 `knobs`。以下示例仅演示训练分支的协议，假设目标模块已存在且旧文本唯一匹配。

```json
{
  "file_edits": [
    {
      "path": "verl/workers/engine/megatron/example.py",
      "old": "prefetch = 1",
      "new": "prefetch = 2"
    }
  ]
}
```

- `old` 必须非空且在原文件中恰好出现一次。整文件新建或替换使用 `path` 和 `content`。每个路径只允许出现一次。缺少可靠上下文时应放弃该项修改。
- 路径相对于候选工作树，必须同时符合节点声明和分支授权。veRL 仅开放当前推理后端或训练分支声明的 `.py` 文件。拒绝越界路径、符号链接、硬链接目标、重复字段、未知字段和通过源码编辑接口改配置的请求。
- 一次最多 16 项源码编辑，单文件上限 512 KiB。Explorer 返回的 JSON 文本和待写入内容总量各限 2 MiB。程序先检查整批内容，再写入并回读。源码会在后续试验中执行，路径校验无法证明代码行为安全。

## 引用外部技能库与经验库

使用 `cli`、`openai` 或 `anthropic` 时，运行方可以分别提供两份只读 JSON 索引。`--skill-index` 记录如何分析性能、定位瓶颈和设计验证步骤，`--knowledge-index` 记录已有优化经验及适用条件。可以只提供其中一份。两份文件使用相同结构，下例是一条技能记录。

```json
{
  "records": [
    {
      "id": "rollout-wait",
      "title": "区分生成耗时与排队等待",
      "summary": "对齐生成阶段时间线与队列深度，再决定是否调整并发上限。",
      "tags": ["sglang", "rollout"]
    }
  ]
}
```

每份索引使用 UTF-8 编码，上限 8 MiB。`id`、`title` 和 `summary` 必须是非空字符串。`id` 在同一份索引中唯一，不能包含空白或方括号。`tags` 可省略，提供时应为非空字符串组成的列表。

将 `SKILL_INDEX` 和 `KNOWLEDGE_INDEX` 指向已准备好的索引。以下命令还启用了只读阶段规划。

```bash
python3 -m posttrain_rsi run --adapter verl --repo "$VERL_SRC" --gpus 0,1 \
  --agent cli --skill-index "$SKILL_INDEX" --knowledge-index "$KNOWLEDGE_INDEX" \
  --agent-stages --rounds 2
```

使用 YAML 配方时，将下面的字段加入配方顶层。相对路径以配方所在目录为准。

```yaml
skill_index: ./references/skills.json
knowledge_index: ./references/knowledge.json
agent_stages: true
```

[任务准备代码](../posttrain_rsi/tasks/rl_runner.py) 在 `adapter.json` 中固定索引的绝对路径和文件内容的 SHA-256。[构建任务](../posttrain_rsi/tasks/rl.py) 时会重新读取并核对摘要，首次运行和续跑均需原路径可读、内容一致。如果需要更换索引，应新建一次运行。索引提供检索材料，框架不会执行索引里的文字或向索引写入实验结果。命中的摘要可能作为提示发送给模型。

未指定索引时，仍可通过 `HV_RSI_MEMORY_SKILL_CMD` 或 `HV_RSI_MEMORY_SKILL_URL` 使用已有的 Memory Skill 查询接口，HTTP 令牌由 `HV_RSI_MEMORY_SKILL_TOKEN` 提供。只要显式指定任意一个索引，旧的命令与 HTTP 查询渠道便同时停用。此限制只影响外部经验查询，调优模型服务仍按 `--agent` 选择。

## 会话、历史与人工指令

[任务会话](../posttrain_rsi/kernel/session.py) 在一次运行内共享计划、候选摘要和实测裁决，默认保留最近 32 条，每条最多 1,200 个字符，随检查点恢复。规划和探索会参考最近两轮裁决。Explorer 直接接收本轮计划，调用时关闭历史回放，避免并行分支相互传递私有对话。

`session_history.jsonl` 保存模型请求、回复及用量，含 `file_edits` 的答复正文会被占位文本替换。服务未返回完整用量时，估算结果标为 `usage.estimated`。[经验库](../posttrain_rsi/agents/memory.py) 独立管理跨轮次与跨任务可复用的记录，可选接入外部经验查询。配置、日志摘要、历史经验和人工指令可能进入模型请求，分享前请检查运行目录的敏感信息。

将 `RUN_DIR` 指向当前运行目录，可在轮次边界向使用模型的任务追加持续指令。

```bash
python3 -m posttrain_rsi direct "$RUN_DIR" "优先检查生成阶段的等待时间，保持训练负载不变"
```

[客户端测试](../tests/test_agents.py) 和[节点测试](../tests/test_kernel_agents.py) 使用受控样例验证权限、通信、编辑范围与失败处理。[HTTP 集成测试](../tests/test_http_campaign.py) 只连接本地模拟服务，不验证真实账号、余额或线上模型。
