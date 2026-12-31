# 用 Recipe + Gate 接入一个新工程

准备一份能在本机运行的干净 Git 工程。安装本项目后，用 `posttrain-rsi up` 指向它。目标框架可以由用户脚本自行启动。控制器只需要可验证的测量和允许探索的文件范围。

- **Recipe** 描述代码位置、优化目标、硬件、可修改范围、评价方法和预算。
- **Gate** 是独立验收脚本。它从候选目录启动实际工作负载，检查结果并返回原始指标。
- **内核** 负责隔离副本、并行调度、合并、完整复验、成对复测和采纳。权重、数据和依赖版本由任务固定。

## 先跑一个完整样例

在本项目根目录，用一个尚不存在的目录运行以下示例。

```bash
python3 examples/recipe_gate/demo.py ../recipe-demo
```

示例创建全新的本地 Git 工程，使用[配方](../examples/recipe_gate/job.yaml)和[独立 Gate](../examples/recipe_gate/gate.py)比较 JSON 编码后的真实字节数。三轮改动事先声明，无模型请求。第二轮刻意丢掉字段，Gate 必须拒绝它。每个晋升候选都要和前一最优版本成对复测。这个例子只验证软件行为，不能用来推断训练加速。

## 接入自己的工程

```bash
posttrain-rsi init --generic job.yaml
# 编辑 job.yaml，再执行以下命令
posttrain-rsi up job.yaml --check-only
posttrain-rsi up job.yaml --baseline-only
# 使用上一条命令返回的 run 路径
posttrain-rsi resume /path/to/run
posttrain-rsi status /path/to/run
posttrain-rsi export /path/to/run --out measured.html
```

直接执行 `posttrain-rsi up job.yaml` 会自动测量基线并开始迭代。`--check-only` 做配置、工作流和仓库检查，不调用模型、执行训练或验证设备可用性。`--baseline-only` 测量后暂停在第 0 轮。使用现成脚本或命令测基线，无需模型凭据。恢复复用私有副本、检查点和脚本快照。

```yaml
repo: ./project
out: ./runs
goal: 在相同负载和数值要求下提升训练吞吐
metric: {name: tokens_per_s, direction: max, unit: tokens/s}
eval:
  gate: ./verify.py
  constraints:
    loss: {max_abs_delta: 0.05}
    reward: {max_drop: 0.15}
    tokens: {max_rel_delta: 0.02}
scopes:
  sampling: [src/rollout/**/*.py]
  actor: [src/training/**/*.py]
hardware:
  npus: "0,1"
rounds: 4
confirm_pairs: 1
min_gain: 0.02
```

示例路径、容差和设备仅示意，按任务更换。配置文件中的路径相对于配方目录。命令行覆盖的路径相对于启动目录。省略硬件时使用 CPU。`hardware.gpus` 和 `hardware.npus` 只能选一个，可列出 1、2、4、8 或 16 个不同的设备 ID。调度器为完整验证申请全组设备。工作流允许同时修改不同副本，共用同一组卡的试验排队执行。

## 选择测量入口

### 1. 优先使用现成的验收脚本

```bash
posttrain-rsi up --repo ./project --gate ./verify.py \
  --metric tokens_per_s --direction max --scope 'src/**/*.py' --npus 0,1
```

支持 Python 和 Bash 文件。框架在独立候选目录中执行 `python gate.py <候选目录> <probe|full>` 或相应 Bash 命令。脚本放在工程外更便于维护。脚本路径选定后，框架把内容复制到运行目录，在每次测量前后核验 SHA-256。放在目标工程内的原脚本也会加入禁止编辑的列表。

脚本成功需要正常退出，并在标准输出中写一条以 `GATE_METRIC ` 开头的记录。建议使用以下 JSON 形式。

```python
# 此例约定 train.sh 的最后一行是含质量结论及原始计数的 JSON
import json
import os
from pathlib import Path
import subprocess

trial = Path(os.environ["RSI_TRIAL_DIR"])
with (trial / "train.log").open("w") as stream:
    subprocess.run(["bash", "train.sh"], stdout=stream, check=True)
row = json.loads((trial / "train.log").read_text().splitlines()[-1])
print("GATE_METRIC", json.dumps({
    "accepted": row["quality_passed"], "tokens_per_s": row["tokens"] / row["seconds"],
    "loss": row["loss"], "reward": row["reward"], "tokens": row["tokens"],
}, allow_nan=False))
```

上面展示工程接口，完整可执行的脚本见[示例](../examples/recipe_gate/gate.py)。质量结果使用布尔值，主指标必须是有限正数。也能识别 `GATE_METRIC accepted=true size=42` 这样的字段。重复记录、缺字段、无效值和非零退出都会阻止晋升。脚本提供的版本、试次 ID 和采纳意见不会取代内核的证据。

| 变量 | 含义 |
|---|---|
| `REDRSI_REPO_PATH` | 候选工作目录，也是进程启动目录 |
| `REDRSI_RUNG` | 初筛为 `probe`，其他测量为 `full` |
| `RSI_PHASE` | `baseline`、`probe`、`full`、`reference` 或 `confirm` |
| `RSI_TRIAL_DIR` | 该次测量的独立目录，训练日志、缓存和结果写在这里 |
| `REDRSI_RUN_DIR` | 当前优化任务的运行目录，勿修改其中的控制文件 |

不要把探针日志、检查点和缓存写进候选目录。训练进程要继承调度器分配的设备范围。工作树中新增的文件可能被视为候选改动，导致验证失败。

### 2. 从现有训练命令构建验收

没有 `eval.gate` 时可以指定 `eval.cmd`。命令使用参数列表或可拆分的字符串，默认不经过 Shell。用 `bash train.sh` 启动已有脚本。训练入口用相对路径指向候选目录中的代码，不能硬编码原仓库的路径。

```yaml
repo: ./project
goal: 提高每秒有效 token 数
metric: {name: tokens_per_s, direction: max, unit: tokens/s}
eval:
  cmd: [bash, train.sh]
  window: {steps: 5, warmup: 1, numerator: tokens, denominator: seconds}
  constraints:
    train/loss: {max_abs_delta: 0.05}
    tokens: {max_rel_delta: 0.02}
scopes:
  training: [engine/**/*.py]
```

- **单条汇总**　省略 `window`。若没有 `GATE_METRIC`，读取最后一条非空行的 JSON 对象或 `key=value` 字段。命令必须给出布尔验收结果或在配方中明确声明数值约束。仅退出成功不能获得有效分数。
- **逐步测量**　指定 `window` 和至少一个质量约束。支持 `GATE_CURVE {"step":1, ...}`，也支持 RedRSI 风格的 `=> step 1: {...}`、`=> perf 1: {...}` 和 `=> rollout 1: {...}`。同一步可合并不同来源的互补字段。要求步号完整覆盖 1 到 steps，拒绝重复或缺失测量。同一窗口不能再提供总分。
- **性能**　示例按预热后所有 tokens 之和除以所有 seconds 之和计量。省略分子和分母时取预热后原始主指标的算术平均值。两个字段必须成对提供。
- **质量**　逐步模式对所有步执行门槛检查，包含预热步。绝对上下界用 `min` 和 `max`，与对应基线的差异用 `max_abs_delta`、`max_drop` 或 `max_rel_delta`。相对容差以基线绝对值为分母，基线为零时仅允许差值为零。成对复测还与同一对中的参考窗口比较。

若日志不符合以上格式，提供独立脚本来解析。这里没有根据模糊日志猜测训练速度、自动推断训练阶段或把时间替换成估算值的逻辑。

### 3. 只给出优化目标

```bash
posttrain-rsi up --repo ./project --goal '保持验证损失不升高，降低训练单步时间' \
  --metric step_time_s --direction min
```

缺少 Gate 和命令时，框架让只读智能体生成 Python 验收脚本。可以在配方中用 `eval.rule` 补充自然语言验收要求。默认只返回草案位置与摘要，确认脚本的真实工作负载、数据范围和计算方式后，在同一命令末尾加上 `--gate /path/to/gates/gate.py`。若已在可信隔离环境授权自动执行生成代码，可在首次启动时明确传入 `--allow-generated-gate`。

生成代码和用户脚本都在训练环境中以当前用户权限执行，工作树隔离不等于系统权限隔离。不要在配方、命令行或脚本中放入密钥。CLI 智能体可按授权查看候选目录。HTTP 模型只收到提示中的信息，无法自行读取本地仓库。缺少工程上下文时应提供脚本。

## 工作流与交付

默认用已配置的 CLI 智能体。也可指定 `agent: {backend: openai, model: ...}` 或 `anthropic`，使用现有的[模型配置与权限边界](agents.md)。`skill_index`、`knowledge_index` 可以引用外部只读索引。任务共享会话随检查点保存。工作流模板由项目维护。

- `scopes` 的每个角色生成一对探索和初筛节点，文件模式相对候选根目录。省略时只允许 `**/*.py`。建议精确列出允许改动的部分，把验收代码、数据和负载定义留在范围外。脚本、配方及命令中直接引用的工程文件会额外受到保护。HTTP 改动和离线编辑也要经过范围检查。
- `rounds` 默认 1，`timeout` 默认 3600 秒，`confirm_pairs` 和 `min_gain` 默认 0。候选须同时超过起始基线和当前最优，满足最小增益。要求复测时每一对都必须通过。选择 `adaptive: true` 可调整分支数量，选择 `fixed_workflow: true` 可关闭演进。
- 可用 `candidates` 代替模型，按轮提供由 `path` 与 `content` 或 `old`、`new` 构成的文件改动。此时不请求模型，所有分数仍由实际运行产生。执行过程中只允许改动明确授权的候选文件。
- `report.html` 随基线、轮次和终态更新。单独的 HTML 或 ZIP 导出只包含状态与筛选后的数字。原始输出在 `trials/*/`，最终获胜的累积补丁在 `best.patch`。无收益时不生成补丁。保留原运行目录可恢复，不要把可能包含命令、代码或日志的目录直接公开。
- `resume` 从已提交轮次恢复，不恢复训练中的权重或优化器。外部模型、数据、命令依赖与环境必须使用相同的不可变版本。框架核验配方、脚本和试验版本，不能证明所有外部输入的内容相同。

旧版 veRL 配方和 `run`、`baseline` 命令保留。已有 `--check` 仍作为额外否决条件。新入口的 `eval.gate` 可独立提供完整测量。两条路径共用 [RSIController](../posttrain_rsi/kernel/controller.py) 和 [Judge](../posttrain_rsi/kernel/judge.py)。

接入顺序与脚本协议参考 [RedRSI-RL 的 CLI](https://github.com/redai-studio/RedRSI-RL/blob/ad8ba7bac6747e849553eeb49ab87dcdd6450c6e/core/redrsi_cli.py#L337-L348) 和 [Gate 执行器](https://github.com/redai-studio/RedRSI-RL/blob/ad8ba7bac6747e849553eeb49ab87dcdd6450c6e/evaluation/gate_runner.py#L9-L31)。两个项目的 YAML 字段和输出校验有差异，请按本文配置。
