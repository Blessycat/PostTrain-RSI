# PostTrain-RSI

**项目状态 · 开发中**

PostTrain-RSI 是一个面向大模型后训练的自动性能调优框架。它让多个智能体根据基线和性能分析结果定位瓶颈、尝试修改配置或代码，再用相同的工作负载和质量标准复测，保留经验证的改进。

## 架构设计

```mermaid
flowchart TB
    T["任务适配层<br/>定义优化目标、可修改范围与验收标准"]
    subgraph K["RSI 通用内核"]
        direction TB
        C["迭代控制与工作流调度"]
        A["多智能体协作<br/>分析瓶颈 · 并行探索 · 共享经验"]
        E["候选管理<br/>隔离改动 · 初筛与合并"]
        J["结果判定<br/>核对质量 · 比较性能 · 采纳改进"]
        C --> A --> E
        J -->|反馈下一轮| C
    end
    S["外部 Skill 库<br/>性能分析与调优方法"]
    B["外部知识库<br/>优化案例与历史经验"]
    F["框架适配层<br/>组织训练与推理 · 采集指标"]
    R["实验运行环境<br/>独立进程或 RSIPod 驻留执行"]

    T --> C
    S -.-> A
    B -.-> A
    E -->|提交候选| F
    F <-->|执行与测量| R
    F -->|基线与候选实测结果| J

    classDef task fill:#E3ECF8,stroke:#819DBF,color:#233F61
    classDef core fill:#E2F2EB,stroke:#70A694,color:#1D5045
    classDef agent fill:#FBE9DD,stroke:#C99B7B,color:#70452C
    classDef library fill:#F0EAF8,stroke:#AA95C4,color:#574272
    class T,F,R task
    class C,E,J core
    class A agent
    class S,B library
    style K fill:#FAFEFC,stroke:#9DC5B7,color:#1D5045
```
