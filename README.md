# MemoryH

**面向 LLM 与智能体的嵌入式版本化记忆存储与多阶段检索引擎（Rust Core + Python Bindings）**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Rust](https://img.shields.io/badge/Rust-1.89%2B%20(Edition%202024)-orange.svg)](Cargo.toml)
[![Python](https://img.shields.io/badge/Python-3.12%2B-3776AB.svg)](pyproject.toml)

MemoryH 将**版本化持久化日志存储**、**双路混合召回索引**、**后台双粒度记忆蒸馏**与**证据窗交叉重排**收敛在单个嵌入式 Rust 引擎内：

- **可审计的记忆生命周期**：原生支持 `Put`、`Replace`（原子更正）与 `Retract`（撤回），每次检索均锁定单一 MVCC 快照，绝不泄露已被更正或晚于提问日的版本，同时保留完整历史供按版本/修订号追溯。
- **高吞吐低内存存储内核**：自定义追加式 `.mhl` 段日志 + `.mhi` 内存映射封段索引（64 KiB 惰性 CRC 校验）+ 无定时器机会式组提交（8 写者 **1,410 req/s**）+ 原文 LRU 与 4 KiB 对齐块缓存（热读 P50 **0.33 µs**）。
- **零精度损失的压缩向量与分区索引**：活跃向量 `≤ 19,999` 时采用 WAL 支撑的 **SQ8 标量量化 + ARM NEON 点积初筛 + 双侧量化残差上界复算**（百万行 1,024 维精确扫描 **28.61 ms**，内存减半且 Top-K 与 FP32 100% 一致）；`≥ 20,000` 时后台无锁构建 Google **ScaNN** 分区索引与 50 ms 增量合并。
- **单机 2.4 GiB 轻量模型栈实现 SOTA 级长记忆问答**：在单台 **16 GB Apple M4** 本机运行 `Qwen3.5-2B` + `Qwen3-Embedding-0.6B` + `Yuanbao-Reranker-0.6B`，在 **LongMemEval-S（500 题）** 上取得 **93.6%（468/500）** 端到端准确率（宏平均 **95.9%**），平均作答上下文仅 **4,958 tokens**。
- **灵活的跨平台推理路由**：编码、重排与四个生成角色（`Plan` / `FollowUp` / `Inventory` / `Distill`）可独立选择进程内 `ggml-metal` / `ggml-cuda` C ABI、CPU ONNX Runtime、OpenAI/vLLM/SGLang 兼容 HTTP 服务或宿主语言回调。

---

## 目录

- [核心性能指标速览](#核心性能指标速览)
- [最新跑分结果与评测环境](#最新跑分结果与评测环境)
  - [评测软硬件与模型环境](#1-评测软硬件与模型环境)
  - [LongMemEval-S 500 题端到端结果（93.6%）](#2-longmemeval-s-500-题端到端结果)
  - [存储、向量检索与推理专项基准详解](#3-存储向量检索与推理专项基准详解)
- [系统架构设计](#系统架构设计)
  - [总体架构图](#1-总体架构图)
  - [自适应多阶段检索与多跳取证流水线](#2-自适应多阶段检索与多跳取证流水线)
  - [五大核心子系统详解](#3-五大核心子系统详解)
  - [源码目录结构](#4-源码目录结构)
- [快速开始与集成指南](#快速开始与集成指南)
  - [一键复测与本地模型准备](#一键复测与本地模型准备)
  - [本地 Qwen 检索（Rust API）](#本地-qwen-检索)
  - [Python 绑定（`memoryh_store`）](#python-绑定)
  - [切换生成模型与分离式推理部署](#切换生成模型与分离式推理部署)
  - [基础存储引擎与中文 BGE（`Store` / `BgeStore`）](#基础存储引擎与中文-bge)
- [复现全部基准测试](#复现全部基准测试)
- [开源协议](#开源协议)

---

## 核心性能指标速览

以下关键指标均在单台 **16 GB Apple M4（macOS 27.0.1 `arm64`，APFS SSD）** 上实测：

| 维度 | 路径 / 规模 | 实测核心指标 | 对比或资源开销说明 |
| --- | --- | --- | --- |
| **CPU 交叉重排延迟** | `Qwen3-Embedding` + `MiniLM`（CPU INT8） | P50 **57.21 ms** · P95 **161.13 ms** | 纯 CPU 双路召回 + 交叉编码重排 |
| **GPU 快路径与早停检索** | `Qwen` + `Yuanbao`（`ggml-metal` Q8_0） | 单事实快路径 **220 ms** · 早停查找 **1.98 s** | 快路径拆问 `0 ms`（编码 `29 ms` + 重排 `191 ms`） |
| **全链路多跳长记忆检索** | LongMemEval-S 500 题（~492 轮/题） | P50 **11.52 s** · P95 **20.69 s** | 双路召回 P50 **2.1 ms**，动态组卡 **0.31–3.35 ms**，快照清点筛选 **0.035 ms** |
| **缓存与磁盘读取** | 原文 LRU / + `4 KiB` 块缓存 / `F_NOCACHE` | 热读 P50 **0.33 µs** · 块缓存首放 P95 **0.62 µs** · `F_NOCACHE` 冷读 P50 **8.62 µs** | 热读比 SQLite 快约 **9.5×**；`F_NOCACHE` 绕过系统页缓存 P95 **9.08 µs**（SQLite `15.54 µs`） |
| **并发持久化吞吐** | 8 写者 `SharedStore` 机会式组提交 | **1,410.0 req/s**（P95 **9.00 ms** · P99 **10.05 ms**） | 相对逐笔互斥同步提速 **5.55×**；突发齐达 **1,037.8 req/s** |
| **百万级向量精确扫描** | `1,000,000 × 1,024` 维（SQ8 + NEON + WAL 复算） | 热查中位数 **28.61 ms**（`19,999` 行 NEON 点积 **1.96 ms**） | 对比 FP32（`558.52 ms`）提速 **19.5×**，Top-16 顺序 **100% 一致** |
| **冷启动与内存 / 磁盘开销** | `100K` / `1M` 行 `.mhi` 封段快照 | 冷打开 **161 ms（318 MiB）** / **4.27 s（2.78 GiB）** | 百万行常驻向量仅 **1.05 GB**（FP32 为 `4.10 GB`），`.mhi` 磁盘额外开销仅 **0.181 GB**（WAL `4.18 GB`）；本机双路 `Q8_0` 权重 **1.28 GB**（含 2B 规划共 **2.42 GiB**，冷启动 **2.05 s**） |

---

## 最新跑分结果与评测环境

### 1. 评测软硬件与模型环境

仓库内最新全量端到端评测与存储/向量微基准均在以下单机环境下实测采集：

| 维度 | 配置详情 |
| --- | --- |
| **主机硬件** | Apple Silicon **M4**（10 核 CPU：4 性能核 + 6 能效核；集成 10 核级 Metal GPU；**16 GB 统一内存**） |
| **操作系统与文件系统** | macOS 27.0.1（Build `26A434`，`Darwin 27.0.0 arm64`），APFS SSD（全量端到端评测运行于外置 APFS 卷，存储微基准运行于内置 APFS 卷） |
| **编译与运行库** | `rustc 1.93.1`（`--release --locked`，Edition 2024）、`AppleClang 21.0.0`、`llama.cpp` / `ggml-metal` 固定构建 `b12779`（`-fa on -ngl 99`）、Google ScaNN 原生 C++ 桥接库、ONNX Runtime CPU `1.32.0`、`Python 3.14.3` |
| **本机检索模型栈（共 2.42 GiB）** | **规划/追索/清点/蒸馏**：`Qwen3.5-2B`（`Q4_K_M` GGUF，1.20 GiB，4 并发槽位，`--cache-prompt`）<br>**稠密向量编码**：`Qwen3-Embedding-0.6B`（`Q8_0` GGUF，610 MiB，1,024 维 LAST pooling，`ggml-metal` 双实例）<br>**交叉重排**：`Yuanbao-Reranker-0.6B`（`Q8_0` GGUF，610 MiB，`yes − no` logit 差，前缀 KV 共享，batch 16） |
| **LongMemEval-S 作答与判分** | 对齐 [EverOS `d2b74780`](https://github.com/EverMind-AI/EverOS/blob/d2b74780a443c6d7304ca9aa1bfdf36fdc6d7c9b/benchmarks/configs/longmemeval.toml) 协议：作答模型 `gpt-5.6-terra`（`reasoning_effort="xhigh"`，上限 `32,768` tokens），裁判模型 `gpt-4o-mini-2024-07-18`（温度 `0`，单次 hybrid 判分） |

---

### 2. LongMemEval-S 500 题端到端结果

在原版 LongMemEval-S 的 **500 份隔离多会话历史**（共 246,918 轮双人对话，每题中位数 492 轮 / 50 个会话，含 30 道 `_abs` 拒答题）上，每题从空库独立写入并检索，向作答端交付 4,096-token 预算内的逐字证据块（`DeliveryBlock`）：

| 系统 / 路线 | 检索与交付单元 | 作答模型 | 平均输入 Tokens | Overall Accuracy | Task-Averaged |
| --- | --- | --- | ---: | ---: | ---: |
| **MemoryH（Qwen + Yuanbao，最新）** | 双路召回 + Yuanbao 重排 + 逐字证据块 | GPT-5.6 Terra（`xhigh`） | **4,958** | **468/500（93.6%）** | **95.9%** |
| [EverOS 官宣基线](https://github.com/EverMind-AI/EverOS/blob/d2b74780a443c6d7304ca9aa1bfdf36fdc6d7c9b/benchmarks/README.md) | 多轮检索，最多 20 个归纳 episode | Gemini 3.6 Flash | — | 94.0% | — |
| [MemoryH 早期 BGE + FTS5](longmemeval-results.md) | FTS5 + BGE 扁平向量 RRF，Top 5 完整会话 | `gpt-4o-2024-08-06` | 14,745 | 421/500（84.2%） | 85.7% |
| [官方 BM25 基线](longmemeval-results.md) | 会话级 BM25，Top 5 完整会话 | `gpt-4o-2024-08-06` | 14,312 | 366/500（73.2%） | 75.1% |

#### 分题型准确率与召回率明细

| 题型（Category） | 正确 / 总题数 | 准确率 | 关键评测统计 |
| --- | ---: | ---: | --- |
| `single-session-user`（单会话用户信息） | 70 / 70 | **100.0%** | 三个单会话子类全部满分（156/156） |
| `single-session-assistant`（单会话助手信息） | 56 / 56 | **100.0%** | 长助手回复保留首尾编码 + 证据窗重排 |
| `single-session-preference`（单会话用户偏好） | 30 / 30 | **100.0%** | 完整保留原始偏好语境 |
| `knowledge-update`（知识更新与更正） | 77 / 78 | **98.7%** | 结合会话日期与相邻轮次上下文对齐最新状态 |
| `temporal-reasoning`（跨期与时间推理） | 122 / 133 | **91.7%** | 重排输入注入提问日与候选会话日相差天数 |
| `multi-session`（多会话综合与清点） | 113 / 133 | **85.0%** | 子问保底、条件多跳（96 题触发）与原子项清点协同 |
| **全量合计（Overall）** | **468 / 500** | **93.6%** | 拒答题 **27/30（90.0%）**；Top 20 会话全覆盖 **454/470（96.6%）** |

#### 单台 16 GB M4 本机建库与各阶段检索耗时（500 题实测）

| 阶段 | P50（中位数） | 均值 | P95 | 说明 |
| --- | ---: | ---: | ---: | --- |
| 常驻原生进程冷启动 | **2.05 s** | — | — | 加载双路 GGUF 权重、分词器与 ScaNN 动态库至 ready |
| 单题隔离建库（~492 轮） | **40.61 s** | 40.75 s | 44.34 s | 分词、实体继承、Qwen 0.6B Metal 编码与 WAL 提交 |
| 单题端到端检索（`search_s`） | **11.52 s** | 12.29 s | 20.69 s | 0 题超时失败；每题重排中位数 64 对（范围 24–114 对） |
| ├ 拆问规划 / 查询编码 / 双路召回 | 3.76 s / 44.6 ms / **2.1 ms** | — | 5.38 s / 100.2 ms / 3.0 ms | 拆问与编码并行；向量扫描 P50 仅 **1.8 ms** |
| └ Yuanbao 打分 / 交付块打包 | 5.81 s / **21.4 ms** | — | 12.14 s / 31.5 ms | 404 题一跳完成，96 题触发二跳追索 |

完整分阶段统计、SHA-256 校验清单与协议细节见 **[LongMemEval-S（EverOS 协议）完整评测报告](longmemeval-everos-results.md)** · **[500 题逐题原始数据归档（脱敏）](longmemeval-everos-raw.tar.gz)**；早期 GPT-4o 会话级对照见 **[早期 LongMemEval-S 报告](longmemeval-results.md)**。

---

### 3. 存储、向量检索与推理专项基准详解

以下专项基准均在同一台 **16 GB Apple M4（macOS 27.0.1 `arm64`）** 上实测：

#### 百万级向量精确扫描与 `.mhi` 封段快照恢复

| 基准项 | 对照基线 | MemoryH 优化路径 | 核心收益 |
| --- | --- | --- | --- |
| **1,000,000 × 1,024 维精确召回** | FP32 + Accelerate：**558.52 ms**（内存 **6.53 GB**） | **SQ8 + NEON `sdot` + WAL 原向量复算**：**28.61 ms**（内存 **3.47 GB**） | 热查提速 **19.5×**，常驻向量内存从 4.10 GB 降至 **1.05 GB**，Top-16 顺序 **100% 一致** |
| **100,000 条记录冷打开** | 完整 WAL 重放：394 ms / 703 MiB | **`.mhi` 封段快照映射**：**161 ms** / **318 MiB** | 启动提速 **2.45×**，物理内存占用降低 **54.8%** |
| **1,000,000 条记录冷打开** | 完整 WAL 重放：8.34 s / 6.68 GiB | **`.mhi` 封段快照映射**：**4.27 s** / **2.78 GiB** | 启动提速 **1.95×**，物理内存占用降低 **58.4%** |

#### 并发组提交、多级缓存与本地推理演进

| 模块 | 实测指标 | 详细报告 |
| --- | --- | --- |
| **并发组提交（Group Commit）** | 8 写者连续提交吞吐从 `254.3` 升至 **1,410.0 req/s（5.55×）**，`fsync` 次数从 5,120 合并至 **938**，P99 延迟从 `622.98 ms` 降至 **10.05 ms**；`SIGKILL` 强杀恢复版本零丢失 | [组提交报告](group-commit-results.md) |
| **原文 LRU + 4 KiB 块缓存** | 内存热读 P50 **0.33 µs** / P95 **0.38 µs**（对比 SQLite 3.17 / 3.58 µs 快约 **9.5×**）；首次回放开启 4 KiB 块缓存后 P95 从 `9.08 µs` 降至 **0.62 µs**（命中率 **98.41%**） | [存储对照](storage-results.md) · [块缓存报告](storage-block-results.md) |
| **`ggml-metal` C ABI 与打包蒸馏** | 相对 TorchScript 冷启动从 `70.60 s` 降至 **3.51–7.63 s**，80 对 Yuanbao 重排从 `10.70 s` 降至 **4.72 s**；409 轮对话写入 **34.85 s**，后台 L1 蒸馏追平从 `124.08 s`（31 次请求）降至 **54.41 s**（17 次打包请求） | — |
| **清点原子项快照与重排早停** | 409 轮历史补建原子项快照后，相机清点筛选耗时从在线抽取的 `6.27 s` 降至 **0.035 ms**，整题端到端耗时从 `8.38–8.53 s`（64 对重排）降至 **2.65–2.80 s**（24 对早停）；新写入未追平记录自动增量在线补抽 | — |
| **中文合成记忆与 LoCoMo 评测** | 21 道中文多分支/同义改写/记忆更正题 Top-3 全证据命中 **21/21（100%）**，Top-1 **18/21**，禁用旧版本误召回 **0 次**；同时保留 LoCoMo 1,986 题发言级召回与二叉树 Beam 对照 | [ScaNN 报告](scann-results.md) · [Yuanbao 报告](yuanbao-results.md) · [早期 Qwen 基线](qwen-results.md) · [中文逐题报告](results.md) · [LoCoMo 报告](locomo-results.md) · [Beam 对照](locomo-beam-results.md) |

---

## 系统架构设计

### 1. 总体架构图

MemoryH 采用**主库权威 WAL + 异步派生视图旁库 + 快照隔离多阶段检索**的分层架构。所有派生索引（`.mhi` 封段文件、ScaNN 分区、`.memoryh-views-v2/` L1 摘要与清点原子项）均以主库不可变记录 ID 和修订号为唯一真源，支持损坏自愈与跨精度重编码。

```mermaid
flowchart TB
    subgraph Client["宿主接入层 (Rust Crate / PyO3 memoryh_store)"]
        WriteAPI["写入与版本演进 API (apply / ingest: Put, Replace, Retract)"]
        ReadAPI["检索与交付 API (retrieve / retrieve_with_context / search_blocks)"]
    end

    subgraph Storage["版本化存储与 MVCC 快照内核 (src/lib.rs, log.rs, group.rs, checkpoint.rs, cache.rs)"]
        GC["机会式组提交队列 (SharedStore: 最多 64 请求 / 1 MiB 共享 fsync)"]
        WAL["追加式段日志 (.mhl WAL: 修订号 + CRC32 帧校验)"]
        MHI["封段内存映射索引 (.mhi MHIDX003: 64 KiB 惰性校验)"]
        Cache["双层内存缓存 (字节预算原文 LRU + 4 KiB 对齐块缓存)"]
        Snap["无锁 MVCC 读取快照 (im 持久化结构: heads + 活跃位图)"]
    end

    subgraph Index["双路混合召回索引层 (src/retrieval/)"]
        BM25["词法索引 (Jieba 分词 + Block-Max BM25 + 前 16 轮实体继承)"]
        SQ8["精确向量层 (≤19,999 行: WAL SQ8 + NEON sdot + FP32 残差上界复算)"]
        ScaNN["大规模近似层 (≥20,000 行: 原生 ScaNN 分区 + 50 ms 后台增量索引)"]
    end

    subgraph Derived["后台双粒度派生旁库 (.memoryh-views-v2/ · src/qwen/distilled/)"]
        Cursor["增量修订游标 (RevisionCursor 续读主库提交)"]
        Distiller["打包窗口蒸馏器 (每包最多 4 窗 / 32 轮, GBNF 强约束)"]
        L1["L1 结构化摘要 (事件 / 关系 / 偏好 / 限期计划 + 行号与时限引文)"]
        Atoms["核验清点原子项快照 (六字段定长元组: 实体 / 持有人 / 状态 / 日期)"]
        Rollup["查询时动态组卡 (偏好时间线 / 实体卡 / 宽域事件时间线)"]
    end

    subgraph QueryPipe["自适应多阶段检索与交付层 (src/qwen/)"]
        Planner["意图识别与子问规划 + 条件多跳追索 (hop.rs)"]
        Rerank["证据窗交叉重排 (Yuanbao 512-token 集中窗 + 级联早停)"]
        InvVerify["清点条件过滤 + 未覆盖尾部在线补抽 (atoms.rs)"]
        Delivery["逐字证据块组装 (DeliveryBlock: 锚点轮 + 可见邻轮合并, 4K 预算)"]
    end

    subgraph Backends["可插拔跨平台推理与四角色路由层 (src/qwen/mps/, adapters.rs, llm/)"]
        NativeGPU["进程内 GGML C ABI (Apple Metal / Linux CUDA, 共享前缀 KV)"]
        ORT["本地 CPU ONNX Runtime (INT8 / FP16 多会话长度分桶)"]
        Remote["OpenAI / vLLM / SGLang 兼容 HTTP 与宿主 Callback 适配器"]
    end

    WriteAPI --> GC --> WAL
    WAL --> MHI
    WAL --> Snap
    MHI --> Snap
    WAL --> Cache
    WAL --> Cursor --> Distiller
    Distiller --> L1 & Atoms
    L1 --> Rollup

    Snap --> BM25 & SQ8 & ScaNN & Rollup
    ReadAPI --> Planner
    Planner --> BM25 & SQ8 & ScaNN & L1 & Rollup
    BM25 & SQ8 & ScaNN & L1 & Rollup --> Rerank
    Atoms --> InvVerify
    Rerank --> InvVerify --> Delivery
    Cache --> Delivery

    Distiller -.-> Backends
    Planner -.-> Backends
    Rerank -.-> Backends
    InvVerify -.-> Backends
```

---

### 2. 自适应多阶段检索与多跳取证流水线

单次查询在同一个不可变读取快照上完成从规划、双路多粒度召回、证据窗重排、条件追索到上下文打包的全过程：

```mermaid
flowchart LR
    Q["用户问题 + 可选提问日期 (QueryContext)"] --> Gate{"快路径准入判断"}
    Gate -- "明确单问" --> EncOnly["整题向量编码 + 词法分词"]
    Gate -- "复合 / 时间 / 清点 / 建议" --> PlanPar["并行: Qwen3.5-2B 规划拆问 + 整题/子问编码"]

    EncOnly & PlanPar --> Recall["多角度双路召回 (每路 128 向量 + 32 BM25) + L1 摘要展开 + 动态时间线组卡"]
    Recall --> Cascade["Yuanbao 证据窗重排 (首批 24 对 → 按证据饱和度早停或扩展至 64 对)"]

    Cascade --> Route{"分支判别"}
    Route -- "缺少桥接事实 / 子问强弱悬殊" --> Hop2["核验已读锚点 → 生成追问 → 同快照二跳/三跳取证"]
    Route -- "清点题 (Inventory)" --> Inv["匹配快照已核验原子项 (<0.1ms) + 仅对新原话在线补抽"]
    Route -- "证据充分" --> Pack["子问保底 + 会话多样性排序 + 邻轮展开打包 (DeliveryBlock)"]

    Hop2 --> Pack
    Inv --> Pack
```

---

### 3. 五大核心子系统详解

#### （1）版本化持久存储与 MVCC 快照层（`Store` / `SharedStore`）
- **追加式段日志与崩溃恢复（`log.rs`、`format.rs`）**：每次非空事务分配递增修订号，将记录原文、逻辑键、前驱版本与可选向量写入带长度与 CRC32 校验的二进制帧（默认单段目标 `64 MiB`）。启动恢复自动截断末尾未写完整的半帧，并对完整帧校验失败显式报告损坏。
- **可追溯记忆版本语义（`lib.rs`）**：每条记忆由逻辑键 `key` 和永不复用的不可变 `id` 标识。`Replace` 与 `Retract` 强制校验 `expected_id`，杜绝并发覆盖丢失；支持 `get_at(key, revision)` 时点查询、`get_by_id(id)` 历史原文读取及 `visit_mutations_since(RevisionCursor)` 增量订阅。
- **无定时器机会式组提交（`group.rs`）**：多线程克隆 `SharedStore` 并发写入时，首个写者直接充当本批 Leader，自动合并等待队列中最多 `64` 个请求或 `1 MiB` 负载共享一次 `fsync`；单写者零等待立即落盘，所有调用方在磁盘同步且快照发布后才收到各自的独立修订号。
- **`.mhi` 封段索引与双层缓存（`checkpoint.rs`、`cache.rs`）**：段文件封存时原子生成 `MHIDX003` 内存映射索引（含紧凑倒排表与 WAL 向量偏移，按 `64 KiB` 块首次访问惰性校验 CRC），活跃段增量保存在 `im` 写时复制结构中以提供零拷贝读取快照。冷读按段号与文件偏移排序批量 `pread`，配合字节预算原文 LRU（默认 `16 MiB`）与可选 `4 KiB` 对齐块缓存降低随机 I/O。

#### （2）混合召回索引层（BM25 + 会话实体继承 + SQ8 + ScaNN）
- **带上下文锚点的 Block-Max BM25（`retrieval/context.rs`、`block_max.rs`）**：使用 Unicode 规范化与 Rust `jieba-rs` 分词（保留连续字母数字型号与编号）。对话轮次键（如 `D1:11`）自动向前追溯 16 轮内最近 8 条发言，最多继承 12 个专名/引号词/型号锚点并以 `0.25×` 词频计入 BM25，解决代词与省略指代漏召；前序轮次发生更正或撤回时自动同步重算受影响倒排。
- **WAL 支撑的无损 SQ8 向量扫描（`retrieval/rows/sq8.rs`）**：活跃向量 `≤ 19,999` 条时，内存仅常驻每维 1 字节的 INT8 量化码及每行步长、范数和量化残差。查询利用 ARM64 NEON `sdot` 指令计算 INT8 点积，结合查询与文档双侧残差计算余弦上界，仅对理论上可能进入 Top-K 或打平的候选回读 WAL 映射做 FP32 精确复算，兼顾 1/4 内存占用与精确召回。
- **后台异步 ScaNN 分区索引（`retrieval/scann/`、`native/scann/bridge.cc`）**：活跃向量达到 `20,000` 条起后台构建 Google ScaNN k-means 分区索引（十万级以上自动启用非对称哈希 AH 候选与 BF16 重排）。运行期新提交向量立即参与精确点积，后台按 `50 ms` 窗口合并构建增量索引，累计增删达 `max(512, 主索引规模/8)` 时平滑切换新主索引，全程受同一 MVCC 快照过滤。

#### （3）后台双粒度蒸馏与动态时间线组卡（`qwen/distilled/`）
- **版本锚定的 L1 摘要抽取**：后台 `Distiller` 通过 `RevisionCursor` 订阅主库新事务（单轮写入静默 1 秒或最多 4 秒启动，批量 `ingest` 结束立即唤醒），将短会话打包为最多 4 窗 / 32 轮的请求，使用 GBNF 语法或严格 JSON Schema 提取最多 240 字的**事件（Episodic）、关系（Relation）、偏好（Preference）和限期计划（Foresight）**。每条摘要必须引用窗口内可核验的原句行号，限期计划还须逐字引用时间界限原文（`limit_quote`）。
- **六字段清点原子项快照（`qwen/splitter/atoms.rs`）**：后台同步按原文版本抽取实体、持有人、动作状态、类别与发生日期引文并编码为紧凑六元组（相对 JSON 对象减少约 32.5% 输出 token），持久化断点后重开直接复用。
- **查询时动态组卡（`rollup.rs`）**：针对跨期归纳、个性化建议与点名实体的查询，引擎在首跳基于固定快照即时拼装最多 3 张、每张最多 10 行 / 320 tokens 的临时卡——包括 **As-Of 偏好时间线**、**实体全景卡**与**宽域事件时间线**。卡内每一行均实时对照主库当前可见版本、撤回状态与 `question_date` 逐行核验，杜绝过期派生信息污染。

#### （4）证据窗重排、条件多跳与逐字交付（`yuanbao/`、`hop.rs`、`delivery.rs`）
- **长文证据窗与共享前缀重排（`yuanbao/windows.rs`）**：Yuanbao-0.6B 以最末有效 token 的 `yes − no` logit 差打分。超过 512-token 预算的长文保留开头最多 48 tokens，并按查询词与规划关键词密度选取核心窗口；线索分散时自动补打一个互补窗取最高分。整题与各子问候选合批送入 GPU，每个问题仅预填一次指令与问题前缀 KV。
- **级联预算与证据饱和早停**：单点查找先打粗排前 16–24 条，若高置信原话已覆盖问题核心词与数字标识或正分原话已饱和则立即早停，证据不足再扩展至 64 条。
- **有根据的串行多跳（`hop.rs`）**：非清点题遇到桥接事实缺失或子问得分悬殊时启动追索（默认总跳数 `2`，可配 `MEMORYH_MAX_HOPS=3`）。追问锚点必须先在已读原文或有效摘要中核验存在，防止模型幻觉发散。
- **Token 预算化逐字证据块交付（`delivery.rs`）**：默认 `OriginalsOnly` 模式严格交付原文（即使 L1 摘要或时间线卡胜出，也自动展开为其背后得分最高的原始发言）；`Hybrid` 模式允许胜出摘要或合并时间线卡直接进入结果。胜出对话轮次自动合并同会话可见的 `[n-2, n-1, n, n+1]` 邻轮上下文，在默认 `4,096` tokens 预算内输出带 `anchor_ids` 与 `source_ids` 溯源的 `DeliveryBlock`。

#### （5）可插拔跨平台推理与四角色路由层（`qwen/mps/`、`adapters.rs`、`llm/`）
- **原生 GPU / CPU 推理**：`scripts/prepare-qwen-ggml.py` 在 macOS 构建 `ggml-metal`、在 Linux 构建 `ggml-cuda` 进程内动态库（`libmemoryh-ggml-ffi`），支持按设备自动调整物理微批（Metal 默认 512，CUDA 默认 2,048）与多实例并发；同时完整保留 CPU ONNX Runtime 路径与每库 2,048 条原文 BPE 缓存。
- **四角色独立路由与前台优先调度（`ModelRouter`）**：`Plan`、`FollowUp`、`Inventory`、`Distill` 四个角色可共享本机 2B 模型，也可按角色分别路由到云端大模型（OpenAI / Gemini / DeepSeek / OpenRouter）、局域网推理池（vLLM / SGLang / Ollama）或宿主回调函数。当后台任务与前台检索共用本机 GPU 时，后台蒸馏在前台活跃期间自动暂停投递新任务，保障在线查询低延迟。

---

### 4. 源码目录结构

```text
MemoryH/
├── src/
│   ├── lib.rs                 # Store 核心入口、Memory/Mutation/Record 定义与事务提交流程
│   ├── log.rs / format.rs     # 追加式二进制段日志 (.mhl)、CRC32 帧编解码与段轮转恢复
│   ├── group.rs               # SharedStore 无定时器机会式组提交与并发快照发布
│   ├── checkpoint.rs          # 封段内存映射索引 (.mhi MHIDX003) 构建与 64 KiB 惰性校验
│   ├── cache.rs               # 字节预算原文 LRU 缓存与 4 KiB 对齐磁盘块缓存
│   ├── journal.rs             # RevisionCursor 按段偏移增量遍历历史提交
│   ├── retrieval/             # 混合召回内核：Jieba Block-Max BM25、实体继承、WAL SQ8、ScaNN 桥接
│   ├── qwen/                  # QwenStore 全链路：拆问规划、L1 蒸馏与组卡、Yuanbao 证据窗重排、
│   │                          # 条件多跳 (hop.rs)、清点核验、逐字交付块 (delivery.rs) 与四角色 LLM 路由
│   ├── bge.rs                 # 可选轻量级中文 BGE-small-zh-v1.5 CPU ONNX 存储封装
│   └── python.rs              # PyO3 原生扩展模块 (memoryh_store)
├── native/scann/              # Google Research ScaNN C++ 分区/AH/BF16 桥接层 (bridge.cc)
├── scripts/                   # 模型准备 (GGML Metal/CUDA, ONNX)、ScaNN/ORT 构建与基准评测套件
├── examples/                  # Rust 原生评测与工具入口 (qwen_benchmark, qwen_reindex, group_commit 等)
└── tests/                     # 存储事务一致性、崩溃恢复、HTTP 路由与中文记忆开发集测试
```

---

## 快速开始与集成指南

### 一键复测与本地模型准备

环境要求：**Rust 1.89+**、**Python 3.12+**、**uv**、**git** 与系统 C++ 工具链（macOS Xcode Command Line Tools 或 Linux GCC/Clang）。

在 Apple Silicon 上从仓库根目录执行以下命令，脚本会自动校验并按需下载固定快照的三套模型（`Qwen3.5-2B` Q4_K_M、`Qwen3-Embedding-0.6B`、`Yuanbao-Reranker-0.6B`），构建 `llama.cpp`、ScaNN 动态库与 ONNX Runtime，并运行全部 21 道中文多分支与更正回归题：

```sh
python3 scripts/benchmark-scann.py
```

如需构建进程内 `ggml-metal`（macOS）或 `ggml-cuda`（Linux）Q8_0 加速包并启动本机拆问服务：

```sh
# 1. 构建原生 GGML Q8_0 编码器、Yuanbao 重排器与 libmemoryh-ggml-ffi 动态库（默认输出至 target/qwen-ggml-q8/）
uv run --script scripts/prepare-qwen-ggml.py
export MEMORYH_ENCODER_MPS_DIR="$PWD/target/qwen-ggml-q8"
export MEMORYH_YUANBAO_MPS_DIR="$PWD/target/qwen-ggml-q8"

# 2. 在独立终端启动本机四槽 Qwen3.5-2B 规划与蒸馏服务（默认监听 127.0.0.1:8080）
target/scann-eval/deps/llama/llama-server \
  -m target/memoryh-models/splitter/Qwen3.5-2B-Q4_K_M.gguf \
  -a memoryh-qwen3.5-2b --host 127.0.0.1 --port 8080 \
  -ngl 99 -fa on -t 2 -tb 2 -np 4 -c 8192 --reasoning off --cache-prompt --cache-ram 64
```

---

### 本地 Qwen 检索

通过 `QwenStore` 接入完整的版本化记忆写入、更正、时间感知检索与逐字证据交付块：

```rust
use memoryh::{Memory, Mutation, Options};
use memoryh::qwen::{QueryContext, QwenModels, QwenStore, session_date};

fn search(runtime: &std::path::Path) -> memoryh::Result<()> {
    let models = QwenModels::load(
        "target/memoryh-models/qwen",
        "target/memoryh-models/yuanbao",
        runtime,
        2,
    )?;
    let store = QwenStore::open("memoryh-data", Options::default(), models)?;

    // 写入与原子更正：旧版本自动从当前召回隐藏，仍可用 get_by_id 审计
    store.apply(&[Mutation::Put(Memory {
        id: "coffee-v1".into(),
        key: "prefs.coffee".into(),
        source: "2026-06-10 对话 12".into(),
        body: "午后喝低咖啡因拿铁。".into(),
    })])?;

    // 普通检索（默认返回 Top 3，清点题默认 Top 5；可用 retrieve_top_k 指定 K）
    for hit in store.retrieve("下午怕睡不着，咖啡怎么点？")? {
        println!("[{}] {}", hit.memory.source, hit.memory.body);
    }

    // 带提问日期的时间推理检索，并获取打包好邻轮上下文的 DeliveryBlock
    let context = QueryContext {
        question_date: session_date("2026-06-20"),
        ..Default::default()
    };
    let (hits, profile) = store.retrieve_profiled_with_context("十天前我聊过什么饮品偏好？", 5, &context)?;
    println!("命中 {} 条原文，生成 {} 个交付块", hits.len(), profile.delivery_blocks.len());
    Ok(())
}
```

- **大批量导入**：使用 `store.ingest(&mutations)`（以 128 条窗口流水线重叠编码与 WAL 追加）；需要整批强原子性时使用 `store.apply(&mutations)`。
- **交付模式切换**：默认 `EvidenceMode::OriginalsOnly` 仅交付逐字原话；传入 `EvidenceMode::Hybrid` 可在 `store.retrieve_with_options(question, Some(k), &context, EvidenceMode::Hybrid)` 中直接接收胜出的 L1 摘要或跨会话时间线组卡。
- **跨后端/跨精度迁移重编码**：在 BGE、CPU INT8、Metal FP16 或 GGML Q8_0 向量空间之间切换时，关闭源库后按原事务顺序无损重编码：
  ```sh
  cargo run --locked --release --features qwen --example qwen_reindex -- \
    "$SOURCE_STORE" "$OUTPUT_PARENT" target/memoryh-models/qwen \
    target/memoryh-models/yuanbao "$ONNX_RUNTIME_LIB"
  ```

---

### Python 绑定

在虚拟环境中编译安装 `memoryh_store` 扩展，即可在 Python 宿主中直接调用 `QwenStore` 并按角色注入自定义生成/编码/重排回调：

```sh
maturin develop --release --features python,qwen,pyo3/extension-module
```

```python
from memoryh_store import QwenStore

store = QwenStore(
    "memoryh-data",
    "target/memoryh-models/qwen",
    "target/memoryh-models/yuanbao",
    ort_library_path,
    callbacks={
        "plan": ("remote_api", host_generate),
        "followup": ("remote_api", host_generate),
    },
)
try:
    # 直接获取拼接好同会话可见邻轮的阅读器证据块
    blocks = store.search_blocks("我最近有哪些饮食习惯调整？", k=5, question_date="2026-06-20")
finally:
    store.close()
```

---

### 切换生成模型与分离式推理部署

`QwenModels::load` 支持通过环境变量或 `ModelRouter` 编程接口独立配置**编码器**、**重排器**及四个**结构化生成角色**：

| 角色 / 组件 | 环境变量前缀 | 发送给服务端的数据与职责 |
| --- | --- | --- |
| `Plan` | `MEMORYH_PLAN_*` | 用户问题、提问日期；输出子问拆分、检索关键词与清点筛选条件 |
| `FollowUp` | `MEMORYH_FOLLOWUP_*` | 用户问题与当前已读证据摘录；判断是否需要下一跳追问 |
| `Inventory` | `MEMORYH_INVENTORY_*` | 清点问题、未命中快照的候选原句与日期；执行在线实体抽取与归并 |
| `Distill` | `MEMORYH_DISTILL_*` | 带编号的会话窗口原句与日期；后台抽取 L1 摘要与清点原子项 |
| 推理与全局兜底 | `MEMORYH_REASONER_*` / `MEMORYH_LLM_*` | `REASONER` 覆盖 `Plan` + `FollowUp`；`LLM` 作为全部四个角色的默认后端 |
| 独立编码 / 重排 | `MEMORYH_EMBED_*` / `MEMORYH_RERANK_*` | 对接 `/v1/embeddings` 与 `vllm_completions` / `sglang` / `rerank_score` 服务 |

#### 常见部署示例

1. **混合路由（本机 2B 负责高频蒸馏与清点，云端模型负责拆问与多跳推理）**：
   ```sh
   export MEMORYH_REASONER_BASE_URL=https://api.openai.com/v1
   export MEMORYH_REASONER_MODEL=gpt-4.1-mini
   export MEMORYH_REASONER_API_KEY="$OPENAI_API_KEY"
   ```
2. **本机 Ollama / vLLM / SGLang 统一接管四个生成角色**：
   ```sh
   export MEMORYH_LLM_BASE_URL=http://127.0.0.1:11434/v1
   export MEMORYH_LLM_MODEL=qwen3:14b
   export MEMORYH_LLM_DIALECT=local_compat
   ```
3. **多存储节点共享远程推理池（本地仅需保留两个 `tokenizer.json` 与 ScaNN 动态库）**：
   ```sh
   export MEMORYH_EMBED_BASE_URL=https://embed.example/v1
   export MEMORYH_EMBED_MODEL=Qwen/Qwen3-Embedding-0.6B
   export MEMORYH_RERANK_BASE_URL=https://rank.example/v1
   export MEMORYH_RERANK_MODEL=Yuanbao-Search/Yuanbao-Reranker-0.6B
   export MEMORYH_RERANK_DIALECT=vllm_completions
   export MEMORYH_LLM_BASE_URL=https://generate.example/v1
   export MEMORYH_LLM_MODEL=your-deployed-model
   export MEMORYH_LLM_RESOURCE=remote_api
   export MEMORYH_DISTILL_CONCURRENCY=16
   ```

Rust 宿主同样可通过 `ModelRouter` 或 `CallbackAdapter` 精确注入：

```rust
use memoryh::qwen::llm::{Dialect, HttpAdapter, LlmRole, ModelRouter, ProviderConfig};
use std::sync::Arc;

let mut cloud = ProviderConfig::new("https://api.openai.com/v1", "gpt-4.1-mini", Dialect::CloudOpenAiCompat)?;
cloud.api_key = Some(std::env::var("OPENAI_API_KEY")?);
let reasoner = Arc::new(HttpAdapter::new(cloud)?);
let router = ModelRouter::new(HttpAdapter::local("127.0.0.1:8080".parse()?)?)
    .with_role(LlmRole::Plan, reasoner.clone())
    .with_role(LlmRole::FollowUp, reasoner);
let models = models.with_llm_router(router);
```

#### 常用检索与资源调优参数

| 环境变量 | 默认值 | 作用说明 |
| --- | --- | --- |
| `MEMORYH_MAIN_CANDIDATES` | 本地 `24→64` / 远程 `64` | 整题送入 Yuanbao 重排的候选上限（显式设置时固定预算） |
| `MEMORYH_ASPECT_CANDIDATES` | `16`（MiniLM 为 `40`） | 每个子问从向量与关键词榜交替保留的最大重排候选数 |
| `MEMORYH_MAX_HOPS` | `2` | 串行多跳最大轮数（含首跳，可设为 `3`） |
| `MEMORYH_DELIVERY_TOKENS` | `4096` | `DeliveryBlock` 阅读器交付块总 token 预算（含日期与分隔标记） |
| `MEMORYH_DERIVED_VIEWS` | `1` | 设为 `0` 关闭后台 `.memoryh-views-v2/` 蒸馏旁库 |
| `MEMORYH_INVENTORY_WINDOW` / `_BUDGET_SECS` | `40` / `30` | 清点题检查候选窗口大小及单题在线补抽总秒数上限 |
| `MEMORYH_ENCODER_INSTANCES` / `MEMORYH_RERANKER_INSTANCES` | `2` / `2` | 本机并发编码 / 重排模型槽位上限 |
| `MEMORYH_DISTILL_CONCURRENCY` / `MEMORYH_INVENTORY_CONCURRENCY` | `2` / 本地 `2`（远程 `8`） | 远程蒸馏与清点角色并发请求配额（范围 `1–64`） |

---

### 基础存储引擎与中文 BGE

不启用外部模型服务时，`memoryh::Store` 可直接作为零外部依赖的嵌入式关键词 + 调用方自定义向量引擎使用；启用 `--features bge` 则提供纯 CPU 的 `BgeStore`（`bge-small-zh-v1.5`）：

```rust
use memoryh::{Memory, Mutation, Options, Query, SearchMethod, SearchOptions, Store};

fn main() -> memoryh::Result<()> {
    let mut store = Store::open("memoryh-data", Options::default())?;
    store.apply(&[Mutation::Put(Memory {
        id: "coffee-v1".into(),
        key: "preferences.coffee".into(),
        source: "2026-11-25 conversation".into(),
        body: "拿铁用无糖豆奶".into(),
    })])?;
    let query = Query { text: "无糖豆奶", embedding: None };
    let hits = store.retrieve(&[query], &SearchOptions::default(), SearchMethod::Keywords)?;
    println!("{hits:?}");
    Ok(())
}
```

运行全套单元测试与集成测试：

```sh
cargo test --locked --all-features
```

---

## 复现全部基准测试

### LongMemEval-S

1. **EverOS 协议 500 题端到端评测（最新 93.6% 路线，常驻 Metal 进程 + 逐字交付块）**：
   ```sh
   export MEMORYH_EVEROS_OUT="$PWD/target/lme-s-everos-resident"
   uv run --script scripts/prepare-qwen-ggml.py
   python3 scripts/longmemeval-everos-retrieve.py --prepare-only
   python3 scripts/longmemeval-everos-supervise.py
   # 实时查看进度页（http://127.0.0.1:8766/everos）
   python3 scripts/longmemeval-progress.py --out target/lme-qwen-main --port 8766
   ```
2. **官方 cleaned 500 题会话级评测（`QwenStore` Top 5 完整会话 + GPT-4o Chain-of-Note）**：
   ```sh
   RUN_DIR=target/lme-qwen-main
   uv run --script longmemeval_qwen.py --data "$LME_DIR/longmemeval_s_cleaned.json" --official-dir "$LME_DIR" --out "$RUN_DIR"
   uv run --script longmemeval_qwen.py --data "$LME_DIR/longmemeval_s_cleaned.json" --official-dir "$LME_DIR" --out "$RUN_DIR" --follow-qa --budget 45
   ```
   早期 BGE + FTS5 / 语义二叉树对照可使用 `longmemeval_benchmark.py` 与 `longmemeval_qa.py` 复现，详见 [早期报告](longmemeval-results.md)。

### LongMemEval-V2 Small

支持 Web（240 题）与 Enterprise（211 题）多模态轨迹状态检索及官方 LAFS Gain 榜单对比：

```sh
for domain in web enterprise; do
  python longmemeval_v2.py run "$domain" || exit 1
done
python longmemeval_v2.py compare
```

### 中文开发集、LoCoMo 与存储微基准

```sh
# 中文日期、比较、建议与清点定向用例验证
python3 scripts/benchmark-scann.py --rounds 0 --fixture tests/fixtures/evidence-zh.json
python3 scripts/benchmark-scann.py --rounds 0 --fixture tests/fixtures/events-zh.json

# LoCoMo 英文 1,540 题（MPS GPU 重排）与中文 1,986 题评测
uv run scripts/locomo-compare.py retrieve --reranker mps --vector-limit 128 --keyword-limit 32
uv run scripts/locomo-compare.py grade
uv run --script locomo_benchmark.py --predictions locomo-predictions.jsonl > locomo-results.md

# 存储延迟、4 KiB 块缓存与并发组提交基准
uv run --with . --script storage_benchmark.py --rounds 60
cargo run --release --locked --features bge --example group_commit_benchmark -- \
  "$BGE_MODEL_DIR" "$ONNX_RUNTIME_LIB" group 8 32 /private/tmp

# 百万行封段快照冷打开与 FP32 vs SQ8 精确向量扫描对照
export MEMORYH_CHECKPOINT_BENCH_DIR="$(mktemp -d)"
MEMORYH_CHECKPOINT_BENCH_PHASE=build MEMORYH_BENCH_ROWS=1000000 \
  cargo test --locked --release --features qwen --lib benchmark_checkpoint_open -- --ignored --nocapture
for mode in dense sq8; do
  MEMORYH_BENCH_VECTOR_MODE="$mode" cargo test --locked --release --features qwen --lib \
    benchmark_wal_vector_search -- --ignored --nocapture
done
```

---

## 开源协议

本项目基于 [MIT License](LICENSE) 开源。
