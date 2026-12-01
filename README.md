<div align="center">

# MemoryH

**面向 AI Agent 与大模型的嵌入式版本化长记忆引擎**

*Embedded, MVCC-Versioned Long-Term Memory & Multi-Hop Evidence Engine in Rust (with Python Bindings)*

[![License: MIT](https://img.shields.io/badge/License-MIT-2563eb.svg)](LICENSE)
[![Rust](https://img.shields.io/badge/Rust-1.89%2B%20(Edition%202024)-ea580c.svg)](Cargo.toml)
[![Python](https://img.shields.io/badge/Python-3.12%2B-3776ab.svg)](pyproject.toml)
[![Backends](https://img.shields.io/badge/Inference-Metal%20%7C%20CUDA%20%7C%20ONNX%20%7C%20OpenAI--Compat-0d9488.svg)](#跨平台推理与模型路由)
[![LongMemEval-S](https://img.shields.io/badge/LongMemEval--S-93.6%25%20(500%20Q)-16a34a.svg)](#基准评测与性能表现)

[**为什么选择 MemoryH**](#为什么选择-memoryh) · [**核心特性**](#核心特性) · [**快速上手**](#快速上手) · [**基准评测**](#基准评测与性能表现) · [**架构原理**](#系统架构与工作原理) · [**模型路由与部署**](#跨平台推理与模型路由) · [**复现指南**](#测试与基准复现)

</div>

---

## 项目简介

**MemoryH** 是一个用 Rust 编写的高性能**嵌入式记忆存储与多阶段检索引擎**，同时提供原生 Rust Crate 与 Python 扩展（`memoryh_store`）。它像 SQLite 一样以单目录嵌入式形态运行、无需部署外部数据库服务，却专为智能体（AI Agents）的**长期多会话记忆、事实更正审计、跨期时间推理与多跳取证问答**而设计。

在单台 **16 GB Apple M4** 本机仅运行 **2.42 GiB 轻量模型栈**（`Qwen3.5-2B` + `Qwen3-Embedding-0.6B` + `Yuanbao-Reranker-0.6B`）的条件下，MemoryH 在权威长记忆评测 **LongMemEval-S（500 题）** 上取得 **93.6%（468/500，宏平均 95.9%）** 的端到端准确率，且交付给阅读器大模型的平均上下文仅 **4,958 tokens**。

---

## 为什么选择 MemoryH

为智能体构建长期记忆时，开发者通常面临“朴素向量库记不准、改不掉”与“云端记忆服务架构重、难私有化”的两难：

| 对比维度 | 朴素向量库 / 传统 RAG | 重型云端记忆框架 | **MemoryH** |
| --- | --- | --- | --- |
| **部署与运维形态** | 需维护独立向量服务或拼接多套组件 | 常依赖 Postgres + 向量库 + 图库多服务集群 | **单进程嵌入式目录**（WAL + mmap 索引），零外部存储依赖 |
| **事实更新与撤回** | 仅追加相似切片或粗暴覆盖，旧事实易误召回 | 依赖在线大模型合并改写，原话易失真 | **原生 MVCC 版本化（`Put` / `Replace` / `Retract`）**，旧版本零泄露且可按修订号审计 |
| **长对话召回精度** | 纯稠密检索易漏型号/专名，代词省略难召回 | 摘要丢失细节，或整段会话塞入上下文 | **实体继承 BM25 + 无损 SQ8 / ScaNN 向量 + 后台双粒度蒸馏 + 证据窗交叉重排** |
| **时间推理与多跳清点** | 缺乏时间锚点与跨会话聚合能力 | 多次全量检索，延迟高且易幻觉发散 | **As-Of 动态时间线组卡 + 清点原子项快照（`<0.1 ms`）+ 锚点核验二/三跳追索** |
| **阅读器 Token 开销** | Top-K 整段会话动辄 `14K–50K+` tokens | 归纳摘要可能遗漏原话细节 | **4K 预算逐字证据块（`DeliveryBlock`）**，保留原话与邻轮语境（实测均值 **4,958 tokens**） |
| **推理算力适配** | 绑定单一 Embedding API 或固定本地模型 | 强绑定高成本闭源云端大模型 | **无模型纯内核 / 本机 Metal·CUDA·CPU / 云端与 vLLM 四角色混合路由**自由切换 |

---

## 核心特性

- **🗄️ 可审计的 MVCC 版本化存储内核**
  - 原生支持 `Put`（新增）、`Replace`（校验 `expected_id` 的原子更正）与 `Retract`（撤回隐藏），每次检索锁定单一不可变快照，绝不泄露已被更正或晚于提问日的版本，同时支持 `get_at(key, revision)` 与 `get_by_id(id)` 历史追溯。
  - 自定义追加式 `.mhl` 段日志（CRC32 帧校验）+ `.mhi` 内存映射封段索引（64 KiB 惰性校验）+ 无定时器机会式组提交（8 写者 **1,410 req/s**）+ 原文 LRU 与 4 KiB 对齐块缓存（热读 P50 **0.33 µs**，比 SQLite 快 **9.5×**）。

- **🔍 零精度损失的压缩向量与双路混合召回**
  - **上下文感知词法召回**：基于 `jieba-rs` 分词与 Block-Max BM25，对话轮次自动继承前序轮次中的专名、引号词与型号锚点，解决代词指代与省略漏召。
  - **自适应双层向量引擎**：活跃向量 `≤ 19,999` 时采用 WAL 支撑的 **SQ8 标量量化 + ARM NEON 点积初筛 + 双侧量化残差上界复算**（百万行 1,024 维精确扫描 **28.61 ms**，常驻向量内存降至 1/4 且 Top-K 与 FP32 **100% 一致**）；`≥ 20,000` 时后台无锁构建 **Google ScaNN** 分区索引并以 50 ms 窗口增量合并。

- **🧠 后台双粒度蒸馏与自适应多跳取证**
  - **非阻塞派生视图旁库**：后台按修订游标增量抽取带行号与时间引文的 **L1 结构化摘要**（事件 / 关系 / 偏好 / 限期计划）及**六元组清点原子项快照**；查询时即时核验并拼装 As-Of 时间线组卡。
  - **证据窗重排与预算化逐字交付**：长文按查询词密度截取 512-token 核心证据窗送入 Yuanbao 交叉重排，支持按证据饱和度级联早停与有据多跳追索，最终组装带 `anchor_ids` / `source_ids` 出处的逐字证据块。

- **🔌 可插拔跨平台推理与前台优先调度**
  - 编码、重排及四个生成角色（`Plan` / `FollowUp` / `Inventory` / `Distill`）可独立选择进程内 `ggml-metal` / `ggml-cuda` C ABI、CPU ONNX Runtime、OpenAI / vLLM / SGLang / Ollama 兼容 HTTP 服务或宿主语言回调函数。本机共用 GPU 时后台蒸馏自动礼让前台查询。

---

## 快速上手

### 1. 安装与功能特性（Feature Flags）

MemoryH 采用模块化编译设计，可按需从“零推理依赖的纯存储检索引擎”扩展至“全链路多阶段智能体记忆系统”：

| Cargo Feature | 适用场景 | 包含核心组件 |
| --- | --- | --- |
| *默认（无额外 feature）* | 零外部服务依赖的嵌入式版本化存储 + BM25 + 自定义向量 | `Store`、`SharedStore`、MVCC 快照、SQ8 向量扫描 |
| `bge` | 纯 CPU 轻量中文语义 + 关键词混合检索 | `BgeStore`（`bge-small-zh-v1.5` ONNX CPU） |
| `qwen` | SOTA 级全链路时间感知、后台蒸馏、证据窗重排与多跳检索 | `QwenStore`、`QwenModels`、ScaNN、四角色 `ModelRouter` |
| `python` | Python 原生绑定扩展（PyO3 `abi3-py312`） | `memoryh_store.Store`、`memoryh_store.QwenStore` |

**环境要求**：Rust **1.89+**（Edition 2024）；如需启用 Python 绑定或全链路模型脚本，需 Python **3.12+**、**uv** 与系统 C++ 工具链（macOS Xcode Command Line Tools 或 Linux GCC/Clang）。

在 Python 虚拟环境中编译安装 `memoryh_store`：

```sh
maturin develop --release --features python,qwen,pyo3/extension-module
```

---

### 2. 零模型嵌入式记忆库（Rust `Store`，开箱即用）

无需下载任何模型权重，`memoryh::Store` 即可作为支持原子版本更正、历史审计与混合检索的嵌入式引擎直接运行：

```rust
use memoryh::{Memory, Mutation, Options, Query, SearchMethod, SearchOptions, Store};

fn main() -> memoryh::Result<()> {
    let mut store = Store::open("memoryh-data", Options::default())?;

    // 1. 写入初始记忆
    store.apply(&[Mutation::Put(Memory {
        id: "coffee-v1".into(),
        key: "preferences.coffee".into(),
        source: "2026-06-01 对话".into(),
        body: "美式加冰，不加奶".into(),
    })])?;

    // 2. 原子更正（Replace）：旧版本自动从当前检索隐藏，但保留审计链路
    store.apply(&[Mutation::Replace {
        expected_id: "coffee-v1".into(),
        memory: Memory {
            id: "coffee-v2".into(),
            key: "preferences.coffee".into(),
            source: "2026-06-15 对话".into(),
            body: "最近改成热拿铁，换无糖燕麦奶".into(),
        },
    }])?;

    // 3. 当前检索仅命中最新有效版本（coffee-v2），旧版本仍可通过 get_by_id 追溯
    let query = Query { text: "拿铁 燕麦奶", embedding: None };
    let hits = store.retrieve(&[query], &SearchOptions::default(), SearchMethod::Keywords)?;
    println!("当前生效记忆: {:?}", hits[0].memory.body);
    println!("历史版本审计: {:?}", store.get_by_id("coffee-v1")?.unwrap().memory.body);
    Ok(())
}
```

---

### 3. Python 智能体长记忆接入（`memoryh_store.QwenStore`）

在 Python Agent 中直接写入多会话记忆，并获取拼好邻轮语境、可直接喂给 LLM 的 `DeliveryBlock` 证据块（亦可通过 `callbacks` 将规划或追问角色委托给宿主自定义函数）：

```python
from memoryh_store import QwenStore

store = QwenStore(
    "memoryh-data",
    "target/memoryh-models/qwen",
    "target/memoryh-models/yuanbao",
    ort_library_path,
    callbacks={
        # 可选：将拆问与多跳追问接入宿主自定义远程 API，本地保留编码/重排/后台蒸馏
        "plan": ("remote_api", host_generate),
        "followup": ("remote_api", host_generate),
    },
)

try:
    # 写入或原子替换记忆：(id, key, source, body, supersedes_id)
    store.apply([
        ("diet-v1", "prefs.diet", "2026-06-10 Session 1", "晚餐尽量低碳水，不吃夜宵。", None),
    ])

    # 带提问日期的时间感知检索，返回控制在 4K token 预算内的逐字证据块
    blocks = store.search_blocks(
        "我十天前定过什么晚餐饮食原则？",
        k=5,
        question_date="2026-06-20",
    )
    for block in blocks:
        print(block["anchor_ids"], block["text"])
finally:
    store.close()
```

---

### 4. Rust 全链路时间感知与多跳检索（`QwenStore`）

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

    // 大批量历史导入可使用 store.ingest(&mutations) 启用 128 条窗口流水线
    store.apply(&[Mutation::Put(Memory {
        id: "coffee-v1".into(),
        key: "prefs.coffee".into(),
        source: "2026-06-10 对话 12".into(),
        body: "午后喝低咖啡因拿铁。".into(),
    })])?;

    // 普通检索（默认返回 Top 3，清点题默认 Top 5）
    for hit in store.retrieve("下午怕睡不着，咖啡怎么点？")? {
        println!("[{}] {}", hit.memory.source, hit.memory.body);
    }

    // 带提问日期的时间推理检索，同时获取原文记录与阅读器交付块（DeliveryBlock）
    let context = QueryContext {
        question_date: session_date("2026-06-20"),
        ..Default::default()
    };
    let profile = store.retrieve_profiled_with_context(
        "十天前我聊过什么饮品偏好？",
        Some(5),
        &context,
    )?;
    println!(
        "命中 {} 条原文，生成 {} 个交付块",
        profile.records.len(),
        profile.delivery_blocks.len()
    );
    Ok(())
}
```

> [!TIP]
> **交付模式切换**：默认 `EvidenceMode::OriginalsOnly` 严格交付逐字原话（即使摘要卡胜出也自动展开为最高分原始发言）；如需直接消费 L1 摘要或跨会话时间线组卡，可调用 `store.retrieve_with_options(question, Some(k), &context, EvidenceMode::Hybrid)`（Python 端传入 `hybrid=True`）。

---

### 5. 本地轻量模型一键准备与 GPU 加速

仓库提供自动化构建脚本，可按固定快照下载三套轻量模型（`Qwen3.5-2B` Q4_K_M、`Qwen3-Embedding-0.6B`、`Yuanbao-Reranker-0.6B`，合计仅 **2.42 GiB**），编译原生依赖并完成回归验证：

```sh
# 自动准备模型、构建 ScaNN / ONNX Runtime / llama.cpp 并运行 21 道中文多分支与更正回归验证
python3 scripts/benchmark-scann.py
```

如需启用进程内 **`ggml-metal`（macOS）** 或 **`ggml-cuda`（Linux）** `Q8_0` 原生加速并启动本机四槽规划/蒸馏服务：

```sh
# 1. 构建原生 GGML Q8_0 编码器、Yuanbao 重排器与 libmemoryh-ggml-ffi 动态库
uv run --script scripts/prepare-qwen-ggml.py
export MEMORYH_ENCODER_MPS_DIR="$PWD/target/qwen-ggml-q8"
export MEMORYH_YUANBAO_MPS_DIR="$PWD/target/qwen-ggml-q8"

# 2. 启动本机四并发槽位 Qwen3.5-2B 服务（默认监听 127.0.0.1:8080）
target/scann-eval/deps/llama/llama-server \
  -m target/memoryh-models/splitter/Qwen3.5-2B-Q4_K_M.gguf \
  -a memoryh-qwen3.5-2b --host 127.0.0.1 --port 8080 \
  -ngl 99 -fa on -t 2 -tb 2 -np 4 -c 16384 --reasoning off --cache-prompt --cache-ram 512
```

---

## 基准评测与性能表现

以下基准测试均在单台 **16 GB Apple M4（macOS `arm64`，APFS SSD）** 本机实测采集。

### 1. LongMemEval-S 长记忆问答端到端评测（93.6%）

在原版 LongMemEval-S 的 **500 份隔离多会话历史**（共 246,918 轮对话，每题中位数 492 轮 / 50 个会话，含 30 道 `_abs` 拒答题）上，每题从空库独立建库并检索，对齐 [EverOS `d2b74780`](https://github.com/EverMind-AI/EverOS/blob/d2b74780a443c6d7304ca9aa1bfdf36fdc6d7c9b/benchmarks/configs/longmemeval.toml) 评测协议：

| 系统 / 检索路线 | 检索与交付单元 | 作答模型 | 平均输入 Tokens | Overall Accuracy | Task-Averaged |
| --- | --- | --- | ---: | ---: | ---: |
| **MemoryH（Qwen + Yuanbao，最新）** | 双路召回 + 证据窗重排 + 逐字证据块 | GPT-5.6 Terra（`xhigh`） | **4,958** | **468 / 500（93.6%）** | **95.9%** |
| [EverOS 官宣基线](https://github.com/EverMind-AI/EverOS/blob/d2b74780a443c6d7304ca9aa1bfdf36fdc6d7c9b/benchmarks/README.md) | 多轮检索，最多 20 个归纳 episode | Gemini 3.6 Flash | — | 94.0% | — |
| [MemoryH 早期 BGE + FTS5](longmemeval-results.md) | FTS5 + BGE 扁平向量 RRF，Top 5 完整会话 | `gpt-4o-2024-08-06` | 14,745 | 421 / 500（84.2%） | 85.7% |
| [官方 BM25 基线](longmemeval-results.md) | 会话级 BM25，Top 5 完整会话 | `gpt-4o-2024-08-06` | 14,312 | 366 / 500（73.2%） | 75.1% |

#### 分题型准确率明细

| 题型（Category） | 正确 / 总题数 | 准确率 | 核心能力验证 |
| --- | ---: | ---: | --- |
| `single-session-user`（单会话用户信息） | 70 / 70 | **100.0%** | 三个单会话子类**全部满分（156/156）** |
| `single-session-assistant`（单会话助手信息） | 56 / 56 | **100.0%** | 超长助手回复首尾保留编码 + 互补证据窗打分 |
| `single-session-preference`（单会话用户偏好） | 30 / 30 | **100.0%** | 完整保留原始偏好语境 |
| `knowledge-update`（知识更新与更正） | 77 / 78 | **98.7%** | 结合会话日期与邻轮上下文精准锁定最新状态 |
| `temporal-reasoning`（跨期与时间推理） | 122 / 133 | **91.7%** | 重排输入显式注入提问日与候选会话日相差天数 |
| `multi-session`（多会话综合与清点） | 113 / 133 | **85.0%** | 子问保底、条件多跳（96 题触发）与原子项清点协同 |
| **全量合计（Overall）** | **468 / 500** | **93.6%** | 拒答题 **27/30（90.0%）**；Top 20 会话全覆盖 **454/470（96.6%）** |

📄 延伸阅读：**[LongMemEval-S 完整评测报告](longmemeval-everos-results.md)** · **[500 题逐题脱敏原始归档](longmemeval-everos-raw.tar.gz)** · **[早期 GPT-4o 会话级对照报告](longmemeval-results.md)**

---

### 2. 存储内核、向量检索与推理核心指标

| 评测维度 | 测试路径 / 规模 | 实测核心指标 | 对照收益与资源占用 |
| --- | --- | --- | --- |
| **缓存与磁盘读取延迟** | 原文 LRU / 4 KiB 块缓存 / `F_NOCACHE` | 热读 P50 **0.33 µs** · 块缓存首放 P95 **0.62 µs** · 冷读 P50 **8.62 µs** | 热读比 SQLite 快约 **9.5×**；`F_NOCACHE` 绕过页缓存 P95 **9.08 µs**（SQLite `15.54 µs`） |
| **并发持久化吞吐** | 8 写者 `SharedStore` 机会式组提交 | **1,410.0 req/s**（P95 **9.00 ms** · P99 **10.05 ms**） | 相对逐笔互斥同步提速 **5.55×**，`fsync` 从 5,120 合并至 **938**，`SIGKILL` 零丢写 |
| **百万级精确向量扫描** | `1,000,000 × 1,024` 维（SQ8 + NEON + WAL 复算） | 热查中位数 **28.61 ms**（`19,999` 行 NEON 点积 **1.96 ms**） | 对比 FP32（`558.52 ms`）提速 **19.5×**，常驻向量仅 **1.05 GB**（FP32 `4.10 GB`），Top-16 **100% 一致** |
| **封段快照冷启动** | `100K` / `1M` 行 `.mhi` 内存映射恢复 | **161 ms（318 MiB）** / **4.27 s（2.78 GiB）** | 相比完整 WAL 重放提速 **1.95–2.45×**，物理内存降低 **55%–58%** |
| **CPU / GPU 在线检索延迟** | CPU INT8 重排 / Metal `Q8_0` 快路径与早停 | CPU P50 **57.21 ms** · GPU 单事实快路径 **220 ms** · 早停 **1.98 s** | 快路径拆问 `0 ms`（编码 `29 ms` + 重排 `191 ms`）；清点快照筛选仅 **0.035 ms** |
| **全链路多跳检索延迟** | LongMemEval-S 500 题（~492 轮/题） | P50 **11.52 s** · P95 **20.69 s**（0 超时） | 其中双路召回 P50 **2.1 ms**，动态组卡 **0.31–3.35 ms**，交付块打包 **21.4 ms** |

<details>
<summary><b>📋 展开查看完整评测软硬件环境、500 题分阶段耗时与全部专项基准报告链接</b></summary>

#### 评测软硬件与本机模型栈详情

| 维度 | 配置详情 |
| --- | --- |
| **主机硬件** | Apple Silicon **M4**（10 核 CPU：4 性能核 + 6 能效核；集成 10 核级 Metal GPU；**16 GB 统一内存**） |
| **系统与文件系统** | macOS 27.0.1（Build `26A434`，`Darwin 27.0.0 arm64`），APFS SSD（全量端到端评测运行于外置 APFS 卷，存储微基准运行于内置 APFS 卷） |
| **编译与运行库** | `rustc 1.93.1`（`--release --locked`，Edition 2024）、`AppleClang 21.0.0`、`llama.cpp` / `ggml-metal` 固定构建 `b12779`（`-fa on -ngl 99`）、Google ScaNN 原生 C++ 桥接库、ONNX Runtime CPU `1.32.0`、`Python 3.14.3` |
| **本机模型栈（共 2.42 GiB）** | **规划/追索/清点/蒸馏**：`Qwen3.5-2B`（`Q4_K_M` GGUF，1.20 GiB，4 并发槽位，`--cache-prompt`）<br>**稠密编码**：`Qwen3-Embedding-0.6B`（`Q8_0` GGUF，610 MiB，1,024 维 LAST pooling，`ggml-metal` 双实例）<br>**交叉重排**：`Yuanbao-Reranker-0.6B`（`Q8_0` GGUF，610 MiB，`yes − no` logit 差，前缀 KV 共享，batch 16） |
| **作答与裁判协议** | 作答模型 `gpt-5.6-terra`（`reasoning_effort="xhigh"`，上限 `32,768` tokens）；裁判模型 `gpt-4o-mini-2024-07-18`（温度 `0`，单次 hybrid 判分） |

#### LongMemEval-S 500 题本机建库与各阶段耗时分布

| 阶段 | P50（中位数） | 均值 | P95 | 说明 |
| --- | ---: | ---: | ---: | --- |
| 常驻原生进程冷启动 | **2.05 s** | — | — | 加载双路 GGUF 权重、分词器与 ScaNN 动态库至 ready |
| 单题隔离建库（~492 轮） | **40.61 s** | 40.75 s | 44.34 s | 分词、实体继承、Qwen 0.6B Metal 编码与 WAL 提交 |
| 单题端到端检索（`search_s`） | **11.52 s** | 12.29 s | 20.69 s | 每题重排中位数 64 对（范围 24–114 对） |
| ├ 拆问规划 / 查询编码 / 双路召回 | 3.76 s / 44.6 ms / **2.1 ms** | — | 5.38 s / 100.2 ms / 3.0 ms | 拆问与编码并行；向量扫描 P50 仅 **1.8 ms** |
| └ Yuanbao 打分 / 交付块打包 | 5.81 s / **21.4 ms** | — | 12.14 s / 31.5 ms | 404 题一跳完成，96 题触发二跳追索 |

#### 专项基准与历史演进报告索引

- **存储与并发写入**：[并发组提交基准报告](group-commit-results.md) · [SQLite 读写对照报告](storage-results.md) · [4 KiB 块缓存报告](storage-block-results.md)
- **混合检索与重排演进**：[ScaNN 分区索引报告](scann-results.md) · [Yuanbao 重排对照报告](yuanbao-results.md) · [早期 Qwen 基线报告](qwen-results.md) · [中文 21 题逐题报告（Top-3 100% 命中，0 旧版本误召回）](results.md)
- **LoCoMo 评测**：[LoCoMo 发言级评测报告](locomo-results.md) · [LoCoMo 二叉树 Beam 对照报告](locomo-beam-results.md)
- **原生推理与蒸馏加速实测**：`ggml-metal` C ABI 相比 TorchScript 冷启动从 `70.60 s` 降至 **3.51–7.63 s**，80 对 Yuanbao 重排从 `10.70 s` 降至 **4.72 s**；409 轮后台打包 L1 蒸馏从 `124.08 s` 降至 **54.41 s**；相机清点题补建原子项快照后筛选从 `6.27 s` 降至 **0.035 ms**（整题端到端 **2.65–2.80 s**）。

</details>

---

## 系统架构与工作原理

MemoryH 采用**主库权威 WAL + 异步派生视图旁库 + MVCC 快照隔离多阶段检索**的分层架构。所有派生索引（`.mhi` 封段文件、ScaNN 分区、`.memoryh-views-v2/` L1 摘要与清点原子项）均以主库不可变记录 ID 和修订号为唯一真源，支持损坏自愈与无损跨精度重编码。

### 1. 总体架构图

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

### 2. 自适应多阶段检索与多跳取证流水线

单次查询在同一个不可变读取快照上完成从意图分流、多角度召回、证据窗重排、条件追索到逐字证据块打包的全过程：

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

### 3. 五大核心子系统设计要点

1. **版本化持久存储与 MVCC 快照（`Store` / `SharedStore`）**
   - **追加式段日志与崩溃自愈**：每个非空事务分配递增修订号并写入带 CRC32 的 `.mhl` 二进制段（默认目标 `64 MiB`），启动自动截断半帧并校验完整帧；段封存时原子生成 `MHIDX003` `.mhi` 内存映射索引（按 `64 KiB` 块首次访问惰性校验 CRC）。
   - **机会式组提交与多级缓存**：并发写入时首个线程充当 Leader，自动合并等待队列中最多 `64` 个请求或 `1 MiB` 负载共享一次 `fsync`（单写者零等待）；冷读按段偏移排序批量 `pread`，配合字节预算原文 LRU（默认 `16 MiB`）与可选 `4 KiB` 对齐块缓存降低随机 I/O。

2. **混合召回索引（实体继承 BM25 + WAL SQ8 + ScaNN）**
   - **会话实体继承 BM25**：对话轮次键自动向前追溯 16 轮内最近 8 条发言，最多继承 12 个专名/引号词/型号锚点以 `0.25×` 词频计入倒排；前序轮次发生更正或撤回时自动同步重算。
   - **双层向量索引**：`≤ 19,999` 活跃向量常驻每维 1 字节 INT8 码，利用 ARM64 NEON `sdot` 与双侧量化残差上界筛选候选后回读 WAL 映射做 FP32 精确复算；`≥ 20,000` 向量后台构建 Google ScaNN k-means 分区索引（十万级以上自动启用 AH 候选与 BF16 重排），新写入实时点积可见并按 `50 ms` 窗口后台增量合并。

3. **后台双粒度蒸馏与动态时间线组卡（`qwen/distilled/`）**
   - **版本锚定的 L1 摘要与原子项快照**：后台 `Distiller` 通过 `RevisionCursor` 增量打包最多 4 窗 / 32 轮会话，在 GBNF 强约束下提取带原句行号引文的**事件、关系、偏好、限期计划（含 `limit_quote`）**，并同步抽取紧凑六元组**清点原子项快照**（减少约 32.5% 输出 token）。
   - **实时核验动态组卡**：首跳按快照即时拼装最多 3 张（每张 ≤ 10 行 / 320 tokens）的 **As-Of 偏好时间线**、**实体全景卡**与**宽域事件时间线**，逐行对照当前主库可见性与 `question_date` 过滤过期信息。

4. **证据窗重排、条件多跳与预算化交付（`yuanbao/`、`hop.rs`、`delivery.rs`）**
   - **证据窗与共享前缀重排**：超 512-token 长文保留开头最多 48 tokens 并按查询词密度截取核心窗口（线索分散时补打互补窗取最高分），同问题候选共享一次指令与问题前缀 KV。
   - **级联早停与有据多跳**：本地重排首批最多 24 条；仅请求量 `≤ 16` 的单事实查询可用高置信命中跳过后续打分，非聚合查询在至少 `min(k, 4)` 条不同原文获正分且各子问均命中正分原文后跳过扩展重排，清点查询采用独立来源核验条件，未打分候选结合 BM25 与向量融合排名排序。缺桥接事实时先核验已读锚点真实存在，再发起最多 2–3 跳追索。
   - **逐字证据块打包（`DeliveryBlock`）**：先为 Top-K 锚点分配预算（超长轮次保留开头与命中片段并以省略号标明截取），随后在同会话可见的 `±1/±2` 轮中优先补齐短空洞与短发言（可附短篇会话首轮），在默认 `4,096` tokens 总预算内保留 `anchor_ids` 与 `source_ids` 溯源。

5. **跨平台推理与前台优先调度（`qwen/mps/`、`adapters.rs`、`llm/`）**
   - 原生动态库 `libmemoryh-ggml-ffi` 自动适配 Metal（默认微批 512）与 CUDA（默认微批 2,048），并保留 CPU ONNX Runtime 路径与每库 2,048 条 BPE 缓存；前台查询活跃时自动暂停投递后台蒸馏新任务以保障在线低延迟。

---

## 跨平台推理与模型路由

`QwenModels::load` 支持通过环境变量或 `ModelRouter` 接口独立编排**编码器**、**重排器**及四个**结构化生成角色**：

| 角色 / 组件 | 环境变量前缀 | 核心职责 |
| --- | --- | --- |
| `Plan` | `MEMORYH_PLAN_*` | 解析用户问题与提问日期，输出子问拆分、检索关键词与清点过滤条件 |
| `FollowUp` | `MEMORYH_FOLLOWUP_*` | 基于当前已读证据判断是否缺失桥接事实并生成下一跳追问 |
| `Inventory` | `MEMORYH_INVENTORY_*` | 对清点题未命中快照的新增候选原句执行在线实体抽取与归并 |
| `Distill` | `MEMORYH_DISTILL_*` | 后台对新增会话窗口抽取 L1 结构化摘要与清点原子项 |
| 推理 / 全局兜底 | `MEMORYH_REASONER_*` / `MEMORYH_LLM_*` | `REASONER` 同时覆盖 `Plan` + `FollowUp`；`LLM` 作为全部四角色默认后端 |
| 独立编码 / 重排 | `MEMORYH_EMBED_*` / `MEMORYH_RERANK_*` | 对接远程 `/v1/embeddings` 与 `vllm_completions` / `sglang` / `rerank_score` 服务 |

### 常见部署拓扑示例

1. **端云混合路由（本机 2B 负责高频蒸馏与清点，云端大模型负责复杂拆问与多跳追问）**：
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

3. **多存储节点共享远程推理池（存储节点仅需两个 `tokenizer.json` 与 ScaNN 动态库）**：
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

在 Rust 宿主中通过 `ModelRouter` 编程式配置混合路由：

```rust
use memoryh::qwen::llm::{Dialect, HttpAdapter, LlmRole, ModelRouter, ProviderConfig};
use std::sync::Arc;

let mut cloud = ProviderConfig::new(
    "https://api.openai.com/v1",
    "gpt-4.1-mini",
    Dialect::CloudOpenAiCompat,
)?;
cloud.api_key = Some(std::env::var("OPENAI_API_KEY")?);
let reasoner = Arc::new(HttpAdapter::new(cloud)?);

let router = ModelRouter::new(HttpAdapter::local("127.0.0.1:8080".parse()?)?)
    .with_role(LlmRole::Plan, reasoner.clone())
    .with_role(LlmRole::FollowUp, reasoner);
let models = models.with_llm_router(router);
```

<details>
<summary><b>⚙️ 展开查看检索预算调优环境变量与跨精度迁移工具</b></summary>

#### 检索与并发调优参数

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

#### 跨后端 / 跨精度无损重编码迁移

当在 BGE、CPU INT8、Metal FP16 或 GGML `Q8_0` 不同向量空间之间切换时，可在关闭源库后按原事务顺序无损重编码：

```sh
cargo run --locked --release --features qwen --example qwen_reindex -- \
  "$SOURCE_STORE" "$OUTPUT_PARENT" target/memoryh-models/qwen \
  target/memoryh-models/yuanbao "$ONNX_RUNTIME_LIB"
```

</details>

---

## 目录结构

```text
MemoryH/
├── src/
│   ├── lib.rs                 # Store 核心入口、Memory/Mutation/Record 定义与 MVCC 事务流
│   ├── log.rs / format.rs     # 追加式二进制段日志 (.mhl)、CRC32 帧编解码与崩溃截断恢复
│   ├── group.rs               # SharedStore 无定时器机会式组提交与并发快照发布
│   ├── checkpoint.rs          # 封段内存映射索引 (.mhi MHIDX003) 构建与 64 KiB 惰性校验
│   ├── cache.rs               # 字节预算原文 LRU 缓存与 4 KiB 对齐磁盘块缓存
│   ├── journal.rs             # RevisionCursor 按段偏移增量遍历历史提交
│   ├── retrieval/             # 混合召回内核：Jieba Block-Max BM25、实体继承、WAL SQ8、ScaNN 桥接
│   ├── qwen/                  # QwenStore 全链路：拆问规划、L1 蒸馏与组卡、Yuanbao 证据窗重排、
│   │                          # 条件多跳 (hop.rs)、清点核验、逐字交付块 (delivery.rs) 与四角色路由
│   ├── bge.rs                 # 可选轻量级中文 BGE-small-zh-v1.5 CPU ONNX 存储封装
│   └── python.rs              # PyO3 原生扩展模块 (memoryh_store)
├── native/scann/              # Google Research ScaNN C++ 分区/AH/BF16 桥接层 (bridge.cc)
├── scripts/                   # 模型准备 (GGML Metal/CUDA, ONNX)、原生库编译与自动化评测脚本
├── examples/                  # Rust 原生基准与运维工具 (qwen_benchmark, qwen_reindex, group_commit 等)
└── tests/                     # 事务一致性、强杀恢复、HTTP 推理路由与中文记忆开发集测试
```

---

## 测试与基准复现

运行全套 Rust 单元测试与集成测试：

```sh
cargo test --locked --all-features
```

<details>
<summary><b>🔬 展开查看全部基准测试复现命令（LongMemEval-S / V2 / LoCoMo / 存储微基准）</b></summary>

### 1. LongMemEval-S

- **EverOS 协议 500 题端到端评测（最新 93.6% 路线，常驻 Metal 进程 + 逐字交付块）**：
  ```sh
  export MEMORYH_EVEROS_OUT="$PWD/target/lme-s-everos-resident"
  uv run --script scripts/prepare-qwen-ggml.py
  python3 scripts/longmemeval-everos-retrieve.py --prepare-only
  python3 scripts/longmemeval-everos-supervise.py
  # 实时查看评测进度面板（http://127.0.0.1:8766/everos）
  python3 scripts/longmemeval-progress.py --out target/lme-qwen-main --port 8766
  ```

- **官方 cleaned 500 题会话级评测（`QwenStore` Top 5 完整会话 + GPT-4o Chain-of-Note）**：
  ```sh
  RUN_DIR=target/lme-qwen-main
  uv run --script longmemeval_qwen.py --data "$LME_DIR/longmemeval_s_cleaned.json" --official-dir "$LME_DIR" --out "$RUN_DIR"
  uv run --script longmemeval_qwen.py --data "$LME_DIR/longmemeval_s_cleaned.json" --official-dir "$LME_DIR" --out "$RUN_DIR" --follow-qa --budget 45
  ```
  早期 BGE + FTS5 / 语义二叉树对照可使用 `longmemeval_benchmark.py` 与 `longmemeval_qa.py` 复现，详见 [早期报告](longmemeval-results.md)。

### 2. LongMemEval-V2 Small

支持 Web（240 题）与 Enterprise（211 题）多模态轨迹状态检索及官方 LAFS Gain 榜单对比：

```sh
for domain in web enterprise; do
  python longmemeval_v2.py run "$domain" || exit 1
done
python longmemeval_v2.py compare
```

### 3. 中文定向用例、LoCoMo 与存储 / 百万向量微基准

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

</details>

---

## 贡献与开源协议

欢迎提交 Issue 与 Pull Request 参与共建！在提交代码前请确保通过 `cargo test --locked --all-features` 验证。

本项目基于 [MIT License](LICENSE) 开源。
