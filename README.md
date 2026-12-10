<div align="center">

# MemoryH

**面向 AI Agent 与大模型的嵌入式版本化长记忆引擎**

*Embedded, MVCC-Versioned Long-Term Memory & Multi-Hop Evidence Engine in Rust (with Python Bindings)*

[![License: MIT](https://img.shields.io/badge/License-MIT-2563eb.svg)](LICENSE)
[![Rust](https://img.shields.io/badge/Rust-1.89%2B%20(Edition%202024)-ea580c.svg)](Cargo.toml)
[![Python](https://img.shields.io/badge/Python-3.12%2B-3776ab.svg)](pyproject.toml)
[![Backends](https://img.shields.io/badge/Inference-Metal%20%7C%20CUDA%20%7C%20ONNX%20%7C%20OpenAI--Compat-0d9488.svg)](docs/deployment-and-routing.md)
[![LongMemEval-S](https://img.shields.io/badge/LongMemEval--S-94.2%25%20(500%20Q)-16a34a.svg)](docs/benchmarks.md)

[**核心亮点**](#核心亮点) · [**基准速览**](#基准速览) · [**快速上手**](#快速上手) · [**架构与文档**](#架构概览与技术文档) · [**贡献与协议**](#测试与开源协议)

</div>

---

## 项目简介

**MemoryH** 是一个用 Rust 编写的**嵌入式版本化记忆存储与多阶段检索引擎**，同时提供原生 Rust Crate（`memoryh`）与 Python 扩展（`memoryh_store`）。它像 SQLite 一样以单目录嵌入式形态运行、零外部存储服务依赖，专为智能体（AI Agents）的**长期多会话记忆、事实更正审计、跨期时间推理与多跳取证问答**设计。

在单台 **16 GB Apple M4** 本机仅运行 **2.42 GiB 轻量模型栈**（`Qwen3.5-2B` + `Qwen3-Embedding-0.6B` + `Yuanbao-Reranker-0.6B`）的条件下，MemoryH 在 **LongMemEval-S（500 题）** 上取得 **94.2%（471/500，宏平均 96.0%）** 的端到端准确率，交付给阅读器大模型的平均上下文仅 **4,912 tokens**。

你可以按场景渐进式接入，无需为轻量需求承担重度开销：

- **`Store`（零模型纯存储检索内核，微秒级）**：无任何模型或网络依赖，开箱提供 MVCC 原子版本演进、实体继承 Block-Max BM25、无损 SQ8 精确扫描，以及可选的 `CompactSq8` 紧凑向量落盘与冷段 FP32 剥离（`compact_sealed_vectors`）。
- **`MemoryEngine`（全链路时间感知与多跳记忆引擎）**：内置快路径分流（单事实查询低至百毫秒级）、后台双粒度蒸馏、证据窗重排与多跳清点，支持本机 Metal/CUDA/CPU 与远程 OpenAI/vLLM 四角色混合路由。

---

## 核心亮点

| 维度 | 朴素向量库 / 传统 RAG | 重型云端记忆服务 | **MemoryH** |
| --- | --- | --- | --- |
| **部署形态** | 需维护独立向量服务或拼接多组件 | 依赖 Postgres + 向量库 + 图库多集群 | **单进程嵌入式目录**（WAL + mmap 索引），零外部数据库依赖 |
| **事实更正** | 仅追加切片或粗暴覆盖，旧事实易泄露 | 在线大模型改写合并，原话易失真 | **原生 MVCC（`Put` / `Replace` / `Retract`）**，旧版零泄露且可按修订号审计 |
| **混合召回** | 纯向量易漏型号/专名，代词省略难召回 | 摘要丢失细节，或整段会话塞入上下文 | **前 16 轮实体继承 BM25 + SQ8（支持紧凑落盘与按需复算）/ ScaNN + 证据窗交叉重排** |
| **时间与多跳** | 缺乏时间锚点与跨会话清点能力 | 多次全量检索，延迟高且易幻觉 | **As-Of 动态时间线组卡 + 清点原子项快照（`≤ 0.1 ms`）+ 锚点核验二/三跳追索** |
| **上下文开销** | Top-K 完整会话动辄 `14K–50K+` tokens | 归纳摘要可能遗漏关键原句 | **4K 预算逐字证据块（`DeliveryBlock`）**，保留原话、邻轮语境与出处 ID |

---

## 基准速览

以下数据均在单台 **16 GB Apple M4（macOS `arm64`）** 实测采集，对齐 [EverOS `d2b74780`](https://github.com/EverMind-AI/EverOS/blob/d2b74780a443c6d7304ca9aa1bfdf36fdc6d7c9b/benchmarks/configs/longmemeval.toml) 评测协议：

| 系统 / 路线 | 检索与交付单元 | 作答模型 | 平均输入 Tokens | Overall Accuracy | Task-Averaged |
| --- | --- | --- | ---: | ---: | ---: |
| **MemoryH（`44fa3eb`）** | 双路召回 + 证据窗重排 + 逐字证据块 | GPT-5.6 Terra（`xhigh`） | **4,912** | **471 / 500（94.2%）** | **96.0%** |
| [EverOS 官宣基线](https://github.com/EverMind-AI/EverOS/blob/d2b74780a443c6d7304ca9aa1bfdf36fdc6d7c9b/benchmarks/README.md) | 多轮检索，最多 20 个归纳 episode | Gemini 3.6 Flash | — | 94.0% | — |
| [官方 BM25 基线](benchmarks/reports/longmemeval-results.md) | 会话级 BM25，Top 5 完整会话 | `gpt-4o-2024-08-06` | 14,312 | 366 / 500（73.2%） | 75.1% |

- **LongMemEval-S 分题型准确率**：单会话用户 **100.0%**（70/70）· 单会话偏好 **100.0%**（30/30）· 单会话助手 **98.2%**（55/56）· 知识更新 **97.4%**（76/78）· 时间推理 **93.2%**（124/133）· 多会话综合 **87.2%**（116/133）。
- **存储与检索内核性能**：热读 P50 **0.33 µs**（比 SQLite 快 **9.5×**）· 8 写者组提交 **1,410 req/s**（`SIGKILL` 零丢写）· 百万行 1,024 维 SQ8 精确扫描 **28.61 ms**（常驻内存缩至 1/4，Top-16 与 FP32 **100% 一致**）· 在线快路径 CPU P50 **57.2 ms** / Metal GPU **220 ms** · 500 题多跳端到端检索 P50 **9.31 s**。
- **紧凑向量存储与按需复算（`CompactSq8`）**：在 LongMemEval-S 全部 500 份历史（246,918 轮）上剥离磁盘 FP32 向量后，纯向量持久化体积缩减 **74.6%**（整库缩减 **59.4%**，1,213 → 493 MiB），470 题 All-Gold Recall@20 与 FP32 基线 **完全持平（451/470 = 95.96%）**，阅读 Prompt 逐字节复现率 **93.8%（469/500）**。

👉 完整评测环境、分阶段耗时、跨作答模型说明及一键复现脚本见 **[基准评测详情与复现指南](docs/benchmarks.md)**。

---

## 快速上手

### 1. 安装

**环境要求**：Rust **1.89+**（Edition 2024）；编译 `engine` 特性或 Python 绑定需 Python **3.12+**、**[uv](https://docs.astral.sh/uv/)** 与系统 C/C++ 工具链。

- **Rust（`Cargo.toml`）**：
  ```toml
  [dependencies]
  memoryh = { git = "https://github.com/elloray/MemoryH.git" }                     # 零模型纯内核 Store
  # memoryh = { git = "https://github.com/elloray/MemoryH.git", features = ["engine"] } # 全链路 MemoryEngine
  ```

- **Python（`memoryh_store`）**：
  ```sh
  git clone https://github.com/elloray/MemoryH.git && cd MemoryH
  uv venv --python 3.12 && source .venv/bin/activate
  uv pip install "maturin>=1.10,<2"
  maturin develop --release --features python,engine,pyo3/extension-module
  ```

### 2. 零模型 30 秒上手（Rust / Python `Store`）

无需下载任何模型权重，`Store`（Python 端为 `from memoryh_store import Store`）即可直接运行版本化读写与检索：

```rust
use memoryh::{Memory, Mutation, Options, Query, SearchMethod, SearchOptions, Store};

fn main() -> memoryh::Result<()> {
    let mut store = Store::open("memoryh-data", Options::default())?;

    // 1. 写入初始记忆，随后原子更正（Replace）：旧版本自动从当前检索隐藏，但保留审计链路
    store.apply(&[Mutation::Put(Memory {
        id: "coffee-v1".into(),
        key: "prefs.coffee".into(),
        source: "2026-06-01 对话".into(),
        body: "美式加冰，不加奶".into(),
        ..Memory::default()
    })])?;
    store.apply(&[Mutation::Replace {
        expected_id: "coffee-v1".into(),
        memory: Memory {
            id: "coffee-v2".into(),
            key: "prefs.coffee".into(),
            source: "2026-06-15 对话".into(),
            body: "最近改成热拿铁，换无糖燕麦奶".into(),
            ..Memory::default()
        },
    }])?;

    let hits = store.retrieve(
        &[Query { text: "拿铁 燕麦奶", embedding: None }],
        &SearchOptions::default(),
        SearchMethod::Keywords,
    )?;
    println!("当前生效: {}", hits[0].memory.body);
    println!("历史审计: {}", store.get_by_id("coffee-v1")?.unwrap().memory.body);
    Ok(())
}
```

### 3. 全链路时间感知与多跳检索（`MemoryEngine`）

首次运行前，先准备本地轻量模型栈（共 **2.42 GiB**）与原生加速库（macOS Apple Silicon 可直接运行 `python3 benchmarks/suites/scann/benchmark-scann.py` 一键准备并回归验证；启用进程内 `ggml-metal` / `ggml-cuda` GPU 加速如下）：

```sh
bash scripts/build-scann.sh
uv run --script scripts/prepare-ggml.py
export MEMORYH_ENCODER_GGML_DIR="$PWD/target/qwen-ggml-q8"
export MEMORYH_RERANKER_GGML_DIR="$PWD/target/qwen-ggml-q8"

# 启动本机 Qwen3.5-2B 规划与蒸馏服务（亦可改配 Ollama / vLLM / 云端 API）
target/scann-eval/deps/llama/llama-server \
  -m target/memoryh-models/splitter/Qwen3.5-2B-Q4_K_M.gguf \
  -a memoryh-qwen3.5-2b --host 127.0.0.1 --port 8080 \
  -ngl 99 -fa on -t 2 -tb 2 -np 4 -c 16384 --reasoning off --cache-prompt --cache-ram 512
```

在 Python Agent 中写入多轮对话并获取控制在 4K token 预算内的逐字证据块 `DeliveryBlock`（Rust `MemoryEngine` 同理支持 `retrieve` / `retrieve_profiled_with_context` / `ingest`）：

```python
import os
from memoryh_store import MemoryEngine

ort_lib = os.environ.get("ONNX_RUNTIME_LIB", "target/ort-cpu/build/Release/libonnxruntime.1.32.0.dylib")
engine = MemoryEngine("memoryh-demo", "target/memoryh-models/qwen", "target/memoryh-models/yuanbao", ort_lib)

try:
    engine.apply([
        ("s1-t1", "sess-1:1", "2026-06-10 Session 1", "User: 最近准备控糖，晚餐尽量低碳水、不吃夜宵。", None),
        ("s1-t2", "sess-1:2", "2026-06-10 Session 1", "Assistant: 好的，已记下低碳水且戒夜宵的晚餐原则。", None),
    ])

    blocks = engine.search_blocks("我十天前定过什么晚餐饮食原则？", k=5, question_date="2026-06-20")
    for block in blocks:
        print(block["anchor_ids"], block["text"])
finally:
    engine.close()
```

> [!TIP]
> **字段约定速记**（详见[数据模型与字段约定](docs/architecture.md#1-数据模型与字段约定)）：
> - 对话轮次 `key` 使用 **`<session_id>:<turn_no>`**（如 `"sess-1:1"`），自动激活同会话实体继承、打包蒸馏与邻轮展开；
> - `source` 以 **`YYYY-MM-DD`** 开头（如 `"2026-06-10 Session 1"`），自动激活提问日过滤、相对天数提示与动态时间线组卡；
> - 对话 `body` 带 **`User:` / `Assistant:`**（或 `用户:` / `助手:`）前缀时，超长轮次自动按角色执行首尾保留编码。

---

## 架构概览与技术文档

```mermaid
flowchart LR
    W["写入与更正<br/>Put / Replace / Retract"] --> Core["MVCC 存储内核<br/>.mhl WAL + .mhi mmap + 组提交"]
    Core --> Recall["双路混合召回<br/>实体继承 BM25 + SQ8 / ScaNN"]
    Core -. "RevisionCursor 异步增量" .-> Views["双粒度派生旁库<br/>L1 摘要 + 清点原子项快照"]
    Views --> Recall
    Recall --> Rerank["自适应重排与多跳<br/>Yuanbao 证据窗 + 锚点二/三跳"]
    Rerank --> Delivery["4K 预算逐字交付<br/>DeliveryBlock + 邻轮展开"]
```

### 深入阅读文档

| 文档 | 内容概要 |
| --- | --- |
| **[系统架构、数据模型与检索原理](docs/architecture.md)** | 字段格式规范、完整分层架构图、MVCC 存储内核、SQ8/ScaNN 混合索引、L1 蒸馏组卡、证据窗重排与并发模型边界 |
| **[推理后端部署、四角色路由与性能调优](docs/deployment-and-routing.md)** | Metal / CUDA / Linux 构建、端云与 vLLM 四角色路由矩阵、Rust `ModelRouter`、Python `callbacks` 回调与跨精度迁移 |
| **[基准评测详情与完整复现指南](docs/benchmarks.md)** | LongMemEval-S / V2、LoCoMo 及存储微基准完整数据、软硬件明细、历史专项报告索引与全套复现命令 |

### 仓库结构

```text
MemoryH/
├── src/
│   ├── lib.rs                 # Crate 根入口：公开数据类型 (Error, Memory, Mutation, Options) 与重导出
│   ├── storage/               # MVCC 版本化存储子系统：段日志 (.mhl)、封段索引 (.mhi)、组提交、缓存与游标
│   ├── retrieval/             # 双路混合召回子系统：Jieba Block-Max BM25、实体继承、WAL SQ8、ScaNN 桥接
│   ├── engine/                # 全链路引擎：模型池、规划拆问、L1 蒸馏、证据窗重排、多跳清点与逐字交付
│   └── python/                # PyO3 原生绑定扩展 (memoryh_store)
├── native/                    # 原生 C++ 桥接与补丁 (scann/, ggml/, mps/, onnxruntime/)
├── scripts/                   # 环境依赖编译与模型权重准备脚本
├── benchmarks/                # 评测套件 (suites/)、公开报告 (reports/)、测试夹具与归档产物
├── docs/                      # 架构原理、模型路由部署与基准复现技术文档
├── examples/                  # Rust 原生运维工具与微基准示例
└── tests/                     # 事务一致性、崩溃恢复、HTTP 路由与常驻进程测试
```

---

## 测试与开源协议

无需下载外部模型即可运行核心测试套件：

```sh
cargo test --locked                # 纯存储与混合检索内核测试
cargo test --locked --all-features # 含多角色模型路由、蒸馏恢复、Python 绑定与回环 Mock 的全量测试
python3 -m unittest discover -s tests
```

欢迎提交 Issue 与 Pull Request 参与共建！本项目基于 [MIT License](LICENSE) 开源。
