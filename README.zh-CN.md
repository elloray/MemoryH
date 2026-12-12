<div align="center">

# MemoryH

**像 SQLite 一样开箱即用的 AI Agent 嵌入式长记忆引擎**

Rust Crate (`memoryh`) · Python 扩展 (`memoryh_store`) · 内置 MCP 服务 (`memoryh-mcp`)

[English](README.md) · **简体中文**

[![License: MIT](https://img.shields.io/badge/License-MIT-2563eb.svg)](LICENSE)
[![Rust](https://img.shields.io/badge/Rust-1.89%2B-ea580c.svg)](Cargo.toml)
[![Python](https://img.shields.io/badge/Python-3.12%2B-3776ab.svg)](pyproject.toml)
[![MCP](https://img.shields.io/badge/MCP-stdio-7c3aed.svg)](#mcp-接入)
[![LongMemEval-S](https://img.shields.io/badge/LongMemEval--S-94.6%25-16a34a.svg)](docs/benchmarks.md)

[为什么选它](#为什么选-memoryh) · [核心指标](#核心指标) · [快速开始](#快速开始) · [架构与文档](#架构与文档)

</div>

---

## 为什么选 MemoryH

给 AI Agent 做长期记忆，通常绕不开 **Postgres + 向量库 + 图库** 的重型运维，或者在信息更新后反复召回过时记忆。**MemoryH** 把版本化存储、混合检索、时间推理与 MCP 服务收进一个**单目录嵌入式 Rust 引擎**：

- **嵌入式存储**将 `.mhl` 日志与 `MHIDX007` 内存映射索引放在一个目录内，直接在应用进程中运行，无需另行部署数据库或向量服务。
- **MVCC 版本管理**支持原子执行 `Put`、`Replace` 和 `Retract`。检索只返回活跃版本，可按命名空间和标签筛选。旧版本仍可按修订号或版本 ID 追溯。
- **LongMemEval-S 答对 473/500 题（94.6%）**。本地检索交付带出处的原文证据块，GPT-5.6 Terra 每题平均读入 4,908 tokens。
- **省磁盘、省内存、微秒级响应**：`CompactSq8` 省 **74.6%** 纯向量体积且 Recall@20 零掉点；热读 **0.33 µs**（快于 SQLite **9.5×**）；百万行冷启动 **0.28 s / 135 MiB**，百万向量 SQ8 精确扫描 **28.6 ms**。
- **按需渐进接入**：可零模型秒启（纯存储 + BM25 + MCP），也可开启完整语义召回、证据窗重排、时间线与多跳追索，支持 Metal / CUDA / ONNX 及任意 OpenAI 兼容 API。

| 维度 | 传统向量库 / 朴素 RAG | 重型云端记忆服务 | **MemoryH** |
| --- | --- | --- | --- |
| **部署** | 需维护独立向量服务 | Postgres + 向量库 + 图库多集群 | **单目录嵌入式** + 内置 `memoryh-mcp` |
| **更新与隔离** | 覆盖或重复追加，旧事实易泄露 | 在线改写合并，原话易失真 | **原生 MVCC** + `namespace / tags` 筛选 |
| **召回与精度** | 纯向量易漏专名/型号/指代 | 摘要丢失细节 | **实体继承 BM25 + SQ8/ScaNN + 证据窗重排** |
| **交付上下文** | Top-K 整段会话 `14K–50K+` tokens | 归纳摘要可能失真 | **4K 预算逐字证据块**，附原句与邻轮出处 |

---

## 核心指标

本轮在 **Apple M5 Max（128 GiB 统一内存）** 上运行 MemoryH 检索，作答与判分通过 OpenAI API 完成。500 题沿用 [EverOS 评测协议](https://github.com/EverMind-AI/EverOS/blob/d2b74780a443c6d7304ca9aa1bfdf36fdc6d7c9b/benchmarks/configs/longmemeval.toml)。

| 方案 | 检索与交付单元 | 作答模型 | 平均输入 Tokens | Overall | Task-Avg |
| --- | --- | --- | ---: | ---: | ---: |
| **MemoryH（`42b0723`）** | 双路召回 + 证据窗重排 + 逐字证据块 | GPT-5.6 Terra (`xhigh`) | **4,908** | **473/500 (94.6%)** | **96.0%** |
| [EverOS 基线](https://github.com/EverMind-AI/EverOS/blob/d2b74780a443c6d7304ca9aa1bfdf36fdc6d7c9b/benchmarks/README.md) | 多轮检索，最多 20 个归纳 episode | Gemini 3.6 Flash | — | 94.0% | — |
| [官方 BM25](benchmarks/reports/longmemeval-results.md) | 会话级 BM25，Top 5 完整会话 | `gpt-4o-2024-08-06` | 14,312 | 366/500 (73.2%) | 75.1% |

- **分题型准确率**为单会话用户 69/70（98.6%）、偏好 30/30（100%）、助手 54/56（96.4%）、知识更新 76/78（97.4%）、时间推理 125/133（94.0%）、多会话综合 119/133（89.5%）。
- **M4 紧凑向量对照（`CompactSq8`）**：LongMemEval-S 500 库总磁盘 **-59.4%**（1,213 → 493 MiB）、纯向量 **-74.6%**，All-Gold Recall@20 与 FP32 **完全持平（451/470 = 95.96%）**，阅读 Prompt 逐字节一致 **93.8%**。
- **M4 内核速度**：热读 P50 **0.33 µs** · 8 写者组提交 **1,410 req/s**（`SIGKILL` 零丢写）· 百万行冷启动 **0.28–0.75 s / 135 MiB** · 百万行 SQ8 精确扫描 **28.61 ms**（ARM NEON / x86 AVX2 & VNNI）· 并行单事实探针 **105 ms**。

完整评测与复现脚本见 [docs/benchmarks.md](docs/benchmarks.md)。

---

## 快速开始

环境要求：Rust **1.89+**（Edition 2024）；Python 绑定或 `engine` 特性需 Python **3.12+** 与 [uv](https://docs.astral.sh/uv/)。

### MCP 接入

内置单二进制 stdio MCP 服务端 `memoryh-mcp`，零模型即可秒启，直接接入 Claude Code、Cursor、Claude Desktop、Windsurf 等客户端：

```sh
# 1. 编译（零模型版；如需语义向量与 4K DeliveryBlock，改为 --features mcp,engine）
cargo build --release --locked --features mcp --bin memoryh-mcp

# 2. Claude Code 一键注册
claude mcp add memoryh -- \
  /path/to/MemoryH/target/release/memoryh-mcp \
  --dir "$HOME/.memoryh/mcp-data" --compact-vectors
```

**Cursor / Claude Desktop / 通用 `mcpServers` 配置**：

```json
{
  "mcpServers": {
    "memoryh": {
      "command": "/path/to/MemoryH/target/release/memoryh-mcp",
      "args": ["--dir", "/Users/yourname/.memoryh/mcp-data", "--compact-vectors"]
    }
  }
}
```

<details>
<summary>展开查看：启用全链路 MemoryEngine 模式的 MCP 配置与 CLI 参数</summary>

使用 `cargo build --release --locked --features mcp,engine --bin memoryh-mcp` 编译后，传入本地模型路径即可开启语义召回、证据窗重排、As-Of 时间过滤与 `DeliveryBlock`：

```json
{
  "mcpServers": {
    "memoryh": {
      "command": "/path/to/MemoryH/target/release/memoryh-mcp",
      "args": [
        "--dir", "/Users/yourname/.memoryh/mcp-data",
        "--compact-vectors",
        "--encoder-dir", "/path/to/MemoryH/target/memoryh-models/qwen",
        "--reranker-dir", "/path/to/MemoryH/target/memoryh-models/yuanbao",
        "--ort-lib", "/path/to/MemoryH/target/ort-cpu/build/Release/libonnxruntime.1.32.0.dylib"
      ],
      "env": {
        "MEMORYH_ENCODER_GGML_DIR": "/path/to/MemoryH/target/qwen-ggml-q8",
        "MEMORYH_RERANKER_GGML_DIR": "/path/to/MemoryH/target/qwen-ggml-q8"
      }
    }
  }
}
```

用 `--dir`（`MEMORYH_DIR`）选择目录，`--compact-vectors`（`MEMORYH_VECTOR_STORAGE=compact_sq8`）启用紧凑写入，`--namespace`（`MEMORYH_NAMESPACE`）指定默认命名空间。`--segment-mb` 和 `--cache-mb` 分别设置段大小和缓存预算。单个目录由一个进程独占文件锁，多个独立进程请使用不同目录。

</details>

| 工具 | 用途 | 关键参数 |
| --- | --- | --- |
| `memory_put` | 写入新记忆（已存在则报 MVCC 冲突） | `key`, `body`, 可选 `id`, `source`, `namespace`, `tags`, `session_id`, `turn_index`, `role`, `timestamp_ms`, `entities` |
| `memory_replace` | 乐观并发原子更正，自动隐藏旧版 | `key`, `expected_id`, `body` + 可选元数据 |
| `memory_retract` | 撤回活跃记忆并保留审计历史 | `key`, `expected_id` |
| `memory_search` | BM25（Store）或混合召回与证据块（Engine） | `query`，可选 `top_k`、`namespace`、`tags`。仅 Engine 支持 `question_date`、`as_of_ms`、`hybrid` |
| `memory_get` | 读当前版、历史快照或不可变版本 ID | `key`（+ 可选 `revision`）或 `id` |
| `memory_audit` | 查指定 `key` 演进时间线或库状态 | 可选 `key`, `include_records` |
| `memory_compact` | 冷段向量转 `CompactSq8` 或归档退役段 | 可选 `keep_recent_fp32`, `rotate_active`, `archive_keep_recent` |

`tools/list` 按当前后端返回参数定义。Store 会把 `question_date`、`as_of_ms` 和 `hybrid` 的 `null` 值视为省略。为这些仅限 Engine 的选项提供具体值时，即使是 `hybrid=false`，Store 也会返回 `isError: true`。`--namespace` 仅为写入和检索提供默认值，调用方可以覆盖。按 key 或 ID 读取、审计和维护的范围是整个目录。需要强制隔离时，请分目录部署或在宿主侧校验权限。

### Rust 零模型内核（`Store`）

```toml
[dependencies]
memoryh = { git = "https://github.com/elloray/MemoryH.git" }
# 全链路引擎: features = ["engine"]
```

```rust
use memoryh::{Memory, Mutation, Options, Query, SearchMethod, SearchOptions, Store};

fn main() -> memoryh::Result<()> {
    let mut store = Store::open("memoryh-data", Options::default())?;

    // 写入并原子更正：旧版本从活跃检索隐藏，但随时可审计
    store.apply(&[Mutation::Put(Memory {
        id: "coffee-v1".into(),
        key: "prefs.coffee".into(),
        source: "2026-06-01".into(),
        body: "美式加冰，不加奶".into(),
        ..Memory::default()
    })])?;
    store.apply(&[Mutation::Replace {
        expected_id: "coffee-v1".into(),
        memory: Memory {
            id: "coffee-v2".into(),
            key: "prefs.coffee".into(),
            source: "2026-06-15".into(),
            body: "改喝热拿铁，无糖燕麦奶".into(),
            ..Memory::default()
        },
    }])?;

    let hits = store.retrieve(
        &[Query { text: "拿铁 燕麦奶", embedding: None }],
        &SearchOptions::default(),
        SearchMethod::Keywords,
    )?;
    println!("当前: {}", hits[0].memory.body);
    println!("历史: {}", store.get_by_id("coffee-v1")?.unwrap().memory.body);
    Ok(())
}
```

### Python 基础检索（`Store`）

在仓库根目录的虚拟环境中运行 `uv pip install .`。`Store.retrieve` 默认检索未指定命名空间的记录。`retrieve_filtered` 可以选择命名空间，并要求记录同时拥有给定的所有标签。

```python
from tempfile import TemporaryDirectory
from memoryh_store import Store

with TemporaryDirectory() as path:
    store = Store(path)
    try:
        store.apply(
            [("v1", "coffee", "", "I prefer oat milk.", None)],
            metadata=[{"namespace": "home", "tags": ["food"]}],
        )
        rows = store.retrieve_filtered(
            [("oat", None)], top_k=5, method="keywords",
            namespace="home", tags=["food"],
        )
        print(rows[0]["body"], rows[0]["revision"])
    finally:
        store.close()
```

每条查询传入 `(文本, 向量或 None)`。`method` 可选 `"keywords"`、`"flat"`（默认）和 `"tree"`。返回最多 `top_k` 条记录字典，默认 5 条，包含正文、元数据、版本和被替代的 ID。离线评测可继续用 `Store.search` 获取包括完整平面向量排名在内的多组榜单。

Python 的 `Store` 和 `MemoryEngine` 都可以传入 `vector_storage="compact_sq8"`，默认按 `"fp32"` 写入。转换已有向量时，`compact_sealed_vectors(keep_recent_fp32=1)` 会保留活跃段和最新一个封段，`compact_vectors()` 会轮换活跃段并转换全部 FP32 向量。两个方法都返回变化段的数量、向量数和压缩前后字节数。

### Python 全链路引擎（`MemoryEngine`）

```sh
git clone https://github.com/elloray/MemoryH.git && cd MemoryH
uv venv --python 3.12 && source .venv/bin/activate
uv pip install "maturin>=1.10,<2"
maturin develop --release --features python,engine,pyo3/extension-module
```

准备本机 2.42 GiB 轻量模型与 GPU 加速（也可通过环境变量接入 Ollama / vLLM / OpenAI，详见[部署与路由](docs/deployment-and-routing.md)）：

```sh
bash scripts/build-scann.sh
uv run --script scripts/prepare-ggml.py
export MEMORYH_ENCODER_GGML_DIR="$PWD/target/qwen-ggml-q8"
export MEMORYH_RERANKER_GGML_DIR="$PWD/target/qwen-ggml-q8"

target/scann-eval/deps/llama/llama-server \
  -m target/memoryh-models/splitter/Qwen3.5-2B-Q4_K_M.gguf \
  -a memoryh-qwen3.5-2b --host 127.0.0.1 --port 8080 \
  -ngl 99 -fa on -t 2 -tb 2 -np 4 -c 16384 --reasoning off --cache-prompt --cache-ram 512
```

```python
import os
from memoryh_store import MemoryEngine

ort_lib = os.environ.get("ONNX_RUNTIME_LIB", "target/ort-cpu/build/Release/libonnxruntime.1.32.0.dylib")
engine = MemoryEngine("memoryh-demo", "target/memoryh-models/qwen", "target/memoryh-models/yuanbao", ort_lib)

try:
    engine.apply([
        ("s1-t1", "sess-1:1", "2026-06-10 Session 1", "User: 最近准备控糖，晚餐低碳水、不吃夜宵。", None),
        ("s1-t2", "sess-1:2", "2026-06-10 Session 1", "Assistant: 好的，已记下你的晚餐控糖原则。", None),
    ])
    for block in engine.search_blocks("我十天前定过什么晚餐原则？", k=5, question_date="2026-06-20"):
        print(block["anchor_ids"], block["text"])
finally:
    engine.close()
```

> 使用 `<session_id>:<turn_no>` 或结构化会话坐标启用实体继承和邻轮展开。Engine 在当前活跃版本上按 `question_date`（含当天）或 `as_of_ms`（含该毫秒）筛选原文与摘要来源。只有日期的来源按 UTC 零时计算。查看已更正或撤回的历史版本请用 `get_at`。

---

## 架构与文档

**升级已有目录**时，首次打开可能需要从 WAL 重建旧索引。外部消费者若以 JSON 保存 `RevisionCursor`，请在首次压缩向量前用新版续读并保存游标。若旧帧已被改写，旧游标可能需要从头重放。压缩全程持有写入锁，替换文件和重载索引时会暂停依赖文件偏移的读取，建议安排在低峰期。详见[升级说明](docs/architecture.md#升级已有目录)。

```mermaid
flowchart LR
    W["Put / Replace / Retract"] --> Core["MVCC 存储内核<br/>.mhl WAL + MHIDX007 mmap"]
    Core --> Recall["双路召回<br/>实体继承 BM25 + SQ8 / ScaNN"]
    Core -. "RevisionCursor" .-> Views["后台派生旁库<br/>L1 摘要 + 清点原子"]
    Views --> Recall
    Recall --> Rerank["并行探针 + 证据窗重排 + 多跳"]
    Rerank --> Delivery["4K 逐字证据块<br/>DeliveryBlock"]
```

| 文档 | 内容 |
| --- | --- |
| [架构与检索原理](docs/architecture.md) | 数据模型、MVCC 存储、`CompactSq8`、混合索引、蒸馏与并发边界 |
| [部署与四角色路由](docs/deployment-and-routing.md) | Metal / CUDA / ONNX 构建、Ollama / vLLM / 云端路由与 Python 回调 |
| [基准与复现指南](docs/benchmarks.md) | LongMemEval-S / V2、LoCoMo、`CompactSq8` 500 题对照与微基准复现 |

---

## 测试与协议

```sh
cargo test --locked                        # 存储与混合检索内核测试
cargo test --locked --features mcp         # memoryh-mcp 协议与 stdio 测试
cargo test --locked --all-features         # 含路由、蒸馏、MCP 与回环 Mock 全量测试
python3 -m unittest discover -s tests
```

基于 [MIT License](LICENSE) 开源，欢迎 Issue 与 PR。
