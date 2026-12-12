# 推理后端部署、四角色路由与性能调优

本文档介绍 `MemoryEngine` 的本地 GPU/CPU 运行时构建、四角色混合路由配置、宿主语言自定义回调以及检索调优参数。返回[中文主页](../README.zh-CN.md)。

---

## 目录

- [1. 本地轻量模型与原生加速构建](#1-本地轻量模型与原生加速构建)
- [2. 四角色路由与环境变量矩阵](#2-四角色路由与环境变量矩阵)
- [3. 常见生产部署拓扑](#3-常见生产部署拓扑)
- [4. 编程式路由与宿主自定义回调](#4-编程式路由与宿主自定义回调)
- [5. 检索预算调优与跨精度迁移](#5-检索预算调优与跨精度迁移)

---

## 1. 本地轻量模型与原生加速构建

`MemoryEngine` 默认本机模型栈包含三套固定校验和的轻量权重，总计仅 **2.42 GiB**：

- **规划 / 追索 / 清点 / 蒸馏**：`Qwen3.5-2B`（`Q4_K_M` GGUF，1.20 GiB）
- **稠密编码**：`Qwen3-Embedding-0.6B`（`Q8_0` GGUF 610 MiB 或 CPU INT8 ONNX）
- **交叉重排**：`Yuanbao-Reranker-0.6B`（`Q8_0` GGUF 610 MiB 或 FP16/ONNX）

### 路线 A：进程内 `ggml-metal`（macOS Apple Silicon）或 `ggml-cuda`（Linux）原生加速（推荐）

```sh
# 1. 如需大库分区检索，编译可选的 Google ScaNN 原生动态库（默认输出至 target/scann-eval/deps/build/）
bash scripts/build-scann.sh

# 2. 转换并构建 GGML Q8_0 编码器、Yuanbao 重排器与进程内动态库 libmemoryh-ggml-ffi
uv run --script scripts/prepare-ggml.py
export MEMORYH_ENCODER_GGML_DIR="$PWD/target/qwen-ggml-q8"
export MEMORYH_RERANKER_GGML_DIR="$PWD/target/qwen-ggml-q8"

# 3. 准备生成模型权重（若尚未下载）并启动本机四并发槽位 llama-server（默认监听 127.0.0.1:8080）
target/scann-eval/deps/llama/llama-server \
  -m target/memoryh-models/splitter/Qwen3.5-2B-Q4_K_M.gguf \
  -a memoryh-qwen3.5-2b --host 127.0.0.1 --port 8080 \
  -ngl 99 -fa on -t 2 -tb 2 -np 4 -c 16384 --reasoning off --cache-prompt --cache-ram 512
```

### 路线 B：macOS Apple Silicon 一键准备与回归验证（CPU ONNX + ScaNN + `llama-server`）

```sh
# 自动准备模型快照、编译 ScaNN 与 CPU ONNX Runtime，并运行 21 题中文多分支与更正回归验证
python3 benchmarks/suites/scann/benchmark-scann.py
```

### Linux 环境补充说明

- 运行 `bash scripts/build-scann.sh` 与 `bash scripts/fetch-models.sh` 可自动拉取模型并编译 ScaNN 动态库。
- 如使用 NVIDIA GPU，安装 CUDA Toolkit 后执行 `uv run --script scripts/prepare-ggml.py` 即可生成 `ggml-cuda` 版 `libmemoryh-ggml-ffi.so`。
- 如使用 CPU ONNX 或自建 `llama-server`，请通过环境变量 `ONNX_RUNTIME_LIB` 与 `MEMORYH_LLAMA_SERVER` 指定对应路径（或直接通过下方路由环境变量接入 vLLM / SGLang / Ollama / 云端 API）。

---

## 2. 四角色路由与环境变量矩阵

`EngineModels::load` 支持通过环境变量独立覆盖**编码器**、**重排器**以及四个**结构化生成角色**：

| 角色 / 组件 | 环境变量前缀 | 核心职责 |
| --- | --- | --- |
| `Plan` | `MEMORYH_PLAN_*` | 解析用户问题与提问日期，输出子问拆分、检索关键词与清点过滤条件 |
| `FollowUp` | `MEMORYH_FOLLOWUP_*` | 基于当前已读证据判断是否缺失桥接事实并生成下一跳追问 |
| `Inventory` | `MEMORYH_INVENTORY_*` | 对清点题未命中快照的新增候选原句执行在线实体抽取与归并 |
| `Distill` | `MEMORYH_DISTILL_*` | 后台对新增会话窗口抽取 L1 结构化摘要与清点原子项 |
| 推理组合覆盖 | `MEMORYH_REASONER_*` | 同时覆盖前台高推理要求角色（`Plan` + `FollowUp`） |
| 全局默认生成 | `MEMORYH_LLM_*` | 作为全部四个生成角色的默认后端 |
| 独立编码 / 重排 | `MEMORYH_EMBED_*` / `MEMORYH_RERANK_*` | 对接远程 `/v1/embeddings` 与 `vllm_completions` / `sglang` / `rerank_score` 服务 |

每个生成角色前缀支持以下后缀：`*_BASE_URL`、`*_MODEL`、`*_API_KEY`、`*_DIALECT`（`cloud_openai_compat` / `local_compat`）、`*_RESOURCE`（`local_gpu` / `remote_api`）。

---

## 3. 常见生产部署拓扑

### 拓扑 1：端云混合路由（本机轻量模型负责高频蒸馏/清点，云端大模型负责复杂拆问与多跳）

```sh
export MEMORYH_REASONER_BASE_URL=https://api.openai.com/v1
export MEMORYH_REASONER_MODEL=gpt-4.1-mini
export MEMORYH_REASONER_API_KEY="$OPENAI_API_KEY"
```

### 拓扑 2：本机 Ollama / vLLM / SGLang 统一接管四个生成角色

```sh
export MEMORYH_LLM_BASE_URL=http://127.0.0.1:11434/v1
export MEMORYH_LLM_MODEL=qwen3:14b
export MEMORYH_LLM_DIALECT=local_compat
```

### 拓扑 3：无本地权重的纯远程推理池

存储节点本地无需 GPU 与模型权重，仅需保留两个 `tokenizer.json`（可通过 `bash scripts/fetch-models.sh` 在已设置 `MEMORYH_EMBED_BASE_URL` 与 `MEMORYH_RERANK_BASE_URL` 时仅拉取分词器）及 ScaNN 动态库：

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

---

## 4. 编程式路由与宿主自定义回调

### 4.1 Rust `ModelRouter` 编程式配置

```rust
use memoryh::engine::llm::{Dialect, HttpAdapter, LlmRole, ModelRouter, ProviderConfig};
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

### 4.2 Python `callbacks` 注入宿主自定义推理函数

`memoryh_store.MemoryEngine` 支持按 `"embedding"`、`"rerank"`、`"default"`、`"plan"`、`"followup"`、`"inventory"`、`"distill"` 键传入 `(resource_kind, callable)`，其中 `resource_kind` 为 `"remote_api"` 或 `"local_gpu"`：

```python
import json
from memoryh_store import MemoryEngine

def host_generate(req: dict) -> dict:
    # req 字段: role, instruction, input, schema (JSON Schema), grammar (GBNF), max_tokens, timeout_s
    raw_json = call_your_llm_api(
        system=req["instruction"],
        user=req["input"],
        json_schema=req["schema"],
        max_tokens=req["max_tokens"],
    )
    return json.loads(raw_json)

engine = MemoryEngine(
    "memoryh-data",
    "target/memoryh-models/qwen",
    "target/memoryh-models/yuanbao",
    "target/ort-cpu/build/Release/libonnxruntime.1.32.0.dylib",
    callbacks={
        "plan": ("remote_api", host_generate),
        "followup": ("remote_api", host_generate),
    },
)
```

---

### 4.3 结构化导入与范围检索

已打开的 Python `MemoryEngine` 支持批量导入、历史读取和范围查询。每条五元组依次为版本 ID、逻辑 key、来源、正文和被替换的版本 ID。

```python
revision = engine.ingest(
    [("team-a:r1", "team-a:release", "", "切换窗口是周五晚上。", None)],
    metadata=[{"namespace": "team-a", "tags": ["release"],
               "session_id": "handover", "turn_index": 1,
               "timestamp_ms": 1796032800000, "role": "user"}],
)
hits = engine.search("切换窗口是什么时候？", 3, namespace="team-a", tags=["release"])
record = engine.get_at("team-a:release", revision)
history = engine.history("team-a:release")
```

构造函数接受 `cache_bytes` 与 `segment_bytes`。自定义 embedding 回调用 `embedding_space` 和 `embedding_dimension` 声明空间及维度。重排回调可指定 `rerank_family="probability"` 或 `"log_odds"`，通过 `rerank_concurrency` 声明可同时处理的请求数。Rust 适配器可用 `ScoreCalibration::Linear` 配置原始分数的中心与尺度。查询参数 `as_of_ms` 可以区分同一天的不同时刻。

### 4.4 Python 向量存储和压缩

`MemoryEngine` 与基础 `Store` 的构造函数都接受关键字参数 `vector_storage="fp32"`（默认）或 `vector_storage="compact_sq8"`。这个选项只决定新写入的向量格式，重开时可以读取两种格式混合的库。已有库可按需要选择一种维护操作。

- `engine.compact_sealed_vectors(keep_recent_fp32=1)` 保留活跃段和最新一个封段。默认值 `0` 表示只保留活跃段。
- `engine.compact_vectors()` 先轮换非空活跃段，再转换所有封段内的 FP32 向量。

两个方法都会释放 Python GIL，返回含 `compacted_segments`、`compacted_vectors`、`bytes_before`、`bytes_after` 的字典。字节统计涵盖被替换的完整段。压缩不调用编码器，已是 SQ8 的向量不会再次量化。操作期间写入会等待，请为待替换段预留临时空间。

## 5. 检索预算调优与跨精度迁移

### 检索与并发调优环境变量

| 环境变量 | 默认值 | 作用说明 |
| --- | --- | --- |
| `MEMORYH_VECTOR_STORAGE` | `fp32` | 设为 `compact_sq8` 直接以紧凑 SQ8 格式落盘向量（减少约 74.6% 纯向量磁盘体积） |
| `MEMORYH_COMPACT_RECOMPUTE_BUDGET` / `_SIGMA` | `16` / `2.0` | `CompactSq8` 选择性按需复算的单次查询最大复算条数（`0` 关闭复算）与统计误差带倍数（`inf` 启用最坏上界） |
| `MEMORYH_EMBED_DIMENSION` / `MEMORYH_EMBED_SPACE` | Qwen 的默认空间 | 自定义 HTTP 编码器的输出维度与持久化空间标识 |
| `MEMORYH_SCANN_LIB` | `target/scann-eval/deps/build/libscann_core.*` | 显式指定原生 ScaNN 桥接动态库路径 |
| `MEMORYH_MAIN_CANDIDATES` | 本地 `24→64` / 远程 `64` | 整题送入 Yuanbao 重排的候选上限（显式设置时采用固定预算） |
| `MEMORYH_ASPECT_CANDIDATES` | `16`（MiniLM 为 `40`） | 每个子问从向量与关键词榜交替保留的最大重排候选数 |
| `MEMORYH_MAX_HOPS` | `2` | 串行多跳最大轮数（含首跳，可设为 `3`） |
| `MEMORYH_DELIVERY_TOKENS` | `4096` | `DeliveryBlock` 阅读器交付块总 token 预算（含日期与分隔标记） |
| `MEMORYH_DERIVED_VIEWS` | `1` | 设为 `0` 关闭后台 `.memoryh-views-v2/` 蒸馏旁库。Rust 可用 `EngineModels::with_derived_views(bool)` 为单个实例覆盖环境变量 |
| `MEMORYH_INVENTORY_WINDOW` / `_BUDGET_SECS` | `40` / `30` | 清点题检查候选窗口大小及单题在线补抽总秒数上限 |
| `MEMORYH_ENCODER_INSTANCES` / `MEMORYH_RERANKER_INSTANCES` | `2` / `2` | 本机并发编码 / 重排模型槽位上限 |
| `MEMORYH_DISTILL_CONCURRENCY` / `MEMORYH_INVENTORY_CONCURRENCY` | `2` / 本地 `2`（远程 `8`） | 远程蒸馏与清点角色并发请求配额（范围 `1–64`） |

### 跨后端 / 跨精度无损重编码迁移

当在 CPU INT8、Metal FP16 或 GGML `Q8_0` 等不同向量空间之间切换时，可在关闭源库后按原始事务顺序无损重编码至新目录：

```sh
cargo run --locked --release --features engine --example reindex -- \
  "$SOURCE_STORE" "$OUTPUT_PARENT" target/memoryh-models/qwen \
  target/memoryh-models/yuanbao "$ONNX_RUNTIME_LIB"
```
