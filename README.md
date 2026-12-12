<div align="center">

# MemoryH

**SQLite for AI Agent Memory — embedded, MVCC-versioned, and auditable.**

Rust Crate (`memoryh`) · Python Bindings (`memoryh_store`) · Built-in MCP Server (`memoryh-mcp`)

**English** · [简体中文](README.zh-CN.md)

[![License: MIT](https://img.shields.io/badge/License-MIT-2563eb.svg)](LICENSE)
[![Rust](https://img.shields.io/badge/Rust-1.89%2B-ea580c.svg)](Cargo.toml)
[![Python](https://img.shields.io/badge/Python-3.12%2B-3776ab.svg)](pyproject.toml)
[![MCP](https://img.shields.io/badge/MCP-stdio-7c3aed.svg)](#mcp-server)
[![LongMemEval-S](https://img.shields.io/badge/LongMemEval--S-94.6%25-16a34a.svg)](docs/benchmarks.md)

[Why MemoryH](#why-memoryh) · [Benchmarks](#benchmarks) · [Quick Start](#quick-start) · [Architecture & Docs](#architecture--docs)

</div>

---

## Why MemoryH

Giving AI agents reliable long-term memory usually means operating **Postgres + a vector DB + a graph store** — or leaking stale facts whenever a user updates their mind. **MemoryH** packs versioned storage, hybrid retrieval, temporal reasoning, and an MCP server into a **single-directory embedded Rust engine**:

- **Embedded storage** keeps the `.mhl` write-ahead log and `MHIDX007` memory-mapped indexes in one directory. The store runs inside your process without a separate database service.
- **MVCC corrections** apply `Put`, `Replace` and `Retract` atomically. Active search excludes superseded versions. You can audit them by revision or immutable ID and filter live records by namespace and tags.
- **473/500 correct on LongMemEval-S (94.6%).** MemoryH retrieves verbatim evidence locally. The GPT-5.6 Terra reader received 4,908 input tokens per question on average.
- **Small footprint, fast kernels**: `CompactSq8` cuts pure vector disk usage by **74.6%** with zero Recall@20 loss; **0.33 µs** hot reads (**9.5×** faster than SQLite); **0.28 s / 135 MiB** cold open on 1M rows; **28.6 ms** exact SQ8 scan across 1M × 1024-dim vectors.
- **Adopt incrementally**: Start zero-model in milliseconds (storage + entity-inherited BM25 + MCP), or enable the full semantic, reranking, temporal, and multi-hop engine on local Metal / CUDA / ONNX or any OpenAI-compatible API.

| Dimension | Plain Vector DB / Naive RAG | Heavy Cloud Memory Stacks | **MemoryH** |
| --- | --- | --- | --- |
| **Deployment** | Separate vector server | Postgres + vector + graph clusters | **Single embedded directory** + built-in `memoryh-mcp` |
| **Updates & Scope** | Append duplicates or overwrite | Online LLM rewrites lose verbatim text | **Native MVCC** + `namespace / tags` filters |
| **Recall** | Pure vectors miss names/IDs/pronouns | Summaries drop fine detail | **Entity-inherited BM25 + SQ8/ScaNN + evidence-window rerank** |
| **Context Cost** | `14K–50K+` tokens of full sessions | Lossy summaries | **4K-budget verbatim `DeliveryBlock`s** with turn provenance |

---

## Benchmarks

This run used an **Apple M5 Max with 128 GiB of unified memory** for local retrieval and the OpenAI API for answering and grading. All 500 questions followed the [EverOS evaluation protocol](https://github.com/EverMind-AI/EverOS/blob/d2b74780a443c6d7304ca9aa1bfdf36fdc6d7c9b/benchmarks/configs/longmemeval.toml).

| System | Retrieval & Delivery Unit | Reader Model | Avg Input Tokens | Overall | Task-Avg |
| --- | --- | --- | ---: | ---: | ---: |
| **MemoryH (`42b0723`)** | Hybrid recall + rerank + verbatim `DeliveryBlock` | GPT-5.6 Terra (`xhigh`) | **4,908** | **473/500 (94.6%)** | **96.0%** |
| [EverOS Baseline](https://github.com/EverMind-AI/EverOS/blob/d2b74780a443c6d7304ca9aa1bfdf36fdc6d7c9b/benchmarks/README.md) | Multi-round recall, up to 20 episodes | Gemini 3.6 Flash | — | 94.0% | — |
| [Official BM25](benchmarks/reports/longmemeval-results.md) | Session BM25, top 5 full sessions | `gpt-4o-2024-08-06` | 14,312 | 366/500 (73.2%) | 75.1% |

- **Accuracy by category** was 69/70 (98.6%) for single-session user, 30/30 (100%) for preference, 54/56 (96.4%) for assistant, 76/78 (97.4%) for knowledge update, 125/133 (94.0%) for temporal reasoning, and 119/133 (89.5%) for multi-session.
- **Compact vectors on M4 (`CompactSq8`)**: **-59.4%** total store size across all 500 LongMemEval-S histories (1,213 → 493 MiB), **-74.6%** pure vector bytes, **0-loss** All-Gold Recall@20 tie vs FP32 (**451/470 = 95.96%**), **93.8%** byte-identical reader prompts.
- **Core engine speed on M4**: **0.33 µs** P50 hot read · **1,410 req/s** 8-writer group commit (zero loss on `SIGKILL`) · **0.28–0.75 s / 135 MiB** cold open on 1M rows · **28.61 ms** 1M × 1024-dim SQ8 scan (ARM NEON / x86 AVX2 & VNNI) · **105 ms** parallel single-fact probe.

Full numbers and reproduction commands: [docs/benchmarks.md](docs/benchmarks.md) *(zh-CN)*.

---

## Quick Start

Requirements: Rust **1.89+** (Edition 2024); Python **3.12+** and [uv](https://docs.astral.sh/uv/) for Python bindings or the `engine` feature.

### MCP Server

MemoryH ships with a single-binary stdio MCP server (`memoryh-mcp`) that starts instantly with zero models and plugs straight into Claude Code, Cursor, Claude Desktop, Windsurf, or any MCP client:

```sh
# 1. Build (zero-model Store mode; use `--features mcp,engine` for full semantic + DeliveryBlock mode)
cargo build --release --locked --features mcp --bin memoryh-mcp

# 2. Register with Claude Code
claude mcp add memoryh -- \
  /path/to/MemoryH/target/release/memoryh-mcp \
  --dir "$HOME/.memoryh/mcp-data" --compact-vectors
```

**Cursor / Claude Desktop / generic `mcpServers` JSON**:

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
<summary>Expand: Full MemoryEngine MCP config & CLI flags</summary>

After building with `cargo build --release --locked --features mcp,engine --bin memoryh-mcp`, pass your model paths to unlock dense recall, cross-encoder reranking, As-Of date filtering, and 4K verbatim `DeliveryBlock`s:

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

Use `--dir` (`MEMORYH_DIR`) to select the directory, `--compact-vectors` (`MEMORYH_VECTOR_STORAGE=compact_sq8`) for compact writes and `--namespace` (`MEMORYH_NAMESPACE`) to set the default namespace. Set segment and cache sizes with `--segment-mb` and `--cache-mb`. Each process needs its own directory because the file lock is exclusive.

</details>

| Tool | Purpose | Key Parameters |
| --- | --- | --- |
| `memory_put` | Write a new memory (fails on active key conflict) | `key`, `body`, optional `id`, `source`, `namespace`, `tags`, `session_id`, `turn_index`, `role`, `timestamp_ms`, `entities` |
| `memory_replace` | Atomically supersede a key via MVCC `expected_id` | `key`, `expected_id`, `body` + optional metadata |
| `memory_retract` | Hide a key from search while preserving audit history | `key`, `expected_id` |
| `memory_search` | BM25 (Store) or hybrid recall + evidence blocks (Engine) | `query`, optional `top_k`, `namespace`, `tags`. Engine also supports `question_date`, `as_of_ms`, `hybrid` |
| `memory_get` | Read latest version, historical `revision`, or immutable `id` | `key` (+ optional `revision`) or `id` |
| `memory_audit` | Inspect MVCC timeline for a `key`, or store status | optional `key`, `include_records` |
| `memory_compact` | Strip cold FP32 vectors to `CompactSq8` / archive retired segments | optional `keep_recent_fp32`, `rotate_active`, `archive_keep_recent` |

`tools/list` describes the running backend. Store treats `null` for `question_date`, `as_of_ms` and `hybrid` as omitted. Supplying a value for any of these Engine-only options, including `hybrid=false`, returns `isError: true` in Store mode. `--namespace` supplies an overridable default for writing and searching. Reads by key or ID, audits and maintenance cover the entire directory. Use separate directories or enforce access in the host for tenant isolation.

### Zero-Model Rust Core (`Store`)

```toml
[dependencies]
memoryh = { git = "https://github.com/elloray/MemoryH.git" }
# Full engine: features = ["engine"]
```

```rust
use memoryh::{Memory, Mutation, Options, Query, SearchMethod, SearchOptions, Store};

fn main() -> memoryh::Result<()> {
    let mut store = Store::open("memoryh-data", Options::default())?;

    // Write and atomically replace: v1 hides from active search but stays auditable
    store.apply(&[Mutation::Put(Memory {
        id: "coffee-v1".into(),
        key: "prefs.coffee".into(),
        source: "2026-06-01".into(),
        body: "Iced Americano, no milk".into(),
        ..Memory::default()
    })])?;
    store.apply(&[Mutation::Replace {
        expected_id: "coffee-v1".into(),
        memory: Memory {
            id: "coffee-v2".into(),
            key: "prefs.coffee".into(),
            source: "2026-06-15".into(),
            body: "Switched to hot oat-milk latte, no sugar".into(),
            ..Memory::default()
        },
    }])?;

    let hits = store.retrieve(
        &[Query { text: "oat-milk latte", embedding: None }],
        &SearchOptions::default(),
        SearchMethod::Keywords,
    )?;
    println!("Current: {}", hits[0].memory.body);
    println!("History: {}", store.get_by_id("coffee-v1")?.unwrap().memory.body);
    Ok(())
}
```

### Model-free Python retrieval (`Store`)

Run `uv pip install .` in a virtual environment at the repository root. `Store.retrieve` searches the default namespace. `retrieve_filtered` selects a namespace and requires all listed tags.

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

Supply `(text, vector_or_None)` pairs. Choose `method="keywords"`, `"flat"` (default) or `"tree"`. Each call returns up to `top_k` record dictionaries (default 5), including body, metadata, revision and superseded ID. Use `Store.search` for diagnostics that include the entire flat vector ranking.

Both Python classes accept `vector_storage="compact_sq8"` for new writes. The default is `"fp32"`. To convert existing vectors, call `compact_sealed_vectors(keep_recent_fp32=1)` to retain the active segment and newest sealed segment, or `compact_vectors()` to rotate the active segment and convert all FP32 vectors. Both return counts and byte totals for the changed segments.

### Full Python Engine (`MemoryEngine`)

```sh
git clone https://github.com/elloray/MemoryH.git && cd MemoryH
uv venv --python 3.12 && source .venv/bin/activate
uv pip install "maturin>=1.10,<2"
maturin develop --release --features python,engine,pyo3/extension-module
```

Prepare the 2.42 GiB local model stack and native GPU acceleration (or route roles to Ollama / vLLM / OpenAI via env vars — see [docs/deployment-and-routing.md](docs/deployment-and-routing.md)):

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
        ("s1-t1", "sess-1:1", "2026-06-10 Session 1", "User: Cutting sugar — keeping dinner low-carb with no late snacks.", None),
        ("s1-t2", "sess-1:2", "2026-06-10 Session 1", "Assistant: Got it, noted your low-carb dinner rule.", None),
    ])
    for block in engine.search_blocks("What dinner rule did I set ten days ago?", k=5, question_date="2026-06-20"):
        print(block["anchor_ids"], block["text"])
finally:
    engine.close()
```

> Use `<session_id>:<turn_no>` keys or structured session coordinates for entity inheritance and neighboring turns. Engine applies `question_date` (inclusive day) and `as_of_ms` (inclusive instant) to live originals and summary sources. Date-only sources use midnight UTC. To read a superseded or retracted version, use `get_at` with a revision.

---

## Architecture & Docs

**Upgrading an existing directory** may take longer on first open while MemoryH rebuilds older indexes from the WAL. If you persist `RevisionCursor` as JSON, resume and save it with this version before the first vector compaction. Legacy cursors can require a full replay if the underlying frames have already been rewritten. Schedule compaction during low traffic because it holds the writer lock and can pause record reads during file replacement and index reload.

```mermaid
flowchart LR
    W["Put / Replace / Retract"] --> Core["MVCC Storage Core<br/>.mhl WAL + MHIDX007 mmap"]
    Core --> Recall["Hybrid Recall<br/>Entity BM25 + SQ8 / ScaNN"]
    Core -. "RevisionCursor" .-> Views["Background Derived Views<br/>L1 Summaries + Atoms"]
    Views --> Recall
    Recall --> Rerank["Parallel Probe + Window Rerank + Multi-Hop"]
    Rerank --> Delivery["4K Verbatim Evidence<br/>DeliveryBlock"]
```

| Doc *(zh-CN)* | Covers |
| --- | --- |
| [Architecture & Retrieval](docs/architecture.md) | Data model, MVCC WAL, `CompactSq8`, hybrid indexes, distillation, concurrency |
| [Deployment & Routing](docs/deployment-and-routing.md) | Metal / CUDA / ONNX setup, 4-role local/cloud LLM routing, Python callbacks |
| [Benchmarks & Repro](docs/benchmarks.md) | LongMemEval-S / V2, LoCoMo, 500Q `CompactSq8` comparison, storage microbenchmarks |

---

## Testing & License

```sh
cargo test --locked                        # Core storage & hybrid retrieval tests
cargo test --locked --features mcp         # memoryh-mcp protocol & stdio tests
cargo test --locked --all-features         # Full suite incl. routing, distillation & loopback mocks
python3 -m unittest discover -s tests
```

Licensed under the [MIT License](LICENSE). Issues and PRs are welcome.
