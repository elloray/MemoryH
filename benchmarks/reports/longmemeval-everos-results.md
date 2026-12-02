# MemoryH · LongMemEval-S（EverOS 协议）评测报告

- **评测日期**：2026 年 11 月 30 日（`15:49` – `23:12` UTC+8，总墙钟约 7.37 小时）
- **代码版本**：[`7aa26ae`](https://github.com/elloray/MemoryH/commit/7aa26ae6cfc62b259375de5423a560ec8206692c)
- **数据集**：原版 `xiaowu0162/longmemeval`（`longmemeval_s`，固定修订 `2ec2a557f339b6c0369619b1ed5793734cc87533`，共 500 份隔离会话历史、246,918 轮发言，含 30 道 `_abs` 拒答题）
- **评测基准与提示词**：固定对齐 [EverOS `d2b74780`](https://github.com/EverMind-AI/EverOS/blob/d2b74780a443c6d7304ca9aa1bfdf36fdc6d7c9b/benchmarks/configs/longmemeval.toml) 的 `precise` 作答提示词、上游 `_extract_final_answer` 提取器及 `hybrid` 裁判规则

---

## 核心成绩总览

MemoryH 在全部 **500 道题**上端到端答对 **468/500（93.6%）**，六大题型宏平均准确率（Task-averaged Accuracy）为 **95.9%**，平均作答输入仅 **4,958 tokens**。相对 EverOS 官宣的 94.0%（Gemini 3.6 Flash 作答），差值为 **-0.4 个百分点**；相对此前仓库内 BGE + FTS5 基线（84.2%，平均 14,745 输入 tokens），端到端准确率提升 **+9.4 个百分点**，同时作答上下文开销缩减约 **66.4%**。

| 系统 | 检索与交付单元 | 作答模型 | 裁判模型 | 平均输入 Tokens | Overall Accuracy | Task-Averaged |
| --- | --- | --- | --- | ---: | ---: | ---: |
| **MemoryH（Qwen + Yuanbao）** | 本机双路召回 + Yuanbao 重排，逐字交付块（4K 预算） | GPT-5.6 Terra（`xhigh`） | `gpt-4o-mini-2024-07-18` | **4,958** | **468/500（93.6%）** | **95.9%** |
| [EverOS 官宣](https://github.com/EverMind-AI/EverOS/blob/d2b74780a443c6d7304ca9aa1bfdf36fdc6d7c9b/benchmarks/README.md) | 多轮检索，最多 20 个归纳 episode | Gemini 3.6 Flash（temp 0） | `gpt-4o-mini`（temp 0） | — | 94.0% | — |
| [MemoryH 早期 BGE + FTS5](longmemeval-results.md) | FTS5 + BGE 扁平向量 RRF，Top 5 完整会话 | `gpt-4o-2024-08-06` | `gpt-4o-2024-08-06` | 14,745 | 421/500（84.2%） | 85.7% |
| [官方 BM25 基线](longmemeval-results.md) | 会话级 BM25，Top 5 完整会话 | `gpt-4o-2024-08-06` | `gpt-4o-2024-08-06` | 14,312 | 366/500（73.2%） | 75.1% |

> 注：与 EverOS 官宣分数的对比属于同一公开评测协议下的跨作答模型端到端比较（MemoryH 使用 GPT-5.6 Terra API 默认温度 `1`，EverOS 使用 Gemini 3.6 Flash 温度 `0`，两侧生成上限均为 `32,768` tokens）。

---

## 分题型准确率与召回统计

| 题型（Category） | 正确 / 总题数 | 准确率 |
| --- | ---: | ---: |
| `single-session-user`（单会话用户信息） | 70 / 70 | **100.0%** |
| `single-session-assistant`（单会话助手信息） | 56 / 56 | **100.0%** |
| `single-session-preference`（单会话用户偏好） | 30 / 30 | **100.0%** |
| `knowledge-update`（知识更新与记忆更正） | 77 / 78 | **98.7%** |
| `temporal-reasoning`（跨期与时间推理） | 122 / 133 | **91.7%** |
| `multi-session`（多会话综合与清点） | 113 / 133 | **85.0%** |
| **合计（Overall）** | **468 / 500** | **93.6%** |

补充质量与鲁棒性指标：

- **拒答题（Abstention，`_abs` 子集）**：**27 / 30（90.0%）** 正确拒答。
- **Top 20 标注会话全覆盖率（Recall-All@20，按会话 ID 核对）**：在 470 道可作答且带有金标证据会话的题目中，Top 20 原始发言找齐全部标注会话 **454 / 470（96.6%）**；打包后的 `DeliveryBlock`（4,096 token 预算内含邻轮展开）覆盖全部标注会话 **453 / 470（96.4%）**。
- **检索超时/失败率**：**0 / 500**（固定预算内全部完成输出）。
- **清点回退保护**：100 道清点意图题中，在线抽取共跳过 19 个截断分块，11 题安全退回 Yuanbao 重排顺序后正常作答与判分。

---

## 本机建库与多阶段检索延迟分布

500 份历史每份独立建空库（每题含 396–616 轮对话，中位数 492 轮 / 50 个会话），在单台 **16 GB Apple M4** 上由单个常驻原生进程串行完成建库与检索（进程冷启动加载模型至 ready 仅 **2.05 s**）：

| 阶段 / 指标 | P50（中位数） | 均值（Mean） | P95 | 最小值 – 最大值 | 说明 |
| --- | ---: | ---: | ---: | ---: | --- |
| **单题全量建库（`index_s`）** | **40.61 s** | 40.75 s | 44.34 s | 32.79 – 47.62 s | 含分词、实体继承、Qwen 0.6B Metal 编码与 WAL 提交 |
| **单题端到端检索（`search_s`）** | **11.52 s** | 12.29 s | 20.69 s | 5.31 – 42.52 s | 含拆问、双路召回、重排、条件多跳、清点与证据打包 |
| ├ 拆问与规划（`split_ms`） | 3,762.5 ms | 3,906.5 ms | 5,376.3 ms | — | 本机 `Qwen3.5-2B`（与整题编码并行） |
| ├ 查询向量编码（`encode_ms`） | 44.6 ms | 50.0 ms | 100.2 ms | — | 本机 `Qwen3-Embedding-0.6B` Q8_0 Metal |
| ├ 双路召回与组卡（`recall_ms`） | 2.1 ms | 2.4 ms | 3.0 ms | — | BM25 + SQ8/FP32 精确向量（其中 `vector_ms` P50 1.8 ms） |
| ├ Yuanbao 打分（`yuanbao_ms`） | 5,808.0 ms | 6,175.1 ms | 12,144.1 ms | — | 每题打分对数中位数 64 对（均值 52.4，范围 24–114） |
| ├ 条件二跳追索（`follow_up_ms`） | 0.0 ms | 610.0 ms | 2,293.1 ms | — | 96 / 500 题触发条件追索，其余 404 题一跳完成 |
| ├ 清点核验（`inventory_ms`） | 0.0 ms | 1,557.2 ms | 11,176.5 ms | — | 规划意图分布：Lookup 277、Recommendation 123、Inventory 100 |
| └ 交付块打包（`delivery_ms`） | 21.4 ms | 22.3 ms | 31.5 ms | — | 每题生成 2–18 个逐字上下文块（中位数 8 块） |

作答端开销统计（`gpt-5.6-terra`）：
- **输入 Prompt Tokens**：均值 **4,958**，中位数 **4,972**，P95 **5,062**。
- **输出 Completion Tokens（含 `xhigh` 推理）**：均值 **2,010**，中位数 **1,198**，P95 **5,946**。

---

## 评测运行环境明细

### 1. 硬件与操作系统

| 项目 | 配置详情 |
| --- | --- |
| **处理器 / GPU** | Apple M4（10 核 CPU：4 性能核 + 6 能效核；Apple M4 集成 Metal GPU） |
| **内存** | 16 GB 统一内存（Unified Memory） |
| **操作系统** | macOS 27.0.1（Build `26A434`，Kernel `Darwin 27.0.0 arm64`） |
| **存储卷** | 外置 APFS SSD，临时分库于每题完成后自动回收 |

### 2. 编译工具链与原生运行库

| 组件 | 版本 / 构建信息 |
| --- | --- |
| **Rust 工具链** | `rustc 1.93.1 (01f6ddf75)` / `cargo 1.93.1`（`--release --locked`，Edition 2024） |
| **C/C++ 编译器** | `AppleClang 21.0.0.21000101`（`arm64-apple-darwin`） |
| **本地推理引擎** | `llama.cpp` / `ggml-metal` 固定构建 `b12779`（commit `28148b5f0`，开启 Flash Attention `-fa on`、`-ngl 99`） |
| **向量索引桥接** | Google Research ScaNN 原生 C++ 动态库（`libscann_core.dylib`，精确扫描阈值 `19,999`） |
| **评测驱动环境** | `Python 3.14.3` |

### 3. 模型权重与检索超参

三套检索侧模型全部运行在同一台 16 GB Apple M4 本机上，磁盘权重合计约 **2.42 GiB**：

| 角色 | 模型与精度 | 体积 | 运行参数 |
| --- | --- | ---: | --- |
| **规划 / 追索 / 清点** | `Qwen3.5-2B`（`Q4_K_M` GGUF） | 1.20 GiB | `llama-server` 4 并发槽位，`-c 8192`，`--reasoning off`，开启 `--cache-prompt` |
| **稠密向量编码** | `Qwen3-Embedding-0.6B`（`Q8_0` GGUF） | 610 MiB | 1,024 维 L2 归一化 LAST pooling，`ggml-metal` 双实例（`MEMORYH_ENCODER_INSTANCES=2`） |
| **交叉编码器重排** | `Yuanbao-Reranker-0.6B`（`Q8_0` GGUF） | 610 MiB | `yes − no` 对数几率分，前缀 KV 复用，`MEMORYH_YUANBAO_BATCH_SIZE=16` |
| **云端作答（Reader）** | `gpt-5.6-terra` | API | `reasoning_effort="xhigh"`，`max_completion_tokens=32768`，API 默认温度 `1` |
| **云端判分（Judge）** | `gpt-4o-mini-2024-07-18` | API | `temperature=0`，单次判分，对齐 EverOS `hybrid` 提示词 |

冻结的原生检索参数（记录于 `retrieval-config.json`）：
- `top_k = 20`，`vector_limit = 128`，`keyword_limit = 32`，`exact_threshold = 19999`，`insert_batch = 1024`
- `MEMORYH_ASPECT_CANDIDATES = 16`，`MEMORYH_INVENTORY_WINDOW = 40`，`MEMORYH_INVENTORY_BUDGET_SECS = 30`
- 证据交付模式：`OriginalsOnly`（`MEMORYH_DELIVERY_TOKENS = 4096`，检索侧仅见发言正文、会话日期与问题，题型与标准答案仅用于判分统计）

---

## 原始评测数据归档（已脱敏）

本轮 500 道题的完整原始检查点已脱敏打包在仓库根目录 **[`longmemeval-everos-raw.tar.gz`](../artifacts/longmemeval-everos-raw.tar.gz)**（3.87 MiB，SHA-256：`bbcb190148be3296644cb4d78b4bf8df93d0d6df197e54e34d229bd2d7790a7e`）：

- `retrieval/000.json` – `499.json`：逐题 Top 20 命中记录、`DeliveryBlock` 逐字上下文块、建库/检索墙钟耗时与完整 `SearchProfile` 分阶段指标
- `answers/000.json` – `499.json`：逐题最终回答、证据与提示词 SHA-256、以及 API 返回的精确 token 用量
- `judgments/000.json` – `499.json`：逐题题型、`CORRECT`/`WRONG` 裁判结论与 token 用量
- `score.json`、`retrieval-config.json`、`qa-config.json`、`parallel-start.json`、`report.md`：汇总分数与冻结运行配置（本机挂载路径已替换为 `<REPO_ROOT>`，归档头已抹除系统 UID/用户名与扩展属性）

解压并离线复算成绩报告：

```sh
mkdir -p target/lme-s-everos-audit
tar -xzf longmemeval-everos-raw.tar.gz --strip-components=1 -C target/lme-s-everos-audit
touch target/lme-s-everos-audit/qa.lock
MEMORYH_EVEROS_OUT="$PWD/target/lme-s-everos-audit" python3 scripts/longmemeval-everos-report.py
```

---

## 复现命令

```sh
# 1. 准备 Q8_0 GGML Metal 编码器与 Yuanbao 重排器（及本机 Qwen3.5-2B GGUF）
uv run --script scripts/prepare-qwen-ggml.py
export MEMORYH_EVEROS_OUT="$PWD/target/lme-s-everos-resident"

# 2. 校验数据集/上游评测脚本 SHA-256 并冻结本机原生检索二进制
python3 scripts/longmemeval-everos-retrieve.py --prepare-only

# 3. 启动常驻检索 + 云端作答与判分监督进程（需配置 ~/.config/memoryh/longmemeval-api-key）
python3 scripts/longmemeval-everos-supervise.py

# 4. （可选）启动实时进度看板：http://127.0.0.1:8766/everos
python3 scripts/longmemeval-progress.py --out target/lme-qwen-main --port 8766
```
