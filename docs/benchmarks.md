# 基准评测详情与完整复现指南

本文档汇总 MemoryH 在权威长记忆评测（LongMemEval-S / V2、LoCoMo）与底层存储/向量内核上的完整实测数据、软硬件配置及一键复现命令。返回主页请参阅 [README.md](../README.md)。

---

## 目录

- [1. LongMemEval-S 端到端评测（94.6%）](#1-longmemeval-s-端到端评测946)
- [2. 存储内核、向量扫描与推理微基准](#2-存储内核向量扫描与推理微基准)
- [3. 评测软硬件环境与分阶段耗时](#3-评测软硬件环境与分阶段耗时)
- [4. 专项基准与历史演进报告索引](#4-专项基准与历史演进报告索引)
- [5. 全套测试与基准复现命令](#5-全套测试与基准复现命令)

---

## 1. LongMemEval-S 端到端评测（94.6%）

2026-12-11 在 Apple M5 Max（128 GiB）上实测提交 `42b0723`。MemoryH 使用 `CompactSq8` 检索，每题最多返回 20 条原始发言。GPT-5.6 Terra（`xhigh`）每题平均读入 4,908 tokens，由 `gpt-4o-mini-2024-07-18` 按 EverOS hybrid 规则判分。全部 500 题均重新作答和判分。

| 单会话用户 | 单会话助手 | 单会话偏好 | 知识更新 | 时间推理 | 多会话综合 | 总分 | 六类宏平均 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 69/70 | 54/56 | 30/30 | 76/78 | 125/133 | 119/133 | **473/500（94.6%）** | **96.0%** |

30 道应拒答题中答对 28 道。在有标注证据的 470 道可作答题中，458 道的 Top 20 结果覆盖了全部标注会话。

本地检索最高测试 12 路并行，因内存压力回调至 8 路。24 份长回答经 OpenAI Batch 使用相同提示词和模型补齐。4 题在跨会话清点阶段用尽时间预算，仍然交付了证据，其中 3 题答对。这 4 题中，答错的第 167 题把一把未注明亲属来源的扶手椅也算入家族传承物品，答 6 件，标答为 5 件。单路复核没有跳过候选块，两次检索都交付了这六件物品的描述。

### 历史评测（Apple M4，`44fa3eb`）

在原版 LongMemEval-S 的 **500 份隔离多会话历史**（共 246,918 轮对话，每题中位数 492 轮 / 50 个会话，含 30 道 `_abs` 拒答题）上，每题从空库独立建库并检索，严格对齐 [EverOS `d2b74780`](https://github.com/EverMind-AI/EverOS/blob/d2b74780a443c6d7304ca9aa1bfdf36fdc6d7c9b/benchmarks/configs/longmemeval.toml) 的 `precise` 作答提示词与 `gpt-4o-mini` 混合判分协议（评测提交 `44fa3eb`）：

| 系统 / 检索路线 | 检索与交付单元 | 作答模型 | 平均输入 Tokens | Overall Accuracy | Task-Averaged |
| --- | --- | --- | ---: | ---: | ---: |
| **MemoryH（Qwen + Yuanbao，`44fa3eb`）** | 本机双路召回 + 证据窗重排 + 逐字证据块 | GPT-5.6 Terra（`xhigh`） | **4,912** | **471 / 500（94.2%）** | **96.0%** |
| [EverOS 官宣基线](https://github.com/EverMind-AI/EverOS/blob/d2b74780a443c6d7304ca9aa1bfdf36fdc6d7c9b/benchmarks/README.md) | 多轮检索，最多 20 个归纳 episode | Gemini 3.6 Flash | — | 94.0% | — |
| [官方 BM25 基线](../benchmarks/reports/longmemeval-results.md) | 会话级 BM25，Top 5 完整会话 | `gpt-4o-2024-08-06` | 14,312 | 366 / 500（73.2%） | 75.1% |

> **评测说明**：与 EverOS 官宣分数的对比属于同一公开评测协议与裁判规则下的端到端系统对比，两侧使用的阅读器作答模型不同（见“作答模型”列）；如需在相同 `gpt-4o` 阅读器下做会话级对照，可使用下方 `longmemeval_session.py` 复现脚本并参考[会话级对照报告](../benchmarks/reports/longmemeval-results.md)。

#### 分题型准确率明细（`44fa3eb`）

| 题型（Category） | 正确 / 总题数 | 准确率 | 核心能力验证 |
| --- | ---: | ---: | --- |
| `single-session-user`（单会话用户信息） | 70 / 70 | **100.0%** | 三个单会话题型合计 **155/156** |
| `single-session-assistant`（单会话助手信息） | 55 / 56 | **98.2%** | 超长助手回复首尾保留编码 + 互补证据窗打分 |
| `single-session-preference`（单会话用户偏好） | 30 / 30 | **100.0%** | 完整保留原始偏好语境 |
| `knowledge-update`（知识更新与更正） | 76 / 78 | **97.4%** | 结合会话日期与邻轮上下文精准锁定最新状态 |
| `temporal-reasoning`（跨期与时间推理） | 124 / 133 | **93.2%** | 重排输入显式注入提问日与候选会话日相差天数 |
| `multi-session`（多会话综合与清点） | 116 / 133 | **87.2%** | 子问保底、条件多跳与原子项清点协同 |
| **全量合计（Overall）** | **471 / 500** | **94.2%** | 拒答题 **26/30（86.7%）**，Top 20 命中全部标注会话 **451/470（96.0%）** |

仓库同时附带前一里程碑版本（`7aa26ae`，`468/500 = 93.6%`）的[完整分阶段报告](../benchmarks/reports/longmemeval-everos-results.md)与 [500 题脱敏逐题原始归档](../benchmarks/artifacts/longmemeval-everos-raw.tar.gz)供逐题核查。

### CompactSq8 紧凑落盘 + 选择性按需复算 500 题对照（`376041d` vs `44fa3eb`）

在同台 16 GB Apple M4 上启用 `MEMORYH_VECTOR_STORAGE=compact_sq8`、`MEMORYH_COMPACT_RECOMPUTE_BUDGET=16`、`MEMORYH_COMPACT_RECOMPUTE_SIGMA=2.0` 对全部 500 份 LongMemEval-S 隔离历史（共 246,918 轮）重新建库并检索，与 FP32 基线 `44fa3eb` 逐题对照如下：

| 维度 | FP32 基线（`44fa3eb`） | CompactSq8 + 按需复算 | 对比结论 |
| --- | ---: | ---: | --- |
| **500 库总磁盘体积** | 1,213.39 MiB | **492.83 MiB** | **-59.38%**（节省 **720.57 MiB**） |
| **单库体积中位数（P50）** | 2,476.4 KiB | **1,007.1 KiB** | **-59.3%** |
| **纯向量持久化体积** | 965.47 MiB | **244.90 MiB** | **-74.63%**（4× 压缩） |
| **全部标注会话 Recall@20（470 题）** | 451 / 470（95.96%） | **451 / 470（95.96%）** | **0 增 0 减（6 类题型逐类完全持平）** |
| **任一标注会话 Recall@20（470 题）** | 468 / 470（99.57%） | **468 / 470（99.57%）** | **完全持平** |
| **阅读 Prompt 逐字节一致率** | — | **469 / 500（93.8%）** | Top-20 ID 集合一致 **487/500（97.4%）**，均值重合 **19.974/20** |
| **单题建库 / 检索耗时（P50）** | 40.23 s / 9.31 s | **38.16 s / 10.18 s** | 一级非对称 SQ8 仅 **~0.4 ms**；按需复算 P50 **16 条 / 792.5 ms** |

---

## 2. 存储内核、向量扫描与推理微基准

| 评测维度 | 测试路径 / 规模 | 实测核心指标 | 对照收益与资源占用 |
| --- | --- | --- | --- |
| **缓存与磁盘读取延迟** | 原文 LRU / 4 KiB 块缓存 / `F_NOCACHE` | 热读 P50 **0.33 µs** · 块缓存首放 P95 **0.62 µs** · 冷读 P50 **8.62 µs** | 热读比 SQLite 快约 **9.5×**；`F_NOCACHE` 绕过页缓存 P95 **9.08 µs**（SQLite `15.54 µs`） |
| **并发持久化吞吐** | 8 写者 `SharedStore` 机会式组提交 | **1,410.0 req/s**（P95 **9.00 ms** · P99 **10.05 ms**） | 相对逐笔互斥同步提速 **5.55×**，`fsync` 从 5,120 合并至 **938**，`SIGKILL` 零丢写 |
| **百万级精确向量扫描** | `1,000,000 × 1,024` 维（SQ8 + NEON + WAL 复算） | 热查中位数 **28.61 ms**（`19,999` 行 NEON 点积 **1.96 ms**） | 对比 FP32（`558.52 ms`）提速 **19.5×**，常驻向量仅 **1.05 GB**（FP32 `4.10 GB`），Top-16 **100% 一致** |
| **封段快照冷启动** | `1M` 行 `MHIDX006` 合并映射恢复（`16 MiB` 段） | **0.28–0.75 s（`135 MiB` 物理内存）** | 相比早期 `.mhi`（`4.27 s / 2.78 GiB`）冷打开提速 **5.7–15×**，物理内存降低 **95%** |
| **CPU / GPU 在线检索延迟** | CPU INT8 重排 / Metal `Q8_0` 快路径与早停 | CPU P50 **57.21 ms** · GPU 单事实快路径 **220 ms** · 早停 **1.98 s** | 快路径拆问 `0 ms`（编码 `29 ms` + 重排 `191 ms`）；清点快照筛选仅 **0.035 ms** |
| **全链路多跳检索延迟** | LongMemEval-S 500 题（~492 轮/题） | P50 **9.31 s** · P95 **16.80 s**（500 题均返回检索结果） | 双路召回 P50 **2.3 ms**，交付块打包 P50 **37.0 ms** |

### 2026-12-04 本机对照

在 Apple M4 上，用相同输入和配置对照 `2517c41` 与本次工作区。以下检索时间包含证据块打包。真实模型使用本机 Qwen3.5-2B 规划、Qwen Q8 编码、Yuanbao Q8 重排，关闭后台蒸馏；每个样本仅计一次检索，样本较小。

| 场景 | 对照 P50 | 修改后 P50 | 结果检查 |
| --- | ---: | ---: | --- |
| 中文 21 题，Top-3 | 1.37 s | 1.40 s | 两版均有 18/21 题包含全部预期 ID，旧版本误召回均为 0 |
| LongMemEval-S 7 题，Top-20 | 10.14 s | 9.72 s | 两版均有 7/7 题命中证据会话，6/7 题包含全部预期会话 |
| 可并行适配器的受控单事实查询，80 条候选，Top-3 | 197 ms | 105 ms | 预热后 10 次，首条命中一致。规划固定等待 100 ms，重排每对等待 5 ms，修改后开放两个并发槽位 |

中文题使用 `benchmarks/fixtures/cases.json`，先测更正前的 4 题，再应用更正并测余下 17 题。LongMemEval-S 使用现有样本库 0、70、132、233、366、444、71，以 `question_date` 作可见性截点。每个库单独打开，打开和模型初始化耗时排除在检索计时外。上表的 500 题历史成绩仍对应原测版本。

同一百万行、1,024 维的合成基准使用 release 构建、16 MiB WAL 段。后台合并完成后，三个新进程打开同一目录分别用了 748、307、282 ms，返回相同的前十个 ID。打开并执行一次关键词检索后，macOS `ri_phys_footprint` 中位数为 **135 MiB**，`ps` RSS 中位数为 **321 MiB**。测试保留系统文件缓存。历史报告中同规模的打开时间为 4.27 s、物理内存为 2.78 GiB。

---

## 3. 评测软硬件环境与分阶段耗时

本节记录 `44fa3eb` 在 16 GB M4 上的历史配置与计时。

### 3.1 评测软硬件与本机模型栈

| 维度 | 配置详情 |
| --- | --- |
| **主机硬件** | Apple Silicon **M4**（10 核 CPU：4 性能核 + 6 能效核；集成 10 核级 Metal GPU；**16 GB 统一内存**） |
| **系统与文件系统** | macOS 27.0.1（Build `26A434`，`Darwin 27.0.0 arm64`），APFS SSD（全量端到端评测运行于外置 APFS 卷，存储微基准运行于内置 APFS 卷） |
| **编译与运行库** | `rustc 1.93.1`（`--release --locked`，Edition 2024）、`AppleClang 21.0.0`、`llama.cpp` / `ggml-metal` 固定构建 `b12779`（`-fa on -ngl 99`）、Google ScaNN 原生 C++ 桥接库、ONNX Runtime CPU `1.32.0`、`Python 3.14.3` |
| **本机模型栈（共 2.42 GiB）** | **规划/追索/清点/蒸馏**：`Qwen3.5-2B`（`Q4_K_M` GGUF，1.20 GiB，4 并发槽位，`--cache-prompt`）<br>**稠密编码**：`Qwen3-Embedding-0.6B`（`Q8_0` GGUF，610 MiB，1,024 维 LAST pooling，`ggml-metal` 双实例）<br>**交叉重排**：`Yuanbao-Reranker-0.6B`（`Q8_0` GGUF，610 MiB，`yes − no` logit 差，前缀 KV 共享，batch 16） |
| **作答与裁判协议** | 作答模型 `gpt-5.6-terra`（`reasoning_effort="xhigh"`，上限 `32,768` tokens）；裁判模型 `gpt-4o-mini-2024-07-18`（温度 `0`，单次 hybrid 判分） |

### 3.2 LongMemEval-S 500 题本机建库与各阶段耗时分布

| 阶段 | P50（中位数） | 均值 | P95 | 说明 |
| --- | ---: | ---: | ---: | --- |
| 常驻原生进程冷启动（单次测量） | — | 1.59 s | — | 加载双路 GGUF 权重、分词器与 ScaNN 动态库至 ready |
| 单题隔离建库（~492 轮） | **40.23 s** | 40.30 s | 43.59 s | 分词、实体继承、Qwen 0.6B Metal 编码与 WAL 提交 |
| 单题端到端检索（`search_s`） | **9.31 s** | 9.70 s | 16.80 s | 每题重排中位数 64 对，均值 73.62 对，范围 24–153 对 |
| ├ 拆问规划 / 查询编码 / 双路召回 | 0.83 s / 46.1 ms / **2.3 ms** | — | 1.23 s / 82.6 ms / 3.1 ms | 拆问与编码并行，向量扫描 P50 为 **1.9 ms** |
| └ Yuanbao 打分 / 交付块打包 | 6.55 s / **37.0 ms** | — | 11.16 s / 47.2 ms | 134 题调用追问模型，其中 50 题实际执行二跳检索 |

---

## 4. 专项基准与历史演进报告索引

- **存储与并发写入**：[并发组提交基准报告](../benchmarks/reports/group-commit-results.md) · [SQLite 读写对照报告](../benchmarks/reports/storage-results.md) · [4 KiB 块缓存报告](../benchmarks/reports/storage-block-results.md)
- **混合检索与重排演进**：[ScaNN 分区索引报告](../benchmarks/reports/scann-results.md) · [Yuanbao 重排对照报告](../benchmarks/reports/yuanbao-results.md) · [早期 Qwen 基线报告](../benchmarks/reports/qwen-results.md) · [中文 21 题逐题报告（Top-3 100% 命中，0 旧版本误召回）](../benchmarks/reports/results.md)
- **LoCoMo 评测**：[LoCoMo 发言级评测报告](../benchmarks/reports/locomo-results.md) · [LoCoMo 二叉树 Beam 对照报告](../benchmarks/reports/locomo-beam-results.md)
- **原生推理与蒸馏加速实测**：`ggml-metal` C ABI 相比早期 TorchScript 冷启动从 `70.60 s` 降至 **3.51–7.63 s**，80 对 Yuanbao 重排从 `10.70 s` 降至 **4.72 s**；409 轮后台打包 L1 蒸馏从 `124.08 s` 降至 **54.41 s**；相机清点题补建原子项快照后筛选从 `6.27 s` 降至 **0.035 ms**（整题端到端 **2.65–2.80 s**）。

---

## 5. 全套测试与基准复现命令

### 5.1 单元测试与集成测试（无需外部模型）

```sh
# 1. 纯存储与混合检索内核测试
cargo test --locked

# 2. 全特性单元与集成测试（含本地回环 HTTP Mock 路由测试）
cargo test --locked --all-features

# 3. Python 侧路由与常驻监督单元测试
python3 -m unittest discover -s tests
```

### 5.2 LongMemEval-S 复现

- **EverOS 协议 500 题端到端评测（94.2% 路线，常驻 Metal 进程 + 逐字交付块）**：
  ```sh
  export MEMORYH_EVEROS_OUT="$PWD/target/lme-s-everos-44fa3eb-repro"
  uv run --script scripts/prepare-ggml.py
  python3 benchmarks/suites/longmemeval/longmemeval-everos-retrieve.py --prepare-only
  python3 benchmarks/suites/longmemeval/longmemeval-everos-supervise.py
  # 实时查看评测进度面板（http://127.0.0.1:8766/everos）
  python3 benchmarks/suites/longmemeval/longmemeval-progress.py --out target/lme-qwen-main --everos-out "$MEMORYH_EVEROS_OUT" --port 8766
  ```

**增量对照**。新运行默认把每题已关闭的原文库保存在 `target/longmemeval-history-snapshots`。首次检索会建库，此后从快照复制到各自的临时目录，校验文件摘要后重新检索。检索结果的 `snapshot_hit` 标记是否命中，`index_s` 包含本次建库或恢复的实际耗时。历史内容、编码权重或精度、分词器、写入格式和导入批次都参与兼容性检查。调整查询、重排或 Metal 微批大小可以共用快照。修改写入语义时同步更新评测脚本的 `history_writer_revision`。用 `MEMORYH_EVEROS_SNAPSHOTS` 指定共享目录，设为空串可测从空库写入的耗时。

对照时将 `MEMORYH_EVEROS_BASELINE` 指向已有的评测输出目录。配置一致且同一题的最终阅读提示完全相同时，复用该题的作答。判分还要求作答文本一致。已有作答但缺少判分时只调用裁判。复用数记录在 `score.json`，复用的文件保留来源及原始 token 用量。运行示例：

```sh
export MEMORYH_EVEROS_BASELINE="$PWD/target/lme-s-everos-20261201-44fa3eb"
export MEMORYH_EVEROS_OUT="$PWD/target/lme-s-everos-comparison"
python3 benchmarks/suites/longmemeval/longmemeval-everos-supervise.py
```

macOS 新构建的 GGML 默认每个窗口容纳 4096 个有效 token，Embedding 微批为 1024，Yuanbao 每批最多 32 行。可用 `MEMORYH_GGML_TOKEN_BUDGET`、`MEMORYH_EMBED_UBATCH` 和 `MEMORYH_YUANBAO_BATCH_SIZE` 在新运行中覆盖这些值。

在 16 GB M4 上，128 条原文共 26,539 token。改用 4096/1024 后，Embedding FFI 调用从 14 次降到 7 次，两组计时的吞吐差异在几个百分点内。LongMemEval-S 第 1、8、11 题的隔离历史首次准备耗时中位数为 38.97 秒，新版热跑为 0.26 秒。第 1 题在 24 对后早停，另外两题扩至 64 对，三题的最终阅读提示均与历史基线一致。另用 12 月 4 日保存的全部检索结果对照 `44fa3eb` 运行，500 份作答与 500 份判分全部复用，API 调用为 0。

- **官方 cleaned 500 题会话级评测（`MemoryEngine` Top 5 完整会话 + GPT-4o Chain-of-Note）**：
  ```sh
  RUN_DIR=target/lme-qwen-main
  uv run --script benchmarks/suites/longmemeval/longmemeval_session.py --data "$LME_DIR/longmemeval_s_cleaned.json" --official-dir "$LME_DIR" --out "$RUN_DIR"
  uv run --script benchmarks/suites/longmemeval/longmemeval_session.py --data "$LME_DIR/longmemeval_s_cleaned.json" --official-dir "$LME_DIR" --out "$RUN_DIR" --follow-qa --budget 45
  ```

### 5.3 LongMemEval-V2 Small 复现

支持 Web（240 题）与 Enterprise（211 题）多模态轨迹状态检索及官方 LAFS Gain 榜单对比：

```sh
for domain in web enterprise; do
  python benchmarks/suites/longmemeval/longmemeval_v2.py run "$domain" || exit 1
done
python benchmarks/suites/longmemeval/longmemeval_v2.py compare
```

### 5.4 中文定向用例、LoCoMo 与存储 / 百万向量微基准

```sh
# 中文日期、比较、建议与清点定向用例验证
python3 benchmarks/suites/scann/benchmark-scann.py --rounds 0 --fixture tests/fixtures/evidence-zh.json
python3 benchmarks/suites/scann/benchmark-scann.py --rounds 0 --fixture tests/fixtures/events-zh.json

# LoCoMo 英文 1,540 题（MPS GPU 重排）评测
uv run benchmarks/suites/locomo/locomo-compare.py retrieve --reranker mps --vector-limit 128 --keyword-limit 32
uv run benchmarks/suites/locomo/locomo-compare.py grade

# 存储读取延迟、4 KiB 块缓存与并发组提交微基准（零外部模型依赖）
uv run --with . --script benchmarks/suites/storage/storage_benchmark.py --rounds 60
cargo run --release --locked --example group_commit_benchmark -- group 8 32 /tmp
cargo run --release --locked --example group_commit_benchmark -- verify /tmp

# 百万行封段快照冷打开与 FP32 vs SQ8 精确向量扫描对照
export MEMORYH_CHECKPOINT_BENCH_DIR="$(mktemp -d)"
MEMORYH_CHECKPOINT_BENCH_PHASE=build MEMORYH_BENCH_ROWS=1000000 \
  cargo test --locked --release --features engine --lib benchmark_checkpoint_open -- --ignored --nocapture
for mode in dense sq8; do
  MEMORYH_BENCH_VECTOR_MODE="$mode" cargo test --locked --release --features engine --lib \
    benchmark_wal_vector_search -- --ignored --nocapture
done
```
