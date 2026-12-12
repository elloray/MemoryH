# 系统架构、数据模型与检索原理

本文档介绍 MemoryH 的数据模型约定、分层存储检索架构以及核心子系统的设计细节。返回[中文主页](../README.zh-CN.md)。

---

## 目录

- [1. 数据模型与字段约定](#1-数据模型与字段约定)
- [2. 总体分层架构](#2-总体分层架构)
- [3. 自适应多阶段检索与多跳流水线](#3-自适应多阶段检索与多跳流水线)
- [4. 核心子系统设计详解](#4-核心子系统设计详解)
- [5. 工程边界与并发模型](#5-工程边界与并发模型)

---

## 1. 数据模型与字段约定

每条记忆包含 `id`、`key`、`source`、`body` 和可选的 `meta`，通过同一事务内的 `Mutation` 写入、更正或撤回。

- **`Mutation::Put(memory)`**：为当前不存在活跃记录的 `key` 写入初始记忆。
- **`Mutation::Replace { expected_id, memory }`**：校验该 `key` 当前生效版本必须等于 `expected_id`，原子替换为新记忆；旧版本立即从当前快照检索中隐藏，但仍可通过 `get_by_id` 或 `get_at(key, revision)` 追溯。
- **`Mutation::Retract { key, expected_id }`**：校验 `expected_id` 后撤回该 `key`，使其对当前检索不可见，同时保留历史审计记录。

遵循以下字段格式约定，即可自动激活上下文增强与跨期时间推理能力：

| 字段 | 作用说明 | 推荐格式与自动解锁能力 |
| --- | --- | --- |
| `id` | **不可变版本标识** | 全局唯一字符串（如 `"s12-t1-v2"`），用于乐观并发校验与 `anchor_ids` / `source_ids` 溯源。**注意**：禁止使用内部保留前缀 `__derived__/`。 |
| `key` | **逻辑键 / 会话轮次键** | • **独立键值事实**：任意名称（如 `"prefs.coffee"`），同一 `key` 仅最新版本可见。<br>• **多轮对话发言**：使用 **`<session_id>:<turn_no>`**（如 `"chat-42:1"`、`"chat-42:0002"`）或 **`<session_id>_c<turn_no>`**，自动启用**前 16 轮实体继承 BM25**、**会话窗口打包蒸馏**及 **`DeliveryBlock` 邻轮（`±1/±2`）上下文补齐**。 |
| `source` | **来源描述与会话日期** | 以 **`YYYY-MM-DD`** 或 **`YYYY/MM/DD`** 开头（后接空格、`T`、`(` 或结尾，如 `"2026-06-10 Session 12"`），自动激活 **`question_date` 未来事实屏蔽**、**重排器相对天数/周/月跨度提示注入**与 **As-Of 动态时间线组卡**（亦可通过 `QueryContext::session_dates` 显式覆盖）。 |
| `body` | **记忆原文内容** | 推荐为对话轮次保留 **`User: ...` / `Assistant: ...`**（或 **`用户: ...` / `助手: ...`**）前缀：超长发言在向量编码时自动按角色保留首尾核心窗口（用户 `512+256` tokens、助手 `256+128` tokens），同时完整保留磁盘原文供重排证据窗截取。 |

结构化记录可通过 `Memory::with_metadata(MemoryMeta { .. })` 提供 `session_id`、`turn_index`、UTC Unix 毫秒 `timestamp_ms`、`role`、`namespace`、`tags` 和宿主词典或 NER 提取的 `entities`。同一命名空间内，旧式轮次键与显式会话坐标使用相同的会话索引。证据块展示宿主 key，公开记录保留原始正文。已有 Rust 结构体字面量可加 `meta: None` 或 `..Memory::default()`；旧 WAL 可直接打开。每个命名空间内的会话轮次坐标唯一，数据库内的记录 ID 与逻辑 key 仍由宿主统一分配。

`MemoryFilter` 选择一个命名空间并要求同时匹配所有指定标签。默认查询只看未命名空间。范围内的关键词与向量先参与排名，后续邻轮、派生卡片和蒸馏批次也受命名空间约束。按 ID 或 key 的审计读取覆盖整库，服务端需在这些入口执行访问控制。

---

## 2. 总体分层架构

MemoryH 采用**主库权威 WAL + 异步派生视图旁库 + MVCC 快照隔离多阶段检索**的分层架构。所有派生索引（`.mhi` 封段文件、ScaNN 分区、`.memoryh-views-v2/` L1 摘要与清点原子项）均以主库不可变记录 ID 和修订号为唯一真源，支持损坏自愈与无损跨精度重编码。

```mermaid
flowchart TB
    subgraph Client["宿主接入层 (Rust Crate / PyO3 memoryh_store)"]
        WriteAPI["写入与版本演进 API (apply / ingest: Put, Replace, Retract)"]
        ReadAPI["检索与交付 API (retrieve / retrieve_with_context / search_blocks)"]
    end

    subgraph Storage["版本化存储与 MVCC 快照内核 (src/storage/)"]
        GC["机会式组提交队列 (SharedStore: 最多 64 请求 / 1 MiB 共享 fsync)"]
        WAL["追加式段日志 (.mhl WAL: 修订号 + CRC32 帧校验)"]
        MHI["封段内存映射索引 (.mhi MHIDX007，64 KiB 惰性校验)"]
        Cache["双层内存缓存 (字节预算原文 LRU + 4 KiB 对齐块缓存)"]
        Snap["MVCC 读取快照 (im 持久化结构，版本目录与活跃位图)"]
    end

    subgraph Index["双路混合召回索引层 (src/retrieval/)"]
        BM25["词法索引 (Jieba 分词 + Block-Max BM25 + 前 16 轮实体继承)"]
        SQ8["精确/紧凑向量层 (≤19,999 行: WAL SQ8 + NEON sdot + FP32 复算或按需重算)"]
        ScaNN["大规模近似层 (≥20,000 行: 原生 ScaNN 分区 + 50 ms 后台增量索引)"]
    end

    subgraph Derived["后台双粒度派生旁库 (.memoryh-views-v2/ · src/engine/distilled/)"]
        Cursor["增量修订游标 (RevisionCursor 续读主库提交)"]
        Distiller["打包窗口蒸馏器 (每包最多 4 窗 / 32 轮, GBNF 强约束)"]
        L1["L1 结构化摘要 (事件 / 关系 / 偏好 / 限期计划 + 行号与时限引文)"]
        Atoms["核验清点原子项快照 (六字段定长元组: 实体 / 持有人 / 状态 / 日期)"]
        Rollup["查询时动态组卡 (偏好时间线 / 实体卡 / 宽域事件时间线)"]
    end

    subgraph QueryPipe["自适应多阶段检索与交付层 (src/engine/)"]
        Planner["意图识别与子问规划 + 条件多跳追索 (hop.rs)"]
        Rerank["证据窗交叉重排 (Yuanbao 512-token 集中窗 + 级联早停)"]
        InvVerify["清点条件过滤 + 未覆盖尾部在线补抽 (atoms.rs)"]
        Delivery["逐字证据块组装 (DeliveryBlock: 锚点轮 + 可见邻轮合并, 4K 预算)"]
    end

    subgraph Backends["可插拔跨平台推理与四角色路由层 (src/engine/ggml/, adapters.rs, llm/)"]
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

## 3. 自适应多阶段检索与多跳流水线

单次查询在同一个不可变读取快照上完成从意图分流、多角度召回、证据窗重排、条件追索到逐字证据块打包的全过程：

```mermaid
flowchart LR
    Q["用户问题与可见范围"] --> Plan["规划意图与子问"]
    Q --> Enc["整题向量编码"]
    Enc --> Probe["原话双路召回与 Top-16 探针"]
    Plan & Probe --> Gate{"规划确认单事实且探针覆盖充分"}
    Gate -- "是" --> Pack
    Gate -- "否" --> Recall["按规划召回与展开证据"]
    Plan -- "超时或失败" --> Lex["规则子问与词法召回"]
    Lex --> Pack
    Recall --> Cascade["Yuanbao 证据窗重排 (首批 24 对 → 按证据饱和度早停或扩展至 64 对)"]

    Cascade --> Route{"分支判别"}
    Route -- "缺少桥接事实 / 子问强弱悬殊" --> Hop2["核验已读锚点 → 生成追问 → 同快照二跳/三跳取证"]
    Route -- "清点题 (Inventory)" --> Inv["匹配快照已核验原子项 (≤ 0.1 ms) + 仅对新原话在线补抽"]
    Route -- "证据充分" --> Pack["子问保底 + 会话多样性排序 + 邻轮展开打包 (DeliveryBlock)"]

    Hop2 --> Pack
    Inv --> Pack
```

---

## 4. 核心子系统设计详解

### 4.1 版本化持久存储与 MVCC 快照（`Store` / `SharedStore`）

- **追加式段日志**为每个非空事务分配递增修订号，将事务和 CRC32 写入 `.mhl` 文件（默认目标大小为 `64 MiB`）。启动时校验完整帧并截断崩溃留下的半帧。段封存时原子生成 `MHIDX007` 格式的 `.mhi` 内存映射索引，每个 `64 KiB` 块在首次访问时校验 CRC。
- 启用 **SQ8 向量压缩**后，`Options::with_vector_storage(VectorStorage::CompactSq8)` 会让新向量直接以紧凑格式写入（tag `8/9`，每条 `12 + dim` 字节，含量化残差上界）。已有库可通过 `compact_sealed_vectors(keep_recent_fp32)` 保留最近的封段和活跃尾段。`compact_vectors()` 会先轮换非空尾段，再处理全部封段。压缩逐帧写入同目录临时文件。所有变化段都完成同步后才按段原子替换，允许 FP32 和 SQ8 段共存。准备阶段失败时保留全部原段。需要为本批压缩后的段文件预留临时磁盘空间。
- **机会式组提交与多级缓存**：并发写入时首个线程充当 Leader，自动合并等待队列中最多 `64` 个请求或 `1 MiB` 负载共享一次 `fsync`（单写者零等待）；冷读按段偏移排序批量 `pread`，配合字节预算原文 LRU（默认 `16 MiB`）与可选 `4 KiB` 对齐块缓存降低随机 I/O。
- **读快照**通过 `SharedStore` 共享当前版本目录与活跃位图。依赖物理偏移的读操作从查位置到完成 I/O 持有共享锁。普通提交无需等待读取原文。压缩时，读者可在扫描、量化和同步全部临时段期间继续按 key 或 ID 读取。如果需要替换文件，压缩会在首次替换前取得独占锁，直到重载索引、清理文件句柄和块缓存并发布快照。整个压缩过程仍持有写入锁，大库建议安排在低峰期。文件已切换后若恢复失败，共享句柄撤下快照，后续读写返回 `RecoveryRequired`。排除故障后释放句柄并重新打开目录即可从有效 WAL 恢复。
- **记录缓存预算**涵盖原文、版本 ID 和 `MemoryMeta` 的字符串、标签及实体数组。超过记录预算的单条数据会绕过缓存。`cache_bytes` 覆盖记录与可选块缓存，进程还会使用索引、映射页、模型和复算缓存。
- **增量游标** `RevisionCursor` 记录已消费的修订与逻辑变更前缀校验值。校验覆盖操作和元数据，向量编码变化不会使进度失效。重新打开、反序列化或压缩后，消费方先验证前缀并重新定位，再调用新修订的回调。进度落后时，按修订号定位到最近的已验证封段边界，最多重读游标所在段内的一段前缀。活跃段每 64 帧或跨过 256 KiB 边界时在内存中记录帧尾位置，重开时随尾段回放重建。导入游标里的文件偏移只作为提示。回调出错时停留在上一笔成功的修订。ScaNN 持久缓存另外检查原始帧校验值，内存中的分区索引仅用于同一代文件。

封存段把历史版本、记录位置、正向词表和字符串目录放入映射文件。当前段的增量与读取快照共享，后台合并较老的封存段并清理失效倒排项。写入或归档时，已完成的合并会替换当前进程的历史段表和正向目录，已固定的读快照继续使用原映射。合并清单 `.memoryh-compaction-v7` 保存各封段的累计校验值，并对清单整体校验 CRC。旧版索引和无效合并清单会从 WAL 重建。需要把冷审计帧单独存放时，可调用 `Store::archive_retired_segments(keep_recent)`，它把完全退役的段移入同库 `.memoryh-archive/`，历史读取仍可定位原始版本。备份时应包含此目录。

#### 升级已有目录

`MHIDX007` 增加了变更校验值、记录时间和编码上下文指纹。首次打开旧库可能需要从 `.mhl` 重建 `.mhi` 和原生向量缓存，请预留启动时间。外部消费者应在首次压缩前用新版读取并重新保存旧 JSON 游标。后台旁库打开时会自动升级仍能验证的旧进度。若旧游标的物理前缀已被改写且没有逻辑校验值，需要从头重放。自行用 bincode 保存的旧版游标没有字段名，升级前可用原版库将其转为 JSON。

### 4.2 混合召回索引（实体继承 BM25 + WAL SQ8 + ScaNN）

- **会话实体继承 BM25**：识别 `<session_id>:<turn_no>` 对话轮次键后，自动向前追溯 16 轮内最近 8 条发言，提取最多 12 个专名、书名/引号词与字母数字混合型号锚点，以 `0.25×` 词频计入倒排索引；前序轮次发生 `Replace` 或 `Retract` 时自动同步重算。
- **双层向量索引**：
  - `≤ 19,999` 活跃向量：默认模式常驻每维 1 字节 INT8 标量量化码，按硬件能力使用 ARM64 NEON `sdot`、x86-64 AVX2 或 AVX-512 VNNI 与双侧量化残差上界筛选候选后回读 WAL 映射做 FP32 精确复算，常驻内存缩减至 1/4 且 Top-K 精度零损失。
  - **紧凑 SQ8 两级检索与选择性按需复算**：当段内向量采用 `CompactSq8` 落盘（或经冷段剥离后）无磁盘 FP32 可读时，一级使用 SIMD 量化点积粗筛 + 零查询量化误差的 `FP32 × SQ8` 非对称点积；二级基于残差统计误差带（默认 `MEMORYH_COMPACT_RECOMPUTE_SIGMA=2.0`、`MEMORYH_COMPACT_RECOMPUTE_BUDGET=16`）跨子问去重选出 Top-16 近邻平局与 Top-K 边界候选，通过 `SessionAnchors::format_envelope` 还原原编码上下文并单批调用进程内编码器按需复算，结合 512 条精确向量 LRU 缓存避免跨跳重复计算（兼容 `MemoryFilter` 位图过滤与 Top-16 探针快路径）。可通过 `MEMORYH_VECTOR_STORAGE=compact_sq8` 启用，或设预算为 `0` 切换纯非对称 SQ8 扫描。
  - `≥ 20,000` 活跃向量可在后台恢复或构建 Google ScaNN k-means 分区索引（十万级以上自动启用非对称哈希 AH 候选与 BF16 重排），新写入实时点积可见并按 `50 ms` 窗口后台增量合并。

基础 Store 的 Flat 路径也使用 SQ8。每次打开后首访按需生成量化码，活跃尾块按行追加。已有可用的 ScaNN 分区时，命中至少四分之一活跃向量的过滤条件使用过采样，过滤后不足 Top-K 则按位图回扫。窄范围、原生库缺失或训练期间使用 SQ8 并精确复算（或对紧凑段执行选择性按需复算）。配置及 WAL 前缀校验通过时，后台可恢复 `.memoryh-scann-v1/` 中的原生分区索引，并接续小规模增量。Tree 路由在请求该方法时才构建。

### 4.3 后台双粒度蒸馏与动态时间线组卡（`src/engine/distilled/`）

- **版本锚定的 L1 摘要与原子项快照**：后台 `Distiller` 通过 `RevisionCursor` 增量打包最多 4 窗 / 32 轮会话，在 GBNF 语法强约束下提取带原句行号引文的**事件、关系、偏好、限期计划（含 `limit_quote`）**，并同步抽取紧凑六元组**清点原子项快照**（减少约 32.5% 输出 token）。
- **实时核验动态组卡**：查询首跳按当前快照即时拼装最多 3 张（每张 ≤ 10 行 / 320 tokens）的 **As-Of 偏好时间线**、**实体全景卡**与**宽域事件时间线**，逐行对照当前主库可见性与 `question_date` 过滤已更正或晚于提问日的信息。

清点原子按不可变 WAL 页加载。每个旁库缓存最近的 16 个已解码页面。L1 摘要目录仍保存在内存中。跨会话组卡可结合重复出现的开放主题和实体，按当前快照重新校验证据来源。

### 4.4 证据窗重排、级联早停与预算化逐字交付（`yuanbao/`、`hop.rs`、`delivery.rs`）

- **证据窗与共享前缀重排**：超 512-token 长文保留开头最多 48 tokens 并按查询词密度截取核心窗口（线索分散时补打互补窗取最高分）；同问题候选共享一次指令与问题前缀 KV。
- **级联早停与有据多跳**。本地单卡共享一个重排实例和前缀 KV 缓存。Top‑20 单事实查询先打分 24 条。若仅一条原文得正分、达到置信阈值、领先次名至少 4 个 log-odds，并覆盖至少半数关键词和问题中的数字，可跳过剩余 40 条。覆盖全部关键词的高置信原文适用 2 个 log-odds 的分差。非聚合查询仍可在至少 `min(k, 4)` 条不同原文获正分且各子问均有正分原文时跳过扩展。需要桥接事实时先核验已读锚点，再发起后续追索。
- **逐字证据块组装（`DeliveryBlock`）**：先为 Top-K 锚点分配预算（超长轮次保留开头与命中片段并以省略号标明截取），随后在同会话可见的 `±1/±2` 轮中优先补齐短空洞与短发言（可附短篇会话首轮），在默认 `4,096` tokens 总预算内保留 `anchor_ids` 与 `source_ids` 出处溯源。
- **双交付模式**：默认 `EvidenceMode::OriginalsOnly` 严格交付逐字原话（即使摘要卡在重排中胜出，也会展开为其下最高分原始发言）；传入 `EvidenceMode::Hybrid`（Python `hybrid=True`）则允许直接返回 L1 摘要或动态时间线组卡。

### 4.5 跨平台推理与前台优先调度（`src/engine/ggml/`、`adapters.rs`、`llm/`）

- 原生动态库 `libmemoryh-ggml-ffi` 自动适配 Apple Metal（默认微批 512）与 Linux CUDA（默认微批 2,048），同时保留 CPU ONNX Runtime 路径与每库 2,048 条 BPE 缓存。
- 当编码、重排或在线拆问与后台蒸馏共用本机 GPU 时，前台查询进入活跃区间会自动暂停投递新的后台蒸馏批次，优先保障在线查询尾延迟。

---

重排波次按本地实例数或适配器声明的并发度分片。规划器和重排器共用 GPU 且整池候选可由一次设备微批处理时，保留单次重排。二跳复用文档分词，查询内只复用相同问题和相同证据文本的分数。长文还需匹配窗口选择条件。前后台调度跟随共享的 `EngineModels` 资源池。

## 5. 工程边界与并发模型

- **并发访问**时，一个 MemoryH 目录由单进程独占打开。同一进程内的多线程可通过 `Clone` 共享 `SharedStore` 或 `MemoryEngine`，复用 MVCC 快照与机会式组提交。多个进程需要访问同一目录时，可由持有文件锁的进程提供 HTTP 或 gRPC 接口。
- **批量导入 vs 原子事务**：`apply(&mutations)` 将整批变更作为单个原子修订提交；大批量历史导入可使用 `MemoryEngine::ingest(&mutations)`（按 128 条窗口流水线编码并分段持久化，中途报错会保留已提交前缀）。
- **向量空间一致性保护**：`MemoryEngine` 首次写入时在库目录记录编码器精度标记（如 `INT8`、`MPS_FP16`、`GGML_Q8_0`），防止不同量化后端混写造成向量空间漂移；切换编码后端时请使用 [跨精度迁移工具](deployment-and-routing.md#5-检索预算调优与跨精度迁移)。
- **文件格式**采用显式魔数、版本号与 CRC32 校验，覆盖 `.mhl` 段日志和 `MHIDX007` 格式的 `.mhi` 索引。
