# MemoryH

MemoryH 是面向 LLM 的嵌入式记忆存储与检索引擎。Rust 核心提供版本化持久存储、内存缓存、BM25 关键词召回、向量召回和混合排序。仓库另保留 SQLite FTS5 对照路线。

此前的 BGE 基线在 LongMemEval-S 的 500 题上，FTS5 + 扁平向量的端到端准确率为 **84.2%**，同配置官方 BM25 为 **73.2%**，语义二叉树 Beam 3 为 **76.6%**。三条路线均将 Top 5 完整会话交给同一个 GPT-4o 快照作答并判分。[LongMemEval-S 评测报告](longmemeval-results.md)

中文合成用例对照整题检索与子问题独立检索，覆盖字面命中、同义改写、跨分支取证和记忆更正。[中文样本与证据标注](cases.json) · [逐题报告](results.md)

## 一键复测 Qwen 拆题和 ScaNN

在 Apple Silicon 上从仓库根目录运行。脚本检查本地三套模型，已有且校验通过的文件直接复用，缺失时下载固定快照。拆题使用 Qwen3.5-2B 的 Q4_K_M GGUF，编码和重排分别沿用 Qwen3-Embedding-0.6B INT8 ONNX 和 Yuanbao-Reranker-0.6B FP16 ONNX。脚本优先检查指定模型目录、项目默认模型目录和 Hugging Face 对应快照缓存。Yuanbao 缺少可用的 ONNX 导出时会从固定版本的原始权重在本机转换并验证。首次准备还会按需下载 llama.cpp、构建 ScaNN C++ 库及 CPU ONNX Runtime。需要 Rust、Python 3、uv、git 和 C++ 工具链。

```sh
python3 scripts/benchmark-scann.py
```

脚本通过 `QwenModels::load` 和 `QwenStore` 运行全部 21 道题，每题预热后默认计时 10 次。`--rounds 1` 可进行短测。每次运行在 `target/scann-eval/runs/` 下新建结果目录，包含 `report.md`、`summary.json`、逐题候选和计时数据 `queries.json`。可用 `--models-dir` 指向已有模型目录，或用 `--output-dir` 指定新的结果目录。[历史四组对照](scann-results.md)

默认每个检索角度分别取最多 128 条向量候选和 32 条 BM25 候选，再按有效记录 ID 去重。活跃向量少于 20,000 条时，Qwen 精确召回按 128 行分块搜索。WAL 支持的 32–16,384 维向量按需生成 SQ8 码，每行保存量化步长、范数和残差。查询先做 INT8 点积，用两侧误差上界筛选，再从 WAL 读取可能进入 Top K 或打平的原向量做 FP32 复算。旧 FP32 快照和其他维度继续使用稠密点积。从 20,000 条起在后台构建原生 ScaNN k-means 分区索引，默认搜索半数分区（向上取整）。大库打开后异步建立主索引，首次发布之前可直接查询映射的向量。十万条以上、维度至少 8 且启用部分分区搜索时，新桥接库使用 AH 量化候选和 BF16 重排，并行训练。运行中，已提交的新向量立即做精确点积，查询按同一快照过滤更正、撤回的旧记录。后台约 50 ms 合并写入通知、构建增量索引并切换。自上次主索引起的向量增删累计达到 512 次与主索引规模 1/8 中的较大值，或跨过精确搜索规模阈值时，后台合并为新的主索引。用 `QwenModels::with_recall_options(RecallOptions { vector_limit, keyword_limit, exact_threshold, partitions_to_search })` 配置。分区数超过实际叶子数时搜索全部分区。已有安装需要重新运行 `scripts/build-scann.sh` 构建新版桥接库，一键复测脚本会自动处理。[ScaNN 上游](https://github.com/google-research/google-research/tree/master/scann)

测试脚本自动启停本地 llama.cpp 服务。应用集成时，查询默认连接 `127.0.0.1:8080` 的拆题服务。打开 `QwenStore` 时从当前目录的 `target/scann-eval/deps/build/` 加载 ScaNN 动态库。可用 `MEMORYH_SPLITTER_ADDR` 指定其他本机地址，用 `MEMORYH_SCANN_LIB` 指定动态库文件。每个实例也可用 `with_splitter` 和 `with_scann` 修改地址和路径。库加载失败时打开存储报错，拆题请求失败时查询返回错误。准备好上述模型后，可用以下命令在独立终端启动服务。

```sh
target/scann-eval/deps/llama/llama-server \
  -m target/memoryh-models/splitter/Qwen3.5-2B-Q4_K_M.gguf \
  -a memoryh-qwen3.5-2b --host 127.0.0.1 --port 8080 \
  -ngl 99 -fa on -t 2 -tb 2 -np 4 -c 8192 --reasoning off --cache-prompt --cache-ram 64
```

## 切换生成模型

`QwenModels::load` 读取一次生成配置。默认四个角色都使用本地 Qwen3.5-2B。按角色配置后，每个端点收到的数据取决于它承担的任务。

| 角色 | 发送给该端点的内容 |
| --- | --- |
| `Plan` | 用户问题、可选提问日期，以及拆题、关键词和清点筛选条件的指令 |
| `FollowUp` | 用户问题及当前追索链的证据摘录 |
| `Inventory` | 清点问题、候选原句、相关日期和待归并的实体 |
| `Distill` | 带编号的会话原句、说话人及摘要抽取所用日期 |

例如，本机 Ollama 已加载 `qwen3:14b` 时，可让四个角色都走它的 OpenAI 兼容入口。

```sh
export MEMORYH_LLM_BASE_URL=http://127.0.0.1:11434/v1
export MEMORYH_LLM_MODEL=qwen3:14b
export MEMORYH_LLM_DIALECT=local_compat
```

要让本地 2B 负责清点和蒸馏，可在默认配置上只配置 `REASONER`。下面的密钥从调用进程已有的环境中取得。

```sh
export MEMORYH_REASONER_BASE_URL=https://api.openai.com/v1
export MEMORYH_REASONER_MODEL=gpt-4.1-mini
export MEMORYH_REASONER_API_KEY="$OPENAI_API_KEY"
```

单角色前缀 `MEMORYH_PLAN_`、`MEMORYH_FOLLOWUP_`、`MEMORYH_INVENTORY_`、`MEMORYH_DISTILL_` 优先于 `MEMORYH_REASONER_`（仅拆题、二跳）和全局 `MEMORYH_LLM_`。每组独立指定 `BASE_URL`、`MODEL` 及该端点自己的凭据。地址写到 API 基路径，Adapter 追加 `/chat/completions`。本机回环支持 HTTP，其他主机使用 HTTPS。

| 配置项 | 用法 |
| --- | --- |
| `DIALECT` | `llama_cpp` 启用提示缓存与本地模板参数。vLLM、Ollama、SGLang 或 MLX 可用 `local_compat`。云端用 `cloud_compat`。显式端点默认按回环或外部主机选择后两者。 |
| `OUTPUT_MODE` | `grammar` 为 llama.cpp 提供 GBNF，为 vLLM 提供 `structured_outputs`。`strict_json_schema` 使用命名字段和完整必填属性。`json_object` 将响应格式示例及字段约束放进指令。DeepSeek 官方端点默认用 JSON Object。兼容端点明确拒绝 JSON Schema 时，Adapter 在同一端点重试 JSON Object。 |
| `API_KEY`、`HEADERS` | Bearer 密钥或 JSON 字符串字典形式的自定义请求头。 |
| `REASONING_EFFORT`、`MAX_COMPLETION_TOKENS` | 推理强度按需设置，如 `low`。o1/o3/o4 和 GPT-5/6 系列自动使用 `max_completion_tokens`。网关模型别名可用 `true` 或 `false` 指定 token 参数。 |
| `RESOURCE` | `local_gpu` 与本机向量和重排共享资源。`remote_api` 有独立推理资源，也适用于另一台机器上的 vLLM。远端生成遇到 429、502、503 会按剩余时间预算退避，支持 `Retry-After`。 |

OpenRouter 使用 `https://openrouter.ai/api/v1`，Gemini 使用 `https://generativelanguage.googleapis.com/v1beta/openai`，DeepSeek 使用 `https://api.deepseek.com`。模型名填该服务实际提供的 ID。远端蒸馏并发度由 `MEMORYH_DISTILL_CONCURRENCY` 设置，默认 2，有效范围 1–64。同一路由器的多个存储句柄共享配额。本地蒸馏沿用两个后台槽，前台使用本地模型时暂停提交新任务。清点按角色共享并发配额，本机默认 2 路，独立服务默认 8 路，用 `MEMORYH_INVENTORY_CONCURRENCY` 或 `ModelRouter::with_inventory_concurrency` 设置为 1–64。本机设置 `MEMORYH_SPLITTER_SLOTS=1` 时也会使用单槽。每次落库仍由 Rust 校验来源、日期和限期引文，读取时继续按可见版本、撤回状态和 `question_date` 筛选。[OpenAI 结构化输出](https://developers.openai.com/api/docs/guides/structured-outputs) · [Gemini 兼容入口](https://ai.google.dev/gemini-api/docs/openai) · [DeepSeek JSON 模式](https://api-docs.deepseek.com/guides/json_mode/) · [vLLM 结构化输出](https://docs.vllm.ai/en/latest/features/structured_outputs/)

Rust 宿主可以为每套模型注入路由器。已有 SDK 的宿主也可以用 `CallbackAdapter::new(resource, callback)`，回调接收 `StructuredRequest`，按 `req.schema.native()` 返回 JSON，并将 `req.timeout` 传给底层请求。

```rust
use memoryh::qwen::llm::{Dialect, HttpAdapter, LlmRole, ModelRouter, ProviderConfig};
use std::sync::Arc;

let mut cloud = ProviderConfig::new("https://api.openai.com/v1", "gpt-4.1-mini",
                                    Dialect::CloudOpenAiCompat)?;
cloud.api_key = Some(std::env::var("OPENAI_API_KEY")?);
let reasoner = Arc::new(HttpAdapter::new(cloud)?);
let router = ModelRouter::new(HttpAdapter::local("127.0.0.1:8080".parse()?)?)
    .with_role(LlmRole::Plan, reasoner.clone())
    .with_role(LlmRole::FollowUp, reasoner);
let models = models.with_llm_router(router);
```

Python 宿主可在虚拟环境运行 `maturin develop --release --features python,qwen,pyo3/extension-module`。为 `memoryh_store.QwenStore` 的 `callbacks` 参数传入角色与 `(resource, callable)` 的映射。下例中的 `host_generate` 是宿主提供的函数，返回符合 `schema` 的 Python 字典。键 `default` 可覆盖默认 Adapter；显式的角色配置优先。工作线程可以并发调用回调，宿主应遵守 `timeout_s`。

```python
from memoryh_store import QwenStore

store = QwenStore(path, encoder_dir, reranker_dir, ort_library, callbacks={
    "plan": ("remote_api", host_generate),
    "followup": ("remote_api", host_generate),
})
try:
    hits = store.search(question, k=5, question_date="2025-06-20")
finally:
    store.close()
```

## 独立配置编码、重排和生成

同一个存储进程可以分别选择编码、重排和四个生成角色的后端。远程模式在本地保留固定版本的 `qwen/tokenizer.json`、`yuanbao/tokenizer.json` 和 ScaNN 桥接库。两个推理 Adapter 都已配置时，`QwenModels::load` 和 Python 构造器接受占位的 ONNX Runtime 路径。原文裁剪、512-token 重排模板、检索阈值、行号校验和撤回由本地执行。

| 部署 | 编码与 Yuanbao | 四角色生成 |
| --- | --- | --- |
| Apple Silicon 本地 | 两个 `MEMORYH_*_MPS_DIR` 指向 Metal GGUF 目录 | 本地四槽 2B，可用 `MEMORYH_REASONER_*` 单独切换 Plan 和 FollowUp |
| 单机 Linux / H20 | 同一对目录变量指向 CUDA GGUF 和 `libmemoryh-ggml-ffi.so` | `MEMORYH_LLM_BASE_URL` 指向本机 vLLM 或 SGLang |
| 多存储进程共享推理池 | `MEMORYH_EMBED_BASE_URL`、`MEMORYH_RERANK_BASE_URL` 分别连接推理服务 | `MEMORYH_LLM_BASE_URL` 连接生成服务，远程蒸馏并发可设为 16 |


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

将域名和模型名替换为部署值。编码、重排分别读取可选的 `MEMORYH_EMBED_API_KEY`、`MEMORYH_RERANK_API_KEY`。本机可使用回环 HTTP，其他主机使用 HTTPS。远程请求共享连接池，多个存储句柄可以同时提交。

| 后端 | 服务端契约 |
| --- | --- |
| Embedding | `/v1/embeddings` 每批最多 128 条。使用指定 Qwen 模型的 tokenizer、末尾特殊 token、2,048-token 上限和 LAST pooling。客户端按 index 恢复顺序，校验并归一化 1,024 维向量。FP16/BF16 服务与旧 Mac FP16 库共享向量空间；Q8_0、ONNX INT8 各用自己的标记。 |
| `vllm_completions` | `/v1/completions` 接收批量 token ID。客户端请求一个决策 token、两个指定 ID 的 logprobs，并计算 `log P(yes) − log P(no)`。 |
| `sglang` | 同一模板和分数，使用 SGLang 的 `regex` 约束。服务必须返回两个决策词的分数。 |
| `rerank_score` | 基址可指向 `/v1/rerank` 或完整 `/score`。服务须使用 MemoryH 的 Yuanbao 指令、截断模板和二分类 softmax。客户端将概率夹紧至 `[1e-6, 1−1e-6]` 后取 log-odds。 |

可用 Rust 的 `with_embedding_adapter`、`with_rerank_adapter` 替换单项后端，也可用 `QwenModels::load_with_adapters` 在加载时注入共享实例。Python 的 `callbacks` 增加 `embedding` 和 `rerank`，格式同生成回调。例如 `"embedding": ("remote_api", embed)` 的回调接收含 `texts`、`timeout_s` 的字典，返回按输入排序的高精度 Qwen 向量。`rerank` 接收 `instruction`、`pairs`、`timeout_s`，每个问题与文档对返回一个有限的 Yuanbao 对数几率分。[vLLM Completion 协议](https://docs.vllm.ai/en/latest/api/vllm/entrypoints/openai/completion/protocol/) · [SGLang Completion 协议](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/entrypoints/openai/protocol.py)

## 本地 Qwen 检索

调用方把记忆原文传给 `QwenStore::apply`，把问题文本传给 `retrieve`，普通问题默认拿回三条带 ID、来源和版本的原文，清点问题默认拿回五条。`retrieve_top_k` 可显式指定条数。拆题默认由本机 llama.cpp 服务执行，编码和重排都支持 CPU ONNX 或 Apple Silicon Metal。

1. 写入时，Qwen3-Embedding-0.6B 对会话轮次键（如 `D1:11`）将日期与前序实体放在原文前一起编码，其他键直接编码原文。引擎取最后一个有效 token 的隐藏状态，L2 归一化成 1,024 维向量，随原文一起提交。BM25 另外用 Rust 的 Jieba 词典分词，并保留连续的字母数字编号。
2. Qwen3.5-2B 拆题与整题编码并行执行。CPU 编码器对各子问并发执行单条推理，保留原有 INT8 激活范围。Metal 编码器将子问合批。拆题同时给出 2–4 个核心词或同义词，补充整题的 BM25 查询。
3. 各角度在同一快照上分别召回最多 32 条 BM25 结果和 128 条向量结果。Yuanbao 结合融合排名和各角度的最高余弦得分，保留向量与关键词榜首，本地默认先打分 24 条。命中至少 `min(K, 4)` 条不同的正分原话，且每个子问都命中正分原话时，可以结束打分。单条件清点题在已打分正分原话中找到严格符合筛选条件的快照事实，且已有负分原话时，也可提前结束。证据不足或 K 超过首批预算时继续打分至最多 64 条。远程重排器默认预算为 64 条。子问从自己的两张榜中交替选取最多 16 条。复合问题把整题与子问的配对合为一次重排提交。逻辑键采用 `会话:轮次` 或 LoCoMo 的 `session_N_cM` 格式的记录会从召回头部补入同一会话的前后各一轮。短轮次的重排文本会附上邻近候选的简短摘录。返回的记录保留原文、来源和版本。
4. Yuanbao 用最后一个有效 token 的 `yes` 与 `no` logit 差打分，512 token 的预算内保留判断后缀。长文按当前问题和规划关键词选择命中集中的 token 窗，保留开头最多 48 tokens。命中分散或缺少词面线索时，同一问档对可再打一个互补窗并取最高分。每份文档最多保留前 8,192 tokens 及对应原文偏移。独立查找子问按候选原话打分。多样性排序、来源投影后，按子问顺序为每个有正分的子问保留其最佳可交付证据。共享赢家只占一个槽位，剩余名额优先保留成功追索的证据链。会话多样性与通道保留均保护整题或任一子问得分非负的证据。普通查找题的首条原文若为正分，可按 `n-2`、`n-1`、`n+1` 补入同会话原文，只替换整题和子问都判为负分的尾部名额。较长邻轮的重排输入保留开头和结尾追问。Top 20 最多留两个位置给同时获得另一通道支持的榜首。个性化建议另行检索用户已有的设备、习惯和偏好。[Qwen 模型卡](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B) · [Yuanbao 重排模型卡](https://huggingface.co/Yuanbao-Search/Yuanbao-Reranker-0.6B)
5. 清点题默认检查前 40 条候选原话。后台按原文版本保存实体和事件，包括逐字名称、原句、说话人、状态、类别及发生日期的引文。规划器仅对清点题生成对象类别、持有人、状态与时间范围。Rust 以这些条件筛选原子项，识别常见英文单复数，并按规范化名称和事件日归并。Yuanbao 整题分达到 2.0 时，单条件、单原子项的原话允许类别标签错位。对含多个原子项的原话，类别需匹配具体条目的标签或名称，例如可识别型号前的类别词，避免把相机包算作相机。持有人、状态和日期仍需满足条件。未注明日期的独立事件保留各自来源。只有快照尚未覆盖的原话进入在线抽取。关闭派生视图时走完整在线路径。在线抽取每组最多四块，校验每条名称和日期，单块上限 12 秒，合批上限 24 秒，整题清点预算默认 30 秒。已核实的事实优先覆盖返回名额。旧版旁库首次打开时自动在后台补建。助手回复先逐句预筛，可能包含人物事实或待办的句子继续交给模型。多个短会话共用一次原子项抽取流程，本地解码器生成六字段定长元组。多来源批次首轮每个来源最多生成三项，达到上限的句子单独补抽，再按原文版本 ID 归并、校验并写回所属窗口。断点持久化后可直接重开复用。

```rust
use memoryh::{Memory, Mutation, Options};
use memoryh::qwen::{QwenModels, QwenStore};

fn search(runtime: &std::path::Path) -> memoryh::Result<()> {
    let models = QwenModels::load("target/memoryh-models/qwen",
        "target/memoryh-models/yuanbao", runtime, 2)?;
    let store = QwenStore::open("memoryh-data", Options::default(), models)?;
    store.apply(&[Mutation::Put(Memory {
        id: "coffee-v1".into(), key: "coffee".into(), source: "对话 12".into(),
        body: "午后喝低咖啡因拿铁。".into(),
    })])?;
    for hit in store.retrieve("下午怕睡不着，咖啡怎么点？")? {
        println!("{} {}", hit.memory.source, hit.memory.body);
    }
    Ok(())
}
```

Reader 可读取 `SearchProfile.delivery_blocks`，或在 Python 里调用 `QwenStore.search_blocks(question, k, question_date=..., hybrid=False)`。每块包含 `text`、命中记录的 `anchor_ids` 和可追溯的 `source_ids`。胜出轮可携带同会话前两轮和后一轮，按本次查询的快照跳过撤回或晚于提问日的邻轮。重叠窗口合并，摘要及非轮次记录各自成块。打包优先容纳完整锚点，再补邻轮。`MEMORYH_DELIVERY_TOKENS` 默认 4,096，包含日期、标记与块间分隔符，按 Yuanbao tokenizer 计量，其他重排模型保守地按 UTF-8 字节计量。超过剩余额度的整条原文仍可在 Top-K 记录中读取。`scored_pairs` 计逻辑问档对，`extra_window_pairs` 计额外推理行。

时间题可以调用 `retrieve_with_context(question, &context)`。给 `QueryContext.question_date` 传提问日期。候选的会话日期优先从 `context.session_dates` 按不可变记录 ID 获取，其次读取 `Memory.source` 开头的 ISO 或 LongMemEval 日期。重排输入携带双方日期及相差天数，返回原文保持原样。未提供的日期不做推测。

```rust
use memoryh::qwen::{QueryContext, session_date};

let mut context = QueryContext { question_date: session_date("2025-06-20"), ..Default::default() };
context.session_dates.insert("session-1".into(), session_date("2025-06-10").unwrap());
let hits = store.retrieve_with_context("十天前我去了哪个公园？", &context)?;
```

复测入口支持 `--vector-limit`、`--keyword-limit`、`--exact-threshold`、`--probes`。`--rounds 0` 仅测质量，报告分别给出候选池、Top 3、Top 5 的完整证据命中。运行以下命令可单独验证日期、比较、建议和清点的中文开发用例。

```sh
python3 scripts/benchmark-scann.py --rounds 0 --fixture tests/fixtures/evidence-zh.json
python3 scripts/benchmark-scann.py --rounds 0 --fixture tests/fixtures/events-zh.json
```

在 Apple Silicon 上，准备脚本校验固定权重，首次通过 `uv` 将 Yuanbao 的 BF16 权重导出为 FP16 ONNX 并对照 Transformers 校验。查询可离线执行。已有 Qwen 向量库可直接更换 reranker。[Yuanbao 提示词与 21 题复测](yuanbao-results.md) · [先前 MiniLM 基线](qwen-results.md)

```sh
scripts/fetch-qwen-models.sh
scripts/build-scann.sh
bash scripts/build-onnxruntime-cpu.sh
export ONNX_RUNTIME_LIB="$PWD/target/ort-cpu/build/Release/libonnxruntime.1.32.0.dylib"
cargo run --locked --release --features qwen --example qwen_benchmark -- \
  target/memoryh-models/qwen target/memoryh-models/yuanbao "$ONNX_RUNTIME_LIB" 10
```

可用 `scripts/fetch-qwen-models.sh target/memoryh-models minilm` 准备旧 mMARCO 对照，加载目录为 `target/memoryh-models/reranker`。要替换 Yuanbao 的任务提示词，可调用 `QwenModels::load_with_instruction`。基准程序支持把提示词文件路径作为最后一个可选参数。

### 串行多跳检索

- **条件多跳**。Yuanbao 在非清点题遇到缺失的桥接事实、弱整题命中或强弱悬殊的子问时启动追索。总跳数包含首跳，默认 2，可设 `MEMORYH_MAX_HOPS=3` 或调用 `QwenModels::with_max_hops(3)`。每轮从已读原话或有效摘要核验锚点，最多生成两个追问，并在同一份主库和旁库快照上取证。已有候选可以对新追问打分。证据充分、锚点重复、没有新目标、请求失败或达到上限时结束，保留已经取得的证据。成功链优先返回起点和最终目标，剩余名额可保留中间来源。`SearchProfile.follow_up_hops` 统计实际追索轮数，现有 `hop2_*` 计数与耗时累计各轮。
- **会话上下文**。按轮次号往前看 16 轮，取最近 8 条含实体的发言，最多继承 12 个实体。英文名称、引号词、型号和 Jieba 中文专名均可成为锚点。BM25 对正文中缺失的继承词计入一次正文命中贡献的 0.25 倍。更正、撤回或补写前序轮次时同步更新受影响的关键词倒排。已持久化的向量保留写入时的上下文，重编码会按导入顺序生成向量。WAL 与返回的 `Memory.body` 始终保存原始发言。
- **开放域记忆与双粒度检索**。Qwen 写入接口为派生数据保留 `__derived__/` 键前缀。公开的 `Store::visit_mutations_since` 支持用 `RevisionCursor` 按段偏移续读同一库的提交。连续单轮写入安静 1 秒后开始整编，持续写入时最多等待 4 秒。批量导入完成后立即唤醒蒸馏器。按会话读取每 20 轮及前面最多 4 轮，调用本机拆题端点提取事件、关系、偏好和限时计划。每条摘要最多 240 字，通过窗口内的片段编号引用 1–6 条原话。限时计划还须引用时间限制的原文。单独的 `.memoryh-views-v2/` 保存摘要正文、来源版本、源轮次日期和 1,024 维向量。旧摘要的来源日期在后台打开时按批补入内存。旁库先发布可精确搜索的快照，再在后台训练 ScaNN。短会话按长度装入同一请求，每包最多 4 个独立窗口、合计 32 轮。每条可选原句都有窗口内可核验的编号。相邻提问和短答，或带前句的代词回复，可用一个编号共同引用，Rust 原样拼接两句并记录两个不可变版本。模型返回编号、类型、宽域、主题和日期。时限必须出现在引用原文中。本机语法将无日期原句限制为事件、关系或偏好，限时计划必须附有效区间。每个窗口单独核验。截断时仅接收已完整结束的窗口数组，再对未完成的窗口补抽。长轮次的首尾片段沿用该轮的版本 ID。最多 16 个窗口合并编码、发布快照并原子提交断点，重启后从最后一组已提交的窗口继续。进程空闲时最多同时发出两个蒸馏请求，摘要请求每次最多生成 640 tokens。单条引用或日期不合规时，同窗其他有效条目仍可入库。前台正在使用本地模型时，后台暂停投递争用本地算力的任务。独立端点的蒸馏请求遵循路由器的并发配额。已经提交的推理可运行至结束或超时。
- **证据交付**。`retrieve` 和现有 `retrieve_profiled*` 默认返回逐字原话。要允许摘要进入结果，调用 `store.retrieve_with_options(question, Some(k), &context, EvidenceMode::Hybrid)`。涉及“某事发生时我多大或已经多久”的问题由规划器拆出提问者的基准事实和指定事件的时间两个子问题。两种模式都对首跳前 16 条摘要做来源展开，有提问日期的建议或现状题还能补入最多 4 条生效计划。整题打分预算有限时，优先将摘要与其来源成组送入重排，并为主库直接召回保留名额。每次读取都校验主库快照中的原话版本与日期。任一来源失效或摘要过期时，仍合规的原话继续参与重排。高分原话与摘要相差不超过 1.5 分时优先采用原话，摘要明显胜出时，严格模式用得分最高的 1–2 条原话交付。混合模式下可从单条 L1 摘要的 `Memory.source` 反序列化 `DistilledMeta` 核对来源键和版本。`SearchProfile.summary_sources` 记录参与竞争的摘要，`distilled_through_revision` 记录旁库已处理完的主库修订。可通过 `MEMORYH_DERIVED_VIEWS=0` 关闭蒸馏旁路。
- **跨会话偏好时间线**。L1 抽取同时写入一个宽域（如饮食、健康、工作）和自由主题词。使用 Yuanbao 时，首跳的建议、清点、跨期归纳问题，以及在同一宽域召回至少四条有效偏好的查询，可按固定快照拼装最多三张临时卡。每行沿用一条原子摘要，重复项合并来源，状态变化按日期保留。每卡至多十行，原子摘要入快照时预计算正文的 token 上界。组卡时按实际 Yuanbao 指令、问题和判断后缀的剩余空间验算，上界接近预算时再对整卡做精确分词，最多 320 tokens。撤回、更正和问题日期覆盖逐行生效。`Hybrid` 逐页判断，非负且赢过已计分子摘要均值的同桶页合并到最高分页的排名位置，共占一个名额。合并页按日期和原子记录 ID 排列，逐行合并引用。`OriginalsOnly` 按卡内不同习惯各取一条原话。卡的 `Memory.source` 是含 `kind: "rollup"`、`domain`、全部 `source_ids` 与逐行 `line_sources` 的 JSON。`SearchProfile.rollup_time` 计入 `recall`。
- **实体卡与事件时间线**。蒸馏器在 L1 摘要及其引文里核对同一实体名。查询点名该实体时，可跨会话汇集其关系、事件和有效计划。归纳类问题还可按工作、居住、健康等宽域读取事件时间线。事件按发生日排列，限期计划显示有效区间，缺少发生日的行标明记录日期。每行保留 `line_sources`，按固定快照逐条校验来源版本、提问日期及有效期。引用同一组摘要行的卡共用一个名额。三类卡共享最多三张、每张十行及 320 tokens 的预算。实体卡元数据含 `card_type: "entity"` 和 `entity`，事件时间线含 `card_type: "event_timeline"` 和 `domain`。


用本机 Qwen3.5-2B、Qwen3-Embedding 和 Yuanbao 做定向复测。在每路仅取一条、关闭派生视图时，首跳从介绍关系中得到 Bob，追索新增一条原文，前两位分别是介绍关系和杭州西湖区住址。另一道同宽度的题首跳只命中方向相反的介绍关系，漏掉了真正的中间人。跨会话人物链测试按顺序返回三条来源，时间线测试返回搬家原文与搬家前最近的健身房原文。

可用正整数环境变量 `MEMORYH_MAIN_CANDIDATES`（显式设置即固定预算，本地默认 24→64，远程默认 64）、`MEMORYH_ASPECT_CANDIDATES`（Yuanbao 默认 16，MiniLM 默认 40）、`MEMORYH_INVENTORY_WINDOW`（40）和 `MEMORYH_INVENTORY_BUDGET_SECS`（30）调节整题、子问打分上限、清点窗口与清点阶段的秒数。`SearchProfile` 提供原始召回榜、实际打分对数、邻轮补入数、清点耗时、超时或截断的块数及预算耗尽标志。`inventory_cached_records` 和 `inventory_online_records` 分别统计快照覆盖与进入在线抽取的候选原话数。LoCoMo worker 的 `debug_recall` 可输出各路召回、BM25 扩展词、候选的完整排序和已经核实的事实。

批量导入时，`MEMORYH_ENCODER_INSTANCES` 默认使用两个 ONNX 会话，上限为加载模型时指定的 CPU 线程数。各会话平分加载参数与可用核数中的较小值，算子间线程数为 1。各会话共享长度分桶，先派发工作量大的批次，第二个会话在有并行批次时才加载。设为 1 可在内存受限的机器上使用单会话。

单点 Lookup 请求最多 16 条结果、没有桥接或子问时，Yuanbao 先给粗排前 16 个候选打分，为摘要、时间线及原文保留名额。有足够的已打分原话填满 K，且其中一条达到 4.5 和配置的置信阈值、覆盖关键词及问题中的数字标识时，可以跳过余下的整题打分。K 大于 16 时在常规首批打分后检查同一条件。弱命中继续处理剩余候选，清点、推荐和多跳按重排器预算执行。`SearchProfile.lookup_pairs_skipped` 记录跳过的数量。

Yuanbao 按每个问题预分词并对不同文档长度分批。CPU 每批默认 8 条。Metal SDPA 版本每个问题只预填一次前缀 KV，后续以 32 位 token ID 和行长传递文档及判断后缀，默认每批 16 条。同一问题各后缀批次的分数在 GPU 上合并后一次读回。`MEMORYH_YUANBAO_BATCH_SIZE` 可设置为 1–32。旧版 Metal worker 可继续使用原协议。

在 Apple Silicon 上，准备脚本校验固定的 llama.cpp b12779 源码与原始模型。默认生成 Q8_0 编码器和重排器、进程内 `libmemoryh-ggml-ffi.dylib` 及兼容旧调用的 Metal 可执行文件 以及对应分词器，安装到 `target/qwen-ggml-q8/`。`--precision f16` 可生成兼容既有 FP16 向量库的包，默认目录为 `target/qwen-ggml/`。使用 Rust API 时，`QwenModels::load` 的前两个参数可分别指向输出目录中的 `qwen/` 与 `yuanbao/`。可用 `--encoder-source` 和 `--ranker-source` 指定已有的 Hugging Face 原始权重目录。

```sh
uv run --script scripts/prepare-qwen-ggml.py
export MEMORYH_ENCODER_MPS_DIR="$PWD/target/qwen-ggml-q8"
export MEMORYH_YUANBAO_MPS_DIR="$PWD/target/qwen-ggml-q8"
```

写入时，长助手回复的稠密表示保留首 256 和尾 128 个 token，长用户发言保留首 512 和尾 256 个 token，并附上日期与会话锚点。WAL、关键词检索和返回原话继续使用全文。

编码器以长序列起批，用短序列填满余量。Apple Silicon 上的默认预算为 32 行、2,048 token、物理微批 512。Linux CUDA 的默认预算为 128 行、8,192 token、物理微批 2,048。`MEMORYH_GGML_MAX_ROWS`、`MEMORYH_GGML_TOKEN_BUDGET`、`MEMORYH_GGML_UBATCH` 分别覆盖这三项，`MEMORYH_EMBED_UBATCH` 单独覆盖编码器微批。GGML 从各行末位隐状态取得向量，Yuanbao 只计算 no、yes 两行的输出投影。

同一条准备命令在 Apple Silicon 构建 Metal 动态库，在带 CUDA 工具链的 Linux 构建 CUDA 动态库。已有两份 GGUF 权重时可执行 `uv run --script scripts/prepare-qwen-ggml.py <模型目录> --native-only`。配置两个原生模型目录后，Rust 优先加载进程内动态库，通过 C ABI 直接传入 token 切片，多前缀打一批返回。旧版动态库和管道 worker 仍可打开。生产存储节点也可以只安装两个 tokenizer，通过上面的 HTTP 配置连接编码、重排与四角色 LLM 服务。

每个打开的库缓存最多 2,048 份原文 BPE。键包含不可变版本 ID、实际使用的日期和可见邻轮版本。只在未命中或需要生成追问摘录时拼装原文。动态卡的 token 在本次打分内复用。分词、长度分桶和跨问题共享的文档后缀均在获得模型实例前准备。整题与子问合批后按各自前缀分组解码，`SearchProfile.first_pass_rerank_calls` 统计首跳逻辑提交次数。

跨会话的写入可同时编码。同一会话的写入从读取锚点到提交按序执行。GGML 编码器和 Yuanbao 重排实例按需加载，分别可通过 `MEMORYH_ENCODER_INSTANCES`、`MEMORYH_RERANKER_INSTANCES` 限制数量，默认上限为 2。

TorchScript 对照配置可单独准备。

```sh
uv run scripts/prepare-yuanbao-mps.py target/qwen-embedding-mps --embedding
uv run scripts/prepare-yuanbao-mps.py target/yuanbao-mps-sdpa
export MEMORYH_ENCODER_MPS_DIR="$PWD/target/qwen-embedding-mps"
export MEMORYH_YUANBAO_MPS_DIR="$PWD/target/yuanbao-mps-sdpa"
```

EMB2 编码 worker 在握手前对所有预算内的模型输入形状各跑一次前向并同步。宽度在 32–2,048 之间取固定档，行数取 1、2、4、8、16、32，每批至多 4,096 个补齐后的 token。分批器按整窗的补齐成本选择相邻长度的组合。所有批次的有效输出先写入 GPU 窗口，至多 512 条一次性读回，再散回原输入顺序。准备脚本将新资产安装为 `qwen-embedding-mps-v2{,.pt}`，仅含旧资产的目录继续使用 EMB1。

`QwenStore::ingest` 每 128 条为一个编码窗口，与上一窗追加 WAL 重叠。分词和实体锚点在提交锁外并行计算，按原顺序生成会话上下文。导入末尾同步并合并后台通知。分段轮转、并发写入或要求最新状态的同步读取可提前同步已追加的前缀。超长对话的稠密编码输入保留首尾 token，助手取 256 + 128，用户取 512 + 256。原文及关键词索引保留全文。GGML 的 embedding 物理微批在 Metal 上默认 512，在 CUDA 上默认 2,048，可用 `MEMORYH_EMBED_UBATCH` 覆盖。调用失败时可能已有前缀落盘。要求整批原子性时使用 `QwenStore::apply`。EverOS 的新运行每次最多传入 1,024 条，自动选择上述标准目录中准备完整的 Metal 模型。显式目录优先，将 `MEMORYH_ENCODER_MPS_DIR` 设为空字符串可为新评测选择 CPU 编码器。冻结运行按原清单使用批次大小与后端。

`MEMORYH_DIRECT_THRESHOLD` 默认 2.0，单位是 Yuanbao 的 yes 与 no logit 差。`SearchProfile` 的 `direct_pairs` 和 `scored_pairs` 分别记录实际整题打分对数和总打分对数。

V2 上下文编码按后端和权重精度校验模型标记。升级 V1 库、在 CPU INT8 与 Metal FP16 之间切换、从 BGE 迁入或导入来源未知的向量库时，需要从原文重编码。关闭源库后运行下面的命令，`OUTPUT_PARENT` 指向已存在的输出父目录。工具按事务顺序导入原文、更正和撤回，成功后打印新库目录。应用切换到这个目录即可使用 Qwen。

```sh
cargo run --locked --release --features qwen --example qwen_reindex -- \
  "$SOURCE_STORE" "$OUTPUT_PARENT" target/memoryh-models/qwen \
  target/memoryh-models/yuanbao "$ONNX_RUNTIME_LIB"
```

## Rust 存储引擎

- **内存层**按记录 ID 缓存热原文，用字节预算约束 LRU。批量召回把冷读按段号和偏移排序，读完按请求顺序返回。每个读句柄缓存最多 16 个打开的段文件，Unix 上按偏移直接读取。可通过 `cache_stats()` 查看命中、磁盘读取和淘汰次数。
- **块缓存**可通过 `Store::open_with_block_cache` 从同一 RAM 预算划出一部分。原文 LRU 未命中时，小记录可复用同一段文件的 4 KiB 对齐块，解码后进入原文 LRU。超过 4 KiB 的编码记录走原有精确读取路径。
- **磁盘层**使用 MemoryH 自定义的二进制追加日志。每批操作共用一个修订号，通过长度与 CRC 校验，落盘后才对读操作可见。达到目标段大小后追加到新文件，旧段保留历史版本。
- **封段索引**在小端 Unix 平台为每个封存的 `.mhl` 写入同名 `.mhi`。文件包含本段历史位置、活跃文档元数据、紧凑倒排数组和活跃向量在封存 WAL 中的位置。第三版索引按需读取 FP32 并归一化，旧版索引仍可直接读取。临时文件同步后原子发布。打开时校验源文件身份、修订链及元数据 CRC，映射倒排和向量位置目录。倒排和位置表按 64 KiB 分块，WAL 向量按 128 行分块。首次使用时校验对应校验和。时间戳变化的索引在打开时完整校验。随后恢复内存目录，最后重放活跃 WAL。缺失、损坏或复制到新位置后身份发生变化的索引可从对应 WAL 重建。旧 WAL 继续支持逐事务导出。
- **增量倒排**将活跃段的词频更新保存在可快照的内存层。封段后，新快照引用映射数组。更正与撤回更新文档可见性和实时词频计数，正在查询的旧快照仍读取原版本。 向量块以位图标记活跃行，向量代次和原生 ScaNN 行号通过数字文档号映射回同一读取快照中的记录 ID，常规文档号占 4 字节。
- **记忆版本**由逻辑键和不可复用的记录 ID 标识。更正和撤回要求传入当前记录 ID。用 `get_at` 读取某个修订号的可见版本，用 `get_by_id` 读取保留的历史原文。

多线程写入可用 `Store::open(path, options)?.into_shared()`，将返回的 `SharedStore` 克隆给各线程。`BgeStore` 已支持直接克隆，多个句柄共用编码器和提交队列。每次成功的非空 `apply` 拿到独立修订号，成功返回时该请求已完成磁盘同步，后续读取可见。引擎按入队顺序处理已到达的请求，每组最多 64 个请求、目标 1 MiB，单个大请求独立提交。段文件切换前同步旧段。单写者立即提交，多写者可共享一次同步。可用 `data_syncs()` 读取本次打开库后成功的数据同步次数。[组提交复测](group-commit-results.md)

安装 Rust 1.89 或更高版本，运行 `cargo test --locked`。以下示例展示基本嵌入方式，存储目录的父目录需要已存在。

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
    let coffee = store.retrieve(&[query], &SearchOptions::default(), SearchMethod::Keywords)?;
    println!("{coffee:?}");
    Ok(())
}
```

同一存储目录使用一个独占句柄。本版启动时重放段文件重建内存索引，恢复会截去最后一段中未写完整的事务，并将完整事务校验失败报告为损坏。内存缓存默认 16 MiB，磁盘段目标大小默认 64 MiB，单批编码大小上限 64 MiB。当前测试运行在 macOS。

`Store::apply_with_embeddings` 将记录向量随原文写入同一事务。引擎从日志恢复当前版本的倒排索引和向量，语义树在查询时构建。更正或撤回会更新当前检索候选，旧原文仍可用 `get_by_id` 读取。旧格式段文件可直接打开并构建关键词索引。

`Store` 也接受调用方生成的向量，同一个库使用同一模型的记录与问题向量。`query_variants` 可拆分问题，`Store::search` 接收整题和子问题及其向量，返回关键词、扁平向量、树向量和融合排名。`Store::retrieve` 可直接返回指定路线的 Top K 原文。倒排索引和活跃向量常驻内存，单独计入引擎内存开销。

### Rust 原生中文 BGE

启用 Cargo 的 `bge` 功能后，`BgeStore` 在 Rust 进程中加载中文 BGE。它用 ONNX Runtime 的 CPU 后端推理，使用 512 token 截断、CLS 池化、L2 归一化和原有的中文查询前缀。`apply` 接受原文写入与更正，`retrieve` 接受问题文本并返回最多三条带来源的原文，默认走 BM25 + 扁平向量和子问题向量首位保留。 [评测用的模型快照](https://huggingface.co/Qdrant/bge-small-zh-v1.5/tree/46fbe35fd4374a00fee7de77dfddaeb6dd6a2c59)

应用启动时传入包含 `model_optimized.onnx` 和 `tokenizer.json` 的目录，以及支持 API 24 或更高版本的 ONNX Runtime 动态库路径。模型实例可复用到后续请求中。

在 Apple Silicon 上，`bash scripts/build-onnxruntime-cpu.sh` 会构建 ONNX Runtime 1.32.0 的 CPU 动态库，关闭 1DS 遥测、CoreML 和加速器探测，使用标准错误输出日志。构建需要 `uv` 和 Apple C++ 工具链。默认产物在 `target/ort-cpu/build/Release/libonnxruntime.1.32.0.dylib`。 [ONNX Runtime 1.32.0 源码存档](https://sourceforge.net/projects/onnx-runtime.mirror/files/v1.32.0/)

```rust
use memoryh::{Options, Result};
use memoryh::bge::{BgeSmallZh, BgeStore};

fn main() -> Result<()> {
    let encoder = BgeSmallZh::load(
        "bge-small-zh-v1.5",
        "target/ort-cpu/build/Release/libonnxruntime.1.32.0.dylib",
        2,
    )?;
    let store = BgeStore::open("memoryh-data", Options::default(), encoder)?;
    let hits = store.retrieve("我点拿铁时用什么奶？")?;
    println!("{hits:?}");
    Ok(())
}
```

同一批中文用例可用下列命令核对。Rust 示例直接生成结果。`uv` 命令额外运行 Python FastEmbed 基线，使用同一份模型目录并对比 Top 3、模型初始化和在线查询延迟。

```sh
cargo build --locked --release --features bge --example bge_benchmark
target/release/examples/bge_benchmark "$BGE_MODEL_DIR" "$ONNX_RUNTIME_LIB" 30
uv run --with . --script bge_benchmark.py \
  --model-dir "$BGE_MODEL_DIR" --runtime-library "$ONNX_RUNTIME_LIB" --rounds 30
```

用同一个 Rust 可执行文件比较两套运行库时，传入 `--reference-runtime-library`。这条命令只用 Python 汇总报告，两个检索进程都运行原生 Rust 示例。

```sh
python3 bge_benchmark.py --model-dir "$BGE_MODEL_DIR" \
  --reference-runtime-library "$REFERENCE_ONNX_RUNTIME_LIB" \
  --runtime-library "$ONNX_RUNTIME_LIB" --rounds 100
```

## 运行检索对照

三个检索脚本均支持 `--storage rust`。这条路线由 Python 运行本地 BGE 模型、调用 Rust 和评分，由 Rust 负责写入、分词、BM25、语义树、向量打分、RRF、子问题合并和原文读取。`--storage sqlite` 使用带 FTS5 的 Python，保留原先的对照流程。

```sh
uv run --with . --script benchmark.py --storage rust
uv run --script benchmark.py --storage sqlite
```

### 存储延迟和缓存

延迟测试回放合成用例中 FTS5 + 扁平向量路线返回的 Top 3 原文 ID。它保留更正前后的检索顺序并逐条核对原文，比较真实磁盘文件上的首次回放、引擎冷读和内存热读。[对照结果](storage-results.md)

同一命令也对照了 Rust 原文 LRU 加 4 KiB 块缓存，记录整次读取命中、块命中与读块次数。[块缓存复测](storage-block-results.md)

```sh
uv run --with . --script storage_benchmark.py --rounds 60
```

macOS 上可加 `--uncached-io`，在同一文件系统上测两边启用 `F_NOCACHE` 的冷读。用 `--work-dir` 指定两个临时库共同使用的父目录。[macOS 文件缓存说明](https://developer.apple.com/library/archive/documentation/Performance/Conceptual/FileSystem/Articles/FilePerformance.html)

## LoCoMo 中文评测

```sh
uv run --script locomo_benchmark.py --predictions locomo-predictions.jsonl > locomo-results.md
```

脚本下载并校验固定版本的中文译本。每段对话独立建索引，按发言轮次召回。两条混合路线沿用 BGE、RRF 常数 60、Top 3 和子问题向量首位保留。中文译本没有原型的主题字段，树索引用发言向量递归中位切分成四个叶子。检索阶段只使用问题和对话原文，证据标注用于评分。[LoCoMo 原版](https://github.com/snap-research/locomo) · [中文译本](https://huggingface.co/datasets/justis-xu/memory-eval-zh)

报告按官方发言 ID 口径统计 Evidence Recall@3，并列出可答题和能在三条以内放下全部证据的子集。每题先按官方驱动取三位小数，再按题取平均。本次五路的 9,930 个逐题召回值都与原版评分函数一致。[中文报告](locomo-results.md) · [逐题结果](locomo-predictions.jsonl) · [LoCoMo 评分代码](https://github.com/snap-research/locomo/blob/main/task_eval/evaluation.py#L228-L237)

按原版检索代码在英文数据上本地复跑了 DRAGON。使用发言轮次、首 token 嵌入和点积检索，得到 Evidence Recall@3 **49.25%**、Recall@5 **58.32%**。论文 Table 3 报告的 Top 5 是 **56.7%**，因此这里的 Top 3 来自本地英文复跑。下面的命令会下载两个 DRAGON 编码器。[原版检索代码](https://github.com/snap-research/locomo/blob/main/task_eval/gpt_utils.py#L80-L169) · [原版论文 Table 3](https://aclanthology.org/2024.acl-long.747.pdf#page=7)

```sh
uv run --script locomo_dragon_reference.py
```

AML Cycle 2 文本榜汇总多个数据集的端到端 Answer/Eval 分数。LoCoMo 检索榜中的 Nano-Memory 以会话为 Top 3 单位，MemoryH 本轮以发言为单位。这些分数适合作为背景参照，正式名次需要同一数据、检索单位和评分流程。[AML Cycle 2 官方结果](https://agentmemories.ai/results/cycle-2/) · [AML 评测说明](https://agentmemories.ai/docs) · [Nano-Memory 原论文](https://arxiv.org/html/2604.11628v1)

### Beam 宽度对照

```sh
uv run --script locomo_benchmark.py --beam-sweep \
  --predictions locomo-beam-predictions.jsonl > locomo-beam-results.md
```

Beam 2、3、4 共用同一批中文发言、四叶树、BGE 向量、FTS5、RRF 和 Top 3 规则。报告使用原版的发言级 Evidence Recall@3，并逐条统计叶子剪枝、候选截断、RRF 和子问题合并。 [Beam 结果](locomo-beam-results.md) · [逐题漏召阶段](locomo-beam-predictions.jsonl)

## LongMemEval-S

使用官方英文 cleaned 版，各题独立建立会话索引。检索按官方聚合口径报告 Recall-All 和 nDCG 的 @5、@10。端到端评测覆盖 500 题，使用 Top 5 完整会话、官方 JSON Chain-of-Note 提示词，以及同一个 `gpt-4o-2024-08-06` 快照作答和判分。两条混合路线共用英文 BGE 嵌入和 RRF。 [官方协议](https://github.com/xiaowu0162/LongMemEval#testing-your-system) · [官方 cleaned 数据](https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/tree/98d7416c24c778c2fee6e6f3006e7a073259d48f)

[评测报告](longmemeval-results.md) · [逐题检索结果](longmemeval-predictions.jsonl) · [逐题问答结果](longmemeval-qa-top5.jsonl)

下载 `longmemeval_s_cleaned.json`，并将固定版本的 `src/retrieval/eval_utils.py`、`src/generation/run_generation.py`、`src/evaluation/evaluate_qa.py` 和 `src/evaluation/print_qa_metrics.py` 放在同一评测目录。命令中的 `LME_DIR` 指向该目录。 [固定版本的官方源码](https://github.com/xiaowu0162/LongMemEval/tree/9e0b455f4ef0e2ab8f2e582289761153549043fc)

```sh
uv run --with torch==2.9.1 --with transformers==4.57.6 \
  --script longmemeval_benchmark.py --embed-backend mps \
  --data "$LME_DIR/longmemeval_s_cleaned.json" \
  --official-scorer "$LME_DIR/eval_utils.py" \
  --embedding-cache "$LME_DIR/embedding-cache" \
  --predictions longmemeval-predictions.jsonl \
  --generation-input "$LME_DIR/generation-flat.jsonl"

uv run --script longmemeval_qa.py --official-dir "$LME_DIR" \
  --input "$LME_DIR/generation-flat.jsonl" --top-k 5 --estimate
```

执行 API 问答时，移除 `--estimate`，传入 `--output` 和以美元计的 `--budget`，通过环境变量 `OPENAI_API_KEY` 或 `--key-file` 加载密钥。传入 `--reference "$LME_DIR/longmemeval_s_cleaned.json"` 可运行官方准确率汇总。复用同一个输出文件时，脚本核对提示词后跳过已完成的题。检索脚本的 `--reuse --generation-method` 可从逐题排名导出其他路线的作答输入。报告使用 Apple MPS，共用 BGE 的原版权重。

### 使用当前 QwenStore 跑 LongMemEval-S

以下命令用固定版本的英文 cleaned 数据逐题建库。Rust 检索进程只收到问题、提问日期、会话日期和用户发言，使用中性位置编号。没有用户文本的会话保留原始位置，存储为空检索键。QwenStore 使用默认召回和重排设置，每题显式取 Top 5。作答端再根据这五个位置读取双方发言的完整会话。

```sh
RUN_DIR=target/lme-qwen-main
uv run --script longmemeval_qwen.py --data "$LME_DIR/longmemeval_s_cleaned.json" \
  --official-dir "$LME_DIR" --out "$RUN_DIR"
```

可在另一个终端使用同一输出目录启动作答和判分。每当检索完成一题，脚本就复用上次的官方 generation 和 judge 提示词，用 `gpt-4o-2024-08-06` 作答和判分。API 密钥可从 `OPENAI_API_KEY` 或 `--key-file` 加载。检索、作答和判分各自保存逐题检查点，同一配置可重新启动。500 题全部完成后输出 `generation.jsonl`、`qa-top5.jsonl` 并运行官方准确率汇总。示例中的费用上限单位为美元。

```sh
uv run --script longmemeval_qwen.py --data "$LME_DIR/longmemeval_s_cleaned.json" \
  --official-dir "$LME_DIR" --out "$RUN_DIR" --follow-qa --budget 45
python3 scripts/longmemeval-progress.py --out "$RUN_DIR" --port 8765
```

最后一条命令可在独立终端启动本机进度页，地址为 `http://127.0.0.1:8765/`。页面读取实际完成的题数，每三秒刷新；检索 Recall-All@5 跳过拒答题，端到端 QA 包含全部拒答题。运行中显示已判题准确率和分母。

### LongMemEval-V2 Small

Web 的 240 题与 Enterprise 的 211 题各自共享 100 条按官方顺序写入的轨迹。适配器将每个页面状态作为一条记忆，用问题文本检索五个状态，将命中状态的原始文本片段和截图交给统一的 Qwen3.5-9B 作答模型。题图由官方评测程序传给作答模型。查询计时、提示词、输出解析、逐题判分和双环境汇总使用上游实现。[官方评测代码](https://github.com/xiaowu0162/LongMemEval-V2/tree/2cc8c540bdb87fe6761629b585e727e1c4704520/evaluation)

将上述版本的仓库放在 `target/lme-v2/official`，按其说明下载、准备和校验 `target/lme-v2/data`。运行环境需要上游依赖，作答端点支持图像输入和 OpenAI 兼容接口。通过 `READER_BASE_URL`、`READER_MODEL`、`MEMORYH_READER_CONFIG` 分别指定端点、模型 ID 和实际精度说明。远程作答端点有独立凭据时使用 `MEMORYH_READER_API_KEY`。语义判分使用 `OPENAI_API_KEY` 对应的 GPT-5.2 服务。

```sh
for domain in web enterprise; do
  python longmemeval_v2.py run "$domain" || exit 1
done
python longmemeval_v2.py compare
```

每次查询保留官方计时和证据，每道题的作答与判分独立落盘。可以先运行 `index` 或 `retrieve`，之后同配置的 `run` 复用已完成的记录。两组题全部通过校验后，`compare` 计算官方 LAFS Gain，刷新榜单快照并给出本地对照名次。

### LoCoMo 英文评测与 M4 GPU 重排

评测选取 LoCoMo 的 1,540 道英文题（类别 1–4），使用固定版本的 Mem0 作答与判分脚本。MemoryH 默认召回最多 128 条向量候选和 32 条关键词候选，GPT-5 每题最多接收 200 条原文。逐题记录实际作答输入 token、检索耗时与重排设备。进度页按相同题号对比 Mem0 公开的逐题结果。

在 Apple Silicon 上，先准备 Yuanbao 的原生 Metal 打分进程与 FP16 权重。Rust 端沿用 CPU 路径的分词、补齐和排序逻辑，仅将 Yuanbao 打分交给 GPU。GPU 运行依赖准备时使用的 LibTorch 动态库。检索和判分命令可在两个终端独立运行，判分使用环境变量 `OPENAI_API_KEY`。

```sh
uv run scripts/prepare-yuanbao-mps.py target/yuanbao-mps
uv run scripts/locomo-compare.py retrieve --reranker mps --vector-limit 128 --keyword-limit 32
uv run scripts/locomo-compare.py grade
python3 scripts/longmemeval-progress.py --out target/lme-qwen-main --port 8765
```

本机进度页位于 `http://127.0.0.1:8765/`。CPU 对照可显式指定 `--reranker cpu`。检查点位于 `target/locomo-compare/`，续跑会复用已完成的题目。

### LongMemEval-S 与 EverOS 对照

本轮使用 EverOS 固定版本指定的原版 500 题，每题独立建库，保留双方发言及会话日期。MemoryH 取 128 条向量候选和 32 条关键词候选，在不超过 19,999 条向量时精确检索，Yuanbao 重排后返回最多 20 条发言。本地使用一个常驻原生进程，共享编码器池和 Metal 重排模型。每题切换到独立空库，写完后检索，保存结果后才开始下一题。云端作答与判分可以同时进行。

作答模型为 GPT-5.6 Terra（`xhigh`，API 默认温度 1），裁判为 GPT-4o-mini（温度 0，单次判分）。EverOS 的 94.0% 使用 Gemini 3.6 Flash（温度 0）读取最多 20 个 episode。照用上游提示词时，说话人别名中包含题号，30 道不可作答题的题号含 `_abs`。检索阶段只接收日期、发言和问题。[EverOS 配置](https://github.com/EverMind-AI/EverOS/blob/d2b74780a443c6d7304ca9aa1bfdf36fdc6d7c9b/benchmarks/configs/longmemeval.toml)

通过本机文件 `~/.config/memoryh/longmemeval-api-key` 提供可调用两个模型的 OpenAI API 密钥。准备好 Metal 重排模型后，分别启动评测和进度页。

```sh
export MEMORYH_EVEROS_OUT="$PWD/target/lme-s-everos-resident"
uv run scripts/prepare-yuanbao-mps.py target/qwen-embedding-mps --embedding
uv run scripts/prepare-yuanbao-mps.py target/yuanbao-mps-sdpa
python3 scripts/longmemeval-everos-retrieve.py --prepare-only
python3 scripts/longmemeval-everos-supervise.py
```

```sh
export MEMORYH_EVEROS_OUT="$PWD/target/lme-s-everos-resident"
python3 scripts/longmemeval-progress.py --out target/lme-qwen-main --port 8766
```

[本机实时进度](http://127.0.0.1:8766/everos) 显示正在处理的题目、已判样本量、清点降级次数和官宣参照。评测与进度页的默认目录均为 `target/lme-s-everos-resident/`。`--prepare-only` 校验输入并冻结检索程序和参数，同时记录模型与本机推理库的 SHA-256。正式评测复用该二进制并检查这些指纹。模型启动耗时单独记录，逐题建库计时从切换库开始。旧的逐题启动版本可用其冻结配置中记录的代码版本续跑。查看历史 r2 可在进度页启动命令后加 `--everos-out target/lme-s-everos-20261128-r2`。首次运行会校验并复用已有的原始数据与上游评测代码。新运行每个事务最多导入 128 条，拆题模型开启 4 个槽位和提示词缓存。清点阶段达到预算时保留已核实的原话。收齐 500 道判分后生成 `report.md`。

### M4 本机推理对照

在 16 GB 的 Apple M4 上，用同一版本的 EverOS 适配器、本地 2B 拆问服务与 Top 20，逐题重建三份各 495 条发言的 LongMemEval-S 历史。选题为原始数组下标 18、39、76，每个版本每题运行一次。基线为 `08572cc` 的 CPU INT8 编码和 Metal eager 重排，新路径启用 Metal FP16 编码、流式写入、SDPA 和候选剪枝。下表为三题中位数，模型启动另计。

| 指标 | 基线 | 新路径 |
| --- | ---: | ---: |
| 建库 | 99.24 s | 63.58 s |
| Yuanbao 打分 | 25.75 s | 9.08 s |
| 完整检索（含拆问和清点） | 34.15 s | 17.23 s |
| 每题打分对数 | 161 | 80 |
| Top 20 找齐全部标注来源会话 | 3/3 | 3/3 |

这组三题的建库与重排均高于预期的 8–15 s、2–4 s。证据指标只核对来源会话，本轮未调用云端作答或判分。

另用三条带明确答案的中英文事实测试默认阈值。三个单问都将正确原文排第一，拆问耗时为零。在三条发言的小库上重复查询同一中文问题，完整检索为 220 ms，其中编码 29 ms、Yuanbao 191 ms。在 495 条发言的库上，缺乏支持证据的单问触发了 2B 回退，前后合计只打了 80 对。

中文 21 道回归题全部在 Top 3 找齐标注证据，Top 1 命中 18/21。更正后的 17 题重开复查，返回记录与顺序一致。另一个含日期和清点的五题证据集在 Top 5 找齐 5/5，在 Top 3 找齐 4/5。

另将 LoCoMo Q7、Q23 合为一个双问，在同一份 CPU 编码的既有库上对照。基线的拆问结果只保留整题，新路径从题面恢复两个独立问句。四条标注原文在候选池的覆盖从 2/4 升到 4/4，但两个版本的最终 Top 5 都是 0/4。随后在 Apple M4 上用 Q8_0 编码重建同段 419 轮原文，关闭派生视图以单测排序。加入子问保底后，四条标注都进入候选池，Top 5 命中一条，找到 Melanie 读过《夏洛特的网》的原话 `session_6_c9`。本轮共重排 56 对。Caroline 的两条标注没有进入对应子问的 16 条打分范围。

### 固定形状 Metal 编码复测

在同一台 16 GB M4 上对照 EMB1 与 EMB2。两端使用相同的 FP16 权重、V2 上下文文本和逐题空库。选用上述三份各 495 条的历史，各组原始正文约 10.4 万到 10.7 万个 token。常驻进程一次收到整题的 495 条，计时包括分词、编码和 WAL 提交，派生视图关闭。每个配置每题运行一次。

| 耗时（秒） | EMB1 | EMB2 |
| --- | ---: | ---: |
| 进程启动到 ready，含模型加载 | 5.47 | 70.60 |
| 第 18 组建库 | 68.70 | 68.86 |
| 第 39 组建库 | 74.92 | 72.34 |
| 第 76 组建库 | 74.82 | 70.14 |
| 三组建库中位数 | 74.82 | 70.14 |

在这三组输入上，只用 8 个宽度档的初版建库中位数为 92.17 秒。细化高频宽度、按补齐成本分批后，中位数比 EMB1 缩短约 6.2%，仍高于 20–28 秒的预估。冷启动需另计预热成本。单测模型前向时，宽度 256、512、1,024 在每批 4,096 token 下分别达到 2,009、1,887、1,680 token/s。将行数翻倍至每批 8,192 token 后分别为 1,901、1,829、1,522 token/s，默认预算据此保留 4,096。另用 77 条打乱长度顺序的文本在真实 EMB1、EMB2 worker 上逐行对齐比较，最小余弦相似度为 0.9999958，最大单维绝对差为 0.000464。可在保有旧 worker 的机器上复跑同一校验，`OLD_EMBEDDING_DIR` 指向仅含 EMB1 资产的目录。

```sh
MEMORYH_TEST_EMB1_DIR="$OLD_EMBEDDING_DIR" \
MEMORYH_TEST_EMB2_DIR="$PWD/target/qwen-embedding-mps" \
cargo test --locked --release --features qwen --lib grouped_metal_matches_legacy -- --ignored --nocapture
```

### ggml-metal 实测

在同一台 16 GB M4 上，用相同 FP16 原始权重对照。建库沿用上表的三组 LongMemEval-S 历史，各 495 条。两次分别启动常驻进程，每次顺序写入三个空库，计时包含分词、上下文编码和 WAL 提交。进程启动计时包含两个模型和首次打开库，系统文件缓存未清空。

| 指标 | TorchScript | ggml-metal |
| --- | ---: | ---: |
| 常驻进程启动到 ready | 70.60 s | 7.63 s、3.51 s |
| 三组建库中位数 | 70.14 s | 42.49 s、58.41 s |
| 每题 80 对 Yuanbao 打分中位数 | 10.70 s | 4.72 s |

重排取每组历史前 80 条原文和该组真实问题，按同一提示词分词、截断并按长度排序后发送给常驻 worker，计时从发送前缀到取得全部分数。三组共 240 对，`yes−no` 分数的最大绝对差为 0.022，正负判断全部一致。77 条不同长度文本与旧 FP16 编码器逐行对照，最低余弦相似度为 0.999995，最大单维绝对差为 0.000639。

LongMemEval-S 500 道题中有 111 道通过快路径规则，旧规则为 47 道。单会话用户事实类从 26/70 增至 54/70。这是调用重排器前的准入数，低分题仍会回退。定向复测中，三条人物链原文和两条时间线原文均保留，追问耗时为零。另一个缺失第二跳来源的用例仍执行追索，新增两条候选。

### Q8_0 与跨会话时间线实测

在 16 GB M4 上用相同输入分别预热并测三次，128 条原文编码的中位耗时从 12.66 秒变为 12.37 秒，与 FP16 基线逐行比较的最低余弦相似度为 0.99908。96 个 Yuanbao 文档的重排中位耗时从 10.29 秒降到 7.69 秒，前十名的成员全部一致。两个 GGUF 权重文件合计从 2.40 GB 降到 1.28 GB。

用 LongMemEval-S 第 203 号样本（从零编号）的 409 轮原话分别重建两个空库。FP16 基线与启用动态聚合的 Q8_0 各跑一遍，建库分别为 42.20 和 43.24 秒，后台追平分别为 110.54 和 106.46 秒。旁库 WAL 事务从 42 次降到 7 次，摘要写入从 44 条增至 94 条。追平后连续查询五次，召回阶段中位数从 0.52 毫秒变为 0.82 毫秒，首查从 12.50 毫秒降到 7.43 毫秒。两组 Top 20 都找回了两条标注原话中的一条。

同一份 409 轮历史中，205 条助手回复共 91,325 个正文 token，119 条超过 384 tokens。保留长回复首尾后，双方正文从 105,871 降到约 82,318 tokens，减少 22.2%（未计会话锚点与分隔符）。关闭旁路、使用单编码器实例，两个版本依次各重建一个空库，旧版耗时 60.60 秒，本轮为 35.88 秒。另用 130 条完全相同的输入单测物理微批，512 和 2,048 两档热运行都约 9.05 秒，逐行最低余弦相似度为 0.999999。

启用旁路后，以同机旧版本再作对照，409 轮建库从 60.67 秒降至 36.71 秒，后台追平从 144.84 秒降至 114.76 秒。22 次首轮请求和 19 次完整抽取合计 41 次，旧版也是 41 次。输入从 63,976 降至 45,541 tokens，生成量从 4,608 变为 4,607 tokens。新旧旁库分别写入 88 和 94 条摘要，覆盖 39 和 41 个会话，引用 74 和 67 条不同原话。新库中有 49 条摘要逐字取自所引原话。

在追平的同一座新库上，两次相机型号查询都只打分 32 对，端到端为 1.99 和 1.98 秒。旧版打分 80 对，为 5.12 和 5.30 秒。含相机型号的原话在两版中均排第四。官方跨期题两版的 Top 20 均命中 2 条标注中的 1 条，缺乏证据的查询继续打分尾部候选。45 会话用例两次独立进程首查组卡分别为 0.31 和 0.70 毫秒，混合历史中首次相机查询的组卡为 3.35 毫秒。

另一组 45 会话饮食偏好用例启用了真实抽取、编码和重排。以 6 月为界查询，混合模式只用一个槽位就覆盖当时有效的全部 44 条原话。撤回其中一条、暂停后台追平后，同一查询覆盖 43 条，严格模式的结果逐条与原文一致。

### 去除规则视图后的热路径复测

在 16 GB M4 上，以本地 `main` 的 `84951b6` 为基线。两版均使用 Q8_0 编码与重排、四槽本地 Qwen3.5-2B，对同一份 409 条原文及已追平的 L1 快照执行查询。每题运行两次，表中取第二次，Top K 为 20。

| 查询 | 端到端（基线 → 本版） | Yuanbao（基线 → 本版） | 打分对数 | Top 20 证据 |
| --- | ---: | ---: | ---: | --- |
| 跨会话日期题 | 11.95 → 4.18 s | 10.63 → 2.88 s | 159 → 56 | 两版均命中两条标注原话 |
| 相机型号，Planner 判为 Inventory | 36.20 → 24.56 s | 4.36 → 1.71 s | 80 → 24 | 两版均找回含型号的原话 |

本版复合题的整题与两个子问共用一次首跳提交。对照包含候选上限变化，只能反映整条路径的收益。相机题的清点阶段从 30.00 秒降到 21.61 秒。独立模型校验对三个问题与三份中英文、长短不同的文档逐对比较，合批与分开提交的 Yuanbao 分差均小于 0.025。

用同一份历史从空目录重建，基线写入 47.75 秒，旁库在写入完成后 110.85 秒追平。本版两次写入为 34.81、43.19 秒，追平为 115.45、124.08 秒。两次都发送 31 个蒸馏请求，基线为 41 个。最后一次按协议计数为 11 个紧凑抽取、16 个带行号的完整元组抽取、4 个独立完整抽取。生成 token 从 4,630 增至 4,922，摘要从 88 条增至 103 条。请求减少，追平用时仍有回退。两版的 409 条落盘原文均逐条核对，最终重建库也找回了日期题的两条标注原话。


### 跨平台 Adapter 与联合引用复测

Apple M4、Q8_0 编码与重排、四槽本地 Qwen3.5-2B。在 LongMemEval-S 第 203 题的同一份 409 轮历史上，从空库导入到修订 4，按实际 HTTP 请求计数。追平从写入结束计到持久化游标到达该修订。本次为一次独立重建。

| 指标 | 较早基线 | 改动前 `bf57223` | 本次 |
| --- | ---: | ---: | ---: |
| 写入 409 轮 | 47.75 s | 43.19 s | 34.85 s |
| 后台追平 | 110.85 s | 124.08 s | 54.41 s |
| 蒸馏请求 | 41 | 31 | 17 |
| 落盘摘要 | 88 | 103 | 114 |

本次的 17 次请求包含 15 次编号抽取、2 次独立补抽。409 条原文逐条相同。日期题 Top 20 找回两条标注原话 `D7:0`、`D29:2`，端到端 4.87 秒，其中 56 对 Yuanbao 重排耗时 3.31 秒。

在同一个已追平的库上重开查询进程，一次运行的两道相机清点题都抽出了含 `Canon rangefinder camera` 的原话 `D12:0`。两次均无整块跳过、超时或整题降级。问相机型号时，清点 6.27 秒，整题 10.18 秒。问拥有哪些相机时，清点 5.18 秒，整题 7.38 秒。这是逐句在线抽取的基线。

同一份 409 轮旧库补建实体和事件原子项后，在 Apple M4 上重开查询进程，按同样的提问日期、Top 20 交错复测，每题三次。表中快照清点及整题耗时取中位数。六次都找回了 `D12:0` 的 `Canon rangefinder camera`，在线抽取均为 0 条。

| 相机问题 | 原清点耗时 | 快照清点耗时 | 快照覆盖原话 | 整题耗时 |
| --- | ---: | ---: | ---: | ---: |
| 型号 | 6.27 s | 0.038 ms | 21 | 6.43 s |
| 拥有哪些相机 | 5.18 s | 0.036 ms | 18 | 6.72 s |

本轮旧库首次后台回填约 21 分钟，期间还有其他模型验证共享 GPU。查询计时期间推理服务独占，六次清点最慢 0.109 ms。整题耗时包含拆问、召回和重排，两题均从 24 条级联至 64 条整题打分。另在该库的副本新增一条购买富士相机的原话后立即查询，旁库仍在修订 4，17 条候选复用快照，仅新原话进入在线抽取。清点用时 1.10 秒，同时找回了旧 Canon 与新 Fujifilm。

#### 原子项回填与清点早停复测

在同一台 M4 上，分别用 `c03926a` 和本次改动的 release 构建查询同一份已追平快照，再用新构建查询重新回填的快照。三组共用同一推理服务。每组重开查询进程，两题交错各跑三次，Top 20，表内时间均为中位数。

| 相机问题 | 旧代码、旧快照 | 新代码、旧快照 | 新代码、新快照 | 新快照清点耗时 |
| --- | ---: | ---: | ---: | ---: |
| 型号 | 8.38 s | 2.76 s | 2.80 s | 0.035 ms |
| 拥有哪些相机 | 8.53 s | 2.64 s | 2.65 s | 0.037 ms |

整题重排均由 64 对降到 24 对。18 次查询均返回 20 条原话，均从快照找回 `D12:0` 的 Canon，在线抽取为零。新快照还找回了 `D12:10` 中用户明确提及的自有 Canon QL17。仅在 `D12:4` 的比较请求中出现的 Canon 7 和 7s 均未计入。对新快照副本追加富士相机后立即查询，16 条候选复用快照，只有新原话进入在线抽取。清点耗时 0.894 秒，同时找回了 Canon 和 Fujifilm X100VI。

从同一份只有摘要的旧库副本后台追平至修订 4，用时 18 分 01 秒，旧版历史记录为 21 分 07 秒。两次回填期间均有其他验证共享 GPU。逐条核对后，409 条原文完全相同，新快照的每条原子项都能对应所属窗口、原文和逐字引文。样本验证覆盖这两道相机题，未测全库原子项召回率和 H20 耗时。

在这 409 轮中，Rust 预筛从 5,711 个助手片段中跳过了 1,260 个，占片段数的 22.1%，占片段正文字节的 1.2%。用户之外的具名人物也可能有物品或待办，因此无第二人称的句子不能全部删除。把旧快照的 354 条原子项以相同字段值和来源号重新序列化，用本地 Qwen 分词器计数，JSON 对象为 10,895 个 token，紧凑元组为 7,353 个，减少 32.5%。该计数只衡量输出格式。

使用同一组 GGUF 对照新 C ABI 与原管道程序，11 条编码的最低余弦相似度为 1.000000000，10 对重排的最大 log-odds 绝对差为 0.006602。输入覆盖编码上限 2,048 token 和重排上限 512 token。可用 `python3 scripts/tests/ggml-parity.py <原生模型目录> <原管道程序>` 复查。

Linux ARM64 虚拟机中，单查询在 19,999 × 1,024 个 FP32 坐标上连续测 12 次，NEON 点积扫描中位数为 1.955 ms，最快 1.532 ms。这组数据只覆盖点积内核。H20 真机耗时未采集。

### 封段恢复与内存实测

以下为旧 FP32 封段格式的历史数据。同一台 M4 上，每条合成记录包含一个确定性生成的独立 1,024 维 FP32 向量。每 256 条提交一个事务，WAL 段上限 16 MiB。在独立进程交替测试完整 WAL 重放和快照打开，各三次。计时覆盖存储索引恢复，六次重开均校验修订数和同一 BM25 查询的 Top 10 顺序。未清空系统文件缓存。基准不加载推理模型，也不启动 ScaNN 训练。

| 记录数 | WAL 重开中位数 | 快照重开中位数 | WAL 进程内存占用 | 快照进程内存占用 |
| ---: | ---: | ---: | ---: | ---: |
| 100,000 | 394 ms | 161 ms | 703 MiB | 318 MiB |
| 1,000,000 | 8.34 s | 4.27 s | 6.68 GiB | 2.78 GiB |

内存列为 BM25 查询后 macOS `ri_phys_footprint` 的中位数，包含压缩的进程私有内存。百万条测试中，WAL 与快照的 RSS 中位数分别为 1.68 GiB、2.79 GiB。快照三次重开用时 2.00–8.65 s。该库的 WAL 共 4.18 GB，封段索引额外使用 4.25 GB 磁盘。

```sh
MEMORYH_BENCH_ROWS=1000000 cargo test --locked --release --features qwen --lib \
  benchmark_checkpoint_open -- --ignored --nocapture
```

在同一座第三版快照上，用两个独立 release 进程强制比较百万行、1,024 维的精确召回，Top 16 的全部 ID 和顺序一致。下表列出同一问题预热一次后连续三次查询的中位数。稠密基线使用归一化 FP32 和 Accelerate，SQ8 使用 ARM 点积并对可能入选的原始向量复算。16 GB 机器上的内存压力会影响这一对照。大库默认使用的 ScaNN 分区查询需另测。

| 百万行精确扫描 | 常驻向量数据 | 热查询中位数 | macOS 进程内存占用 |
| --- | ---: | ---: | ---: |
| FP32 | 4.096 GB | 558.52 ms | 6.53 GB |
| SQ8 与逐行量化参数 | 1.048 GB | 28.61 ms | 3.47 GB |

向量列只计算坐标和量化参数。WAL 保留 4.176 GB，封段索引额外占 0.181 GB。外接盘上的一次独立打开耗时 15.56 秒，执行一次 BM25 检索后 RSS 为 2.41 GiB。首次准备 SQ8 码另计 2.19 秒。使用 `benchmark_checkpoint_open` 的 `build` 阶段保留测试目录后，可在相同目录分别运行两种扫描。

```sh
export MEMORYH_CHECKPOINT_BENCH_DIR="$(mktemp -d)"
MEMORYH_CHECKPOINT_BENCH_PHASE=build MEMORYH_BENCH_ROWS=1000000 \
  cargo test --locked --release --features qwen --lib benchmark_checkpoint_open -- --ignored --nocapture
for mode in dense sq8; do
  MEMORYH_BENCH_VECTOR_MODE="$mode" cargo test --locked --release --features qwen --lib \
    benchmark_wal_vector_search -- --ignored --nocapture
done
```

## 实验方法

- **FTS5** 将中文切成重叠双字，将字母数字串保留为整体。查询用同样的方式生成词项，由 SQLite BM25 排序。同一个查询文本的 FTS5 候选由扁平与树路线共用。[SQLite FTS5](https://sqlite.org/fts5.html)
- **扁平向量和语义二叉树** 共用 BGE 中文嵌入。扁平路线逐条比较所有有效原文。树路线先用节点向量导航，每层保留两个候选分支，再比较访问到的叶子中的原文。原文按 `memory_key` 的主题前缀归档，节点向量由当前有效原文计算。[BGE 中文模型](https://huggingface.co/BAAI/bge-small-zh-v1.5)
- **整题对照** 用完整问题查询 FTS5，对每条向量候选取整题和各分句余弦相似度的最大值，最后统一做一次 RRF。**子问题检索** 根据题面标点和「另外」「以及」等连接词拆分。各子问题分别跑 FTS5、向量召回和 RRF，再按题面顺序从各自的 RRF 排名轮流取一条尚未入选的原文。**向量优先** 在同一轮流补位规则之前，先按题面顺序为各子问题保留向量排名第 1 的原文，重复原文只占一个名额。每种方法都受 `K` 个名额限制，单一问题复用整题检索结果。[RRF 论文](https://doi.org/10.1145/1571941.1572114)
- **更正** 在一个 SQLite 事务中保留旧原文、停用旧版本、更新 FTS5，并写入带新出处的更正。语义树按同一个有效版本集合生成快照。报告检查新旧原文在各时点是否正确出现。旧文在 SQLite 中可查，当前召回候选使用有效版本。
- **指标** 每种方法最终各返回最多 `K` 条，默认 `K=3`。各次 RRF 的常数均为 60，每次融合的每个排序通道最多提供 `3K` 条候选。全证据命中要求找齐该题标注的全部原文，且结果里没有当时不可见的版本。报告列出整题和子问题的排名，以及最终召回原文和出处。

上述 Python 检索基线使用内存 SQLite 和固定的分叉，评估原文召回和需逐条打分的原文量。实际耗时还受节点导航、索引维护和语料规模影响。分叉自动生成、动态重平衡和真实对话上的表现有待验证。
