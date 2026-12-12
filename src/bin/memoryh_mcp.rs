//! Model Context Protocol (MCP) stdio server for MemoryH.
//!
//! Speaks newline-delimited JSON-RPC 2.0 over stdin/stdout (diagnostics go to
//! stderr only). Runs out of the box in zero-model `Store` mode (`--features mcp`),
//! and optionally boots full `MemoryEngine` mode when compiled with
//! `--features mcp,engine` and model paths are supplied.

use std::env;
use std::io::{self, BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use memoryh::{
    CompactionStats, Memory, MemoryFilter, MemoryMeta, Mutation, Options, Query, Record,
    SearchMethod, SearchOptions, SharedStore, Store, VectorStorage, Version,
};
use serde_json::{Map, Value, json};

const SERVER_NAME: &str = "memoryh-mcp";
const SERVER_VERSION: &str = env!("CARGO_PKG_VERSION");
const SUPPORTED_PROTOCOLS: &[&str] = &["2025-06-18", "2025-03-26", "2024-11-05"];
const DEFAULT_PROTOCOL: &str = "2025-03-26";

static ID_SEQ: AtomicU64 = AtomicU64::new(1);

struct Config {
    dir: PathBuf,
    options: Options,
    default_namespace: Option<String>,
    #[cfg(feature = "engine")]
    encoder_dir: Option<PathBuf>,
    #[cfg(feature = "engine")]
    reranker_dir: Option<PathBuf>,
    #[cfg(feature = "engine")]
    ort_lib: Option<PathBuf>,
    #[cfg(feature = "engine")]
    threads: usize,
}

impl Config {
    fn from_args<I: IntoIterator<Item = String>>(args: I) -> Result<Option<Self>, String> {
        let mut dir = env::var_os("MEMORYH_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from("memoryh-data"));
        let mut options = Options::default();
        if let Ok(mode) = env::var("MEMORYH_VECTOR_STORAGE") {
            options.vector_storage = parse_vector_storage(&mode)?;
        }
        let mut default_namespace = env::var("MEMORYH_NAMESPACE")
            .ok()
            .filter(|s| !s.is_empty());

        #[cfg(feature = "engine")]
        let mut encoder_dir = env::var_os("MEMORYH_ENCODER_DIR").map(PathBuf::from);
        #[cfg(feature = "engine")]
        let mut reranker_dir = env::var_os("MEMORYH_RERANKER_DIR").map(PathBuf::from);
        #[cfg(feature = "engine")]
        let mut ort_lib = env::var_os("ONNX_RUNTIME_LIB").map(PathBuf::from);
        #[cfg(feature = "engine")]
        let mut threads: usize = 4;

        let mut iter = args.into_iter().skip(1);
        while let Some(arg) = iter.next() {
            match arg.as_str() {
                "-h" | "--help" => {
                    print_help();
                    return Ok(None);
                }
                "-V" | "--version" => {
                    eprintln!("{SERVER_NAME} {SERVER_VERSION}");
                    return Ok(None);
                }
                "--dir" => {
                    dir = PathBuf::from(next_value(&mut iter, "--dir")?);
                }
                "--compact-vectors" => {
                    options.vector_storage = VectorStorage::CompactSq8;
                }
                "--segment-mb" => {
                    let mb: u64 = next_value(&mut iter, "--segment-mb")?
                        .parse()
                        .map_err(|_| "--segment-mb must be a positive integer".to_owned())?;
                    if mb == 0 {
                        return Err("--segment-mb must be positive".into());
                    }
                    options.segment_bytes = mb * 1024 * 1024;
                }
                "--cache-mb" => {
                    let mb: usize = next_value(&mut iter, "--cache-mb")?
                        .parse()
                        .map_err(|_| "--cache-mb must be a non-negative integer".to_owned())?;
                    options.cache_bytes = mb * 1024 * 1024;
                }
                "--namespace" => {
                    let ns = next_value(&mut iter, "--namespace")?;
                    if ns.is_empty() {
                        return Err("--namespace must be non-empty".into());
                    }
                    default_namespace = Some(ns);
                }
                #[cfg(feature = "engine")]
                "--encoder-dir" => {
                    encoder_dir = Some(PathBuf::from(next_value(&mut iter, "--encoder-dir")?));
                }
                #[cfg(feature = "engine")]
                "--reranker-dir" => {
                    reranker_dir = Some(PathBuf::from(next_value(&mut iter, "--reranker-dir")?));
                }
                #[cfg(feature = "engine")]
                "--ort-lib" => {
                    ort_lib = Some(PathBuf::from(next_value(&mut iter, "--ort-lib")?));
                }
                #[cfg(feature = "engine")]
                "--threads" => {
                    threads = next_value(&mut iter, "--threads")?
                        .parse()
                        .map_err(|_| "--threads must be a positive integer".to_owned())?;
                    if threads == 0 {
                        return Err("--threads must be positive".into());
                    }
                }
                other => {
                    return Err(format!("unknown argument: {other} (run with --help)"));
                }
            }
        }

        Ok(Some(Self {
            dir,
            options,
            default_namespace,
            #[cfg(feature = "engine")]
            encoder_dir,
            #[cfg(feature = "engine")]
            reranker_dir,
            #[cfg(feature = "engine")]
            ort_lib,
            #[cfg(feature = "engine")]
            threads,
        }))
    }
}

fn next_value(iter: &mut impl Iterator<Item = String>, flag: &str) -> Result<String, String> {
    iter.next()
        .ok_or_else(|| format!("{flag} requires a value"))
}

fn parse_vector_storage(raw: &str) -> Result<VectorStorage, String> {
    if raw.trim().is_empty() {
        return Ok(VectorStorage::Fp32);
    }
    raw.parse()
        .map_err(|e| format!("MEMORYH_VECTOR_STORAGE: {e}"))
}

fn print_help() {
    eprintln!(
        "\
{SERVER_NAME} {SERVER_VERSION} — Model Context Protocol (MCP) stdio server for MemoryH

Usage:
  {SERVER_NAME} [OPTIONS]

Options:
  --dir <PATH>           MemoryH directory (env: MEMORYH_DIR, default: ./memoryh-data)
  --compact-vectors      Persist dense vectors in CompactSq8 format (~4x smaller)
                         (env: MEMORYH_VECTOR_STORAGE=compact_sq8)
  --segment-mb <N>       Target WAL segment size in MiB (default: 64)
  --cache-mb <N>         RAM record cache budget in MiB (default: 16)
  --namespace <NS>       Default namespace when omitted by tool calls (env: MEMORYH_NAMESPACE)"
    );
    #[cfg(feature = "engine")]
    eprintln!(
        "\
  --encoder-dir <DIR>    Qwen embedding model directory (env: MEMORYH_ENCODER_DIR)
  --reranker-dir <DIR>   Yuanbao/MiniLM reranker directory (env: MEMORYH_RERANKER_DIR)
  --ort-lib <PATH>       ONNX Runtime shared library path (env: ONNX_RUNTIME_LIB)
  --threads <N>          Inference threads (default: 4)"
    );
    eprintln!(
        "\
  -h, --help             Print this help message
  -V, --version          Print version"
    );
}

enum Backend {
    Store(SharedStore),
    #[cfg(feature = "engine")]
    Engine(memoryh::engine::MemoryEngine),
}

impl Backend {
    fn open(config: &Config) -> memoryh::Result<Self> {
        #[cfg(feature = "engine")]
        if let (Some(enc), Some(rerank)) = (&config.encoder_dir, &config.reranker_dir) {
            let ort = config
                .ort_lib
                .clone()
                .unwrap_or_else(|| PathBuf::from("libonnxruntime.so"));
            let models =
                memoryh::engine::EngineModels::load(enc, rerank, &ort, config.threads)?;
            let engine = memoryh::engine::MemoryEngine::open(
                &config.dir,
                config.options.clone(),
                models,
            )?;
            return Ok(Self::Engine(engine));
        }
        let store = Store::open(&config.dir, config.options.clone())?.into_shared();
        Ok(Self::Store(store))
    }

    fn mode_name(&self) -> &'static str {
        match self {
            Self::Store(_) => "store",
            #[cfg(feature = "engine")]
            Self::Engine(_) => "engine",
        }
    }

    fn revision(&self) -> memoryh::Result<u64> {
        match self {
            Self::Store(s) => s.revision(),
            #[cfg(feature = "engine")]
            Self::Engine(e) => e.revision(),
        }
    }

    fn apply(&self, mutations: &[Mutation]) -> memoryh::Result<u64> {
        match self {
            Self::Store(s) => s.apply(mutations),
            #[cfg(feature = "engine")]
            Self::Engine(e) => e.apply(mutations),
        }
    }

    fn get(&self, key: &str) -> memoryh::Result<Option<Record>> {
        match self {
            Self::Store(s) => s.get(key),
            #[cfg(feature = "engine")]
            Self::Engine(e) => e.get(key),
        }
    }

    fn get_at(&self, key: &str, revision: u64) -> memoryh::Result<Option<Record>> {
        match self {
            Self::Store(s) => s.get_at(key, revision),
            #[cfg(feature = "engine")]
            Self::Engine(e) => e.get_at(key, revision),
        }
    }

    fn get_by_id(&self, id: &str) -> memoryh::Result<Option<Record>> {
        match self {
            Self::Store(s) => s.get_by_id(id),
            #[cfg(feature = "engine")]
            Self::Engine(e) => e.get_by_id(id),
        }
    }

    fn history(&self, key: &str) -> memoryh::Result<Vec<Version>> {
        match self {
            Self::Store(s) => s.history(key),
            #[cfg(feature = "engine")]
            Self::Engine(e) => e.history(key),
        }
    }

    fn compact_sealed_vectors(&self, keep_recent_fp32: usize) -> memoryh::Result<CompactionStats> {
        match self {
            Self::Store(s) => s.compact_sealed_vectors(keep_recent_fp32),
            #[cfg(feature = "engine")]
            Self::Engine(e) => e.compact_sealed_vectors(keep_recent_fp32),
        }
    }

    fn compact_vectors(&self) -> memoryh::Result<CompactionStats> {
        match self {
            Self::Store(s) => s.compact_vectors(),
            #[cfg(feature = "engine")]
            Self::Engine(e) => e.compact_vectors(),
        }
    }

    fn archive_retired_segments(&self, keep_recent: u64) -> memoryh::Result<u64> {
        match self {
            Self::Store(s) => s.archive_retired_segments(keep_recent),
            #[cfg(feature = "engine")]
            Self::Engine(e) => e.archive_retired_segments(keep_recent),
        }
    }

    fn search(
        &self,
        query: &str,
        top_k: usize,
        filter: &MemoryFilter,
        args: &Map<String, Value>,
    ) -> Result<Value, String> {
        match self {
            Self::Store(s) => {
                for name in ["question_date", "as_of_ms", "hybrid"] {
                    if args.get(name).is_some_and(|v| !v.is_null()) {
                        return Err(format!(
                            "`{name}` requires Engine mode and is unsupported in Store mode"
                        ));
                    }
                }
                let records = s
                    .retrieve_filtered(
                        &[Query {
                            text: query,
                            embedding: None,
                        }],
                        &SearchOptions {
                            top_k,
                            ..Default::default()
                        },
                        SearchMethod::Keywords,
                        filter,
                    )
                    .map_err(|e| e.to_string())?;
                Ok(json!({
                    "mode": "store",
                    "count": records.len(),
                    "records": records.iter().map(record_json).collect::<Vec<_>>(),
                }))
            }
            #[cfg(feature = "engine")]
            Self::Engine(e) => {
                let question_date = opt_str(args, "question_date")?;
                let as_of_ms = opt_i64(args, "as_of_ms")?;
                let hybrid = opt_bool(args, "hybrid")?.unwrap_or(false);
                let mut context = memoryh::engine::QueryContext {
                    filter: filter.clone(),
                    as_of_ms,
                    ..Default::default()
                };
                if let Some(raw_date) = question_date.as_deref() {
                    let parsed = memoryh::engine::session_date(raw_date).ok_or_else(|| {
                        format!("invalid question_date {raw_date:?}, expected YYYY-MM-DD")
                    })?;
                    context.question_date = Some(parsed);
                }
                let mode = if hybrid {
                    memoryh::engine::EvidenceMode::Hybrid
                } else {
                    memoryh::engine::EvidenceMode::OriginalsOnly
                };
                let profile = e
                    .retrieve_with_options(query, Some(top_k), &context, mode)
                    .map_err(|err| err.to_string())?;
                let blocks: Vec<Value> = profile
                    .delivery_blocks
                    .iter()
                    .map(|b| {
                        let mut block = json!({
                            "anchor_ids": b.anchor_ids,
                            "source_ids": b.source_ids,
                            "text": b.text,
                        });
                        if let Some(lines) = &b.line_sources {
                            block["line_sources"] = json!(lines);
                        }
                        block
                    })
                    .collect();
                Ok(json!({
                    "mode": "engine",
                    "count": profile.records.len(),
                    "delivery_blocks": blocks,
                    "records": profile.records.iter().map(record_json).collect::<Vec<_>>(),
                    "recomputed_vectors": profile.recomputed_vectors,
                }))
            }
        }
    }
}

struct Server {
    backend: Backend,
    dir: PathBuf,
    vector_storage: VectorStorage,
    default_namespace: Option<String>,
}

impl Server {
    fn new(
        backend: Backend,
        dir: PathBuf,
        vector_storage: VectorStorage,
        default_namespace: Option<String>,
    ) -> Self {
        Self {
            backend,
            dir,
            vector_storage,
            default_namespace,
        }
    }

    fn handle_line(&self, line: &str) -> Option<Value> {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            return None;
        }
        let req: Value = match serde_json::from_str(trimmed) {
            Ok(v) => v,
            Err(err) => {
                return Some(jsonrpc_error(
                    Value::Null,
                    -32700,
                    &format!("parse error: {err}"),
                ));
            }
        };
        let Some(obj) = req.as_object() else {
            return Some(jsonrpc_error(
                Value::Null,
                -32600,
                "invalid JSON-RPC request object",
            ));
        };
        let id = obj.get("id").cloned();
        let Some(method) = obj.get("method").and_then(Value::as_str) else {
            return id.map(|id| jsonrpc_error(id, -32600, "missing method"));
        };
        // Notifications have no `id` and must not receive a response.
        let Some(id) = id else {
            return None;
        };
        let params = obj.get("params");
        let response = match method {
            "initialize" => self.handle_initialize(params),
            "ping" => Ok(json!({})),
            "tools/list" => {
                Ok(json!({ "tools": tool_definitions(!matches!(self.backend, Backend::Store(_))) }))
            }
            "tools/call" => self.handle_tool_call(params),
            _ => Err((-32601, format!("method not found: {method}"))),
        };
        Some(match response {
            Ok(result) => json!({
                "jsonrpc": "2.0",
                "id": id,
                "result": result,
            }),
            Err((code, msg)) => jsonrpc_error(id, code, &msg),
        })
    }

    fn handle_initialize(&self, params: Option<&Value>) -> Result<Value, (i64, String)> {
        let requested = params
            .and_then(|p| p.get("protocolVersion"))
            .and_then(Value::as_str)
            .unwrap_or(DEFAULT_PROTOCOL);
        let negotiated = if SUPPORTED_PROTOCOLS.contains(&requested) {
            requested
        } else {
            DEFAULT_PROTOCOL
        };
        Ok(json!({
            "protocolVersion": negotiated,
            "capabilities": {
                "tools": { "listChanged": false }
            },
            "serverInfo": {
                "name": SERVER_NAME,
                "version": SERVER_VERSION,
            },
            "instructions": "MemoryH is an embedded MVCC-versioned long-term memory store. Use `memory_put` for new keys, `memory_replace` (with the current `expected_id`) to update existing keys without leaking stale facts, `memory_retract` to hide obsolete keys while retaining audit history, and `memory_search` to recall active memories (supporting `namespace` and `tags` filters). For multi-turn conversations, pass `session_id` + `turn_index` (or key `<session_id>:<turn_no>`) and date-prefixed `source` (`YYYY-MM-DD ...`).",
        }))
    }

    fn handle_tool_call(&self, params: Option<&Value>) -> Result<Value, (i64, String)> {
        let params = params
            .and_then(Value::as_object)
            .ok_or_else(|| (-32602, "missing params object".to_owned()))?;
        let name = params
            .get("name")
            .and_then(Value::as_str)
            .ok_or_else(|| (-32602, "missing tool name".to_owned()))?;
        let empty = Map::new();
        let args = match params.get("arguments") {
            None | Some(Value::Null) => &empty,
            Some(Value::Object(map)) => map,
            Some(_) => return Err((-32602, "tool arguments must be a JSON object".to_owned())),
        };
        let outcome = match name {
            "memory_put" => self.tool_put(args),
            "memory_replace" => self.tool_replace(args),
            "memory_retract" => self.tool_retract(args),
            "memory_search" => self.tool_search(args),
            "memory_get" => self.tool_get(args),
            "memory_audit" => self.tool_audit(args),
            "memory_compact" => self.tool_compact(args),
            _ => return Err((-32602, format!("unknown tool: {name}"))),
        };
        Ok(match outcome {
            Ok(payload) => tool_ok(payload),
            Err(message) => tool_error(&message),
        })
    }

    fn build_memory(&self, args: &Map<String, Value>) -> Result<Memory, String> {
        let key = req_str(args, "key")?;
        let body = req_str(args, "body")?;
        let id = match opt_str(args, "id")? {
            Some(id) if !id.is_empty() => id,
            Some(_) => return Err("id must not be empty".into()),
            None => generate_id(),
        };
        let source = opt_str(args, "source")?.unwrap_or_default();
        let namespace = resolve_namespace(args, self.default_namespace.as_deref())?;
        let tags = opt_str_vec(args, "tags")?;
        let entities = opt_str_vec(args, "entities")?;
        let session_id = opt_str(args, "session_id")?;
        let role = opt_str(args, "role")?;
        let turn_index = opt_u64(args, "turn_index")?;
        let timestamp_ms = opt_i64(args, "timestamp_ms")?;

        let has_meta = namespace.is_some()
            || !tags.is_empty()
            || !entities.is_empty()
            || session_id.is_some()
            || role.is_some()
            || turn_index.is_some()
            || timestamp_ms.is_some();

        let mut memory = Memory {
            meta: None,
            id,
            key,
            source,
            body,
        };
        if has_meta {
            memory = memory.with_metadata(MemoryMeta {
                session_id,
                turn_index,
                timestamp_ms,
                role,
                tags,
                namespace,
                entities,
            });
        }
        Ok(memory)
    }

    fn tool_put(&self, args: &Map<String, Value>) -> Result<Value, String> {
        let memory = self.build_memory(args)?;
        let id = memory.id.clone();
        let key = memory.key.clone();
        let revision = self
            .backend
            .apply(&[Mutation::Put(memory)])
            .map_err(|e| e.to_string())?;
        Ok(json!({
            "status": "committed",
            "id": id,
            "key": key,
            "revision": revision,
        }))
    }

    fn tool_replace(&self, args: &Map<String, Value>) -> Result<Value, String> {
        let expected_id = req_str(args, "expected_id")?;
        let memory = self.build_memory(args)?;
        let id = memory.id.clone();
        let key = memory.key.clone();
        let revision = self
            .backend
            .apply(&[Mutation::Replace {
                expected_id: expected_id.clone(),
                memory,
            }])
            .map_err(|e| e.to_string())?;
        Ok(json!({
            "status": "replaced",
            "id": id,
            "key": key,
            "supersedes": expected_id,
            "revision": revision,
        }))
    }

    fn tool_retract(&self, args: &Map<String, Value>) -> Result<Value, String> {
        let key = req_str(args, "key")?;
        let expected_id = req_str(args, "expected_id")?;
        let revision = self
            .backend
            .apply(&[Mutation::Retract {
                key: key.clone(),
                expected_id: expected_id.clone(),
            }])
            .map_err(|e| e.to_string())?;
        Ok(json!({
            "status": "retracted",
            "key": key,
            "retracted_id": expected_id,
            "revision": revision,
        }))
    }

    fn tool_search(&self, args: &Map<String, Value>) -> Result<Value, String> {
        let query = req_str(args, "query")?;
        let top_k = opt_u64(args, "top_k")?.unwrap_or(5).clamp(1, 50) as usize;
        let namespace = resolve_namespace(args, self.default_namespace.as_deref())?;
        let tags = opt_str_vec(args, "tags")?;
        self.backend
            .search(&query, top_k, &MemoryFilter { namespace, tags }, args)
    }

    fn tool_get(&self, args: &Map<String, Value>) -> Result<Value, String> {
        let id = opt_str(args, "id")?;
        let key = opt_str(args, "key")?;
        let revision = opt_u64(args, "revision")?;
        let record = match (id, key, revision) {
            (Some(id), _, _) => self.backend.get_by_id(&id).map_err(|e| e.to_string())?,
            (None, Some(key), Some(rev)) => self
                .backend
                .get_at(&key, rev)
                .map_err(|e| e.to_string())?,
            (None, Some(key), None) => self.backend.get(&key).map_err(|e| e.to_string())?,
            (None, None, _) => return Err("either `key` or `id` is required".into()),
        };
        Ok(match record {
            Some(r) => json!({
                "found": true,
                "record": record_json(&r),
            }),
            None => json!({ "found": false }),
        })
    }

    fn tool_audit(&self, args: &Map<String, Value>) -> Result<Value, String> {
        let current_revision = self.backend.revision().map_err(|e| e.to_string())?;
        let Some(key) = opt_str(args, "key")? else {
            return Ok(json!({
                "mode": self.backend.mode_name(),
                "dir": self.dir.display().to_string(),
                "revision": current_revision,
                "vector_storage": self.vector_storage,
                "default_namespace": self.default_namespace,
            }));
        };
        let include_records = opt_bool(args, "include_records")?.unwrap_or(false);
        let versions = self.backend.history(&key).map_err(|e| e.to_string())?;
        let mut items = Vec::with_capacity(versions.len());
        for v in versions {
            let mut entry = json!({
                "revision": v.revision,
                "id": v.id,
                "action": if v.id.is_some() { "write" } else { "retract" },
            });
            if include_records
                && let Some(id) = &v.id
                && let Some(rec) = self.backend.get_by_id(id).map_err(|e| e.to_string())?
            {
                entry["record"] = record_json(&rec);
            }
            items.push(entry);
        }
        Ok(json!({
            "key": key,
            "current_revision": current_revision,
            "versions": items,
        }))
    }

    fn tool_compact(&self, args: &Map<String, Value>) -> Result<Value, String> {
        let compact = opt_bool(args, "compact_vectors")?.unwrap_or(true);
        let rotate_active = opt_bool(args, "rotate_active")?.unwrap_or(false);
        let keep_recent_fp32 = opt_u64(args, "keep_recent_fp32")?;
        let archive_keep_recent = opt_u64(args, "archive_keep_recent")?;

        let stats = if compact {
            if let Some(keep) = keep_recent_fp32 {
                self.backend
                    .compact_sealed_vectors(keep as usize)
                    .map_err(|e| e.to_string())?
            } else if rotate_active {
                self.backend.compact_vectors().map_err(|e| e.to_string())?
            } else {
                self.backend
                    .compact_sealed_vectors(0)
                    .map_err(|e| e.to_string())?
            }
        } else {
            CompactionStats::default()
        };
        let archived = match archive_keep_recent {
            Some(keep) => self
                .backend
                .archive_retired_segments(keep)
                .map_err(|e| e.to_string())?,
            None => 0,
        };
        Ok(json!({
            "compacted_segments": stats.compacted_segments,
            "compacted_vectors": stats.compacted_vectors,
            "bytes_before": stats.bytes_before,
            "bytes_after": stats.bytes_after,
            "archived_segments": archived,
        }))
    }
}

fn generate_id() -> String {
    let ms = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis();
    let seq = ID_SEQ.fetch_add(1, Ordering::Relaxed);
    format!("mem-{ms}-{seq}")
}

fn req_str(args: &Map<String, Value>, key: &str) -> Result<String, String> {
    match args.get(key) {
        Some(Value::String(s)) if !s.is_empty() => Ok(s.clone()),
        Some(Value::String(_)) => Err(format!("`{key}` must not be empty")),
        Some(_) => Err(format!("`{key}` must be a string")),
        None => Err(format!("missing required parameter `{key}`")),
    }
}

fn opt_str(args: &Map<String, Value>, key: &str) -> Result<Option<String>, String> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(s)) => Ok(Some(s.clone())),
        Some(_) => Err(format!("`{key}` must be a string")),
    }
}

fn opt_str_vec(args: &Map<String, Value>, key: &str) -> Result<Vec<String>, String> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(Vec::new()),
        Some(Value::Array(items)) => items
            .iter()
            .map(|v| {
                v.as_str()
                    .map(str::to_owned)
                    .ok_or_else(|| format!("every element of `{key}` must be a string"))
            })
            .collect(),
        Some(_) => Err(format!("`{key}` must be an array of strings")),
    }
}

fn opt_u64(args: &Map<String, Value>, key: &str) -> Result<Option<u64>, String> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => v
            .as_u64()
            .map(Some)
            .ok_or_else(|| format!("`{key}` must be a non-negative integer")),
    }
}

fn opt_i64(args: &Map<String, Value>, key: &str) -> Result<Option<i64>, String> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => v
            .as_i64()
            .map(Some)
            .ok_or_else(|| format!("`{key}` must be an integer")),
    }
}

fn opt_bool(args: &Map<String, Value>, key: &str) -> Result<Option<bool>, String> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Bool(b)) => Ok(Some(*b)),
        Some(_) => Err(format!("`{key}` must be a boolean")),
    }
}

fn resolve_namespace(
    args: &Map<String, Value>,
    default_namespace: Option<&str>,
) -> Result<Option<String>, String> {
    match args.get("namespace") {
        None => Ok(default_namespace.map(str::to_owned)),
        Some(Value::Null) => Ok(None),
        Some(Value::String(s)) if !s.is_empty() => Ok(Some(s.clone())),
        Some(Value::String(_)) => Err("`namespace` must not be empty (use null for default)".into()),
        Some(_) => Err("`namespace` must be a string or null".into()),
    }
}

fn record_json(record: &Record) -> Value {
    let mut obj = json!({
        "id": record.memory.id,
        "key": record.memory.key,
        "source": record.memory.source,
        "body": record.memory.body,
        "revision": record.revision,
    });
    if let Some(prev) = &record.supersedes {
        obj["supersedes"] = Value::String(prev.clone());
    }
    if let Some(meta) = &record.memory.meta {
        obj["meta"] = serde_json::to_value(meta).unwrap_or(Value::Null);
    }
    obj
}

fn tool_ok(payload: Value) -> Value {
    let text = serde_json::to_string_pretty(&payload).unwrap_or_else(|_| payload.to_string());
    json!({
        "content": [{ "type": "text", "text": text }],
        "structuredContent": payload,
    })
}

fn tool_error(message: &str) -> Value {
    json!({
        "content": [{ "type": "text", "text": message }],
        "isError": true,
    })
}

fn jsonrpc_error(id: Value, code: i64, message: &str) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": id,
        "error": {
            "code": code,
            "message": message,
        }
    })
}

fn metadata_schema_properties() -> Map<String, Value> {
    let Value::Object(map) = json!({
        "source": { "type": "string", "description": "Optional provenance or date prefix such as '2026-06-10 Session 1'." },
        "namespace": { "type": ["string", "null"], "description": "Tenant/project namespace for scoped search isolation." },
        "tags": { "type": "array", "items": { "type": "string" }, "description": "Optional tags for AND-filtered search." },
        "session_id": { "type": "string", "description": "Conversation session ID (paired with turn_index for entity inheritance and neighbor expansion)." },
        "turn_index": { "type": "integer", "minimum": 0, "description": "Numeric turn index within session_id." },
        "role": { "type": "string", "description": "Speaker role, e.g. 'user' or 'assistant'." },
        "timestamp_ms": { "type": "integer", "description": "UTC Unix timestamp in milliseconds." },
        "entities": { "type": "array", "items": { "type": "string" }, "description": "Optional extracted entity names to strengthen session-local BM25 inheritance." }
    }) else {
        unreachable!()
    };
    map
}

fn tool_definitions(engine: bool) -> Vec<Value> {
    let mut put_props = Map::new();
    put_props.insert(
        "key".into(),
        json!({ "type": "string", "description": "Logical key (e.g. 'prefs.coffee' or '<session>:<turn>'). Must not currently have an active version." }),
    );
    put_props.insert(
        "body".into(),
        json!({ "type": "string", "description": "Verbatim memory content to store." }),
    );
    put_props.insert(
        "id".into(),
        json!({ "type": "string", "description": "Optional globally unique immutable version ID (auto-generated if omitted)." }),
    );
    put_props.extend(metadata_schema_properties());

    let mut replace_props = Map::new();
    replace_props.insert(
        "key".into(),
        json!({ "type": "string", "description": "Logical key of the memory to update." }),
    );
    replace_props.insert(
        "expected_id".into(),
        json!({ "type": "string", "description": "Current active version ID of `key` for MVCC optimistic concurrency." }),
    );
    replace_props.insert(
        "body".into(),
        json!({ "type": "string", "description": "New verbatim memory content that supersedes the previous version." }),
    );
    replace_props.insert(
        "id".into(),
        json!({ "type": "string", "description": "Optional globally unique immutable version ID for the new version (auto-generated if omitted)." }),
    );
    replace_props.extend(metadata_schema_properties());

    let mut search_props = json!({
        "query": { "type": "string", "description": "Search query or question." },
        "top_k": { "type": "integer", "minimum": 1, "maximum": 50, "default": 5, "description": "Maximum number of results to return." },
        "namespace": { "type": ["string", "null"], "description": "Search one namespace. Defaults to --namespace if set. Null selects the unnamed namespace." },
        "tags": { "type": "array", "items": { "type": "string" }, "description": "Require all specified tags." }
    });
    if engine {
        search_props["question_date"] =
            json!({ "type": "string", "description": "Inclusive YYYY-MM-DD cutoff." });
        search_props["as_of_ms"] =
            json!({ "type": "integer", "description": "Inclusive UTC Unix millisecond cutoff." });
        search_props["hybrid"] = json!({ "type": "boolean", "default": false, "description": "Allow distilled summary and rollup cards alongside originals." });
    }

    vec![
        json!({
            "name": "memory_put",
            "description": "Write a new MVCC-versioned memory under a logical key. Fails if the key already has an active version (use memory_replace to update existing keys).",
            "inputSchema": {
                "type": "object",
                "properties": put_props,
                "required": ["key", "body"]
            }
        }),
        json!({
            "name": "memory_replace",
            "description": "Atomically replace the current version of a key using MVCC optimistic concurrency (expected_id). Hides the old version from active search while preserving audit history.",
            "inputSchema": {
                "type": "object",
                "properties": replace_props,
                "required": ["key", "expected_id", "body"]
            }
        }),
        json!({
            "name": "memory_retract",
            "description": "Retract the current version of a key so it disappears from active search while keeping full immutable history.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "key": { "type": "string", "description": "Logical key to retract." },
                    "expected_id": { "type": "string", "description": "Current active version ID of `key`." }
                },
                "required": ["key", "expected_id"]
            }
        }),
        json!({
            "name": "memory_search",
            "description": if engine {
                "Search active memories with hybrid semantic recall, reranking and source-backed delivery blocks."
            } else {
                "Search active memories with entity-inherited BM25, optionally scoped by namespace and tags."
            },
            "inputSchema": {
                "type": "object",
                "properties": search_props,
                "required": ["query"]
            }
        }),
        json!({
            "name": "memory_get",
            "description": "Read a memory record by logical key (current version or point-in-time at `revision`) or by immutable version `id` (including superseded or retracted versions).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "key": { "type": "string", "description": "Logical key to look up." },
                    "revision": { "type": "integer", "minimum": 0, "description": "Optional committed revision number for point-in-time lookup with `key`." },
                    "id": { "type": "string", "description": "Exact immutable version ID (takes precedence over `key`)." }
                }
            }
        }),
        json!({
            "name": "memory_audit",
            "description": "Inspect the full MVCC version timeline (puts, replacements, retractions) for a logical key, or return overall store status when `key` is omitted.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "key": { "type": "string", "description": "Logical key to audit (omit for overall store status)." },
                    "include_records": { "type": "boolean", "default": false, "description": "Include full record bodies for each version in the timeline." }
                }
            }
        }),
        json!({
            "name": "memory_compact",
            "description": "Strip raw FP32 vectors from cold sealed WAL segments into CompactSq8 (~75% smaller vectors) and/or archive fully retired WAL segments into .memoryh-archive/.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "compact_vectors": { "type": "boolean", "default": true, "description": "Whether to compact FP32 vectors to CompactSq8." },
                    "keep_recent_fp32": { "type": "integer", "minimum": 0, "description": "Keep the newest N sealed segments in FP32 while compacting older ones." },
                    "rotate_active": { "type": "boolean", "default": false, "description": "Rotate the active WAL segment before compacting all sealed segments." },
                    "archive_keep_recent": { "type": "integer", "minimum": 0, "description": "If set, move fully retired sealed segments older than the newest N segments to .memoryh-archive/." }
                }
            }
        }),
    ]
}

fn serve_stdio(server: &Server, reader: impl BufRead, mut writer: impl Write) -> io::Result<()> {
    for line in reader.lines() {
        let line = line?;
        if let Some(reply) = server.handle_line(&line) {
            serde_json::to_writer(&mut writer, &reply)?;
            writer.write_all(b"\n")?;
            writer.flush()?;
        }
    }
    Ok(())
}

fn run_with_config(config: Config) -> Result<(), String> {
    let backend = Backend::open(&config).map_err(|e| format!("failed to open MemoryH: {e}"))?;
    eprintln!(
        "{SERVER_NAME} {SERVER_VERSION} ready (mode={}, dir={}, vector_storage={:?})",
        backend.mode_name(),
        Path::new(&config.dir).display(),
        config.options.vector_storage
    );
    let server = Server::new(
        backend,
        config.dir,
        config.options.vector_storage,
        config.default_namespace,
    );
    let stdin = io::stdin();
    let stdout = io::stdout();
    serve_stdio(&server, BufReader::new(stdin.lock()), BufWriter::new(stdout.lock()))
        .map_err(|e| format!("stdio I/O error: {e}"))
}

fn main() {
    match Config::from_args(env::args()) {
        Ok(None) => {}
        Ok(Some(config)) => {
            if let Err(err) = run_with_config(config) {
                eprintln!("{SERVER_NAME} error: {err}");
                std::process::exit(1);
            }
        }
        Err(err) => {
            eprintln!("{SERVER_NAME} error: {err}");
            std::process::exit(2);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_server(default_ns: Option<&str>) -> (tempfile::TempDir, Server) {
        let dir = tempfile::tempdir().unwrap();
        let options = Options {
            segment_bytes: 2048,
            vector_storage: VectorStorage::CompactSq8,
            ..Default::default()
        };
        let store = Store::open(dir.path(), options.clone())
            .unwrap()
            .into_shared();
        let server = Server::new(
            Backend::Store(store),
            dir.path().to_path_buf(),
            options.vector_storage,
            default_ns.map(str::to_owned),
        );
        (dir, server)
    }

    fn call(server: &Server, req: Value) -> Value {
        server
            .handle_line(&req.to_string())
            .expect("expected JSON-RPC response")
    }

    #[test]
    fn search_schema_and_validation_follow_the_open_backend() {
        let (_dir, server) = test_server(None);
        let list = call(
            &server,
            json!({"jsonrpc":"2.0", "id":1, "method":"tools/list"}),
        );
        let properties = |tools: &[Value]| {
            tools.iter().find(|t| t["name"] == "memory_search").unwrap()["inputSchema"]["properties"].clone()
        };
        let store = properties(list["result"]["tools"].as_array().unwrap());
        let engine = properties(&tool_definitions(true));
        let search = |params| {
            call(
                &server,
                json!({
                    "jsonrpc": "2.0", "id": 2, "method": "tools/call",
                    "params": { "name": "memory_search", "arguments": params }
                }),
            )
        };
        let omitted = search(json!({"query":"needle"}));
        assert!(omitted["result"]["structuredContent"].is_object());
        assert_eq!(
            search(json!({
                "query":"needle", "as_of_ms":null, "question_date":null, "hybrid":null
            })),
            omitted
        );
        for (field, value) in [
            ("as_of_ms", json!(2000)),
            ("question_date", json!("2025-01-02")),
            ("hybrid", json!(false)),
        ] {
            assert!(store.get(field).is_none());
            assert!(engine.get(field).is_some());
            let response = call(
                &server,
                json!({
                    "jsonrpc":"2.0", "id":2, "method":"tools/call",
                    "params":{"name":"memory_search", "arguments":{"query":"needle", (field):value}}
                }),
            );
            assert_eq!(response["result"]["isError"], true);
            assert!(
                response["result"]["content"][0]["text"]
                    .as_str()
                    .unwrap()
                    .contains(field)
            );
        }
    }

    #[test]
    fn mcp_lifecycle_mvcc_filter_audit_and_compact() {
        let (_dir, server) = test_server(None);

        // 1. Initialize & notifications/initialized
        let init = call(
            &server,
            json!({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": { "protocolVersion": "2025-03-26", "capabilities": {}, "clientInfo": { "name": "test", "version": "1.0" } }
            }),
        );
        assert_eq!(init["result"]["protocolVersion"], "2025-03-26");
        assert_eq!(init["result"]["serverInfo"]["name"], "memoryh-mcp");
        assert!(
            server
                .handle_line(&json!({ "jsonrpc": "2.0", "method": "notifications/initialized" }).to_string())
                .is_none()
        );
        assert_eq!(
            call(&server, json!({ "jsonrpc": "2.0", "id": 2, "method": "ping" }))["result"],
            json!({})
        );

        // 2. tools/list
        let tools = call(&server, json!({ "jsonrpc": "2.0", "id": 3, "method": "tools/list" }));
        let names: Vec<&str> = tools["result"]["tools"]
            .as_array()
            .unwrap()
            .iter()
            .map(|t| t["name"].as_str().unwrap())
            .collect();
        assert_eq!(
            names,
            [
                "memory_put",
                "memory_replace",
                "memory_retract",
                "memory_search",
                "memory_get",
                "memory_audit",
                "memory_compact",
            ]
        );

        // 3. memory_put with explicit metadata + namespace/tags
        let put1 = call(
            &server,
            json!({
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {
                    "name": "memory_put",
                    "arguments": {
                        "id": "coffee-v1",
                        "key": "prefs.coffee",
                        "source": "2026-06-01 Session 1",
                        "body": "Iced Americano without milk",
                        "namespace": "personal",
                        "tags": ["drink", "diet"]
                    }
                }
            }),
        );
        assert_eq!(put1["result"]["structuredContent"]["revision"], 1);

        let put_work = call(
            &server,
            json!({
                "jsonrpc": "2.0",
                "id": 5,
                "method": "tools/call",
                "params": {
                    "name": "memory_put",
                    "arguments": {
                        "key": "work.coffee",
                        "body": "Office espresso machine uses dark roast beans",
                        "namespace": "work",
                        "tags": ["drink"]
                    }
                }
            }),
        );
        assert_eq!(put_work["result"]["structuredContent"]["revision"], 2);
        assert!(
            put_work["result"]["structuredContent"]["id"]
                .as_str()
                .unwrap()
                .starts_with("mem-")
        );

        // Duplicate put fails as tool-level isError (not protocol crash)
        let dup = call(
            &server,
            json!({
                "jsonrpc": "2.0",
                "id": 6,
                "method": "tools/call",
                "params": {
                    "name": "memory_put",
                    "arguments": { "key": "prefs.coffee", "body": "duplicate" }
                }
            }),
        );
        assert_eq!(dup["result"]["isError"], true);

        // 4. memory_replace updates atomically and hides old fact from active search
        let rep = call(
            &server,
            json!({
                "jsonrpc": "2.0",
                "id": 7,
                "method": "tools/call",
                "params": {
                    "name": "memory_replace",
                    "arguments": {
                        "id": "coffee-v2",
                        "key": "prefs.coffee",
                        "expected_id": "coffee-v1",
                        "source": "2026-06-15 Session 2",
                        "body": "Hot oat-milk latte without sugar",
                        "namespace": "personal",
                        "tags": ["drink", "diet"]
                    }
                }
            }),
        );
        assert_eq!(rep["result"]["structuredContent"]["revision"], 3);

        // Search scoped to namespace="personal" + tags=["diet"] finds v2, not work or v1
        let search = call(
            &server,
            json!({
                "jsonrpc": "2.0",
                "id": 8,
                "method": "tools/call",
                "params": {
                    "name": "memory_search",
                    "arguments": {
                        "query": "latte oat-milk",
                        "namespace": "personal",
                        "tags": ["drink", "diet"],
                        "top_k": 5
                    }
                }
            }),
        );
        let recs = search["result"]["structuredContent"]["records"]
            .as_array()
            .unwrap();
        assert_eq!(recs.len(), 1);
        assert_eq!(recs[0]["id"], "coffee-v2");

        // Old version does not leak into active search
        let stale_search = call(
            &server,
            json!({
                "jsonrpc": "2.0",
                "id": 9,
                "method": "tools/call",
                "params": {
                    "name": "memory_search",
                    "arguments": { "query": "Americano", "namespace": "personal" }
                }
            }),
        );
        assert_eq!(stale_search["result"]["structuredContent"]["count"], 0);

        // 5. Point-in-time memory_get and immutable ID lookup
        let at_rev1 = call(
            &server,
            json!({
                "jsonrpc": "2.0",
                "id": 10,
                "method": "tools/call",
                "params": {
                    "name": "memory_get",
                    "arguments": { "key": "prefs.coffee", "revision": 1 }
                }
            }),
        );
        assert_eq!(at_rev1["result"]["structuredContent"]["record"]["id"], "coffee-v1");

        // 6. memory_retract + memory_audit
        let retract = call(
            &server,
            json!({
                "jsonrpc": "2.0",
                "id": 11,
                "method": "tools/call",
                "params": {
                    "name": "memory_retract",
                    "arguments": { "key": "prefs.coffee", "expected_id": "coffee-v2" }
                }
            }),
        );
        assert_eq!(retract["result"]["structuredContent"]["revision"], 4);

        let audit = call(
            &server,
            json!({
                "jsonrpc": "2.0",
                "id": 12,
                "method": "tools/call",
                "params": {
                    "name": "memory_audit",
                    "arguments": { "key": "prefs.coffee", "include_records": true }
                }
            }),
        );
        let versions = audit["result"]["structuredContent"]["versions"]
            .as_array()
            .unwrap();
        assert_eq!(versions.len(), 3);
        assert_eq!(versions[0]["id"], "coffee-v1");
        assert_eq!(versions[1]["id"], "coffee-v2");
        assert_eq!(versions[2]["action"], "retract");

        // Status audit without key
        let status = call(
            &server,
            json!({
                "jsonrpc": "2.0",
                "id": 13,
                "method": "tools/call",
                "params": { "name": "memory_audit", "arguments": {} }
            }),
        );
        assert_eq!(status["result"]["structuredContent"]["revision"], 4);
        assert_eq!(status["result"]["structuredContent"]["vector_storage"], "compact_sq8");

        // 7. memory_compact succeeds cleanly
        let compact = call(
            &server,
            json!({
                "jsonrpc": "2.0",
                "id": 14,
                "method": "tools/call",
                "params": {
                    "name": "memory_compact",
                    "arguments": { "rotate_active": true, "archive_keep_recent": 0 }
                }
            }),
        );
        assert!(compact["result"]["isError"].is_null());
    }

    #[test]
    fn stdio_loop_handles_multiple_requests_and_parse_errors() {
        let (_dir, server) = test_server(Some("team-a"));
        let input = format!(
            "{}\n{}\n{}\n{}\n",
            json!({ "jsonrpc": "2.0", "id": "a", "method": "ping" }),
            "not valid json",
            json!({ "jsonrpc": "2.0", "method": "notifications/initialized" }),
            json!({
                "jsonrpc": "2.0",
                "id": "b",
                "method": "tools/call",
                "params": {
                    "name": "memory_put",
                    "arguments": { "key": "note:1", "body": "default namespace test" }
                }
            }),
        );
        let mut out = Vec::new();
        serve_stdio(&server, io::Cursor::new(input.as_bytes()), &mut out).unwrap();
        let lines: Vec<&str> = std::str::from_utf8(&out).unwrap().lines().collect();
        assert_eq!(lines.len(), 3);
        let r0: Value = serde_json::from_str(lines[0]).unwrap();
        let r1: Value = serde_json::from_str(lines[1]).unwrap();
        let r2: Value = serde_json::from_str(lines[2]).unwrap();
        assert_eq!(r0["id"], "a");
        assert_eq!(r1["error"]["code"], -32700);
        assert_eq!(r2["id"], "b");
        assert_eq!(r2["result"]["structuredContent"]["revision"], 1);

        // Search without explicit namespace uses default_namespace="team-a"
        let hit = call(
            &server,
            json!({
                "jsonrpc": "2.0",
                "id": "c",
                "method": "tools/call",
                "params": {
                    "name": "memory_search",
                    "arguments": { "query": "default namespace" }
                }
            }),
        );
        assert_eq!(hit["result"]["structuredContent"]["count"], 1);
    }
}
