use super::{CompletionError, LlmAdapter, ResourceKind, StructuredRequest, config_error, schema};
use crate::Result;
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::net::SocketAddr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant, SystemTime};
use ureq::http::{HeaderMap, HeaderName, HeaderValue};
use url::{Host, Url};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Dialect {
    LlamaCpp,
    LocalOpenAiCompat,
    CloudOpenAiCompat,
}
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum StructuredOutputMode {
    Grammar,
    StrictJsonSchema,
    JsonObject,
}

/// A complete endpoint configuration. Credentials belong only to this endpoint.
pub struct ProviderConfig {
    pub base_url: String,
    pub model: String,
    pub dialect: Dialect,
    pub output_mode: StructuredOutputMode,
    pub resource: ResourceKind,
    pub api_key: Option<String>,
    pub headers: BTreeMap<String, String>,
    pub reasoning_effort: Option<String>,
    /// Override automatic selection of max_completion_tokens vs max_tokens.
    pub max_completion_tokens: Option<bool>,
}

pub(in crate::engine) fn loopback(url: &Url) -> bool {
    match url.host() {
        Some(Host::Domain(name)) => name.eq_ignore_ascii_case("localhost"),
        Some(Host::Ipv4(ip)) => ip.is_loopback(),
        Some(Host::Ipv6(ip)) => ip.is_loopback(),
        _ => false,
    }
}

pub(in crate::engine) fn endpoint(base: &str) -> Result<Url> {
    let url = Url::parse(base).map_err(|_| config_error("invalid provider base URL"))?;
    if !url.username().is_empty()
        || url.password().is_some()
        || url.query().is_some()
        || url.fragment().is_some()
    {
        return Err(config_error(
            "provide credentials in headers, and use a base URL without query or fragment",
        ));
    }
    if !(url.scheme() == "https" || url.scheme() == "http" && loopback(&url))
        || url.host().is_none()
    {
        return Err(config_error("provider requires HTTPS or loopback HTTP"));
    }
    Ok(url)
}

impl ProviderConfig {
    pub fn new(
        base_url: impl Into<String>,
        model: impl Into<String>,
        dialect: Dialect,
    ) -> Result<Self> {
        let base_url = base_url.into();
        let url = endpoint(&base_url)?;
        let output_mode = if dialect == Dialect::LlamaCpp {
            StructuredOutputMode::Grammar
        } else if url.host_str() == Some("api.deepseek.com") {
            StructuredOutputMode::JsonObject
        } else {
            StructuredOutputMode::StrictJsonSchema
        };
        let resource = if dialect == Dialect::CloudOpenAiCompat {
            ResourceKind::RemoteApi
        } else {
            ResourceKind::LocalGpu
        };
        Ok(Self {
            base_url,
            model: model.into(),
            dialect,
            output_mode,
            resource,
            api_key: None,
            headers: BTreeMap::new(),
            reasoning_effort: None,
            max_completion_tokens: None,
        })
    }
    pub(super) fn from_settings(
        group: &str,
        get: &impl Fn(&str) -> Result<Option<String>>,
    ) -> Result<Option<Self>> {
        let read = |key| get(&format!("MEMORYH_{group}_{key}"));
        let Some(base) = read("BASE_URL")? else {
            for key in [
                "MODEL",
                "DIALECT",
                "OUTPUT_MODE",
                "RESOURCE",
                "API_KEY",
                "HEADERS",
                "REASONING_EFFORT",
                "MAX_COMPLETION_TOKENS",
            ] {
                if read(key)?.is_some() {
                    return Err(config_error(format!("MEMORYH_{group}_BASE_URL required")));
                }
            }
            return Ok(None);
        };
        let model = read("MODEL")?
            .ok_or_else(|| config_error(format!("MEMORYH_{group}_MODEL required")))?;
        let dialect = match read("DIALECT")?.as_deref() {
            Some("llama_cpp") => Dialect::LlamaCpp,
            Some("local_compat") => Dialect::LocalOpenAiCompat,
            Some("cloud_compat") => Dialect::CloudOpenAiCompat,
            None if loopback(&endpoint(&base)?) => Dialect::LocalOpenAiCompat,
            None => Dialect::CloudOpenAiCompat,
            _ => return Err(config_error(format!("invalid {group} dialect"))),
        };
        let mut cfg = Self::new(base, model, dialect)?;
        cfg.api_key = read("API_KEY")?;
        cfg.reasoning_effort = read("REASONING_EFFORT")?;
        if let Some(headers) = read("HEADERS")? {
            cfg.headers = serde_json::from_str(&headers)
                .map_err(|_| config_error("HEADERS must be a JSON object of strings"))?;
        }
        if let Some(s) = read("OUTPUT_MODE")? {
            cfg.output_mode = match s.as_str() {
                "grammar" => StructuredOutputMode::Grammar,
                "strict_json_schema" => StructuredOutputMode::StrictJsonSchema,
                "json_object" => StructuredOutputMode::JsonObject,
                _ => return Err(config_error(format!("invalid {group} output mode"))),
            };
        }
        if let Some(s) = read("RESOURCE")? {
            cfg.resource = match s.as_str() {
                "local_gpu" => ResourceKind::LocalGpu,
                "remote_api" => ResourceKind::RemoteApi,
                _ => return Err(config_error(format!("invalid {group} resource"))),
            };
        }
        cfg.max_completion_tokens = read("MAX_COMPLETION_TOKENS")?
            .map(|s| s.parse::<bool>())
            .transpose()
            .map_err(config_error)?;
        Ok(Some(cfg))
    }
}

pub struct HttpAdapter {
    agent: ureq::Agent,
    url: Url,
    config: ProviderConfig,
    headers: HeaderMap,
    json_object_only: AtomicBool,
}

impl HttpAdapter {
    pub fn local(address: SocketAddr) -> Result<Self> {
        if !address.ip().is_loopback() {
            return Err(config_error("splitter requires a local loopback socket"));
        }
        Self::new(ProviderConfig::new(
            format!("http://{address}/v1"),
            "memoryh-qwen3.5-2b",
            Dialect::LlamaCpp,
        )?)
    }
    pub fn new(mut config: ProviderConfig) -> Result<Self> {
        let mut url = endpoint(&config.base_url)?;
        url.set_path(&format!(
            "{}/chat/completions",
            url.path().trim_end_matches('/')
        ));
        if config.model.trim().is_empty() {
            return Err(config_error("provider model is empty"));
        }
        if config.dialect == Dialect::CloudOpenAiCompat
            && config.output_mode == StructuredOutputMode::Grammar
        {
            return Err(config_error("grammar requires a local-compatible dialect"));
        }
        let mut builder = ureq::Agent::config_builder()
            .http_status_as_error(false)
            .max_redirects(0);
        if loopback(&url) {
            builder = builder.proxy(None);
        }
        let mut headers = HeaderMap::new();
        for (name, value) in std::mem::take(&mut config.headers) {
            let name = HeaderName::try_from(name)
                .map_err(|_| config_error("invalid provider header name"))?;
            let mut val = HeaderValue::try_from(value)
                .map_err(|_| config_error("invalid provider header value"))?;
            val.set_sensitive(true);
            headers.insert(name, val);
        }
        if let Some(key) = config.api_key.take() {
            if headers.contains_key("authorization") {
                return Err(config_error(
                    "choose API_KEY or a custom authorization header",
                ));
            }
            let mut val = HeaderValue::try_from(format!("Bearer {key}"))
                .map_err(|_| config_error("invalid API key header"))?;
            val.set_sensitive(true);
            headers.insert("authorization", val);
        }
        Ok(Self {
            agent: builder.build().into(),
            url,
            headers,
            config,
            json_object_only: AtomicBool::new(false),
        })
    }

    fn payload(&self, req: &StructuredRequest<'_>, mode: StructuredOutputMode) -> Value {
        let cfg = &self.config;
        let mut instruction = req.instruction.to_owned();
        let mut p = json!({"model":cfg.model});
        match cfg.dialect {
            Dialect::LlamaCpp => {
                p["cache_prompt"] = json!(true);
                p["chat_template_kwargs"] = json!({"enable_thinking":false});
                p["seed"] = json!(42);
                p["temperature"] = json!(0);
            }
            Dialect::LocalOpenAiCompat => p["temperature"] = json!(0),
            Dialect::CloudOpenAiCompat => {}
        }
        let model = cfg.model.rsplit('/').next().unwrap_or(&cfg.model);
        let reasoning = ["o1", "o3", "o4", "gpt-5", "gpt-6"].iter().any(|prefix| {
            model == *prefix
                || model
                    .strip_prefix(prefix)
                    .is_some_and(|s| s.starts_with(['-', '.']))
        });
        let completion_tokens = cfg
            .max_completion_tokens
            .unwrap_or(cfg.dialect == Dialect::CloudOpenAiCompat && reasoning);
        p[if completion_tokens {
            "max_completion_tokens"
        } else {
            "max_tokens"
        }] = json!(req.max_tokens);
        if let Some(effort) = &cfg.reasoning_effort {
            p["reasoning_effort"] = json!(effort);
        }
        match mode {
            StructuredOutputMode::Grammar => {
                if let Some(grammar) = req.schema.grammar() {
                    if cfg.dialect == Dialect::LlamaCpp {
                        p["grammar"] = json!(grammar);
                    } else {
                        p["structured_outputs"] = json!({"grammar":grammar});
                    }
                } else if cfg.dialect == Dialect::LocalOpenAiCompat {
                    p["structured_outputs"] = json!({"json":req.schema.native()});
                } else {
                    p["response_format"] = schema_format(req.schema.native());
                }
            }
            mode => {
                let schema = req.schema.portable();
                // Keep the grounding instructions while superseding any native tuple examples.
                if let super::SchemaSpec::Compact { fields, .. } = &req.schema {
                    instruction.push_str(&format!("\nIn the output, write each fact as a JSON object with named fields ({}) in place of the positional fact tuples described above.",fields.join(", ")));
                }
                if req.role == super::LlmRole::FollowUp
                    && matches!(req.schema, super::SchemaSpec::Alternatives { .. })
                {
                    instruction.push_str(
                        "\nFor sufficient evidence return empty keywords and queries arrays.",
                    );
                }
                if matches!(req.schema, super::SchemaSpec::Schema(_))
                    && schema != *req.schema.native()
                {
                    instruction.push_str(
                        "\nUse an empty string for an inapplicable required string field.",
                    );
                }
                if mode == StructuredOutputMode::JsonObject {
                    instruction.push_str(&format!("\nReturn a JSON object following this schema: {schema}\nExample of the wire format (placeholders only): {}",schema::example(&schema)));
                    p["response_format"] = json!({"type":"json_object"});
                } else {
                    p["response_format"] = schema_format(&schema);
                }
            }
        }
        p["messages"] =
            json!([{"role":"system","content":instruction},{"role":"user","content":req.input}]);
        p
    }
}

fn schema_format(schema: &Value) -> Value {
    json!({"type":"json_schema","json_schema":{"name":"result","strict":true,"schema":schema}})
}

// Only negotiate on an explicit format capability error. Invalid schemas and bad
// credentials need to surface to the caller.
fn schema_format_unsupported(body: &str) -> bool {
    let Ok(response) = serde_json::from_str::<Value>(body) else {
        return false;
    };
    let message = response["error"]["message"]
        .as_str()
        .unwrap_or_default()
        .to_ascii_lowercase();
    message.contains("json_schema")
        && [
            "not supported",
            "unsupported",
            "does not support",
            "must be one of",
        ]
        .iter()
        .any(|phrase| message.contains(phrase))
        && !message.contains("keyword")
        && !message.contains("invalid schema")
}

fn transport(error: ureq::Error) -> CompletionError {
    match error {
        ureq::Error::Timeout(_) => CompletionError::Timeout,
        ureq::Error::Io(ref e)
            if matches!(
                e.kind(),
                std::io::ErrorKind::TimedOut | std::io::ErrorKind::WouldBlock
            ) =>
        {
            CompletionError::Timeout
        }
        other => CompletionError::failed(other),
    }
}
fn retry_after(s: &str) -> Option<Duration> {
    s.trim()
        .parse::<u64>()
        .ok()
        .map(Duration::from_secs)
        .or_else(|| {
            httpdate::parse_http_date(s)
                .ok()
                .map(|d| d.duration_since(SystemTime::now()).unwrap_or_default())
        })
}
// Recover only complete window arrays preceding a cut in a packed Distill reply.
// A partial string, tuple, or window never becomes evidence.
fn completed_windows(body: &str, schema: &super::SchemaSpec) -> Option<Value> {
    let super::SchemaSpec::Compact { schema, .. } = schema else {
        return None;
    };
    let fields = schema.get("properties")?.as_object()?;
    let mut rest = body.trim_start().strip_prefix('{')?;
    let mut output = serde_json::Map::new();
    loop {
        let mut keys = serde_json::Deserializer::from_str(rest).into_iter::<String>();
        let Some(Ok(key)) = keys.next() else { break };
        if !key
            .strip_prefix('w')
            .is_some_and(|s| !s.is_empty() && s.bytes().all(|c| c.is_ascii_digit()))
            || !fields.contains_key(&key)
            || output.contains_key(&key)
        {
            break;
        }
        let Some(input) = rest[keys.byte_offset()..].trim_start().strip_prefix(':') else {
            break;
        };
        let mut values = serde_json::Deserializer::from_str(input).into_iter::<Vec<Value>>();
        let Some(Ok(rows)) = values.next() else { break };
        output.insert(key, Value::Array(rows));
        let Some(next) = input[values.byte_offset()..].trim_start().strip_prefix(',') else {
            break;
        };
        rest = next;
    }
    (!output.is_empty()).then_some(Value::Object(output))
}

impl LlmAdapter for HttpAdapter {
    fn resource_kind(&self) -> ResourceKind {
        self.config.resource
    }
    fn complete(&self, req: StructuredRequest<'_>) -> std::result::Result<Value, CompletionError> {
        let start = Instant::now();
        let mut mode = if self.json_object_only.load(Ordering::Relaxed) {
            StructuredOutputMode::JsonObject
        } else {
            self.config.output_mode
        };
        let mut payload = self.payload(&req, mode);
        let mut retries = 0;
        let bytes = loop {
            let remaining = req
                .timeout
                .checked_sub(start.elapsed())
                .filter(|d| !d.is_zero())
                .ok_or(CompletionError::Timeout)?;
            let mut post = self.agent.post(self.url.as_str());
            for (name, val) in &self.headers {
                post = post.header(name, val);
            }
            let mut response = post
                .config()
                .timeout_global(Some(remaining))
                .build()
                .send_json(&payload)
                .map_err(transport)?;
            let status = response.status().as_u16();
            match status {
                200..=299 => break response.body_mut().read_to_vec().map_err(transport)?,
                400 | 422 => {
                    let body = response
                        .body_mut()
                        .with_config()
                        .limit(16_384)
                        .read_to_string()
                        .map_err(transport)?;
                    let error = body.to_ascii_lowercase();
                    if [
                        "context_length_exceeded",
                        "exceed_context_size",
                        "exceeds the available context size",
                        "maximum context length",
                        "exceeds the context window",
                        "prompt is too long",
                        "exceeds the available context length",
                    ]
                    .iter()
                    .any(|s| error.contains(s))
                    {
                        return Err(CompletionError::ContextLimit);
                    }
                    if payload.get("grammar").is_some() {
                        payload.as_object_mut().unwrap().remove("grammar");
                        payload["response_format"] = schema_format(req.schema.native());
                    } else if mode == StructuredOutputMode::StrictJsonSchema
                        && schema_format_unsupported(&body)
                    {
                        mode = StructuredOutputMode::JsonObject;
                        payload = self.payload(&req, mode);
                        self.json_object_only.store(true, Ordering::Relaxed);
                    } else {
                        return Err(CompletionError::failed(format!(
                            "completion endpoint returned HTTP {status}"
                        )));
                    }
                }
                429 | 502 | 503
                    if self.resource_kind() == ResourceKind::RemoteApi && retries < 3 =>
                {
                    let backoff = Duration::from_millis(200 << retries);
                    let delay = response
                        .headers()
                        .get("retry-after")
                        .and_then(|v| v.to_str().ok())
                        .and_then(retry_after)
                        .unwrap_or_default()
                        .max(backoff);
                    if delay >= req.timeout.saturating_sub(start.elapsed()) {
                        return Err(CompletionError::Timeout);
                    }
                    drop(response);
                    std::thread::sleep(delay);
                    retries += 1;
                }
                408 | 504 => return Err(CompletionError::Timeout),
                code => {
                    return Err(CompletionError::failed(format!(
                        "completion endpoint returned HTTP {code}"
                    )));
                }
            }
        };
        let response: Value = serde_json::from_slice(&bytes).map_err(CompletionError::json)?;
        let choice = &response["choices"][0];
        match choice["finish_reason"].as_str() {
            Some("stop") => {}
            Some("length") if req.role == super::LlmRole::Distill => {}
            Some("length") => return Err(CompletionError::Truncated),
            _ => return Err(CompletionError::failed("unexpected finish reason")),
        }
        let mut body = choice["message"]["content"]
            .as_str()
            .ok_or_else(|| CompletionError::failed("missing content"))?
            .trim_start();
        if self.config.dialect == Dialect::LocalOpenAiCompat {
            while let Some(thinking) = body.strip_prefix("<think>") {
                body = thinking
                    .split_once("</think>")
                    .ok_or(CompletionError::Truncated)?
                    .1
                    .trim_start();
            }
        }
        let value = if choice["finish_reason"] == "length" {
            completed_windows(body, &req.schema).ok_or(CompletionError::Truncated)?
        } else {
            serde_json::from_str(body).map_err(CompletionError::json)?
        };
        Ok(
            if self.config.output_mode == StructuredOutputMode::Grammar {
                value
            } else {
                req.schema.canonicalize(value)
            },
        )
    }
}

#[cfg(test)]
mod partial_tests {
    use super::*;

    #[test]
    fn truncated_distill_recovers_only_fully_closed_window_arrays() {
        let schema = super::super::SchemaSpec::Compact {
            schema: json!({"properties":{"w0":{},"w1":{}}}),
            grammar: String::new(),
            fields: &[],
        };
        let body = r#"{ "w0": [["quoted \"name\""]], "w1": [[7,"cut"#;
        assert_eq!(
            completed_windows(body, &schema),
            Some(json!({"w0":[["quoted \"name\""]]}))
        );
        assert_eq!(completed_windows(r#"{"w3":[],"w0":[]"#, &schema), None);
        assert_eq!(completed_windows(r#"{"w0":[[1]"#, &schema), None);
    }
}
