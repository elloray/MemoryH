//! Shareable inference transports. Every response is aligned to the submitted rows.
use super::{
    encoder::DIMENSION,
    llm::{
        ResourceKind,
        http::{endpoint, loopback},
    },
    yuanbao::{DocKey, MEMORY_INSTRUCTION, Preparer, TokenCache},
};
use crate::{Result, inference::inference_error};
use serde::{Deserialize, de::DeserializeOwned};
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, HashMap},
    path::Path,
    sync::Arc,
    time::{Duration, Instant},
};
use ureq::http::HeaderValue;

pub const FP16_MARKER: &str = "QWEN3_EMBEDDING_06B_FP16_V2";
pub(super) const TIMEOUT: Duration = Duration::from_secs(60);
const BATCH: usize = 128;

pub trait EmbeddingAdapter: Send + Sync {
    fn marker(&self) -> &'static str;
    fn resource_kind(&self) -> ResourceKind;
    fn embed(&self, texts: &[&str], timeout: Duration) -> Result<Vec<Vec<f32>>>;
    fn embed_queries(&self, queries: &[String], timeout: Duration) -> Result<Vec<Vec<f32>>> {
        self.embed(
            &queries.iter().map(String::as_str).collect::<Vec<_>>(),
            timeout,
        )
    }
}
/// Indexed candidates share document text across the whole question and its subquestions.
pub struct RerankBatch<'a, 'doc> {
    pub pairs: &'a [(&'a str, usize)],
    pub document: &'a dyn Fn(usize) -> &'doc str,
    pub(super) keywords: &'a [String],
    pub(super) extra_windows: &'a std::cell::Cell<usize>,
    pub(super) cache: Option<(&'a TokenCache, &'a [Option<DocKey>])>,
}
impl<'a, 'doc> RerankBatch<'a, 'doc> {
    fn texts(&self) -> Vec<(&'a str, &'doc str)> {
        self.pairs
            .iter()
            .map(|&(q, i)| (q, (self.document)(i)))
            .collect()
    }
}
pub trait RerankAdapter: Send + Sync {
    fn resource_kind(&self) -> ResourceKind;
    fn is_yuanbao(&self) -> bool;
    /// Scores in submission order. Yuanbao adapters return yes minus no logits.
    fn score(
        &self,
        instruction: &str,
        pairs: &[(&str, &str)],
        timeout: Duration,
    ) -> Result<Vec<f32>>;
    /// Override to reuse tokenized documents across candidate pairs and successive lookups.
    fn score_batch(
        &self,
        instruction: &str,
        batch: RerankBatch<'_, '_>,
        timeout: Duration,
    ) -> Result<Vec<f32>> {
        self.score(instruction, &batch.texts(), timeout)
    }
}

pub(super) fn vectors(rows: Vec<Vec<f32>>, count: usize) -> Result<Vec<Vec<f32>>> {
    if rows.len() != count {
        return Err(inference_error("embedding row count mismatch"));
    }
    rows.into_iter()
        .map(|mut r| {
            if r.len() != DIMENSION {
                return Err(inference_error("expected 1024 embedding coordinates"));
            }
            let norm = r.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>().sqrt();
            if norm == 0. || !norm.is_finite() {
                return Err(inference_error("invalid embedding norm"));
            }
            if (norm - 1.).abs() > f64::from(f32::EPSILON) {
                for x in &mut r {
                    *x = (f64::from(*x) / norm) as f32;
                }
            }
            Ok(r)
        })
        .collect()
}

struct Endpoint {
    agent: ureq::Agent,
    url: url::Url,
    model: String,
    authorization: Option<HeaderValue>,
}
impl Endpoint {
    fn new(base: &str, model: &str, key: Option<&str>, route: &str) -> Result<Self> {
        let mut url = endpoint(base)?;
        if model.trim().is_empty() {
            return Err(inference_error("inference model must be set"));
        }
        let prefix = url.path().trim_end_matches('/');
        let path = if prefix.ends_with(&format!("/{route}"))
            || route == "rerank" && prefix.ends_with("/score")
        {
            prefix.to_owned()
        } else if prefix.is_empty() {
            format!("/v1/{route}")
        } else {
            format!("{prefix}/{route}")
        };
        url.set_path(&path);
        let authorization = key
            .map(|key| {
                let mut h = HeaderValue::try_from(format!("Bearer {key}"))
                    .map_err(|_| inference_error("invalid API key"))?;
                h.set_sensitive(true);
                Ok::<_, crate::Error>(h)
            })
            .transpose()?;
        let mut config = ureq::Agent::config_builder().max_redirects(0);
        if loopback(&url) {
            config = config.proxy(None);
        }
        Ok(Self {
            agent: config.build().into(),
            url,
            model: model.into(),
            authorization,
        })
    }
    fn post<T: DeserializeOwned>(
        &self,
        body: Value,
        start: Instant,
        timeout: Duration,
    ) -> Result<T> {
        let remain = timeout
            .checked_sub(start.elapsed())
            .filter(|t| !t.is_zero())
            .ok_or_else(|| inference_error("inference deadline exceeded"))?;
        let mut post = self.agent.post(self.url.as_str());
        if let Some(key) = &self.authorization {
            post = post.header("authorization", key);
        }
        let mut res = post
            .config()
            .timeout_global(Some(remain))
            .build()
            .send_json(body)
            .map_err(inference_error)?;
        res.body_mut()
            .with_config()
            .limit(16 * 1024 * 1024)
            .read_json()
            .map_err(inference_error)
    }
}
fn ordered<T>(rows: impl IntoIterator<Item = (usize, T)>, count: usize) -> Result<Vec<T>> {
    let mut out: Vec<Option<T>> = std::iter::repeat_with(|| None).take(count).collect();
    for (index, value) in rows {
        let slot = out
            .get_mut(index)
            .ok_or_else(|| inference_error("inference row index out of bounds"))?;
        if slot.replace(value).is_some() {
            return Err(inference_error("duplicate inference row index"));
        }
    }
    out.into_iter()
        .map(|v| v.ok_or_else(|| inference_error("missing inference row")))
        .collect()
}

pub struct HttpEmbeddingAdapter(Endpoint);
impl HttpEmbeddingAdapter {
    pub fn new(base: &str, model: &str, api_key: Option<&str>) -> Result<Self> {
        Ok(Self(Endpoint::new(base, model, api_key, "embeddings")?))
    }
}
impl EmbeddingAdapter for HttpEmbeddingAdapter {
    fn marker(&self) -> &'static str {
        FP16_MARKER
    }
    fn resource_kind(&self) -> ResourceKind {
        ResourceKind::RemoteApi
    }
    fn embed(&self, texts: &[&str], timeout: Duration) -> Result<Vec<Vec<f32>>> {
        #[derive(Deserialize)]
        struct Row {
            index: usize,
            embedding: Vec<f32>,
        }
        #[derive(Deserialize)]
        struct Reply {
            data: Vec<Row>,
        }
        let start = Instant::now();
        let mut out = Vec::with_capacity(texts.len());
        for batch in texts.chunks(BATCH) {
            let reply: Reply = self.0.post(
                json!({"model":self.0.model,"input":batch,"encoding_format":"float"}),
                start,
                timeout,
            )?;
            let rows = ordered(
                reply.data.into_iter().map(|r| (r.index, r.embedding)),
                batch.len(),
            )?;
            out.extend(vectors(rows, batch.len())?);
        }
        Ok(out)
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum RerankDialect {
    VllmCompletions,
    Sglang,
    RerankScore,
}
pub struct HttpRerankAdapter {
    endpoint: Endpoint,
    dialect: RerankDialect,
    prompt: Preparer,
}
impl HttpRerankAdapter {
    pub fn new(
        base: &str,
        model: &str,
        api_key: Option<&str>,
        dialect: RerankDialect,
        tokenizer_dir: &Path,
    ) -> Result<Self> {
        let probability = dialect == RerankDialect::RerankScore;
        Ok(Self {
            endpoint: Endpoint::new(
                base,
                model,
                api_key,
                if probability { "rerank" } else { "completions" },
            )?,
            dialect,
            prompt: Preparer::load(tokenizer_dir, MEMORY_INSTRUCTION)?.0,
        })
    }
    fn completions(
        &self,
        ids: [u32; 2],
        prompts: Vec<Vec<u32>>,
        start: Instant,
        timeout: Duration,
    ) -> Result<Vec<f32>> {
        #[derive(Deserialize)]
        struct Logprobs {
            top_logprobs: Vec<BTreeMap<String, f64>>,
        }
        #[derive(Deserialize)]
        struct Choice {
            index: usize,
            logprobs: Logprobs,
        }
        #[derive(Deserialize)]
        struct Reply {
            choices: Vec<Choice>,
        }
        let mut scores = Vec::with_capacity(prompts.len());
        for batch in prompts.chunks(BATCH) {
            let mut body = json!({"model":self.endpoint.model,"prompt":batch,
                "temperature":0,"max_tokens":1,"logprobs":2});
            match self.dialect {
                RerankDialect::Sglang => {
                    body["regex"] = json!("(no|yes)");
                    // Token prefixes like "y" also satisfy an incremental regex.
                    // An equal bias keeps both complete decisions in the top two.
                    body["logit_bias"] = json!({(ids[0].to_string()):100,(ids[1].to_string()):100});
                }
                _ => {
                    body["allowed_token_ids"] = json!(ids);
                    body["logprob_token_ids"] = json!(ids);
                }
            }
            let reply: Reply = self.endpoint.post(body, start, timeout)?;
            let choices = ordered(
                reply.choices.into_iter().map(|c| (c.index, c.logprobs)),
                batch.len(),
            )?;
            for choice in choices {
                let [top] = choice.top_logprobs.as_slice() else {
                    return Err(inference_error("expected one decision token"));
                };
                let lp = |s: &str, id: u32| {
                    top.get(s)
                        .or_else(|| top.get(&format!("token_id:{id}")))
                        .copied()
                        .ok_or_else(|| inference_error("missing yes/no decision log probabilities"))
                };
                let score = (lp("yes", ids[1])? - lp("no", ids[0])?) as f32;
                if !score.is_finite() {
                    return Err(inference_error("non-finite rerank log odds"));
                }
                scores.push(score);
            }
        }
        Ok(scores)
    }
    fn probabilities(
        &self,
        pairs: &[(&str, &str)],
        start: Instant,
        timeout: Duration,
    ) -> Result<Vec<f32>> {
        #[derive(Deserialize)]
        struct Row {
            index: usize,
            #[serde(alias = "relevance_score")]
            score: f64,
        }
        #[derive(Deserialize)]
        struct Reply {
            #[serde(alias = "results")]
            data: Vec<Row>,
        }
        let mut groups: HashMap<&str, Vec<usize>> = HashMap::new();
        for (i, &(q, _)) in pairs.iter().enumerate() {
            groups.entry(q).or_default().push(i);
        }
        let mut out = vec![0.; pairs.len()];
        for (q, indices) in groups {
            for batch in indices.chunks(BATCH) {
                let docs: Vec<_> = batch.iter().map(|&i| pairs[i].1).collect();
                let body = if self.endpoint.url.path().ends_with("/score") {
                    json!({"model":self.endpoint.model,"text_1":q,"text_2":docs})
                } else {
                    json!({"model":self.endpoint.model,"query":q,"documents":docs})
                };
                let reply: Reply = self.endpoint.post(body, start, timeout)?;
                for (&i, p) in batch.iter().zip(ordered(
                    reply.data.into_iter().map(|r| (r.index, r.score)),
                    batch.len(),
                )?) {
                    if !(0.0..=1.0).contains(&p) {
                        return Err(inference_error("reranker must return binary probabilities"));
                    }
                    let p = p.clamp(1e-6, 1. - 1e-6);
                    out[i] = (p.ln() - (-p).ln_1p()) as f32;
                }
            }
        }
        Ok(out)
    }
}
impl RerankAdapter for HttpRerankAdapter {
    fn resource_kind(&self) -> ResourceKind {
        ResourceKind::RemoteApi
    }
    fn is_yuanbao(&self) -> bool {
        true
    }
    fn score(
        &self,
        instruction: &str,
        pairs: &[(&str, &str)],
        timeout: Duration,
    ) -> Result<Vec<f32>> {
        let indices: Vec<_> = pairs
            .iter()
            .enumerate()
            .map(|(i, &(q, _))| (q, i))
            .collect();
        self.score_batch(
            instruction,
            RerankBatch {
                pairs: &indices,
                document: &|i| pairs[i].1,
                cache: None,
                keywords: &[],
                extra_windows: &std::cell::Cell::new(0),
            },
            timeout,
        )
    }
    fn score_batch(
        &self,
        instruction: &str,
        batch: RerankBatch<'_, '_>,
        timeout: Duration,
    ) -> Result<Vec<f32>> {
        let start = Instant::now();
        let prepared = self.prompt.prepare(
            instruction,
            batch.keywords,
            batch.pairs,
            batch.document,
            batch.cache,
        )?;
        let scores = match self.dialect {
            RerankDialect::RerankScore if instruction == MEMORY_INSTRUCTION => {
                let rows = prepared.text_rows(&batch);
                let texts = rows
                    .iter()
                    .map(|(q, d)| (*q, d.as_ref()))
                    .collect::<Vec<_>>();
                self.probabilities(&texts, start, timeout)?
            }
            RerankDialect::RerankScore => {
                return Err(inference_error(
                    "the probability endpoint must be deployed with the MemoryH task instruction",
                ));
            }
            _ => self.completions(
                self.prompt.decision_ids()?,
                prepared.prompts(),
                start,
                timeout,
            )?,
        };
        batch.extra_windows.set(prepared.extra_owners.len());
        Ok(super::yuanbao::pool(scores, &prepared.extra_owners))
    }
}
struct Settings {
    base: String,
    model: String,
    key: Option<String>,
    dialect: Option<String>,
}
fn settings(role: &str) -> Result<Option<Settings>> {
    let get = |field| match std::env::var(format!("MEMORYH_{role}_{field}")) {
        Ok(s) => Ok(Some(s)),
        Err(std::env::VarError::NotPresent) => Ok(None),
        Err(e) => Err(inference_error(e)),
    };
    let (base, model, key) = (get("BASE_URL")?, get("MODEL")?, get("API_KEY")?);
    let dialect = if role == "RERANK" {
        get("DIALECT")?
    } else {
        None
    };
    match (base, model, key, dialect) {
        (None, None, None, None) => Ok(None),
        (Some(base), Some(model), key, dialect) => Ok(Some(Settings {
            base,
            model,
            key,
            dialect,
        })),
        _ => Err(inference_error(format!(
            "MEMORYH_{role}_BASE_URL and MODEL required"
        ))),
    }
}
pub(super) fn embedding_from_env() -> Result<Option<Arc<dyn EmbeddingAdapter>>> {
    settings("EMBED")?
        .map(|s| {
            Ok(Arc::new(HttpEmbeddingAdapter::new(
                &s.base,
                &s.model,
                s.key.as_deref(),
            )?) as _)
        })
        .transpose()
}
pub(super) fn rerank_from_env(dir: &Path) -> Result<Option<Arc<dyn RerankAdapter>>> {
    settings("RERANK")?
        .map(|s| {
            let dialect = match s.dialect.as_deref().unwrap_or("vllm_completions") {
                "vllm_completions" => RerankDialect::VllmCompletions,
                "sglang" => RerankDialect::Sglang,
                "rerank_score" => RerankDialect::RerankScore,
                _ => return Err(inference_error("unknown MEMORYH_RERANK_DIALECT")),
            };
            Ok(Arc::new(HttpRerankAdapter::new(
                &s.base,
                &s.model,
                s.key.as_deref(),
                dialect,
                dir,
            )?) as _)
        })
        .transpose()
}
