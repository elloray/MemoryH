//! Local Qwen semantic recall, independent keyword recall and cross-encoder reranking.
mod encoder;
mod evidence;
mod inventory;
pub use evidence::{Date, QueryContext, session_date};
use rayon::prelude::*;
pub use splitter::QueryIntent;
use std::collections::{BTreeMap, BTreeSet};

mod rerank;
mod splitter;
use crate::retrieval::scann::{ScannLibrary, VectorIndex};
pub use crate::retrieval::{RecallHit, VariantRecall};
use std::time::{Duration, Instant};
mod yuanbao;
pub use yuanbao::MEMORY_INSTRUCTION;

use std::fs::{File, OpenOptions};
use std::io::ErrorKind;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use crate::inference::{apply_encoded, inference_error};
use crate::{Mutation, Options, Query, Record, Result, SharedStore, Store};
pub use encoder::Qwen3Embedding;
use rerank::CrossEncoder;

enum Reranker {
    MiniLm(CrossEncoder),
    Yuanbao(yuanbao::Yuanbao),
}

impl Reranker {
    fn score(&mut self, pairs: &[(&str, &str)]) -> Result<Vec<f32>> {
        match self {
            Self::MiniLm(model) => model.score(pairs),
            Self::Yuanbao(model) => model.score(pairs),
        }
    }
}

pub use crate::retrieval::scann::RecallOptions;
const TOP_K: usize = 3;
const MODEL_MARKER: &str = "QWEN3_EMBEDDING_06B_INT8_V1";

/// Resident models can be shared by multiple store handles.
#[derive(Clone)]
pub struct QwenModels {
    encoder: Arc<Qwen3Embedding>,
    reranker: Arc<Mutex<Reranker>>,
    splitter: splitter::Splitter,
    scann_library: PathBuf,
    recall: RecallOptions,
    aspect_limit: usize,
    inventory: InventoryOptions,
}

impl QwenModels {
    pub fn with_recall_options(mut self, options: RecallOptions) -> Self {
        self.recall = options;
        self
    }

    /// Override the local Qwen3.5-2B endpoint for this set of models.
    pub fn with_splitter(mut self, address: std::net::SocketAddr) -> Result<Self> {
        self.splitter = splitter::Splitter::new(address)?;
        Ok(self)
    }

    /// Override the native ScaNN library location before opening a store.
    pub fn with_scann(mut self, library: impl AsRef<Path>) -> Result<Self> {
        self.scann_library = library.as_ref().canonicalize()?;
        Ok(self)
    }

    /// Configure Qwen3.5-2B and ScaNN alongside the resident ONNX models.
    pub fn load(
        encoder: impl AsRef<Path>,
        reranker: impl AsRef<Path>,
        runtime: impl AsRef<Path>,
        threads: usize,
    ) -> Result<Self> {
        Self::load_with_instruction(encoder, reranker, runtime, threads, None)
    }

    /// Use the memory prompt by default. A custom instruction applies only to Yuanbao.
    pub fn load_with_instruction(
        encoder: impl AsRef<Path>,
        reranker: impl AsRef<Path>,
        runtime: impl AsRef<Path>,
        threads: usize,
        instruction: Option<&str>,
    ) -> Result<Self> {
        let splitter = splitter::Splitter::from_env()?;
        let runtime = runtime.as_ref();
        let dir = reranker.as_ref();
        let ranker = if std::env::var_os("MEMORYH_YUANBAO_MPS_DIR").is_some()
            || dir.join("yuanbao.onnx").try_exists()?
        {
            Reranker::Yuanbao(yuanbao::Yuanbao::load(
                dir,
                runtime,
                threads,
                instruction.unwrap_or(MEMORY_INSTRUCTION),
            )?)
        } else if instruction.is_some() {
            return Err(inference_error(
                "custom instruction requires a Yuanbao reranker",
            ));
        } else {
            Reranker::MiniLm(CrossEncoder::load(dir, runtime, threads)?)
        };
        Ok(Self {
            encoder: Arc::new(Qwen3Embedding::load(encoder.as_ref(), runtime, threads)?),
            reranker: Arc::new(Mutex::new(ranker)),
            splitter,
            scann_library: ScannLibrary::default_path(),
            recall: RecallOptions::default(),
            aspect_limit: positive_setting("MEMORYH_ASPECT_CANDIDATES", 40)?,
            inventory: InventoryOptions {
                window: positive_setting("MEMORYH_INVENTORY_WINDOW", 40)?,
                budget: Duration::from_secs(
                    positive_setting("MEMORYH_INVENTORY_BUDGET_SECS", 30)? as u64
                ),
            },
        })
    }
}

#[derive(Default)]
pub struct SearchProfile {
    pub records: Vec<Record>,
    pub variants: Vec<String>,
    pub bm25_keywords: Vec<String>,
    pub neighbor_candidates: usize,
    pub candidate_count: usize,
    /// Full candidate order for the requested k, including selected originals first.
    pub ranked_ids: Vec<String>,
    pub scored_pairs: usize,
    /// Per variant, in the same order as variants, before candidate deduplication.
    pub recall_lanes: Vec<VariantRecall>,
    pub intent: QueryIntent,
    /// Evidence identities extracted for inventory selection, keyed by candidate ID.
    pub inventory_facts: BTreeMap<String, BTreeSet<String>>,
    pub inventory_skipped_chunks: usize,
    pub inventory_skipped_matches: usize,
    pub inventory_budget_exhausted: bool,
    pub inventory_time: Duration,
    /// Set when the optional inventory stage returned the original reranker order.
    pub inventory_fallback: Option<String>,
    pub split: Duration,
    pub encode: Duration,
    pub recall: Duration,
    /// Wall time for vector search across all variants, included in recall.
    pub vector: Duration,
    pub rerank: Duration,
    /// Time spent scoring whole-question and subquestion/document pairs with the cross-encoder.
    pub model_scoring: Duration,
}

#[derive(Clone)]
pub struct QwenStore {
    store: SharedStore,
    scann: Arc<VectorIndex>,
    models: QwenModels,
}

impl QwenStore {
    pub fn open(path: impl AsRef<Path>, options: Options, models: QwenModels) -> Result<Self> {
        let path = path.as_ref();
        let scann = ScannLibrary::load(&models.scann_library, models.recall)?;
        let store = Store::open(path, options)?;
        bind_model(path, &store)?;
        let store = store.into_shared();
        let scann = Arc::new(VectorIndex::open(store.clone(), scann)?);
        Ok(Self {
            store,
            scann,
            models,
        })
    }

    pub fn apply(&self, mutations: &[Mutation]) -> Result<u64> {
        let revision = apply_encoded(&self.store, mutations, |texts| {
            self.models.encoder.embed(texts)
        })?;
        if !mutations.is_empty() {
            self.scann.after_commit();
        }
        Ok(revision)
    }

    /// Inventory queries return up to five originals. Other intents default to three.
    pub fn retrieve(&self, question: &str) -> Result<Vec<Record>> {
        self.retrieve_with_context(question, &QueryContext::default())
    }

    /// Return up to k reranked originals from the same deduplicated candidate pool.
    pub fn retrieve_top_k(&self, question: &str, k: usize) -> Result<Vec<Record>> {
        Ok(self.retrieve_profiled(question, k)?.records)
    }

    pub fn retrieve_profiled(&self, question: &str, k: usize) -> Result<SearchProfile> {
        self.retrieve_profiled_with_context(question, Some(k), &QueryContext::default())
    }

    pub fn retrieve_with_context(
        &self,
        question: &str,
        context: &QueryContext,
    ) -> Result<Vec<Record>> {
        Ok(self
            .retrieve_profiled_with_context(question, None, context)?
            .records)
    }

    pub fn retrieve_profiled_with_context(
        &self,
        question: &str,
        k: Option<usize>,
        context: &QueryContext,
    ) -> Result<SearchProfile> {
        if k == Some(0) || question.trim().is_empty() {
            return Ok(SearchProfile::default());
        }
        let (snapshot, heads) = self.store.retrieval_with_heads()?;
        let base = self.scann.current();
        let (plan, direct) = std::thread::scope(|scope| {
            let task = scope.spawn(|| {
                let now = Instant::now();
                self.models
                    .splitter
                    .plan(question)
                    .map(|plan| (plan, now.elapsed()))
            });
            let now = Instant::now();
            let direct = self
                .models
                .encoder
                .embed(&[question])
                .map(|v| (v, now.elapsed()));
            (task.join().expect("splitter panicked"), direct)
        });
        let (plan, split) = plan?;
        let (mut vectors, mut encode) = direct?;
        let personal = plan.personal_category.is_some();
        let mut variants = plan.variants;
        if plan.intent == QueryIntent::Recommendation {
            let angle = if question
                .chars()
                .any(|c| ('\u{3400}'..='\u{9fff}').contains(&c))
            {
                "用户已经拥有的设备、习惯或偏好，哪些能让这个建议更有针对性？"
            } else {
                "Which devices, habits or preferences the user already has would make this advice more useful?"
            };
            variants.insert(1, format!("{question}\n{angle}"));
        }
        let rerank_queries = variants.len();
        let category_lane = plan
            .inventory_probe
            .as_ref()
            .and(plan.personal_category.as_deref());
        variants.extend(plan.inventory_probe);
        let k = k.unwrap_or(if plan.intent == QueryIntent::Inventory {
            5
        } else {
            TOP_K
        });
        let now = Instant::now();
        // INT8 query embeddings retain singleton activation ranges.
        let additional: Result<Vec<_>> = variants[1..]
            .par_iter()
            .map(|variant| self.models.encoder.embed(&[variant]))
            .collect();
        vectors.extend(additional?.into_iter().flatten());
        encode += now.elapsed();
        let start = Instant::now();
        let lexical = if personal {
            inventory::inventory_lexical(question, &plan.keywords)
        } else {
            std::iter::once(question)
                .chain(plan.keywords.iter().map(String::as_str))
                .collect::<Vec<_>>()
                .join(" ")
        };
        let queries: Vec<_> = variants
            .iter()
            .zip(&vectors)
            .enumerate()
            .map(|(i, (v, embedding))| Query {
                text: if i == 0 { &lexical } else { v },
                embedding: Some(embedding),
            })
            .collect();
        let mut pool = snapshot.candidates(&queries, &self.scann.library, &base, category_lane)?;
        let whole = &pool.lanes[0];
        let whole_head: BTreeSet<_> = whole
            .vector
            .iter()
            .take(8)
            .chain(whole.keyword.iter().take(8))
            .map(|h| h.id.as_str())
            .collect();
        let original_count = pool.ids.len();
        let anchor_count = k.clamp(4, 12);
        for lane in &pool.lanes {
            for hit in lane
                .vector
                .iter()
                .take(anchor_count)
                .chain(lane.keyword.iter().take(anchor_count))
            {
                for key in evidence::neighbor_keys(snapshot.key_of(&hit.id)) {
                    if let Some(id) = heads.get(&key) {
                        pool.ids.push(id.clone());
                    }
                }
            }
        }
        pool.ids.sort_unstable();
        pool.ids.dedup();
        let scopes: Vec<_> = pool.lanes[1..rerank_queries]
            .iter()
            .map(|lane| aspect_candidates(&pool.ids, lane, &whole_head, self.models.aspect_limit))
            .collect();
        let lookup_heads = (plan.intent == QueryIntent::Lookup).then_some(heads);
        drop(base);
        let inventory_index = personal.then_some(snapshot);
        let mut records = self.store.recalled_records(&pool.ids)?;
        let mut recall = start.elapsed();
        let candidate_count = records.len();
        let start = Instant::now();
        let focus = plan.personal_category.as_deref().map(|category| {
            inventory::InventoryPassages::new(&records, question, category, &plan.keywords)
        });
        let documents = match &focus {
            Some(passages) => passages.documents(context, &records),
            None => evidence::documents(context, &records),
        };
        let mut questions: Vec<_> = variants.iter().map(|q| context.query(q)).collect();
        let asked = context.query(question);
        if personal {
            // Keep the original subject, tense and qualifying actions in the main score.
            let target = &question.trim_start()["how many ".len()..];
            questions[0] = context.query(&format!("Which {target}"));
        }
        let mut pairs: Vec<_> = documents
            .iter()
            .map(|doc| (questions[0].as_str(), doc.as_str()))
            .collect();
        for (scope, query) in scopes.iter().zip(&questions[1..]) {
            pairs.extend(
                scope
                    .iter()
                    .map(|&i| (query.as_str(), documents[i].as_str())),
            );
        }
        let scored_pairs = pairs.len();
        let mut ranker = self.models.reranker.lock().unwrap();
        let scoring_start = Instant::now();
        let scores = ranker.score(&pairs)?;
        let model_scoring = scoring_start.elapsed();
        let yuanbao = matches!(&*ranker, Reranker::Yuanbao(_));
        drop(ranker);
        let (direct, mut remaining) = scores.split_at(candidate_count);
        let aspects: Vec<_> = scopes
            .iter()
            .map(|scope| {
                let (subset, rest) = remaining.split_at(scope.len());
                remaining = rest;
                let mut aligned = vec![f32::NEG_INFINITY; candidate_count];
                for (&i, &score) in scope.iter().zip(subset) {
                    aligned[i] = score;
                }
                aligned
            })
            .collect();
        let mut order = evidence::evidence_order(direct, &aspects);
        evidence::diversify(&mut order, &records, direct, k);
        evidence::retain_channel_winners(&mut order, &pool.ids, &pool.lanes[0], direct, k);
        if let (Some(passages), Some(index)) = (&focus, inventory_index) {
            let vectors = pool
                .ids
                .iter()
                .map(|id| index.embedding_of(id))
                .collect::<Vec<_>>();
            passages.fuse(&mut order, &records, &pool.lanes[0], &vectors);
        }
        let inventory_start = Instant::now();
        let inventory = if plan.intent == QueryIntent::Inventory {
            let relevant = |i: usize| {
                !yuanbao || direct[i] >= 0. || aspects.iter().any(|scores| scores[i] >= 0.)
            };
            let mut window = self.models.inventory.select(&order, k, |i| {
                relevant(i) || focus.as_ref().is_some_and(|p| p.supports(i))
            });
            let extraction_focus = focus.as_ref().filter(|p| {
                candidate_count > self.models.inventory.window
                    && window
                        .indices
                        .iter()
                        .filter(|&&i| p.best(i).is_some())
                        .take(4)
                        .count()
                        == 4
            });
            if let Some(passages) = extraction_focus {
                passages.select_sources(&mut window.indices, &records, window.slots, relevant);
            }
            select_inventory(
                &self.models.splitter,
                &asked,
                context,
                &records,
                &mut order,
                window,
                extraction_focus,
            )
        } else {
            InventorySelection::default()
        };
        let inventory_time = if plan.intent == QueryIntent::Inventory {
            inventory_start.elapsed()
        } else {
            Duration::ZERO
        };
        let mut bridge_read = Duration::ZERO;
        if let Some(heads) = lookup_heads {
            let extra = evidence::lookup_bridges(&mut order, &records, &heads, direct, &aspects, k);
            if !extra.is_empty() {
                let read = Instant::now();
                records.extend(self.store.recalled_records(&extra)?);
                bridge_read = read.elapsed();
                recall += bridge_read;
                pool.ids.extend(extra);
            }
        }
        let total_candidates = records.len();
        let ranked_ids = order
            .iter()
            .map(|&i| std::mem::take(&mut pool.ids[i]))
            .collect();
        // Move the selected originals without cloning potentially long session bodies.
        let mut records: Vec<_> = records.into_iter().map(Some).collect();
        let records = order
            .into_iter()
            .take(k)
            .map(|i| records[i].take().unwrap())
            .collect();
        Ok(SearchProfile {
            records,
            variants,
            bm25_keywords: plan.keywords,
            neighbor_candidates: total_candidates - original_count,
            candidate_count: total_candidates,
            ranked_ids,
            scored_pairs,
            recall_lanes: pool.lanes,
            intent: plan.intent,
            inventory_facts: inventory.facts,
            inventory_skipped_chunks: inventory.skipped_chunks,
            inventory_skipped_matches: inventory.skipped_matches,
            inventory_budget_exhausted: inventory.budget_exhausted,
            inventory_time,
            inventory_fallback: inventory.fallback,
            split,
            encode,
            recall,
            vector: pool.vector_time,
            rerank: start.elapsed() - bridge_read,
            model_scoring,
        })
    }
}

#[derive(Clone, Copy)]
struct InventoryOptions {
    window: usize,
    budget: Duration,
}

struct InventoryWindow {
    indices: Vec<usize>,
    slots: usize,
    budget: Duration,
}

impl InventoryOptions {
    fn select(
        self,
        order: &[usize],
        k: usize,
        supports: impl Fn(usize) -> bool,
    ) -> InventoryWindow {
        let head = &order[..order.len().min(self.window)];
        // In a large pool the diversity step can bring clearly off-topic turns into
        // the head. Use Yuanbao's existing yes/no decision for fact extraction only.
        let mut indices: Vec<_> = head
            .iter()
            .copied()
            .filter(|&i| order.len() <= self.window || supports(i))
            .collect();
        if indices.is_empty() {
            indices.extend_from_slice(head);
        }
        InventoryWindow {
            indices,
            slots: k.min(head.len()),
            budget: self.budget,
        }
    }
}

#[derive(Default)]
struct InventorySelection {
    facts: BTreeMap<String, BTreeSet<String>>,
    skipped_chunks: usize,
    skipped_matches: usize,
    budget_exhausted: bool,
    fallback: Option<String>,
}

fn select_inventory(
    splitter: &splitter::Splitter,
    asked: &str,
    context: &QueryContext,
    records: &[Record],
    order: &mut Vec<usize>,
    window: InventoryWindow,
    focus: Option<&inventory::InventoryPassages<'_>>,
) -> InventorySelection {
    use splitter::CompletionError;
    let mut result = InventorySelection::default();
    let Some(deadline) = Instant::now().checked_add(window.budget) else {
        result.fallback = Some("invalid inventory deadline".into());
        return result;
    };
    // Visit the first chunk of each original before revisiting a long record.
    let mut work: Vec<_> = window
        .indices
        .iter()
        .map(|&i| {
            let body = &records[i].memory.body;
            let assistant = body
                .split_once(':')
                .is_some_and(|(speaker, _)| speaker.trim().eq_ignore_ascii_case("assistant"));
            let long = body.len() > splitter::CHUNK_BYTES;
            let list = assistant
                && long
                && body
                    .lines()
                    .filter(|line| {
                        let line = line.trim_start();
                        line.starts_with(['-', '*', '•'])
                            || line
                                .trim_start_matches(|c: char| c.is_ascii_digit())
                                .strip_prefix(['.', ')'])
                                .is_some()
                    })
                    .take(3)
                    .count()
                    >= 3;
            (
                (assistant, long),
                i,
                splitter::chunks(focus.and_then(|p| p.best(i)).unwrap_or(body)).take(if list {
                    1
                } else {
                    usize::MAX
                }),
            )
        })
        .collect();
    work.sort_by_key(|(priority, _, _)| *priority);
    let mut known = Vec::new();
    let mut pending = Vec::new();
    let mut facts = vec![BTreeSet::new(); records.len()];
    'rounds: loop {
        let (lists, round): (Vec<_>, Vec<_>) = work
            .iter_mut()
            .filter_map(|(_, i, chunks)| chunks.next().map(|c| (*i, c)))
            .partition(|&(i, text)| focus.is_some_and(|p| p.enumerates(i, text)));
        if lists.is_empty() && round.is_empty() {
            break;
        }
        // Give an explicit list its own item-array extraction. Group short
        // statements across the remaining originals to share the request.
        for (group, compact) in lists
            .chunks(1)
            .map(|g| (g, false))
            .chain(round.chunks(4).map(|g| (g, true)))
        {
            if Instant::now() >= deadline {
                result.budget_exhausted = true;
                break 'rounds;
            }
            let sources: Vec<_> = group
                .iter()
                .map(|&(i, text)| splitter::InventoryChunk {
                    // A short original can name the category or owner in the sentence before its list.
                    text: if !compact && records[i].memory.body.len() <= splitter::CHUNK_BYTES {
                        &records[i].memory.body
                    } else {
                        text
                    },
                    header: context.header(&records[i]),
                    day: context.date_of(&records[i]),
                })
                .collect();
            let personal_statements = compact
                && focus.is_some_and(|p| group.iter().all(|&(i, text)| p.best(i) == Some(text)));
            let extracted =
                match splitter.extract_group(asked, &sources, deadline, personal_statements) {
                    Ok(groups) => groups,
                    Err(error) => {
                        result.fallback = Some(error.to_string());
                        return result;
                    }
                };
            for (&(i, _), extraction) in group.iter().zip(extracted) {
                let splitter::ExtractedChunk::Verified(items) = extraction else {
                    result.skipped_chunks += 1;
                    continue;
                };
                if focus.is_some() {
                    pending.extend(items.into_iter().map(|fact| (i, fact)));
                    continue;
                }
                for item in items {
                    match splitter.identify(asked, item, &mut known, deadline) {
                        Ok(identity) => {
                            facts[i].insert(identity);
                        }
                        Err(CompletionError::Timeout) => result.skipped_matches += 1,
                        Err(error) => {
                            result.fallback = Some(crate::Error::from(error).to_string());
                            return result;
                        }
                    }
                }
            }
        }
    }
    if !pending.is_empty() {
        match splitter.identify_batch(asked, &pending, deadline) {
            Ok(identities) => {
                for ((i, _), identity) in pending.into_iter().zip(identities) {
                    if let Some(id) = identity {
                        facts[i].insert(id);
                    } else {
                        result.skipped_matches += 1;
                    }
                }
            }
            Err(error) => {
                result.fallback = Some(error.to_string());
                return result;
            }
        }
    }
    result.budget_exhausted |= Instant::now() >= deadline;
    if facts.iter().all(BTreeSet::is_empty)
        && (result.skipped_chunks + result.skipped_matches > 0 || result.budget_exhausted)
    {
        result.fallback =
            Some("No verified inventory evidence within the chunk and time limits".into());
    } else {
        result.facts = window
            .indices
            .iter()
            .map(|&i| (records[i].memory.id.clone(), facts[i].clone()))
            .collect();
        *order = evidence::cover_facts(std::mem::take(order), &facts, window.slots);
    }
    result
}

fn positive_setting(name: &str, default: usize) -> Result<usize> {
    match std::env::var_os(name) {
        None => Ok(default),
        Some(s) => s
            .to_str()
            .and_then(|s| s.parse::<usize>().ok())
            .filter(|&n| n > 0)
            .ok_or_else(|| inference_error(format!("{name} must be a positive integer"))),
    }
}

/// Alternate semantic and lexical ranks, deduplicating before charging the limit.
/// Small pools retain exhaustive aspect scoring, including hits from the other views.
fn aspect_candidates(
    ids: &[String],
    lane: &VariantRecall,
    whole_head: &BTreeSet<&str>,
    limit: usize,
) -> Vec<usize> {
    if ids.len() <= limit {
        return (0..ids.len()).collect();
    }
    let mut selected = BTreeSet::new();
    let mut deferred = Vec::new();
    for rank in 0..lane.vector.len().max(lane.keyword.len()) {
        for hit in [lane.vector.get(rank), lane.keyword.get(rank)]
            .into_iter()
            .flatten()
        {
            let i = ids.binary_search(&hit.id).expect("recall lane ID in union");
            if selected.len() >= limit.div_ceil(2) && whole_head.contains(hit.id.as_str()) {
                deferred.push(i);
            } else {
                selected.insert(i);
            }
            if selected.len() == limit {
                return selected.into_iter().collect();
            }
        }
    }
    for i in deferred {
        selected.insert(i);
        if selected.len() == limit {
            break;
        }
    }
    selected.into_iter().collect()
}

fn bind_model(path: &Path, store: &Store) -> Result<()> {
    let marker = path.join(MODEL_MARKER);
    if store
        .index
        .retrieval
        .dimension
        .is_some_and(|d| d != encoder::DIMENSION)
        || (store.revision() > 0 && !marker.is_file())
    {
        return Err(inference_error(
            "existing store has a different or unknown embedding model; re-encode its originals in a new Qwen store",
        ));
    }
    match OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&marker)
    {
        Ok(file) => {
            file.sync_all()?;
            File::open(path)?.sync_all()?;
        }
        Err(err) if err.kind() == ErrorKind::AlreadyExists && marker.is_file() => {}
        Err(err) => return Err(err.into()),
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Memory;

    #[test]
    fn inventory_extracts_supported_candidates_without_losing_slots_or_emptying_weak_pools() {
        let options = InventoryOptions {
            window: 3,
            budget: Duration::from_secs(30),
        };
        let order = [4, 1, 3, 2, 0];
        let selected = options.select(&order, 5, |i| i == 1);
        assert_eq!(selected.indices, [1]);
        assert_eq!(selected.slots, 3);
        assert_eq!(options.select(&order, 2, |_| false).indices, [4, 1, 3]);
        assert_eq!(options.select(&order[..2], 2, |_| false).indices, [4, 1]);
    }
    #[test]
    fn aspect_shortlist_deduplicates_before_charging_the_budget() {
        let ids: Vec<_> = ["a", "b", "c", "d", "e"].map(str::to_owned).to_vec();
        let hit = |id: &str| RecallHit {
            id: id.into(),
            score: 1.,
        };
        let lane = VariantRecall {
            vector: vec![hit("d"), hit("a"), hit("e")],
            keyword: vec![hit("d"), hit("b")],
        };
        assert_eq!(
            aspect_candidates(&ids, &lane, &BTreeSet::new(), 3),
            [0, 1, 3]
        );
        assert_eq!(
            aspect_candidates(&ids, &lane, &BTreeSet::new(), 5),
            [0, 1, 2, 3, 4]
        );
    }

    #[test]
    fn rejects_unmarked_vectors_even_with_a_matching_dimension() {
        let dir = tempfile::tempdir().unwrap();
        let mut store = Store::open(dir.path(), Options::default()).unwrap();
        let memory = Memory {
            id: "1".into(),
            key: "k".into(),
            source: "s".into(),
            body: "b".into(),
        };
        store
            .apply_with_embeddings(
                &[Mutation::Put(memory)],
                &[Some(&[1.0; encoder::DIMENSION])],
            )
            .unwrap();
        assert!(bind_model(dir.path(), &store).is_err());
        assert!(!dir.path().join(MODEL_MARKER).exists());
    }
}
