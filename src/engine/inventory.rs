use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::time::{Duration, Instant};

use super::{QueryContext, distilled, evidence, llm, splitter};
use crate::Record;

#[derive(Clone, Copy)]
pub(in crate::engine) struct InventoryOptions {
    pub(in crate::engine) window: usize,
    pub(in crate::engine) budget: Duration,
}

pub(in crate::engine) struct InventoryWindow {
    pub(in crate::engine) indices: Vec<usize>,
    pub(in crate::engine) slots: usize,
    pub(super) budget: Duration,
}

impl InventoryOptions {
    pub(in crate::engine) fn select(
        self,
        order: &[usize],
        records: &[Record],
        k: usize,
        supports: impl Fn(usize) -> bool,
    ) -> InventoryWindow {
        let head = &order[..order.len().min(self.window)];
        // A user can mention an acquisition in passing in an otherwise weak turn.
        // Repeated sessions leave room in the first round for the next ranked
        // session in the same bounded window. Keep all Top-20 sessions first.
        let mut sessions = HashMap::new();
        for (rank, &i) in head.iter().enumerate() {
            if sessions.len() == evidence::INVENTORY_HEAD {
                break;
            }
            sessions
                .entry(evidence::session_key(&records[i]))
                .or_insert(rank);
        }
        let mut represented = BTreeSet::new();
        let representatives: HashMap<_, _> = head
            .iter()
            .copied()
            .filter_map(|i| {
                let r = &records[i];
                if evidence::record_role(r) != Some("user") {
                    return None;
                }
                let session = evidence::session_key(r);
                let &rank = sessions.get(&session)?;
                if represented.insert(session) {
                    Some((i, usize::from(rank >= evidence::INVENTORY_HEAD)))
                } else if evidence::turn(&r.memory.index_key()).is_some_and(|(_, n, _)| n == 0) {
                    // Later advice may outrank the opening user turn containing the premise.
                    Some((i, 2))
                } else {
                    None
                }
            })
            .collect();
        let exhaustive = order.len() <= self.window
            || (representatives.is_empty() && !head.iter().any(|&i| supports(i)));
        let mut visits = HashMap::<_, usize>::new();
        // Compute rounds in ranked order, before sorting. Ties keep their input rank.
        let mut schedule: Vec<_> = head
            .iter()
            .copied()
            .filter(|&i| exhaustive || representatives.contains_key(&i) || supports(i))
            .map(|i| {
                let r = &records[i];
                let assistant = matches!(evidence::record_role(r), Some("assistant" | "system"));
                let visit = visits
                    .entry((assistant, evidence::session_key(r)))
                    .or_default();
                let priority = (
                    representatives.get(&i).copied().unwrap_or(3),
                    assistant,
                    *visit,
                );
                *visit += 1;
                (priority, i)
            })
            .collect();
        schedule.sort_by_key(|(priority, _)| *priority);
        InventoryWindow {
            indices: schedule.into_iter().map(|(_, i)| i).collect(),
            slots: k.min(head.len()),
            budget: self.budget,
        }
    }
}

#[derive(Default)]
pub(in crate::engine) struct InventorySelection {
    pub(super) cached_records: usize,
    pub(super) online_records: usize,
    pub(super) facts: BTreeMap<String, BTreeSet<String>>,
    pub(super) skipped_chunks: usize,
    pub(super) skipped_matches: usize,
    pub(super) budget_exhausted: bool,
    pub(super) fallback: Option<String>,
}

pub(super) struct CachedInventory<'a> {
    pub(super) side: &'a distilled::Snapshot,
    pub(super) yuanbao_scores: Option<&'a [f32]>,
}

pub(super) fn select_inventory(
    splitter: &splitter::Splitter,
    query: splitter::InventoryQuery<'_>,
    context: &QueryContext,
    records: &[Record],
    order: &mut Vec<usize>,
    window: InventoryWindow,
    cache: Option<CachedInventory<'_>>,
) -> InventorySelection {
    use std::sync::atomic::{AtomicUsize, Ordering};
    let mut result = InventorySelection::default();
    let Some(deadline) = Instant::now().checked_add(window.budget) else {
        result.fallback = Some("invalid inventory deadline".into());
        return result;
    };
    let mut pending = Vec::new();
    let mut extraction_error = None;
    let (cached, mut tail): (Vec<_>, Vec<_>) = window.indices.iter().copied().partition(|&i| {
        cache.as_ref().is_some_and(|cache| {
            let side = cache.side;
            records[i].revision <= side.through_revision
                || side.atoms.contains_key(&records[i].memory.id)
        })
    });
    result.cached_records = cached.len();
    result.online_records = tail.len();
    if let Some(CachedInventory {
        side,
        yuanbao_scores,
    }) = cache
    {
        let filters = query.filters;
        if !cached.is_empty() && filters.is_empty() {
            result.fallback =
                Some("Planner supplied no inventory filters for indexed originals".into());
        }
        for i in cached {
            let atoms = match side.atoms.get(&records[i].memory.id) {
                Ok(atoms) => atoms,
                Err(error) => {
                    result.fallback = Some(error.to_string());
                    result.cached_records -= 1;
                    result.online_records += 1;
                    tail.push(i);
                    continue;
                }
            };
            if let Some(atoms) = atoms {
                use splitter::atoms::TopicSupport;
                let support = if yuanbao_scores.is_some_and(|scores| scores[i] >= 2.) {
                    if atoms.len() == 1 && filters.len() == 1 {
                        TopicSupport::StrongSingle
                    } else {
                        TopicSupport::StrongMixed
                    }
                } else {
                    TopicSupport::Tags
                };
                pending.extend(
                    atoms
                        .iter()
                        .filter_map(|a| a.fact(&records[i], context, filters, support))
                        .map(|f| (i, f)),
                );
            }
        }
    }
    // Visit the first chunk of each original before revisiting a long record.
    let bodies: Vec<_> = tail
        .iter()
        .map(|&i| records[i].memory.evidence_body())
        .collect();
    let mut work: Vec<_> = tail
        .iter()
        .zip(&bodies)
        .map(|(&i, body)| {
            let assistant = evidence::role_body(body).0 == Some("assistant");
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
                assistant,
                i,
                splitter::chunks(body).take(if list { 1 } else { usize::MAX }),
            )
        })
        .collect();
    let mut facts = vec![BTreeSet::new(); records.len()];
    'rounds: loop {
        let round: Vec<_> = work
            .iter_mut()
            .filter_map(|(priority, i, chunks)| chunks.next().map(|c| (*priority, (*i, c))))
            .collect();
        if round.is_empty() {
            break;
        }
        // Group short statements across originals to share the request.
        if Instant::now() >= deadline {
            result.budget_exhausted = true;
            break 'rounds;
        }
        for tier in round.chunk_by(|a, b| a.0 == b.0) {
            let round: Vec<_> = tier.iter().map(|item| item.1).collect();
            let retry_unsupported = pending.is_empty();
            let sources: Vec<_> = round
                .iter()
                .map(|&(i, text)| splitter::InventoryChunk {
                    text,
                    session: evidence::session_key(&records[i]).into_owned(),
                    day: context.date_of(&records[i]),
                })
                .collect();
            // Keep dated events and the premise that locates them in one source.
            // Independent premises still run concurrently on the available lanes.
            let dated = query.has_date_bound();
            let groups = splitter::InventoryChunk::batches(&sources, |pos| {
                let record = &records[round[pos].0];
                dated
                    && evidence::record_role(record) == Some("user")
                    && evidence::turn(&record.memory.index_key())
                        .is_some_and(|(_, turn, _)| turn == 0)
                    && !splitter::single_sentence(sources[pos].text)
            });
            let extract = |range: std::ops::Range<usize>| {
                if Instant::now() >= deadline {
                    return Ok(None);
                }
                splitter
                    .extract_group(query, &sources[range], deadline, retry_unsupported)
                    .map(Some)
            };
            let next = AtomicUsize::new(0);
            let lane = || {
                let mut done = Vec::new();
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    let Some(group) = groups.get(i) else { break };
                    done.push((i, extract(group.clone())));
                }
                done
            };
            let mut extracted = std::thread::scope(|scope| {
                let lanes = splitter
                    .router
                    .foreground_lanes(llm::LlmRole::Inventory)
                    .min(groups.len());
                let tasks: Vec<_> = (1..lanes).map(|_| scope.spawn(lane)).collect();
                let mut items = lane();
                for task in tasks {
                    items.extend(task.join().expect("inventory extraction panicked"));
                }
                items
            });
            extracted.sort_unstable_by_key(|(i, _)| *i);
            for (range, (_, answer)) in groups.into_iter().zip(extracted) {
                let group = &round[range];
                let extracted = match answer {
                    Ok(Some(items)) => items,
                    Ok(None) => {
                        result.budget_exhausted = true;
                        result.skipped_chunks += group.len();
                        continue;
                    }
                    Err(e) => {
                        extraction_error.get_or_insert_with(|| e.to_string());
                        result.skipped_chunks += group.len();
                        continue;
                    }
                };
                for (&(i, _), extraction) in group.iter().zip(extracted) {
                    result.skipped_chunks += usize::from(extraction.incomplete);
                    pending.extend(extraction.facts.into_iter().map(|item| (i, item)));
                }
            }
        }
    }
    let labels = if result.cached_records > 0 {
        splitter::exact_labels(&pending)
    } else {
        splitter.identify_cluster(query.question, &pending, deadline)
    };
    for ((i, _), label) in pending.into_iter().zip(labels) {
        facts[i].insert(label);
    }
    result.budget_exhausted |= Instant::now() >= deadline;
    if facts.iter().all(BTreeSet::is_empty)
        && (result.skipped_chunks + result.skipped_matches > 0 || result.budget_exhausted)
    {
        result.fallback = extraction_error.or_else(|| {
            Some("No verified inventory evidence within the chunk and time limits".into())
        });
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
