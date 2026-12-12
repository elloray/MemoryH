use super::{DistilledMeta, Snapshot, Summary};
use crate::engine::splitter::atoms::WindowAtoms;
use crate::engine::{EngineModels, bind_model, evidence::turn};
use crate::retrieval::scann::{ScannBase, ScannLibrary};
use crate::{Error, Memory, Mutation, Options, Record, Result, RevisionCursor, SharedStore, Store};
use serde::Serialize;
use std::{
    collections::BTreeSet,
    path::Path,
    sync::{
        Arc, Mutex, RwLock,
        atomic::{AtomicBool, AtomicUsize, Ordering},
        mpsc,
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

const PREFIX: &str = "__derived__/";
const INVENTORY_PREFIX: &str = "__derived__/inventory/";
const PROGRESS: &str = "__derived__/cursor";
const TARGET: &str = "__derived__/target";
const STRIDE: u64 = 20;
const OVERLAP: u64 = 4;
pub(super) const MAX_SUMMARIES: usize = 8;

pub(in crate::engine) fn validate_originals(batch: &[Mutation]) -> Result<()> {
    for mutation in batch {
        let key = match mutation {
            Mutation::Put(m) | Mutation::Replace { memory: m, .. } => &m.key,
            Mutation::Retract { key, .. } => key,
        };
        if key.starts_with(PREFIX) {
            return Err(Error::Conflict(format!("reserved derived-view key {key}")));
        }
    }
    Ok(())
}

fn encode<T: Serialize>(v: &T) -> Result<String> {
    serde_json::to_string(v).map_err(|e| Error::Corrupt(e.to_string()))
}

fn decode<T: serde::de::DeserializeOwned>(s: &str) -> Result<T> {
    serde_json::from_str(s).map_err(|e| Error::Corrupt(e.to_string()))
}

fn inventory_ids(record: &Record) -> Result<Vec<String>> {
    if !record.memory.body.is_empty() {
        return decode(&record.memory.body);
    }
    // Legacy pages predate the ID directory. Skip each JSON value without
    // materializing nested atom strings or evidence lists.
    let directory: std::collections::BTreeMap<String, serde::de::IgnoredAny> =
        decode(&record.memory.source)?;
    Ok(directory.into_keys().collect())
}

fn upsert(
    db: &mut Store,
    key: &str,
    version: u64,
    source: String,
    body: String,
) -> Result<Mutation> {
    let memory = Memory {
        meta: None,
        key: key.into(),
        id: format!("{key}@{version}"),
        source,
        body,
    };
    Ok(match db.get(key)? {
        Some(r) => Mutation::Replace {
            expected_id: r.memory.id,
            memory,
        },
        None => Mutation::Put(memory),
    })
}

#[derive(Default)]
pub(in crate::engine) struct Activity {
    foreground: Mutex<ForegroundState>,
    background: [Mutex<()>; 2],
}

struct ForegroundState {
    queries: usize,
    idle_since: Instant,
}

impl Default for ForegroundState {
    fn default() -> Self {
        Self {
            queries: 0,
            idle_since: Instant::now(),
        }
    }
}

const IDLE_GRACE: Duration = Duration::from_millis(350);

impl Activity {
    pub(in crate::engine) fn enter(&self) -> Foreground<'_> {
        self.foreground.lock().unwrap().queries += 1;
        Foreground(self)
    }

    pub(in crate::engine) fn idle<T, E>(
        &self,
        stop: &AtomicBool,
        f: impl FnOnce() -> std::result::Result<T, E>,
    ) -> std::result::Result<Option<T>, E> {
        while !stop.load(Ordering::Acquire) {
            let state = self.foreground.lock().unwrap();
            if state.queries == 0
                && state.idle_since.elapsed() >= IDLE_GRACE
                && let Some(_permit) = self.background.iter().find_map(|lock| lock.try_lock().ok())
            {
                drop(state);
                return f().map(Some);
            }
            drop(state);
            thread::park_timeout(Duration::from_millis(20));
        }
        Ok(None)
    }
}

pub(in crate::engine) struct Foreground<'a>(&'a Activity);
impl Drop for Foreground<'_> {
    fn drop(&mut self) {
        let mut state = self.0.foreground.lock().unwrap();
        state.queries -= 1;
        if state.queries == 0 {
            state.idle_since = Instant::now();
        }
    }
}

// Numeric turn keys share a stable 20-turn core with four preceding turns of context.
// All other keys are independent sessions, including historical whole-session imports.
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, serde::Serialize, serde::Deserialize)]
struct Window {
    session: String,
    core: Option<u64>,
}

impl Window {
    fn of(key: &str) -> (Self, u64) {
        match turn(key) {
            Some((prefix, n, _)) => (
                Self {
                    session: prefix.into(),
                    core: Some(n / STRIDE),
                },
                n,
            ),
            None => (
                Self {
                    session: key.into(),
                    core: None,
                },
                0,
            ),
        }
    }
    fn next_overlap(&self, n: u64) -> Option<Self> {
        self.core
            .filter(|_| n % STRIDE >= STRIDE - OVERLAP)
            .map(|core| Self {
                session: self.session.clone(),
                core: Some(core + 1),
            })
    }
    fn source_ids(
        &self,
        raw: &crate::RetrievalIndex,
        heads: &crate::storage::Heads,
    ) -> Vec<String> {
        let Some(bucket) = self.core else {
            return heads
                .get(&self.session)
                .map(str::to_owned)
                .into_iter()
                .collect();
        };
        let start = bucket * STRIDE;
        let mut has_core = false;
        let ids = raw
            .session_window(
                &self.session,
                start.saturating_sub(OVERLAP),
                start.saturating_add(STRIDE - 1),
            )
            .map(|(n, id)| {
                has_core |= n >= start;
                id.to_owned()
            })
            .collect();
        if has_core { ids } else { Vec::new() }
    }

    fn prefix(&self) -> String {
        let core = self.core.map_or_else(|| "single".into(), |n| n.to_string());
        let escape = |s: &str| {
            s.replace('%', "%25")
                .replace('/', "%2F")
                .replace('\0', "%00")
        };
        let session = match self.session.strip_prefix(crate::metadata::PREFIX) {
            Some(scoped) => format!("scoped/{}", escape(scoped)),
            None => escape(&self.session),
        };
        format!("__derived__/summary/{core}/{session}/")
    }
}

#[derive(Default)]
struct Repairs {
    revision: u64,
    notified: BTreeSet<Window>,
    pending: BTreeSet<Window>,
}

impl Repairs {
    fn request(&mut self, revision: u64, keys: &[String]) -> bool {
        if revision < self.revision {
            return false;
        }
        if revision > self.revision {
            self.notified.clear();
            self.revision = revision;
        }
        let mut wake = false;
        for key in keys {
            let (window, n) = Window::of(key);
            for w in window
                .next_overlap(n)
                .into_iter()
                .chain(std::iter::once(window))
            {
                if self.notified.insert(w.clone()) {
                    self.pending.insert(w);
                    wake = true;
                }
            }
        }
        wake
    }
}

#[derive(serde::Serialize, serde::Deserialize)]
struct Pass {
    #[serde(flatten)]
    cursor: RevisionCursor,
    after: Option<Window>,
    #[serde(default)]
    inventory: bool,
    #[serde(default)]
    canonical_turns: bool,
}
impl Pass {
    fn covers(&self, window: &Window, revision: u64) -> bool {
        revision <= self.cursor.revision() && self.after.as_ref().is_some_and(|last| window <= last)
    }
}

struct Extracted {
    window: Window,
    items: Vec<(String, DistilledMeta)>,
    atoms: WindowAtoms,
}

const WINDOWS_PER_COMMIT: usize = 16;

struct State {
    resume: Option<Pass>,
    db: Store,
    snapshot: Snapshot,
    cursor: RevisionCursor,
}

impl State {
    fn open(
        dir: &Path,
        source: &SharedStore,
        marker: &str,
        dimension: usize,
        tokenizer: Option<&crate::engine::yuanbao::CardTokenizer>,
    ) -> Result<Self> {
        let side = dir.join(".memoryh-views-v2");
        let mut db = Store::open(&side, Options::default())?;
        bind_model(&side, &db, marker, dimension)?;
        let mut progress = db
            .get(PROGRESS)?
            .map(|r| decode::<Pass>(&r.memory.source))
            .transpose()?;
        let mut resume = db
            .get(TARGET)?
            .map(|r| decode::<Pass>(&r.memory.source))
            .transpose()?;
        let layout = source.pin_layout();
        let (_, _, journal) = source.journal_snapshot()?;
        // Check the unfinished batch's WAL lineage as well as the published cursor.
        let mut valid = true;
        let mut refresh = Vec::new();
        for (key, pass) in [(PROGRESS, progress.as_mut()), (TARGET, resume.as_mut())] {
            let Some(pass) = pass else { continue };
            let previous = pass.cursor;
            if !pass.canonical_turns || !pass.cursor.rebase(dir, &journal)? {
                valid = false;
                break;
            }
            if pass.cursor != previous {
                refresh.push((key, encode(pass)?));
            }
        }
        drop(layout);
        if !valid {
            let mut stale: Vec<_> = db
                .visible_keys(db.revision())?
                .map(|(k, id)| Mutation::Retract {
                    key: k.into(),
                    expected_id: id.into(),
                })
                .collect();
            stale.sort_by_key(
                |op| matches!(op, Mutation::Retract{key,..} if key == TARGET || key == PROGRESS),
            );
            for chunk in stale.chunks(128) {
                db.apply(chunk)?;
            }
            progress = None;
            resume = None;
        } else if !refresh.is_empty() {
            // Persist legacy cursor upgrades even if there is no new raw work.
            // The next compaction can otherwise erase the only verifiable prefix.
            let version = db.revision() + 1;
            let changes = refresh
                .into_iter()
                .map(|(key, value)| upsert(&mut db, key, version, value, String::new()))
                .collect::<Result<Vec<_>>>()?;
            db.apply_derived(&changes, None)?;
        }
        let mut cursor = progress.as_ref().map(|p| p.cursor).unwrap_or_default();
        let valid_through = resume.as_ref().map_or(cursor, |p| p.cursor).revision();
        // Replay legacy summary-only cursors once. Only passes that wrote atoms can skip windows.
        if !progress.is_some_and(|p| p.inventory) {
            cursor = RevisionCursor::default();
        }
        resume = resume.filter(|p| p.inventory);
        let keys: Vec<_> = db
            .visible_keys(db.revision())?
            .filter(|(k, _)| {
                k.starts_with("__derived__/summary/") || k.starts_with(INVENTORY_PREFIX)
            })
            .map(|(k, _)| k.to_owned())
            .collect();
        let mut snapshot = Snapshot {
            tokenizer: tokenizer.cloned(),
            through_revision: cursor.revision(),
            ..Default::default()
        };
        for batch in keys.chunks(128) {
            let mut summaries = Vec::with_capacity(batch.len());
            let mut missing = BTreeSet::new();
            for key in batch {
                let record = db.get(key)?.unwrap();
                if key.starts_with(INVENTORY_PREFIX) {
                    let ids = inventory_ids(&record)?;
                    snapshot
                        .atoms
                        .register(db.pin_record(&record.memory.id)?, ids);
                    continue;
                }
                let mut meta: DistilledMeta = decode(&record.memory.source)?;
                if meta.domain == super::FacetDomain::Other {
                    meta.domain = super::FacetDomain::from_topics(&meta.topics);
                }
                if !meta.valid()
                    || meta.through_revision > valid_through
                    || record.memory.body.trim().is_empty()
                    || record.memory.body.chars().count() > 240
                {
                    return Err(Error::Corrupt("invalid distilled memory".into()));
                }
                if meta.source_days.is_empty() {
                    missing.extend(meta.source_ids.iter().map(|(_, id)| id.clone()));
                }
                summaries.push(Summary {
                    record,
                    meta,
                    row_bound: None,
                });
            }
            let mut days = std::collections::HashMap::new();
            if !missing.is_empty() {
                for record in source.recalled_records(&missing.into_iter().collect::<Vec<_>>())? {
                    days.insert(
                        record.memory.id.clone(),
                        record.memory.session_day().map(|d| d.to_julian_day()),
                    );
                }
            }
            for mut summary in summaries {
                if summary.meta.source_days.is_empty() {
                    summary.meta.source_days = summary
                        .meta
                        .source_ids
                        .iter()
                        .map(|(_, id)| days[id])
                        .collect();
                }
                snapshot.insert(summary);
            }
        }
        snapshot.index = db.index.retrieval.clone();
        Ok(Self {
            resume,
            db,
            snapshot,
            cursor,
        })
    }

    fn replace(
        &mut self,
        batch: Vec<Extracted>,
        source: &SharedStore,
        embeddings: &[Vec<f32>],
        end: RevisionCursor,
    ) -> Result<()> {
        let mut changes = Vec::new();
        let mut vectors = Vec::new();
        let mut removed = Vec::new();
        let mut added = Vec::new();
        let version = self.db.revision() + 1;
        let after = batch.last().expect("nonempty window batch").window.clone();
        let mut embeddings = embeddings.iter();
        let mut removed_atoms = Vec::new();
        let mut added_atoms = Vec::new();
        for Extracted {
            window,
            items,
            atoms,
        } in batch
        {
            let prefix = window.prefix();
            let key = prefix.replacen("__derived__/summary/", INVENTORY_PREFIX, 1);
            let previous = self.db.get(&key)?;
            if let Some(old) = &previous {
                removed_atoms.extend(inventory_ids(old)?);
            }
            if !atoms.is_empty() {
                changes.push(upsert(
                    &mut self.db,
                    &key,
                    version,
                    encode(&atoms)?,
                    encode(&atoms.keys().collect::<Vec<_>>())?,
                )?);
                vectors.push(None);
                added_atoms.push((
                    format!("{key}@{version}"),
                    atoms.into_keys().collect::<Vec<_>>(),
                ));
            } else if let Some(old) = previous {
                changes.push(Mutation::Retract {
                    key,
                    expected_id: old.memory.id,
                });
                vectors.push(None);
            }
            let count = items.len();
            for (slot, (body, meta)) in items.into_iter().enumerate() {
                let key = format!("{prefix}{slot}");
                let ids = meta
                    .source_ids
                    .iter()
                    .map(|(_, id)| id.clone())
                    .collect::<Vec<_>>();
                let originals = source.recalled_records(&ids)?;
                let mut op = upsert(&mut self.db, &key, version, encode(&meta)?, body)?;
                if let Some(first) = originals.first() {
                    let namespace = first.memory.namespace();
                    if originals.iter().any(|r| r.memory.namespace() != namespace) {
                        return Err(Error::Corrupt("distilled memory crosses namespaces".into()));
                    }
                    let mut tags = first
                        .memory
                        .meta
                        .as_deref()
                        .map_or_else(Vec::new, |m| m.tags.clone());
                    tags.retain(|tag| {
                        originals.iter().all(|r| {
                            r.memory
                                .meta
                                .as_deref()
                                .is_some_and(|m| m.tags.contains(tag))
                        })
                    });
                    let timestamp_ms = originals
                        .iter()
                        .filter_map(|r| r.memory.meta.as_deref()?.timestamp_ms)
                        .max();
                    if (namespace.is_some() || !tags.is_empty() || timestamp_ms.is_some())
                        && let Mutation::Put(m) | Mutation::Replace { memory: m, .. } = &mut op
                    {
                        m.meta = Some(Box::new(crate::MemoryMeta {
                            namespace: namespace.map(str::to_owned),
                            tags,
                            timestamp_ms,
                            ..Default::default()
                        }));
                    }
                }
                if let Mutation::Replace { expected_id, .. } = &op {
                    removed.push(expected_id.clone());
                }
                added.push((key, meta));
                changes.push(op);
                vectors.push(Some(
                    embeddings
                        .next()
                        .expect("one embedding per summary")
                        .as_slice(),
                ));
            }
            for slot in count..MAX_SUMMARIES {
                let key = format!("{prefix}{slot}");
                if let Some(r) = self.db.get(&key)? {
                    removed.push(r.memory.id.clone());
                    changes.push(Mutation::Retract {
                        key,
                        expected_id: r.memory.id,
                    });
                    vectors.push(None);
                }
            }
        }
        let pass = Pass {
            cursor: end,
            after: Some(after),
            inventory: true,
            canonical_turns: true,
        };
        changes.push(upsert(
            &mut self.db,
            TARGET,
            version,
            encode(&pass)?,
            String::new(),
        )?);
        vectors.push(None);
        self.db.apply_derived(&changes, Some(&vectors))?;
        for id in removed_atoms {
            self.snapshot.atoms.remove(&id);
        }
        for (page, ids) in added_atoms {
            self.snapshot
                .atoms
                .register(self.db.pin_record(&page)?, ids);
        }
        for id in removed {
            self.snapshot.remove(&id);
        }
        for (key, meta) in added {
            self.snapshot.insert(Summary {
                row_bound: None,
                record: self.db.get(&key)?.unwrap(),
                meta,
            });
        }
        self.snapshot.index = self.db.index.retrieval.clone();
        Ok(())
    }

    fn catch_up(&mut self, worker: &Worker<'_>) -> Result<()> {
        let layout = worker.source.pin_layout();
        let (raw, heads, journal) = worker.source.journal_snapshot()?;
        let end = journal.end;
        let (repair_revision, repairs) = {
            let queue = worker.repairs.lock().unwrap();
            (queue.revision, queue.pending.clone())
        };
        let mut dirty = repairs.clone();
        if self.cursor == end && dirty.is_empty() && self.resume.is_none() {
            return Ok(());
        }
        let mut cursor = self.cursor;
        cursor.visit(worker.dir, &journal, |revision, ops| {
            for op in ops {
                let mut keys = Vec::new();
                if let Mutation::Replace { expected_id, .. } | Mutation::Retract { expected_id, .. } = op
                    && let Some(old) = layout.get_by_id(expected_id)?
                {
                    keys.push(old.memory.index_key().into_owned());
                }
                if let Mutation::Put(m) | Mutation::Replace { memory: m, .. } = op {
                    keys.push(m.index_key().into_owned());
                }
                for key in keys {
                    let (w, n) = Window::of(&key);
                    for window in w.next_overlap(n).into_iter().chain(std::iter::once(w)) {
                        if !self.resume.as_ref().is_some_and(|pass| pass.covers(&window, revision)) {
                            dirty.insert(window);
                        }
                    }
                }
            }
            Ok(())
        })?;
        if cursor != end {
            return Err(Error::Corrupt("distillation cursor mismatch".into()));
        }
        drop(layout);
        let mut dirty = dirty.into_iter();
        // Publish the first four windows while the rest of the journal catches up.
        let mut commit_size = if self.resume.is_none() {
            4
        } else {
            WINDOWS_PER_COMMIT
        };
        loop {
            let windows: Vec<_> = dirty.by_ref().take(commit_size).collect();
            commit_size = WINDOWS_PER_COMMIT;
            if windows.is_empty() {
                break;
            }
            let Some(batch) = worker.extract_batch(&windows, &raw, &heads, end, &self.snapshot)?
            else {
                return Ok(());
            };
            let texts: Vec<_> = batch
                .iter()
                .flat_map(|window| window.items.iter().map(|(s, _)| s.as_str()))
                .collect();
            let encode = || worker.models.encoder.embed(&texts);
            let Some(vectors) = (if worker.models.encoder.local_gpu() {
                worker
                    .models
                    .splitter
                    .router
                    .activity
                    .idle(worker.stop, encode)?
            } else if worker.stop.load(Ordering::Acquire) {
                None
            } else {
                Some(encode()?)
            }) else {
                return Ok(());
            };
            self.replace(batch, worker.source, &vectors, end)?;
            *worker.published.write().unwrap() = self.snapshot.clone();
        }
        let version = self.db.revision() + 1;
        let progress = upsert(
            &mut self.db,
            PROGRESS,
            version,
            encode(&Pass {
                cursor: end,
                after: None,
                inventory: true,
                canonical_turns: true,
            })?,
            String::new(),
        )?;
        let mut finish = vec![progress];
        if let Some(mark) = self.db.get(TARGET)? {
            finish.push(Mutation::Retract {
                key: TARGET.into(),
                expected_id: mark.memory.id,
            });
        }
        self.db.apply_derived(&finish, None)?;
        {
            let mut queue = worker.repairs.lock().unwrap();
            if queue.revision == repair_revision {
                queue.pending.retain(|window| !repairs.contains(window));
            }
        }
        self.resume = None;
        self.cursor = end;
        self.snapshot.through_revision = end.revision();
        self.snapshot.base = Arc::new(
            self.snapshot
                .base
                .updated(worker.library, &self.snapshot.index)?,
        );
        *worker.published.write().unwrap() = self.snapshot.clone();
        Ok(())
    }
}

struct Worker<'a> {
    dir: &'a Path,
    source: &'a SharedStore,
    models: &'a EngineModels,
    library: &'a Arc<ScannLibrary>,
    stop: &'a AtomicBool,
    repairs: &'a Mutex<Repairs>,
    published: &'a RwLock<Snapshot>,
}

impl Worker<'_> {
    fn extract_batch(
        &self,
        windows: &[Window],
        raw: &crate::RetrievalIndex,
        heads: &crate::storage::Heads,
        end: RevisionCursor,
        previous: &Snapshot,
    ) -> Result<Option<Vec<Extracted>>> {
        // Keep durable replacement and checkpoint ownership at the original window.
        let mut rows: Vec<_> = windows
            .iter()
            .map(|w| self.source.recalled_records(&w.source_ids(raw, heads)))
            .collect::<Result<_>>()?;
        // Distillation prompts consume speaker-labelled copies of the source rows.
        for r in rows.iter_mut().flatten() {
            if let std::borrow::Cow::Owned(body) = r.memory.evidence_body() {
                r.memory.body = body;
            }
        }
        type Pack<'a> = Vec<(usize, &'a [Record])>;
        let mut chunks: Vec<_> = rows
            .iter()
            .enumerate()
            .flat_map(|(i, w)| w.chunks((STRIDE + OVERLAP) as usize).map(move |r| (i, r)))
            .collect();
        chunks.sort_by_key(|(_, rows)| std::cmp::Reverse(rows.len()));
        let mut packs: Vec<Pack<'_>> = Vec::new();
        for (i, chunk) in chunks {
            let best = packs
                .iter()
                .enumerate()
                .filter_map(|(index, pack)| {
                    let used = pack.iter().map(|(_, r)| r.len()).sum::<usize>();
                    (used + chunk.len() <= 32
                        && pack.len() < 4
                        && pack.iter().all(|(j, _)| {
                            windows[*j].session != windows[i].session
                                && rows[*j][0].memory.namespace() == chunk[0].memory.namespace()
                        }))
                    .then_some((used, index))
                })
                .max()
                .map(|(_, i)| i);
            let index = best.unwrap_or_else(|| {
                packs.push(Vec::new());
                packs.len() - 1
            });
            packs[index].push((i, chunk));
        }
        let next = AtomicUsize::new(0);
        let lane = || -> Result<Vec<_>> {
            let mut collected = Vec::new();
            while !self.stop.load(Ordering::Acquire) {
                let i = next.fetch_add(1, Ordering::Relaxed);
                let Some(pack) = packs.get(i) else { break };
                let blocks: Vec<_> = pack.iter().map(|(_, rows)| *rows).collect();
                let result = self
                    .models
                    .splitter
                    .distill(&blocks, end.revision(), self.stop);
                if self.stop.load(Ordering::Acquire) {
                    break;
                }
                let summaries = result?;
                let atoms = packed_atoms(pack, windows, previous, |fresh| {
                    self.models.splitter.distill_atoms(fresh, self.stop)
                })?;
                collected.push((i, summaries.into_iter().zip(atoms).collect::<Vec<_>>()));
            }
            Ok(collected)
        };
        let mut results = thread::scope(|scope| -> Result<_> {
            let lanes = self.models.splitter.router.lanes().min(packs.len());
            let others: Vec<_> = (1..lanes).map(|_| scope.spawn(lane)).collect();
            let mut results = lane()?;
            for other in others {
                results.extend(other.join().expect("distillation lane panicked")?);
            }
            Ok(results)
        })?;
        if results.len() != packs.len() {
            return Ok(None);
        }
        results.sort_unstable_by_key(|(i, _)| *i);
        let mut batch: Vec<_> = windows
            .iter()
            .cloned()
            .map(|window| Extracted {
                window,
                items: Vec::new(),
                atoms: WindowAtoms::new(),
            })
            .collect();
        for (i, groups) in results {
            for ((window, _), (items, atoms)) in packs[i].iter().zip(groups) {
                batch[*window].atoms.extend(atoms);
                batch[*window].items.extend(items);
                batch[*window].items.truncate(MAX_SUMMARIES);
            }
        }
        Ok(Some(batch))
    }
}

fn packed_atoms(
    pack: &[(usize, &[Record])],
    windows: &[Window],
    previous: &Snapshot,
    extract: impl FnOnce(&[&Record]) -> Result<WindowAtoms>,
) -> Result<Vec<WindowAtoms>> {
    let mut groups = vec![WindowAtoms::new(); pack.len()];
    let mut fresh = Vec::new();
    let mut owners = Vec::new();
    for (slot, &(w, rows)) in pack.iter().enumerate() {
        // Overlap supplies context to summaries. Only the core owns atoms.
        for r in rows
            .iter()
            .filter(|r| Window::of(&r.memory.index_key()).0 == windows[w])
        {
            if let Some(items) = previous.atoms.get(&r.memory.id)? {
                groups[slot].insert(r.memory.id.clone(), items.as_ref().clone());
            } else if r.revision > previous.through_revision {
                fresh.push(r);
                owners.push(slot);
            }
        }
    }
    if !fresh.is_empty() {
        let mut extracted = extract(&fresh)?;
        for (r, slot) in fresh.into_iter().zip(owners) {
            if let Some(items) = extracted.remove(&r.memory.id) {
                groups[slot].insert(r.memory.id.clone(), items);
            }
        }
    }
    Ok(groups)
}

// A burst of single-turn commits belongs to the same conversation window.
// Flush short/quiet sessions too. Bound the wait when writes are continuous.
fn coalesce(rx: &mpsc::Receiver<()>, flush: &AtomicBool) -> bool {
    let deadline = Instant::now() + Duration::from_secs(4);
    loop {
        if flush.swap(false, Ordering::AcqRel) {
            return true;
        }
        let wait = deadline
            .saturating_duration_since(Instant::now())
            .min(Duration::from_secs(1));
        if wait.is_zero() {
            return true;
        }
        match rx.recv_timeout(wait) {
            Ok(()) => {}
            Err(mpsc::RecvTimeoutError::Timeout) => return true,
            Err(mpsc::RecvTimeoutError::Disconnected) => return false,
        }
    }
}

pub(in crate::engine) struct Distiller {
    published: Arc<RwLock<Snapshot>>,
    stop: Arc<AtomicBool>,
    repairs: Arc<Mutex<Repairs>>,
    flush: Arc<AtomicBool>,
    signal: Option<mpsc::SyncSender<()>>,
    worker: Option<JoinHandle<()>>,
}

impl Distiller {
    pub(in crate::engine) fn open(
        dir: &Path,
        source: SharedStore,
        models: EngineModels,
        library: Arc<ScannLibrary>,
    ) -> Result<Self> {
        let dir = dir.canonicalize()?;
        let (tx, rx) = mpsc::sync_channel(1);
        let published = Arc::new(RwLock::new(Snapshot::default()));
        let stop = Arc::new(AtomicBool::new(false));
        let (state, stopping) = (published.clone(), stop.clone());
        let repairs = Arc::new(Mutex::new(Repairs::default()));
        let pending = repairs.clone();
        let flush = Arc::new(AtomicBool::new(false));
        let urgent = flush.clone();
        let worker = thread::Builder::new()
            .name("memoryh-distill".into())
            .spawn(move || {
                let mut active = None;
                let worker = Worker {
                    dir: &dir,
                    source: &source,
                    models: &models,
                    library: &library,
                    stop: &stopping,
                    repairs: &pending,
                    published: &state,
                };
                let mut retry = false;
                loop {
                    if retry {
                        if matches!(
                            rx.recv_timeout(Duration::from_secs(30)),
                            Err(mpsc::RecvTimeoutError::Disconnected)
                        ) {
                            break;
                        }
                    } else if rx.recv().is_err() {
                        break;
                    }
                    if stopping.load(Ordering::Acquire) {
                        break;
                    }
                    retry = false;
                    let result = (|| {
                        if active.is_none() {
                            let mut loaded = State::open(
                                &dir,
                                &source,
                                models.encoder.marker(),
                                models.encoder.dimension(),
                                models.card_tokenizer.as_ref(),
                            )?;
                            *state.write().unwrap() = loaded.snapshot.clone();
                            loaded.snapshot.base =
                                Arc::new(ScannBase::build(&library, &loaded.snapshot.index)?);
                            *state.write().unwrap() = loaded.snapshot.clone();
                            active = Some(loaded);
                        }
                        let state = active.as_mut().unwrap();
                        let immediate = urgent.swap(false, Ordering::AcqRel);
                        if !immediate
                            && state.cursor != source.journal_end()?
                            && !coalesce(&rx, &urgent)
                        {
                            return Ok(());
                        }
                        state.catch_up(&worker)
                    })();
                    if let Err(e) = result {
                        eprintln!("MemoryH distilled views: {e}");
                        active = None;
                        retry = true;
                    }
                }
            })?;
        let this = Self {
            published,
            stop,
            repairs,
            flush,
            signal: Some(tx),
            worker: Some(worker),
        };
        this.notify(true);
        Ok(this)
    }

    pub(in crate::engine) fn notify(&self, immediate: bool) {
        if immediate {
            self.flush.store(true, Ordering::Release);
        }
        let _ = self.signal.as_ref().unwrap().try_send(());
    }
    pub(in crate::engine) fn repair(&self, revision: u64, keys: &[String]) {
        if !keys.is_empty() && self.repairs.lock().unwrap().request(revision, keys) {
            self.notify(true);
        }
    }

    pub(in crate::engine) fn snapshot(&self) -> Snapshot {
        self.published.read().unwrap().clone()
    }
}

impl Drop for Distiller {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        self.signal.take();
        if let Some(worker) = self.worker.take() {
            worker.thread().unpark();
            let _ = worker.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Memory;
    #[test]
    fn packed_extraction_only_requests_new_core_versions_and_routes_them_to_their_window() {
        let row = |key: &str, revision| Record {
            revision,
            supersedes: None,
            memory: Memory {
                meta: None,
                id: format!("{key}@{revision}"),
                key: key.into(),
                source: String::new(),
                body: String::new(),
            },
        };
        let a = [row("A:19", 2), row("A:20", 1), row("A:21", 2)];
        let b = [row("B:0", 2), row("B:1", 2)];
        let windows = [Window::of("A:20").0, Window::of("B:0").0];
        let mut previous = Snapshot {
            through_revision: 1,
            ..Default::default()
        };
        let temp = tempfile::tempdir().unwrap();
        let mut pages = Store::open(temp.path(), Options::default()).unwrap();
        let id = b[0].memory.id.clone();
        let mut m = b[0].memory.clone();
        m.source = serde_json::json!({id.clone():[]}).to_string();
        pages.apply(&[Mutation::Put(m)]).unwrap();
        previous
            .atoms
            .register(pages.pin_record(&id).unwrap(), [id]);
        let groups = packed_atoms(&[(1, &b), (0, &a)], &windows, &previous, |fresh| {
            let ids: Vec<_> = fresh.iter().map(|r| r.memory.id.as_str()).collect();
            assert_eq!(ids, ["B:1@2", "A:21@2"]);
            Ok(ids.iter().map(|id| (id.to_string(), Vec::new())).collect())
        })
        .unwrap();
        assert_eq!(groups[0].keys().collect::<Vec<_>>(), ["B:0@2", "B:1@2"]);
        assert_eq!(groups[1].keys().collect::<Vec<_>>(), ["A:21@2"]);
    }

    #[test]
    fn interrupted_generation_reopens_with_vectors_and_rejects_a_different_wal() {
        let dir = tempfile::tempdir().unwrap();
        let other = tempfile::tempdir().unwrap();
        let raw = |path: &Path, body: &str| {
            let store = Store::open(path, Options::default()).unwrap().into_shared();
            store
                .apply(&[Mutation::Put(Memory {
                    meta: None,
                    key: "D1:0".into(),
                    id: "id0".into(),
                    source: "2024-01-01".into(),
                    body: body.into(),
                })])
                .unwrap();
            store
        };
        let source = raw(dir.path(), "I play the oboe.");
        let mut state =
            State::open(dir.path(), &source, crate::engine::MODEL_MARKER, 1024, None).unwrap();
        let end = source.journal_end().unwrap();
        let target = upsert(
            &mut state.db,
            TARGET,
            1,
            encode(&end).unwrap(),
            String::new(),
        )
        .unwrap();
        state.db.apply(&[target]).unwrap();
        let meta = DistilledMeta {
            entities: vec![],
            domain: crate::engine::FacetDomain::Other,
            kind: super::super::DistilledKind::Preference,
            event_date: None,
            valid_window: None,
            topics: vec!["wind instruments".into()],
            source_days: vec![], // exercise a legacy on-disk summary
            source_ids: vec![("D1:0".into(), "id0".into())],
            through_revision: 1,
        };
        let atoms = decode::<WindowAtoms>(r#"{"id0":[{"name":"oboe","subject":"user","quote":"I play the oboe.","state":"owned","topics":["instrument"],"day":""}]}"#).unwrap();
        let vector = vec![1.0; crate::engine::encoder::DIMENSION];
        state
            .replace(
                vec![
                    Extracted {
                        atoms,
                        window: Window::of("D1:0").0,
                        items: vec![("The user plays the oboe.".into(), meta)],
                    },
                    Extracted {
                        atoms: WindowAtoms::new(),
                        window: Window::of("D1:20").0,
                        items: vec![],
                    },
                ],
                &source,
                &[vector],
                end,
            )
            .unwrap();
        drop(state);
        let reopened =
            State::open(dir.path(), &source, crate::engine::MODEL_MARKER, 1024, None).unwrap();
        let pass = reopened.resume.as_ref().unwrap();
        assert!(pass.covers(&Window::of("D1:0").0, 1));
        assert!(pass.covers(&Window::of("D1:20").0, 1));
        assert_eq!(
            reopened.db.revision(),
            2,
            "two windows share one commit after the initial checkpoint"
        );
        assert!(!pass.covers(&Window::of("D1:0").0, 2));
        assert!(!pass.covers(&Window::of("D2:0").0, 1));
        assert_eq!(reopened.cursor.revision(), 0);
        assert_eq!(
            reopened.snapshot.atoms.get("id0").unwrap().unwrap().len(),
            1
        );
        let id = reopened
            .snapshot
            .index
            .lexical("oboe", 1)
            .unwrap()
            .pop()
            .unwrap();
        assert_eq!(
            reopened.snapshot.index.embedding_of(&id).unwrap().len(),
            crate::engine::encoder::DIMENSION
        );
        assert_eq!(reopened.snapshot.entries[&id].meta.source_ids[0].1, "id0");
        assert_eq!(
            reopened.snapshot.entries[&id].meta.source_days,
            [crate::engine::session_date("2024-01-01").map(|d| d.to_julian_day())]
        );
        drop(reopened);
        let unrelated = raw(other.path(), "I play the lute.");
        std::fs::rename(
            dir.path().join(".memoryh-views-v2"),
            other.path().join(".memoryh-views-v2"),
        )
        .unwrap();
        let restored = State::open(
            other.path(),
            &unrelated,
            crate::engine::MODEL_MARKER,
            1024,
            None,
        )
        .unwrap();
        assert!(restored.snapshot.entries.is_empty());
        assert!(restored.snapshot.atoms.is_empty());
        assert!(
            restored
                .snapshot
                .index
                .lexical("oboe", 1)
                .unwrap()
                .is_empty()
        );
    }

    #[test]
    fn opening_upgrades_both_legacy_cursors_before_a_compaction() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let source = Store::open(dir.path(), Options::default())?.into_shared();
        let open = || State::open(dir.path(), &source, crate::engine::MODEL_MARKER, 1024, None);
        let mut state = open()?;
        let mut changes = Vec::new();
        for (i, key) in [PROGRESS, TARGET].into_iter().enumerate() {
            let id = format!("D1:{i}");
            source.apply_with_embeddings(
                &[Mutation::Put(Memory {
                    id: id.clone(),
                    key: id.clone(),
                    body: "Original turn".into(),
                    ..Default::default()
                })],
                &[Some(&[1.; 256])],
            )?;
            let mut old = serde_json::to_value(Pass {
                cursor: source.journal_end()?,
                after: (key == TARGET).then(|| Window::of(&id).0),
                inventory: true,
                canonical_turns: true,
            })
            .unwrap();
            old.as_object_mut()
                .unwrap()
                .remove("mutation_hash")
                .unwrap();
            changes.push(upsert(&mut state.db, key, 1, encode(&old)?, String::new())?);
        }
        state.db.apply_derived(&changes, None)?;
        drop(state);
        let check = |state: State| {
            assert_eq!(state.snapshot.through_revision, 1);
            assert_eq!(state.cursor.revision(), 1);
            let pass = state.resume.unwrap();
            assert_eq!(pass.cursor.revision(), 2);
            assert!(pass.after.is_some());
        };
        check(open()?);
        assert_eq!(source.compact_vectors()?.compacted_vectors, 2);
        check(open()?);
        Ok(())
    }

    #[test]
    fn legacy_progress_requires_inventory_backfill_before_claiming_coverage() {
        let dir = tempfile::tempdir().unwrap();
        let source = Store::open(dir.path(), Options::default())
            .unwrap()
            .into_shared();
        source
            .apply(&[Mutation::Put(Memory {
                meta: None,
                key: "turn".into(),
                id: "v1".into(),
                source: String::new(),
                body: "I own a desk.".into(),
            })])
            .unwrap();
        let end = source.journal_end().unwrap();
        let mut state =
            State::open(dir.path(), &source, crate::engine::MODEL_MARKER, 1024, None).unwrap();
        let old = upsert(
            &mut state.db,
            PROGRESS,
            1,
            encode(&end).unwrap(),
            String::new(),
        )
        .unwrap();
        state.db.apply_derived(&[old], None).unwrap();
        drop(state);
        let state =
            State::open(dir.path(), &source, crate::engine::MODEL_MARKER, 1024, None).unwrap();
        assert_eq!(state.cursor, RevisionCursor::default());
        assert_eq!(state.snapshot.through_revision, 0);
        assert!(state.resume.is_none());
    }

    #[test]
    fn windows_follow_numeric_order_across_padding_and_retractions() {
        let dir = tempfile::tempdir().unwrap();
        let source = Store::open(dir.path(), Options::default())
            .unwrap()
            .into_shared();
        let keys = ["D1:30", "D1:020", "D1:17", "D2:20", "D1:15", "legacy"];
        let ops = keys.map(|key| {
            Mutation::Put(Memory {
                meta: None,
                id: format!("id-{key}"),
                key: key.into(),
                source: String::new(),
                body: "raw".into(),
            })
        });
        source.apply(&ops).unwrap();
        let (raw, heads, _) = source.retrieval_with_heads().unwrap();
        let (window, _) = Window::of("D1:20");
        assert_eq!(
            window.source_ids(&raw, &heads),
            ["id-D1:17", "id-D1:020", "id-D1:30"]
        );
        assert_eq!(
            Window::of("legacy").0.source_ids(&raw, &heads),
            ["id-legacy"]
        );
        let changes = ["D1:020", "D1:30"].map(|key| Mutation::Retract {
            key: key.into(),
            expected_id: format!("id-{key}"),
        });
        source.apply(&changes).unwrap();
        let (raw, heads, _) = source.retrieval_with_heads().unwrap();
        assert!(window.source_ids(&raw, &heads).is_empty());
        let mut repairs = Repairs::default();
        assert!(repairs.request(1, &["D1:17".into()]));
        assert_eq!(repairs.pending.len(), 2);
        assert!(!repairs.request(1, &["D1:17".into()]));
        assert!(repairs.request(2, &["D1:17".into()]));
    }

    #[test]
    fn concurrent_stores_share_two_idle_slots() {
        let activity = Activity::default();
        let stop = AtomicBool::default();
        let (entered, rx) = mpsc::channel();
        let release = std::sync::Barrier::new(3);
        thread::scope(|scope| {
            for _ in 0..2 {
                scope.spawn(|| {
                    activity
                        .idle(&stop, || -> Result<()> {
                            entered.send(()).unwrap();
                            release.wait();
                            Ok(())
                        })
                        .unwrap()
                });
            }
            for _ in 0..2 {
                rx.recv_timeout(Duration::from_secs(2)).unwrap();
            }
            scope.spawn(|| {
                activity
                    .idle(&stop, || -> Result<()> {
                        entered.send(()).unwrap();
                        Ok(())
                    })
                    .unwrap()
            });
            assert!(rx.recv_timeout(Duration::from_millis(50)).is_err());
            let query = activity.enter();
            release.wait();
            assert!(rx.recv_timeout(Duration::from_millis(50)).is_err());
            drop(query);
            rx.recv_timeout(Duration::from_secs(2)).unwrap();
        });
    }

    #[test]
    fn online_queries_pause_new_window_submissions_and_resume_after_last_reader() {
        let activity = Activity::default();
        let stop = AtomicBool::default();
        let (tx, rx) = mpsc::channel();
        std::thread::scope(|s| {
            let a = activity.enter();
            let b = activity.enter();
            s.spawn(|| {
                activity
                    .idle(&stop, || -> Result<()> {
                        tx.send(()).unwrap();
                        Ok(())
                    })
                    .unwrap()
            });
            drop(a);
            assert!(rx.recv_timeout(Duration::from_millis(60)).is_err());
            drop(b);
            assert!(rx.recv_timeout(IDLE_GRACE / 2).is_err());
            let next_query = activity.enter();
            let released = Instant::now();
            drop(next_query);
            rx.recv_timeout(Duration::from_secs(2)).unwrap();
            assert!(released.elapsed() >= IDLE_GRACE);
        });
    }
}
