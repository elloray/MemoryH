//! Provenance-bearing relation and timeline cards, derived off the writer path.
//! Each view-store transaction publishes its changed cards and source WAL cursor together.
use super::{QueryContext, session_date};
use crate::retrieval::{context::entities, normalized_text, tokenize};
use crate::{Error, Memory, Mutation, Options, Result, RevisionCursor, SharedStore, Store};
use serde::{Deserialize, Serialize};
use std::sync::Mutex;
use std::{
    collections::{BTreeMap, BTreeSet, VecDeque},
    path::{Path, PathBuf},
    sync::{Arc, RwLock, mpsc},
    thread::{self, JoinHandle},
};

#[cfg(test)]
#[path = "views_tests.rs"]
mod tests;

const PREFIX: &str = "__derived__/";
pub(super) fn validate_originals(batch: &[Mutation]) -> Result<()> {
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
const REBUILD: &str = "__derived__/catalog/rebuilding";
const PROGRESS: &str = "__derived__/catalog/cursor";
const VIEW_DIR: &str = ".memoryh-views-v2";

fn catalog_key(key: &str) -> bool {
    key == REBUILD
        || key == PROGRESS
        || key.starts_with("__derived__/entity/")
        || key.starts_with("__derived__/timeline/")
}

/// Both derived namespaces share the append lock. Model inference runs outside it.
pub(super) struct ViewStore {
    pub dir: PathBuf,
    marker: Option<String>,
    db: Mutex<Option<Store>>,
}

impl ViewStore {
    pub fn new(path: &Path, marker: Option<&str>) -> Arc<Self> {
        Arc::new(Self {
            dir: path.join(VIEW_DIR),
            marker: marker.map(str::to_owned),
            db: Mutex::new(None),
        })
    }
    pub fn with<T>(&self, f: impl FnOnce(&mut Store) -> Result<T>) -> Result<T> {
        let mut slot = self.db.lock().unwrap();
        if slot.is_none() {
            let db = Store::open(&self.dir, Options::default())?;
            if let Some(marker) = &self.marker {
                super::bind_model(&self.dir, &db, marker)?;
            }
            *slot = Some(db);
        }
        let db = slot.as_mut().unwrap();
        let result = f(db);
        if db.recovery_required {
            *slot = None;
        }
        result
    }
}

#[derive(Clone, Serialize, Deserialize)]
struct Fact {
    id: String,
    key: String,
    date: String,
    text: String,
    links: Vec<String>,
}
#[derive(Serialize, Deserialize)]
struct Provenance {
    through_revision: u64,
    source_ids: [String; 1],
}

#[derive(Clone, Default)]
struct Card {
    through_revision: u64,
    facts: im::OrdMap<(String, String), Arc<Fact>>,
}
#[derive(Default, Clone)]
pub(super) struct Catalog {
    cards: im::HashMap<String, Arc<Card>>,
    cursor: RevisionCursor,
}

pub(super) fn encode<T: Serialize>(v: &T) -> Result<String> {
    serde_json::to_string(v).map_err(|e| Error::Corrupt(e.to_string()))
}
pub(super) fn decode<T: serde::de::DeserializeOwned>(s: &str) -> Result<T> {
    serde_json::from_str(s).map_err(|e| Error::Corrupt(e.to_string()))
}

const TOPICS: &[(&str, &[&str])] = &[
    (
        "home",
        &[
            "apartment",
            "moved to",
            "moved into",
            "live in",
            "lives in",
            "公寓",
            "搬",
            "住在",
            "住哪",
            "住址",
        ],
    ),
    (
        "work",
        &[
            "work at", "works at", "joined", "employer", "辞职", "入职", "任职",
        ],
    ),
    ("gym", &["gym", "健身房", "健身馆"]),
];
const ALIASES: &[&str] = &[
    "my sister",
    "my brother",
    "my colleague",
    "my dentist",
    "我姐",
    "我妹",
    "我哥",
    "我弟",
    "同事",
    "牙医",
];
const RELATION: &[&str] = &[
    "alias",
    "also called",
    "nicknam",
    " is ",
    "introduced",
    "recommended",
    "dentist",
    "doctor",
    "叫",
    "又名",
    "别名",
    "是",
    "推荐",
    "介绍",
    "医生",
    "坐诊",
];
fn card_keys(text: &str) -> Vec<String> {
    let lower = text.to_lowercase();
    let mut names = entities(text);
    for &alias in ALIASES {
        if lower.contains(alias) {
            names.push(alias.to_owned());
        }
    }
    let mut keys: BTreeSet<_> = names
        .into_iter()
        .map(|n| format!("{PREFIX}entity/{}", normalized_text(&n)))
        .collect();
    for &(topic, words) in TOPICS {
        if words.iter().any(|w| lower.contains(w)) {
            keys.insert(format!("{PREFIX}timeline/{topic}"));
        }
    }
    keys.into_iter().collect()
}

fn extract(m: &Memory) -> Option<Fact> {
    if m.key.starts_with(PREFIX) {
        return None;
    }
    let mut links = BTreeSet::new();
    let mut parts = Vec::new();
    for sentence in super::splitter::evidence_sentences(&m.body) {
        if sentence.ends_with(['?', '？']) {
            continue;
        }
        let lower = sentence.to_lowercase();
        if !(RELATION.iter().chain(ALIASES).any(|s| lower.contains(s))
            || TOPICS
                .iter()
                .any(|(_, words)| words.iter().any(|s| lower.contains(s))))
        {
            continue;
        }
        let keys = card_keys(sentence);
        if keys.is_empty() {
            continue;
        }
        links.extend(keys);
        parts.push(sentence.chars().take(240).collect::<String>());
        if parts.len() == 3 {
            break;
        }
    }
    if parts.is_empty() {
        return None;
    }
    let text = parts.join(" ");
    let date = event_date(&text)
        .or_else(|| session_date(&m.source).map(|d| d.to_string()))
        .unwrap_or_default();
    Some(Fact {
        id: m.id.clone(),
        key: m.key.clone(),
        date,
        text,
        links: links.into_iter().collect(),
    })
}

fn event_date(text: &str) -> Option<String> {
    for (i, _) in text.char_indices().filter(|(_, c)| c.is_ascii_digit()) {
        if i > 0 && text.as_bytes()[i - 1].is_ascii_digit() {
            continue;
        }
        if let Some(s) = text.get(i..i + 10)
            && let Some(d) = session_date(s)
        {
            return Some(d.to_string());
        }
        if let Some(s) = text.get(i..i + 7)
            && s.as_bytes()[4] == b'-'
            && session_date(&format!("{s}-01")).is_some()
        {
            return Some(s.to_owned());
        }
    }
    None
}

#[derive(Default)]
pub(super) struct ViewHits {
    pub candidates: Vec<String>,
    pub proof: Vec<String>,
    pub resolved_interval: bool,
}

impl ViewHits {
    pub fn supported_chain(&self, ids: &[String], direct: &[f32]) -> bool {
        self.proof.len() >= 2
            && self
                .proof
                .last()
                .and_then(|last| ids.binary_search(last).ok())
                .is_some_and(|i| direct[i] > 0.)
    }

    pub fn promote(
        &self,
        order: &mut [usize],
        records: &[crate::Record],
        k: usize,
        pinned: Option<(usize, usize)>,
    ) {
        let mut pos = 0;
        if let Some((a, b)) = pinned {
            // Preserve an independently discovered hop target. If both pins belong to
            // the same complete proof, present its sources in their dependency order.
            let covers_pins = self.proof.len() <= k
                && [a, b]
                    .iter()
                    .all(|&i| self.proof.contains(&records[i].memory.id));
            if !covers_pins {
                pos = 2;
            }
        }
        for id in &self.proof {
            if pos >= k.min(order.len()) {
                break;
            }
            if let Some(at) = order[pos..]
                .iter()
                .position(|&i| records[i].memory.id == *id)
            {
                order[pos..=pos + at].rotate_right(1);
                pos += 1;
            }
        }
    }
}
impl Fact {
    // Only one durable fragment per source. All entity/timeline labels share
    // its payload in the catalog, including when a source belongs to both.
    fn fragment_key(&self) -> String {
        format!(
            "{}/{}",
            self.links[0],
            self.key.replace('%', "%25").replace('/', "%2F")
        )
    }
}

impl Catalog {
    fn install_fact(&mut self, fact: Arc<Fact>, revision: u64) {
        for key in &fact.links {
            let card = Arc::make_mut(self.cards.entry(key.clone()).or_default());
            card.through_revision = card.through_revision.max(revision);
            card.facts
                .insert((fact.date.clone(), fact.id.clone()), fact.clone());
        }
    }

    fn remove_fact(&mut self, fact: &Fact, revision: u64) {
        for key in &fact.links {
            if let Some(c) = self.cards.get_mut(key) {
                let card = Arc::make_mut(c);
                card.through_revision = revision;
                card.facts.remove(&(fact.date.clone(), fact.id.clone()));
                if card.facts.is_empty() {
                    self.cards.remove(key);
                }
            }
        }
    }

    fn open(db: &mut Store) -> Result<Self> {
        let Some(progress) = db.get(PROGRESS)? else {
            return Ok(Self::default());
        };
        let cursor = decode(&progress.memory.source)?;
        let keys: Vec<_> = db
            .visible_keys(db.revision())?
            .filter(|(k, _)| catalog_key(k) && *k != PROGRESS)
            .map(|(k, _)| k.to_owned())
            .collect();
        let mut catalog = Self {
            cursor,
            ..Default::default()
        };
        for k in keys {
            let r = db.get(&k)?.unwrap();
            let fact: Fact = decode(&r.memory.body)?;
            let provenance: Provenance = decode(&r.memory.source)?;
            if fact.links.is_empty()
                || fact.fragment_key() != k
                || provenance.source_ids[0] != fact.id
                || provenance.through_revision > cursor.revision
            {
                return Err(Error::Corrupt("invalid derived source fragment".into()));
            }
            catalog.install_fact(Arc::new(fact), provenance.through_revision);
        }
        Ok(catalog)
    }

    fn restore(dir: &Path, source: &SharedStore, db: &mut Store) -> Result<Self> {
        let interrupted = db.get(REBUILD)?.is_some();
        let mut view = if interrupted {
            Catalog::default()
        } else {
            Catalog::open(db)?
        };
        let end = source.journal_end()?;
        // Verify the persisted prefix on open; catch rollback, replacement and a copied older WAL.
        let valid = if view.cursor.revision == end.revision {
            view.cursor == end
        } else if view.cursor.position <= end.position {
            let mut check = RevisionCursor::default();
            check
                .frames(dir, view.cursor.position, |_, _| Ok(()))
                .is_ok()
                && check == view.cursor
        } else {
            false
        };
        if interrupted || !valid {
            let mut stale: Vec<_> = db
                .visible_keys(db.revision())?
                .filter(|(k, _)| catalog_key(k))
                .map(|(k, id)| Mutation::Retract {
                    key: k.into(),
                    expected_id: id.into(),
                })
                .collect();
            // Keep the invalid cursor until the last transaction, so interrupted cleanup resumes.
            stale.sort_by_key(|m| match m {
                Mutation::Retract { key, .. } if key == REBUILD => 2,
                Mutation::Retract { key, .. } if key == PROGRESS => 1,
                _ => 0,
            });
            for batch in stale.chunks(128) {
                db.apply_metadata(batch)?;
            }
            view = Catalog::default();
        }
        Ok(view)
    }

    // Scan a fixed committed WAL prefix. Repeated changes to a fragment retain
    // just its final value and the source revision that last touched it.
    fn catch_up(
        &mut self,
        dir: &Path,
        source: &SharedStore,
        end: RevisionCursor,
    ) -> Result<Fragments> {
        let mut fragments = BTreeMap::new();
        let mut cursor = self.cursor;
        cursor.frames(dir, end.position, |next, payload| {
            let (_, batch) = crate::owned_mutations(payload)?;
            self.install_batch(source, next.revision, &batch, &mut fragments)
        })?;
        if cursor != end {
            return Err(Error::Corrupt("derived-view cursor mismatch".into()));
        }
        self.cursor = end;
        Ok(fragments)
    }

    fn install_batch(
        &mut self,
        source: &SharedStore,
        revision: u64,
        batch: &[Mutation],
        fragments: &mut Fragments,
    ) -> Result<()> {
        for m in batch {
            if let Mutation::Replace { expected_id, .. } | Mutation::Retract { expected_id, .. } = m
                && let Some(r) = source.get_by_id(expected_id)?
                && let Some(old) = extract(&r.memory)
            {
                self.remove_fact(&old, revision);
                fragments.insert(old.fragment_key(), None);
            }
            if let Mutation::Put(m) | Mutation::Replace { memory: m, .. } = m
                && let Some(fact) = extract(m)
            {
                let fact = Arc::new(fact);
                self.install_fact(fact.clone(), revision);
                fragments.insert(fact.fragment_key(), Some((fact, revision)));
            }
        }
        Ok(())
    }

    fn persist(&self, db: &mut Store, fragments: Fragments) -> Result<()> {
        let mut changes = Vec::new();
        let version = db.revision() + 1;
        for (key, fact) in fragments {
            if let Some((fact, revision)) = fact {
                let source = encode(&Provenance {
                    through_revision: revision,
                    source_ids: [fact.id.clone()],
                })?;
                changes.push(upsert(db, &key, version, source, encode(fact.as_ref())?)?);
            } else if let Some(old) = db.get(&key)? {
                changes.push(Mutation::Retract {
                    key,
                    expected_id: old.memory.id,
                });
            }
        }
        changes.push(upsert(
            db,
            PROGRESS,
            version,
            encode(&self.cursor)?,
            String::new(),
        )?);
        match db.apply_metadata(&changes) {
            Ok(_) => Ok(()),
            Err(Error::BatchTooLarge) => {
                // A whole catch-up can exceed the WAL frame limit. Mark this
                // exceptional multi-commit update so reopening after a crash
                // rebuilds from the source before publishing partial state.
                let mark = upsert(db, REBUILD, version, String::new(), String::new())?;
                db.apply_metadata(&[mark])?;
                persist_chunks(db, &changes)?;
                db.apply_metadata(&[Mutation::Retract {
                    key: REBUILD.into(),
                    expected_id: format!("{REBUILD}@{version}"),
                }])?;
                Ok(())
            }
            Err(e) => Err(e),
        }
    }

    fn sources(
        &self,
        question: &str,
        keywords: &[String],
        revision: u64,
        heads: &im::HashMap<String, String>,
        context: &QueryContext,
    ) -> ViewHits {
        let mut roots = card_keys(question);
        for word in keywords {
            let k = format!("{PREFIX}entity/{}", normalized_text(word));
            if self.cards.contains_key(&k) && !roots.contains(&k) {
                roots.push(k)
            }
        }
        let words = normalized_text(question);
        let terms = tokenize(&words);
        let date = context.question_date.map(|d| d.to_string());
        let live = |f: &Fact| {
            heads.get(&f.key) == Some(&f.id)
                && date
                    .as_ref()
                    .is_none_or(|d| f.date.is_empty() || f.date <= *d)
        };
        let lower = question.to_lowercase();
        let event_suffix = |marker| {
            ["搬进", "搬家", "搬到", "入职", "换工作"]
                .iter()
                .any(|event| {
                    lower.split_once(event).is_some_and(|(_, tail)| {
                        tail.chars()
                            .take(12)
                            .take_while(|c| !c.is_ascii_whitespace() && !"。，？！".contains(*c))
                            .any(|c| c == marker)
                    })
                })
        };
        let relative =
            ["before", "之前", "以前"].iter().any(|s| lower.contains(s)) || event_suffix('前');
        let after =
            ["after", "之后", "以后"].iter().any(|s| lower.contains(s)) || event_suffix('后');
        let mut pivot = None;
        if relative || after {
            for root in roots
                .iter()
                .filter(|k| k.ends_with("/home") || k.ends_with("/work"))
            {
                if let Some(card) = self
                    .cards
                    .get(root)
                    .filter(|c| c.through_revision <= revision)
                {
                    pivot = card
                        .facts
                        .iter()
                        .map(|(_, fact)| fact.as_ref())
                        .rev()
                        .find(|f| live(f) && !f.date.is_empty());
                    if pivot.is_some() {
                        break;
                    }
                }
            }
        }
        // A relative state lookup needs the event on the requested side of
        // the anchor and the anchor itself. ISO date ordering is deterministic.
        if let Some(p) = pivot {
            let mut proof = vec![p.id.clone()];
            let mut requested = 0;
            let mut resolved = 0;
            for root in roots
                .iter()
                .filter(|k| k.starts_with("__derived__/timeline/") && !p.links.contains(k))
            {
                requested += 1;
                if let Some(c) = self
                    .cards
                    .get(root)
                    .filter(|c| c.through_revision <= revision)
                {
                    let mut eligible = c.facts.iter().map(|(_, fact)| fact.as_ref()).filter(|f| {
                        live(f)
                            && !f.date.is_empty()
                            && ((relative && f.date < p.date) || (after && f.date > p.date))
                    });
                    let nearest = if relative {
                        eligible.next_back()
                    } else {
                        eligible.next()
                    };
                    if let Some(f) = nearest {
                        resolved += 1;
                        if !proof.contains(&f.id) {
                            proof.push(f.id.clone());
                        }
                    }
                }
            }
            if proof.len() > 1 {
                return ViewHits {
                    candidates: proof.clone(),
                    proof,
                    resolved_interval: requested == resolved,
                };
            }
        }
        let mut queue: VecDeque<_> = roots
            .into_iter()
            .map(|k| (k, Vec::<String>::new()))
            .collect();
        let mut seen = BTreeSet::new();
        let mut paths = Vec::new();
        while let Some((key, path)) = queue.pop_front() {
            if seen.len() >= 32 {
                break;
            }
            if !seen.insert(key.clone()) {
                continue;
            }
            let Some(card) = self
                .cards
                .get(&key)
                .filter(|c| c.through_revision <= revision)
            else {
                continue;
            };
            let mut candidates = Vec::new();
            for f in card
                .facts
                .iter()
                .map(|(_, fact)| fact.as_ref())
                .filter(|f| live(f) && !path.contains(&f.id))
            {
                let text = normalized_text(&f.text);
                let mut score = terms.iter().filter(|t| text.contains(**t)).count() as i32;
                if let Some(p) = pivot
                    && f.id != p.id
                    && !f.date.is_empty()
                {
                    if (relative && f.date >= p.date) || (after && f.date <= p.date) {
                        continue;
                    }
                    score += 4;
                }
                candidates.push((score, f));
            }
            candidates
                .sort_by(|(a, x), (b, y)| b.cmp(a).then(y.date.cmp(&x.date)).then(x.id.cmp(&y.id)));
            for (score, f) in candidates.into_iter().take(4) {
                let mut route = path.clone();
                route.push(f.id.clone());
                let depth = route.len();
                if depth < 3 {
                    for link in &f.links {
                        if link != &key && !seen.contains(link) {
                            queue.push_back((link.clone(), route.clone()));
                        }
                    }
                }
                if let Some(p) = pivot
                    && !route.contains(&p.id)
                {
                    route.push(p.id.clone())
                }
                paths.push((score + depth as i32, route));
            }
        }
        paths.sort_by(|a, b| {
            b.0.cmp(&a.0)
                .then(b.1.len().cmp(&a.1.len()))
                .then(a.1.cmp(&b.1))
        });
        let mut hits = ViewHits::default();
        if let Some((_, proof)) = paths.first().filter(|(_, p)| p.len() > 1) {
            hits.proof = proof.clone();
        }
        for (_, route) in paths {
            for id in route {
                if !hits.candidates.contains(&id) {
                    hits.candidates.push(id);
                    if hits.candidates.len() == 12 {
                        return hits;
                    }
                }
            }
        }
        hits
    }
}

type Fragments = BTreeMap<String, Option<(Arc<Fact>, u64)>>;

fn persist_chunks(db: &mut Store, changes: &[Mutation]) -> Result<()> {
    match db.apply_metadata(changes) {
        Ok(_) => Ok(()),
        Err(Error::BatchTooLarge) if changes.len() > 1 => {
            let (left, right) = changes.split_at(changes.len() / 2);
            persist_chunks(db, left)?;
            persist_chunks(db, right)
        }
        Err(e) => Err(e),
    }
}

pub(super) fn upsert(
    db: &mut Store,
    key: &str,
    version: u64,
    source: String,
    body: String,
) -> Result<Mutation> {
    let memory = Memory {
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

fn publish(catalog: &RwLock<Catalog>, view: &Catalog) {
    let mut current = catalog.write().unwrap();
    if current.cursor.revision < view.cursor.revision {
        *current = view.clone();
    }
}

pub(super) struct Views {
    pub(super) db: Arc<ViewStore>,
    dir: PathBuf,
    source: SharedStore,
    catalog: Arc<RwLock<Catalog>>,
    signal: Option<mpsc::SyncSender<()>>,
    worker: Option<JoinHandle<()>>,
}
impl Views {
    #[cfg(test)]
    pub fn open(dir: &Path, source: SharedStore) -> Result<Self> {
        Self::open_shared(dir, source, ViewStore::new(dir, None))
    }
    pub fn open_shared(dir: &Path, source: SharedStore, db: Arc<ViewStore>) -> Result<Self> {
        let dir = dir.canonicalize()?;
        let (tx, rx) = mpsc::sync_channel(1);
        let catalog = Arc::new(RwLock::new(Catalog::default()));
        let published = catalog.clone();
        let backing = db.clone();
        let worker_dir = dir.clone();
        let worker_source = source.clone();
        let worker = thread::Builder::new()
            .name("memoryh-views".into())
            .spawn(move || {
                let (dir, source) = (worker_dir, worker_source);
                let mut active = None;
                while rx.recv().is_ok() {
                    let result = (|| -> Result<()> {
                        if active.is_none() {
                            active = Some(backing.with(|db| Catalog::restore(&dir, &source, db))?);
                        }
                        let view = active.as_mut().unwrap();
                        let end = source.journal_end()?;
                        let changed = view.cursor != end;
                        let fragments = view.catch_up(&dir, &source, end)?;
                        publish(&published, view);
                        if changed {
                            backing.with(|db| view.persist(db, fragments))?;
                        }
                        Ok(())
                    })();
                    if let Err(error) = result {
                        // Reopen from the durable sidecar cursor at the next notification.
                        active = None;
                        eprintln!("MemoryH derived views: {error}");
                    }
                }
            })?;
        let views = Self {
            db,
            dir,
            source,
            catalog,
            signal: Some(tx),
            worker: Some(worker),
        };
        views.notify();
        Ok(views)
    }
    pub fn notify(&self) {
        if let Some(tx) = &self.signal {
            let _ = tx.try_send(());
        }
    }
    pub fn snapshot(&self) -> Catalog {
        self.catalog.read().unwrap().clone()
    }

    pub fn sources(
        &self,
        baseline: &Catalog,
        question: &str,
        keywords: &[String],
        end: RevisionCursor,
        heads: &im::HashMap<String, String>,
        context: &QueryContext,
    ) -> Result<ViewHits> {
        let latest = self.snapshot();
        // The caller captured baseline before its store snapshot. Prefer a
        // newer publication only if it still belongs to that read snapshot.
        let mut view = if latest.cursor.revision <= end.revision
            && latest.cursor.revision >= baseline.cursor.revision
        {
            latest
        } else {
            baseline.clone()
        };
        if view.cursor != end {
            view.catch_up(&self.dir, &self.source, end)?;
            publish(&self.catalog, &view);
        }
        Ok(view.sources(question, keywords, end.revision, heads, context))
    }
}
impl Drop for Views {
    fn drop(&mut self) {
        self.signal.take();
        if let Some(w) = self.worker.take() {
            let _ = w.join();
        }
    }
}
