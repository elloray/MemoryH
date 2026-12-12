//! The frozen part of each posting list is a chain of immutable mapped arrays.
//! Retractions update live document counts and the snapshot's document-number map.
use super::*;
use crate::storage::{
    Locations,
    checkpoint::{Mapped, Mapping, Span, Writer},
};
use serde::{Deserialize, Serialize};

pub(super) struct PostingRun {
    pub(super) bounds: std::sync::OnceLock<Vec<super::block_max::Bounds>>,
    pub(super) hits: Mapped<Posting>,
    pub(super) total: usize,
    level: u32,
    pub(super) previous: Option<Arc<PostingRun>>,
}

#[derive(Serialize, Deserialize)]
struct DiskRun {
    term: u64,
    name: String,
    span: Span,
    new_hits: usize,
    merged_runs: usize,
    level: u32,
}

#[derive(Serialize, Deserialize)]
pub(crate) struct Segment {
    docs: forward::Directory,
    logical_prefixes: Vec<(u64, String)>,
    fields: std::collections::HashMap<u64, MemoryFilter>,
    times: std::collections::HashMap<u64, crate::metadata::RecordTime>,
    terms: Vec<DiskRun>,
    blocks: Vec<rows::DiskBlock>,
    dimension: Option<usize>,
    next_doc: u64,
    next_term: u64,
    generation: u64,
}

pub(crate) struct Loaded {
    segment: Segment,
    docs: Arc<forward::Table>,
    runs: Vec<Mapped<Posting>>,
    rows: rows::VectorRows,
}

impl RetrievalIndex {
    pub(crate) fn replace_forward_prefix(&mut self, count: usize, docs: Arc<forward::Table>) {
        crate::storage::checkpoint::replace_prefix(&mut self.frozen_docs, count, docs);
    }
    pub(crate) fn generation(&self) -> u64 {
        self.vector_generation
    }

    pub(crate) fn save_segment<'a>(
        &self,
        ids: impl Iterator<Item = &'a str>,
        since: u64,
        locations: &Locations,
        writer: &mut Writer,
    ) -> Result<Segment> {
        let mut docs: Vec<_> = ids
            .filter_map(|id| Some((id, self.documents.get(id)?.as_ref())))
            .collect();
        docs.sort_unstable_by_key(|(id, _)| *id);
        let terms: std::collections::BTreeSet<_> =
            docs.iter().flat_map(|(_, doc)| &doc.terms).collect();
        let mut dictionary = Vec::with_capacity(terms.len());
        for &term in terms {
            let list = &self.postings[&term];
            let mut merged = Vec::new();
            let mut level = 0;
            let mut runs = list.frozen.as_deref();
            let prune = list
                .frozen
                .as_ref()
                .is_some_and(|r| r.total / 2 > list.live);
            while let Some(run) = runs.filter(|r| prune || r.level <= level) {
                run.hits.verify()?;
                merged.push(run);
                level = run.level.max(level) + 1;
                runs = run.previous.as_deref();
            }
            let mut hits: Vec<Posting> = Vec::new();
            for run in merged.iter().rev() {
                hits.extend(
                    run.hits
                        .as_slice()
                        .iter()
                        .filter(|h| self.names.contains_key(&h.doc)),
                );
            }
            hits.extend(list.hits.iter());
            dictionary.push(DiskRun {
                term,
                name: list.term.to_string(),
                span: writer.array(&hits)?,
                new_hits: list.hits.len(),
                merged_runs: merged.len(),
                level,
            });
        }
        Ok(Segment {
            logical_prefixes: docs
                .iter()
                .filter_map(|(_, d)| {
                    Some((d.number, self.logical_prefixes.get(&d.number)?.to_string()))
                })
                .collect(),
            times: docs
                .iter()
                .filter_map(|(_, d)| Some((d.number, *self.times.by_doc.get(&d.number)?)))
                .collect(),
            fields: docs
                .iter()
                .filter_map(|(_, d)| Some((d.number, self.facets.metadata.get(&d.number)?.clone())))
                .collect(),
            docs: forward::Directory::write(
                docs.iter()
                    .map(|&(id, d)| (id, d.into(), d.anchors.as_slice())),
                writer,
            )?,
            terms: dictionary,
            blocks: self.vectors.save(
                since,
                self.dimension.unwrap_or(0),
                locations,
                writer,
                |g| self.vector_name(g),
            )?,
            dimension: self.dimension,
            next_doc: self.next_doc,
            next_term: self.next_term,
            generation: self.vector_generation,
        })
    }

    /// Repack the live posting lists and forward directory of a pinned sealed
    /// prefix. Retain run boundaries so a later incremental checkpoint can
    /// replace exactly the runs its writer merged.
    pub(crate) fn compact(&self, locations: &Locations, writer: &mut Writer) -> Result<Segment> {
        let mut ids: Vec<_> = self.names.iter().collect();
        ids.sort_unstable();
        let docs = forward::Directory::write(
            ids.into_iter().map(|id| {
                let d = self.document(id).expect("live compacted document");
                (id, d, self.context.sessions.anchors(d.key, d.number))
            }),
            writer,
        )?;
        let mut terms = Vec::new();
        for (&term, list) in &self.postings {
            debug_assert!(list.hits.is_empty());
            let runs: Vec<_> =
                std::iter::successors(list.frozen.as_deref(), |r| r.previous.as_deref()).collect();
            for run in runs.into_iter().rev() {
                run.hits.verify()?;
                let live: Vec<Posting> = run
                    .hits
                    .as_slice()
                    .iter()
                    .copied()
                    .filter(|h| self.names.contains_key(&h.doc))
                    .collect();
                terms.push(DiskRun {
                    term,
                    name: list.term.to_string(),
                    span: writer.array(&live)?,
                    new_hits: live.len(),
                    merged_runs: 0,
                    level: run.level,
                });
            }
        }
        Ok(Segment {
            docs,
            logical_prefixes: self
                .logical_prefixes
                .iter()
                .map(|(n, p)| (*n, p.to_string()))
                .collect(),
            terms,
            times: self.times.by_doc.iter().map(|(&n, &t)| (n, t)).collect(),
            fields: self
                .facets
                .metadata
                .iter()
                .map(|(n, f)| (*n, f.clone()))
                .collect(),
            blocks: self
                .vectors
                .save(0, self.dimension.unwrap_or(0), locations, writer, |g| {
                    self.vector_name(g)
                })?,
            dimension: self.dimension,
            next_doc: self.next_doc,
            next_term: self.next_term,
            generation: self.vector_generation,
        })
    }

    pub(crate) fn install_segment(&mut self, loaded: Loaded, already_live: bool) {
        let Loaded {
            segment,
            rows,
            runs,
            docs,
        } = loaded;
        self.vectors.overlay(rows);
        self.dimension = segment.dimension;
        self.next_doc = segment.next_doc;
        self.next_term = segment.next_term;
        self.vector_generation = segment.generation;
        for (disk, hits) in segment.terms.into_iter().zip(runs) {
            let DiskRun {
                term,
                name,
                new_hits,
                merged_runs,
                level,
                ..
            } = disk;
            let list = self.postings.entry(term).or_insert_with(|| {
                let name: Arc<str> = name.into();
                self.lexicon.insert(name.clone(), term);
                PostingList {
                    term: name,
                    hits: Default::default(),
                    frozen: None,
                    live: 0,
                }
            });
            if already_live {
                list.hits.clear();
            } else {
                list.live += new_hits;
            }
            for _ in 0..merged_runs {
                list.frozen = list.frozen.as_ref().and_then(|r| r.previous.clone());
            }
            let total = hits.as_slice().len() + list.frozen.as_ref().map_or(0, |run| run.total);
            list.frozen = Some(Arc::new(PostingRun {
                bounds: Default::default(),
                hits,
                total,
                level,
                previous: list.frozen.take(),
            }));
        }
        self.frozen_docs.push_back(docs.clone());
        self.documents.clear();
        if already_live {
            return;
        }
        self.logical_prefixes.extend(
            segment
                .logical_prefixes
                .into_iter()
                .map(|(n, p)| (n, Arc::<str>::from(p))),
        );
        let mut anchors = segment.docs.anchors.into_iter().peekable();
        let mut fields = segment.fields;
        let mut times = segment.times;
        for (i, (id, doc)) in docs.iter().enumerate() {
            let names = anchors
                .next_if(|(at, _)| *at as usize == i)
                .map_or_else(Vec::new, |(_, names)| names);
            self.names.insert(doc.number, Arc::from(id));
            self.total_terms += doc.len;
            self.count += 1;
            if let Some(time) = times.remove(&doc.number) {
                self.times.insert(doc.number, doc.vector, time);
            }
            if let Some(fields) = fields.remove(&doc.number) {
                self.facets.insert(doc.number, doc.vector, fields);
            }
            #[cfg(feature = "engine")]
            if doc.user {
                self.user_turns.set(doc.number, true);
            }
            if let Some(generation) = doc.vector {
                self.vector_ids.insert(generation, doc.number);
            }
            self.set_context(doc.key, doc.number, Some(names));
        }
        self.tree = Default::default();
    }
}

impl Segment {
    pub(crate) fn map_forward(&self, mapping: &Mapping) -> Result<Arc<forward::Table>> {
        self.docs.map(mapping)
    }
    pub(crate) fn load(mut self, file: &Mapping) -> Result<Loaded> {
        let rows =
            rows::VectorRows::mapped(std::mem::take(&mut self.blocks), file, self.dimension)?;
        let runs = self
            .terms
            .iter()
            .map(|run| file.array(run.span))
            .collect::<Result<_>>()?;
        Ok(Loaded {
            docs: self.docs.map(file)?,
            segment: self,
            runs,
            rows,
        })
    }
}
