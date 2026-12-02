//! The frozen part of each posting list is a chain of immutable mapped arrays.
//! Retractions update live document counts and the snapshot's document-number map.
use super::*;
use crate::storage::{
    RecordLocation,
    checkpoint::{Mapped, Mapping, Span, Writer},
};
use serde::{Deserialize, Serialize};

pub(super) struct PostingRun {
    pub(super) bounds: std::sync::OnceLock<Vec<super::block_max::Bounds>>,
    pub(super) hits: Mapped<Posting>,
    pub(super) total: usize,
    pub(super) previous: Option<Arc<PostingRun>>,
}

#[derive(Serialize, Deserialize)]
pub(crate) struct Segment {
    docs: Vec<(String, Document)>,
    terms: Vec<(u64, String, Span)>,
    blocks: Vec<rows::DiskBlock>,
    dimension: Option<usize>,
    next_doc: u64,
    next_term: u64,
    generation: u64,
}

pub(crate) struct Loaded {
    segment: Segment,
    runs: Vec<Mapped<Posting>>,
    rows: rows::VectorRows,
}

impl RetrievalIndex {
    pub(crate) fn generation(&self) -> u64 {
        self.vector_generation
    }

    pub(crate) fn save_segment<'a>(
        &self,
        ids: impl Iterator<Item = &'a str>,
        since: u64,
        locations: &im::HashMap<String, RecordLocation>,
        writer: &mut Writer,
    ) -> Result<Segment> {
        let docs: Vec<_> = ids
            .filter_map(|id| Some((id.to_owned(), (**self.documents.get(id)?).clone())))
            .collect();
        let terms: std::collections::BTreeSet<_> =
            docs.iter().flat_map(|(_, doc)| &doc.terms).collect();
        let mut dictionary = Vec::with_capacity(terms.len());
        for &term in terms {
            let list = &self.postings[&term];
            let hits: Vec<_> = list.hits.iter().copied().collect();
            dictionary.push((term, list.term.to_string(), writer.array(&hits)?));
        }
        Ok(Segment {
            docs,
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

    pub(crate) fn install_segment(&mut self, loaded: Loaded, already_live: bool) {
        let Loaded {
            segment,
            rows,
            runs,
        } = loaded;
        self.vectors.overlay(rows);
        self.dimension = segment.dimension;
        self.next_doc = segment.next_doc;
        self.next_term = segment.next_term;
        self.vector_generation = segment.generation;
        for ((term, name, _), hits) in segment.terms.into_iter().zip(runs) {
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
                list.live += hits.as_slice().len();
            }
            let total = hits.as_slice().len() + list.frozen.as_ref().map_or(0, |run| run.total);
            list.frozen = Some(Arc::new(PostingRun {
                bounds: Default::default(),
                hits,
                total,
                previous: list.frozen.take(),
            }));
        }
        if already_live {
            return;
        }
        for (id, mut doc) in segment.docs {
            let context = (doc.number, doc.anchors.clone());
            let key = doc.key.clone();
            doc.terms.sort_unstable();
            let id: Arc<str> = id.into();
            self.names.insert(doc.number, id.clone());
            self.total_terms += doc.len;
            #[cfg(feature = "engine")]
            {
                if doc.user {
                    self.user_turns.insert(doc.number);
                }
            }
            if let Some(generation) = doc.vector {
                self.vector_ids.insert(generation, doc.number);
            }
            self.documents.insert(id, Arc::new(doc));
            self.set_context(&key, Some(context));
        }
        self.tree = None;
    }
}

impl Segment {
    pub(crate) fn load(mut self, file: &Mapping) -> Result<Loaded> {
        let rows =
            rows::VectorRows::mapped(std::mem::take(&mut self.blocks), file, self.dimension)?;
        let runs = self
            .terms
            .iter()
            .map(|(_, _, span)| file.array(*span))
            .collect::<Result<_>>()?;
        Ok(Loaded {
            segment: self,
            runs,
            rows,
        })
    }
}
