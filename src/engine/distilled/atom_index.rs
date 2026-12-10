//! Original IDs index immutable inventory pages. Snapshots share the page cache,
//! and a replacement keeps older readers attached to the original WAL record.
use super::super::splitter::atoms::{Atom, WindowAtoms};
use crate::{Error, Result, storage::PinnedRecord};
use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

type Page = BTreeMap<String, Arc<Vec<Atom>>>;

#[derive(Clone)]
pub(in crate::engine) struct AtomIndex {
    pages: im::HashMap<String, Arc<PinnedRecord>>,
    cache: Arc<Mutex<lru::LruCache<String, Arc<Page>>>>,
}
impl Default for AtomIndex {
    fn default() -> Self {
        Self {
            pages: Default::default(),
            cache: Arc::new(Mutex::new(lru::LruCache::new(16.try_into().unwrap()))),
        }
    }
}
impl AtomIndex {
    pub fn contains_key(&self, id: &str) -> bool {
        self.pages.contains_key(id)
    }
    #[cfg(test)]
    pub fn is_empty(&self) -> bool {
        self.pages.is_empty()
    }
    pub fn remove(&mut self, id: &str) {
        self.pages.remove(id);
    }
    pub fn register(&mut self, page: PinnedRecord, ids: impl IntoIterator<Item = String>) {
        let page = Arc::new(page);
        for id in ids {
            self.pages.insert(id, page.clone());
        }
    }
    pub fn get(&self, id: &str) -> Result<Option<Arc<Vec<Atom>>>> {
        let Some(record) = self.pages.get(id) else {
            return Ok(None);
        };
        let cached = self.cache.lock().unwrap().get(&record.id).cloned();
        let page = match cached {
            Some(page) => page,
            None => {
                let r = record.read()?;
                let rows: WindowAtoms = serde_json::from_str(&r.memory.source)
                    .map_err(|e| Error::Corrupt(e.to_string()))?;
                let page: Arc<Page> = Arc::new(
                    rows.into_iter()
                        .map(|(id, atoms)| (id, Arc::new(atoms)))
                        .collect(),
                );
                self.cache
                    .lock()
                    .unwrap()
                    .put(record.id.clone(), page.clone());
                page
            }
        };
        page.get(id)
            .cloned()
            .map(Some)
            .ok_or_else(|| Error::Corrupt("inventory page is missing its indexed original".into()))
    }
}
