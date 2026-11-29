//! Direct numeric addressing within sparse pages. Fully retired pages are released.
use std::sync::Arc;

const PAGE: u64 = 128;

#[derive(Clone, Default)]
pub(super) struct DocNames(im::HashMap<u64, Arc<Page>>);

#[derive(Clone, Default)]
struct Page {
    slots: Vec<Option<String>>,
    live: usize,
}

impl DocNames {
    pub fn insert(&mut self, doc: u64, name: String) {
        let page = Arc::make_mut(self.0.entry(doc / PAGE).or_default());
        let slot = (doc % PAGE) as usize;
        if page.slots.len() <= slot {
            page.slots.resize(slot + 1, None);
        }
        if page.slots[slot].replace(name).is_none() {
            page.live += 1;
        }
    }
    pub fn remove(&mut self, doc: &u64) {
        let key = *doc / PAGE;
        let page = Arc::make_mut(self.0.get_mut(&key).expect("live document page"));
        page.slots[(*doc % PAGE) as usize] = None;
        page.live -= 1;
        if page.live == 0 {
            self.0.remove(&key);
        }
    }
    fn get(&self, doc: u64) -> Option<&String> {
        self.0
            .get(&(doc / PAGE))?
            .slots
            .get((doc % PAGE) as usize)?
            .as_ref()
    }
    pub fn contains_key(&self, doc: &u64) -> bool {
        self.get(*doc).is_some()
    }
}
impl std::ops::Index<&u64> for DocNames {
    type Output = String;
    fn index(&self, doc: &u64) -> &String {
        self.get(*doc).expect("live document number")
    }
}
