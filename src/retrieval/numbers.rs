//! Direct numeric addressing within sparse pages. Fully retired pages are released.
use std::sync::Arc;

const PAGE: u64 = 128;

#[derive(Clone, Default)]
pub(super) struct DocNames(im::HashMap<u64, Arc<Page>>);

#[derive(Clone, Default)]
struct Page {
    slots: Vec<Option<Arc<str>>>,
    live: usize,
}

impl DocNames {
    pub fn iter(&self) -> impl Iterator<Item = &str> {
        self.0
            .values()
            .flat_map(|page| page.slots.iter().filter_map(Option::as_deref))
    }
    pub fn insert(&mut self, doc: u64, name: Arc<str>) {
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
    pub(super) fn get(&self, doc: u64) -> Option<&str> {
        self.shared(doc).map(AsRef::as_ref)
    }
    pub(super) fn shared(&self, doc: u64) -> Option<&Arc<str>> {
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
    type Output = str;
    fn index(&self, doc: &u64) -> &str {
        self.get(*doc).expect("live document number")
    }
}

// Four-byte document handles on the normal path. Rare histories beyond u32::MAX
// use a sparse overflow table while preserving their on-disk 64-bit generations.
#[derive(Clone, Default)]
pub(super) struct VectorIds {
    small: im::OrdMap<u64, u32>,
    overflow: im::HashMap<u64, u64>,
}
impl VectorIds {
    pub fn insert(&mut self, generation: u64, number: u64) {
        self.small
            .insert(generation, u32::try_from(number).unwrap_or(u32::MAX));
        if number >= u64::from(u32::MAX) {
            self.overflow.insert(generation, number);
        }
    }
    pub fn remove(&mut self, k: &u64) {
        self.small.remove(k);
        self.overflow.remove(k);
    }
    pub fn get(&self, k: &u64) -> u64 {
        let n = self.small[k];
        if n == u32::MAX {
            self.overflow[k]
        } else {
            u64::from(n)
        }
    }
    #[cfg(feature = "engine")]
    pub fn len(&self) -> usize {
        self.small.len()
    }
    pub fn range(&self, r: impl std::ops::RangeBounds<u64>) -> impl Iterator<Item = u64> + '_ {
        self.small.range(r).map(|(k, _)| *k)
    }
}
