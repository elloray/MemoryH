//! Immutable snapshots share dense row blocks. A write copies at most one touched
//! block of floats. Retired slots are ignored, and empty blocks are released.
use crate::storage::{RecordLocation, checkpoint, format};
use std::{borrow::Cow, sync::Arc};
#[cfg(feature = "engine")]
mod sq8;

const ROWS: usize = 128;

#[derive(Clone, Default)]
pub(super) struct VectorRows {
    blocks: im::OrdMap<u64, Arc<Block>>,
    verified: Arc<std::sync::OnceLock<bool>>,
}

#[derive(Clone, Default)]
struct Block {
    live_rows: Vec<bool>,
    values: Values,
    live: usize,
}

#[derive(Clone)]
enum Values {
    Active(Vec<f32>),
    Sealed(checkpoint::Mapped<f32>),
    Wal(Arc<WalBlock>),
}

// A sealed checkpoint stores only the validated WAL location of each vector.
struct WalBlock {
    checksum: Option<u32>,
    verified: std::sync::OnceLock<bool>,
    rows: Vec<Option<(Arc<memmap2::Mmap>, usize)>>,
    dim: usize,
    #[cfg(feature = "engine")]
    quantized: std::sync::OnceLock<sq8::Codes>,
}

impl Clone for WalBlock {
    fn clone(&self) -> Self {
        Self {
            checksum: self.checksum,
            verified: self.verified.clone(),
            rows: self.rows.clone(),
            dim: self.dim,
            #[cfg(feature = "engine")]
            quantized: Default::default(),
        }
    }
}
impl WalBlock {
    fn valid(&self) -> bool {
        let Some(checksum) = self.checksum else {
            return true;
        };
        *self.verified.get_or_init(|| {
            let mut hash = crc32fast::Hasher::new();
            for (map, start) in self.rows.iter().flatten() {
                hash.update(&map[*start..*start + self.dim * 4]);
            }
            hash.finalize() == checksum
        })
    }

    fn row(&self, row: usize) -> Vec<f32> {
        match &self.rows[row] {
            Some((map, at)) => {
                crate::retrieval::normalize(crate::embedding_values(&map[*at..*at + self.dim * 4]))
                    .expect("validated nonzero WAL vector")
            }
            None => vec![0.; self.dim],
        }
    }
    fn decode(&self) -> Vec<f32> {
        (0..self.rows.len()).flat_map(|i| self.row(i)).collect()
    }
}

impl Values {
    fn full(&self) -> Cow<'_, [f32]> {
        match self {
            Self::Active(v) => Cow::Borrowed(v),
            Self::Sealed(m) => Cow::Borrowed(m.as_slice()),
            Self::Wal(w) => Cow::Owned(w.decode()),
        }
    }
    fn row(&self, i: usize, dim: usize) -> Cow<'_, [f32]> {
        let start = i * dim;
        match self {
            Self::Active(v) => Cow::Borrowed(&v[start..start + dim]),
            Self::Sealed(m) => Cow::Borrowed(&m.as_slice()[start..start + dim]),
            Self::Wal(w) => Cow::Owned(w.row(i)),
        }
    }
}
impl Default for Values {
    fn default() -> Self {
        Self::Active(Vec::new())
    }
}

#[derive(serde::Serialize, serde::Deserialize)]
pub(super) struct DiskBlock {
    key: u64,
    ids: Vec<Option<String>>,
    values: checkpoint::Span,
}

impl VectorRows {
    pub(super) fn verify(&self) -> crate::Result<()> {
        let ok = self.verified.get_or_init(|| {
            self.blocks
                .values()
                .all(|block| !matches!(&block.values, Values::Wal(w) if !w.valid()))
        });
        if *ok {
            Ok(())
        } else {
            Err(crate::Error::Corrupt(
                "WAL vector block checksum mismatch".into(),
            ))
        }
    }

    pub(super) fn verify_tail(&self) -> crate::Result<()> {
        if self
            .blocks
            .get_max()
            .is_some_and(|(_, b)| matches!(&b.values,Values::Wal(w) if !w.valid()))
        {
            return Err(crate::Error::Corrupt(
                "WAL vector block checksum mismatch".into(),
            ));
        }
        Ok(())
    }
    pub(super) fn save<'a>(
        &self,
        since: u64,
        dim: usize,
        locations: &im::HashMap<String, RecordLocation>,
        writer: &mut checkpoint::Writer,
        name: impl Fn(u64) -> &'a str,
    ) -> crate::Result<Vec<DiskBlock>> {
        self.blocks
            .range(since / ROWS as u64..)
            .map(|(&key, block)| {
                let ids: Vec<_> = block
                    .live_rows
                    .iter()
                    .enumerate()
                    .map(|(i, live)| {
                        live.then(|| name(key * ROWS as u64 + i as u64 + 1).to_owned())
                    })
                    .collect();
                let mut offsets = Vec::with_capacity(ids.len() + 1);
                let mut hash = crc32fast::Hasher::new();
                for id in &ids {
                    let Some(id) = id else {
                        offsets.push([0, 0]);
                        continue;
                    };
                    let at = locations
                        .get(id)
                        .ok_or_else(|| crate::Error::Corrupt("missing vector location".into()))?;
                    let offset = at.location.offset + at.len as u64 + 4;
                    let (map, start) = writer.wal.vector(at.location.segment, offset, dim)?;
                    hash.update(&map[start..start + dim * 4]);
                    offsets.push([at.location.segment, offset]);
                }
                offsets.push([0, u64::from(hash.finalize())]);
                Ok(DiskBlock {
                    key,
                    ids,
                    values: writer.array(&offsets)?,
                })
            })
            .collect()
    }

    pub(super) fn mapped(
        blocks: Vec<DiskBlock>,
        file: &checkpoint::Mapping,
        dim: Option<usize>,
    ) -> crate::Result<Self> {
        let mut rows = Self::default();
        for block in blocks {
            let dim = dim.unwrap_or(0);
            if block.ids.len() > ROWS || dim == 0 || dim > format::MAX_BATCH_BYTES / 4 {
                return Err(crate::Error::Corrupt(
                    "invalid checkpoint vector shape".into(),
                ));
            }
            let values =
                if file.wal_backed {
                    let offsets = file.array::<[u64; 2]>(block.values)?;
                    offsets.verify()?;
                    if offsets.as_slice().len() != block.ids.len() + 1 {
                        return Err(crate::Error::Corrupt(
                            "invalid checkpoint vector offsets".into(),
                        ));
                    }
                    let mut rows = Vec::with_capacity(block.ids.len());
                    for (id, &[segment, offset]) in block.ids.iter().zip(offsets.as_slice()) {
                        rows.push(if id.is_some() {
                            Some(file.wal.vector(segment, offset, dim)?)
                        } else {
                            None
                        });
                    }
                    let &[0, crc] = offsets.as_slice().last().unwrap() else {
                        return Err(crate::Error::Corrupt("invalid WAL block trailer".into()));
                    };
                    Values::Wal(Arc::new(WalBlock {
                        checksum: Some(u32::try_from(crc).map_err(|_| {
                            crate::Error::Corrupt("invalid WAL block checksum".into())
                        })?),
                        verified: Default::default(),
                        rows,
                        dim,
                        #[cfg(feature = "engine")]
                        quantized: Default::default(),
                    }))
                } else {
                    let values = file.array::<f32>(block.values)?;
                    if block.ids.len() > ROWS
                        || block.ids.len().checked_mul(dim) != Some(values.as_slice().len())
                    {
                        return Err(crate::Error::Corrupt(
                            "invalid checkpoint vector block".into(),
                        ));
                    }
                    Values::Sealed(values)
                };
            let live = block.ids.iter().flatten().count();
            rows.blocks.insert(
                block.key,
                Arc::new(Block {
                    live_rows: block.ids.iter().map(Option::is_some).collect(),
                    values,
                    live,
                }),
            );
        }
        Ok(rows)
    }

    pub(super) fn overlay(&mut self, rows: Self) {
        self.verified = Default::default();
        for (key, block) in rows.blocks {
            self.blocks.insert(key, block);
        }
    }

    pub fn insert(
        &mut self,
        generation: u64,
        vector: &[f32],
        original: Option<(Arc<memmap2::Mmap>, usize)>,
    ) {
        let (key, row) = slot(generation);
        let block = Arc::make_mut(self.blocks.entry(key).or_default());
        block.live_rows.resize(row + 1, false);
        block.live_rows[row] = true;
        block.live += 1;
        if let Some(original) = original {
            if matches!(&block.values, Values::Active(v) if v.is_empty()) {
                block.values = Values::Wal(Arc::new(WalBlock {
                    checksum: None,
                    verified: Default::default(),
                    rows: Vec::new(),
                    dim: vector.len(),
                    #[cfg(feature = "engine")]
                    quantized: Default::default(),
                }));
            }
            if let Values::Wal(w) = &mut block.values {
                let w = Arc::make_mut(w);
                // A checkpoint tail is checked before appending to it.
                w.checksum = None;
                #[cfg(feature = "engine")]
                {
                    w.quantized.take();
                }
                w.rows.resize(row + 1, None);
                w.rows[row] = Some(original);
                return;
            }
        }
        if !matches!(block.values, Values::Active(_)) {
            block.values = Values::Active(block.values.full().into_owned());
        }
        let Values::Active(values) = &mut block.values else {
            unreachable!()
        };
        values.resize(row * vector.len(), 0.);
        values.extend_from_slice(vector);
    }

    pub fn remove(&mut self, generation: u64) {
        let (key, row) = slot(generation);
        let block = self.blocks.get_mut(&key).expect("indexed vector block");
        if block.live == 1 {
            self.blocks.remove(&key);
        } else {
            let block = Arc::make_mut(block);
            block.live_rows[row] = false;
            block.live -= 1;
        }
    }

    #[cfg(feature = "engine")]
    pub(super) fn pack(
        &self,
        count: usize,
        dim: usize,
        number: impl Fn(u64) -> u64,
    ) -> (Vec<u64>, Vec<f32>) {
        let mut ids = Vec::with_capacity(count);
        let mut values = Vec::with_capacity(count * dim);
        for (&key, block) in &self.blocks {
            let rows = block.values.full();
            for (i, (live, row)) in block
                .live_rows
                .iter()
                .zip(rows.chunks_exact(dim))
                .enumerate()
            {
                if *live {
                    ids.push(number(key * ROWS as u64 + i as u64 + 1));
                    values.extend_from_slice(row);
                }
            }
        }
        (ids, values)
    }

    pub fn get(&self, generation: u64, dim: usize) -> Cow<'_, [f32]> {
        let (key, row) = slot(generation);
        self.blocks[&key].values.row(row, dim)
    }

    #[cfg(feature = "engine")]
    pub fn scores_batch<'a>(
        &self,
        queries: &[&[f32]],
        limit: usize,
        cache: bool,
        name: impl Fn(u64) -> &'a str,
    ) -> Vec<Vec<super::RecallHit>> {
        use std::collections::BinaryHeap;
        let capacity = limit.min(self.blocks.len().saturating_mul(ROWS));
        let mut heaps: Vec<_> = (0..queries.len())
            .map(|_| BinaryHeap::with_capacity(capacity))
            .collect();
        if let Some(first) = queries.first()
            && !self.blocks.is_empty()
            && limit != 0
        {
            let packed: Vec<_> = queries.iter().flat_map(|q| q.iter().copied()).collect();
            let quantized_queries = std::cell::OnceCell::new();
            let count = queries.len();
            let mut products = vec![0.; ROWS * count];
            for (&key, block) in &self.blocks {
                let out = &mut products[..block.live_rows.len() * count];
                if cache
                    && let Values::Wal(w) = &block.values
                    && (32..=16384).contains(&w.dim)
                {
                    let codes = w.quantized.get_or_init(|| sq8::Codes::new(w));
                    codes.search(
                        w,
                        |i| block.live_rows[i].then(|| name(key * ROWS as u64 + i as u64 + 1)),
                        quantized_queries.get_or_init(|| {
                            queries
                                .iter()
                                .map(|q| sq8::Query::new(q))
                                .collect::<Vec<_>>()
                        }),
                        queries,
                        limit,
                        &mut heaps,
                    );
                    continue;
                }
                multiply(&block.values.full(), &packed, first.len(), count, out);
                for (i, (live, row)) in block
                    .live_rows
                    .iter()
                    .zip(out.chunks_exact(count))
                    .enumerate()
                {
                    if !live {
                        continue;
                    }
                    let mut id = None;
                    for (heap, &score) in heaps.iter_mut().zip(row) {
                        if heap.len() == limit && score < heap.peek().unwrap().score {
                            continue;
                        }
                        let id = *id.get_or_insert_with(|| name(key * ROWS as u64 + i as u64 + 1));
                        let hit = Neighbor { id, score };
                        if heap.len() < limit {
                            heap.push(hit);
                        } else if hit < *heap.peek().unwrap() {
                            *heap.peek_mut().unwrap() = hit;
                        }
                    }
                }
            }
        }
        heaps
            .into_iter()
            .map(|heap| {
                heap.into_sorted_vec()
                    .into_iter()
                    .map(|n| super::RecallHit {
                        id: n.id.to_owned(),
                        score: f64::from(n.score),
                    })
                    .collect()
            })
            .collect()
    }
}

#[cfg(feature = "engine")]
#[derive(Clone, Copy)]
struct Neighbor<'a> {
    id: &'a str,
    score: f32,
}

#[cfg(feature = "engine")]
impl Ord for Neighbor<'_> {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        other
            .score
            .total_cmp(&self.score)
            .then_with(|| self.id.cmp(other.id))
    }
}

#[cfg(feature = "engine")]
impl PartialOrd for Neighbor<'_> {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

#[cfg(feature = "engine")]
impl PartialEq for Neighbor<'_> {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other).is_eq()
    }
}

#[cfg(feature = "engine")]
impl Eq for Neighbor<'_> {}

fn slot(generation: u64) -> (u64, usize) {
    let index = generation - 1;
    (index / ROWS as u64, (index % ROWS as u64) as usize)
}

#[cfg(all(feature = "engine", target_os = "macos"))]
#[link(name = "Accelerate", kind = "framework")]
unsafe extern "C" {
    fn cblas_sgemv(
        layout: i32,
        trans_a: i32,
        m: i32,
        n: i32,
        alpha: f32,
        a: *const f32,
        lda: i32,
        x: *const f32,
        incx: i32,
        beta: f32,
        y: *mut f32,
        incy: i32,
    );
    fn cblas_sgemm(
        layout: i32,
        trans_a: i32,
        trans_b: i32,
        m: i32,
        n: i32,
        k: i32,
        alpha: f32,
        a: *const f32,
        lda: i32,
        b: *const f32,
        ldb: i32,
        beta: f32,
        c: *mut f32,
        ldc: i32,
    );
}

#[cfg(feature = "engine")]
fn multiply(rows: &[f32], queries: &[f32], dim: usize, count: usize, out: &mut [f32]) {
    assert_eq!(rows.len(), (out.len() / count) * dim);
    assert_eq!(queries.len(), count * dim);
    #[cfg(target_os = "macos")]
    if let (Ok(k), Ok(n)) = (i32::try_from(dim), i32::try_from(count)) {
        if count == 1 {
            // Single-vector queries do not need matrix packing in Accelerate.
            unsafe {
                cblas_sgemv(
                    101,
                    111,
                    out.len() as i32,
                    k,
                    1.,
                    rows.as_ptr(),
                    k,
                    queries.as_ptr(),
                    1,
                    0.,
                    out.as_mut_ptr(),
                    1,
                );
            }
            return;
        }
        // A is [rows, dim], B is [queries, dim]. C is row-major [rows, queries].
        unsafe {
            cblas_sgemm(
                101,
                111,
                112,
                (out.len() / count) as i32,
                n,
                k,
                1.,
                rows.as_ptr(),
                k,
                queries.as_ptr(),
                k,
                0.,
                out.as_mut_ptr(),
                n,
            );
        }
        return;
    }
    for (row, products) in rows.chunks_exact(dim).zip(out.chunks_exact_mut(count)) {
        for (query, product) in queries.chunks_exact(dim).zip(products) {
            *product = super::dot(row, query);
        }
    }
}

#[cfg(all(test, feature = "engine"))]
mod tests {
    use super::*;

    #[test]
    fn batched_heaps_match_scalar_search_with_ties_holes_and_shared_snapshots() {
        let mut rows = VectorRows::default();
        let names: Vec<_> = (0..=288).map(|n| format!("r{n:03}")).collect();
        let name = |g: u64| names[g as usize].as_str();
        for n in 1..=288 {
            let v = [(n % 7) as f32 - 3., (n % 5) as f32 - 2.];
            rows.insert(n, &v, None);
        }
        let old = rows.clone();
        for n in (2..=288).step_by(3) {
            rows.remove(n);
        }
        let queries: &[&[f32]] = &[&[0., 1.], &[1., 0.], &[1., -1.]];
        for (index, retired) in [(&old, false), (&rows, true)] {
            for (query, hits) in queries
                .iter()
                .zip(index.scores_batch(queries, 17, true, name))
            {
                let mut expected: Vec<_> = (1..=288)
                    .filter(|n| !retired || n % 3 != 2)
                    .map(|n| {
                        (
                            format!("r{n:03}"),
                            ((n % 7) as f32 - 3.) * query[0] + ((n % 5) as f32 - 2.) * query[1],
                        )
                    })
                    .collect();
                expected.sort_by(|(a, x), (b, y)| y.total_cmp(x).then(a.cmp(b)));
                assert_eq!(hits.len(), 17);
                for (hit, (id, score)) in hits.iter().zip(&expected) {
                    assert_eq!(&hit.id, id);
                    assert_eq!(hit.score, f64::from(*score));
                }
            }
            assert!(index.scores_batch(&[], 2, false, name).is_empty());
            assert!(index.scores_batch(&[queries[0]], 0, true, name)[0].is_empty());
        }
    }
}
