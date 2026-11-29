//! Immutable snapshots share dense row blocks. A write copies at most one touched
//! block of floats. Retired slots are ignored, and empty blocks are released.
use std::sync::Arc;

const ROWS: usize = 128;

#[derive(Clone, Default)]
pub(super) struct VectorRows {
    blocks: im::OrdMap<u64, Arc<Block>>,
}

#[derive(Clone, Default)]
struct Block {
    ids: Vec<Option<String>>,
    values: Values,
    live: usize,
}

#[derive(Clone)]
enum Values {
    Active(Vec<f32>),
    Sealed(crate::checkpoint::Mapped<f32>),
}

impl Default for Values {
    fn default() -> Self {
        Self::Active(Vec::new())
    }
}

impl std::ops::Deref for Values {
    type Target = [f32];
    fn deref(&self) -> &[f32] {
        match self {
            Self::Active(v) => v,
            Self::Sealed(v) => v.as_slice(),
        }
    }
}

#[derive(serde::Serialize, serde::Deserialize)]
pub(super) struct DiskBlock {
    key: u64,
    ids: Vec<Option<String>>,
    values: crate::checkpoint::Span,
}

impl VectorRows {
    pub(super) fn save(
        &self,
        since: u64,
        writer: &mut crate::checkpoint::Writer,
    ) -> crate::Result<Vec<DiskBlock>> {
        self.blocks
            .range(since / ROWS as u64..)
            .map(|(&key, block)| {
                Ok(DiskBlock {
                    key,
                    ids: block.ids.clone(),
                    values: writer.array(&block.values[..])?,
                })
            })
            .collect()
    }

    pub(super) fn mapped(
        blocks: Vec<DiskBlock>,
        file: &crate::checkpoint::Mapping,
        dim: Option<usize>,
    ) -> crate::Result<Self> {
        let mut rows = Self::default();
        for block in blocks {
            let values = file.array::<f32>(block.values)?;
            if block.ids.len() > ROWS
                || block.ids.len().checked_mul(dim.unwrap_or(0)) != Some(values.as_slice().len())
            {
                return Err(crate::Error::Corrupt(
                    "invalid checkpoint vector block".into(),
                ));
            }
            let live = block.ids.iter().flatten().count();
            rows.blocks.insert(
                block.key,
                Arc::new(Block {
                    ids: block.ids,
                    values: Values::Sealed(values),
                    live,
                }),
            );
        }
        Ok(rows)
    }

    pub(super) fn overlay(&mut self, rows: Self) {
        for (key, block) in rows.blocks {
            self.blocks.insert(key, block);
        }
    }

    pub fn insert(&mut self, generation: u64, id: &str, vector: &[f32]) {
        let (key, row) = slot(generation);
        let block = Arc::make_mut(self.blocks.entry(key).or_default());
        block.ids.resize(row + 1, None);
        block.ids[row] = Some(id.to_owned());
        if let Values::Sealed(v) = &block.values {
            block.values = Values::Active(v.as_slice().to_vec());
        }
        let Values::Active(values) = &mut block.values else {
            unreachable!()
        };
        values.resize(row * vector.len(), 0.);
        values.extend_from_slice(vector);
        block.live += 1;
    }

    pub fn remove(&mut self, generation: u64) {
        let (key, row) = slot(generation);
        let block = self.blocks.get_mut(&key).expect("indexed vector block");
        if block.live == 1 {
            self.blocks.remove(&key);
        } else {
            let block = Arc::make_mut(block);
            block.ids[row] = None;
            block.live -= 1;
        }
    }

    pub fn get(&self, generation: u64, dim: usize) -> &[f32] {
        let (key, row) = slot(generation);
        &self.blocks[&key].values[row * dim..(row + 1) * dim]
    }

    #[cfg(feature = "qwen")]
    pub fn scores_batch(&self, queries: &[&[f32]], limit: usize) -> Vec<Vec<super::RecallHit>> {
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
            let count = queries.len();
            let mut products = vec![0.; ROWS * count];
            for block in self.blocks.values() {
                let out = &mut products[..block.ids.len() * count];
                multiply(&block.values, &packed, first.len(), count, out);
                for (id, row) in block.ids.iter().zip(out.chunks_exact(count)) {
                    let Some(id) = id else { continue };
                    for (heap, &score) in heaps.iter_mut().zip(row) {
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

#[cfg(feature = "qwen")]
#[derive(Clone, Copy)]
struct Neighbor<'a> {
    id: &'a str,
    score: f32,
}

#[cfg(feature = "qwen")]
impl Ord for Neighbor<'_> {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        other
            .score
            .total_cmp(&self.score)
            .then_with(|| self.id.cmp(other.id))
    }
}

#[cfg(feature = "qwen")]
impl PartialOrd for Neighbor<'_> {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

#[cfg(feature = "qwen")]
impl PartialEq for Neighbor<'_> {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other).is_eq()
    }
}

#[cfg(feature = "qwen")]
impl Eq for Neighbor<'_> {}

fn slot(generation: u64) -> (u64, usize) {
    let index = generation - 1;
    (index / ROWS as u64, (index % ROWS as u64) as usize)
}

#[cfg(all(feature = "qwen", target_os = "macos"))]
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

#[cfg(feature = "qwen")]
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

#[cfg(all(test, feature = "qwen"))]
mod tests {
    use super::*;

    #[test]
    fn batched_heaps_match_scalar_search_with_ties_holes_and_shared_snapshots() {
        let mut rows = VectorRows::default();
        for n in 1..=288 {
            let v = [(n % 7) as f32 - 3., (n % 5) as f32 - 2.];
            rows.insert(n, &format!("r{n:03}"), &v);
        }
        let old = rows.clone();
        for n in (2..=288).step_by(3) {
            rows.remove(n);
        }
        let queries: &[&[f32]] = &[&[0., 1.], &[1., 0.], &[1., -1.]];
        for (index, retired) in [(&old, false), (&rows, true)] {
            for (query, hits) in queries.iter().zip(index.scores_batch(queries, 17)) {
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
            assert!(index.scores_batch(&[], 2).is_empty());
            assert!(index.scores_batch(&[queries[0]], 0)[0].is_empty());
        }
    }
}
