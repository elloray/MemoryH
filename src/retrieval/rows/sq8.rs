//! Only SQ8 codes stay resident. Upper bounds include the quantization residual
//! of both operands, so any row that could tie the exact top K is rescored
//! (from WAL FP32 when present, or via selective on-demand recomputation when
//! vectors are persisted in compact SQ8 form).
#[cfg(feature = "engine")]
use super::RecomputeOptions;
use super::{Neighbor, Values};
use crate::storage::format;
#[cfg(feature = "engine")]
use std::cmp::Ordering;
#[cfg(feature = "engine")]
use std::collections::HashMap;
use std::collections::BinaryHeap;
#[cfg(feature = "engine")]
use std::sync::Arc;

#[derive(Clone, Copy)]
struct Scale {
    step: f64,
    norm: f64,
    residual: f64,
}

fn encode(row: &[f32], codes: &mut Vec<i8>) -> Scale {
    let max = row.iter().fold(0.0f32, |m, x| m.max(x.abs()));
    let step = if max > 0. { f64::from(max) / 127. } else { 1. };
    let (mut norm, mut residual) = (0., 0.);
    for &x in row {
        let x = f64::from(x);
        let code = (x / step).round() as i8;
        codes.push(code);
        norm += x * x;
        residual += (x - step * f64::from(code)).powi(2);
    }
    Scale {
        step,
        norm: norm.sqrt(),
        residual: residual.sqrt(),
    }
}

pub(super) struct Query {
    codes: Vec<i8>,
    scale: Scale,
}

impl Query {
    pub(super) fn new(row: &[f32]) -> Self {
        let mut codes = Vec::with_capacity(row.len());
        let scale = encode(row, &mut codes);
        Self { codes, scale }
    }
}

// A 16K-dimensional row fits a signed 32-bit accumulator even at |code|=127.
pub(super) fn code_dot(a: &[i8], b: &[i8]) -> i32 {
    #[cfg(target_arch = "aarch64")]
    if std::arch::is_aarch64_feature_detected!("dotprod") {
        return unsafe { neon_dot(a, b) };
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512vnni")
            && std::arch::is_x86_feature_detected!("avx512bw")
        {
            return unsafe { vnni_dot(a, b) };
        }
        if std::arch::is_x86_feature_detected!("avx2") {
            return unsafe { avx2_dot(a, b) };
        }
    }
    scalar_dot(a, b)
}

fn scalar_dot(a: &[i8], b: &[i8]) -> i32 {
    a.iter()
        .zip(b)
        .map(|(&x, &y)| i32::from(x) * i32::from(y))
        .sum()
}

/// Asymmetric FP32-query × SQ8-doc dot product (zero query quantization error).
#[inline]
pub(super) fn asymmetric_dot(query: &[f32], codes: &[i8], step: f64) -> f32 {
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    let mut qc = query.chunks_exact(4);
    let mut cc = codes.chunks_exact(4);
    for (q, c) in qc.by_ref().zip(cc.by_ref()) {
        s0 += q[0] * f32::from(c[0]);
        s1 += q[1] * f32::from(c[1]);
        s2 += q[2] * f32::from(c[2]);
        s3 += q[3] * f32::from(c[3]);
    }
    let mut tail = 0.0f32;
    for (&q, &c) in qc.remainder().iter().zip(cc.remainder()) {
        tail += q * f32::from(c);
    }
    let sum = f64::from((s0 + s1) + (s2 + s3) + tail);
    (sum * step) as f32
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn avx2_dot(a: &[i8], b: &[i8]) -> i32 {
    use std::arch::x86_64::*;
    let mut acc = _mm256_setzero_si256();
    let (mut x, mut y) = (a.chunks_exact(16), b.chunks_exact(16));
    for (l, r) in x.by_ref().zip(y.by_ref()) {
        let left = _mm256_cvtepi8_epi16(unsafe { _mm_loadu_si128(l.as_ptr().cast()) });
        let right = _mm256_cvtepi8_epi16(unsafe { _mm_loadu_si128(r.as_ptr().cast()) });
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(left, right));
    }
    let lanes: [i32; 8] = unsafe { std::mem::transmute(acc) };
    lanes.iter().sum::<i32>() + scalar_dot(x.remainder(), y.remainder())
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512vnni,avx512bw")]
unsafe fn vnni_dot(a: &[i8], b: &[i8]) -> i32 {
    use std::arch::x86_64::*;
    let mut acc = _mm512_setzero_si512();
    let bias = _mm512_set1_epi8(i8::MIN);
    let mut correction = _mm512_setzero_si512();
    let (mut x, mut y) = (a.chunks_exact(64), b.chunks_exact(64));
    for (l, r) in x.by_ref().zip(y.by_ref()) {
        let left = unsafe { _mm512_loadu_si512(l.as_ptr().cast()) };
        let right = unsafe { _mm512_loadu_si512(r.as_ptr().cast()) };
        // dpbusd uses unsigned bytes on the left. Subtract the bias times the right row.
        acc = _mm512_dpbusd_epi32(acc, _mm512_xor_si512(left, bias), right);
        correction = _mm512_dpbusd_epi32(correction, bias, right);
    }
    _mm512_reduce_add_epi32(_mm512_sub_epi32(acc, correction))
        + scalar_dot(x.remainder(), y.remainder())
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn neon_dot(a: &[i8], b: &[i8]) -> i32 {
    use std::arch::aarch64::*;
    let mut acc = vdupq_n_s32(0);
    let (mut x, mut y) = (a.chunks_exact(16), b.chunks_exact(16));
    for (l, r) in x.by_ref().zip(y.by_ref()) {
        // Each chunk holds exactly 16 valid bytes.
        unsafe {
            std::arch::asm!("sdot {acc:v}.4s, {left:v}.16b, {right:v}.16b",
                acc=inout(vreg) acc, left=in(vreg) vld1q_s8(l.as_ptr()), right=in(vreg) vld1q_s8(r.as_ptr()),
                options(pure,nomem,nostack));
        }
    }
    vaddvq_s32(acc)
        + x.remainder()
            .iter()
            .zip(y.remainder())
            .map(|(&x, &y)| i32::from(x) * i32::from(y))
            .sum::<i32>()
}

#[cfg(feature = "engine")]
#[derive(Clone, Copy)]
pub(super) struct Floor(pub(super) f64);

#[cfg(feature = "engine")]
impl Ord for Floor {
    fn cmp(&self, other: &Self) -> Ordering {
        // Smallest lower bound sits at the top of the max-heap.
        other.0.total_cmp(&self.0)
    }
}
#[cfg(feature = "engine")]
impl PartialOrd for Floor {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
#[cfg(feature = "engine")]
impl PartialEq for Floor {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other).is_eq()
    }
}
#[cfg(feature = "engine")]
impl Eq for Floor {}

#[cfg(feature = "engine")]
#[derive(Clone, Copy)]
pub(super) struct Candidate<'a> {
    pub(super) id: &'a str,
    pub(super) score: f32,
    pub(super) band: f64,
    pub(super) exact: bool,
}

#[cfg(feature = "engine")]
impl Candidate<'_> {
    pub(super) fn cmp_rank(&self, other: &Self) -> Ordering {
        other
            .score
            .total_cmp(&self.score)
            .then_with(|| self.id.cmp(other.id))
    }
}

#[cfg(feature = "engine")]
pub(super) fn push_floor(heap: &mut BinaryHeap<Floor>, k: usize, lower: f64) {
    if heap.len() < k {
        heap.push(Floor(lower));
    } else if lower > heap.peek().unwrap().0 {
        *heap.peek_mut().unwrap() = Floor(lower);
    }
}

#[cfg(feature = "engine")]
pub(super) fn safe_cutoff(heap: &BinaryHeap<Floor>, k: usize) -> f64 {
    if heap.len() == k {
        heap.peek().unwrap().0
    } else {
        f64::NEG_INFINITY
    }
}

#[derive(Clone)]
pub(super) struct Codes {
    rows: Vec<i8>,
    scales: Vec<Scale>,
}

impl Codes {
    pub(super) fn new(values: &Values, dim: usize, count: usize) -> Self {
        let mut rows = Vec::with_capacity(dim * count);
        let mut scales = Vec::with_capacity(count);
        for i in 0..count {
            if let Some(bytes) = values.sq8_bytes(i) {
                let ([step, norm, residual], codes) = format::decode_sq8(bytes);
                rows.extend_from_slice(codes);
                scales.push(Scale {
                    step: f64::from(step),
                    norm: f64::from(norm),
                    residual: f64::from(residual),
                });
            } else {
                scales.push(encode(&values.row(i, dim), &mut rows));
            }
        }
        Self { rows, scales }
    }

    pub(super) fn append(&mut self, slot: usize, vector: &[f32]) {
        self.rows.resize(slot * vector.len(), 0);
        self.scales.resize_with(slot, || Scale {
            step: 1.,
            norm: 0.,
            residual: 0.,
        });
        self.scales.push(encode(vector, &mut self.rows));
    }

    pub(super) fn append_sq8(&mut self, slot: usize, dim: usize, bytes: &[u8]) {
        let ([step, norm, residual], codes) = format::decode_sq8(bytes);
        self.rows.resize(slot * dim, 0);
        self.scales.resize_with(slot, || Scale {
            step: 1.,
            norm: 0.,
            residual: 0.,
        });
        self.rows.extend_from_slice(codes);
        self.scales.push(Scale {
            step: f64::from(step),
            norm: f64::from(norm),
            residual: f64::from(residual),
        });
    }

    pub(super) fn search<'a>(
        &self,
        values: &Values,
        dim: usize,
        id_at: impl Fn(usize) -> Option<&'a str>,
        approx: &[Query],
        exact: &[&[f32]],
        k: usize,
        heaps: &mut [BinaryHeap<Neighbor<'a>>],
    ) {
        for ((q, original), heap) in approx.iter().zip(exact).zip(heaps) {
            for (i, (row, s)) in self.rows.chunks_exact(dim).zip(&self.scales).enumerate() {
                let dot = code_dot(row, &q.codes);
                let estimate = f64::from(dot) * s.step * q.scale.step;
                let error = s.residual * q.scale.norm
                    + (s.norm + s.residual) * q.scale.residual
                    + 2. * dim as f64 * f64::from(f32::EPSILON) * s.norm * q.scale.norm;
                if heap.len() == k && estimate + error < f64::from(heap.peek().unwrap().score) {
                    continue;
                }
                let Some(id) = id_at(i) else {
                    continue;
                };
                let score = if values.is_compact_row(i) {
                    asymmetric_dot(original, row, s.step)
                } else {
                    crate::retrieval::dot(original, &values.row(i, dim))
                };
                let hit = Neighbor { id, score };
                if heap.len() < k {
                    heap.push(hit);
                } else if hit < *heap.peek().unwrap() {
                    *heap.peek_mut().unwrap() = hit;
                }
            }
        }
    }

    /// Level-1 scan over a block that may contain compact SQ8 rows (without FP32 on disk).
    /// Uses fast SIMD `code_dot` pruning followed by zero-query-error asymmetric FP32×SQ8 scoring.
    #[cfg(feature = "engine")]
    pub(super) fn search_compact<'a>(
        &self,
        values: &Values,
        dim: usize,
        id_at: impl Fn(usize) -> Option<&'a str>,
        approx: &[Query],
        exact: &[&[f32]],
        k: usize,
        opts: RecomputeOptions,
        floors: &mut [BinaryHeap<Floor>],
        candidates: &mut [Vec<Candidate<'a>>],
    ) {
        let inv_sqrt_dim = 1.0 / (dim as f64).sqrt();
        let eps_factor = 2.0 * (dim as f64) * f64::from(f32::EPSILON);
        let prune_limit = k.saturating_mul(8).max(256);
        for (((q, original), floor), pool) in approx
            .iter()
            .zip(exact)
            .zip(floors.iter_mut())
            .zip(candidates.iter_mut())
        {
            let mut cutoff = safe_cutoff(floor, k);
            for (i, (row, s)) in self.rows.chunks_exact(dim).zip(&self.scales).enumerate() {
                let dot = code_dot(row, &q.codes);
                let est_sym = f64::from(dot) * s.step * q.scale.step;
                let err_sym = s.residual * q.scale.norm
                    + (s.norm + s.residual) * q.scale.residual
                    + eps_factor * s.norm * q.scale.norm;
                if est_sym + err_sym < cutoff {
                    continue;
                }
                let Some(id) = id_at(i) else {
                    continue;
                };
                let (score, band, is_exact) = if values.is_compact_row(i) {
                    let score = asymmetric_dot(original, row, s.step);
                    let worst = s.residual * q.scale.norm + eps_factor * s.norm * q.scale.norm;
                    let band = if opts.sigma_multiplier.is_finite() {
                        let sigma = s.residual * q.scale.norm * inv_sqrt_dim;
                        (opts.sigma_multiplier * sigma + eps_factor * s.norm * q.scale.norm)
                            .min(worst)
                    } else {
                        worst
                    };
                    (score, band, false)
                } else {
                    (
                        crate::retrieval::dot(original, &values.row(i, dim)),
                        0.0,
                        true,
                    )
                };
                if f64::from(score) + band < cutoff {
                    continue;
                }
                pool.push(Candidate {
                    id,
                    score,
                    band,
                    exact: is_exact,
                });
                push_floor(floor, k, f64::from(score) - band);
                cutoff = safe_cutoff(floor, k);
                if pool.len() > prune_limit && floor.len() == k {
                    pool.retain(|c| f64::from(c.score) + c.band >= cutoff);
                }
            }
        }
    }
}

/// Identify deduplicated compact-SQ8 document IDs across all query variants whose
/// top-anchor ordering or top-K membership is uncertain within `band`, prioritized
/// by top-anchor near-ties first and cutoff closeness second.
#[cfg(feature = "engine")]
pub(super) fn select_uncertain_ids<'a>(
    candidates: &[Vec<Candidate<'a>>],
    k: usize,
    opts: RecomputeOptions,
) -> Vec<&'a str> {
    if opts.max_recompute == 0 || k == 0 {
        return Vec::new();
    }
    // Priority: (tier, gap_abs). Smaller is higher priority.
    // tier 0 = top-anchor adjacent near-tie, tier 1 = rank-k cutoff straddler.
    let mut priority: HashMap<&'a str, (u8, f64)> = HashMap::new();
    let mut record = |id: &'a str, tier: u8, gap: f64| {
        priority
            .entry(id)
            .and_modify(|cur| {
                if (tier, gap).partial_cmp(cur) == Some(Ordering::Less) {
                    *cur = (tier, gap);
                }
            })
            .or_insert((tier, gap));
    };
    for pool in candidates {
        if pool.is_empty() {
            continue;
        }
        let anchor_pairs = opts
            .anchor_rank_limit
            .min(k)
            .min(pool.len().saturating_sub(1));
        for idx in 0..anchor_pairs {
            let a = &pool[idx];
            let b = &pool[idx + 1];
            if f64::from(a.score) - a.band <= f64::from(b.score) + b.band {
                let gap = (f64::from(a.score) - f64::from(b.score)).max(0.0);
                if !a.exact {
                    record(a.id, 0, gap);
                }
                if !b.exact {
                    record(b.id, 0, gap);
                }
            }
        }
        if pool.len() > k {
            let tau = f64::from(pool[k - 1].score);
            let max_outside_upper = pool[k..]
                .iter()
                .map(|c| f64::from(c.score) + c.band)
                .fold(f64::NEG_INFINITY, f64::max);
            let min_inside_lower = pool[..k]
                .iter()
                .map(|c| f64::from(c.score) - c.band)
                .fold(f64::INFINITY, f64::min);
            for c in &pool[..k] {
                if !c.exact && f64::from(c.score) - c.band <= max_outside_upper {
                    record(c.id, 1, (f64::from(c.score) - tau).abs());
                }
            }
            for c in &pool[k..] {
                if !c.exact && f64::from(c.score) + c.band >= min_inside_lower {
                    record(c.id, 1, (f64::from(c.score) - tau).abs());
                }
            }
        }
    }
    let mut ranked: Vec<_> = priority.into_iter().collect();
    ranked.sort_unstable_by(|(id_a, (ta, ga)), (id_b, (tb, gb))| {
        ta.cmp(tb)
            .then_with(|| ga.total_cmp(gb))
            .then_with(|| id_a.cmp(id_b))
    });
    ranked
        .into_iter()
        .take(opts.max_recompute)
        .map(|(id, _)| id)
        .collect()
}

#[cfg(feature = "engine")]
pub(super) fn apply_recomputed(
    candidates: &mut [Vec<Candidate<'_>>],
    queries: &[&[f32]],
    exact_vectors: &HashMap<String, Arc<Vec<f32>>>,
) {
    if exact_vectors.is_empty() {
        return;
    }
    for (pool, query) in candidates.iter_mut().zip(queries) {
        let mut changed = false;
        for c in pool.iter_mut() {
            if let Some(vec) = exact_vectors.get(c.id) {
                c.score = crate::retrieval::dot(query, vec);
                c.band = 0.0;
                c.exact = true;
                changed = true;
            }
        }
        if changed {
            pool.sort_unstable_by(Candidate::cmp_rank);
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::{Memory, Mutation, Options, Store, VectorStorage};
    #[test]
    #[ignore = "uses an existing benchmark_checkpoint_open fixture in a fresh process"]
    fn benchmark_wal_vector_search() {
        use super::super::Values;
        use std::{env, sync::Arc, time::Instant};

        let dir = env::var_os("MEMORYH_CHECKPOINT_BENCH_DIR").unwrap();
        let mode = env::var("MEMORYH_BENCH_VECTOR_MODE").unwrap();
        let store = Store::open(
            dir,
            Options {
                segment_bytes: 16 * 1024 * 1024,
                ..Default::default()
            },
        )
        .unwrap();
        let index = &store.index.retrieval;
        let dim = index.dimension.unwrap();
        let mut vectors = index.vectors.clone();
        let prepare = Instant::now();
        let mut bytes = 0usize;
        vectors.verify().unwrap();
        if mode == "dense" {
            // Baseline of resident, normalized FP32 rows using the existing dense kernel.
            for (&k, block) in &index.vectors.blocks {
                let mut block = (**block).clone();
                let dense = block.values.full().into_owned();
                bytes += dense.len() * size_of::<f32>();
                block.values = Values::Active(dense);
                vectors.blocks.insert(k, Arc::new(block));
            }
        } else {
            assert_eq!(mode, "sq8");
            for block in vectors.blocks.values() {
                let Values::Wal(w) = &block.values else {
                    panic!("expected WAL-backed fixture")
                };
                let codes = block.quantized.get_or_init(|| {
                    Arc::new(super::Codes::new(&block.values, w.dim, w.rows.len()))
                });
                bytes += codes.rows.len() + codes.scales.len() * size_of::<super::Scale>();
            }
        }
        let build = prepare.elapsed();
        let q: Vec<_> = (0..dim).map(|n| ((n + 5) as f32).sin()).collect();
        let q = crate::retrieval::normalize(q.into_iter()).unwrap();
        for trial in 0..4 {
            let start = Instant::now();
            let results = vectors.scores_batch(&[&q], 16, mode == "sq8", |g| index.vector_name(g));
            let ms = start.elapsed().as_secs_f64() * 1000.;
            let ids: Vec<_> = results[0].iter().map(|r| r.id.as_str()).collect();
            eprintln!("mode={mode} trial={trial} search_ms={ms:.3} hits={ids:?}");
        }
        #[cfg(target_os = "macos")]
        {
            let mut usage = std::mem::MaybeUninit::<libc::rusage_info_v2>::uninit();
            // libproc returns the private footprint for this isolated measurement.
            unsafe {
                assert_eq!(
                    libc::proc_pid_rusage(
                        libc::getpid(),
                        libc::RUSAGE_INFO_V2,
                        usage.as_mut_ptr().cast()
                    ),
                    0
                );
                eprintln!("footprint_bytes={}", usage.assume_init().ri_phys_footprint);
            }
        }
        eprintln!("mode={mode} dim={dim} hot_vector_bytes={bytes} prepare={build:?}");
        std::hint::black_box(vectors);
    }

    #[test]
    fn wal_codes_refine_to_the_same_ids_and_scores_before_and_after_sealing() {
        let dir = tempfile::tempdir().unwrap();
        let opt = Options {
            segment_bytes: 100_000,
            ..Default::default()
        };
        let mut state = 1987u32;
        let dim = 129; // also exercise the scalar tail of the ARM kernel
        let mut vectors: Vec<_> = (0..420)
            .map(|_| {
                (0..dim)
                    .map(|_| {
                        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                        (state as i32) as f32 / i32::MAX as f32
                    })
                    .collect::<Vec<_>>()
            })
            .collect();
        vectors[19] = vectors[3].clone();
        let ids: Vec<_> = (0..vectors.len()).map(|i| format!("v{i:04}")).collect();
        let mut store = Store::open(dir.path(), opt.clone()).unwrap();
        for first in (0..vectors.len()).step_by(64) {
            let last = (first + 64).min(vectors.len());
            let ops = ids[first..last]
                .iter()
                .map(|id| {
                    Mutation::Put(Memory {
                        meta: None,
                        id: id.clone(),
                        key: id.clone(),
                        body: "test".into(),
                        source: String::new(),
                    })
                })
                .collect::<Vec<_>>();
            let refs = vectors[first..last]
                .iter()
                .map(|v| Some(v.as_slice()))
                .collect::<Vec<_>>();
            store.apply_with_embeddings(&ops, &refs).unwrap();
        }
        store
            .apply(&[Mutation::Retract {
                key: ids[0].clone(),
                expected_id: ids[0].clone(),
            }])
            .unwrap();
        let check = |store: &Store| {
            let index = &store.index.retrieval;
            let queries: Vec<_> = vectors[1..7].iter().map(Vec::as_slice).collect();
            let results = index
                .vectors
                .scores_batch(&queries, 16, true, |g| index.vector_name(g));
            for (q, hits) in queries.iter().zip(results) {
                let mut exact: Vec<_> = vectors
                    .iter()
                    .enumerate()
                    .skip(1)
                    .map(|(i, v)| {
                        let v = crate::retrieval::normalize(v.iter().copied()).unwrap();
                        (&ids[i], crate::retrieval::dot(q, &v))
                    })
                    .collect();
                exact.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(b.0)));
                assert_eq!(hits.len(), 16);
                for (hit, (id, score)) in hits.iter().zip(exact) {
                    assert_eq!((&hit.id, hit.score), (id, f64::from(score)));
                }
            }
            assert!(
                index
                    .vectors
                    .blocks
                    .values()
                    .all(|block| block.quantized.get().is_some())
            );
        };
        check(&store);
        drop(store);
        check(&Store::open(dir.path(), opt).unwrap());
    }

    #[test]
    #[cfg(feature = "engine")]
    fn compact_sq8_with_exact_recompute_matches_fp32_and_shrinks_disk() {
        let fp32_dir = tempfile::tempdir().unwrap();
        let compact_dir = tempfile::tempdir().unwrap();
        let dim = 1024;
        let mut state = 20261210u32;
        let mut raw_vectors: Vec<Vec<f32>> = (0..320)
            .map(|_| {
                (0..dim)
                    .map(|_| {
                        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                        (state as i32) as f32 / i32::MAX as f32
                    })
                    .collect()
            })
            .collect();
        // Inject near-ties to exercise selective recomputation.
        let base = raw_vectors[7].clone();
        for (idx, eps) in [(42, 0.0004f32), (99, 0.0008), (150, -0.0003)] {
            raw_vectors[idx] = base
                .iter()
                .enumerate()
                .map(|(j, &v)| if j == 0 { v + eps } else { v })
                .collect();
        }
        let ids: Vec<_> = (0..raw_vectors.len()).map(|i| format!("d{i:04}")).collect();
        let normalized: std::collections::HashMap<String, std::sync::Arc<Vec<f32>>> = ids
            .iter()
            .zip(&raw_vectors)
            .map(|(id, v)| {
                (
                    id.clone(),
                    std::sync::Arc::new(crate::retrieval::normalize(v.iter().copied()).unwrap()),
                )
            })
            .collect();

        let fp32_opt = Options {
            segment_bytes: 200_000,
            vector_storage: VectorStorage::Fp32,
            ..Default::default()
        };
        let compact_opt = Options {
            segment_bytes: 200_000,
            vector_storage: VectorStorage::CompactSq8,
            ..Default::default()
        };
        let mut fp32_store = Store::open(fp32_dir.path(), fp32_opt.clone()).unwrap();
        let mut compact_store = Store::open(compact_dir.path(), compact_opt.clone()).unwrap();
        for first in (0..ids.len()).step_by(64) {
            let last = (first + 64).min(ids.len());
            let ops: Vec<_> = ids[first..last]
                .iter()
                .map(|id| {
                    Mutation::Put(Memory {
                        meta: None,
                        id: id.clone(),
                        key: id.clone(),
                        body: format!("memory body text for {id}"),
                        source: "2026-06-01".into(),
                    })
                })
                .collect();
            let refs: Vec<_> = raw_vectors[first..last]
                .iter()
                .map(|v| Some(v.as_slice()))
                .collect();
            fp32_store.apply_with_embeddings(&ops, &refs).unwrap();
            compact_store.apply_with_embeddings(&ops, &refs).unwrap();
        }

        let dir_bytes = |dir: &std::path::Path| -> u64 {
            std::fs::read_dir(dir)
                .unwrap()
                .filter_map(|e| e.ok())
                .filter(|e| {
                    e.path()
                        .extension()
                        .and_then(|s| s.to_str())
                        .is_some_and(|ext| ext == "mhl" || ext == "mhi")
                })
                .map(|e| e.metadata().unwrap().len())
                .sum()
        };
        let fp32_bytes = dir_bytes(fp32_dir.path());
        let compact_bytes = dir_bytes(compact_dir.path());
        assert!(
            compact_bytes * 3 < fp32_bytes,
            "expected >66% storage reduction, got compact={compact_bytes} vs fp32={fp32_bytes}"
        );

        // Verify both before and after reopen (exercising MHIDX004 checkpoint load).
        drop(compact_store);
        let compact_store = Store::open(compact_dir.path(), compact_opt).unwrap();

        let queries: Vec<_> = [7usize, 12, 55, 200]
            .into_iter()
            .map(|i| normalized[&ids[i]].as_slice())
            .collect();
        let fp32_hits = fp32_store.index.retrieval.vectors.scores_batch(
            &queries,
            16,
            true,
            |g| fp32_store.index.retrieval.vector_name(g),
        );
        let exact_opts = super::super::RecomputeOptions {
            max_recompute: usize::MAX,
            sigma_multiplier: f64::INFINITY,
            anchor_rank_limit: 16,
            cache_capacity: 512,
        };
        let (compact_hits, stats) = compact_store
            .index
            .retrieval
            .vectors
            .scores_batch_with_recompute(
                &queries,
                16,
                true,
                exact_opts,
                |g| compact_store.index.retrieval.vector_name(g),
                |need| {
                    Ok(need
                        .iter()
                        .map(|id| ((*id).to_owned(), normalized[*id].clone()))
                        .collect())
                },
            )
            .unwrap();
        assert!(stats.recomputed > 0);
        for (expected, actual) in fp32_hits.iter().zip(&compact_hits) {
            let exp_ids: Vec<_> = expected.iter().map(|h| h.id.as_str()).collect();
            let act_ids: Vec<_> = actual.iter().map(|h| h.id.as_str()).collect();
            assert_eq!(act_ids, exp_ids);
        }

        // Also verify in-place cold segment compaction of the FP32 store shrinks it to match.
        let compacted = fp32_store.compact_vectors().unwrap();
        assert_eq!(compacted.compacted_vectors, ids.len());
        assert!(compacted.bytes_after * 3 < compacted.bytes_before);
        drop(fp32_store);
        let reopened = Store::open(fp32_dir.path(), fp32_opt).unwrap();
        let (post_compact_hits, _) = reopened
            .index
            .retrieval
            .vectors
            .scores_batch_with_recompute(
                &queries,
                16,
                true,
                exact_opts,
                |g| reopened.index.retrieval.vector_name(g),
                |need| {
                    Ok(need
                        .iter()
                        .map(|id| ((*id).to_owned(), normalized[*id].clone()))
                        .collect())
                },
            )
            .unwrap();
        for (expected, actual) in fp32_hits.iter().zip(&post_compact_hits) {
            let exp_ids: Vec<_> = expected.iter().map(|h| h.id.as_str()).collect();
            let act_ids: Vec<_> = actual.iter().map(|h| h.id.as_str()).collect();
            assert_eq!(act_ids, exp_ids);
        }
    }

    #[test]
    #[cfg(feature = "engine")]
    fn compact_sealed_vectors_keeps_recent_hot_fp32_and_preserves_mvcc_history() {
        let dir = tempfile::tempdir().unwrap();
        let dim = 256;
        let opt = Options {
            segment_bytes: 40_000,
            vector_storage: VectorStorage::Fp32,
            ..Default::default()
        };
        let mut store = Store::open(dir.path(), opt.clone()).unwrap();
        let mut state = 777u32;
        let mut next_vec = || -> Vec<f32> {
            (0..dim)
                .map(|_| {
                    state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                    (state as i32) as f32 / i32::MAX as f32
                })
                .collect()
        };
        let mut all_vecs = std::collections::HashMap::new();
        for i in 0..180 {
            let id = format!("m{i:03}");
            let v = next_vec();
            all_vecs.insert(
                id.clone(),
                std::sync::Arc::new(crate::retrieval::normalize(v.iter().copied()).unwrap()),
            );
            store
                .apply_with_embeddings(
                    &[Mutation::Put(Memory {
                        meta: None,
                        id: id.clone(),
                        key: id,
                        body: format!("body {i}"),
                        source: "2026-06-01".into(),
                    })],
                    &[Some(v.as_slice())],
                )
                .unwrap();
        }
        // Perform an MVCC Replace and Retract before compacting cold segments.
        let replacement_v = next_vec();
        all_vecs.insert(
            "m005-v2".into(),
            std::sync::Arc::new(crate::retrieval::normalize(replacement_v.iter().copied()).unwrap()),
        );
        store
            .apply_with_embeddings(
                &[
                    Mutation::Replace {
                        expected_id: "m005".into(),
                        memory: Memory {
                            meta: None,
                            id: "m005-v2".into(),
                            key: "m005".into(),
                            body: "updated body 5".into(),
                            source: "2026-06-02".into(),
                        },
                    },
                    Mutation::Retract {
                        key: "m006".into(),
                        expected_id: "m006".into(),
                    },
                ],
                &[Some(replacement_v.as_slice()), None],
            )
            .unwrap();

        let query = all_vecs["m005-v2"].clone();
        let baseline = store.index.retrieval.vectors.scores_batch(
            &[query.as_slice()],
            12,
            true,
            |g| store.index.retrieval.vector_name(g),
        );

        // Keep the newest sealed segment in FP32 and compact all older sealed segments.
        let stats = store.compact_sealed_vectors(1).unwrap();
        assert!(stats.compacted_segments >= 2);
        assert!(stats.compacted_vectors > 0);
        assert!(stats.bytes_after * 2 < stats.bytes_before);

        // Compacting again with the same retention is a no-op.
        let second = store.compact_sealed_vectors(1).unwrap();
        assert_eq!(second.compacted_segments, 0);

        // MVCC audit & live visibility remain intact before and after reopen.
        let verify = |s: &mut Store| {
            assert_eq!(s.get("m005").unwrap().unwrap().memory.id, "m005-v2");
            assert_eq!(s.get_by_id("m005").unwrap().unwrap().memory.body, "body 5");
            assert!(s.get("m006").unwrap().is_none());
            assert_eq!(s.history("m005").unwrap().len(), 2);
            let exact_opts = super::super::RecomputeOptions {
                max_recompute: usize::MAX,
                sigma_multiplier: f64::INFINITY,
                anchor_rank_limit: 12,
                cache_capacity: 64,
            };
            let (hits, _) = s
                .index
                .retrieval
                .vectors
                .scores_batch_with_recompute(
                    &[query.as_slice()],
                    12,
                    true,
                    exact_opts,
                    |g| s.index.retrieval.vector_name(g),
                    |need| {
                        Ok(need
                            .iter()
                            .map(|id| ((*id).to_owned(), all_vecs[*id].clone()))
                            .collect())
                    },
                )
                .unwrap();
            let got: Vec<_> = hits[0].iter().map(|h| h.id.as_str()).collect();
            let exp: Vec<_> = baseline[0].iter().map(|h| h.id.as_str()).collect();
            assert_eq!(got, exp);
        };
        verify(&mut store);
        drop(store);
        let mut reopened = Store::open(dir.path(), opt).unwrap();
        verify(&mut reopened);

        // Corrupting a compact SQ8 WAL byte must trigger checksum verification failure.
        let path = dir.path().join("0000000000000001.mhl");
        let mut file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(&path)
            .unwrap();
        use std::io::{Read, Seek, SeekFrom, Write};
        let len = file.metadata().unwrap().len();
        file.seek(SeekFrom::Start(len - 8)).unwrap();
        let mut byte = [0u8; 1];
        file.read_exact(&mut byte).unwrap();
        file.seek(SeekFrom::Start(len - 8)).unwrap();
        file.write_all(&[byte[0] ^ 0x55]).unwrap();
        drop(file);
        assert!(matches!(
            reopened.index.retrieval.vectors.verify(),
            Err(crate::Error::Corrupt(_))
        ));
    }

    #[test]
    fn compact_sq8_preserves_metadata_filters_and_works_with_cold_archiving() {
        use crate::{MemoryFilter, MemoryMeta, Query, SearchMethod, SearchOptions};
        let dir = tempfile::tempdir().unwrap();
        let dim = 64;
        let opts = Options {
            segment_bytes: 2048,
            vector_storage: VectorStorage::Fp32,
            ..Default::default()
        };
        let mut store = Store::open(dir.path(), opts.clone()).unwrap();
        for i in 0..48usize {
            let mut vec = vec![0.0f32; dim];
            vec[i % dim] = 1.0;
            vec[(i + 1) % dim] = 0.25;
            let ns = if i % 2 == 0 { "alpha" } else { "beta" };
            let memory = Memory {
                id: format!("m{i:02}"),
                key: format!("k{i:02}"),
                body: format!("topic alpha beta item {i}"),
                source: "2026-06-01".into(),
                meta: None,
            }
            .with_metadata(MemoryMeta {
                namespace: Some(ns.into()),
                tags: vec![if i % 3 == 0 { "pinned" } else { "normal" }.into()],
                session_id: Some(format!("s{}", i / 8)),
                turn_index: Some((i % 8) as u64 + 1),
                ..Default::default()
            });
            store
                .apply_with_embeddings(&[Mutation::Put(memory)], &[Some(vec.as_slice())])
                .unwrap();
        }
        // Replace key k00 in a later segment so segment 1 has a retired record,
        // then compact all vectors to SQ8 (verifying 0x80 meta bit survives compaction).
        let mut replacement = vec![0.0f32; dim];
        replacement[0] = 1.0;
        store
            .apply_with_embeddings(
                &[Mutation::Replace {
                    expected_id: "m00".into(),
                    memory: Memory {
                        id: "m00-v2".into(),
                        key: "k00".into(),
                        body: "topic updated alpha item 0".into(),
                        source: "2026-06-02".into(),
                        meta: None,
                    }
                    .with_metadata(MemoryMeta {
                        namespace: Some("alpha".into()),
                        tags: vec!["pinned".into()],
                        session_id: Some("s0".into()),
                        turn_index: Some(1),
                        ..Default::default()
                    }),
                }],
                &[Some(replacement.as_slice())],
            )
            .unwrap();

        let stats = store.compact_vectors().unwrap();
        assert!(stats.compacted_segments >= 1);
        assert_eq!(stats.compacted_vectors, 49);
        assert!(stats.bytes_after < stats.bytes_before);

        // Also append a fresh CompactSq8 write directly into the active tail (live InlineSq8).
        drop(store);
        let compact_opts = Options {
            segment_bytes: 2048,
            vector_storage: VectorStorage::CompactSq8,
            ..Default::default()
        };
        let mut reopened = Store::open(dir.path(), compact_opts.clone()).unwrap();
        let mut live_vec = vec![0.0f32; dim];
        live_vec[2] = 1.0;
        reopened
            .apply_with_embeddings(
                &[Mutation::Put(
                    Memory {
                        id: "live-compact".into(),
                        key: "k-live".into(),
                        body: "live compact tail record".into(),
                        source: "2026-06-03".into(),
                        meta: None,
                    }
                    .with_metadata(MemoryMeta {
                        namespace: Some("alpha".into()),
                        tags: vec!["pinned".into()],
                        ..Default::default()
                    }),
                )],
                &[Some(live_vec.as_slice())],
            )
            .unwrap();

        let check = |s: &mut Store| {
            let filter = MemoryFilter {
                namespace: Some("alpha".into()),
                tags: vec!["pinned".into()],
            };
            let mut q = vec![0.0f32; dim];
            q[0] = 1.0;
            let hits = s
                .retrieve_filtered(
                    &[Query {
                        text: "updated alpha",
                        embedding: Some(&q),
                    }],
                    &SearchOptions {
                        top_k: 5,
                        ..Default::default()
                    },
                    SearchMethod::Flat,
                    &filter,
                )
                .unwrap();
            assert!(!hits.is_empty());
            assert_eq!(hits[0].memory.id, "m00-v2");
            assert!(hits.iter().all(|r| {
                let meta = r.memory.meta.as_deref().unwrap();
                meta.namespace.as_deref() == Some("alpha")
                    && meta.tags.iter().any(|t| t == "pinned")
            }));
            // Verify live InlineSq8 record is also searchable with filter.
            let live_hits = s
                .retrieve_filtered(
                    &[Query {
                        text: "live compact",
                        embedding: Some(&live_vec),
                    }],
                    &SearchOptions {
                        top_k: 3,
                        ..Default::default()
                    },
                    SearchMethod::Flat,
                    &filter,
                )
                .unwrap();
            assert_eq!(live_hits[0].memory.id, "live-compact");
            assert_eq!(s.get("k00").unwrap().unwrap().memory.id, "m00-v2");
            assert_eq!(s.history("k00").unwrap().len(), 2);
        };
        check(&mut reopened);
        drop(reopened);
        let mut reopened_again = Store::open(dir.path(), compact_opts).unwrap();
        check(&mut reopened_again);
    }
}
