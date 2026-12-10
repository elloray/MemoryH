//! Only SQ8 codes stay resident. Upper bounds include the quantization residual
//! of both operands, so any row that could tie the exact top K is rescored.
use super::{Neighbor, Values};
use std::collections::BinaryHeap;

#[derive(Clone)]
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
fn code_dot(a: &[i8], b: &[i8]) -> i32 {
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

#[derive(Clone)]
pub(super) struct Codes {
    rows: Vec<i8>,
    scales: Vec<Scale>,
}
impl Codes {
    pub(super) fn new(values: &Values, dim: usize, count: usize) -> Self {
        let mut rows = Vec::with_capacity(dim * count);
        let scales = (0..count)
            .map(|i| encode(&values.row(i, dim), &mut rows))
            .collect();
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
                let score = crate::retrieval::dot(original, &values.row(i, dim));
                let hit = Neighbor { id, score };
                if heap.len() < k {
                    heap.push(hit);
                } else if hit < *heap.peek().unwrap() {
                    *heap.peek_mut().unwrap() = hit;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::{Memory, Mutation, Options, Store};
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
}
