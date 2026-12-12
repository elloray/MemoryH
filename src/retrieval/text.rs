use std::collections::{BTreeMap, HashSet, VecDeque};
use std::sync::LazyLock;

use jieba_rs::Jieba;
use unicode_normalization::UnicodeNormalization;

use super::context;

pub(crate) static SEGMENTER: LazyLock<Jieba> = LazyLock::new(Jieba::new);

pub(crate) struct PreparedText {
    pub(super) terms: Vec<(String, u32)>,
    pub(crate) anchors: Vec<String>,
    pub(super) len: usize,
}
impl PreparedText {
    pub(crate) fn batch(mutations: &[crate::Mutation]) -> Vec<Option<Self>> {
        let prepare = |mutation: &crate::Mutation| match mutation {
            crate::Mutation::Put(m) | crate::Mutation::Replace { memory: m, .. } => {
                Some(Self::new(&m.index_key(), &m.body, m.meta.as_deref()))
            }
            crate::Mutation::Retract { .. } => None,
        };
        #[cfg(feature = "engine")]
        if mutations.len() > 1 {
            use rayon::prelude::*;
            return mutations.par_iter().map(prepare).collect();
        }
        mutations.iter().map(prepare).collect()
    }

    fn session_anchors(key: &str, body: &str, meta: Option<&crate::MemoryMeta>) -> Vec<String> {
        if context::turn(key).is_none() {
            return Vec::new();
        }
        let extracted = context::entities(body);
        let Some(meta) = meta.filter(|m| !m.entities.is_empty()) else {
            return extracted;
        };
        // Preserve the host's prepend order without cloning every name or
        // repeatedly shifting a potentially large dictionary at the front.
        let mut seen: HashSet<_> = extracted.iter().map(String::as_str).collect();
        let mut extra = VecDeque::with_capacity(context::LIMIT);
        for name in &meta.entities {
            if !name.trim().is_empty() && seen.insert(name.as_str()) {
                if extra.len() == context::LIMIT {
                    extra.pop_back();
                }
                extra.push_front(name);
            }
        }
        extra
            .into_iter()
            .cloned()
            .chain(extracted)
            .take(context::LIMIT)
            .collect()
    }

    pub(crate) fn new(key: &str, body: &str, meta: Option<&crate::MemoryMeta>) -> Self {
        let normalized = normalized_text(body);
        let mut terms = BTreeMap::new();
        let mut len = 0;
        for term in tokenize(&normalized) {
            *terms.entry(term).or_insert(0u32) += 1;
            len += 1;
        }
        Self {
            terms: terms
                .into_iter()
                .map(|(term, count)| (term.to_owned(), count))
                .collect(),
            anchors: Self::session_anchors(key, body, meta),
            len,
        }
    }
}

pub(crate) fn normalized_text(text: &str) -> std::borrow::Cow<'_, str> {
    if text.is_ascii() && !text.bytes().any(|b| b.is_ascii_uppercase()) {
        return text.into();
    }
    text.nfkc()
        .map(|c| c.to_ascii_lowercase())
        .collect::<String>()
        .into()
}

/// Borrow words from the one normalized buffer; ASCII serial numbers stay intact.
pub(crate) fn tokenize(normalized: &str) -> Vec<&str> {
    let mut terms = Vec::new();
    for word in normalized
        .split(|c: char| !c.is_alphanumeric())
        .filter(|word| !word.is_empty())
    {
        let mut start = 0;
        let mut ascii = word.as_bytes()[0].is_ascii();
        for (i, c) in word.char_indices() {
            if ascii != c.is_ascii() {
                let run = &word[start..i];
                if ascii {
                    terms.push(run);
                } else {
                    terms.extend(SEGMENTER.cut(run, true));
                }
                start = i;
                ascii = c.is_ascii();
            }
        }
        let run = &word[start..];
        if ascii {
            terms.push(run);
        } else {
            terms.extend(SEGMENTER.cut(run, true));
        }
    }
    terms
}

/// Produce the whole question and, when present, distinct substantive clauses.
pub fn query_variants(question: &str) -> Vec<&str> {
    let mut clauses = Vec::new();
    let mut start = 0;
    for (index, c) in question.char_indices() {
        if index < start {
            continue;
        }
        let delimiter = if "？?；;。！!".contains(c) {
            c.len_utf8()
        } else {
            ["另外", "以及", "并且", "还有"]
                .into_iter()
                .find(|word| question[index..].starts_with(word))
                .map_or(0, str::len)
        };
        if delimiter > 0 {
            clauses.push(&question[start..index]);
            start = index + delimiter;
        }
    }
    clauses.push(&question[start..]);
    clauses = clauses
        .into_iter()
        .map(|text| text.trim_matches([' ', '，', ',', '、']))
        .filter(|text| text.chars().take(4).count() == 4)
        .collect();
    let mut variants = vec![question];
    if clauses.len() > 1 {
        let mut seen = HashSet::new();
        variants.extend(clauses.into_iter().filter(|clause| seen.insert(*clause)));
    }
    variants
}

pub(crate) fn normalize(values: impl Iterator<Item = f32>) -> Option<Vec<f32>> {
    let vector: Vec<_> = values.collect();
    let norm = vector
        .iter()
        .map(|&v| f64::from(v).powi(2))
        .sum::<f64>()
        .sqrt();
    (norm > 0.0 && norm.is_finite()).then(|| {
        vector
            .into_iter()
            .map(|v| (f64::from(v) / norm) as f32)
            .collect()
    })
}

pub(crate) fn dot(left: &[f32], right: &[f32]) -> f32 {
    assert_eq!(left.len(), right.len());
    #[cfg(all(not(target_os = "macos"), target_arch = "x86_64"))]
    if std::is_x86_feature_detected!("avx2") {
        // The feature check above precedes every call into the AVX2 kernel.
        return unsafe { dot_avx2(left, right) };
    }
    #[cfg(all(not(target_os = "macos"), target_arch = "aarch64"))]
    if std::arch::is_aarch64_feature_detected!("neon") {
        return unsafe { dot_neon(left, right) };
    }
    let mut sums = [0.; 8];
    let mut a = left.chunks_exact(8);
    let mut b = right.chunks_exact(8);
    for (a, b) in a.by_ref().zip(b.by_ref()) {
        for i in 0..8 {
            sums[i] += a[i] * b[i];
        }
    }
    sums.iter().sum::<f32>()
        + a.remainder()
            .iter()
            .zip(b.remainder())
            .map(|(a, b)| a * b)
            .sum::<f32>()
}

#[cfg(all(not(target_os = "macos"), target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn dot_avx2(left: &[f32], right: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let mut sums = [_mm256_setzero_ps(); 4];
    let mut a = left.chunks_exact(32);
    let mut b = right.chunks_exact(32);
    for (x, y) in a.by_ref().zip(b.by_ref()) {
        for (i, sum) in sums.iter_mut().enumerate() {
            // Each input chunk contains four complete unaligned eight-float lanes.
            let (u, v) = unsafe {
                (
                    _mm256_loadu_ps(x.as_ptr().add(i * 8)),
                    _mm256_loadu_ps(y.as_ptr().add(i * 8)),
                )
            };
            *sum = _mm256_add_ps(*sum, _mm256_mul_ps(u, v));
        }
    }
    let mut lanes = [0.; 8];
    unsafe {
        _mm256_storeu_ps(
            lanes.as_mut_ptr(),
            _mm256_add_ps(
                _mm256_add_ps(sums[0], sums[1]),
                _mm256_add_ps(sums[2], sums[3]),
            ),
        )
    };
    lanes.iter().sum::<f32>()
        + a.remainder()
            .iter()
            .zip(b.remainder())
            .map(|(x, y)| x * y)
            .sum::<f32>()
}
#[cfg(all(not(target_os = "macos"), target_arch = "aarch64"))]
#[target_feature(enable = "neon")]
unsafe fn dot_neon(left: &[f32], right: &[f32]) -> f32 {
    use std::arch::aarch64::*;
    let mut sums = [vdupq_n_f32(0.); 4];
    let mut a = left.chunks_exact(16);
    let mut b = right.chunks_exact(16);
    for (x, y) in a.by_ref().zip(b.by_ref()) {
        for (i, sum) in sums.iter_mut().enumerate() {
            let (u, v) = unsafe {
                (
                    vld1q_f32(x.as_ptr().add(i * 4)),
                    vld1q_f32(y.as_ptr().add(i * 4)),
                )
            };
            *sum = vaddq_f32(*sum, vmulq_f32(u, v));
        }
    }
    vaddvq_f32(vaddq_f32(
        vaddq_f32(sums[0], sums[1]),
        vaddq_f32(sums[2], sums[3]),
    )) + a
        .remainder()
        .iter()
        .zip(b.remainder())
        .map(|(x, y)| x * y)
        .sum::<f32>()
}
