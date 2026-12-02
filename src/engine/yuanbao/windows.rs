//! Query-independent BPE IDs and byte offsets into the original, unnormalized passage.
use crate::retrieval::{normalized_text, tokenize};
use std::collections::HashMap;
use std::ops::Range;
use tokenizers::Encoding;

const DOCUMENT_LIMIT: usize = 8192;
pub(super) const OMISSION: &str = "…";
pub(super) const MARKER: &str = ">: ";
type TermSpans = HashMap<String, Vec<(u16, u16)>>;

pub(super) struct Document {
    pub ids: Box<[u32]>,
    offsets: Box<[(usize, usize)]>,
    head: usize,
    terms: std::sync::OnceLock<TermSpans>,
    capped: bool,
}

#[derive(Clone, Copy, Default, PartialEq, Eq, Hash)]
pub(super) struct Window {
    pub head: usize,
    pub start: usize,
    pub end: usize,
}

pub(super) struct Excerpt {
    head_end: usize,
    span: Range<usize>,
    gap: bool,
}

impl Excerpt {
    pub fn reaches_end(&self, body: &str) -> bool {
        self.span.end == body.len()
    }

    pub fn text(&self, body: &str) -> String {
        // The offsets include the separately encoded ">:" document marker and space.
        let head = &body[..self.head_end];
        let span = &body[self.span.clone()];
        if self.gap {
            format!("{head}{OMISSION}{span}")
        } else {
            span.into()
        }
    }
}

impl Document {
    pub fn new(encoding: Encoding) -> Self {
        let offsets = encoding.get_offsets();
        let mut n = encoding.len().min(DOCUMENT_LIMIT);
        while n > 0 && n < offsets.len() && offsets[n - 1].1 > offsets[n].0 {
            n -= 1;
        }
        Self {
            ids: encoding.get_ids()[..n].into(),
            offsets: encoding.get_offsets()[..n].into(),
            head: n.min(48),
            terms: Default::default(),
            capped: encoding.len() > n,
        }
    }

    // Offsets come from the original UTF-8 body. Normalize individual lexical terms
    // after locating them, since normalizing the whole string can change byte offsets.
    fn term_spans(&self, body: &str) -> TermSpans {
        let mut spans = TermSpans::new();
        let end = self
            .offsets
            .last()
            .map_or(0, |p| p.1.saturating_sub(MARKER.len()));
        for word in tokenize(&body[..end]) {
            let byte = word.as_ptr() as usize - body.as_ptr() as usize + MARKER.len();
            let first = self.offsets.partition_point(|&(_, stop)| stop <= byte);
            let last = self
                .offsets
                .partition_point(|&(start, _)| start < byte + word.len());
            if first < last {
                spans
                    .entry(normalized_text(word).into_owned())
                    .or_default()
                    .push((first as u16, last as u16));
            }
        }
        spans
    }

    // Byte-level BPE can give several IDs the same character offset. Keep complete
    // characters on either side of a cut for both ID and text-only transports.
    pub fn align(&self, mut w: Window) -> Window {
        let splits =
            |i: usize| i > 0 && i < self.offsets.len() && self.offsets[i - 1].1 > self.offsets[i].0;
        while splits(w.head) {
            w.head -= 1;
        }
        while w.start < w.end && splits(w.start) {
            w.start += 1;
        }
        while w.end > w.start && splits(w.end) {
            w.end -= 1;
        }
        w
    }

    pub fn excerpt(&self, w: Window) -> Option<Excerpt> {
        if !self.capped && w.start == 0 && w.end == self.ids.len() {
            return None;
        }
        let at = |n: usize| {
            self.offsets
                .get(n)
                .map_or(0, |p| p.0.saturating_sub(MARKER.len()))
        };
        let after = |n: usize| {
            n.checked_sub(1)
                .and_then(|i| self.offsets.get(i))
                .map_or(0, |p| p.1.saturating_sub(MARKER.len()))
        };
        Some(Excerpt {
            head_end: after(w.head),
            span: at(w.start)..after(w.end),
            gap: w.start > 0,
        })
    }

    pub fn windows<'a>(
        &self,
        available: usize,
        gap: usize,
        terms: &HashMap<String, u32>,
        body: impl FnOnce() -> &'a str,
    ) -> Vec<Window> {
        let n = self.ids.len();
        let first = Window {
            head: 0,
            start: 0,
            end: n.min(available),
        };
        if n <= available || available <= gap + 2 {
            return vec![first];
        }
        let head = self.head.min(available / 3);
        let width = available - head - gap;
        let mut weights = vec![0u32; n];
        let index = self.terms.get_or_init(|| self.term_spans(body()));
        for (term, &weight) in terms {
            if let Some(spans) = index.get(term) {
                for &(start, end) in spans {
                    weights[(usize::from(start) + usize::from(end) - 1) / 2] += weight;
                }
            }
        }
        // Center the first hit in a tie so a single keyword retains its surrounding sentence.
        let best = |range: Range<usize>| {
            let positions = weights.get(range.clone())?;
            let hit = positions.iter().position(|&w| w > 0)? + range.start;
            let width = width.min(positions.len());
            let mut score: u64 = positions[..width].iter().map(|&w| u64::from(w)).sum();
            let mut best = (score, usize::MAX, range.start);
            for start in range.start..=range.end - width {
                let distance = (start + width / 2).abs_diff(hit);
                if score > best.0 || score == best.0 && distance < best.1 {
                    best = (score, distance, start);
                }
                if start + width < range.end {
                    score = score - u64::from(weights[start]) + u64::from(weights[start + width]);
                }
            }
            Some((best.0, best.2..best.2 + width))
        };
        let window = |span: Range<usize>| {
            if span.end <= available {
                first
            } else {
                Window {
                    head,
                    start: span.start.max(head),
                    end: span.end,
                }
            }
        };
        let Some((_, span)) = best(head..n) else {
            if weights[..head].iter().any(|&w| w != 0) {
                return vec![first];
            }
            let tail = window(n - width..n);
            return vec![first, tail];
        };
        let primary = window(span);
        let lower = if primary.start == 0 {
            None
        } else {
            best(head..primary.start)
        };
        let upper = best(primary.end..n);
        let mut result = vec![primary];
        if let Some((_, range)) = lower
            .into_iter()
            .chain(upper)
            .max_by_key(|(score, _)| *score)
        {
            // Expand a short complementary range to a full window near its evidence.
            let start = ((range.start + range.end) / 2)
                .saturating_sub(width / 2)
                .clamp(head, n - width);
            let second = window(start..start + width);
            if second != primary {
                result.push(second);
            }
        }
        result
    }
}

pub(in crate::engine) fn query_terms(query: &str, keywords: &[String]) -> HashMap<String, u32> {
    let query = if query.starts_with("Question date / 提问日期: ") {
        query.split_once('\n').map_or(query, |(_, rest)| rest)
    } else {
        query
    };
    let mut terms = HashMap::new();
    for (text, weight) in keywords.iter().map(|s| (s.as_str(), 1)).chain([(query, 3)]) {
        for word in tokenize(&normalized_text(text)) {
            const STOP: &[&str] = &[
                "the", "a", "an", "of", "in", "is", "to", "did", "what", "where", "which", "i",
                "my", "的", "了", "我", "是", "什么", "谁", "在",
            ];
            if !STOP.contains(&word) {
                terms.insert(word.to_owned(), weight);
            }
        }
    }
    terms
}
