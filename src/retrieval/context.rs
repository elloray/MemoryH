//! Session-local context for encoded turns and weighted lexical evidence.
use std::collections::BTreeSet;
use std::sync::Arc;

use super::{SEGMENTER, normalized_text, tokenize};

const MAX_DISTANCE: u64 = 16;
const WINDOW: usize = 8;
const LIMIT: usize = 12;

pub(crate) struct ParsedTurn<'a> {
    pub session: &'a str,
    pub prefix: &'a str,
    pub number: u64,
    pub width: usize,
}

pub(crate) fn parse_turn(key: &str) -> Option<ParsedTurn<'_>> {
    if key.starts_with("__derived__/") {
        return None;
    }
    [":", "_c"].into_iter().find_map(|separator| {
        let (session, digits) = key.rsplit_once(separator)?;
        if session.is_empty() || digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        Some(ParsedTurn {
            session,
            prefix: &key[..session.len() + separator.len()],
            number: digits.parse().ok()?,
            width: if digits.starts_with('0') {
                digits.len()
            } else {
                0
            },
        })
    })
}

pub(crate) fn turn(key: &str) -> Option<(&str, u64, usize)> {
    parse_turn(key).map(|t| (t.prefix, t.number, t.width))
}

pub(crate) fn entities(text: &str) -> Vec<String> {
    let mut found = Vec::new();
    let mut add = |s: &str| {
        let s = s.trim();
        if found.len() < LIMIT
            && (2..=64).contains(&s.chars().count())
            && !found.iter().any(|name| name == s)
        {
            found.push(s.to_owned());
        }
    };
    for (open, close) in [('《', '》'), ('“', '”'), ('「', '」'), ('"', '"')] {
        let mut rest = text;
        while let Some((_, tail)) = rest.split_once(open) {
            let Some((name, tail)) = tail.split_once(close) else {
                break;
            };
            add(name);
            rest = tail;
        }
    }
    let mut phrase = Vec::new();
    let separator = |c: char| !c.is_ascii_alphanumeric() && c != '-';
    for part in text.split_inclusive(separator) {
        let word = part.trim_end_matches(separator);
        let named = word.as_bytes().first().is_some_and(u8::is_ascii_uppercase)
            && !matches!(
                word,
                "I" | "I'm"
                    | "He"
                    | "She"
                    | "They"
                    | "It"
                    | "My"
                    | "We"
                    | "The"
                    | "What"
                    | "Where"
                    | "Who"
                    | "Which"
                    | "When"
                    | "How"
                    | "Is"
                    | "User"
                    | "Assistant"
                    | "His"
                    | "Her"
                    | "This"
                    | "That"
            );
        if !word.is_empty() && !named && !phrase.is_empty() {
            add(&phrase.join(" "));
            phrase.clear();
        }
        if named {
            phrase.push(word);
        }
        let punctuation = part.ends_with(|c| separator(c) && c != ' ' && c != '\t');
        if (punctuation || phrase.len() == 4) && !phrase.is_empty() {
            add(&phrase.join(" "));
            phrase.clear();
        }
        if word.bytes().any(|c| c.is_ascii_digit()) && word.bytes().any(|c| c.is_ascii_alphabetic())
        {
            add(word);
        }
    }
    if !phrase.is_empty() {
        add(&phrase.join(" "));
    }
    if !text.is_ascii() {
        chinese_names(text, &mut add);
        let mut counts = std::collections::BTreeMap::new();
        for token in SEGMENTER.tag(text, true) {
            if matches!(token.tag, "nr" | "nrfg" | "nrt" | "ns" | "nt" | "nz") {
                add(token.word);
            } else if token.tag == "n" && !token.word.is_ascii() {
                *counts.entry(token.word).or_insert(0) += 1;
            }
        }
        for (term, count) in counts {
            if count >= 2 {
                add(term);
            }
        }
    }
    found
}

fn chinese_names(text: &str, mut add: impl FnMut(&str)) {
    // Preserve named Chinese titles and explicit short names even when Jieba
    // tags the title as a common noun or splits a name after 叫.
    for title in ["医生", "老师", "教授", "主任"] {
        for (at, _) in text.match_indices(title) {
            if let Some(c) = text[..at].chars().next_back().filter(|c| is_surname(*c)) {
                add(&format!("{c}{title}"));
            }
        }
    }
    for verb in [
        "推荐", "介绍", "住在", "搬到", "搬去", "任职", "又名", "也叫", "去了",
    ] {
        for (at, _) in text.match_indices(verb) {
            let subject = text[..at]
                .rsplit(|c: char| !('\u{4e00}'..='\u{9fff}').contains(&c))
                .next()
                .unwrap_or("");
            if (2..=3).contains(&subject.chars().count())
                && subject.chars().next().is_some_and(is_surname)
            {
                add(subject);
            }
        }
    }
    for verb in ["名叫", "叫", "别名是", "我姐是", "我哥是"] {
        for (_, tail) in text
            .match_indices(verb)
            .map(|(i, s)| (i, &text[i + s.len()..]))
        {
            let word: String = tail
                .chars()
                .take_while(|c| ('\u{4e00}'..='\u{9fff}').contains(c))
                .take(3)
                .collect();
            if (2..=3).contains(&word.chars().count())
                && word.chars().next().is_some_and(is_surname)
            {
                add(&word);
            }
        }
    }
}
fn is_surname(c: char) -> bool {
    "赵钱孙李周吴郑王冯陈张刘林许朱徐何黄郭罗梁宋谢唐杨马".contains(c)
}

// Document number breaks ties for WALs written before coordinates were unified.
type Session = im::OrdMap<(u64, u64), Arc<Vec<String>>>;

#[derive(Clone, Default)]
pub(crate) struct SessionAnchors(im::HashMap<String, Session>);

impl SessionAnchors {
    pub(super) fn anchors(&self, key: &str, doc: u64) -> &[String] {
        let Some((session, n, _)) = turn(key) else {
            return &[];
        };
        self.0
            .get(session)
            .and_then(|rows| rows.get(&(n, doc)))
            .map_or(&[], |names| names.as_slice())
    }

    pub(crate) fn docs_in_window(
        &self,
        session: &str,
        start: u64,
        end: u64,
    ) -> impl DoubleEndedIterator<Item = (u64, u64)> + '_ {
        self.0.get(session).into_iter().flat_map(move |rows| {
            rows.range((start, 0)..=(end, u64::MAX))
                .map(|(&pos, _)| pos)
        })
    }

    #[cfg(feature = "engine")]
    pub(crate) fn format_envelope<'a>(
        &self,
        m: &'a crate::Memory,
        index_body: impl FnOnce(&'a str) -> crate::Result<std::borrow::Cow<'a, str>>,
    ) -> crate::Result<std::borrow::Cow<'a, str>> {
        let body = index_body(&m.body)?;
        if turn(&m.key).is_none() {
            return Ok(body);
        }
        let names = self.context(&m.key);
        let date = crate::engine::session_date(&m.source);
        let mut header = Vec::new();
        if let Some(date) = date {
            header.push(format!("Date: {date}"));
        }
        if !names.is_empty() {
            header.push(format!("Session context: {}", names.join(", ")));
        }
        if header.is_empty() {
            return Ok(body);
        }
        Ok(format!("[{}]\n{body}", header.join(" | ")).into())
    }

    #[cfg(feature = "engine")]
    pub(crate) fn envelope<'a>(
        &mut self,
        m: &'a crate::Mutation,
        anchors: &[String],
        index_body: impl for<'b> FnOnce(&'b str) -> crate::Result<std::borrow::Cow<'b, str>>,
    ) -> crate::Result<Option<std::borrow::Cow<'a, str>>> {
        use crate::Mutation;
        let m = match m {
            Mutation::Put(m) | Mutation::Replace { memory: m, .. } => m,
            Mutation::Retract { .. } => return Ok(None),
        };
        let body = if let Some(role) = m.meta.as_ref().and_then(|meta| meta.role.as_deref()) {
            let decorated = format!("{role}: {}", crate::engine::role_body(&m.body).1);
            std::borrow::Cow::Owned(index_body(&decorated)?.into_owned())
        } else {
            index_body(&m.body)?
        };
        let key = m.index_key();
        if turn(&key).is_none() {
            return Ok(Some(body));
        }
        let names = self.context(&key);
        let date = m.session_day();
        self.set(&key, u64::MAX, Some(anchors.to_vec()));
        let mut header = Vec::new();
        if let Some(date) = date {
            header.push(format!("Date: {date}"));
        }
        if !names.is_empty() {
            header.push(format!("Session context: {}", names.join(", ")));
        }
        if header.is_empty() {
            return Ok(Some(body));
        }
        Ok(Some(format!("[{}]\n{body}", header.join(" | ")).into()))
    }

    pub(crate) fn context(&self, key: &str) -> Vec<String> {
        let Some((session, n, _)) = turn(key) else {
            return Vec::new();
        };
        self.0
            .get(session)
            .map_or_else(Vec::new, |rows| preceding(rows, n))
    }

    pub(crate) fn set(&mut self, key: &str, doc: u64, entry: Option<Vec<String>>) {
        let Some((session, n, _)) = turn(key) else {
            return;
        };
        let rows = self.0.entry(session.to_owned()).or_default();
        let pos = (n, doc);
        match entry {
            Some(names) => {
                rows.insert(pos, Arc::new(names));
            }
            None => {
                rows.remove(&pos);
            }
        }
        if rows.is_empty() {
            self.0.remove(session);
        }
    }

    fn affected(&self, session: &str, n: u64) -> Vec<(u64, BTreeSet<String>)> {
        self.0
            .get(session)
            .into_iter()
            .flat_map(|rows| {
                rows.range((n, 0)..)
                    .take_while(move |((seq, _), _)| seq.saturating_sub(n) <= MAX_DISTANCE)
                    .map(|((seq, doc), _)| {
                        let text = normalized_text(&preceding(rows, *seq).join(" ")).into_owned();
                        (
                            *doc,
                            tokenize(&text).into_iter().map(str::to_owned).collect(),
                        )
                    })
            })
            .collect()
    }
}

// The immutable record and the store's bound model fix the rest of the
// encoding input. Persist a stable length + CRC of the variable header.
pub(super) fn signature(names: &[String]) -> u64 {
    let mut hash = crc32fast::Hasher::new();
    let mut length = 0u64;
    for name in names {
        length += name.len() as u64;
        hash.update(&(name.len() as u64).to_le_bytes());
        hash.update(name.as_bytes());
    }
    (length << 32) | u64::from(hash.finalize())
}

fn preceding(rows: &Session, n: u64) -> Vec<String> {
    let mut result = Vec::new();
    for (_, row) in rows
        .range((n.saturating_sub(MAX_DISTANCE), 0)..(n, 0))
        .rev()
        .filter(|(_, row)| !row.is_empty())
        .take(WINDOW)
    {
        for name in row.iter() {
            if !result.contains(name) {
                result.push(name.clone());
            }
            if result.len() == LIMIT {
                return result;
            }
        }
    }
    result
}

#[derive(Clone, Default)]
pub(crate) struct ContextIndex {
    pub(crate) sessions: SessionAnchors,
    pub(crate) postings: im::HashMap<String, im::OrdMap<u64, usize>>,
    inherited: im::HashMap<u64, Vec<String>>,
}

impl ContextIndex {
    pub(crate) fn set(
        &mut self,
        key: &str,
        doc: u64,
        entry: Option<Vec<String>>,
        weight: impl Fn(u64, &str) -> Option<usize>,
    ) {
        let Some((session, n, _)) = turn(key) else {
            return;
        };
        // Only a short forward range can change when an anchor is corrected,
        // withdrawn, or inserted out of chronological order.
        if let Some(rows) = self.sessions.0.get(session) {
            for ((_, number), _) in rows
                .range((n, 0)..)
                .take_while(|((seq, _), _)| seq.saturating_sub(n) <= MAX_DISTANCE)
            {
                for term in self.inherited.remove(number).unwrap_or_default() {
                    let list = self.postings.get_mut(&term).expect("inherited posting");
                    list.remove(number);
                    if list.is_empty() {
                        self.postings.remove(&term);
                    }
                }
            }
        }
        self.sessions.set(key, doc, entry);
        for (doc, terms) in self.sessions.affected(session, n) {
            for term in terms {
                if let Some(len) = weight(doc, &term) {
                    self.inherited.entry(doc).or_default().push(term.clone());
                    self.postings.entry(term).or_default().insert(doc, len);
                }
            }
        }
    }
}
