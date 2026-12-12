mod ranking;
mod rollup;
#[cfg(test)]
mod tests;

pub(in crate::engine) use ranking::{
    cover_facts, diversify, evidence_order, lookup_bridges, pack_anchors, reserve_aspects,
    retain_channel_winners,
};
#[cfg(test)]
pub(in crate::engine) use rollup::select_groups;
pub(in crate::engine) use rollup::{
    missing_rollup_originals, select_with_rollups, summary_document,
};

use crate::Record;
use std::borrow::Cow;
use std::collections::HashMap;
pub use time::Date;

/// Dates belong to the question and the original session, independently of storage revisions.
#[derive(Default)]
pub struct QueryContext {
    pub filter: crate::MemoryFilter,
    pub as_of_ms: Option<i64>,
    pub question_date: Option<Date>,
    /// Explicit session dates keyed by immutable record ID take precedence over a dated source.
    pub session_dates: HashMap<String, Date>,
}

/// Accept ISO and LongMemEval date prefixes, including a following time or weekday.
pub fn session_date(source: &str) -> Option<Date> {
    let (year, month, day) = crate::metadata::date_prefix(source)?;
    Date::from_calendar_date(year, month.try_into().ok()?, day).ok()
}

fn midnight_ms(day: Date) -> i64 {
    day.midnight().assume_utc().unix_timestamp() * 1000
}

fn weekday(date: Date) -> &'static str {
    ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
        [date.weekday().number_days_from_monday() as usize]
}

impl QueryContext {
    pub(super) fn query(&self, text: &str) -> String {
        match self.question_date {
            Some(date) => format!(
                "Question date / 提问日期: {date} ({})\n{text}",
                weekday(date)
            ),
            None => text.to_owned(),
        }
    }

    pub(super) fn date_of(&self, record: &Record) -> Option<Date> {
        self.session_dates
            .get(&record.memory.id)
            .copied()
            .or_else(|| record.memory.session_day())
    }

    pub(super) fn cutoff_date(&self) -> Option<Date> {
        let as_of = self.as_of_ms.and_then(crate::metadata::utc_day);
        self.question_date.into_iter().chain(as_of).min()
    }

    /// The end of a question day is inclusive. A simultaneous millisecond
    /// constraint can only narrow it. Used for the ordered recall index.
    pub(crate) fn cutoff_ms(&self) -> Option<i64> {
        self.question_date
            .map(|d| midnight_ms(d) + 86_399_999)
            .into_iter()
            .chain(self.as_of_ms)
            .min()
    }

    pub(crate) fn visible_time(&self, id: &str, time: Option<crate::metadata::RecordTime>) -> bool {
        let override_day = self.session_dates.get(id).copied();
        let instant = time.and_then(|t| t.instant());
        let Some(day) = override_day else {
            return self
                .cutoff_ms()
                .zip(instant)
                .is_none_or(|(end, ms)| ms <= end);
        };
        // A host override replaces the calendar date, but never erases a
        // precise source timestamp from a millisecond cutoff.
        let ms = match time {
            Some(crate::metadata::RecordTime::Millis(ms)) => ms,
            _ => midnight_ms(day),
        };
        self.as_of_ms.is_none_or(|end| ms <= end) && self.question_date.is_none_or(|end| day <= end)
    }

    pub(super) fn visible(&self, record: &Record) -> bool {
        let m = &record.memory;
        self.filter.matches(m.meta.as_deref())
            && (self.cutoff_ms().is_none()
                || self.visible_time(
                    &m.id,
                    crate::metadata::RecordTime::new(&m.source, m.meta.as_deref()),
                ))
    }

    pub(super) fn header(&self, record: &Record) -> String {
        let Some(date) = self.date_of(record) else {
            return String::new();
        };
        let mut hints = vec![weekday(date).to_owned()];
        if let Some(ms) = record.memory.meta.as_ref().and_then(|m| m.timestamp_ms)
            && let Ok(t) =
                time::OffsetDateTime::from_unix_timestamp_nanos(i128::from(ms) * 1_000_000)
        {
            hints.push(format!(
                "{:02}:{:02}:{:02}.{:03} UTC",
                t.hour(),
                t.minute(),
                t.second(),
                t.millisecond()
            ));
        }
        if let Some(asked) = self.question_date {
            let days = (asked - date).whole_days();
            if days == 0 {
                hints.push("question day / 提问当天".into());
            } else {
                let (earlier, later, direction, zh) = if days > 0 {
                    (date, asked, "before", "前")
                } else {
                    (asked, date, "after", "后")
                };
                let n = days.abs();
                let mut span = format!("{n} day{}", if n == 1 { "" } else { "s" });
                if n % 7 == 0 {
                    let w = n / 7;
                    span.push_str(&format!(" / {w} week{}", if w == 1 { "" } else { "s" }));
                }
                hints.push(format!("{span} {direction} question / 提问{zh} {n} 天"));
                let weeks = (n + i64::from(earlier.weekday().number_days_from_monday())
                    - i64::from(later.weekday().number_days_from_monday()))
                    / 7;
                if weeks > 0 && n % 7 != 0 {
                    hints.push(format!(
                        "{weeks} calendar week{} {direction}",
                        if weeks == 1 { "" } else { "s" }
                    ));
                }
                let months = (later.year() - earlier.year()) * 12 + later.month() as i32
                    - earlier.month() as i32;
                if months > 0 {
                    hints.push(format!(
                        "{months} calendar month{} {direction}",
                        if months == 1 { "" } else { "s" }
                    ));
                }
            }
        }
        format!("Session date / 会话日期: {date} ({})\n", hints.join(", "))
    }

    pub(super) fn document(&self, record: &Record) -> String {
        let mut text = self.header(record);
        text.push_str(&record.memory.evidence_body());
        text
    }
}

pub(super) use crate::retrieval::context::turn;

pub(super) fn session_key(record: &Record) -> Cow<'_, str> {
    let key = record.memory.index_key();
    match key {
        Cow::Borrowed(key) => turn(key).map_or(key, |(s, _, _)| s).into(),
        Cow::Owned(mut key) => {
            if let Some((s, _, _)) = turn(&key) {
                key.truncate(s.len());
            }
            key.into()
        }
    }
}

pub(super) fn record_role(r: &Record) -> Option<&'static str> {
    match r.memory.meta.as_ref().and_then(|m| m.role.as_deref()) {
        Some(role) => role_label(role),
        None => role_body(&r.memory.body).0,
    }
}

pub(super) fn turn_map(records: &[Record]) -> HashMap<Cow<'_, str>, &Record> {
    records.iter().map(|r| (r.memory.index_key(), r)).collect()
}

pub(super) const DELIVERY_OFFSETS: &[i64] = &[-1, 1, -2, 2];
pub(super) const INVENTORY_HEAD: usize = 20;

pub(super) fn offset_keys(key: &str, offsets: &'static [i64]) -> impl Iterator<Item = String> {
    turn(key).into_iter().flat_map(move |(session, n, width)| {
        offsets
            .iter()
            .filter_map(move |&offset| n.checked_add_signed(offset))
            .map(move |i| format!("{session}{i:0width$}"))
    })
}

pub(super) fn neighbor_keys(key: &str) -> impl Iterator<Item = String> {
    offset_keys(key, &[-1, 1])
}

fn append_adjacent(text: &mut String, body: &str) {
    text.push_str("\nAdjacent turn: ");
    // Keep a long reply's closing question as well as its opening. Use
    // character boundaries so that raw Chinese and English turns both fit.
    let head = body.char_indices().nth(64);
    let tail = body.char_indices().nth_back(95);
    match (head, tail) {
        (Some((end, _)), Some((start, _))) if end < start => {
            text.push_str(&body[..end]);
            text.push_str(" … ");
            text.push_str(&body[start..]);
        }
        _ => text.push_str(body),
    }
}

pub(super) fn role_label(label: &str) -> Option<&'static str> {
    match label.trim().to_ascii_lowercase().as_str() {
        "user" | "用户" => Some("user"),
        "assistant" | "助手" => Some("assistant"),
        "system" | "系统" => Some("system"),
        "speaker" | "说话人" | "发言人" => Some("speaker"),
        _ => None,
    }
}

pub(crate) fn role_body(text: &str) -> (Option<&'static str>, &str) {
    if let Some((label, body)) = text.trim_start().split_once([':', '：'])
        && let Some(role) = role_label(label)
    {
        (Some(role), body.trim_start())
    } else {
        (None, text)
    }
}

// An acknowledgement can borrow a neighbour's answer when both texts are
// reranked as one passage. Keep the bridge attributable to a substantive turn.
pub(super) fn acknowledgement(body: &str) -> bool {
    let text = body
        .split_once(':')
        .filter(|(role, _)| {
            role.eq_ignore_ascii_case("user") || role.eq_ignore_ascii_case("assistant")
        })
        .map_or(body, |(_, text)| text)
        .trim_matches(|c: char| {
            c.is_whitespace() || c.is_ascii_punctuation() || "。！".contains(c)
        });
    text.len() <= 24
        && [
            "ok",
            "okay",
            "thanks",
            "thank you",
            "好的",
            "嗯",
            "谢谢",
            "收到",
        ]
        .iter()
        .any(|s| text.eq_ignore_ascii_case(s))
}

pub(super) fn uses_neighbors(record: &Record, bridge: bool) -> bool {
    record.memory.body.len() <= 512 && !(bridge && acknowledgement(&record.memory.body))
}

pub(super) fn neighbors<'a>(
    record: &Record,
    bridge: bool,
    turns: &HashMap<Cow<'_, str>, &'a Record>,
) -> Vec<&'a Record> {
    if !uses_neighbors(record, bridge) {
        return Vec::new();
    }
    neighbor_keys(&record.memory.index_key())
        .filter_map(|key| turns.get(key.as_str()).copied())
        .collect()
}

pub(super) fn passage(context: &QueryContext, record: &Record, adjacent: &[&Record]) -> String {
    let mut text = context.document(record);
    for neighbor in adjacent {
        append_adjacent(&mut text, &neighbor.memory.evidence_body());
    }
    text
}

#[cfg(test)]
pub(super) fn documents(context: &QueryContext, records: &[Record], bridge: bool) -> Vec<String> {
    let turns = turn_map(records);
    records
        .iter()
        .map(|r| passage(context, r, &neighbors(r, bridge, &turns)))
        .collect()
}
