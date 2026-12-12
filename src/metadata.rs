//! Optional structured fields on a memory. Legacy records retain their original
//! key, source and speaker conventions.
use crate::{Error, Memory, Result};
use serde::{Deserialize, Serialize};
use std::borrow::Cow;

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct MemoryMeta {
    pub session_id: Option<String>,
    pub turn_index: Option<u64>,
    pub timestamp_ms: Option<i64>,
    pub role: Option<String>,
    pub tags: Vec<String>,
    pub namespace: Option<String>,
    /// Host dictionary or NER output used for session-local entity inheritance.
    pub entities: Vec<String>,
}

pub(crate) const PREFIX: &str = "\0memoryh/";
impl MemoryMeta {
    pub(crate) fn validate(&self) -> Result<()> {
        if self.namespace.as_ref().is_some_and(String::is_empty)
            || self.session_id.as_ref().is_some_and(String::is_empty)
            || self.role.as_ref().is_some_and(|s| s.trim().is_empty())
        {
            return Err(Error::Conflict(
                "empty namespace, session ID or role".into(),
            ));
        }
        Ok(())
    }
}

// All index writers and query-time consumers use the same coordinate spelling.
pub(crate) fn index_key<'a>(key: &'a str, meta: Option<&MemoryMeta>) -> Cow<'a, str> {
    if key.starts_with("__derived__/") {
        return key.into();
    }
    let ns = meta.and_then(|m| m.namespace.as_deref()).unwrap_or("");
    let legacy = crate::retrieval::context::parse_turn(key);
    let explicit_session = meta.and_then(|m| m.session_id.as_deref());
    let explicit_turn = meta.and_then(|m| m.turn_index);
    if let Some(n) = explicit_turn.or_else(|| legacy.as_ref().map(|t| t.number)) {
        let session = explicit_session
            .or_else(|| legacy.as_ref().map(|t| t.session))
            .unwrap_or(key);
        if ns.is_empty() && !session.starts_with(PREFIX) && !session.starts_with("__derived__/") {
            if legacy.is_some_and(|t| {
                t.session == session && t.number == n && t.width <= 1 && t.prefix.ends_with(':')
            }) {
                return key.into();
            }
            return format!("{session}:{n}").into();
        }
        return format!("{PREFIX}{}:{ns}/s/{session}:{n}", ns.len()).into();
    }
    if ns.is_empty() {
        key.into()
    } else {
        format!("{PREFIX}{}:{ns}/k/{key}", ns.len()).into()
    }
}

// Keep the checkpoint representation identical with or without the engine.
// Calendar validation is done by the engine's time library when using the date.
pub(crate) fn date_prefix(source: &str) -> Option<(i32, u8, u8)> {
    let source = source.trim_start();
    let prefix = source.get(..10)?;
    let separator = prefix.as_bytes()[4];
    if !matches!(separator, b'/' | b'-')
        || prefix.as_bytes()[7] != separator
        || source
            .as_bytes()
            .get(10)
            .is_some_and(|b| !matches!(b, b' ' | b'T' | b'(' | b'\t'))
    {
        return None;
    }
    let year = prefix.get(..4)?.parse().ok()?;
    let month: u8 = prefix.get(5..7)?.parse().ok()?;
    let day = prefix.get(8..)?.parse().ok()?;
    Some((year, month, day))
}

#[derive(Clone, Copy, Serialize, Deserialize)]
pub(crate) enum RecordTime {
    Millis(i64),
    Day(i32, u8, u8),
}

impl RecordTime {
    pub(crate) fn new(source: &str, meta: Option<&MemoryMeta>) -> Option<Self> {
        if let Some(ms) = meta.and_then(|m| m.timestamp_ms) {
            return Some(Self::Millis(ms));
        }
        let (y, m, d) = date_prefix(source)?;
        Some(Self::Day(y, m, d))
    }

    #[cfg(feature = "engine")]
    pub(crate) fn instant(self) -> Option<i64> {
        match self {
            Self::Millis(ms) => Some(ms),
            Self::Day(y, m, d) => {
                let day = time::Date::from_calendar_date(y, m.try_into().ok()?, d).ok()?;
                Some(day.midnight().assume_utc().unix_timestamp() * 1000)
            }
        }
    }
}

#[cfg(feature = "engine")]
pub(crate) fn utc_day(ms: i64) -> Option<time::Date> {
    time::OffsetDateTime::from_unix_timestamp_nanos(i128::from(ms) * 1_000_000)
        .ok()
        .map(|t| t.date())
}

impl Memory {
    pub fn with_metadata(mut self, meta: MemoryMeta) -> Self {
        self.meta = Some(Box::new(meta));
        self
    }
    pub(crate) fn index_key(&self) -> Cow<'_, str> {
        index_key(&self.key, self.meta.as_deref())
    }
    #[cfg(feature = "engine")]
    pub(crate) fn namespace(&self) -> Option<&str> {
        self.meta.as_ref().and_then(|m| m.namespace.as_deref())
    }
    pub(crate) fn validate_metadata(&self) -> Result<()> {
        if self.key.starts_with(PREFIX) {
            return Err(Error::Conflict("reserved internal turn key".into()));
        }
        if let Some(meta) = &self.meta {
            meta.validate()?;
        }
        Ok(())
    }
    #[cfg(feature = "engine")]
    pub(crate) fn session_day(&self) -> Option<time::Date> {
        self.meta
            .as_ref()
            .and_then(|m| m.timestamp_ms)
            .and_then(utc_day)
            .or_else(|| crate::engine::session_date(&self.source))
    }
    #[cfg(feature = "engine")]
    pub(crate) fn evidence_body(&self) -> Cow<'_, str> {
        match self.meta.as_ref().and_then(|m| m.role.as_ref()) {
            Some(role) => format!("{role}: {}", crate::engine::role_body(&self.body).1).into(),
            None => self.body.as_str().into(),
        }
    }
}
