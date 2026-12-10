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
            .and_then(|ms| {
                time::OffsetDateTime::from_unix_timestamp_nanos(i128::from(ms) * 1_000_000).ok()
            })
            .map(|t| t.date())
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
