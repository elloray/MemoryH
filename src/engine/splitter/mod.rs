pub(super) mod atoms;
mod distillation;
mod identity;
mod inventory;
mod plan;
#[cfg(test)]
mod recovery_tests;
#[cfg(test)]
mod tests;

#[cfg(test)]
use super::evidence::{Date, session_date};
#[cfg(test)]
use distillation::needs_full_window;
pub(super) use identity::exact_labels;
#[cfg(test)]
use inventory::{
    FACT_INSTRUCTION, FILTERED_FACT_INSTRUCTION, PASSAGE_BYTES, PASSAGE_SENTENCES,
    SHORT_FACT_INSTRUCTION, extracted_day, verbatim_mention,
};
pub(super) use inventory::{
    InventoryChunk, InventoryFact, InventoryQuery, chunks, evidence_sentences, single_sentence,
};
use inventory::{MATCH_INSTRUCTION, occurrence_day};
pub(super) use plan::Plan;
pub use plan::QueryIntent;
#[cfg(test)]
use plan::{INSTRUCTION, parse, same_dated_action};
#[cfg(test)]
use serde_json::json;

use super::llm::{
    CompletionError, HttpAdapter, LlmRole, ModelRouter, ResourceKind, SchemaSpec, StructuredRequest,
};
use crate::{Error, Result};
use serde_json::Value;
use std::{
    net::SocketAddr,
    time::{Duration, Instant},
};

pub(super) const CHUNK_BYTES: usize = 896;

#[derive(Clone)]
pub(super) struct Splitter {
    pub(super) router: ModelRouter,
    chunk_timeout: Duration,
    pub(super) plan_timeout: Duration,
}

impl Splitter {
    pub(super) fn from_env() -> Result<Self> {
        Ok(Self::with_router(ModelRouter::from_env()?))
    }

    pub(super) fn new(addr: SocketAddr) -> Result<Self> {
        Ok(Self::with_router(ModelRouter::new(HttpAdapter::local(
            addr,
        )?)))
    }

    pub(super) fn with_router(router: ModelRouter) -> Self {
        Self {
            router,
            plan_timeout: Duration::from_secs(8),
            chunk_timeout: Duration::from_secs(12),
        }
    }
    pub(super) fn complete(
        &self,
        role: LlmRole,
        instruction: &str,
        input: &str,
        constraints: impl Into<SchemaSpec>,
        max_tokens: u32,
        deadline: Option<(Instant, Duration)>,
    ) -> std::result::Result<Value, CompletionError> {
        let _lane = if role == LlmRole::Inventory {
            Some(self.router.inventory_permit(deadline.map(|d| d.0))?)
        } else {
            None
        };
        let adapter = self.router.adapter(role);
        let _query = (role != LlmRole::Distill
            && adapter.resource_kind() == ResourceKind::LocalGpu)
            .then(|| self.router.activity.enter());
        let start = Instant::now();
        let timeout = match deadline {
            Some((end, cap)) => end
                .checked_duration_since(start)
                .filter(|d| !d.is_zero())
                .ok_or(CompletionError::Timeout)?
                .min(cap),
            None => Duration::from_secs(120),
        };
        let output = adapter.complete(StructuredRequest {
            role,
            instruction,
            input,
            schema: constraints.into(),
            max_tokens,
            timeout,
        })?;
        if start.elapsed() > timeout {
            return Err(CompletionError::Timeout);
        }
        if !output.is_object() {
            return Err(CompletionError::failed("expected a JSON object"));
        }
        Ok(output)
    }
}

fn split_error(err: impl std::fmt::Display) -> Error {
    Error::InvalidQuery(format!("memory splitter: {err}"))
}
