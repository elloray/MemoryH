//! Role-based routing for structured generation. Retrieval and evidence validation live in Rust.
pub(super) mod http;
mod schema;

use crate::{Error, Result};
pub use http::{Dialect, HttpAdapter, ProviderConfig, StructuredOutputMode};
pub use schema::SchemaSpec;
use serde_json::Value;
use std::collections::HashMap;
use std::sync::{
    Arc, Condvar, Mutex,
    atomic::{AtomicBool, Ordering},
};
use std::time::Duration;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum LlmRole {
    Plan,
    FollowUp,
    Inventory,
    Distill,
}

impl LlmRole {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Plan => "plan",
            Self::FollowUp => "followup",
            Self::Inventory => "inventory",
            Self::Distill => "distill",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResourceKind {
    LocalGpu,
    RemoteApi,
}

pub struct StructuredRequest<'a> {
    pub role: LlmRole,
    pub instruction: &'a str,
    pub input: &'a str,
    pub schema: SchemaSpec,
    pub max_tokens: u32,
    pub timeout: Duration,
}

#[derive(Debug, thiserror::Error)]
pub enum CompletionError {
    #[error("request timed out")]
    Timeout,
    #[error("incomplete response")]
    Truncated,
    #[error("request exceeds the model context window")]
    ContextLimit,
    #[error(transparent)]
    Failed(Error),
}

impl CompletionError {
    pub fn failed(reason: impl std::fmt::Display) -> Self {
        Self::Failed(config_error(reason))
    }
    fn json(error: serde_json::Error) -> Self {
        if error.is_eof() {
            Self::Truncated
        } else {
            Self::failed(error)
        }
    }
}

impl From<CompletionError> for Error {
    fn from(error: CompletionError) -> Self {
        match error {
            CompletionError::Failed(e) => e,
            other => config_error(other),
        }
    }
}

fn config_error(reason: impl std::fmt::Display) -> Error {
    Error::InvalidQuery(format!("LLM: {reason}"))
}

pub trait LlmAdapter: Send + Sync {
    /// Return JSON in the canonical shape described by the request schema.
    fn complete(&self, req: StructuredRequest<'_>) -> std::result::Result<Value, CompletionError>;
    fn resource_kind(&self) -> ResourceKind;
}

impl<T: LlmAdapter + ?Sized> LlmAdapter for Arc<T> {
    fn complete(&self, req: StructuredRequest<'_>) -> std::result::Result<Value, CompletionError> {
        (**self).complete(req)
    }
    fn resource_kind(&self) -> ResourceKind {
        (**self).resource_kind()
    }
}

pub struct CallbackAdapter<F> {
    resource: ResourceKind,
    callback: F,
}

impl<F> CallbackAdapter<F>
where
    F: Fn(StructuredRequest<'_>) -> std::result::Result<Value, CompletionError> + Send + Sync,
{
    pub fn new(resource: ResourceKind, callback: F) -> Self {
        Self { resource, callback }
    }
}

impl<F> LlmAdapter for CallbackAdapter<F>
where
    F: Fn(StructuredRequest<'_>) -> std::result::Result<Value, CompletionError> + Send + Sync,
{
    fn complete(&self, req: StructuredRequest<'_>) -> std::result::Result<Value, CompletionError> {
        (self.callback)(req)
    }
    fn resource_kind(&self) -> ResourceKind {
        self.resource
    }
}

#[derive(Default)]
struct RemoteSlots {
    active: Mutex<usize>,
    wake: Condvar,
}

pub(super) struct RemotePermit<'a>(&'a RemoteSlots);

impl Drop for RemotePermit<'_> {
    fn drop(&mut self) {
        *self.0.active.lock().unwrap() -= 1;
        self.0.wake.notify_one();
    }
}

#[derive(Clone)]
pub struct ModelRouter {
    pub(super) activity: Arc<super::distilled::Activity>,
    default: Arc<dyn LlmAdapter>,
    roles: HashMap<LlmRole, Arc<dyn LlmAdapter>>,
    remote_limit: usize,
    inventory_limit: Option<usize>,
    inventory_slots: Arc<RemoteSlots>,
    remote_slots: Arc<RemoteSlots>,
}

impl ModelRouter {
    pub fn new(default: impl LlmAdapter + 'static) -> Self {
        Self {
            activity: Default::default(),
            default: Arc::new(default),
            roles: HashMap::new(),
            remote_limit: 2,
            inventory_limit: None,
            inventory_slots: Default::default(),
            remote_slots: Default::default(),
        }
    }
    pub fn with_default(mut self, adapter: impl LlmAdapter + 'static) -> Self {
        self.default = Arc::new(adapter);
        self
    }
    pub fn with_role(mut self, role: LlmRole, adapter: impl LlmAdapter + 'static) -> Self {
        self.roles.insert(role, Arc::new(adapter));
        self
    }
    pub fn with_inventory_concurrency(mut self, limit: usize) -> Result<Self> {
        if !(1..=64).contains(&limit) {
            return Err(config_error("inventory concurrency must be 1..64"));
        }
        self.inventory_limit = Some(limit);
        Ok(self)
    }
    pub fn foreground_lanes(&self, role: LlmRole) -> usize {
        let default = if self.adapter(role).resource_kind() == ResourceKind::LocalGpu {
            2
        } else {
            8
        };
        if role == LlmRole::Inventory {
            self.inventory_limit.unwrap_or(default)
        } else {
            default
        }
    }
    pub(super) fn inventory_permit(
        &self,
        deadline: Option<std::time::Instant>,
    ) -> std::result::Result<RemotePermit<'_>, CompletionError> {
        let slots = &self.inventory_slots;
        let mut active = slots.active.lock().unwrap();
        while *active >= self.foreground_lanes(LlmRole::Inventory) {
            active = if let Some(end) = deadline {
                let wait = end
                    .checked_duration_since(std::time::Instant::now())
                    .ok_or(CompletionError::Timeout)?;
                slots.wake.wait_timeout(active, wait).unwrap().0
            } else {
                slots.wake.wait(active).unwrap()
            };
        }
        *active += 1;
        Ok(RemotePermit(slots))
    }
    pub fn with_distill_concurrency(mut self, limit: usize) -> Result<Self> {
        if !(1..=64).contains(&limit) {
            return Err(config_error("distill concurrency must be 1..64"));
        }
        self.remote_limit = limit;
        Ok(self)
    }
    pub fn adapter(&self, role: LlmRole) -> &dyn LlmAdapter {
        self.roles.get(&role).unwrap_or(&self.default).as_ref()
    }
    pub(super) fn lanes(&self) -> usize {
        if self.adapter(LlmRole::Distill).resource_kind() == ResourceKind::LocalGpu {
            2
        } else {
            self.remote_limit
        }
    }
    pub(super) fn background<T, E>(
        &self,
        stop: &AtomicBool,
        f: impl FnOnce() -> std::result::Result<T, E>,
    ) -> std::result::Result<Option<T>, E> {
        if self.adapter(LlmRole::Distill).resource_kind() == ResourceKind::LocalGpu {
            return self.activity.idle(stop, f);
        }
        let slots = &self.remote_slots;
        let mut active = slots.active.lock().unwrap();
        while *active >= self.remote_limit && !stop.load(Ordering::Acquire) {
            active = slots
                .wake
                .wait_timeout(active, Duration::from_millis(50))
                .unwrap()
                .0;
        }
        if stop.load(Ordering::Acquire) {
            return Ok(None);
        }
        *active += 1;
        drop(active);
        let _slot = RemotePermit(slots);
        f().map(Some)
    }
    pub fn from_env() -> Result<Self> {
        Self::from_settings(|key| match std::env::var(key) {
            Ok(value) => Ok(Some(value)),
            Err(std::env::VarError::NotPresent) => Ok(None),
            Err(_) => Err(config_error(format!("{key} requires UTF-8"))),
        })
    }
    fn from_settings(get: impl Fn(&str) -> Result<Option<String>>) -> Result<Self> {
        let mut router = match ProviderConfig::from_settings("LLM", &get)? {
            Some(config) => Self::new(HttpAdapter::new(config)?),
            None => {
                let addr = get("MEMORYH_SPLITTER_ADDR")?.unwrap_or_else(|| "127.0.0.1:8080".into());
                Self::new(HttpAdapter::local(addr.parse().map_err(config_error)?)?)
            }
        };
        if let Some(config) = ProviderConfig::from_settings("REASONER", &get)? {
            let adapter = Arc::new(HttpAdapter::new(config)?);
            router = router
                .with_role(LlmRole::Plan, adapter.clone())
                .with_role(LlmRole::FollowUp, adapter);
        }
        for role in [
            LlmRole::Plan,
            LlmRole::FollowUp,
            LlmRole::Inventory,
            LlmRole::Distill,
        ] {
            if let Some(config) =
                ProviderConfig::from_settings(&role.as_str().to_uppercase(), &get)?
            {
                router = router.with_role(role, HttpAdapter::new(config)?);
            }
        }
        let slots = get("MEMORYH_INVENTORY_CONCURRENCY")?.or(
            if router.adapter(LlmRole::Inventory).resource_kind() == ResourceKind::LocalGpu {
                get("MEMORYH_SPLITTER_SLOTS")?
                    .map(|s| {
                        s.parse::<usize>()
                            .map(|n| n.min(2).to_string())
                            .map_err(config_error)
                    })
                    .transpose()?
            } else {
                None
            },
        );
        if let Some(n) = slots {
            router = router.with_inventory_concurrency(n.parse().map_err(config_error)?)?;
        }
        if let Some(n) = get("MEMORYH_DISTILL_CONCURRENCY")? {
            router = router.with_distill_concurrency(n.parse().map_err(config_error)?)?;
        }
        Ok(router)
    }
}

#[cfg(test)]
mod tests;
