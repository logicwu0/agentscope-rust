use super::HandoffCheckpoint;
use crate::{PipelineStoreError, PipelineStoreFuture, StateKey};
use serde::{Deserialize, Serialize};
use std::{collections::BTreeMap, sync::Mutex};

/// One optimistic-concurrency revision of handoff progress.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct HandoffRecord {
    pub revision: u64,
    pub checkpoint: HandoffCheckpoint,
}

/// Storage for a complete handoff run, including the active dispatch.
pub trait HandoffStore: Send + Sync {
    fn load<'a>(&'a self, key: &'a StateKey) -> PipelineStoreFuture<'a, Option<HandoffRecord>>;

    /// Compare-and-swap progress. `None` creates only if absent. A successful save
    /// returns the supplied checkpoint with its incremented positive revision.
    /// Storage does not validate workflow metadata; pipeline APIs do that.
    fn save(
        &self,
        key: StateKey,
        expected_revision: Option<u64>,
        checkpoint: HandoffCheckpoint,
    ) -> PipelineStoreFuture<'_, HandoffRecord>;
}

/// Process-local handoff checkpoint store; not durable across process restarts.
#[derive(Default)]
pub struct InMemoryHandoffStore {
    records: Mutex<BTreeMap<StateKey, HandoffRecord>>,
}

impl InMemoryHandoffStore {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            records: Mutex::new(BTreeMap::new()),
        }
    }
}

impl HandoffStore for InMemoryHandoffStore {
    fn load<'a>(&'a self, key: &'a StateKey) -> PipelineStoreFuture<'a, Option<HandoffRecord>> {
        Box::pin(async move {
            Ok(self
                .records
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .get(key)
                .cloned())
        })
    }

    fn save(
        &self,
        key: StateKey,
        expected_revision: Option<u64>,
        checkpoint: HandoffCheckpoint,
    ) -> PipelineStoreFuture<'_, HandoffRecord> {
        Box::pin(async move {
            let mut records = self
                .records
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let actual = records.get(&key).map(|record| record.revision);
            if actual != expected_revision {
                return Err(PipelineStoreError::new(format!(
                    "handoff revision conflict: expected {expected_revision:?}, actual {actual:?}",
                )));
            }
            let revision = actual
                .unwrap_or(0)
                .checked_add(1)
                .ok_or_else(|| PipelineStoreError::new("handoff revision overflow"))?;
            let record = HandoffRecord {
                revision,
                checkpoint,
            };
            records.insert(key, record.clone());
            Ok(record)
        })
    }
}
