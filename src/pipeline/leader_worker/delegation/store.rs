use super::DelegationCheckpoint;
use crate::{PipelineStoreError, PipelineStoreFuture, StateKey};
use serde::{Deserialize, Serialize};
use std::{collections::BTreeMap, sync::Mutex};

/// One optimistic-concurrency revision of multi-round delegation progress.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct DelegationRecord {
    pub revision: u64,
    pub checkpoint: DelegationCheckpoint,
}

/// Storage for a complete multi-round run, including any pending dispatches.
pub trait DelegationStore: Send + Sync {
    fn load<'a>(&'a self, key: &'a StateKey) -> PipelineStoreFuture<'a, Option<DelegationRecord>>;

    /// Compare-and-swap progress. `None` creates only if absent. A successful save
    /// returns the supplied checkpoint with its incremented positive revision.
    /// Storage does not validate workflow metadata; pipeline APIs do that.
    fn save(
        &self,
        key: StateKey,
        expected_revision: Option<u64>,
        checkpoint: DelegationCheckpoint,
    ) -> PipelineStoreFuture<'_, DelegationRecord>;
}

/// Process-local multi-round delegation checkpoint store; not durable across process restarts.
#[derive(Default)]
pub struct InMemoryDelegationStore {
    records: Mutex<BTreeMap<StateKey, DelegationRecord>>,
}

impl InMemoryDelegationStore {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            records: Mutex::new(BTreeMap::new()),
        }
    }
}

impl DelegationStore for InMemoryDelegationStore {
    fn load<'a>(&'a self, key: &'a StateKey) -> PipelineStoreFuture<'a, Option<DelegationRecord>> {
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
        checkpoint: DelegationCheckpoint,
    ) -> PipelineStoreFuture<'_, DelegationRecord> {
        Box::pin(async move {
            let mut records = self
                .records
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let actual = records.get(&key).map(|record| record.revision);
            if actual != expected_revision {
                return Err(PipelineStoreError::new(format!(
                    "multi-round delegation revision conflict: expected {expected_revision:?}, actual {actual:?}",
                )));
            }
            let revision = actual.unwrap_or(0).checked_add(1).ok_or_else(|| {
                PipelineStoreError::new("multi-round delegation revision overflow")
            })?;
            let record = DelegationRecord {
                revision,
                checkpoint,
            };
            records.insert(key, record.clone());
            Ok(record)
        })
    }
}
