use super::LeaderWorkerCheckpoint;
use crate::{PipelineStoreError, PipelineStoreFuture, StateKey};
use serde::{Deserialize, Serialize};
use std::{collections::BTreeMap, sync::Mutex};

/// One optimistic-concurrency revision of leader-worker progress.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct LeaderWorkerRecord {
    pub revision: u64,
    pub checkpoint: LeaderWorkerCheckpoint,
}

/// Leader-worker storage, separate from sequential pipeline and agent state stores.
pub trait LeaderWorkerStore: Send + Sync {
    fn load<'a>(&'a self, key: &'a StateKey)
    -> PipelineStoreFuture<'a, Option<LeaderWorkerRecord>>;

    /// Compare-and-swap progress. `None` creates only if absent. A successful save
    /// returns the supplied checkpoint with its incremented positive revision.
    /// Storage does not validate workflow metadata; pipeline APIs do that.
    fn save(
        &self,
        key: StateKey,
        expected_revision: Option<u64>,
        checkpoint: LeaderWorkerCheckpoint,
    ) -> PipelineStoreFuture<'_, LeaderWorkerRecord>;
}

/// Process-local leader-worker checkpoint store; not durable across process restarts.
#[derive(Default)]
pub struct InMemoryLeaderWorkerStore {
    records: Mutex<BTreeMap<StateKey, LeaderWorkerRecord>>,
}

impl InMemoryLeaderWorkerStore {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            records: Mutex::new(BTreeMap::new()),
        }
    }
}

impl LeaderWorkerStore for InMemoryLeaderWorkerStore {
    fn load<'a>(
        &'a self,
        key: &'a StateKey,
    ) -> PipelineStoreFuture<'a, Option<LeaderWorkerRecord>> {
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
        checkpoint: LeaderWorkerCheckpoint,
    ) -> PipelineStoreFuture<'_, LeaderWorkerRecord> {
        Box::pin(async move {
            let mut records = self
                .records
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let actual = records.get(&key).map(|record| record.revision);
            if actual != expected_revision {
                return Err(PipelineStoreError::new(format!(
                    "leader-worker revision conflict: expected {expected_revision:?}, actual {actual:?}",
                )));
            }
            let revision = actual
                .unwrap_or(0)
                .checked_add(1)
                .ok_or_else(|| PipelineStoreError::new("leader-worker revision overflow"))?;
            let record = LeaderWorkerRecord {
                revision,
                checkpoint,
            };
            records.insert(key, record.clone());
            Ok(record)
        })
    }
}
