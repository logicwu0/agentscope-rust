use super::GroupChatCheckpoint;
use crate::{PipelineStoreError, PipelineStoreFuture, StateKey};
use serde::{Deserialize, Serialize};
use std::{collections::BTreeMap, sync::Mutex};

/// One optimistic-concurrency revision of group chat progress.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct GroupChatRecord {
    pub revision: u64,
    pub checkpoint: GroupChatCheckpoint,
}

/// Storage for a complete group chat run, including the active dispatch.
pub trait GroupChatStore: Send + Sync {
    fn load<'a>(&'a self, key: &'a StateKey) -> PipelineStoreFuture<'a, Option<GroupChatRecord>>;

    /// Compare-and-swap progress. `None` creates only if absent. A successful save
    /// returns the supplied checkpoint with its incremented positive revision.
    /// Storage does not validate workflow metadata; pipeline APIs do that.
    fn save(
        &self,
        key: StateKey,
        expected_revision: Option<u64>,
        checkpoint: GroupChatCheckpoint,
    ) -> PipelineStoreFuture<'_, GroupChatRecord>;
}

/// Process-local group chat checkpoint store; not durable across process restarts.
#[derive(Default)]
pub struct InMemoryGroupChatStore {
    records: Mutex<BTreeMap<StateKey, GroupChatRecord>>,
}

impl InMemoryGroupChatStore {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            records: Mutex::new(BTreeMap::new()),
        }
    }
}

impl GroupChatStore for InMemoryGroupChatStore {
    fn load<'a>(&'a self, key: &'a StateKey) -> PipelineStoreFuture<'a, Option<GroupChatRecord>> {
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
        checkpoint: GroupChatCheckpoint,
    ) -> PipelineStoreFuture<'_, GroupChatRecord> {
        Box::pin(async move {
            let mut records = self
                .records
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let actual = records.get(&key).map(|record| record.revision);
            if actual != expected_revision {
                return Err(PipelineStoreError::new(format!(
                    "group chat revision conflict: expected {expected_revision:?}, actual {actual:?}",
                )));
            }
            let revision = actual
                .unwrap_or(0)
                .checked_add(1)
                .ok_or_else(|| PipelineStoreError::new("group chat revision overflow"))?;
            let record = GroupChatRecord {
                revision,
                checkpoint,
            };
            records.insert(key, record.clone());
            Ok(record)
        })
    }
}
