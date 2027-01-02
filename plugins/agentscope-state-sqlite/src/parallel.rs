//! Independent `SQLite` tables for revisioned multi-agent checkpoints.

use agentscope::{
    DelegationCheckpoint, DelegationRecord, DelegationStore, GroupChatCheckpoint, GroupChatRecord,
    GroupChatStore, HandoffCheckpoint, HandoffRecord, HandoffStore, LeaderWorkerCheckpoint,
    LeaderWorkerRecord, LeaderWorkerStore, ParallelCheckpoint, ParallelRecord, ParallelStore,
    PipelineStoreError, PipelineStoreFuture, StateKey,
};
use std::{path::Path, time::Duration};
use tokio_rusqlite::{
    Connection, Error, params,
    rusqlite::{self, OptionalExtension, TransactionBehavior},
};

// Generate the same transactional implementation for independent, fixed tables.
// Only literal namespaces are used in SQL; user/session keys remain bound parameters.
macro_rules! checkpoint_store {
    ($store:ident, $contract:ident, $record:ident, $checkpoint:ident, $namespace:literal) => {
        /// Revisioned checkpoint storage in a dedicated table.
        /// Clones share a connection; independent connections serialize revision checks
        /// and writes using immediate transactions.
        #[derive(Clone)]
        pub struct $store {
            connection: Connection,
        }

        impl $store {
            /// Opens a database and atomically initializes the checkpoint schema.
            /// # Errors
            /// Returns an error for inaccessible databases or unsupported schemas.
            pub async fn open(path: impl AsRef<Path>) -> Result<Self, PipelineStoreError> {
                let connection = Connection::open(path).await.map_err(sql_error)?;
                connection
                    .call(|db| {
                        db.busy_timeout(Duration::from_secs(5)).map_err(sql_error)?;
                        let tx = db
                            .transaction_with_behavior(TransactionBehavior::Immediate)
                            .map_err(sql_error)?;
                        tx.execute_batch(
                            concat!("CREATE TABLE IF NOT EXISTS agentscope_", $namespace, "_schema (
                                singleton INTEGER PRIMARY KEY CHECK(singleton = 1),
                                version INTEGER NOT NULL);
                             INSERT OR IGNORE INTO agentscope_", $namespace, "_schema VALUES (1, 1);"),
                        )
                        .map_err(sql_error)?;
                        let version: i64 = tx
                            .query_row(
                                concat!("SELECT version FROM agentscope_", $namespace, "_schema WHERE singleton = 1"),
                                [],
                                |row| row.get(0),
                            )
                            .map_err(sql_error)?;
                        if version != 1 {
                            return Err(PipelineStoreError::new(format!(
                                "unsupported {} schema version {version}", $namespace
                            )));
                        }
                        tx.execute_batch(
                            concat!("CREATE TABLE IF NOT EXISTS agentscope_", $namespace, "_checkpoints (
                                user_id TEXT NOT NULL, session_id TEXT NOT NULL,
                                revision INTEGER NOT NULL CHECK(revision > 0),
                                checkpoint_json TEXT NOT NULL,
                                PRIMARY KEY(user_id, session_id));"),
                        )
                        .map_err(sql_error)?;
                        tx.commit().map_err(sql_error)
                    })
                    .await
                    .map_err(worker_error)?;
                Ok(Self { connection })
            }
        }

        impl $contract for $store {
            fn load<'a>(&'a self, key: &'a StateKey) -> PipelineStoreFuture<'a, Option<$record>> {
                let key = key.clone();
                Box::pin(async move {
                    self.connection
                        .call(move |db| {
                            let row: Option<(i64, String)> = db
                                .query_row(
                                    concat!("SELECT revision, checkpoint_json FROM agentscope_", $namespace, "_checkpoints
                                     WHERE user_id = ?1 AND session_id = ?2"),
                                    params![key.user_id(), key.session_id()],
                                    |row| Ok((row.get(0)?, row.get(1)?)),
                                )
                                .optional()
                                .map_err(sql_error)?;
                            row.map(|(revision, json)| {
                                let revision = positive_revision(revision, $namespace)?;
                                let checkpoint = serde_json::from_str(&json)
                                    .map_err(|error| PipelineStoreError::new(error.to_string()))?;
                                Ok($record {
                                    revision,
                                    checkpoint,
                                })
                            })
                            .transpose()
                        })
                        .await
                        .map_err(worker_error)
                })
            }

            fn save(
                &self,
                key: StateKey,
                expected_revision: Option<u64>,
                checkpoint: $checkpoint,
            ) -> PipelineStoreFuture<'_, $record> {
                Box::pin(async move {
                    let json = serde_json::to_string(&checkpoint)
                        .map_err(|error| PipelineStoreError::new(error.to_string()))?;
                    self.connection
                        .call(move |db| {
                            let tx = db
                                .transaction_with_behavior(TransactionBehavior::Immediate)
                                .map_err(sql_error)?;
                            let actual: Option<i64> = tx
                                .query_row(
                                    concat!("SELECT revision FROM agentscope_", $namespace, "_checkpoints
                                     WHERE user_id = ?1 AND session_id = ?2"),
                                    params![key.user_id(), key.session_id()],
                                    |row| row.get(0),
                                )
                                .optional()
                                .map_err(sql_error)?;
                            let actual = actual.map(|r| positive_revision(r, $namespace)).transpose()?;
                            if actual != expected_revision {
                                return Err(PipelineStoreError::new(format!(
                                    "{} revision conflict: expected {expected_revision:?}, actual {actual:?}", $namespace
                                )));
                            }
                            let revision = actual
                                .unwrap_or(0)
                                .checked_add(1)
                                .and_then(|revision| i64::try_from(revision).ok())
                                .ok_or_else(|| PipelineStoreError::new(concat!($namespace, " revision overflow")))?;
                            tx.execute(
                                concat!("INSERT INTO agentscope_", $namespace, "_checkpoints
                                    (user_id, session_id, revision, checkpoint_json)
                                 VALUES (?1, ?2, ?3, ?4)
                                 ON CONFLICT(user_id, session_id) DO UPDATE SET
                                    revision = excluded.revision,
                                    checkpoint_json = excluded.checkpoint_json"),
                                params![key.user_id(), key.session_id(), revision, json],
                            )
                            .map_err(sql_error)?;
                            tx.commit().map_err(sql_error)?;
                            Ok($record {
                                revision: revision.unsigned_abs(),
                                checkpoint,
                            })
                        })
                        .await
                        .map_err(worker_error)
                })
            }
        }
    };
}
checkpoint_store!(
    SQLiteParallelStore,
    ParallelStore,
    ParallelRecord,
    ParallelCheckpoint,
    "parallel"
);
checkpoint_store!(
    SQLiteLeaderWorkerStore,
    LeaderWorkerStore,
    LeaderWorkerRecord,
    LeaderWorkerCheckpoint,
    "leader_worker"
);

checkpoint_store!(
    SQLiteDelegationStore,
    DelegationStore,
    DelegationRecord,
    DelegationCheckpoint,
    "delegation"
);

checkpoint_store!(
    SQLiteHandoffStore,
    HandoffStore,
    HandoffRecord,
    HandoffCheckpoint,
    "handoff"
);

checkpoint_store!(
    SQLiteGroupChatStore,
    GroupChatStore,
    GroupChatRecord,
    GroupChatCheckpoint,
    "group_chat"
);

fn positive_revision(revision: i64, namespace: &str) -> Result<u64, PipelineStoreError> {
    u64::try_from(revision)
        .ok()
        .filter(|revision| *revision > 0)
        .ok_or_else(|| PipelineStoreError::new(format!("invalid {namespace} revision")))
}

#[allow(clippy::needless_pass_by_value)]
fn sql_error(error: rusqlite::Error) -> PipelineStoreError {
    PipelineStoreError::new(error.to_string())
}

fn worker_error(error: Error<PipelineStoreError>) -> PipelineStoreError {
    match error {
        Error::Error(error) => error,
        error => PipelineStoreError::new(error.to_string()),
    }
}
