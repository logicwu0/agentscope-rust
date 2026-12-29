//! Versioned single-record progress: validated plan, worker states and final answer.

mod execution;
pub(super) use execution::Start;
mod store;

pub use store::{InMemoryLeaderWorkerStore, LeaderWorkerRecord, LeaderWorkerStore};

use super::{
    LeaderWorkerError, LeaderWorkerFailure as Failure, LeaderWorkerOutput, LeaderWorkerPipeline,
    WorkerPlan,
};
use crate::{
    Msg, ParallelBranchCheckpoint as Branch, ParallelCheckpoint, ParallelError, ParallelFailure,
    Role, StateKey,
    pipeline::parallel::{BranchProgress, checkpoint_error},
};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Persisted leader-worker checkpoint format.
pub const LEADER_WORKER_CHECKPOINT_VERSION: u32 = 1;

/// One committed plan and its outcomes. Treat the entire record as private.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct LeaderWorkerCheckpoint {
    pub version: u32,
    pub leader_model: String,
    pub catalog: BTreeMap<String, String>,
    pub plan: WorkerPlan,
    /// Plan order. The input contains the visible user request for synthesis;
    /// dispatch always uses the corresponding assignment instead.
    pub workers: ParallelCheckpoint,
    /// Present only after a successful synthesis commit.
    pub message: Option<Msg>,
}

impl LeaderWorkerCheckpoint {
    fn valid(&self) -> bool {
        self.version == LEADER_WORKER_CHECKPOINT_VERSION
            && self.workers.valid_structure()
            && self.workers.input.role == Role::User
            && self
                .workers
                .input
                .text_content("\n")
                .is_some_and(|text| !text.trim().is_empty())
            && self
                .plan
                .assignments
                .iter()
                .map(|a| &a.worker)
                .eq(&self.workers.agent_names)
            && self.plan.assignments.iter().all(|a| {
                !a.task.trim().is_empty()
                    && self
                        .catalog
                        .get(&a.worker)
                        .is_some_and(|s| !s.trim().is_empty())
            })
    }

    /// Reads a fully committed answer without invoking the leader or workers.
    #[must_use]
    pub fn finished_output(&self) -> Option<LeaderWorkerOutput> {
        let message = self.message.as_ref()?;
        if !self.valid() || message.name != "leader" || message.worker_answer().is_none() {
            return None;
        }
        let branches = self.workers.finished_result()?.ok()?.branches;
        Some(LeaderWorkerOutput {
            plan: self.plan.clone(),
            branches,
            message: message.clone(),
        })
    }

    fn error(&self, cause: Failure) -> LeaderWorkerError {
        LeaderWorkerError {
            cause,
            plan: Some(self.plan.clone()),
            branches: self.workers.branch_results(),
        }
    }
}

pub(super) struct Progress<'a> {
    store: &'a dyn LeaderWorkerStore,
    key: StateKey,
    record: LeaderWorkerRecord,
}

impl BranchProgress for Progress<'_> {
    fn checkpoint(&self) -> &ParallelCheckpoint {
        &self.record.checkpoint.workers
    }

    fn input(&self, index: usize) -> Msg {
        Msg::user(&self.record.checkpoint.plan.assignments[index].task)
    }

    async fn commit(&mut self, index: usize, state: Branch) -> Result<(), ParallelError> {
        let mut checkpoint = self.record.checkpoint.clone();
        checkpoint.workers.branches[index] = state;
        self.record = self
            .store
            .save(self.key.clone(), Some(self.record.revision), checkpoint)
            .await
            .map_err(|error| {
                checkpoint_error(
                    Some(self.checkpoint()),
                    ParallelFailure::Store(error.to_string()),
                )
            })?;
        Ok(())
    }
}

impl Progress<'_> {
    pub(super) async fn finish(&self, message: &Msg) -> Result<(), Failure> {
        let mut checkpoint = self.record.checkpoint.clone();
        checkpoint.message = Some(message.clone());
        self.store
            .save(self.key.clone(), Some(self.record.revision), checkpoint)
            .await
            .map_err(|error| Failure::Store(error.to_string()))?;
        Ok(())
    }
}

impl LeaderWorkerPipeline {
    async fn load_progress<'a>(
        &self,
        store: &'a dyn LeaderWorkerStore,
        key: StateKey,
    ) -> Result<Progress<'a>, LeaderWorkerError> {
        let record = store
            .load(&key)
            .await
            .map_err(|e| Failure::Store(e.to_string()))?
            .ok_or_else(|| Failure::UnsafeResume("checkpoint does not exist".into()))?;
        let cp = &record.checkpoint;
        if record.revision == 0
            || !cp.valid()
            || cp.leader_model != self.model.name()
            || cp.catalog != *self.catalog
            || self.validate_assignments(&cp.plan.assignments).is_err()
        {
            return Err(Failure::UnsafeResume(
                "invalid checkpoint or incompatible leader and worker catalog".into(),
            )
            .into());
        }
        if cp.message.is_some() {
            return Err(cp.error(Failure::UnsafeResume(
                "finished; read finished_output instead".into(),
            )));
        }
        Ok(Progress { store, key, record })
    }

    /// Commit one externally verified worker reply without dispatch or synthesis.
    /// Resolve the worker's own state and external effects first.
    /// # Errors
    /// Rejects stale revisions, incompatible progress, wrong identities, invalid
    /// answers, ready branches and usable completed replies. Branches are one-based.
    pub async fn reconcile_checkpointed(
        &self,
        store: &dyn LeaderWorkerStore,
        key: StateKey,
        expected_revision: u64,
        branch: usize,
        message: Msg,
    ) -> Result<LeaderWorkerRecord, LeaderWorkerError> {
        let _guard = self.operation.try_lock().map_err(|_| Failure::Busy)?;
        let mut progress = self.load_progress(store, key).await?;
        let cp = &progress.record.checkpoint;
        let Some(index) = branch
            .checked_sub(1)
            .filter(|i| *i < cp.workers.branches.len())
        else {
            return Err(cp.error(Failure::UnsafeResume("branch number outside plan".into())));
        };
        let eligible = match &cp.workers.branches[index] {
            Branch::InFlight | Branch::Failed(_) => true,
            Branch::Completed(reply) => reply.worker_answer().is_none(),
            Branch::Ready => false,
        };
        if progress.record.revision != expected_revision
            || !eligible
            || message.name != cp.workers.agent_names[index]
            || message.worker_answer().is_none()
        {
            return Err(cp.error(Failure::UnsafeResume(
                "stale revision, ineligible branch or invalid worker reply".into(),
            )));
        }
        progress
            .commit(index, Branch::Completed(message))
            .await
            .map_err(|e| LeaderWorkerError::workers(progress.record.checkpoint.plan.clone(), e))?;
        Ok(progress.record)
    }
}
