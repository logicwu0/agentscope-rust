//! Multi-round recovery. Each write replaces one revision of the entire run.

use super::{
    DelegationError, DelegationOutput, DelegationPolicy, DelegationRecord, DelegationRound,
    DelegationStop, DelegationStore, Failure, LeaderWorkerPipeline, WorkerPlan,
};
use crate::{
    Msg, PARALLEL_CHECKPOINT_VERSION, ParallelBranchCheckpoint as Branch, ParallelCheckpoint,
    ParallelError, ParallelFailure, Role, StateKey,
    pipeline::parallel::{BranchProgress, checkpoint_error},
};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

pub const DELEGATION_CHECKPOINT_VERSION: u32 = 1;

/// A validated plan and one durable dispatch marker per assignment.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct PendingRound {
    pub plan: WorkerPlan,
    pub workers: ParallelCheckpoint,
}

impl PendingRound {
    pub(super) fn new(input: &str, plan: WorkerPlan) -> Self {
        let workers = ParallelCheckpoint {
            version: PARALLEL_CHECKPOINT_VERSION,
            input: Msg::user(input),
            agent_names: plan
                .assignments
                .iter()
                .map(|task| task.worker.clone())
                .collect(),
            branches: vec![Branch::Ready; plan.assignments.len()],
        };
        Self { plan, workers }
    }
}

/// Private run state. A pending plan, a stop decision and the final answer
/// are committed separately. Completed rounds never need redispatch.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct DelegationCheckpoint {
    pub version: u32,
    pub leader_model: String,
    pub catalog: BTreeMap<String, String>,
    pub policy_id: String,
    pub input: String,
    pub max_rounds: usize,
    pub rounds: Vec<DelegationRound>,
    pub pending: Option<PendingRound>,
    pub stop: Option<DelegationStop>,
    pub message: Option<Msg>,
}

impl DelegationCheckpoint {
    fn valid_plan(&self, plan: &WorkerPlan) -> bool {
        let mut seen = BTreeSet::new();
        !plan.assignments.is_empty()
            && plan.assignments.iter().all(|task| {
                !task.task.trim().is_empty()
                    && self.catalog.contains_key(&task.worker)
                    && seen.insert(&task.worker)
            })
    }

    fn valid(&self) -> bool {
        let count = self.rounds.len();
        if self.version != DELEGATION_CHECKPOINT_VERSION
            || self.policy_id.trim().is_empty()
            || self.input.trim().is_empty()
            || self.max_rounds == 0
            || count > self.max_rounds
            || (count == 0 && self.pending.is_none())
            || self
                .catalog
                .iter()
                .any(|(name, description)| name.trim().is_empty() || description.trim().is_empty())
            || (self.stop.is_none() && self.message.is_some())
        {
            return false;
        }
        if let Some(pending) = &self.pending {
            let workers = &pending.workers;
            if self.stop.is_some()
                || count == self.max_rounds
                || !self.valid_plan(&pending.plan)
                || !workers.valid_structure()
                || workers.input.role != Role::User
                || workers.input.text_content("\n").as_ref() != Some(&self.input)
                || !pending
                    .plan
                    .assignments
                    .iter()
                    .map(|a| &a.worker)
                    .eq(&workers.agent_names)
            {
                return false;
            }
        }
        if let Some(stop) = &self.stop {
            if matches!(stop, DelegationStop::RoundLimit) != (count == self.max_rounds) {
                return false;
            }
        }
        self.rounds.iter().all(|round| {
            self.valid_plan(&round.plan)
                && round.plan.assignments.len() == round.branches.len()
                && round
                    .plan
                    .assignments
                    .iter()
                    .zip(&round.branches)
                    .enumerate()
                    .all(|(index, (task, branch))| {
                        branch.branch == index + 1
                            && branch.agent_name == task.worker
                            && LeaderWorkerPipeline::visible_answer(branch).is_ok()
                    })
        })
    }

    /// Read committed output without invoking workers, the policy or the leader.
    #[must_use]
    pub fn finished_output(&self) -> Option<DelegationOutput> {
        let message = self.message.as_ref()?;
        if !self.valid()
            || message.name != "leader"
            || message.worker_answer().is_none()
            || !message
                .content
                .iter()
                .all(|block| matches!(block, crate::ContentBlock::Text(_)))
        {
            return None;
        }
        Some(DelegationOutput {
            rounds: self.rounds.clone(),
            stop: self.stop.clone()?,
            message: message.clone(),
        })
    }
}

pub(super) type Target<'a> = (&'a dyn DelegationStore, StateKey);

pub(super) struct Progress<'a> {
    pub(super) cp: DelegationCheckpoint,
    pub(super) target: Option<Target<'a>>,
    pub(super) revision: Option<u64>,
}

impl<'a> Progress<'a> {
    pub(super) async fn load(
        team: &LeaderWorkerPipeline,
        target: Target<'a>,
        policy: &dyn DelegationPolicy,
    ) -> Result<Self, Failure> {
        let record = target
            .0
            .load(&target.1)
            .await
            .map_err(|e| Failure::Store(e.to_string()))?
            .ok_or_else(|| Failure::UnsafeResume("checkpoint does not exist".into()))?;
        let cp = record.checkpoint;
        if record.revision == 0
            || !cp.valid()
            || cp.catalog != *team.catalog
            || cp.leader_model != team.model.name()
            || policy.checkpoint_id() != Some(&cp.policy_id)
        {
            return Err(Failure::UnsafeResume(
                "invalid checkpoint or incompatible catalog, model or policy".into(),
            ));
        }
        if cp.message.is_some() {
            return Err(Failure::UnsafeResume(
                "finished; read finished_output instead".into(),
            ));
        }
        Ok(Self {
            cp,
            target: Some(target),
            revision: Some(record.revision),
        })
    }

    pub(super) async fn save(&mut self) -> Result<(), Failure> {
        if let Some((store, key)) = &self.target {
            let record = store
                .save(key.clone(), self.revision, self.cp.clone())
                .await
                .map_err(|e| Failure::Store(e.to_string()))?;
            self.revision = Some(record.revision);
        }
        Ok(())
    }

    pub(super) fn error(mut self, cause: Failure) -> DelegationError {
        if let Some(pending) = self.cp.pending {
            self.cp.rounds.push(DelegationRound {
                plan: pending.plan,
                branches: pending.workers.branch_results(),
            });
        }
        DelegationError {
            cause,
            rounds: self.cp.rounds,
        }
    }
}

impl BranchProgress for Progress<'_> {
    fn checkpoint(&self) -> &ParallelCheckpoint {
        &self.cp.pending.as_ref().expect("active round").workers
    }

    fn input(&self, index: usize) -> Msg {
        Msg::user(
            &self
                .cp
                .pending
                .as_ref()
                .expect("active round")
                .plan
                .assignments[index]
                .task,
        )
    }

    async fn commit(&mut self, index: usize, state: Branch) -> Result<(), ParallelError> {
        let (store, key) = self.target.as_ref().expect("checkpointed dispatch");
        let mut cp = self.cp.clone();
        cp.pending.as_mut().expect("active round").workers.branches[index] = state;
        let record = store
            .save(key.clone(), self.revision, cp)
            .await
            .map_err(|error| {
                checkpoint_error(
                    Some(self.checkpoint()),
                    ParallelFailure::Store(error.to_string()),
                )
            })?;
        self.revision = Some(record.revision);
        self.cp = record.checkpoint;
        Ok(())
    }
}

pub(super) fn unresolved(branch: &Branch) -> bool {
    match branch {
        Branch::InFlight | Branch::Failed(_) => true,
        Branch::Completed(reply) => reply.worker_answer().is_none(),
        Branch::Ready => false,
    }
}

impl LeaderWorkerPipeline {
    /// Record an externally verified reply for a pending branch, after checking
    /// the worker's own state and any external effects. Branches are one-based
    /// in the pending plan, pinned to a specific round by the record revision.
    /// # Errors
    /// Rejects stale revisions, incompatible runs, invalid answers, ready workers
    /// and already usable replies. No worker is invoked.
    pub async fn reconcile_rounds_checkpointed(
        &self,
        store: &dyn DelegationStore,
        key: StateKey,
        policy: &dyn DelegationPolicy,
        expected_revision: u64,
        branch: usize,
        message: Msg,
    ) -> Result<DelegationRecord, DelegationError> {
        let _guard = self.operation.try_lock().map_err(|_| Failure::Busy)?;
        let mut progress = Progress::load(self, (store, key), policy).await?;
        let pending = progress
            .cp
            .pending
            .as_mut()
            .ok_or_else(|| Failure::UnsafeResume("no pending plan".into()))?;
        let index = branch
            .checked_sub(1)
            .filter(|i| *i < pending.workers.branches.len())
            .ok_or_else(|| Failure::UnsafeResume("branch outside pending plan".into()))?;
        let eligible = unresolved(&pending.workers.branches[index]);
        if progress.revision != Some(expected_revision)
            || !eligible
            || message.name != pending.workers.agent_names[index]
            || message.worker_answer().is_none()
        {
            return Err(Failure::UnsafeResume(
                "stale revision, ineligible branch or invalid reply".into(),
            )
            .into());
        }
        pending.workers.branches[index] = Branch::Completed(message);
        progress.save().await?;
        Ok(DelegationRecord {
            revision: progress.revision.unwrap_or_default(),
            checkpoint: progress.cp,
        })
    }
}
