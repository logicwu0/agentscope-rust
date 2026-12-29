//! Policy-driven delegation. Only visible reports cross round boundaries.

mod api;
mod checkpoint;
mod execution;
mod store;
pub use checkpoint::{DELEGATION_CHECKPOINT_VERSION, DelegationCheckpoint, PendingRound};
pub use execution::{DelegationEvent, DelegationEventStream, DelegationStreamFuture};
pub use store::{DelegationRecord, DelegationStore, InMemoryDelegationStore};

use super::{LeaderWorkerFailure as Failure, LeaderWorkerPipeline, WorkerPlan};
use crate::{ChatModel, Msg, ParallelBranchResult, Usage};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::{collections::BTreeMap, fmt, future::Future, pin::Pin};

/// An untrusted visible answer, without the original message or its private blocks.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct WorkerReport {
    pub round: usize,
    pub worker: String,
    pub task: String,
    pub answer: String,
}

/// Read-only input to one decision. Reports are ordered by round and then plan.
pub struct DelegationContext<'a> {
    pub input: &'a str,
    pub catalog: &'a BTreeMap<String, String>,
    pub reports: &'a [WorkerReport],
    /// One-based number of the round about to be assigned.
    pub round: usize,
    pub max_rounds: usize,
    /// Available to model-driven policies; rule-based policies can ignore it.
    pub leader: &'a dyn ChatModel,
}

/// Request a nonempty round, or finish once at least one round has succeeded.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum DelegationDecision {
    Delegate(WorkerPlan),
    Finish { usage: Option<Usage> },
}

pub type DelegationFuture<'a> =
    Pin<Box<dyn Future<Output = Result<DelegationDecision, Failure>> + Send + 'a>>;

/// Choose tasks, not how to execute them. The pipeline enforces the worker
/// allowlist, concurrency, cancellation and round limit for every policy.
/// The future may be dropped on interruption. Use [`Failure::Policy`] for custom errors.
pub trait DelegationPolicy: Send + Sync {
    /// Opt into recovery with a stable ID covering the algorithm version and
    /// configuration. Decisions must be reproducible from context and safe to
    /// repeat until committed. The pipeline does not snapshot policy internals.
    fn checkpoint_id(&self) -> Option<&str> {
        None
    }

    fn decide<'a>(&'a self, context: DelegationContext<'a>) -> DelegationFuture<'a>;
}

/// Ask the leader for structured assignments. After round one an empty list
/// means the reports suffice. The pipeline still validates every assignment.
#[derive(Clone, Copy, Debug, Default)]
pub struct ModelDelegationPolicy;

impl DelegationPolicy for ModelDelegationPolicy {
    fn checkpoint_id(&self) -> Option<&str> {
        Some("agentscope/model-delegation/v1")
    }

    fn decide<'a>(&'a self, ctx: DelegationContext<'a>) -> DelegationFuture<'a> {
        Box::pin(async move {
            let follow_up = !ctx.reports.is_empty();
            let data = json!({
                "input": ctx.input, "reports": ctx.reports,
                "round": ctx.round, "max_rounds": ctx.max_rounds,
            });
            let request =
                LeaderWorkerPipeline::planning_request(ctx.leader, ctx.catalog, &data, follow_up)?;
            let response = ctx
                .leader
                .generate(request)
                .await
                .map_err(Failure::Planning)?;
            let plan = LeaderWorkerPipeline::parse_plan(&response, ctx.catalog.len())?;
            if plan.assignments.is_empty() {
                if !follow_up {
                    return Err(Failure::InvalidPlan);
                }
                Ok(DelegationDecision::Finish { usage: plan.usage })
            } else {
                Ok(DelegationDecision::Delegate(plan))
            }
        })
    }
}

/// Raw per-round diagnostics. Protect private agent messages and provider errors.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct DelegationRound {
    pub plan: WorkerPlan,
    pub branches: Vec<ParallelBranchResult>,
}

/// Why the leader moved to final synthesis.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum DelegationStop {
    /// Usage of the final decision, separate from assignment and synthesis usage.
    Policy {
        usage: Option<Usage>,
    },
    RoundLimit,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct DelegationOutput {
    pub rounds: Vec<DelegationRound>,
    pub stop: DelegationStop,
    pub message: Msg,
}

/// All dispatched rounds, including any partially completed last round.
/// These are diagnostics, not a checkpoint or permission to retry.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct DelegationError {
    pub cause: Failure,
    pub rounds: Vec<DelegationRound>,
}

impl fmt::Display for DelegationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.cause.fmt(f)
    }
}

impl std::error::Error for DelegationError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match &self.cause {
            Failure::Planning(err) | Failure::Synthesis(err) => Some(err),
            _ => None,
        }
    }
}

impl From<Failure> for DelegationError {
    fn from(cause: Failure) -> Self {
        Self {
            cause,
            rounds: Vec::new(),
        }
    }
}

impl DelegationRound {
    fn append_reports(&self, round: usize, reports: &mut Vec<WorkerReport>) -> Result<(), Failure> {
        for (task, branch) in self.plan.assignments.iter().zip(&self.branches) {
            reports.push(WorkerReport {
                round,
                worker: task.worker.clone(),
                task: task.task.clone(),
                answer: LeaderWorkerPipeline::visible_answer(branch)?,
            });
        }
        Ok(())
    }
}
