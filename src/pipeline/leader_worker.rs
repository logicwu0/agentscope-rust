//! Bounded worker execution with single-round or policy-driven delegation.

mod checkpoint;
pub use checkpoint::{
    InMemoryLeaderWorkerStore, LEADER_WORKER_CHECKPOINT_VERSION, LeaderWorkerCheckpoint,
    LeaderWorkerRecord, LeaderWorkerStore,
};
mod delegation;
pub use delegation::{
    DELEGATION_CHECKPOINT_VERSION, DelegationCheckpoint, DelegationContext, DelegationDecision,
    DelegationError, DelegationEvent, DelegationEventStream, DelegationFuture, DelegationOutput,
    DelegationPolicy, DelegationRecord, DelegationRound, DelegationStop, DelegationStore,
    DelegationStreamFuture, InMemoryDelegationStore, ModelDelegationPolicy, PendingRound,
    WorkerReport,
};
mod protocol;
mod streaming;

pub use streaming::{LeaderWorkerEvent, LeaderWorkerEventStream, LeaderWorkerStreamFuture};

use super::{
    PipelineConfigError, Stage,
    parallel::{execute_branches, run_branches},
    stages,
};
use crate::{
    Agent, AgentInterruptHandle, AgentInterruptToken, ChatModel, ChatRequest, ChatResponse,
    ModelError, Msg, ParallelBranchResult, ParallelError, ParallelFailure, Usage,
};
use checkpoint::Start;
use serde::{Deserialize, Serialize};
use std::{collections::BTreeMap, fmt, sync::Arc};
use tokio::sync::Mutex;

/// One self-contained task for an exact registered agent name.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct WorkerAssignment {
    pub worker: String,
    pub task: String,
}

/// A validated ordered subset of the registered workers.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct WorkerPlan {
    pub assignments: Vec<WorkerAssignment>,
    /// Planning call only. Synthesis usage belongs to the final message.
    pub usage: Option<Usage>,
}

/// Completed run. Branches retain original replies, possibly including private data.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct LeaderWorkerOutput {
    pub plan: WorkerPlan,
    /// One-based branch indices refer to plan order, not catalog order.
    pub branches: Vec<ParallelBranchResult>,
    /// Visible final answer from the leader, not a concatenation of replies.
    pub message: Msg,
}

/// Why the leader-worker run stopped. No failure authorizes replay.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(tag = "kind", content = "detail", rename_all = "snake_case")]
pub enum LeaderWorkerFailure {
    Busy,
    Interrupted,
    EmptyInput,
    InvalidRoundLimit,
    Policy(String),
    UnsupportedModel,
    Planning(ModelError),
    InvalidPlan,
    WorkerFailures,
    InvalidWorkerReply(String),
    Synthesis(ModelError),
    InvalidSynthesis,
    Store(String),
    UnsafeResume(String),
}

/// Ordered diagnostics, not a resumable checkpoint. Protect provider and agent errors.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct LeaderWorkerError {
    pub cause: LeaderWorkerFailure,
    pub plan: Option<WorkerPlan>,
    pub branches: Vec<ParallelBranchResult>,
}

impl From<LeaderWorkerFailure> for LeaderWorkerError {
    fn from(cause: LeaderWorkerFailure) -> Self {
        Self {
            cause,
            plan: None,
            branches: Vec::new(),
        }
    }
}

impl LeaderWorkerError {
    fn workers(plan: WorkerPlan, error: ParallelError) -> Self {
        Self {
            cause: error.cause.into(),
            plan: Some(plan),
            branches: error.branches,
        }
    }
}

impl From<ParallelFailure> for LeaderWorkerFailure {
    fn from(cause: ParallelFailure) -> Self {
        match cause {
            ParallelFailure::Interrupted => LeaderWorkerFailure::Interrupted,
            ParallelFailure::Store(message) => LeaderWorkerFailure::Store(message),
            ParallelFailure::UnsafeResume(message) => LeaderWorkerFailure::UnsafeResume(message),
            ParallelFailure::Busy => LeaderWorkerFailure::Busy,
            ParallelFailure::AgentFailures => LeaderWorkerFailure::WorkerFailures,
        }
    }
}

impl fmt::Display for LeaderWorkerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.cause.fmt(f)
    }
}

impl fmt::Display for LeaderWorkerFailure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        use LeaderWorkerFailure as Failure;
        f.write_str(match self {
            Failure::Busy => "leader-worker pipeline is busy",
            Failure::Interrupted => "leader-worker pipeline interrupted",
            Failure::EmptyInput => "leader needs nonblank visible input",
            Failure::InvalidRoundLimit => "delegation requires at least one round",
            Failure::Policy(_) => "delegation policy failed",
            Failure::UnsupportedModel => {
                "leader needs structured output and, for streaming runs, streaming support"
            }
            Failure::Planning(_) => "leader planning failed",
            Failure::InvalidPlan => "leader returned an invalid worker plan",
            Failure::WorkerFailures => "one or more workers failed",
            Failure::InvalidWorkerReply(name) => {
                return write!(f, "worker {name:?} returned no usable answer");
            }
            Failure::Synthesis(_) => "leader synthesis failed",
            Failure::InvalidSynthesis => "leader returned an invalid final answer",
            Failure::Store(reason) => return write!(f, "leader-worker checkpoint store: {reason}"),
            Failure::UnsafeResume(reason) => {
                return write!(f, "unsafe leader-worker resume: {reason}");
            }
        })
    }
}

impl std::error::Error for LeaderWorkerError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match &self.cause {
            LeaderWorkerFailure::Planning(err) | LeaderWorkerFailure::Synthesis(err) => Some(err),
            _ => None,
        }
    }
}

/// A model or policy chooses workers; the leader synthesizes their visible answers.
///
/// Catalog descriptions are trusted configuration, not authorization. Use separate
/// workers and session keys. Each worker receives only its assigned task, which may
/// include any visible user text. Its own approval and recovery policies apply.
/// Clones share an operation lock and interrupt handle. No background tasks,
/// automatic retries or combined memory are created.
#[derive(Clone)]
pub struct LeaderWorkerPipeline {
    model: Arc<dyn ChatModel>,
    workers: Arc<BTreeMap<String, Stage>>,
    catalog: Arc<BTreeMap<String, String>>,
    max_concurrency: usize,
    operation: Arc<Mutex<()>>,
    interrupt: AgentInterruptHandle,
}

impl LeaderWorkerPipeline {
    /// Creates a leader with a catalog of (worker, description) pairs.
    /// # Errors
    /// Rejects zero concurrency, empty catalogs, duplicate or blank names and blank descriptions.
    pub fn new<M: ChatModel + 'static>(
        model: M,
        workers: Vec<(Arc<dyn Agent>, String)>,
        max_concurrency: usize,
    ) -> Result<Self, PipelineConfigError> {
        Self::from_shared(Arc::new(model), workers, max_concurrency)
    }

    /// Creates a pipeline sharing the leader model.
    /// # Errors
    /// Same validation as [`Self::new`].
    pub fn from_shared(
        model: Arc<dyn ChatModel>,
        workers: Vec<(Arc<dyn Agent>, String)>,
        max_concurrency: usize,
    ) -> Result<Self, PipelineConfigError> {
        if max_concurrency == 0 {
            return Err(PipelineConfigError::ZeroConcurrency);
        }
        let (agents, descriptions): (Vec<_>, Vec<_>) = workers.into_iter().unzip();
        let mut catalog = BTreeMap::new();
        let mut workers = BTreeMap::new();
        for (stage, description) in stages(agents)?.into_iter().zip(descriptions) {
            if description.trim().is_empty() {
                return Err(PipelineConfigError::EmptyDescription(stage.name));
            }
            catalog.insert(stage.name.clone(), description);
            workers.insert(stage.name.clone(), stage);
        }
        Ok(Self {
            model,
            workers: Arc::new(workers),
            catalog: Arc::new(catalog),
            max_concurrency,
            operation: Arc::default(),
            interrupt: AgentInterruptHandle::new(),
        })
    }

    /// Cancels active work without interrupting unrelated uses of individual agents.
    #[must_use]
    pub fn interrupt_handle(&self) -> AgentInterruptHandle {
        self.interrupt.clone()
    }

    /// Plan once, run the selected workers and synthesize only after all succeed.
    /// # Errors
    /// Returns ordered outcomes on worker or synthesis failure. Inspect individual
    /// agent checkpoints before retrying work that may already have taken effect.
    pub async fn run(&self, input: Msg) -> Result<LeaderWorkerOutput, LeaderWorkerError> {
        use LeaderWorkerFailure as Failure;
        let _guard = self.operation.try_lock().map_err(|_| Failure::Busy)?;
        self.run_locked(Start::Plain(input), self.interrupt.token())
            .await
    }

    async fn run_locked(
        &self,
        start: Start<'_>,
        mut interrupt: AgentInterruptToken,
    ) -> Result<LeaderWorkerOutput, LeaderWorkerError> {
        let (text, plan, selected, mut progress) =
            self.prepare_round(start, &mut interrupt).await?;
        let workers = match progress.as_deref_mut() {
            Some(progress) => {
                execute_branches(&selected, self.max_concurrency, progress, interrupt.clone()).await
            }
            None => {
                run_branches(&selected, self.max_concurrency, interrupt.clone(), |i| {
                    Msg::user(&plan.assignments[i].task)
                })
                .await
            }
        };
        let branches = workers
            .map_err(|error| LeaderWorkerError::workers(plan.clone(), error))?
            .branches;
        let result = self
            .synthesize(&text, &plan, &branches, &mut interrupt)
            .await;
        Self::finish_round(progress.as_deref(), plan, branches, result).await
    }

    async fn finish_round(
        progress: Option<&checkpoint::Progress<'_>>,
        plan: WorkerPlan,
        branches: Vec<ParallelBranchResult>,
        mut result: Result<Msg, LeaderWorkerFailure>,
    ) -> Result<LeaderWorkerOutput, LeaderWorkerError> {
        if let (Some(progress), Ok(message)) = (progress, &result) {
            if let Err(cause) = progress.finish(message).await {
                result = Err(cause);
            }
        }
        match result {
            Ok(message) => Ok(LeaderWorkerOutput {
                plan,
                branches,
                message,
            }),
            Err(cause) => Err(LeaderWorkerError {
                cause,
                plan: Some(plan),
                branches,
            }),
        }
    }

    async fn prepare_plan(
        &self,
        input: &Msg,
        interrupt: &mut AgentInterruptToken,
    ) -> Result<(String, WorkerPlan, Vec<Stage>), LeaderWorkerFailure> {
        use LeaderWorkerFailure as Failure;
        let text = input
            .text_content("\n")
            .filter(|s| !s.trim().is_empty())
            .ok_or(Failure::EmptyInput)?;
        let request = self.plan_request(&text)?;
        let response = self.generate(request, interrupt, Failure::Planning).await?;
        let plan = self.decode_plan(&response)?;
        let selected = self.select_workers(&plan);
        Ok((text, plan, selected))
    }

    fn select_workers(&self, plan: &WorkerPlan) -> Vec<Stage> {
        plan.assignments
            .iter()
            .map(|a| self.workers[&a.worker].clone())
            .collect()
    }

    async fn generate(
        &self,
        request: ChatRequest,
        interrupt: &mut AgentInterruptToken,
        failure: fn(ModelError) -> LeaderWorkerFailure,
    ) -> Result<ChatResponse, LeaderWorkerFailure> {
        tokio::select! {
            biased;
            () = interrupt.cancelled() => Err(LeaderWorkerFailure::Interrupted),
            result = async { self.model.generate(request).await } => result.map_err(failure),
        }
    }
}

#[cfg(test)]
mod tests;
