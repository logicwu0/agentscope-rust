//! Policy-driven delegation. Only visible reports cross round boundaries.

use super::{LeaderWorkerFailure as Failure, LeaderWorkerPipeline, WorkerPlan, run_branches};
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
    fn decide<'a>(&'a self, context: DelegationContext<'a>) -> DelegationFuture<'a>;
}

/// Ask the leader for structured assignments. After round one an empty list
/// means the reports suffice. The pipeline still validates every assignment.
#[derive(Clone, Copy, Debug, Default)]
pub struct ModelDelegationPolicy;

impl DelegationPolicy for ModelDelegationPolicy {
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

impl LeaderWorkerPipeline {
    /// Run up to `max_rounds` of delegation, then synthesize once from all reports.
    /// At the limit no further policy call is made. A worker may be selected once
    /// per round; its own agent memory and tool policies still apply. This method
    /// does not stream, checkpoint or retry.
    ///
    /// # Errors
    /// Rejects zero rounds, invalid input or decisions, and concurrent operations.
    /// Stops on policy, worker or synthesis failure or interruption.
    pub async fn run_rounds(
        &self,
        input: Msg,
        policy: &dyn DelegationPolicy,
        max_rounds: usize,
    ) -> Result<DelegationOutput, DelegationError> {
        let mut rounds = Vec::new();
        match self
            .collaborate(&input, policy, max_rounds, &mut rounds)
            .await
        {
            Ok((stop, message)) => Ok(DelegationOutput {
                rounds,
                stop,
                message,
            }),
            Err(cause) => Err(DelegationError { cause, rounds }),
        }
    }

    async fn collaborate(
        &self,
        input: &Msg,
        policy: &dyn DelegationPolicy,
        max_rounds: usize,
        rounds: &mut Vec<DelegationRound>,
    ) -> Result<(DelegationStop, Msg), Failure> {
        let _guard = self.operation.try_lock().map_err(|_| Failure::Busy)?;
        let mut interrupt = self.interrupt.token();
        if max_rounds == 0 {
            return Err(Failure::InvalidRoundLimit);
        }
        let input = input
            .text_content("\n")
            .filter(|s| !s.trim().is_empty())
            .ok_or(Failure::EmptyInput)?;
        let mut reports = Vec::new();
        let mut stop = DelegationStop::RoundLimit;
        for round in 1..=max_rounds {
            let context = DelegationContext {
                input: &input,
                catalog: &self.catalog,
                reports: &reports,
                round,
                max_rounds,
                leader: self.model.as_ref(),
            };
            let decision = tokio::select! {
                biased;
                () = interrupt.cancelled() => return Err(Failure::Interrupted),
                result = async { policy.decide(context).await } => result?,
            };
            let plan = match decision {
                DelegationDecision::Finish { usage } => {
                    if reports.is_empty() {
                        return Err(Failure::InvalidPlan);
                    }
                    stop = DelegationStop::Policy { usage };
                    break;
                }
                DelegationDecision::Delegate(plan) => plan,
            };
            self.validate_assignments(&plan.assignments)?;
            let selected = self.select_workers(&plan);
            let result = run_branches(&selected, self.max_concurrency, interrupt.clone(), |i| {
                Msg::user(&plan.assignments[i].task)
            })
            .await;
            let branches = match result {
                Ok(output) => output.branches,
                Err(error) => {
                    rounds.push(DelegationRound {
                        plan,
                        branches: error.branches,
                    });
                    return Err(error.cause.into());
                }
            };
            let current = DelegationRound { plan, branches };
            let visible = current.append_reports(round, &mut reports);
            rounds.push(current);
            visible?;
        }
        let request = Self::summary_request(&input, &reports);
        let response = self
            .generate(request, &mut interrupt, Failure::Synthesis)
            .await?;
        Ok((stop, Self::final_message(&response)?))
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
