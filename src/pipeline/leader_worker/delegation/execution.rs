//! A single poll-driven state machine for plain and checkpointed runs.

use super::super::streaming::Synthesis;
use super::{
    DELEGATION_CHECKPOINT_VERSION, DelegationCheckpoint, DelegationContext, DelegationDecision,
    DelegationError, DelegationOutput, DelegationPolicy, DelegationRound, DelegationStop, Failure,
    LeaderWorkerPipeline, PendingRound, WorkerPlan, WorkerReport,
    checkpoint::{Progress, Target},
};
use crate::{
    AgentEvent, AgentInterruptToken, ModelCapability, Msg, ParallelBranchResult, ParallelEvent,
    ParallelEventStream,
    pipeline::{
        Stage,
        parallel::{checkpoint_stream, execute_branches, run_branches, stream_branches},
    },
};
use async_stream::{stream, try_stream};
use futures_core::Stream;
use futures_util::StreamExt;
use serde::{Deserialize, Serialize};
use std::{future::Future, pin::Pin};
use tokio::sync::MutexGuard;

/// One-based rounds and branch indices. Nested events and raw results may
/// contain private data. Only top-level Finished and Error are terminal.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum DelegationEvent {
    /// A new plan or the current pending plan on resume.
    PlanReady {
        round: usize,
        plan: WorkerPlan,
    },
    WorkerStarted {
        round: usize,
        branch: usize,
        agent_name: String,
    },
    WorkerEvent {
        round: usize,
        branch: usize,
        agent_name: String,
        event: AgentEvent,
    },
    WorkerFinished {
        round: usize,
        result: ParallelBranchResult,
    },
    /// All visible worker answers were validated and the round is committed.
    RoundFinished {
        round: usize,
    },
    SynthesisStarted {
        stop: DelegationStop,
    },
    /// Provisional leader text. Interrupted synthesis restarts from all reports.
    SynthesisDelta {
        block_id: String,
        delta: String,
    },
    Finished {
        output: DelegationOutput,
    },
    Error {
        error: DelegationError,
    },
}

use DelegationEvent as Event;
pub type DelegationEventStream<'a> = Pin<Box<dyn Stream<Item = DelegationEvent> + Send + 'a>>;
pub type DelegationStreamFuture<'a> =
    Pin<Box<dyn Future<Output = Result<DelegationEventStream<'a>, DelegationError>> + Send + 'a>>;

pub(super) enum Start<'a> {
    New(Msg, usize, Option<Target<'a>>),
    Resume(Box<Progress<'a>>),
}

impl LeaderWorkerPipeline {
    async fn prepare_rounds<'a>(
        &self,
        start: Start<'a>,
        policy: &dyn DelegationPolicy,
    ) -> Result<Progress<'a>, Failure> {
        let (input, max_rounds, target) = match start {
            Start::Resume(progress) => return Ok(*progress),
            Start::New(input, limit, target) => (input, limit, target),
        };
        if max_rounds == 0 {
            return Err(Failure::InvalidRoundLimit);
        }
        let input = input
            .text_content("\n")
            .filter(|text| !text.trim().is_empty())
            .ok_or(Failure::EmptyInput)?;
        let mut policy_id = "";
        if let Some((store, key)) = &target {
            policy_id = policy
                .checkpoint_id()
                .filter(|id| !id.trim().is_empty())
                .ok_or_else(|| {
                    Failure::UnsafeResume("policy needs a stable checkpoint ID".into())
                })?;
            if store
                .load(key)
                .await
                .map_err(|e| Failure::Store(e.to_string()))?
                .is_some()
            {
                return Err(Failure::UnsafeResume(
                    "checkpoint exists; resume instead".into(),
                ));
            }
        }
        let cp = DelegationCheckpoint {
            version: DELEGATION_CHECKPOINT_VERSION,
            leader_model: self.model.name().to_owned(),
            catalog: self.catalog.as_ref().clone(),
            policy_id: policy_id.to_owned(),
            input,
            max_rounds,
            rounds: Vec::new(),
            pending: None,
            stop: None,
            message: None,
        };
        Ok(Progress {
            cp,
            target,
            revision: None,
        })
    }

    pub(super) fn round_events<'a>(
        &'a self,
        start: Start<'a>,
        policy: &'a dyn DelegationPolicy,
        streaming: bool,
        guard: MutexGuard<'a, ()>,
        interrupt: AgentInterruptToken,
    ) -> DelegationEventStream<'a> {
        Box::pin(stream! {
            let mut progress = match self.prepare_rounds(start, policy).await {
                Ok(progress) => progress,
                Err(cause) => {
                    drop(guard);
                    yield Event::Error { error: cause.into() };
                    return;
                }
            };
            let mut execution = Box::pin(self.drive_rounds(&mut progress, policy, streaming, interrupt));
            let failure = loop {
                match execution.next().await {
                    Some(Ok(event)) => yield event,
                    Some(Err(cause)) => break Some(cause),
                    None => break None,
                }
            };
            drop(execution);
            drop(guard);
            yield match failure {
                Some(cause) => Event::Error { error: progress.error(cause) },
                None => Event::Finished { output: DelegationOutput {
                    rounds: progress.cp.rounds,
                    stop: progress.cp.stop.expect("synthesis requires a stop decision"),
                    message: progress.cp.message.expect("synthesis completed"),
                }},
            };
        })
    }

    async fn decide_round(
        &self,
        progress: &mut Progress<'_>,
        policy: &dyn DelegationPolicy,
        reports: &[WorkerReport],
        interrupt: &mut AgentInterruptToken,
    ) -> Result<(), Failure> {
        let cp = &mut progress.cp;
        if cp.rounds.len() == cp.max_rounds {
            cp.stop = Some(DelegationStop::RoundLimit);
        } else {
            let context = DelegationContext {
                input: &cp.input,
                catalog: &self.catalog,
                reports,
                round: cp.rounds.len() + 1,
                max_rounds: cp.max_rounds,
                leader: self.model.as_ref(),
            };
            let decision = tokio::select! {
                biased;
                () = interrupt.cancelled() => return Err(Failure::Interrupted),
                result = async { policy.decide(context).await } => result?,
            };
            match decision {
                DelegationDecision::Finish { usage } => {
                    if reports.is_empty() {
                        return Err(Failure::InvalidPlan);
                    }
                    cp.stop = Some(DelegationStop::Policy { usage });
                }
                DelegationDecision::Delegate(plan) => {
                    self.validate_assignments(&plan.assignments)?;
                    cp.pending = Some(PendingRound::new(&cp.input, plan));
                }
            }
        }
        progress.save().await
    }

    fn round_workers<'a>(
        &'a self,
        progress: &'a mut Progress<'_>,
        selected: &'a [Stage],
        plan: &'a WorkerPlan,
        interrupt: AgentInterruptToken,
        streaming: bool,
    ) -> ParallelEventStream<'a> {
        let limit = self.max_concurrency;
        let input = |i: usize| Msg::user(&plan.assignments[i].task);
        if streaming {
            if progress.target.is_some() {
                return checkpoint_stream(selected, limit, progress, interrupt);
            }
            return stream_branches(selected, limit, interrupt, input);
        }
        Box::pin(stream! {
            let result = if progress.target.is_some() {
                execute_branches(selected, limit, progress, interrupt).await
            } else {
                run_branches(selected, limit, interrupt, input).await
            };
            yield match result {
                Ok(output) => ParallelEvent::Finished { output },
                Err(error) => ParallelEvent::Error { error },
            };
        })
    }

    fn drive_rounds(
        &self,
        progress: &mut Progress<'_>,
        policy: &dyn DelegationPolicy,
        streaming: bool,
        mut interrupt: AgentInterruptToken,
    ) -> impl Stream<Item = Result<Event, Failure>> + Send {
        try_stream! {
            if streaming && !self.model.capabilities().supports(ModelCapability::Streaming) {
                Err(Failure::UnsupportedModel)?;
            }
            let mut reports = Vec::new();
            for (index, completed) in progress.cp.rounds.iter().enumerate() {
                completed.append_reports(index + 1, &mut reports)?;
            }
            while progress.cp.stop.is_none() {
                if interrupt.is_interrupted() { Err(Failure::Interrupted)?; }
                if progress.cp.pending.is_none() {
                    self.decide_round(progress, policy, &reports, &mut interrupt).await?;
                }
                let Some(pending) = &progress.cp.pending else { break };
                let round = progress.cp.rounds.len() + 1;
                let plan = pending.plan.clone();
                let selected = self.select_workers(&plan);
                if streaming {
                    yield Event::PlanReady { round, plan: plan.clone() };
                }
                let mut workers = self.round_workers(progress, &selected, &plan, interrupt.clone(), streaming);
                let result = loop {
                    match workers.next().await.ok_or(Failure::WorkerFailures)? {
                        ParallelEvent::BranchStarted { branch, agent_name } =>
                            yield Event::WorkerStarted { round, branch, agent_name },
                        ParallelEvent::Agent { branch, agent_name, event } =>
                            yield Event::WorkerEvent { round, branch, agent_name, event },
                        ParallelEvent::BranchFinished { result } => yield Event::WorkerFinished { round, result },
                        ParallelEvent::Finished { output } => break Ok(output.branches),
                        ParallelEvent::Error { error } => break Err(error),
                    }
                };
                drop(workers);
                progress.cp.pending = None;
                let (branches, failure) = match result {
                    Ok(branches) => (branches, None),
                    Err(error) => (error.branches, Some(Failure::from(error.cause))),
                };
                let completed = DelegationRound { plan, branches };
                let visible = match failure {
                    Some(cause) => Err(cause),
                    None => completed.append_reports(round, &mut reports),
                };
                progress.cp.rounds.push(completed);
                visible?;
                progress.save().await?;
                if streaming { yield Event::RoundFinished { round }; }
            }
            if interrupt.is_interrupted() { Err(Failure::Interrupted)?; }
            let request = Self::summary_request(&progress.cp.input, &reports);
            let message = if streaming {
                yield Event::SynthesisStarted { stop: progress.cp.stop.clone().ok_or(Failure::InvalidPlan)? };
                let mut synthesis = Box::pin(self.stream_synthesis(request, interrupt));
                loop {
                    match synthesis.next().await.ok_or(Failure::InvalidSynthesis)?? {
                        Synthesis::Delta { block_id, delta } => yield Event::SynthesisDelta { block_id, delta },
                        Synthesis::Final(message) => break message,
                    }
                }
            } else {
                let response = self.generate(request, &mut interrupt, Failure::Synthesis).await?;
                Self::final_message(&response)?
            };
            progress.cp.message = Some(message);
            progress.save().await?;
        }
    }
}
