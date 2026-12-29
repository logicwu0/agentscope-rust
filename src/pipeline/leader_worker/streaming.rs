//! Poll-driven delegation and incremental leader synthesis.

use super::{
    LeaderWorkerError, LeaderWorkerFailure as Failure, LeaderWorkerOutput, LeaderWorkerPipeline,
    Start, WorkerPlan,
};
use crate::{
    AgentEvent, AgentInterruptToken, ChatEvent, ChatRequest, ChatResponseAccumulator,
    ModelCapability, Msg, ParallelBranchResult, ParallelEvent,
    pipeline::parallel::{checkpoint_stream, stream_branches},
};
use async_stream::{stream, try_stream};
use futures_core::Stream;
use futures_util::StreamExt;
use serde::{Deserialize, Serialize};
use std::{future::Future, pin::Pin};

/// One round of delegation. Only top-level `Finished` and `Error` are terminal.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum LeaderWorkerEvent {
    /// Entire validated plan, before dispatch.
    PlanReady {
        plan: WorkerPlan,
    },
    /// A concurrency slot was reserved. Index is one-based in plan order.
    WorkerStarted {
        branch: usize,
        agent_name: String,
    },
    /// Unmodified worker event. May contain private reasoning or tool data.
    WorkerEvent {
        branch: usize,
        agent_name: String,
        event: AgentEvent,
    },
    /// Original worker outcome, which may include a failure.
    WorkerFinished {
        result: ParallelBranchResult,
    },
    /// All worker answers were validated. The next poll starts synthesis.
    SynthesisStarted,
    /// Visible leader text only. Fragments are provisional until `Finished`.
    SynthesisDelta {
        block_id: String,
        delta: String,
    },
    Finished {
        output: LeaderWorkerOutput,
    },
    Error {
        error: LeaderWorkerError,
    },
}

/// Stream of delegation events, including one terminal event if fully consumed.
pub type LeaderWorkerEventStream<'a> = Pin<Box<dyn Stream<Item = LeaderWorkerEvent> + Send + 'a>>;

/// Lazy acquisition of the run lock shared with non-streaming delegation.
pub type LeaderWorkerStreamFuture<'a> = Pin<
    Box<dyn Future<Output = Result<LeaderWorkerEventStream<'a>, LeaderWorkerError>> + Send + 'a>,
>;

pub(super) enum Synthesis {
    Delta { block_id: String, delta: String },
    Final(Msg),
}

impl LeaderWorkerPipeline {
    /// Reserve the shared run lock. Planning starts only on the first poll,
    /// using a single non-streaming structured model response. Worker streams
    /// interleave within the concurrency bound, then the leader streams its answer.
    /// Dropping stops local polling without undoing effects or saving a checkpoint.
    /// # Errors
    /// Only `Busy` is returned here; runtime failures are terminal stream events.
    #[must_use]
    pub fn stream(&self, input: Msg) -> LeaderWorkerStreamFuture<'_> {
        Box::pin(async move {
            let guard = self.operation.try_lock().map_err(|_| Failure::Busy)?;
            Ok(self.stream_locked(Start::Plain(input), guard, self.interrupt.token()))
        })
    }

    pub(super) fn stream_locked<'a>(
        &'a self,
        start: Start<'a>,
        guard: tokio::sync::MutexGuard<'a, ()>,
        mut interrupt: AgentInterruptToken,
    ) -> LeaderWorkerEventStream<'a> {
        use LeaderWorkerEvent as Event;
        Box::pin(stream! {
            let prepared = if interrupt.is_interrupted() {
                Err(Failure::Interrupted.into())
            } else if !self.model.capabilities().supports(ModelCapability::Streaming) {
                Err(Failure::UnsupportedModel.into())
            } else {
                self.prepare_round(start, &mut interrupt).await
            };
            let (text, plan, selected, mut progress) = match prepared {
                Ok(prepared) => prepared,
                Err(error) => {
                    drop(guard);
                    yield Event::Error { error };
                    return;
                }
            };
            yield Event::PlanReady { plan: plan.clone() };
            let mut workers = match progress.as_deref_mut() {
                Some(progress) => checkpoint_stream(&selected, self.max_concurrency, progress, interrupt.clone()),
                None => stream_branches(&selected, self.max_concurrency, interrupt.clone(),
                    |i| Msg::user(&plan.assignments[i].task)),
            };
            let outcome = loop {
                let Some(event) = workers.next().await else {
                    break Err(crate::ParallelError {
                        cause: crate::ParallelFailure::AgentFailures,
                        branches: Vec::new(),
                    });
                };
                match event {
                    ParallelEvent::BranchStarted { branch, agent_name } =>
                        yield Event::WorkerStarted { branch, agent_name },
                    ParallelEvent::Agent { branch, agent_name, event } =>
                        yield Event::WorkerEvent { branch, agent_name, event },
                    ParallelEvent::BranchFinished { result } => yield Event::WorkerFinished { result },
                    ParallelEvent::Finished { output } => break Ok(output.branches),
                    ParallelEvent::Error { error } => break Err(error),
                }
            };
            drop(workers);
            let branches = match outcome {
                Ok(branches) => branches,
                Err(error) => {
                    drop(guard);
                    yield Event::Error { error: LeaderWorkerError::workers(plan, error) };
                    return;
                }
            };
            let result = match Self::synthesis_request(&text, &plan, &branches) {
                Err(cause) => Err(cause),
                Ok(request) => {
                    yield Event::SynthesisStarted;
                    let mut synthesis = Box::pin(self.stream_synthesis(request, interrupt));
                    loop {
                        match synthesis.next().await {
                            Some(Ok(Synthesis::Delta { block_id, delta })) =>
                                yield Event::SynthesisDelta { block_id, delta },
                            Some(Ok(Synthesis::Final(message))) => break Ok(message),
                            Some(Err(cause)) => break Err(cause),
                            None => break Err(Failure::InvalidSynthesis),
                        }
                    }
                }
            };
            let result = Self::finish_round(progress.as_deref(), plan, branches, result).await;
            drop(guard);
            yield match result {
                Ok(output) => Event::Finished { output },
                Err(error) => Event::Error { error },
            };
        })
    }

    pub(super) fn stream_synthesis(
        &self,
        request: ChatRequest,
        mut interrupt: AgentInterruptToken,
    ) -> impl Stream<Item = Result<Synthesis, Failure>> + Send {
        try_stream! {
            let mut events = tokio::select! {
                biased;
                () = interrupt.cancelled() => Err(Failure::Interrupted),
                result = async { self.model.stream(request).await } => result.map_err(Failure::Synthesis),
            }?;
            let mut response = ChatResponseAccumulator::new();
            while !response.is_finished() {
                let next = tokio::select! {
                    biased;
                    () = interrupt.cancelled() => Err(Failure::Interrupted),
                    next = events.next() => next.ok_or(Failure::InvalidSynthesis),
                }?;
                let event = next.map_err(Failure::Synthesis)?;
                let visible = match &event {
                    ChatEvent::Error { error } => Err(Failure::Synthesis(error.clone()))?,
                    ChatEvent::ToolCallDelta { .. } | ChatEvent::StructuredOutputDelta { .. } =>
                        Err(Failure::InvalidSynthesis)?,
                    ChatEvent::TextDelta { block_id, delta } =>
                        Some(Synthesis::Delta { block_id: block_id.clone(), delta: delta.clone() }),
                    _ => None,
                };
                response.apply(event).map_err(|_| Failure::InvalidSynthesis)?;
                if let Some(delta) = visible {
                    yield delta;
                }
            }
            let response = response.into_response().map_err(|_| Failure::InvalidSynthesis)?;
            yield Synthesis::Final(Self::final_message(&response)?);
        }
    }
}
