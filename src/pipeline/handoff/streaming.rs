//! Lazy handoffs with a dispatch boundary after each validated transfer.

use super::{Failure, HandoffPipeline, Run, Status, busy_error};
use crate::{
    AgentError, AgentEvent, AgentInterruptToken, Msg, PipelineError, PipelineOutput,
    pipeline::agent_terminal,
};
use async_stream::stream;
use futures_core::Stream;
use futures_util::StreamExt;
use serde::{Deserialize, Serialize};
use std::{future::Future, pin::Pin};
use tokio::sync::MutexGuard;

/// Only top-level Finished and Error are terminal. Raw agent events and
/// completed steps can include private reasoning, tool data and metadata.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum HandoffEvent {
    Started {
        step: usize,
        agent_name: String,
    },
    Agent {
        step: usize,
        agent_name: String,
        event: AgentEvent,
    },
    /// Validated, but not yet dispatched. Step identifies the sending agent.
    Transferred {
        step: usize,
        from: String,
        to: String,
    },
    Finished {
        output: PipelineOutput,
    },
    Error {
        error: PipelineError,
    },
}

pub type HandoffEventStream<'a> = Pin<Box<dyn Stream<Item = HandoffEvent> + Send + 'a>>;
pub type HandoffStreamFuture<'a> =
    Pin<Box<dyn Future<Output = Result<HandoffEventStream<'a>, PipelineError>> + Send + 'a>>;

impl HandoffPipeline {
    /// Reserve the same lock as [`Self::run`]. Poll through the top-level
    /// terminal event. Dropping stops polling but cannot undo external effects.
    /// # Errors
    /// Unknown entry or busy during preparation. Other errors are terminal events.
    #[must_use]
    pub fn stream(&self, entry: impl Into<String>, input: Msg) -> HandoffStreamFuture<'_> {
        let entry = entry.into();
        Box::pin(async move {
            let run = self.start(entry, input)?;
            let guard = self.operation.try_lock().map_err(|_| busy_error())?;
            Ok(self.events(run, guard, self.interrupt.token()))
        })
    }

    pub(super) fn events<'a>(
        &'a self,
        mut run: Run<'a>,
        guard: MutexGuard<'a, ()>,
        mut interrupt: AgentInterruptToken,
    ) -> HandoffEventStream<'a> {
        use HandoffEvent as Event;
        Box::pin(stream! {
            let result = 'run: loop {
                if let Err(error) = run.begin(&interrupt).await {
                    break Err(error);
                }
                let step = run.cp.completed.len() + 1;
                let name = run.cp.current.clone();
                let member = &self.members[&name];
                yield Event::Started { step, agent_name: name.clone() };
                let opened = tokio::select! {
                    biased;
                    () = interrupt.cancelled() => Err(Failure::Interrupted),
                    result = async { member.agent.stream(run.cp.message.clone()).await } =>
                        result.map_err(|e| Failure::Agent(Box::new(e))),
                };
                let mut events = match opened {
                    Ok(events) => events,
                    Err(cause) => break Err(run.error(cause)),
                };
                let reply = loop {
                    let item = tokio::select! {
                        biased;
                        () = interrupt.cancelled() => break 'run Err(run.error(Failure::Interrupted)),
                        item = events.next() => item,
                    };
                    let event = match item {
                        Some(Ok(event)) => event,
                        Some(Err(error)) => break 'run Err(run.error(Failure::Agent(Box::new(error)))),
                        None => break 'run Err(run.error(Failure::Agent(Box::new(
                            AgentError::InvalidModelResponse("agent stream ended without a terminal event".into()),
                        )))),
                    };
                    if let Some(outcome) = agent_terminal(&event) {
                        drop(events);
                        yield Event::Agent { step, agent_name: name.clone(), event };
                        match outcome {
                            Ok(reply) => break reply,
                            Err(cause) => break 'run Err(run.error(cause)),
                        }
                    }
                    yield Event::Agent { step, agent_name: name.clone(), event };
                };
                if let Err(error) = run.advance(reply).await {
                    break Err(error);
                }
                if run.cp.status == Status::Finished {
                    break Ok(run.output());
                }
                yield Event::Transferred { step, from: name, to: run.cp.current.clone() };
            };
            drop(guard);
            yield match result {
                Ok(output) => Event::Finished { output },
                Err(error) => Event::Error { error },
            };
        })
    }
}
