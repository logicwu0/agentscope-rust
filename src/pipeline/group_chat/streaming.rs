//! Lazy group discussion. Dropping the stream stops selection and dispatch.

use super::{
    Discussion, Failure, GroupChatError, GroupChatOutput, GroupChatPipeline, GroupChatTurn,
    SpeakerSelectionPolicy,
};
use crate::{AgentError, AgentEvent, Msg};
use async_stream::stream;
use futures_core::Stream;
use futures_util::StreamExt;
use serde::{Deserialize, Serialize};
use std::{future::Future, pin::Pin};
use tokio::sync::MutexGuard;

/// Only the top-level Finished and Error events end the group discussion.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum GroupChatEvent {
    /// Validated choice, before dispatch.
    SpeakerSelected {
        turn: usize,
        speaker: String,
    },
    /// Original agent-local events, potentially including private content.
    Agent {
        turn: usize,
        speaker: String,
        event: AgentEvent,
    },
    /// A validated contribution has entered the public transcript.
    TurnFinished {
        contribution: GroupChatTurn,
    },
    Finished {
        output: GroupChatOutput,
    },
    Error {
        error: GroupChatError,
    },
}

pub type GroupChatEventStream<'a> = Pin<Box<dyn Stream<Item = GroupChatEvent> + Send + 'a>>;
pub type GroupChatStreamFuture<'a> =
    Pin<Box<dyn Future<Output = Result<GroupChatEventStream<'a>, GroupChatError>> + Send + 'a>>;

impl GroupChatPipeline {
    /// Prepare without calling the policy or any agent. Poll through the top-level
    /// terminal event. Share only completed turns, not the raw nested events.
    /// # Errors
    /// Rejects busy, empty topic and zero limit. Runtime errors are terminal events.
    #[must_use]
    pub fn stream<'a>(
        &'a self,
        topic: Msg,
        policy: &'a dyn SpeakerSelectionPolicy,
        max_turns: usize,
    ) -> GroupChatStreamFuture<'a> {
        Box::pin(async move {
            let guard = self.operation.try_lock().map_err(|_| Failure::Busy)?;
            let chat = Discussion::new(&topic, max_turns, &self.names, self.interrupt.token())?;
            Ok(self.events(chat, policy, guard))
        })
    }

    pub(super) fn events<'a>(
        &'a self,
        mut chat: Discussion<'a>,
        policy: &'a dyn SpeakerSelectionPolicy,
        guard: MutexGuard<'a, ()>,
    ) -> GroupChatEventStream<'a> {
        use GroupChatEvent as Event;
        Box::pin(stream! {
            let result = 'run: loop {
                let member = match chat.select(self, policy).await {
                    Ok(Some(member)) => member,
                    Ok(None) => break chat.finish(),
                    Err(error) => break Err(error),
                };
                let speaker = &member.name;
                let turn = chat.cp.transcript.len() + 1;
                yield Event::SpeakerSelected { turn, speaker: speaker.clone() };
                if let Err(error)=chat.begin(speaker).await {break Err(error);}
                let input = chat.prompt(speaker);
                let opened = tokio::select! {
                    biased;
                    () = chat.interrupt.cancelled() => Err(Failure::Interrupted),
                    result = async { member.agent.stream(input).await } =>
                        result.map_err(|err| Failure::Agent(Box::new(err))),
                };
                let mut events = match opened {
                    Ok(events) => events,
                    Err(cause) => break Err(chat.error(cause, Some(speaker))),
                };
                let reply = loop {
                    let next = tokio::select! {
                        biased;
                        () = chat.interrupt.cancelled() =>
                            break 'run Err(chat.error(Failure::Interrupted, Some(speaker))),
                        next = events.next() => next,
                    };
                    let event = match next {
                        Some(Ok(event)) => event,
                        Some(Err(error)) => break 'run Err(chat.error(Failure::Agent(Box::new(error)), Some(speaker))),
                        None => {
                            let error = AgentError::InvalidModelResponse("agent stream ended without a terminal event".into());
                            break 'run Err(chat.error(Failure::Agent(Box::new(error)), Some(speaker)));
                        }
                    };
                    if let Some(outcome) = crate::pipeline::agent_outcome(&event) {
                        drop(events);
                        yield Event::Agent { turn, speaker: speaker.clone(), event };
                        match outcome {
                            Ok(reply) => break reply,
                            Err(err) => break 'run Err(chat.error(Failure::Agent(err), Some(speaker))),
                        }
                    }
                    yield Event::Agent { turn, speaker: speaker.clone(), event };
                };
                if let Err(error) = chat.record(speaker, &reply).await {
                    break Err(error);
                }
                yield Event::TurnFinished { contribution: chat.cp.transcript[turn-1].clone() };
                if chat.at_limit() {
                    break chat.finish();
                }
            };
            drop(guard);
            yield match result {
                Ok(output) => Event::Finished { output },
                Err(error) => Event::Error { error },
            };
        })
    }
}
