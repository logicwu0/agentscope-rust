//! One revisioned record for the public discussion and its dispatch boundary.

use super::{
    Discussion, Failure, GroupChatError, GroupChatOutput, GroupChatPipeline, GroupChatStop,
    GroupChatStore, GroupChatTurn, SpeakerSelectionPolicy,
};
use crate::{AgentInterruptToken, ContentBlock, Msg, Role, StateKey};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

pub const GROUP_CHAT_CHECKPOINT_VERSION: u32 = 1;

/// Only Selecting and Ready can resume without external verification.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum GroupChatStatus {
    Selecting,
    Ready { speaker: String },
    InFlight { speaker: String },
    Finished { stop: GroupChatStop },
}

use GroupChatStatus as Status;

/// Saved public context, not a snapshot of agent memory or policy internals.
/// The topic and contributions may themselves be sensitive.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct GroupChatCheckpoint {
    pub version: u32,
    pub policy_id: String,
    pub participants: Vec<String>,
    pub topic: String,
    pub max_turns: usize,
    pub transcript: Vec<GroupChatTurn>,
    /// Visible last reply and its usage. No private blocks or metadata.
    pub last_message: Option<Msg>,
    pub status: GroupChatStatus,
}

impl GroupChatCheckpoint {
    fn valid(&self) -> bool {
        let count = self.transcript.len();
        let mut names = BTreeSet::new();
        if self.version != GROUP_CHAT_CHECKPOINT_VERSION
            || self.max_turns == 0
            || count > self.max_turns
            || self.topic.trim().is_empty()
            || self.policy_id.trim().is_empty()
            || self.participants.is_empty()
            || self
                .participants
                .iter()
                .any(|name| name.trim().is_empty() || !names.insert(name))
            || self.transcript.iter().enumerate().any(|(i, turn)| {
                turn.turn != i + 1 || !names.contains(&turn.speaker) || turn.text.trim().is_empty()
            })
        {
            return false;
        }
        match (&self.last_message, self.transcript.last()) {
            (None, None) => {}
            (Some(msg), Some(last))
                if msg.role == Role::Assistant
                    && msg.name == last.speaker
                    && msg.metadata.is_empty()
                    && matches!(&msg.content[..], [ContentBlock::Text(block)] if block.text == last.text) =>
                {}
            _ => return false,
        }
        match &self.status {
            Status::Selecting => count < self.max_turns,
            Status::Ready { speaker } | Status::InFlight { speaker } => {
                count < self.max_turns && names.contains(speaker)
            }
            Status::Finished {
                stop: GroupChatStop::TurnLimit,
            } => count == self.max_turns,
            Status::Finished {
                stop: GroupChatStop::Policy,
            } => count > 0 && count < self.max_turns,
        }
    }

    /// Read the committed answer and transcript without selecting or dispatching.
    #[must_use]
    pub fn finished_output(&self) -> Option<GroupChatOutput> {
        let Status::Finished { stop } = self.status else {
            return None;
        };
        if !self.valid() {
            return None;
        }
        Some(GroupChatOutput {
            topic: self.topic.clone(),
            transcript: self.transcript.clone(),
            stop,
            message: self.last_message.clone()?,
        })
    }
}

pub(super) struct Writer<'a> {
    store: &'a dyn GroupChatStore,
    key: StateKey,
    revision: Option<u64>,
}

impl<'a> Discussion<'a> {
    pub(super) async fn create(
        mut self,
        store: &'a dyn GroupChatStore,
        key: StateKey,
        policy: &dyn SpeakerSelectionPolicy,
    ) -> Result<Self, GroupChatError> {
        policy
            .checkpoint_id()
            .filter(|id| !id.trim().is_empty())
            .ok_or_else(|| Failure::UnsafeResume("policy needs a stable checkpoint ID".into()))?
            .clone_into(&mut self.cp.policy_id);
        self.writer = Some(Writer {
            store,
            key,
            revision: None,
        });
        self.save().await.map_err(|cause| self.error(cause, None))?;
        Ok(self)
    }

    pub(super) async fn load(
        group: &GroupChatPipeline,
        store: &'a dyn GroupChatStore,
        key: StateKey,
        policy: &dyn SpeakerSelectionPolicy,
        interrupt: AgentInterruptToken,
    ) -> Result<Self, GroupChatError> {
        let record = store
            .load(&key)
            .await
            .map_err(|e| Failure::Store(e.to_string()))?
            .ok_or_else(|| Failure::UnsafeResume("checkpoint does not exist".into()))?;
        let cp = record.checkpoint;
        if record.revision == 0
            || !cp.valid()
            || cp.participants != *group.names
            || policy.checkpoint_id() != Some(cp.policy_id.as_str())
        {
            return Err(Failure::UnsafeResume(
                "invalid discussion, participant order or policy ID".into(),
            )
            .into());
        }
        Ok(Self {
            cp,
            interrupt,
            writer: Some(Writer {
                store,
                key,
                revision: Some(record.revision),
            }),
        })
    }

    pub(super) fn resumable(mut self) -> Result<Self, GroupChatError> {
        match &self.cp.status {
            Status::Selecting | Status::Ready { .. } => Ok(self),
            Status::InFlight { speaker } => {
                let name = speaker.clone();
                Err(self.error(
                    Failure::UnsafeResume("reconcile the in-flight speaker first".into()),
                    Some(&name),
                ))
            }
            Status::Finished { .. } => Err(self.error(
                Failure::UnsafeResume("finished; read finished_output instead".into()),
                None,
            )),
        }
    }

    pub(super) fn revision(&self) -> Option<u64> {
        self.writer.as_ref().and_then(|writer| writer.revision)
    }

    pub(super) async fn save(&mut self) -> Result<(), Failure> {
        if let Some(writer) = &mut self.writer {
            let record = writer
                .store
                .save(writer.key.clone(), writer.revision, self.cp.clone())
                .await
                .map_err(|error| Failure::Store(error.to_string()))?;
            if record.revision <= writer.revision.unwrap_or(0) {
                return Err(Failure::Store("store did not advance revision".into()));
            }
            writer.revision = Some(record.revision);
        }
        Ok(())
    }
}
