//! Opt-in durable group discussions.

use super::{
    Discussion, Failure, GroupChatError, GroupChatOutput, GroupChatPipeline, GroupChatRecord,
    GroupChatStore, GroupChatStreamFuture, SpeakerSelectionPolicy, Status,
};
use crate::{Msg, StateKey};

impl GroupChatPipeline {
    /// Start a new discussion under an unused key. Only the public discussion is saved.
    /// # Errors
    /// As for [`Self::run`], plus missing policy ID, storage errors and revision conflicts.
    pub async fn run_checkpointed(
        &self,
        store: &dyn GroupChatStore,
        key: StateKey,
        topic: Msg,
        policy: &dyn SpeakerSelectionPolicy,
        max_turns: usize,
    ) -> Result<GroupChatOutput, GroupChatError> {
        let _guard = self.operation.try_lock().map_err(|_| Failure::Busy)?;
        let chat = Discussion::new(&topic, max_turns, &self.names, self.interrupt.token())?
            .create(store, key, policy)
            .await?;
        self.execute(chat, policy).await
    }

    /// Resume at selection or dispatch the saved choice. Restore agent sessions separately.
    /// # Errors
    /// As for [`Self::run_checkpointed`], plus missing, incompatible, in-flight or finished state.
    pub async fn resume_checkpointed(
        &self,
        store: &dyn GroupChatStore,
        key: StateKey,
        policy: &dyn SpeakerSelectionPolicy,
    ) -> Result<GroupChatOutput, GroupChatError> {
        let _guard = self.operation.try_lock().map_err(|_| Failure::Busy)?;
        let chat = Discussion::load(self, store, key, policy, self.interrupt.token())
            .await?
            .resumable()?;
        self.execute(chat, policy).await
    }

    /// Reserve a fresh key before polling. `SpeakerSelected` and `TurnFinished` follow their saves.
    /// # Errors
    /// As for [`Self::stream`], plus missing policy ID, storage errors and revision conflicts.
    #[must_use]
    pub fn stream_checkpointed<'a>(
        &'a self,
        store: &'a dyn GroupChatStore,
        key: StateKey,
        topic: Msg,
        policy: &'a dyn SpeakerSelectionPolicy,
        max_turns: usize,
    ) -> GroupChatStreamFuture<'a> {
        Box::pin(async move {
            let guard = self.operation.try_lock().map_err(|_| Failure::Busy)?;
            let chat = Discussion::new(&topic, max_turns, &self.names, self.interrupt.token())?
                .create(store, key, policy)
                .await?;
            Ok(self.events(chat, policy, guard))
        })
    }

    /// Stream remaining turns only. A saved selection emits `SpeakerSelected` again.
    /// # Errors
    /// Rejects busy, storage failures and missing, incompatible, in-flight or finished records.
    #[must_use]
    pub fn resume_checkpointed_stream<'a>(
        &'a self,
        store: &'a dyn GroupChatStore,
        key: StateKey,
        policy: &'a dyn SpeakerSelectionPolicy,
    ) -> GroupChatStreamFuture<'a> {
        Box::pin(async move {
            let guard = self.operation.try_lock().map_err(|_| Failure::Busy)?;
            let chat = Discussion::load(self, store, key, policy, self.interrupt.token())
                .await?
                .resumable()?;
            Ok(self.events(chat, policy, guard))
        })
    }

    /// Commit a verified reply for an uncertain dispatch without running an agent.
    /// First stop the original runner and verify its effects. If not finished, resume separately.
    /// # Errors
    /// Rejects busy, missing, incompatible, stale or non-`InFlight` records, invalid replies
    /// and storage failures.
    pub async fn reconcile_checkpointed(
        &self,
        store: &dyn GroupChatStore,
        key: StateKey,
        policy: &dyn SpeakerSelectionPolicy,
        expected_revision: u64,
        reply: Msg,
    ) -> Result<GroupChatRecord, GroupChatError> {
        let _guard = self.operation.try_lock().map_err(|_| Failure::Busy)?;
        let mut chat = Discussion::load(self, store, key, policy, self.interrupt.token()).await?;
        if chat.revision() != Some(expected_revision) {
            return Err(Failure::UnsafeResume("stale group chat revision".into()).into());
        }
        let Status::InFlight { speaker } = chat.cp.status.clone() else {
            return Err(Failure::UnsafeResume("no in-flight speaker".into()).into());
        };
        chat.record(&speaker, &reply).await?;
        Ok(GroupChatRecord {
            revision: chat
                .revision()
                .ok_or_else(|| Failure::Store("missing saved revision".into()))?,
            checkpoint: chat.cp,
        })
    }
}
