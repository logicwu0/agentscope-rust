//! Durable entry points for dynamic handoffs.

use super::{
    Failure, HandoffPipeline, HandoffRecord, HandoffStore, HandoffStreamFuture, PipelineError,
    PipelineFuture, Status, busy_error,
};
use crate::{Msg, StateKey};

impl HandoffPipeline {
    /// Create a new run and commit each handoff before dispatching the recipient.
    /// # Errors
    /// As for [`Self::run`], plus occupied keys, write conflicts and store failures.
    #[must_use]
    pub fn run_checkpointed<'a>(
        &'a self,
        store: &'a dyn HandoffStore,
        key: StateKey,
        entry: impl Into<String>,
        input: Msg,
    ) -> PipelineFuture<'a> {
        let entry = entry.into();
        Box::pin(async move {
            let _guard = self.operation.try_lock().map_err(|_| busy_error())?;
            let interrupt = self.interrupt.token();
            let run = self.create(store, key, entry, input).await?;
            self.execute(run, interrupt).await
        })
    }

    /// Continue only a committed Ready handoff. Completed agents are not called again.
    /// # Errors
    /// Rejects busy, missing, incompatible, in-flight or finished progress.
    /// Execution and storage failures stop without retry.
    #[must_use]
    pub fn resume_checkpointed<'a>(
        &'a self,
        store: &'a dyn HandoffStore,
        key: StateKey,
    ) -> PipelineFuture<'a> {
        Box::pin(async move {
            let _guard = self.operation.try_lock().map_err(|_| busy_error())?;
            let interrupt = self.interrupt.token();
            let run = self.load(store, key, Status::Ready).await?;
            self.execute(run, interrupt).await
        })
    }

    /// Awaiting creates a `Ready` record. `Started` follows an `InFlight` commit;
    /// `Transferred` and top-level `Finished` acknowledge the next durable boundary.
    /// Nested agent events are not acknowledgments of pipeline writes.
    /// # Errors
    /// Busy, unknown entry, occupied key or store failure during preparation.
    /// Later errors are terminal events.
    #[must_use]
    pub fn stream_checkpointed<'a>(
        &'a self,
        store: &'a dyn HandoffStore,
        key: StateKey,
        entry: impl Into<String>,
        input: Msg,
    ) -> HandoffStreamFuture<'a> {
        let entry = entry.into();
        Box::pin(async move {
            let guard = self.operation.try_lock().map_err(|_| busy_error())?;
            let interrupt = self.interrupt.token();
            let run = self.create(store, key, entry, input).await?;
            Ok(self.events(run, guard, interrupt))
        })
    }

    /// Continue a Ready checkpoint with the saved step index, input and budget.
    /// # Errors
    /// Rejects busy, missing, incompatible, in-flight or finished progress.
    /// Later errors are terminal events.
    #[must_use]
    pub fn resume_checkpointed_stream<'a>(
        &'a self,
        store: &'a dyn HandoffStore,
        key: StateKey,
    ) -> HandoffStreamFuture<'a> {
        Box::pin(async move {
            let guard = self.operation.try_lock().map_err(|_| busy_error())?;
            let interrupt = self.interrupt.token();
            let run = self.load(store, key, Status::Ready).await?;
            Ok(self.events(run, guard, interrupt))
        })
    }

    /// Commit the verified assistant reply of the active `InFlight` agent without
    /// dispatch. Resolve the agent's own state and any external effects first.
    /// A transfer becomes Ready; a direct answer becomes Finished.
    /// # Errors
    /// Rejects busy, stale or incompatible records, incorrect agent identity,
    /// invalid decisions, disallowed or over-budget transfers and store errors.
    pub async fn reconcile_checkpointed(
        &self,
        store: &dyn HandoffStore,
        key: StateKey,
        expected_revision: u64,
        reply: Msg,
    ) -> Result<HandoffRecord, PipelineError> {
        let _guard = self.operation.try_lock().map_err(|_| busy_error())?;
        let mut run = self.load(store, key, Status::InFlight).await?;
        if run.writer.as_ref().and_then(|writer| writer.revision) != Some(expected_revision) {
            return Err(run.error(Failure::UnsafeResume(
                "stale revision; inspect again".into(),
            )));
        }
        run.advance(reply).await?;
        let Some(revision) = run.writer.as_ref().and_then(|writer| writer.revision) else {
            return Err(run.error(Failure::Store("missing committed revision".into())));
        };
        Ok(HandoffRecord {
            revision,
            checkpoint: run.cp,
        })
    }
}
