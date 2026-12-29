//! Multi-round entry points share the operation lock with single-round runs.

use super::{
    DelegationError, DelegationEvent as Event, DelegationEventStream, DelegationOutput,
    DelegationPolicy, DelegationStore, DelegationStreamFuture, Failure, LeaderWorkerPipeline,
    checkpoint::{Progress, Target, unresolved},
    execution::Start,
};
use crate::{Msg, StateKey};
use futures_util::StreamExt;

async fn collect(
    mut events: DelegationEventStream<'_>,
) -> Result<DelegationOutput, DelegationError> {
    while let Some(event) = events.next().await {
        match event {
            Event::Finished { output } => return Ok(output),
            Event::Error { error } => return Err(error),
            _ => {}
        }
    }
    Err(Failure::InvalidSynthesis.into())
}

impl LeaderWorkerPipeline {
    /// Run up to `max_rounds` rounds, then synthesize once from all visible reports.
    /// At the limit no further policy call is made. Does not persist progress.
    /// # Errors
    /// Rejects invalid limits, input, decisions and concurrent operations.
    /// Stops on policy, worker or synthesis failure or interruption.
    pub async fn run_rounds(
        &self,
        input: Msg,
        policy: &dyn DelegationPolicy,
        max_rounds: usize,
    ) -> Result<DelegationOutput, DelegationError> {
        collect(
            self.start_rounds(input, policy, max_rounds, None, false)
                .await?,
        )
        .await
    }

    /// Reserve the run lock. The first poll starts planning. Dropping cancels
    /// local polling, not effects already performed by agents.
    /// # Errors
    /// Busy during preparation; runtime failures are terminal events.
    #[must_use]
    pub fn stream_rounds<'a>(
        &'a self,
        input: Msg,
        policy: &'a dyn DelegationPolicy,
        max_rounds: usize,
    ) -> DelegationStreamFuture<'a> {
        self.start_rounds(input, policy, max_rounds, None, true)
    }

    /// Commit validated plans, worker progress, completed rounds, stop and answer.
    /// # Errors
    /// As for [`Self::run_rounds`], also rejects policies without a checkpoint ID,
    /// occupied keys and store failures.
    pub async fn run_rounds_checkpointed(
        &self,
        store: &dyn DelegationStore,
        key: StateKey,
        input: Msg,
        policy: &dyn DelegationPolicy,
        max_rounds: usize,
    ) -> Result<DelegationOutput, DelegationError> {
        collect(
            self.start_rounds(input, policy, max_rounds, Some((store, key)), false)
                .await?,
        )
        .await
    }

    /// Stream a new run. Plan, worker outcome, round, stop and final events
    /// acknowledge their corresponding commits.
    /// # Errors
    /// Busy during preparation; runtime failures are terminal events.
    #[must_use]
    pub fn stream_rounds_checkpointed<'a>(
        &'a self,
        store: &'a dyn DelegationStore,
        key: StateKey,
        input: Msg,
        policy: &'a dyn DelegationPolicy,
        max_rounds: usize,
    ) -> DelegationStreamFuture<'a> {
        self.start_rounds(input, policy, max_rounds, Some((store, key)), true)
    }

    /// Continue from the saved plan, policy boundary or synthesis with the original limit.
    /// # Errors
    /// Rejects busy, missing, incompatible, finished or unresolved progress.
    /// Execution and store failures retain the available diagnostics.
    pub async fn resume_rounds_checkpointed(
        &self,
        store: &dyn DelegationStore,
        key: StateKey,
        policy: &dyn DelegationPolicy,
    ) -> Result<DelegationOutput, DelegationError> {
        collect(self.resume_rounds((store, key), policy, false).await?).await
    }

    /// Continue a saved run without replaying committed worker events.
    /// # Errors
    /// Rejects busy, missing, incompatible, finished or unresolved progress
    /// before polling. Runtime failures are terminal events.
    #[must_use]
    pub fn resume_rounds_checkpointed_stream<'a>(
        &'a self,
        store: &'a dyn DelegationStore,
        key: StateKey,
        policy: &'a dyn DelegationPolicy,
    ) -> DelegationStreamFuture<'a> {
        self.resume_rounds((store, key), policy, true)
    }

    fn start_rounds<'a>(
        &'a self,
        input: Msg,
        policy: &'a dyn DelegationPolicy,
        limit: usize,
        target: Option<Target<'a>>,
        streaming: bool,
    ) -> DelegationStreamFuture<'a> {
        Box::pin(async move {
            let guard = self.operation.try_lock().map_err(|_| Failure::Busy)?;
            Ok(self.round_events(
                Start::New(input, limit, target),
                policy,
                streaming,
                guard,
                self.interrupt.token(),
            ))
        })
    }

    fn resume_rounds<'a>(
        &'a self,
        target: Target<'a>,
        policy: &'a dyn DelegationPolicy,
        streaming: bool,
    ) -> DelegationStreamFuture<'a> {
        Box::pin(async move {
            let guard = self.operation.try_lock().map_err(|_| Failure::Busy)?;
            let interrupt = self.interrupt.token();
            let progress = Progress::load(self, target, policy).await?;
            if progress
                .cp
                .pending
                .as_ref()
                .is_some_and(|pending| pending.workers.branches.iter().any(unresolved))
            {
                return Err(progress.error(Failure::UnsafeResume(
                    "reconcile unresolved workers first".into(),
                )));
            }
            Ok(self.round_events(
                Start::Resume(Box::new(progress)),
                policy,
                streaming,
                guard,
                interrupt,
            ))
        })
    }
}
