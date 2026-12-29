use super::{
    Branch, Failure, LEADER_WORKER_CHECKPOINT_VERSION, LeaderWorkerCheckpoint, LeaderWorkerError,
    LeaderWorkerOutput, LeaderWorkerPipeline, LeaderWorkerStore, Progress,
};
use crate::{
    AgentInterruptToken, LeaderWorkerStreamFuture, Msg, PARALLEL_CHECKPOINT_VERSION,
    ParallelCheckpoint, StateKey,
};

pub(in crate::pipeline::leader_worker) enum Start<'a> {
    Plain(Msg),
    New(&'a dyn LeaderWorkerStore, StateKey, Msg),
    Resume(Box<Progress<'a>>),
}

impl LeaderWorkerPipeline {
    /// Create progress after validating the plan and before dispatching workers.
    /// # Errors
    /// Rejects an occupied key, concurrent run, store failure or execution failure.
    pub async fn run_checkpointed(
        &self,
        store: &dyn LeaderWorkerStore,
        key: StateKey,
        input: Msg,
    ) -> Result<LeaderWorkerOutput, LeaderWorkerError> {
        let _guard = self.operation.try_lock().map_err(|_| Failure::Busy)?;
        self.run_locked(Start::New(store, key, input), self.interrupt.token())
            .await
    }

    /// Reuse the saved plan and outcomes; dispatch only ready workers.
    /// # Errors
    /// In-flight work requires reconciliation. Finished records cannot be replayed.
    pub async fn resume_checkpointed(
        &self,
        store: &dyn LeaderWorkerStore,
        key: StateKey,
    ) -> Result<LeaderWorkerOutput, LeaderWorkerError> {
        let _guard = self.operation.try_lock().map_err(|_| Failure::Busy)?;
        let interrupt = self.interrupt.token();
        let start = self.resume_start(store, key).await?;
        self.run_locked(start, interrupt).await
    }

    /// First poll plans and saves progress before emitting `PlanReady`.
    /// `WorkerFinished` and `Finished` acknowledge committed outcomes.
    /// # Errors
    /// Busy during preparation; all other failures are terminal events.
    #[must_use]
    pub fn stream_checkpointed<'a>(
        &'a self,
        store: &'a dyn LeaderWorkerStore,
        key: StateKey,
        input: Msg,
    ) -> LeaderWorkerStreamFuture<'a> {
        Box::pin(async move {
            let guard = self.operation.try_lock().map_err(|_| Failure::Busy)?;
            Ok(self.stream_locked(Start::New(store, key, input), guard, self.interrupt.token()))
        })
    }

    /// Stream the remaining work without replaying committed worker events.
    /// # Errors
    /// Busy or invalid/unsafe stored progress during preparation. Execution errors
    /// appear as terminal events after polling starts.
    #[must_use]
    pub fn resume_checkpointed_stream<'a>(
        &'a self,
        store: &'a dyn LeaderWorkerStore,
        key: StateKey,
    ) -> LeaderWorkerStreamFuture<'a> {
        Box::pin(async move {
            let guard = self.operation.try_lock().map_err(|_| Failure::Busy)?;
            let interrupt = self.interrupt.token();
            let start = self.resume_start(store, key).await?;
            Ok(self.stream_locked(start, guard, interrupt))
        })
    }

    async fn resume_start<'a>(
        &self,
        store: &'a dyn LeaderWorkerStore,
        key: StateKey,
    ) -> Result<Start<'a>, LeaderWorkerError> {
        let progress = self.load_progress(store, key).await?;
        let cp = &progress.record.checkpoint;
        if cp.workers.branches.contains(&Branch::InFlight) {
            return Err(cp.error(Failure::UnsafeResume(
                "reconcile in-flight workers first".into(),
            )));
        }
        Ok(Start::Resume(Box::new(progress)))
    }

    pub(in crate::pipeline::leader_worker) async fn prepare_round<'a>(
        &self,
        start: Start<'a>,
        interrupt: &mut AgentInterruptToken,
    ) -> Result<
        (
            String,
            super::WorkerPlan,
            Vec<crate::pipeline::Stage>,
            Option<Box<Progress<'a>>>,
        ),
        LeaderWorkerError,
    > {
        let (input, save) = match start {
            Start::Plain(input) => (input, None),
            Start::New(store, key, input) => {
                if store
                    .load(&key)
                    .await
                    .map_err(|e| Failure::Store(e.to_string()))?
                    .is_some()
                {
                    return Err(
                        Failure::UnsafeResume("checkpoint exists; resume instead".into()).into(),
                    );
                }
                (input, Some((store, key)))
            }
            Start::Resume(progress) => {
                let cp = &progress.record.checkpoint;
                let text = cp
                    .workers
                    .input
                    .text_content("\n")
                    .ok_or(Failure::EmptyInput)?;
                let stages = cp
                    .workers
                    .agent_names
                    .iter()
                    .map(|name| self.workers[name].clone())
                    .collect();
                return Ok((text, cp.plan.clone(), stages, Some(progress)));
            }
        };
        let (text, plan, stages) = self.prepare_plan(&input, interrupt).await?;
        let progress = if let Some((store, key)) = save {
            let checkpoint = LeaderWorkerCheckpoint {
                version: LEADER_WORKER_CHECKPOINT_VERSION,
                leader_model: self.model.name().to_owned(),
                catalog: self.catalog.as_ref().clone(),
                plan: plan.clone(),
                workers: ParallelCheckpoint {
                    version: PARALLEL_CHECKPOINT_VERSION,
                    agent_names: stages.iter().map(|stage| stage.name.clone()).collect(),
                    input: Msg::user(&text),
                    branches: vec![Branch::Ready; stages.len()],
                },
                message: None,
            };
            let record = store
                .save(key.clone(), None, checkpoint)
                .await
                .map_err(|e| Failure::Store(e.to_string()))?;
            Some(Box::new(Progress { store, key, record }))
        } else {
            None
        };
        Ok((text, plan, stages, progress))
    }
}
