use super::*;
use crate::{
    LeaderWorkerEvent as Event, LeaderWorkerFailure as Failure, ParallelBranchCheckpoint as Branch,
};
use futures_util::StreamExt;

fn key() -> StateKey {
    StateKey::new("user", "team").unwrap()
}

fn single() -> ChatResponse {
    plan(json!({"assignments":[{"worker":"a","task":"write"}]}))
}

fn scripted() -> Arc<MockChatModel> {
    Arc::new(
        MockChatModel::new("leader")
            .with_response(single())
            .with_response(text("final"))
            .with_stream([
                Ok(ChatEvent::TextDelta {
                    block_id: "answer".into(),
                    delta: "streamed".into(),
                }),
                Ok(ChatEvent::Finished {
                    reason: FinishReason::Completed,
                }),
            ]),
    )
}

#[tokio::test]
async fn plan_is_committed_before_dispatch_and_duplicate_starts_are_rejected() {
    let store = InMemoryLeaderWorkerStore::new();
    let leader = scripted();
    let a = Arc::new(MockChatModel::new("a").with_response(text("answer")));
    let team = team(leader.clone(), a.clone(), a.clone());
    let mut stream = team
        .stream_checkpointed(&store, key(), Msg::user("original"))
        .await
        .unwrap();
    assert!(store.load(&key()).await.unwrap().is_none());
    assert!(matches!(stream.next().await, Some(Event::PlanReady { .. })));
    let record = store.load(&key()).await.unwrap().unwrap();
    assert_eq!(record.revision, 1);
    assert_eq!(record.checkpoint.workers.branches, [Branch::Ready]);
    assert!(a.recorded_requests().is_empty());
    assert_eq!(
        team.resume_checkpointed(&store, key())
            .await
            .unwrap_err()
            .cause,
        Failure::Busy
    );
    drop(stream);
    assert!(matches!(
        team.run_checkpointed(&store, key(), Msg::user("other"))
            .await
            .unwrap_err()
            .cause,
        Failure::UnsafeResume(_)
    ));
    let result = team.resume_checkpointed(&store, key()).await.unwrap();
    assert_eq!(result.message.text_content("").as_deref(), Some("final"));
    assert_eq!(a.recorded_requests().len(), 1);
    assert_eq!(leader.recorded_requests().len(), 2);
    assert_eq!(
        store
            .load(&key())
            .await
            .unwrap()
            .unwrap()
            .checkpoint
            .finished_output(),
        Some(result)
    );
    assert!(
        matches!(team.resume_checkpointed_stream(&store, key()).await, Err(e) if matches!(e.cause, Failure::UnsafeResume(_)))
    );
}

#[tokio::test]
async fn abandoned_dispatch_requires_verified_identity_and_current_revision() {
    let store = InMemoryLeaderWorkerStore::new();
    let leader = scripted();
    let unused = Arc::new(MockChatModel::new("unused"));
    let team = team(leader.clone(), unused.clone(), unused.clone());
    let mut stream = team
        .stream_checkpointed(&store, key(), Msg::user("task"))
        .await
        .unwrap();
    while !matches!(stream.next().await.unwrap(), Event::WorkerStarted { .. }) {}
    drop(stream);
    let record = store.load(&key()).await.unwrap().unwrap();
    assert_eq!(record.checkpoint.workers.branches, [Branch::InFlight]);
    assert!(matches!(
        team.resume_checkpointed(&store, key())
            .await
            .unwrap_err()
            .cause,
        Failure::UnsafeResume(_)
    ));
    assert!(
        matches!(team.resume_checkpointed_stream(&store, key()).await, Err(e) if matches!(e.cause, Failure::UnsafeResume(_)))
    );
    let verified = Msg::assistant("a", "verified");
    for (rev, branch, message) in [
        (1, 1, verified.clone()),
        (2, 0, verified.clone()),
        (2, 2, verified.clone()),
        (2, 1, Msg::assistant("b", "wrong")),
        (2, 1, Msg::assistant("a", " ")),
        (2, 1, Msg::user("wrong")),
    ] {
        assert!(
            team.reconcile_checkpointed(&store, key(), rev, branch, message)
                .await
                .is_err()
        );
    }
    let saved = team
        .reconcile_checkpointed(&store, key(), record.revision, 1, verified.clone())
        .await
        .unwrap();
    assert!(
        team.reconcile_checkpointed(&store, key(), saved.revision, 1, verified)
            .await
            .is_err()
    );
    let events = team
        .resume_checkpointed_stream(&store, key())
        .await
        .unwrap()
        .collect::<Vec<_>>()
        .await;
    assert!(matches!(
        &events[..],
        [
            Event::PlanReady { .. },
            Event::SynthesisStarted,
            Event::SynthesisDelta { .. },
            Event::Finished { .. }
        ]
    ));
    assert!(unused.recorded_requests().is_empty());
    assert_eq!(leader.recorded_requests().len(), 2);
}

#[tokio::test]
async fn failed_workers_stay_failed_until_reconciled_even_on_stream_resume() {
    let store = InMemoryLeaderWorkerStore::new();
    let leader = scripted();
    let a = Arc::new(MockChatModel::new("a").with_error(ModelError::new("offline")));
    let team = team(leader.clone(), a.clone(), a.clone());
    let failure = team
        .run_checkpointed(&store, key(), Msg::user("go"))
        .await
        .unwrap_err();
    assert_eq!(failure.cause, Failure::WorkerFailures);
    let events = team
        .resume_checkpointed_stream(&store, key())
        .await
        .unwrap()
        .collect::<Vec<_>>()
        .await;
    assert!(
        matches!(&events[..], [Event::PlanReady { .. }, Event::Error { error }] if error == &failure)
    );
    let revision = store.load(&key()).await.unwrap().unwrap().revision;
    team.reconcile_checkpointed(&store, key(), revision, 1, Msg::assistant("a", "verified"))
        .await
        .unwrap();
    let mut events = team
        .resume_checkpointed_stream(&store, key())
        .await
        .unwrap();
    while !matches!(events.next().await.unwrap(), Event::SynthesisDelta { .. }) {}
    drop(events);
    assert!(
        store
            .load(&key())
            .await
            .unwrap()
            .unwrap()
            .checkpoint
            .message
            .is_none()
    );
    let output = team.resume_checkpointed(&store, key()).await.unwrap();
    assert_eq!(output.message.text_content("").as_deref(), Some("final"));
    assert_eq!(a.recorded_requests().len(), 1);
    assert_eq!(leader.recorded_requests().len(), 3);
}

#[tokio::test]
async fn incompatible_checkpoints_do_not_start_workers_or_replan() {
    let store = InMemoryLeaderWorkerStore::new();
    let leader = scripted();
    let unused = Arc::new(MockChatModel::new("unused"));
    let team = team(leader.clone(), unused.clone(), unused.clone());
    let mut events = team
        .stream_checkpointed(&store, key(), Msg::user("go"))
        .await
        .unwrap();
    assert!(matches!(events.next().await, Some(Event::PlanReady { .. })));
    drop(events);
    let saved = store.load(&key()).await.unwrap().unwrap().checkpoint;
    for variant in 0..6 {
        let mut bad = saved.clone();
        match variant {
            0 => bad.version += 1,
            1 => bad.plan.assignments[0].worker = "b".into(),
            2 => bad.workers.branches.clear(),
            3 => bad.leader_model = "new".into(),
            4 => bad.plan.assignments[0].task = " ".into(),
            _ => bad.catalog.clear(),
        }
        let tampered = InMemoryLeaderWorkerStore::new();
        tampered.save(key(), None, bad).await.unwrap();
        assert!(matches!(
            team.resume_checkpointed(&tampered, key())
                .await
                .unwrap_err()
                .cause,
            Failure::UnsafeResume(_)
        ));
    }
    assert!(unused.recorded_requests().is_empty());
    assert_eq!(leader.recorded_requests().len(), 1);
}

struct FailingStore {
    inner: InMemoryLeaderWorkerStore,
    fail_at: u64,
}

impl LeaderWorkerStore for FailingStore {
    fn load<'a>(
        &'a self,
        key: &'a StateKey,
    ) -> PipelineStoreFuture<'a, Option<LeaderWorkerRecord>> {
        self.inner.load(key)
    }

    fn save(
        &self,
        key: StateKey,
        expected: Option<u64>,
        checkpoint: LeaderWorkerCheckpoint,
    ) -> PipelineStoreFuture<'_, LeaderWorkerRecord> {
        if expected.unwrap_or_default() + 1 == self.fail_at {
            Box::pin(async { Err(PipelineStoreError::new("write failed")) })
        } else {
            self.inner.save(key, expected, checkpoint)
        }
    }
}

#[tokio::test]
async fn failed_commits_do_not_acknowledge_unstored_progress() {
    for fail_at in 1..=4 {
        let store = FailingStore {
            inner: InMemoryLeaderWorkerStore::new(),
            fail_at,
        };
        let leader = scripted();
        let model = Arc::new(MockChatModel::new("a").with_stream([
            Ok(ChatEvent::TextDelta {
                block_id: "t".into(),
                delta: "worker".into(),
            }),
            Ok(ChatEvent::Finished {
                reason: FinishReason::Completed,
            }),
        ]));
        let team = team(leader.clone(), model.clone(), model.clone());
        let events = team
            .stream_checkpointed(&store, key(), Msg::user("go"))
            .await
            .unwrap()
            .collect::<Vec<_>>()
            .await;
        assert!(
            matches!(events.last(), Some(Event::Error { error }) if matches!(error.cause, Failure::Store(_)))
        );
        assert!(!events.iter().any(|e| matches!(e, Event::Finished { .. })));
        assert_eq!(
            events.iter().any(|e| matches!(e, Event::PlanReady { .. })),
            fail_at > 1
        );
        assert_eq!(
            events
                .iter()
                .any(|e| matches!(e, Event::WorkerStarted { .. })),
            fail_at > 2
        );
        assert_eq!(
            events
                .iter()
                .any(|e| matches!(e, Event::WorkerFinished { .. })),
            fail_at > 3
        );
        assert_eq!(model.recorded_requests().len(), usize::from(fail_at > 2));
        let last = store.load(&key()).await.unwrap();
        assert_eq!(last.as_ref().map_or(0, |r| r.revision), fail_at - 1);
        if fail_at == 3 {
            assert_eq!(
                last.unwrap().checkpoint.workers.branches,
                [Branch::InFlight]
            );
        }
    }
}

#[tokio::test]
async fn stale_resume_cannot_dispatch_a_completed_worker() {
    let store = InMemoryLeaderWorkerStore::new();
    let leader = scripted();
    let model = Arc::new(MockChatModel::new("a").with_response(text("answer")));
    let one = team(leader.clone(), model.clone(), model.clone());
    let two = team(leader, model.clone(), model.clone());
    let mut stream = one
        .stream_checkpointed(&store, key(), Msg::user("go"))
        .await
        .unwrap();
    assert!(matches!(stream.next().await, Some(Event::PlanReady { .. })));
    drop(stream);
    let stale = two.resume_checkpointed_stream(&store, key()).await.unwrap();
    one.resume_checkpointed(&store, key()).await.unwrap();
    let events = stale.collect::<Vec<_>>().await;
    assert!(
        matches!(events.last(), Some(Event::Error { error }) if matches!(error.cause, Failure::Store(_)))
    );
    assert_eq!(model.recorded_requests().len(), 1);
}
