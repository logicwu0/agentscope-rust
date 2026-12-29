use super::*;
use crate::{
    DelegationEvent as Event, LeaderWorkerFailure as Failure, ParallelBranchCheckpoint as Branch,
};
use futures_util::StreamExt;

fn key() -> StateKey {
    StateKey::new("user", "rounds").unwrap()
}

fn assign(worker: &str) -> ChatResponse {
    plan(json!({"assignments":[{"worker":worker,"task":"verify"}]}))
}

fn delta(text: &str) -> ChatEvent {
    ChatEvent::TextDelta {
        block_id: "t".into(),
        delta: text.into(),
    }
}

fn finish() -> ChatEvent {
    ChatEvent::Finished {
        reason: FinishReason::Completed,
    }
}

fn member(text: &str) -> Arc<MockChatModel> {
    Arc::new(MockChatModel::new("member").with_stream([Ok(delta(text)), Ok(finish())]))
}

async fn load(store: &dyn DelegationStore) -> DelegationRecord {
    store.load(&key()).await.unwrap().unwrap()
}

#[tokio::test]
async fn lazy_stream_emits_round_scoped_workers_and_only_visible_leader_deltas() {
    let leader = Arc::new(
        MockChatModel::new("leader")
            .with_response(assign("a"))
            .with_response(assign("b"))
            .with_stream([
                Ok(ChatEvent::ThinkingDelta {
                    block_id: "r".into(),
                    delta: "hidden".into(),
                }),
                Ok(delta("合")),
                Ok(delta("并")),
                Ok(finish()),
            ]),
    );
    let team = team(leader.clone(), member("draft"), member("review"));
    let mut events = team
        .stream_rounds(Msg::user("input"), &ModelDelegationPolicy, 2)
        .await
        .unwrap();
    assert!(leader.recorded_requests().is_empty());
    assert_eq!(
        team.run(Msg::user("busy")).await.unwrap_err().cause,
        Failure::Busy
    );
    let mut seen = Vec::new();
    let mut summary = String::new();
    loop {
        let event = events.next().await.unwrap();
        let json = serde_json::to_string(&event).unwrap();
        assert_eq!(serde_json::from_str::<Event>(&json).unwrap(), event);
        match event {
            Event::PlanReady { round, .. } => seen.push((round, "plan")),
            Event::WorkerStarted {
                round, branch: 1, ..
            } => seen.push((round, "start")),
            Event::WorkerEvent {
                round,
                branch: 1,
                event: AgentEvent::TextDelta { .. },
                ..
            } => seen.push((round, "text")),
            Event::WorkerEvent { .. } => {}
            Event::WorkerFinished { round, .. } => seen.push((round, "end")),
            Event::RoundFinished { round } => seen.push((round, "round")),
            Event::SynthesisStarted {
                stop: DelegationStop::RoundLimit,
            } => seen.push((2, "summary")),
            Event::SynthesisDelta { delta, .. } => summary.push_str(&delta),
            Event::Finished { output } => {
                assert_eq!(output.rounds.len(), 2);
                assert_eq!(output.message.text_content("").as_deref(), Some("合并"));
                break;
            }
            _ => panic!("unexpected event: {event:?}"),
        }
    }
    assert_eq!(summary, "合并");
    assert_eq!(
        seen,
        [
            (1, "plan"),
            (1, "start"),
            (1, "text"),
            (1, "end"),
            (1, "round"),
            (2, "plan"),
            (2, "start"),
            (2, "text"),
            (2, "end"),
            (2, "round"),
            (2, "summary"),
        ]
    );
    assert!(team.stream(Msg::user("released")).await.is_ok());
    assert!(events.next().await.is_none());
}

#[tokio::test]
async fn saved_stop_skips_policy_and_workers_after_interrupted_synthesis() {
    let store = InMemoryDelegationStore::new();
    let leader = Arc::new(
        MockChatModel::new("leader")
            .with_response(assign("a"))
            .with_response(plan(json!({"assignments":[]})).with_usage(Usage::new(3, 2)))
            .with_stream([Ok(delta("partial")), Ok(finish())])
            .with_response(text("fresh")),
    );
    let a = member("answer");
    let team = team(leader.clone(), a.clone(), member("unused"));
    let mut events = team
        .stream_rounds_checkpointed(&store, key(), Msg::user("task"), &ModelDelegationPolicy, 4)
        .await
        .unwrap();
    assert!(store.load(&key()).await.unwrap().is_none());
    while !matches!(events.next().await.unwrap(), Event::SynthesisDelta { .. }) {}
    drop(events);
    let saved = load(&store).await;
    assert_eq!(saved.checkpoint.rounds.len(), 1);
    assert_eq!(
        saved.checkpoint.stop,
        Some(DelegationStop::Policy {
            usage: Some(Usage::new(3, 2))
        })
    );
    assert!(saved.checkpoint.message.is_none());
    let result = team
        .resume_rounds_checkpointed(&store, key(), &ModelDelegationPolicy)
        .await
        .unwrap();
    assert_eq!(result.message.text_content("").as_deref(), Some("fresh"));
    assert_eq!(leader.recorded_requests().len(), 4);
    assert_eq!(a.recorded_requests().len(), 1);
    assert_eq!(
        load(&store).await.checkpoint.finished_output(),
        Some(result)
    );
    assert!(
        matches!(team.resume_rounds_checkpointed_stream(&store,key(), &ModelDelegationPolicy).await,
        Err(e) if matches!(e.cause,Failure::UnsafeResume(_)))
    );
}

#[tokio::test]
async fn in_flight_in_later_round_requires_verified_reply_and_current_revision() {
    let store = InMemoryDelegationStore::new();
    let leader = Arc::new(
        MockChatModel::new("leader")
            .with_response(assign("a"))
            .with_response(assign("b"))
            .with_stream([Ok(delta("done")), Ok(finish())]),
    );
    let a = member("draft");
    let b = member("unused");
    let team = team(leader.clone(), a.clone(), b.clone());
    let policy = &ModelDelegationPolicy;
    let mut events = team
        .stream_rounds_checkpointed(&store, key(), Msg::user("task"), policy, 2)
        .await
        .unwrap();
    while !matches!(
        events.next().await.unwrap(),
        Event::RoundFinished { round: 1 }
    ) {}
    drop(events);
    let first = load(&store).await;
    assert!(first.checkpoint.pending.is_none());
    let mut next = team
        .resume_rounds_checkpointed_stream(&store, key(), policy)
        .await
        .unwrap();
    assert!(matches!(
        next.next().await,
        Some(Event::PlanReady { round: 2, .. })
    ));
    assert!(matches!(
        next.next().await,
        Some(Event::WorkerStarted { round: 2, .. })
    ));
    drop(next);
    let record = load(&store).await;
    assert_eq!(
        record.checkpoint.pending.unwrap().workers.branches,
        [Branch::InFlight]
    );
    assert!(matches!(
        team.resume_rounds_checkpointed(&store, key(), policy)
            .await
            .unwrap_err()
            .cause,
        Failure::UnsafeResume(_)
    ));
    for (revision, name) in [(first.revision, "b"), (record.revision, "a")] {
        assert!(
            team.reconcile_rounds_checkpointed(
                &store,
                key(),
                policy,
                revision,
                1,
                Msg::assistant(name, "reply")
            )
            .await
            .is_err()
        );
    }
    team.reconcile_rounds_checkpointed(
        &store,
        key(),
        policy,
        record.revision,
        1,
        Msg::assistant("b", "verified"),
    )
    .await
    .unwrap();
    let mut resumed = team
        .resume_rounds_checkpointed_stream(&store, key(), policy)
        .await
        .unwrap();
    assert!(matches!(
        resumed.next().await,
        Some(Event::PlanReady { round: 2, .. })
    ));
    assert!(matches!(
        resumed.next().await,
        Some(Event::RoundFinished { round: 2 })
    ));
    let Some(Event::Finished { output }) = resumed.collect::<Vec<_>>().await.pop() else {
        panic!("no result")
    };
    assert_eq!(
        load(&store).await.checkpoint.finished_output(),
        Some(output)
    );
    assert_eq!(a.recorded_requests().len(), 1);
    assert!(b.recorded_requests().is_empty());
    let summary = leader.recorded_requests()[2].messages[1]
        .text_content("")
        .unwrap();
    assert!(summary.contains("draft") && summary.contains("verified"));
}

struct Custom(Option<&'static str>);
impl DelegationPolicy for Custom {
    fn checkpoint_id(&self) -> Option<&str> {
        self.0
    }
    fn decide<'a>(&'a self, _: DelegationContext<'a>) -> DelegationFuture<'a> {
        Box::pin(async {
            Ok(DelegationDecision::Delegate(WorkerPlan {
                assignments: vec![WorkerAssignment {
                    worker: "a".into(),
                    task: "write".into(),
                }],
                usage: None,
            }))
        })
    }
}

#[tokio::test]
async fn protects_against_policy_changes_conflicts_and_corrupted_history() {
    let store = InMemoryDelegationStore::new();
    let worker = member("draft");
    let team = team(
        Arc::new(MockChatModel::new("leader")),
        worker.clone(),
        member("b"),
    );
    let policy = &Custom(Some("editor/v1"));
    let run = |policy| team.run_rounds_checkpointed(&store, key(), Msg::user("task"), policy, 2);
    assert!(matches!(
        run(&Custom(None)).await.unwrap_err().cause,
        Failure::UnsafeResume(_)
    ));
    let mut events = team
        .stream_rounds_checkpointed(&store, key(), Msg::user("task"), policy, 2)
        .await
        .unwrap();
    while !matches!(
        events.next().await.unwrap(),
        Event::PlanReady { round: 2, .. }
    ) {}
    drop(events);
    assert!(matches!(
        run(policy).await.unwrap_err().cause,
        Failure::UnsafeResume(_)
    ));
    assert!(matches!(
        team.resume_rounds_checkpointed(&store, key(), &Custom(Some("editor/v2")))
            .await
            .unwrap_err()
            .cause,
        Failure::UnsafeResume(_)
    ));
    let mut record = load(&store).await;
    record.checkpoint.rounds[0].branches[0].agent_name = "b".into();
    store
        .save(key(), Some(record.revision), record.checkpoint.clone())
        .await
        .unwrap();
    assert!(
        store
            .save(key(), Some(record.revision), record.checkpoint)
            .await
            .is_err()
    );
    assert!(matches!(
        team.resume_rounds_checkpointed(&store, key(), policy)
            .await
            .unwrap_err()
            .cause,
        Failure::UnsafeResume(_)
    ));
    assert_eq!(worker.recorded_requests().len(), 1);
}

#[tokio::test]
async fn stale_runner_cannot_dispatch_or_emit_false_completion() {
    let store = InMemoryDelegationStore::new();
    let a = member("unused");
    let leader = Arc::new(MockChatModel::new("leader").with_response(assign("a")));
    let team = team(leader.clone(), a.clone(), a.clone());
    let mut events = team
        .stream_rounds_checkpointed(&store, key(), Msg::user("task"), &ModelDelegationPolicy, 2)
        .await
        .unwrap();
    assert!(matches!(
        events.next().await,
        Some(Event::PlanReady { round: 1, .. })
    ));
    let saved = load(&store).await;
    store
        .save(key(), Some(saved.revision), saved.checkpoint)
        .await
        .unwrap();
    assert!(
        matches!(events.next().await, Some(Event::Error { error }) if matches!(error.cause, Failure::Store(_)))
    );
    assert!(events.next().await.is_none());
    assert!(a.recorded_requests().is_empty());
    assert_eq!(leader.recorded_requests().len(), 1);
    assert_eq!(
        load(&store)
            .await
            .checkpoint
            .pending
            .unwrap()
            .workers
            .branches,
        [Branch::Ready]
    );
}

#[tokio::test]
async fn failed_non_streaming_round_can_be_reconciled_and_streamed_without_replay() {
    let store = InMemoryDelegationStore::new();
    let a = Arc::new(MockChatModel::new("a").with_error(ModelError::new("offline")));
    let leader = Arc::new(
        MockChatModel::new("leader")
            .with_response(assign("a"))
            .with_stream([Ok(delta("done")), Ok(finish())]),
    );
    let team = team(leader, a.clone(), member("b"));
    let policy = &ModelDelegationPolicy;
    let error = team
        .run_rounds_checkpointed(&store, key(), Msg::user("x"), policy, 1)
        .await
        .unwrap_err();
    assert_eq!(error.cause, Failure::WorkerFailures);
    assert_eq!(error.rounds.len(), 1);
    assert!(
        matches!(team.resume_rounds_checkpointed_stream(&store,key(),policy).await,
        Err(e) if matches!(e.cause,Failure::UnsafeResume(_)))
    );
    let revision = load(&store).await.revision;
    team.reconcile_rounds_checkpointed(
        &store,
        key(),
        policy,
        revision,
        1,
        Msg::assistant("a", "verified"),
    )
    .await
    .unwrap();
    let events = team
        .resume_rounds_checkpointed_stream(&store, key(), policy)
        .await
        .unwrap()
        .collect::<Vec<_>>()
        .await;
    assert!(matches!(
        &events[..],
        [
            Event::PlanReady { .. },
            Event::RoundFinished { .. },
            Event::SynthesisStarted {
                stop: DelegationStop::RoundLimit
            },
            Event::SynthesisDelta { .. },
            Event::Finished { .. }
        ]
    ));
    assert_eq!(a.recorded_requests().len(), 1);
}

#[tokio::test]
async fn interrupt_after_round_boundary_stops_before_deciding_again() {
    let store = InMemoryDelegationStore::new();
    let leader = Arc::new(
        MockChatModel::new("leader")
            .with_response(assign("a"))
            .with_response(assign("b"))
            .with_response(text("done")),
    );
    let a = member("first");
    let b = Arc::new(MockChatModel::new("b").with_response(text("second")));
    let team = team(leader.clone(), a.clone(), b.clone());
    let policy = &ModelDelegationPolicy;
    let mut events = team
        .stream_rounds_checkpointed(&store, key(), Msg::user("input"), policy, 2)
        .await
        .unwrap();
    while !matches!(
        events.next().await.unwrap(),
        Event::RoundFinished { round: 1 }
    ) {}
    team.interrupt_handle().interrupt();
    assert!(
        matches!(events.next().await, Some(Event::Error{error}) if error.cause == Failure::Interrupted && error.rounds.len() == 1)
    );
    assert_eq!(leader.recorded_requests().len(), 1);
    let out = team
        .resume_rounds_checkpointed(&store, key(), policy)
        .await
        .unwrap();
    assert_eq!(out.rounds.len(), 2);
    assert_eq!(a.recorded_requests().len(), 1);
    assert_eq!(b.recorded_requests().len(), 1);
    assert!(
        leader.recorded_requests()[1].messages[1]
            .text_content("")
            .unwrap()
            .contains("first")
    );
}
