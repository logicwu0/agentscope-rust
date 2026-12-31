use super::*;
use crate::{
    HandoffEvent as Event, PipelineCheckpointStatus as Status, PipelineFailure as Failure,
};

fn key() -> StateKey {
    StateKey::new("user", "handoff").unwrap()
}

async fn saved(store: &dyn HandoffStore) -> HandoffRecord {
    store.load(&key()).await.unwrap().unwrap()
}

async fn pause_after_transfer(pipeline: &HandoffPipeline, store: &dyn HandoffStore) {
    let mut events = pipeline
        .stream_checkpointed(store, key(), "a", Msg::user("original"))
        .await
        .unwrap();
    while !matches!(events.next().await.unwrap(), Event::Transferred { .. }) {}
}

#[tokio::test]
async fn ready_input_survives_drop_and_only_one_runner_can_dispatch() {
    let store = InMemoryHandoffStore::new();
    let (pipeline, a, b) = streaming_pair();
    let input = Msg::user("original").with_usage(Usage::new(2, 3));
    let events = pipeline
        .stream_checkpointed(&store, key(), "a", input.clone())
        .await
        .unwrap();
    let first = saved(&store).await;
    assert_eq!(first.revision, 1);
    assert_eq!(first.checkpoint.status, Status::Ready);
    assert_eq!(first.checkpoint.message, input);
    assert_eq!(
        pipeline
            .run("a", Msg::user("busy"))
            .await
            .unwrap_err()
            .cause,
        Failure::Busy
    );
    drop(events);
    assert!(
        pipeline
            .run_checkpointed(&store, key(), "a", Msg::user("duplicate"))
            .await
            .is_err()
    );
    assert_eq!(saved(&store).await, first);
    let mut events = pipeline
        .resume_checkpointed_stream(&store, key())
        .await
        .unwrap();
    let (competitor, _, _) = streaming_pair();
    let mut stale = competitor
        .resume_checkpointed_stream(&store, key())
        .await
        .unwrap();
    assert!(matches!(
        events.next().await,
        Some(Event::Started { step: 1, .. })
    ));
    assert_eq!(saved(&store).await.checkpoint.status, Status::InFlight);
    assert!(
        matches!(stale.next().await,Some(Event::Error{error}) if matches!(error.cause, Failure::Store(_)))
    );
    assert!(stale.next().await.is_none());
    assert!(a.recorded_requests().is_empty());
    while !matches!(
        events.next().await.unwrap(),
        Event::Transferred { step: 1, .. }
    ) {}
    assert_eq!(a.recorded_requests()[0].messages.last(), Some(&input));
    let ready = saved(&store).await;
    assert_eq!(ready.revision, 3);
    assert_eq!(ready.checkpoint.status, Status::Ready);
    assert_eq!(ready.checkpoint.current, "b");
    assert_eq!(ready.checkpoint.completed.len(), 1);
    assert_eq!(ready.checkpoint.message.name, "a");
    assert_eq!(
        ready.checkpoint.message.text_content("").as_deref(),
        Some("task")
    );
    drop(events);
    assert!(b.recorded_requests().is_empty());
    let mut resumed = pipeline
        .resume_checkpointed_stream(&store, key())
        .await
        .unwrap();
    assert!(
        matches!(resumed.next().await, Some(Event::Started {step:2,agent_name}) if agent_name=="b")
    );
    let Some(Event::Finished { output }) = resumed.collect::<Vec<_>>().await.pop() else {
        panic!("missing output")
    };
    assert_eq!(output.steps.len(), 2);
    let record = saved(&store).await;
    assert_eq!(record.revision, 5);
    assert_eq!(record.checkpoint.finished_output(), Some(output));
    assert_eq!(
        b.recorded_requests()[0].messages,
        [ready.checkpoint.message]
    );
    assert_eq!(a.recorded_requests().len(), 1);
    assert_eq!(b.recorded_requests().len(), 1);
    assert!(matches!(
        pipeline
            .resume_checkpointed(&store, key())
            .await
            .unwrap_err()
            .cause,
        Failure::UnsafeResume(_)
    ));
}

#[tokio::test]
async fn nested_terminal_is_not_a_commit_and_reconciliation_never_dispatches() {
    let store = InMemoryHandoffStore::new();
    let (pipeline, a, b) = streaming_pair();
    let mut events = pipeline
        .stream_checkpointed(&store, key(), "a", Msg::user("original"))
        .await
        .unwrap();
    let reply = loop {
        if let Event::Agent {
            event: AgentEvent::Finished { message, .. },
            ..
        } = events.next().await.unwrap()
        {
            break message;
        }
    };
    drop(events);
    let record = saved(&store).await;
    assert_eq!(record.checkpoint.status, Status::InFlight);
    assert!(
        matches!(pipeline.resume_checkpointed_stream(&store,key()).await,
        Err(e) if matches!(e.cause,Failure::UnsafeResume(_)))
    );
    for (revision, invalid) in [
        (record.revision - 1, reply.clone()),
        (record.revision, Msg::assistant("wrong", "reply")),
        (
            record.revision,
            Msg::new("a", Role::User, [ContentBlock::from("bad")]),
        ),
        (
            record.revision,
            transfer("unknown", "bad").into_assistant_msg("a"),
        ),
    ] {
        assert!(
            pipeline
                .reconcile_checkpointed(&store, key(), revision, invalid)
                .await
                .is_err()
        );
        assert_eq!(saved(&store).await, record);
    }
    let ready = pipeline
        .reconcile_checkpointed(&store, key(), record.revision, reply.clone())
        .await
        .unwrap();
    assert_eq!(ready.checkpoint.status, Status::Ready);
    assert_eq!(ready.checkpoint.current, "b");
    assert!(
        pipeline
            .reconcile_checkpointed(&store, key(), ready.revision, reply)
            .await
            .is_err()
    );
    assert!(b.recorded_requests().is_empty());
    b.push_response(Ok(text("verified")));
    let result = pipeline.resume_checkpointed(&store, key()).await.unwrap();
    assert_eq!(result.message.text_content("").as_deref(), Some("verified"));
    assert_eq!(a.recorded_requests().len(), 1);
    assert_eq!(b.recorded_requests().len(), 1);
}

#[tokio::test]
async fn non_streaming_failure_keeps_uncertain_step_and_budget_across_reconciliation() {
    let store = InMemoryHandoffStore::new();
    let a = Arc::new(MockChatModel::new("a").with_response(transfer("b", "verify")));
    let b = Arc::new(MockChatModel::new("b").with_error(ModelError::new("offline")));
    let pipeline = team(&a, &b, 1);
    let error = pipeline
        .run_checkpointed(&store, key(), "a", Msg::user("test"))
        .await
        .unwrap_err();
    assert!(matches!(error.cause, Failure::Agent(_)));
    assert_eq!(error.completed.len(), 1);
    let record = saved(&store).await;
    assert_eq!(record.checkpoint.current, "b");
    assert_eq!(record.checkpoint.status, Status::InFlight);
    assert!(pipeline.resume_checkpointed(&store, key()).await.is_err());
    assert!(
        pipeline
            .reconcile_checkpointed(
                &store,
                key(),
                record.revision,
                transfer("a", "too many").into_assistant_msg("b")
            )
            .await
            .is_err()
    );
    let reply = Msg::new(
        "b",
        Role::Assistant,
        [
            ThinkingBlock::new("private").into(),
            block(json!({"target":null,"message":"checked"})),
        ],
    )
    .with_usage(Usage::new(4, 2));
    let finished = pipeline
        .reconcile_checkpointed(&store, key(), record.revision, reply)
        .await
        .unwrap();
    let output = finished.checkpoint.finished_output().unwrap();
    assert_eq!(output.message.text_content("").as_deref(), Some("checked"));
    assert_eq!(output.message.content.len(), 1);
    assert_eq!(output.message.usage, Some(Usage::new(4, 2)));
    assert_eq!(a.recorded_requests().len(), 1);
    assert_eq!(b.recorded_requests().len(), 1);
}

#[tokio::test]
async fn rejects_incompatible_permissions_limit_and_tampered_trace_before_dispatch() {
    let store = InMemoryHandoffStore::new();
    let (pipeline, a, b) = streaming_pair();
    pause_after_transfer(&pipeline, &store).await;
    let changed_limit = HandoffPipeline::new(
        vec![
            HandoffMember::react(agent("a", a.clone()), ["b"]),
            terminal("b", &b),
        ],
        2,
    )
    .unwrap();
    for changed in [team(&a, &b, 1), changed_limit] {
        assert!(matches!(
            changed
                .resume_checkpointed(&store, key())
                .await
                .unwrap_err()
                .cause,
            Failure::UnsafeResume(_)
        ));
    }
    let original = saved(&store).await;
    let mut revision = original.revision;
    for edit in 0..7 {
        let mut cp = original.checkpoint.clone();
        match edit {
            0 => cp.version += 1,
            1 => cp.completed[0].step = 2,
            2 => cp.completed[0].message = Msg::assistant("a", "not a transfer"),
            3 => cp.current = "a".into(),
            4 => cp
                .message
                .content
                .push(ThinkingBlock::new("private").into()),
            5 => {
                cp.message.metadata.insert("extra".into(), json!(1));
            }
            _ => cp.message = Msg::new("a", Role::User, [ContentBlock::from("different")]),
        }
        revision = store
            .save(key(), Some(revision), cp)
            .await
            .unwrap()
            .revision;
        assert!(matches!(
            pipeline
                .resume_checkpointed(&store, key())
                .await
                .unwrap_err()
                .cause,
            Failure::UnsafeResume(_)
        ));
    }
    assert!(b.recorded_requests().is_empty());
    assert_eq!(a.recorded_requests().len(), 1);
}

#[tokio::test]
async fn interrupt_at_saved_boundary_keeps_ready_but_started_requires_verification() {
    let store = InMemoryHandoffStore::new();
    let (pipeline, _, b) = streaming_pair();
    pause_after_transfer(&pipeline, &store).await;
    let mut run = pipeline
        .resume_checkpointed_stream(&store, key())
        .await
        .unwrap();
    pipeline.interrupt_handle().interrupt();
    assert!(
        matches!(run.next().await,Some(Event::Error{error}) if error.cause==Failure::Interrupted)
    );
    assert_eq!(saved(&store).await.checkpoint.status, Status::Ready);
    let mut next = pipeline
        .resume_checkpointed_stream(&store, key())
        .await
        .unwrap();
    assert!(matches!(
        next.next().await,
        Some(Event::Started { step: 2, .. })
    ));
    drop(next);
    assert_eq!(saved(&store).await.checkpoint.status, Status::InFlight);
    assert!(matches!(
        pipeline
            .resume_checkpointed(&store, key())
            .await
            .unwrap_err()
            .cause,
        Failure::UnsafeResume(_)
    ));
    assert!(b.recorded_requests().is_empty());
}

#[tokio::test]
async fn lost_commit_does_not_publish_transfer_or_dispatch_target() {
    let store = InMemoryHandoffStore::new();
    let (pipeline, _, b) = streaming_pair();
    let mut events = pipeline
        .stream_checkpointed(&store, key(), "a", Msg::user("ask"))
        .await
        .unwrap();
    while !matches!(
        events.next().await.unwrap(),
        Event::Agent {
            event: AgentEvent::Finished { .. },
            ..
        }
    ) {}
    let marker = saved(&store).await;
    store
        .save(key(), Some(marker.revision), marker.checkpoint)
        .await
        .unwrap();
    assert!(
        matches!(events.next().await,Some(Event::Error{error}) if matches!(error.cause, Failure::Store(_)))
    );
    assert!(events.next().await.is_none());
    assert_eq!(saved(&store).await.checkpoint.status, Status::InFlight);
    assert!(b.recorded_requests().is_empty());
}

#[tokio::test]
async fn a_legitimate_revisit_preserves_the_chain_and_final_answer() {
    let store = InMemoryHandoffStore::new();
    let a = Arc::new(
        MockChatModel::new("a")
            .with_response(transfer("b", "review"))
            .with_response(ChatResponse::completed([block(
                json!({"target":null,"message":"final"}),
            )])),
    );
    let b = Arc::new(MockChatModel::new("b").with_response(transfer("a", "revise")));
    let pipeline = team(&a, &b, 2);
    let output = pipeline
        .run_checkpointed(&store, key(), "a", Msg::user("task"))
        .await
        .unwrap();
    let mut record = saved(&store).await;
    assert_eq!(record.revision, 7);
    assert_eq!(record.checkpoint.finished_output(), Some(output));
    assert_eq!(a.recorded_requests().len(), 2);
    assert_eq!(b.recorded_requests().len(), 1);
    record.checkpoint.message = Msg::assistant("a", "altered");
    assert!(record.checkpoint.finished_output().is_none());
}
