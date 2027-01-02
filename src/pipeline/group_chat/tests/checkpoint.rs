use super::*;
use GroupChatEvent as Event;
use GroupChatFailure as Failure;
use GroupChatStatus as Status;
use RoundRobinSpeakerPolicy as RoundRobin;

fn key() -> StateKey {
    StateKey::new("editor", "draft").unwrap()
}

async fn saved(store: &dyn GroupChatStore) -> GroupChatRecord {
    store.load(&key()).await.unwrap().unwrap()
}

#[tokio::test]
async fn saved_model_choice_survives_interrupt_and_policy_stop_preserves_public_answer() {
    let store = InMemoryGroupChatStore::new();
    let idle = Arc::new(MockChatModel::new("idle"));
    let reviewer = Arc::new(
        MockChatModel::new("reviewer").with_response(
            ChatResponse::completed([
                ThinkingBlock::new("SECRET").into(),
                ContentBlock::from("approved"),
            ])
            .with_metadata([("SECRET".into(), json!(true))].into_iter().collect())
            .with_usage(Usage::new(12, 2)),
        ),
    );
    let chat = group(&idle, &reviewer);
    let selector = Arc::new(
        MockChatModel::new("selector")
            .with_response(structured(json!({"speaker":"reviewer"})))
            .with_response(structured(json!({"speaker":null}))),
    );
    let policy = ModelSpeakerPolicy::from_shared(selector.clone());
    let topic = Msg::new(
        "SECRET",
        Role::User,
        [
            ThinkingBlock::new("SECRET").into(),
            ContentBlock::from("review"),
        ],
    );
    let mut events = chat
        .stream_checkpointed(&store, key(), topic, &policy, 3)
        .await
        .unwrap();
    assert_eq!(saved(&store).await.checkpoint.status, Status::Selecting);
    assert!(selector.recorded_requests().is_empty());
    assert!(matches!(
        events.next().await,
        Some(Event::SpeakerSelected { turn: 1, .. })
    ));
    chat.interrupt_handle().interrupt();
    assert!(
        matches!(events.next().await,Some(Event::Error{error}) if error.cause==Failure::Interrupted)
    );
    assert_eq!(
        saved(&store).await.checkpoint.status,
        Status::Ready {
            speaker: "reviewer".into()
        }
    );
    assert!(reviewer.recorded_requests().is_empty());
    let result = chat
        .resume_checkpointed(&store, key(), &policy)
        .await
        .unwrap();
    assert_eq!(result.stop, GroupChatStop::Policy);
    assert_eq!(result.message.usage, Some(Usage::new(12, 2)));
    assert_eq!(selector.recorded_requests().len(), 2);
    let record = saved(&store).await;
    assert_eq!(record.checkpoint.finished_output(), Some(result));
    assert!(!serde_json::to_string(&record).unwrap().contains("SECRET"));
    assert!(
        chat.resume_checkpointed(&store, key(), &policy)
            .await
            .is_err()
    );
    assert!(idle.recorded_requests().is_empty());
}

#[tokio::test]
async fn stale_stream_cannot_dispatch_after_another_runner_claims_the_choice() {
    let store = InMemoryGroupChatStore::new();
    let idle = streamed("should not run");
    let first = group(&idle, &idle);
    let mut events = first
        .stream_checkpointed(&store, key(), Msg::user("topic"), &RoundRobin, 1)
        .await
        .unwrap();
    assert!(matches!(
        events.next().await,
        Some(Event::SpeakerSelected { .. })
    ));
    let winner = Arc::new(MockChatModel::new("winner").with_response(text("won")));
    let other = group(&winner, &idle);
    assert!(matches!(
        other
            .run_checkpointed(&store, key(), Msg::user("duplicate"), &RoundRobin, 1)
            .await
            .unwrap_err()
            .cause,
        Failure::Store(_)
    ));
    let result = other
        .resume_checkpointed(&store, key(), &RoundRobin)
        .await
        .unwrap();
    assert!(
        matches!(events.next().await,Some(Event::Error{error}) if matches!(error.cause,Failure::Store(_)))
    );
    assert!(idle.recorded_requests().is_empty());
    assert_eq!(winner.recorded_requests().len(), 1);
    assert_eq!(
        saved(&store).await.checkpoint.finished_output(),
        Some(result)
    );
}

#[tokio::test]
async fn dropping_at_child_terminal_requires_verified_in_flight_reply() {
    let store = InMemoryGroupChatStore::new();
    let writer = streamed("draft");
    let reviewer = streamed("reviewed");
    let chat = group(&writer, &reviewer);
    let mut events = chat
        .stream_checkpointed(&store, key(), Msg::user("topic"), &RoundRobin, 2)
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
    let pending = saved(&store).await;
    assert_eq!(
        pending.checkpoint.status,
        Status::InFlight {
            speaker: "writer".into()
        }
    );
    assert!(pending.checkpoint.transcript.is_empty());
    assert!(matches!(
        chat.resume_checkpointed(&store, key(), &RoundRobin)
            .await
            .unwrap_err()
            .cause,
        Failure::UnsafeResume(_)
    ));
    assert!(
        chat.resume_checkpointed_stream(&store, key(), &RoundRobin)
            .await
            .is_err()
    );
    for (revision, answer) in [
        (pending.revision - 1, reply.clone()),
        (pending.revision, Msg::assistant("reviewer", "wrong")),
    ] {
        assert!(
            chat.reconcile_checkpointed(&store, key(), &RoundRobin, revision, answer)
                .await
                .is_err()
        );
        assert_eq!(saved(&store).await, pending);
    }
    let committed = chat
        .reconcile_checkpointed(&store, key(), &RoundRobin, pending.revision, reply)
        .await
        .unwrap();
    assert_eq!(committed.checkpoint.status, Status::Selecting);
    assert!(reviewer.recorded_requests().is_empty());
    let mut events = chat
        .resume_checkpointed_stream(&store, key(), &RoundRobin)
        .await
        .unwrap();
    assert!(matches!(
        events.next().await,
        Some(Event::SpeakerSelected { turn: 2, .. })
    ));
    while !matches!(events.next().await.unwrap(), Event::TurnFinished { .. }) {}
    drop(events);
    let out = saved(&store).await.checkpoint.finished_output().unwrap();
    assert_eq!(out.stop, GroupChatStop::TurnLimit);
    assert_eq!(out.transcript.len(), 2);
    assert_eq!(writer.recorded_requests().len(), 1);
    assert_eq!(
        data(&reviewer.recorded_requests()[0])["transcript"][0]["text"],
        "draft"
    );
}

#[tokio::test]
async fn validates_policy_identity_order_and_saved_state_before_dispatch() {
    let store = InMemoryGroupChatStore::new();
    let idle = Arc::new(MockChatModel::new("idle"));
    let chat = group(&idle, &idle);
    assert!(
        chat.run_checkpointed(&store, key(), Msg::user("test"), &Script, 1)
            .await
            .is_err()
    );
    assert!(store.load(&key()).await.unwrap().is_none());
    drop(
        chat.stream_checkpointed(&store, key(), Msg::user("test"), &RoundRobin, 1)
            .await
            .unwrap(),
    );
    let reordered =
        GroupChatPipeline::new(vec![member("reviewer", &idle), member("writer", &idle)]).unwrap();
    assert!(
        reordered
            .resume_checkpointed(&store, key(), &RoundRobin)
            .await
            .is_err()
    );
    let policy = ModelSpeakerPolicy::from_shared(idle.clone());
    assert!(
        chat.resume_checkpointed(&store, key(), &policy)
            .await
            .is_err()
    );
    let mut record = saved(&store).await;
    record.checkpoint.status = Status::Ready {
        speaker: "unknown".into(),
    };
    store
        .save(key(), Some(record.revision), record.checkpoint)
        .await
        .unwrap();
    assert!(
        chat.resume_checkpointed(&store, key(), &RoundRobin)
            .await
            .is_err()
    );
    assert!(idle.recorded_requests().is_empty());
}

#[tokio::test]
async fn failed_selection_resumes_as_stream_using_committed_transcript() {
    let store = InMemoryGroupChatStore::new();
    let writer = Arc::new(MockChatModel::new("writer").with_response(text("draft")));
    let reviewer = streamed("accepted");
    let chat = group(&writer, &reviewer);
    let first = ModelSpeakerPolicy::new(
        MockChatModel::new("selector")
            .with_response(structured(json!({"speaker":"writer"})))
            .with_response(structured(json!({"speaker":"unknown"}))),
    );
    let error = chat
        .run_checkpointed(&store, key(), Msg::user("review"), &first, 2)
        .await
        .unwrap_err();
    assert_eq!(error.cause, Failure::UnknownSpeaker("unknown".into()));
    let saved = saved(&store).await;
    assert_eq!(saved.checkpoint.transcript, error.transcript);
    assert_eq!(saved.checkpoint.status, Status::Selecting);
    let selector = Arc::new(
        MockChatModel::new("selector").with_response(structured(json!({"speaker":"reviewer"}))),
    );
    let next = ModelSpeakerPolicy::from_shared(selector.clone());
    let mut events = chat
        .resume_checkpointed_stream(&store, key(), &next)
        .await
        .unwrap();
    assert!(matches!(
        events.next().await,
        Some(Event::SpeakerSelected { turn: 2, .. })
    ));
    loop {
        match events.next().await.unwrap() {
            Event::Finished { output } => {
                assert_eq!(output.transcript[0].text, "draft");
                assert_eq!(output.transcript[1].text, "accepted");
                break;
            }
            Event::Error { error } => panic!("{error}"),
            _ => {}
        }
    }
    assert_eq!(writer.recorded_requests().len(), 1);
    assert_eq!(selector.recorded_requests().len(), 1);
    assert!(
        selector.recorded_requests()[0].messages[1]
            .text_content("")
            .unwrap()
            .contains("draft")
    );
}
