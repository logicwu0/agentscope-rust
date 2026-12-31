use agentscope::{
    ChatEvent, ChatResponse, ContentBlock, FinishReason, HandoffEvent, HandoffMember,
    HandoffPipeline, HandoffStore, MockChatModel, Msg, PipelineCheckpointStatus as Status,
    PipelineFailure, PipelineStore, ReActAgent, StateKey, ToolExecutor, ToolRegistry,
};
use agentscope_state_sqlite::{SQLiteHandoffStore, SQLitePipelineStore};
use futures_util::StreamExt;
use serde_json::json;
use std::sync::Arc;

fn team(sender: Arc<MockChatModel>, recipient: Arc<MockChatModel>) -> HandoffPipeline {
    let agent = |name, model: Arc<MockChatModel>| {
        ReActAgent::from_shared(name, model, ToolExecutor::new(ToolRegistry::new())).unwrap()
    };
    HandoffPipeline::new(
        vec![
            HandoffMember::react(agent("triage", sender), ["billing"]),
            HandoffMember::terminal(Arc::new(agent("billing", recipient))),
        ],
        1,
    )
    .unwrap()
}

fn key() -> StateKey {
    StateKey::new("user", "invoice").unwrap()
}

#[tokio::test]
async fn reopen_at_transfer_and_continue_at_recipient_without_replaying_sender() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("handoff.db");
    let idle = Arc::new(MockChatModel::new("unused"));
    {
        let store = SQLiteHandoffStore::open(&path).await.unwrap();
        let sender = Arc::new(MockChatModel::new("a").with_stream([
            Ok(ChatEvent::ThinkingDelta {
                block_id: "r".into(),
                delta: "private thought".into(),
            }),
            Ok(ChatEvent::StructuredOutputDelta {
                block_id: "d".into(),
                schema: json!({}),
                delta: r#"{"target":"billing","message":"check invoice 42"}"#.into(),
            }),
            Ok(ChatEvent::Finished {
                reason: FinishReason::Completed,
            }),
        ]));
        let pipeline = team(sender.clone(), idle.clone());
        let mut stream = pipeline
            .stream_checkpointed(&store, key(), "triage", Msg::user("original private input"))
            .await
            .unwrap();
        while !matches!(
            stream.next().await.unwrap(),
            HandoffEvent::Transferred { .. }
        ) {}
        assert_eq!(sender.recorded_requests().len(), 1);
    }
    let store = SQLiteHandoffStore::open(&path).await.unwrap();
    let ready = store.load(&key()).await.unwrap().unwrap();
    assert_eq!(ready.revision, 3);
    assert_eq!(ready.checkpoint.status, Status::Ready);
    assert_eq!(ready.checkpoint.current, "billing");
    let recipient = Arc::new(
        MockChatModel::new("b")
            .with_response(ChatResponse::completed([ContentBlock::from("paid")])),
    );
    let pipeline = team(idle.clone(), recipient.clone());
    let result = pipeline.resume_checkpointed(&store, key()).await.unwrap();
    assert_eq!(result.message.text_content("").as_deref(), Some("paid"));
    assert_eq!(result.steps.len(), 2);
    assert!(idle.recorded_requests().is_empty());
    let requests = recipient.recorded_requests();
    assert_eq!(requests.len(), 1);
    assert_eq!(requests[0].messages, [ready.checkpoint.message]);
    assert_eq!(
        requests[0].messages[0].text_content("").as_deref(),
        Some("check invoice 42")
    );
    assert!(
        !serde_json::to_string(&requests)
            .unwrap()
            .contains("private")
    );
    let reopened = SQLiteHandoffStore::open(&path).await.unwrap();
    let finished = reopened.load(&key()).await.unwrap().unwrap();
    assert_eq!(finished.revision, 5);
    assert_eq!(finished.checkpoint.finished_output(), Some(result));
    assert!(matches!(
        pipeline
            .resume_checkpointed(&reopened, key())
            .await
            .unwrap_err()
            .cause,
        PipelineFailure::UnsafeResume(_)
    ));
    let separate = SQLitePipelineStore::open(&path).await.unwrap();
    assert!(separate.load(&key()).await.unwrap().is_none());
}

#[tokio::test]
async fn only_one_connection_can_fence_dispatch_and_uncertain_work_survives_restart() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("claims.db");
    let idle = Arc::new(MockChatModel::new("unused"));
    let first = team(idle.clone(), idle.clone());
    let second = team(idle.clone(), idle.clone());
    {
        let a = SQLiteHandoffStore::open(&path).await.unwrap();
        let b = SQLiteHandoffStore::open(&path).await.unwrap();
        let mut one = first
            .stream_checkpointed(&a, key(), "triage", Msg::user("input"))
            .await
            .unwrap();
        let mut two = second.resume_checkpointed_stream(&b, key()).await.unwrap();
        let (left, right) = tokio::join!(one.next(), two.next());
        let outcomes = [left.unwrap(), right.unwrap()];
        assert_eq!(
            outcomes
                .iter()
                .filter(|event| matches!(event, HandoffEvent::Started { .. }))
                .count(),
            1
        );
        assert_eq!(outcomes.iter().filter(|event| matches!(event,HandoffEvent::Error{error} if matches!(error.cause,PipelineFailure::Store(_)))).count(),1);
    }
    let store = SQLiteHandoffStore::open(&path).await.unwrap();
    let record = store.load(&key()).await.unwrap().unwrap();
    assert_eq!(record.checkpoint.status, Status::InFlight);
    assert!(matches!(
        second
            .resume_checkpointed(&store, key())
            .await
            .unwrap_err()
            .cause,
        PipelineFailure::UnsafeResume(_)
    ));
    let verified = first
        .reconcile_checkpointed(
            &store,
            key(),
            record.revision,
            Msg::assistant("triage", "verified"),
        )
        .await
        .unwrap();
    assert_eq!(verified.checkpoint.status, Status::Finished);
    assert!(idle.recorded_requests().is_empty());
}
