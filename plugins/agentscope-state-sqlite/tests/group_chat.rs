use agentscope::{
    ChatEvent, ChatResponse, ContentBlock, FinishReason, GroupChatEvent, GroupChatPipeline,
    GroupChatStatus, GroupChatStore, HandoffStore, MockChatModel, Msg, ReActAgent,
    RoundRobinSpeakerPolicy as Policy, StateKey, ToolExecutor, ToolRegistry,
};
use agentscope_state_sqlite::{SQLiteGroupChatStore, SQLiteHandoffStore};
use futures_util::StreamExt;
use std::sync::Arc;

fn group(writer: &Arc<MockChatModel>, reviewer: &Arc<MockChatModel>) -> GroupChatPipeline {
    let agent = |name, model: &Arc<MockChatModel>| {
        Arc::new(
            ReActAgent::from_shared(name, model.clone(), ToolExecutor::new(ToolRegistry::new()))
                .unwrap(),
        )
    };
    GroupChatPipeline::new(vec![agent("writer", writer), agent("reviewer", reviewer)]).unwrap()
}

#[tokio::test]
async fn restart_after_committed_turn_without_replaying_writer() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("chat.db");
    let key = StateKey::new("user", "review").unwrap();
    let idle = Arc::new(MockChatModel::new("unused"));
    {
        let store = SQLiteGroupChatStore::open(&path).await.unwrap();
        let writer = Arc::new(MockChatModel::new("writer").with_stream([
            Ok(ChatEvent::ThinkingDelta {
                block_id: "p".into(),
                delta: "private".into(),
            }),
            Ok(ChatEvent::TextDelta {
                block_id: "t".into(),
                delta: "first draft".into(),
            }),
            Ok(ChatEvent::Finished {
                reason: FinishReason::Completed,
            }),
        ]));
        let chat = group(&writer, &idle);
        let mut events = chat
            .stream_checkpointed(&store, key.clone(), Msg::user("topic"), &Policy, 2)
            .await
            .unwrap();
        while !matches!(
            events.next().await.unwrap(),
            GroupChatEvent::TurnFinished { .. }
        ) {}
        assert_eq!(writer.recorded_requests().len(), 1);
    }
    let store = SQLiteGroupChatStore::open(&path).await.unwrap();
    let saved = store.load(&key).await.unwrap().unwrap();
    assert_eq!(saved.checkpoint.status, GroupChatStatus::Selecting);
    assert!(!serde_json::to_string(&saved).unwrap().contains("private"));
    let reviewer = Arc::new(
        MockChatModel::new("reviewer")
            .with_response(ChatResponse::completed([ContentBlock::from("accepted")])),
    );
    let chat = group(&idle, &reviewer);
    let output = chat
        .resume_checkpointed(&store, key.clone(), &Policy)
        .await
        .unwrap();
    assert!(idle.recorded_requests().is_empty());
    let calls = reviewer.recorded_requests();
    assert_eq!(calls.len(), 1);
    assert!(
        calls[0].messages[0]
            .text_content("")
            .unwrap()
            .contains("first draft")
    );
    assert_eq!(output.transcript[1].text, "accepted");
    let reopened = SQLiteGroupChatStore::open(&path).await.unwrap();
    assert!(
        reopened
            .save(key.clone(), Some(saved.revision), saved.checkpoint)
            .await
            .is_err()
    );
    assert_eq!(
        reopened
            .load(&key)
            .await
            .unwrap()
            .unwrap()
            .checkpoint
            .finished_output(),
        Some(output)
    );
    assert!(
        SQLiteHandoffStore::open(&path)
            .await
            .unwrap()
            .load(&key)
            .await
            .unwrap()
            .is_none()
    );
}

#[tokio::test]
async fn restart_after_failed_dispatch_requires_explicit_reconciliation() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("chat.db");
    let key = StateKey::new("user", "uncertain").unwrap();
    {
        let no_response = Arc::new(MockChatModel::new("missing"));
        let store = SQLiteGroupChatStore::open(&path).await.unwrap();
        assert!(
            group(&no_response, &no_response)
                .run_checkpointed(&store, key.clone(), Msg::user("topic"), &Policy, 1)
                .await
                .is_err()
        );
    }
    let idle = Arc::new(MockChatModel::new("unused"));
    let chat = group(&idle, &idle);
    let store = SQLiteGroupChatStore::open(&path).await.unwrap();
    let record = store.load(&key).await.unwrap().unwrap();
    assert_eq!(
        record.checkpoint.status,
        GroupChatStatus::InFlight {
            speaker: "writer".into()
        }
    );
    assert!(
        chat.resume_checkpointed_stream(&store, key.clone(), &Policy)
            .await
            .is_err()
    );
    let done = chat
        .reconcile_checkpointed(
            &store,
            key.clone(),
            &Policy,
            record.revision,
            Msg::assistant("writer", "verified"),
        )
        .await
        .unwrap();
    assert_eq!(
        done.checkpoint.finished_output().unwrap().transcript[0].text,
        "verified"
    );
    assert_eq!(store.load(&key).await.unwrap(), Some(done));
    assert!(idle.recorded_requests().is_empty());
}
