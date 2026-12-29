use agentscope::{
    Agent, ChatEvent, ChatResponse, ContentBlock, DelegationEvent, DelegationStore, FinishReason,
    LeaderWorkerEvent, LeaderWorkerFailure, LeaderWorkerPipeline, LeaderWorkerStore, MockChatModel,
    ModelDelegationPolicy, Msg, ParallelBranchCheckpoint, ParallelStore, ReActAgent, StateKey,
    StructuredOutputBlock, ToolExecutor, ToolRegistry,
};
use agentscope_state_sqlite::{
    SQLiteDelegationStore, SQLiteLeaderWorkerStore, SQLiteParallelStore,
};
use futures_util::StreamExt;
use serde_json::json;
use std::sync::Arc;

fn team(
    leader: Arc<MockChatModel>,
    first: Arc<MockChatModel>,
    second: Arc<MockChatModel>,
    limit: usize,
) -> LeaderWorkerPipeline {
    let worker = |name, model: Arc<MockChatModel>| -> Arc<dyn Agent> {
        Arc::new(
            ReActAgent::from_shared(name, model, ToolExecutor::new(ToolRegistry::new())).unwrap(),
        )
    };
    LeaderWorkerPipeline::from_shared(
        leader,
        vec![
            (worker("first", first), "draft".into()),
            (worker("second", second), "review".into()),
        ],
        limit,
    )
    .unwrap()
}

#[tokio::test]
async fn reopened_database_reuses_streamed_worker_and_plan_for_non_streaming_resume() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("state.db");
    let key = StateKey::new("user", "run").unwrap();
    let plan = StructuredOutputBlock::complete(
        json!({}),
        json!({"assignments":[
            {"worker":"first","task":"draft notice"},{"worker":"second","task":"check date"}
        ]}),
    )
    .unwrap();
    let leader = Arc::new(
        MockChatModel::new("leader").with_response(ChatResponse::completed([plan.into()])),
    );
    let first = Arc::new(MockChatModel::new("one").with_stream([
        Ok(ChatEvent::TextDelta {
            block_id: "t".into(),
            delta: "saved draft".into(),
        }),
        Ok(ChatEvent::Finished {
            reason: FinishReason::Completed,
        }),
    ]));
    let unused = Arc::new(MockChatModel::new("unused"));
    {
        let store = SQLiteLeaderWorkerStore::open(&path).await.unwrap();
        let pipeline = team(leader, first, unused.clone(), 1);
        let mut stream = pipeline
            .stream_checkpointed(&store, key.clone(), Msg::user("notice"))
            .await
            .unwrap();
        while !matches!(
            stream.next().await.unwrap(),
            LeaderWorkerEvent::WorkerFinished { .. }
        ) {}
        let record = store.load(&key).await.unwrap().unwrap();
        assert_eq!(record.revision, 3);
        assert!(matches!(
            &record.checkpoint.workers.branches[..],
            [
                ParallelBranchCheckpoint::Completed(_),
                ParallelBranchCheckpoint::Ready
            ]
        ));
    }
    let store = SQLiteLeaderWorkerStore::open(&path).await.unwrap();
    let old = store.load(&key).await.unwrap().unwrap();
    let leader = Arc::new(
        MockChatModel::new("leader")
            .with_response(ChatResponse::completed([ContentBlock::from("combined")])),
    );
    let second = Arc::new(
        MockChatModel::new("two")
            .with_response(ChatResponse::completed([ContentBlock::from("checked")])),
    );
    let pipeline = team(leader.clone(), unused.clone(), second.clone(), 2);
    let result = pipeline
        .resume_checkpointed(&store, key.clone())
        .await
        .unwrap();
    assert!(unused.recorded_requests().is_empty());
    assert_eq!(second.recorded_requests().len(), 1);
    assert_eq!(
        second.recorded_requests()[0].messages[0]
            .text_content("")
            .as_deref(),
        Some("check date")
    );
    assert_eq!(leader.recorded_requests().len(), 1);
    assert!(
        leader.recorded_requests()[0].messages[1]
            .text_content("")
            .unwrap()
            .contains("saved draft")
    );
    let reopened = SQLiteLeaderWorkerStore::open(&path).await.unwrap();
    let record = reopened.load(&key).await.unwrap().unwrap();
    assert_eq!(record.revision, 6);
    assert_eq!(record.checkpoint.finished_output().unwrap(), result);
    assert!(
        reopened
            .save(key.clone(), Some(old.revision), old.checkpoint)
            .await
            .is_err()
    );
    assert!(matches!(
        pipeline
            .resume_checkpointed(&store, key.clone())
            .await
            .unwrap_err()
            .cause,
        LeaderWorkerFailure::UnsafeResume(_)
    ));
    let parallel = SQLiteParallelStore::open(&path).await.unwrap();
    assert!(parallel.load(&key).await.unwrap().is_none());
}

#[tokio::test]
async fn reopen_mid_round_and_resume_only_ready_work_with_prior_reports() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("multi.db");
    let key = StateKey::new("user", "rounds").unwrap();
    let policy = &ModelDelegationPolicy;
    let plan = |assignments| {
        ChatResponse::completed([StructuredOutputBlock::complete(
            json!({}),
            json!({"assignments":assignments}),
        )
        .unwrap()
        .into()])
    };
    let stream = |text: &str| {
        [
            Ok(ChatEvent::TextDelta {
                block_id: "t".into(),
                delta: text.into(),
            }),
            Ok(ChatEvent::Finished {
                reason: FinishReason::Completed,
            }),
        ]
    };
    let unused = Arc::new(MockChatModel::new("unused"));
    {
        let store = SQLiteDelegationStore::open(&path).await.unwrap();
        let leader = Arc::new(
            MockChatModel::new("leader")
                .with_response(plan(json!([{"worker":"first","task":"draft"}])))
                .with_response(plan(json!([
                    {"worker":"first","task":"revise"},
                    {"worker":"second","task":"check revision"}
                ]))),
        );
        let first = Arc::new(
            MockChatModel::new("one")
                .with_stream(stream("initial draft"))
                .with_stream(stream("updated draft")),
        );
        let pipeline = team(leader, first, unused.clone(), 1);
        let mut events = pipeline
            .stream_rounds_checkpointed(&store, key.clone(), Msg::user("notice"), policy, 2)
            .await
            .unwrap();
        while !matches!(
            events.next().await.unwrap(),
            DelegationEvent::WorkerFinished { round: 2, .. }
        ) {}
    }
    let store = SQLiteDelegationStore::open(&path).await.unwrap();
    let old = store.load(&key).await.unwrap().unwrap();
    assert_eq!(old.checkpoint.rounds.len(), 1);
    assert!(matches!(
        &old.checkpoint.pending.as_ref().unwrap().workers.branches[..],
        [
            ParallelBranchCheckpoint::Completed(_),
            ParallelBranchCheckpoint::Ready
        ]
    ));
    let leader = Arc::new(
        MockChatModel::new("leader")
            .with_response(ChatResponse::completed([ContentBlock::from("published")])),
    );
    let second = Arc::new(
        MockChatModel::new("two")
            .with_response(ChatResponse::completed([ContentBlock::from("verified")])),
    );
    let pipeline = team(leader.clone(), unused.clone(), second.clone(), 2);
    let result = pipeline
        .resume_rounds_checkpointed(&store, key.clone(), policy)
        .await
        .unwrap();
    assert!(unused.recorded_requests().is_empty());
    assert_eq!(second.recorded_requests().len(), 1);
    assert_eq!(leader.recorded_requests().len(), 1);
    let request = leader.recorded_requests()[0].messages[1]
        .text_content("")
        .unwrap();
    for answer in ["initial draft", "updated draft", "verified"] {
        assert!(request.contains(answer));
    }
    let reopened = SQLiteDelegationStore::open(&path).await.unwrap();
    let record = reopened.load(&key).await.unwrap().unwrap();
    assert_eq!(record.checkpoint.finished_output(), Some(result));
    assert!(
        reopened
            .save(key.clone(), Some(old.revision), old.checkpoint)
            .await
            .is_err()
    );
    let single = SQLiteLeaderWorkerStore::open(&path).await.unwrap();
    assert!(single.load(&key).await.unwrap().is_none());
}
