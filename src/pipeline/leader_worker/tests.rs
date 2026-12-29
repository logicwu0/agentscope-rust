use crate::*;
use serde_json::{Value, json};
use std::sync::Arc;

mod checkpoint;
mod delegation;
mod rounds;
mod streaming;

fn worker(name: &str, model: Arc<MockChatModel>) -> Arc<dyn Agent> {
    Arc::new(ReActAgent::from_shared(name, model, ToolExecutor::new(ToolRegistry::new())).unwrap())
}

fn text(answer: &str) -> ChatResponse {
    ChatResponse::completed([ContentBlock::from(answer)])
}

fn plan(value: Value) -> ChatResponse {
    ChatResponse::completed([StructuredOutputBlock::complete(json!({}), value)
        .unwrap()
        .into()])
}

fn pair() -> ChatResponse {
    plan(json!({"assignments":[{"worker":"b","task":"second"},{"worker":"a","task":"first"}]}))
}

fn team(
    leader: Arc<MockChatModel>,
    a: Arc<MockChatModel>,
    b: Arc<MockChatModel>,
) -> LeaderWorkerPipeline {
    LeaderWorkerPipeline::from_shared(
        leader,
        vec![
            (worker("a", a), "Research".into()),
            (worker("b", b), "Review".into()),
        ],
        2,
    )
    .unwrap()
}

#[test]
fn rejects_bad_catalogs_and_limits_without_dispatch() {
    let model = Arc::new(MockChatModel::new("worker"));
    let build =
        |entries, limit| LeaderWorkerPipeline::new(MockChatModel::new("leader"), entries, limit);
    let a = worker("a", model.clone());
    assert!(matches!(build(vec![], 1), Err(PipelineConfigError::Empty)));
    assert!(matches!(
        build(vec![(a.clone(), "task".into())], 0),
        Err(PipelineConfigError::ZeroConcurrency)
    ));
    assert!(matches!(
        build(vec![(a.clone(), " ".into())], 1),
        Err(PipelineConfigError::EmptyDescription(_))
    ));
    assert!(matches!(
        build(vec![(a.clone(), "x".into()), (a, "y".into())], 1),
        Err(PipelineConfigError::DuplicateName(_))
    ));
    assert!(model.recorded_requests().is_empty());
}

#[tokio::test]
async fn distinct_tasks_and_visible_answers_follow_plan_order() {
    let leader = Arc::new(
        MockChatModel::new("leader")
            .with_response(pair().with_usage(Usage::new(6, 1)))
            .with_response(
                ChatResponse::completed([
                    ThinkingBlock::new("private conclusion").into(),
                    ContentBlock::from("summary"),
                ])
                .with_usage(Usage::new(8, 2)),
            ),
    );
    let a = Arc::new(
        MockChatModel::new("a").with_response(
            ChatResponse::completed([
                ThinkingBlock::new("private reasoning").into(),
                ContentBlock::from("research"),
            ])
            .with_metadata([("private".into(), json!(1))].into_iter().collect()),
        ),
    );
    let b = Arc::new(MockChatModel::new("b").with_response(plan(json!({"score":9}))));
    let unused = Arc::new(MockChatModel::new("unused"));
    let team = LeaderWorkerPipeline::from_shared(
        leader.clone(),
        vec![
            (worker("a", a.clone()), "Research".into()),
            (worker("b", b.clone()), "Review".into()),
            (worker("c", unused.clone()), "Extra".into()),
        ],
        2,
    )
    .unwrap();
    let input = Msg::new(
        "private user",
        Role::User,
        [
            ThinkingBlock::new("private input").into(),
            ContentBlock::from("original"),
        ],
    );
    let output = team.run(input).await.unwrap();
    assert!(unused.recorded_requests().is_empty());
    for (model, task) in [(a, "first"), (b, "second")] {
        let requests = model.recorded_requests();
        assert_eq!(requests.len(), 1);
        let [message] = &requests[0].messages[..] else {
            panic!("expected one task")
        };
        assert_eq!(message.role, Role::User);
        assert_eq!(message.text_content("").as_deref(), Some(task));
    }
    assert_eq!(output.message.text_content("").as_deref(), Some("summary"));
    assert_eq!(output.message.content.len(), 1);
    assert_eq!(output.message.usage, Some(Usage::new(8, 2)));
    assert_eq!(output.plan.usage, Some(Usage::new(6, 1)));
    assert_eq!(output.branches[0].agent_name, "b");
    assert_eq!(output.branches[1].agent_name, "a");
    let requests = leader.recorded_requests();
    assert_eq!(requests.len(), 2);
    assert!(requests[0].structured_output_schema.is_some());
    assert!(requests[1].structured_output_schema.is_none());
    assert!(
        !serde_json::to_string(&requests)
            .unwrap()
            .contains("private")
    );
    let summary: Value =
        serde_json::from_str(&requests[1].messages[1].text_content("").unwrap()).unwrap();
    assert_eq!(
        summary,
        json!({"input":"original","reports":[
            {"worker":"b","task":"second","answer":"{\"score\":9}"},
            {"worker":"a","task":"first","answer":"research"}
        ]})
    );
}

#[tokio::test]
async fn invalid_plans_never_dispatch_even_a_valid_first_assignment() {
    let model = Arc::new(MockChatModel::new("workers"));
    let leader = Arc::new(MockChatModel::new("leader"));
    let team = team(leader.clone(), model.clone(), model.clone());
    let mut raw = StructuredOutputBlock::streaming(json!({})).unwrap();
    raw.append_output_delta(r#"{"assignments":[{"worker":"a","task":"x","task":"y"}]}"#)
        .unwrap();
    raw.finish().unwrap();
    for response in [
        ChatResponse::completed([raw.into()]),
        text(r#"{"assignments":[{"worker":"a","task":"x"}]}"#),
        plan(json!({"assignments":[]})),
        plan(json!({"assignments":[["a","task"]]})),
        plan(json!({"assignments":[{"worker":"a","task":" " }]})),
        plan(json!({"assignments":[{"worker":"a","task":"x","extra":true}]})),
        plan(json!({"assignments":[{"worker":"a","task":"x"},{"worker":"B","task":"y"}]})),
        plan(json!({"assignments":[{"worker":"a","task":"x"},{"worker":"a","task":"y"}]})),
        ChatResponse::finished(pair().content, FinishReason::Length),
    ] {
        leader.push_response(Ok(response));
        let error = team.run(Msg::user("task")).await.unwrap_err();
        assert_eq!(error.cause, LeaderWorkerFailure::InvalidPlan);
        assert!(error.plan.is_none() && error.branches.is_empty());
    }
    assert!(model.recorded_requests().is_empty());
}

#[tokio::test]
async fn worker_failure_retains_siblings_and_skips_synthesis() {
    let leader = Arc::new(MockChatModel::new("leader").with_response(pair()));
    let a = Arc::new(MockChatModel::new("a").with_response(text("done")));
    let b = Arc::new(MockChatModel::new("b").with_error(ModelError::new("offline")));
    let err = team(leader.clone(), a, b)
        .run(Msg::user("task"))
        .await
        .unwrap_err();
    assert_eq!(err.cause, LeaderWorkerFailure::WorkerFailures);
    assert_eq!(err.plan.as_ref().unwrap().assignments.len(), 2);
    assert!(matches!(
        err.branches[0].outcome,
        ParallelBranchOutcome::Failed(_)
    ));
    assert!(matches!(
        err.branches[1].outcome,
        ParallelBranchOutcome::Completed(_)
    ));
    assert_eq!(leader.recorded_requests().len(), 1);
    let json = serde_json::to_string(&err).unwrap();
    assert_eq!(
        serde_json::from_str::<LeaderWorkerError>(&json).unwrap(),
        err
    );
}

#[tokio::test]
async fn invalid_input_and_unsupported_model_fail_before_generation() {
    let leader = Arc::new(MockChatModel::new("leader").with_capabilities(ModelCapabilities::new()));
    let team = team(leader.clone(), leader.clone(), leader.clone());
    for (input, expected) in [
        (" ", LeaderWorkerFailure::EmptyInput),
        ("task", LeaderWorkerFailure::UnsupportedModel),
    ] {
        assert_eq!(
            team.run(Msg::user(input)).await.unwrap_err().cause,
            expected
        );
    }
    assert!(leader.recorded_requests().is_empty());
}

#[tokio::test]
async fn no_synthesis_for_hidden_only_answers_and_no_replay_on_summary_error() {
    let leader = Arc::new(
        MockChatModel::new("leader")
            .with_response(pair())
            .with_response(pair())
            .with_error(ModelError::new("summary failed")),
    );
    let a = Arc::new(
        MockChatModel::new("a")
            .with_response(ChatResponse::completed([
                ThinkingBlock::new("private").into()
            ]))
            .with_response(text("answer")),
    );
    let b = Arc::new(
        MockChatModel::new("b")
            .with_response(text("one"))
            .with_response(text("two")),
    );
    let team = team(leader.clone(), a.clone(), b.clone());
    let err = team.run(Msg::user("one")).await.unwrap_err();
    assert_eq!(
        err.cause,
        LeaderWorkerFailure::InvalidWorkerReply("a".into())
    );
    assert_eq!(leader.recorded_requests().len(), 1);
    let err = team.run(Msg::user("two")).await.unwrap_err();
    assert!(matches!(err.cause, LeaderWorkerFailure::Synthesis(_)));
    assert_eq!(err.branches.len(), 2);
    assert_eq!(leader.recorded_requests().len(), 3);
    assert_eq!(a.recorded_requests().len(), 2);
    assert_eq!(b.recorded_requests().len(), 2);
}

#[derive(Default)]
struct Gate(std::sync::atomic::AtomicUsize);

#[tokio::test]
async fn distinguishes_planning_failure_from_truncated_synthesis() {
    let leader = Arc::new(
        MockChatModel::new("leader")
            .with_error(ModelError::new("planning failed"))
            .with_response(pair())
            .with_response(ChatResponse::finished(
                [ContentBlock::from("partial")],
                FinishReason::Length,
            )),
    );
    let a = Arc::new(MockChatModel::new("a").with_response(text("a")));
    let b = Arc::new(MockChatModel::new("b").with_response(text("b")));
    let team = team(leader, a.clone(), b.clone());
    let first = team.run(Msg::user("first")).await.unwrap_err();
    assert!(matches!(first.cause, LeaderWorkerFailure::Planning(_)));
    assert!(a.recorded_requests().is_empty() && b.recorded_requests().is_empty());
    let second = team.run(Msg::user("second")).await.unwrap_err();
    assert_eq!(second.cause, LeaderWorkerFailure::InvalidSynthesis);
    assert_eq!(second.branches.len(), 2);
    assert!(second.plan.is_some());
}

impl ModelMiddleware for Gate {
    fn before_model_call<'a>(&'a self, _: ModelRequestContext<'a>) -> MiddlewareFuture<'a> {
        Box::pin(async {
            self.0.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            std::future::pending().await
        })
    }
}

#[tokio::test]
async fn shared_lock_and_interruption_preserve_limit_and_unstarted_workers() {
    let gate = Arc::new(Gate::default());
    let workers = ["a", "b", "c"]
        .into_iter()
        .map(|name| {
            let agent = ReActAgent::new(
                name,
                MockChatModel::new("paused"),
                ToolExecutor::new(ToolRegistry::new()),
            )
            .unwrap()
            .with_shared_model_middleware(gate.clone());
            (Arc::new(agent) as Arc<dyn Agent>, "worker".into())
        })
        .collect();
    let leader = MockChatModel::new("leader")
        .with_response(plan(json!({"assignments":[
            {"worker":"b","task":"x"},{"worker":"c","task":"y"},{"worker":"a","task":"z"}
        ]})))
        .with_response(plan(json!({"assignments":[]})));
    let team = LeaderWorkerPipeline::new(leader, workers, 2).unwrap();
    let other = team.clone();
    let mut run = Box::pin(team.run(Msg::user("go")));
    assert!(futures_util::poll!(&mut run).is_pending());
    assert_eq!(gate.0.load(std::sync::atomic::Ordering::SeqCst), 2);
    assert_eq!(
        other.run(Msg::user("busy")).await.unwrap_err().cause,
        LeaderWorkerFailure::Busy
    );
    other.interrupt_handle().interrupt();
    let err = run.await.unwrap_err();
    assert_eq!(err.cause, LeaderWorkerFailure::Interrupted);
    assert_eq!(err.branches[0].outcome, ParallelBranchOutcome::Interrupted);
    assert_eq!(err.branches[1].outcome, ParallelBranchOutcome::Interrupted);
    assert_eq!(err.branches[2].outcome, ParallelBranchOutcome::NotStarted);
    assert_eq!(
        other.run(Msg::user("next")).await.unwrap_err().cause,
        LeaderWorkerFailure::InvalidPlan
    );
}
