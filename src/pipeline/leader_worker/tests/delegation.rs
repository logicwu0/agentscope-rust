use super::*;

fn ask_a() -> ChatResponse {
    plan(json!({"assignments":[{"worker":"a","task":"verify"}]}))
}

fn data(request: &ChatRequest) -> Value {
    serde_json::from_str(&request.messages[1].text_content("").unwrap()).unwrap()
}

#[tokio::test]
async fn replans_with_visible_reports_in_plan_order_and_finishes_early() {
    let leader = Arc::new(
        MockChatModel::new("leader")
            .with_response(pair().with_usage(Usage::new(3, 1)))
            .with_response(ask_a())
            .with_response(plan(json!({"assignments":[]})).with_usage(Usage::new(8, 2)))
            .with_response(text("summary").with_usage(Usage::new(9, 4))),
    );
    let a = Arc::new(
        MockChatModel::new("a")
            .with_response(
                ChatResponse::completed([
                    ThinkingBlock::new("private reasoning").into(),
                    ContentBlock::from("draft"),
                ])
                .with_metadata(
                    [("private".into(), json!("metadata"))]
                        .into_iter()
                        .collect(),
                ),
            )
            .with_response(text("verified")),
    );
    let b = Arc::new(MockChatModel::new("b").with_response(plan(json!({"score":9}))));
    let input = Msg::new(
        "private user",
        Role::User,
        [
            ThinkingBlock::new("private input").into(),
            ContentBlock::from("original"),
        ],
    );
    let output = team(leader.clone(), a.clone(), b.clone())
        .run_rounds(input, &ModelDelegationPolicy, 4)
        .await
        .unwrap();
    assert_eq!(output.rounds.len(), 2);
    assert_eq!(output.rounds[0].plan.usage, Some(Usage::new(3, 1)));
    assert_eq!(
        output.stop,
        DelegationStop::Policy {
            usage: Some(Usage::new(8, 2))
        }
    );
    assert_eq!(output.message.usage, Some(Usage::new(9, 4)));
    assert_eq!(output.message.text_content("").as_deref(), Some("summary"));
    assert_eq!(a.recorded_requests().len(), 2);
    assert_eq!(b.recorded_requests().len(), 1);
    let calls = leader.recorded_requests();
    assert_eq!(calls.len(), 4);
    assert!(!serde_json::to_string(&calls).unwrap().contains("private"));
    for (i, min) in [1, 0, 0].into_iter().enumerate() {
        assert_eq!(
            calls[i].structured_output_schema.as_ref().unwrap()["properties"]["assignments"]["minItems"],
            min
        );
        assert_eq!(data(&calls[i])["round"], i + 1);
        assert_eq!(data(&calls[i])["max_rounds"], 4);
    }
    let mut reports = vec![
        json!({"round":1,"worker":"b","task":"second","answer":"{\"score\":9}"}),
        json!({"round":1,"worker":"a","task":"first","answer":"draft"}),
    ];
    assert_eq!(data(&calls[1])["reports"], json!(reports));
    reports.push(json!({"round":2,"worker":"a","task":"verify","answer":"verified"}));
    assert_eq!(data(&calls[2])["reports"], json!(reports));
    assert!(calls[3].structured_output_schema.is_none());
    assert_eq!(
        data(&calls[3]),
        json!({"input":"original","reports":reports})
    );
    let encoded = serde_json::to_string(&output).unwrap();
    assert_eq!(
        serde_json::from_str::<DelegationOutput>(&encoded).unwrap(),
        output
    );
}

fn delegate(tasks: &[(&str, &str)]) -> DelegationDecision {
    DelegationDecision::Delegate(WorkerPlan {
        assignments: tasks
            .iter()
            .map(|&(worker, task)| WorkerAssignment {
                worker: worker.into(),
                task: task.into(),
            })
            .collect(),
        usage: None,
    })
}

struct Review;
impl DelegationPolicy for Review {
    fn decide<'a>(&'a self, ctx: DelegationContext<'a>) -> DelegationFuture<'a> {
        Box::pin(async move {
            assert_eq!(ctx.input, "write");
            assert_eq!(ctx.catalog["b"], "Review");
            match ctx.round {
                1 => Ok(delegate(&[("a", ctx.input)])),
                2 => Ok(delegate(&[(
                    "b",
                    &format!("review: {}", ctx.reports[0].answer),
                )])),
                _ => panic!("no extra call at the limit"),
            }
        })
    }
}

#[tokio::test]
async fn custom_policy_directs_first_and_later_rounds_without_structured_output() {
    let leader = Arc::new(
        MockChatModel::new("leader")
            .with_capabilities(ModelCapabilities::new())
            .with_response(text("done")),
    );
    let a = Arc::new(MockChatModel::new("a").with_response(text("draft")));
    let b = Arc::new(MockChatModel::new("b").with_response(text("good")));
    let output = team(leader.clone(), a, b.clone())
        .run_rounds(Msg::user("write"), &Review, 2)
        .await
        .unwrap();
    assert_eq!(output.stop, DelegationStop::RoundLimit);
    assert_eq!(output.rounds.len(), 2);
    assert_eq!(leader.recorded_requests().len(), 1);
    let calls = b.recorded_requests();
    assert_eq!(calls[0].messages.len(), 1);
    assert_eq!(
        calls[0].messages[0].text_content("").as_deref(),
        Some("review: draft")
    );
}

struct Fixed(DelegationDecision);
impl DelegationPolicy for Fixed {
    fn decide<'a>(&'a self, _: DelegationContext<'a>) -> DelegationFuture<'a> {
        Box::pin(async { Ok(self.0.clone()) })
    }
}

#[tokio::test]
async fn invalid_limits_and_custom_decisions_never_dispatch() {
    let idle = Arc::new(MockChatModel::new("idle"));
    let team = team(idle.clone(), idle.clone(), idle.clone());
    for (input, limit, cause) in [
        ("x", 0, LeaderWorkerFailure::InvalidRoundLimit),
        (" ", 1, LeaderWorkerFailure::EmptyInput),
    ] {
        let error = team
            .run_rounds(Msg::user(input), &ModelDelegationPolicy, limit)
            .await
            .unwrap_err();
        assert_eq!(error.cause, cause);
    }
    for decision in [
        DelegationDecision::Finish { usage: None },
        delegate(&[]),
        delegate(&[("a", "first"), ("a", "duplicate")]),
        delegate(&[("a", "first"), ("b", " ")]),
        delegate(&[("a", "first"), ("unknown", "second")]),
    ] {
        let error = team
            .run_rounds(Msg::user("x"), &Fixed(decision), 2)
            .await
            .unwrap_err();
        assert_eq!(error.cause, LeaderWorkerFailure::InvalidPlan);
        assert!(error.rounds.is_empty());
    }
    assert!(idle.recorded_requests().is_empty());
}

#[tokio::test]
async fn malformed_finish_never_counts_as_a_successful_stop() {
    let leader = Arc::new(
        MockChatModel::new("leader")
            .with_response(plan(json!({"assignments":[]})))
            .with_response(ask_a())
            .with_response(plan(json!({"assignments":[],"extra":true}))),
    );
    let a = Arc::new(MockChatModel::new("a").with_response(text("answer")));
    let team = team(leader.clone(), a.clone(), a.clone());
    for count in 0..=1 {
        let error = team
            .run_rounds(Msg::user("task"), &ModelDelegationPolicy, 3)
            .await
            .unwrap_err();
        assert_eq!(error.cause, LeaderWorkerFailure::InvalidPlan);
        assert_eq!(error.rounds.len(), count);
    }
    assert_eq!(a.recorded_requests().len(), 1);
    assert_eq!(leader.recorded_requests().len(), 3);
}

#[tokio::test]
async fn retains_siblings_and_history_on_failure_without_replanning_or_retry() {
    let leader = Arc::new(
        MockChatModel::new("leader")
            .with_response(ask_a())
            .with_response(pair()),
    );
    let a = Arc::new(
        MockChatModel::new("a")
            .with_response(text("draft"))
            .with_response(text("revision")),
    );
    let b = Arc::new(MockChatModel::new("b").with_error(ModelError::new("offline")));
    let error = team(leader.clone(), a, b.clone())
        .run_rounds(Msg::user("write"), &ModelDelegationPolicy, 4)
        .await
        .unwrap_err();
    assert_eq!(error.cause, LeaderWorkerFailure::WorkerFailures);
    assert_eq!(error.rounds.len(), 2);
    assert!(matches!(
        error.rounds[1].branches[0].outcome,
        ParallelBranchOutcome::Failed(_)
    ));
    assert!(matches!(
        error.rounds[1].branches[1].outcome,
        ParallelBranchOutcome::Completed(_)
    ));
    assert_eq!(leader.recorded_requests().len(), 2);
    assert_eq!(b.recorded_requests().len(), 1);
}

struct Pause;
impl DelegationPolicy for Pause {
    fn decide<'a>(&'a self, ctx: DelegationContext<'a>) -> DelegationFuture<'a> {
        Box::pin(async move {
            if ctx.round == 1 {
                return Ok(delegate(&[("a", "work")]));
            }
            std::future::pending().await
        })
    }
}

#[tokio::test]
async fn interruption_cancels_policy_and_releases_shared_lock() {
    let leader = Arc::new(MockChatModel::new("leader"));
    let a = Arc::new(MockChatModel::new("a").with_response(text("first")));
    let team = team(leader.clone(), a.clone(), a);
    let clone = team.clone();
    let mut run = Box::pin(team.run_rounds(Msg::user("task"), &Pause, 3));
    assert!(futures_util::poll!(&mut run).is_pending());
    assert_eq!(
        clone.run(Msg::user("busy")).await.unwrap_err().cause,
        LeaderWorkerFailure::Busy
    );
    clone.interrupt_handle().interrupt();
    let error = run.await.unwrap_err();
    assert_eq!(error.cause, LeaderWorkerFailure::Interrupted);
    assert_eq!(error.rounds.len(), 1);
    assert_eq!(
        clone.run(Msg::user(" ")).await.unwrap_err().cause,
        LeaderWorkerFailure::EmptyInput
    );
    assert!(leader.recorded_requests().is_empty());
}
