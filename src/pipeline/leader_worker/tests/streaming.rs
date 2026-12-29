use super::*;
use crate::{LeaderWorkerEvent as Event, LeaderWorkerFailure as Failure};
use futures_util::StreamExt;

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

fn member(answer: &str) -> Arc<MockChatModel> {
    Arc::new(MockChatModel::new("worker").with_stream([Ok(delta(answer)), Ok(finish())]))
}

fn ready() -> Arc<MockChatModel> {
    Arc::new(
        MockChatModel::new("leader")
            .with_response(pair())
            .with_stream([
                Ok(ChatEvent::ThinkingDelta {
                    block_id: "r".into(),
                    delta: "private".into(),
                }),
                Ok(delta("合")),
                Ok(delta("并")),
                Ok(ChatEvent::Usage {
                    usage: Usage::new(20, 2),
                }),
                Ok(finish()),
            ]),
    )
}

#[tokio::test]
async fn lazy_stream_reports_plan_workers_and_visible_synthesis_in_order() {
    let leader = ready();
    let a = member("A");
    let b = member("B");
    let team = team(leader.clone(), a.clone(), b.clone());
    let mut stream = team.stream(Msg::user("start")).await.unwrap();
    assert!(leader.recorded_requests().is_empty());
    assert_eq!(
        team.clone().run(Msg::user("busy")).await.unwrap_err().cause,
        Failure::Busy
    );
    assert!(matches!(team.stream(Msg::user("busy")).await, Err(e) if e.cause == Failure::Busy));
    let Some(Event::PlanReady { plan }) = stream.next().await else {
        panic!("missing plan")
    };
    assert_eq!(plan.assignments[0].worker, "b");
    assert!(a.recorded_requests().is_empty() && b.recorded_requests().is_empty());
    let mut observed = [Vec::new(), Vec::new()];
    loop {
        let event = stream.next().await.unwrap();
        let encoded = serde_json::to_string(&event).unwrap();
        assert_eq!(serde_json::from_str::<Event>(&encoded).unwrap(), event);
        match event {
            Event::WorkerStarted { branch, agent_name } => {
                assert_eq!(plan.assignments[branch - 1].worker, agent_name);
                observed[branch - 1].push("start");
            }
            Event::WorkerEvent {
                branch,
                event: AgentEvent::TextDelta { step: 1, .. },
                ..
            } => observed[branch - 1].push("text"),
            Event::WorkerEvent { .. } => {}
            Event::WorkerFinished { result } => observed[result.branch - 1].push("end"),
            Event::SynthesisStarted => break,
            _ => panic!("unexpected event"),
        }
    }
    for events in observed {
        assert_eq!(events, ["start", "text", "end"]);
    }
    assert_eq!(leader.recorded_requests().len(), 1);
    for (model, expected) in [(a, "first"), (b, "second")] {
        assert_eq!(
            model.recorded_requests()[0].messages[0]
                .text_content("")
                .as_deref(),
            Some(expected)
        );
    }
    for expected in ["合", "并"] {
        assert!(
            matches!(stream.next().await, Some(Event::SynthesisDelta { block_id, delta })
            if block_id == "t" && delta == expected)
        );
    }
    let Some(Event::Finished { output }) = stream.next().await else {
        panic!("missing result")
    };
    assert_eq!(output.plan, plan);
    assert_eq!(output.branches[0].agent_name, "b");
    assert_eq!(output.branches[1].agent_name, "a");
    assert_eq!(output.message.text_content("").as_deref(), Some("合并"));
    assert_eq!(output.message.content.len(), 1);
    assert_eq!(output.message.usage, Some(Usage::new(20, 2)));
    assert!(team.stream(Msg::user("next")).await.is_ok());
    assert!(stream.next().await.is_none());
}

#[tokio::test]
async fn pre_dispatch_failures_never_start_workers() {
    let model = member("unused");
    for (leader, cause) in [
        (
            MockChatModel::new("bad").with_response(text("not a plan")),
            Failure::InvalidPlan,
        ),
        (
            MockChatModel::new("unsupported").with_capabilities(
                ModelCapabilities::all().with(ModelCapability::Streaming, false),
            ),
            Failure::UnsupportedModel,
        ),
    ] {
        let team = team(Arc::new(leader), model.clone(), model.clone());
        let events = team
            .stream(Msg::user("go"))
            .await
            .unwrap()
            .collect::<Vec<_>>()
            .await;
        assert_eq!(
            events,
            vec![Event::Error {
                error: cause.into()
            }]
        );
    }
    assert!(model.recorded_requests().is_empty());
}

#[tokio::test]
async fn cancellation_before_poll_or_after_plan_does_not_dispatch() {
    let leader = ready();
    let worker = member("unused");
    let team = team(leader.clone(), worker.clone(), worker.clone());
    let mut stream = team.stream(Msg::user("first")).await.unwrap();
    team.interrupt_handle().interrupt();
    assert_eq!(
        stream.next().await,
        Some(Event::Error {
            error: Failure::Interrupted.into()
        })
    );
    assert!(leader.recorded_requests().is_empty());
    let mut next = team.stream(Msg::user("second")).await.unwrap();
    assert!(matches!(next.next().await, Some(Event::PlanReady { .. })));
    team.clone().interrupt_handle().interrupt();
    let Some(Event::Error { error }) = next.next().await else {
        panic!("expected interruption")
    };
    assert_eq!(error.cause, Failure::Interrupted);
    assert_eq!(error.branches.len(), 2);
    assert!(
        error
            .branches
            .iter()
            .all(|b| b.outcome == ParallelBranchOutcome::NotStarted)
    );
    assert!(worker.recorded_requests().is_empty());
    assert!(next.next().await.is_none());
}

#[tokio::test]
async fn failed_worker_does_not_cancel_siblings_or_start_synthesis() {
    let leader = ready();
    let failed = Arc::new(MockChatModel::new("b").with_stream_error(ModelError::new("offline")));
    let team = team(leader.clone(), member("ok"), failed);
    let events = team
        .stream(Msg::user("go"))
        .await
        .unwrap()
        .collect::<Vec<_>>()
        .await;
    let Some(Event::Error { error }) = events.last() else {
        panic!("expected failure")
    };
    assert_eq!(error.cause, Failure::WorkerFailures);
    assert!(matches!(
        error.branches[0].outcome,
        ParallelBranchOutcome::Failed(_)
    ));
    assert!(matches!(
        error.branches[1].outcome,
        ParallelBranchOutcome::Completed(_)
    ));
    assert!(!events.iter().any(|e| matches!(e, Event::SynthesisStarted)));
    assert_eq!(leader.recorded_requests().len(), 1);
}

#[tokio::test]
async fn interruption_after_a_worker_terminal_retains_the_observed_answer() {
    let leader = ready();
    let team = LeaderWorkerPipeline::from_shared(
        leader.clone(),
        vec![
            (worker("a", member("later")), "research".into()),
            (worker("b", member("done")), "review".into()),
        ],
        1,
    )
    .unwrap();
    let mut events = team.stream(Msg::user("go")).await.unwrap();
    while !matches!(
        events.next().await.unwrap(),
        Event::WorkerEvent {
            branch: 1,
            event: AgentEvent::Finished { .. },
            ..
        }
    ) {}
    team.interrupt_handle().interrupt();
    let Some(Event::Error { error }) = events.next().await else {
        panic!("expected interruption")
    };
    assert_eq!(error.cause, Failure::Interrupted);
    assert!(matches!(
        error.branches[0].outcome,
        ParallelBranchOutcome::Completed(_)
    ));
    assert_eq!(error.branches[1].outcome, ParallelBranchOutcome::NotStarted);
    assert_eq!(leader.recorded_requests().len(), 1);
}

#[tokio::test]
async fn synthesis_errors_retain_plan_and_all_worker_replies() {
    let offline = ModelError::new("offline");
    for (script, expected) in [
        (vec![Ok(delta("partial"))], Failure::InvalidSynthesis),
        (
            vec![
                Ok(delta("partial")),
                Ok(ChatEvent::Finished {
                    reason: FinishReason::Length,
                }),
            ],
            Failure::InvalidSynthesis,
        ),
        (
            vec![Ok(ChatEvent::Error {
                error: offline.clone(),
            })],
            Failure::Synthesis(offline.clone()),
        ),
        (vec![Err(offline.clone())], Failure::Synthesis(offline)),
    ] {
        let leader = Arc::new(
            MockChatModel::new("leader")
                .with_response(pair())
                .with_stream(script),
        );
        let team = team(leader, member("A"), member("B"));
        let events = team
            .stream(Msg::user("go"))
            .await
            .unwrap()
            .collect::<Vec<_>>()
            .await;
        let Some(Event::Error { error }) = events.last() else {
            panic!("expected failure")
        };
        assert_eq!(error.cause, expected);
        assert!(error.plan.is_some());
        assert_eq!(error.branches.len(), 2);
        assert_eq!(
            events
                .iter()
                .filter(|e| matches!(e, Event::Error { .. } | Event::Finished { .. }))
                .count(),
            1
        );
    }
}

#[tokio::test]
async fn interrupt_or_drop_at_synthesis_boundary_releases_lock_without_replay() {
    for cancel in [false, true] {
        let leader = ready();
        let team = team(leader.clone(), member("A"), member("B"));
        let mut events = team.stream(Msg::user("go")).await.unwrap();
        while !matches!(events.next().await.unwrap(), Event::SynthesisStarted) {}
        if cancel {
            team.interrupt_handle().interrupt();
            let Some(Event::Error { error }) = events.next().await else {
                panic!("expected interruption")
            };
            assert_eq!(error.cause, Failure::Interrupted);
            assert_eq!(error.branches.len(), 2);
        } else {
            drop(events);
        }
        assert!(team.stream(Msg::user("next")).await.is_ok());
        assert_eq!(leader.recorded_requests().len(), 1);
    }
}
