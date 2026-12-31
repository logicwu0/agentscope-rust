mod checkpoint;

use crate::*;
use futures_util::StreamExt;
use serde_json::{Value, json};
use std::sync::Arc;

fn agent(name: &str, model: Arc<MockChatModel>) -> ReActAgent {
    ReActAgent::from_shared(name, model, ToolExecutor::new(ToolRegistry::new())).unwrap()
}

fn block(value: Value) -> ContentBlock {
    StructuredOutputBlock::complete(json!({}), value)
        .unwrap()
        .into()
}

fn transfer(target: &str, message: &str) -> ChatResponse {
    ChatResponse::completed([block(json!({"target":target,"message":message}))])
}

fn text(answer: &str) -> ChatResponse {
    ChatResponse::completed([ContentBlock::from(answer)])
}

fn terminal(name: &str, model: &Arc<MockChatModel>) -> HandoffMember {
    HandoffMember::terminal(Arc::new(agent(name, model.clone())))
}

fn team(a: &Arc<MockChatModel>, b: &Arc<MockChatModel>, limit: usize) -> HandoffPipeline {
    HandoffPipeline::new(
        vec![
            HandoffMember::react(agent("a", a.clone()), ["b"]),
            HandoffMember::react(agent("b", b.clone()), ["a"]),
        ],
        limit,
    )
    .unwrap()
}

#[test]
fn invalid_teams_never_dispatch() {
    let idle = Arc::new(MockChatModel::new("unused"));
    assert!(HandoffPipeline::new(vec![], 1).is_err());
    assert!(HandoffPipeline::new(vec![terminal("a", &idle), terminal("a", &idle)], 1).is_err());
    for targets in [vec!["a"], vec!["b", "b"], vec!["B"], vec![" "]] {
        assert!(matches!(
            HandoffPipeline::new(
                vec![
                    HandoffMember::react(agent("a", idle.clone()), targets),
                    terminal("b", &idle),
                ],
                1
            ),
            Err(HandoffConfigError::InvalidTarget { .. })
        ));
    }
    assert!(idle.recorded_requests().is_empty());
}

#[tokio::test]
async fn peers_choose_the_next_agent_without_forwarding_private_history() {
    let a = Arc::new(
        MockChatModel::new("entry").with_response(
            ChatResponse::completed([
                ThinkingBlock::new("SENDER_THOUGHT_47").into(),
                block(json!({"target":"billing","message":"Check invoice 42"})),
            ])
            .with_metadata(
                [("SENDER_METADATA_47".into(), json!("trace"))]
                    .into_iter()
                    .collect(),
            )
            .with_usage(Usage::new(9, 1)),
        ),
    );
    let b = Arc::new(
        MockChatModel::new("billing").with_response(transfer("records", "Find invoice 42")),
    );
    let c = Arc::new(
        MockChatModel::new("records").with_response(
            ChatResponse::completed([
                ThinkingBlock::new("private").into(),
                ContentBlock::from("paid"),
            ])
            .with_usage(Usage::new(3, 1)),
        ),
    );
    let team = HandoffPipeline::new(
        vec![
            HandoffMember::react(
                agent("entry", a.clone()).with_system_prompt("triage"),
                ["billing"],
            ),
            HandoffMember::react(agent("billing", b.clone()), ["records"]),
            terminal("records", &c),
        ],
        2,
    )
    .unwrap();
    let input = Msg::user("ORIGINAL_INPUT_47");
    let out = team.run("entry", input.clone()).await.unwrap();
    assert_eq!(
        out.steps
            .iter()
            .map(|s| s.agent_name.as_str())
            .collect::<Vec<_>>(),
        ["entry", "billing", "records"]
    );
    assert_eq!(out.steps[0].message.content.len(), 2);
    assert_eq!(out.message.name, "records");
    assert_eq!(out.message.text_content("").as_deref(), Some("paid"));
    assert_eq!(out.message.usage, Some(Usage::new(3, 1)));
    assert_eq!(out.message.content.len(), 1);
    let calls = a.recorded_requests();
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].messages.last(), Some(&input));
    assert_eq!(
        calls[0].messages[0].text_content("").as_deref(),
        Some("triage")
    );
    assert_eq!(
        calls[0].structured_output_schema.as_ref().unwrap()["properties"]["target"]["enum"],
        json!([null, "billing"])
    );
    for (model, from, task) in [
        (b, "entry", "Check invoice 42"),
        (c, "billing", "Find invoice 42"),
    ] {
        let calls = model.recorded_requests();
        assert_eq!(calls.len(), 1);
        let request = serde_json::to_string(&calls).unwrap();
        for marker in [
            "SENDER_THOUGHT_47",
            "SENDER_METADATA_47",
            "ORIGINAL_INPUT_47",
        ] {
            assert!(!request.contains(marker), "forwarded {marker}");
        }
        let msg = calls[0].messages.last().unwrap();
        assert_eq!(msg.role, Role::User);
        assert_eq!(msg.name, from);
        assert_eq!(msg.text_content("").as_deref(), Some(task));
        assert!(msg.metadata.is_empty() && msg.usage.is_none());
    }
}

#[tokio::test]
async fn early_answer_and_text_looking_like_json_do_not_dispatch() {
    let a = Arc::new(
        MockChatModel::new("a").with_response(ChatResponse::completed([block(
            json!({"target":null,"message":"handled here"}),
        )])),
    );
    let idle = Arc::new(MockChatModel::new("idle"));
    let out = team(&a, &idle, 0).run("a", Msg::user("ask")).await.unwrap();
    assert_eq!(
        out.message.text_content("").as_deref(),
        Some("handled here")
    );
    let literal = r#"{"target":"b","message":"do not execute"}"#;
    let plain = Arc::new(MockChatModel::new("text").with_response(text(literal)));
    let pipeline = HandoffPipeline::new(
        vec![
            HandoffMember::new(Arc::new(agent("a", plain)), ["b"]),
            terminal("b", &idle),
        ],
        1,
    )
    .unwrap();
    let out = pipeline.run("a", Msg::user("test")).await.unwrap();
    assert_eq!(out.message.text_content("").as_deref(), Some(literal));
    assert!(idle.recorded_requests().is_empty());
}

#[tokio::test]
async fn registration_does_not_bypass_the_senders_allowlist() {
    let a = Arc::new(MockChatModel::new("a").with_response(transfer("c", "forbidden")));
    let idle = Arc::new(MockChatModel::new("unused"));
    let pipeline = HandoffPipeline::new(
        vec![
            HandoffMember::react(agent("a", a.clone()), ["b"]),
            terminal("b", &idle),
            terminal("c", &idle),
        ],
        3,
    )
    .unwrap();
    for entry in ["A", "a"] {
        let error = pipeline.run(entry, Msg::user("test")).await.unwrap_err();
        assert!(matches!(error.cause, PipelineFailure::InvalidHandoff(_)));
        assert_eq!(error.agent_name.as_deref(), Some(entry));
        assert_eq!(error.completed.len(), usize::from(entry == "a"));
    }
    assert_eq!(a.recorded_requests().len(), 1);
    assert!(idle.recorded_requests().is_empty());
}

#[tokio::test]
async fn repeated_agents_stop_before_exceeding_the_budget() {
    let a = Arc::new(
        MockChatModel::new("a")
            .with_response(transfer("b", "one"))
            .with_response(transfer("b", "three")),
    );
    let b = Arc::new(MockChatModel::new("b").with_response(transfer("a", "two")));
    let error = team(&a, &b, 2)
        .run("a", Msg::user("begin"))
        .await
        .unwrap_err();
    assert!(
        matches!(error.cause, PipelineFailure::InvalidHandoff(ref reason) if reason.contains("limit"))
    );
    assert_eq!(error.step, Some(3));
    assert_eq!(error.completed.len(), 3);
    assert_eq!(a.recorded_requests().len(), 2);
    assert_eq!(b.recorded_requests().len(), 1);
}

#[tokio::test]
async fn ambiguous_malformed_and_truncated_control_messages_fail_closed() {
    let a = Arc::new(MockChatModel::new("a"));
    let idle = Arc::new(MockChatModel::new("b"));
    let pipeline = team(&a, &idle, 1);
    let mut duplicate = StructuredOutputBlock::streaming(json!({})).unwrap();
    duplicate
        .append_output_delta(r#"{"target":"a","target":"b","message":"task"}"#)
        .unwrap();
    duplicate.finish().unwrap();
    let valid = block(json!({"target":"b","message":"task"}));
    for response in [
        ChatResponse::completed([block(json!({"target":"b","message":"task","extra":1}))]),
        ChatResponse::completed([block(json!({"target":"b","message":" "}))]),
        ChatResponse::completed([block(json!({"message":"task"}))]),
        ChatResponse::completed([block(json!(["b", "task"]))]),
        ChatResponse::completed([duplicate.into()]),
        ChatResponse::completed([valid.clone(), ContentBlock::from("answer")]),
        ChatResponse::completed([valid.clone(), valid.clone()]),
        ChatResponse::finished([valid], FinishReason::Length),
    ] {
        a.push_response(Ok(response));
        let error = pipeline.run("a", Msg::user("ask")).await.unwrap_err();
        assert!(matches!(error.cause, PipelineFailure::Agent(_)));
    }
    assert!(idle.recorded_requests().is_empty());
}

fn streaming_pair() -> (HandoffPipeline, Arc<MockChatModel>, Arc<MockChatModel>) {
    let finish = ChatEvent::Finished {
        reason: FinishReason::Completed,
    };
    let a = Arc::new(MockChatModel::new("a").with_stream([
        Ok(ChatEvent::StructuredOutputDelta {
            block_id: "d".into(),
            schema: json!({}),
            delta: r#"{"target":"b","message":"task"}"#.into(),
        }),
        Ok(finish.clone()),
    ]));
    let b = Arc::new(MockChatModel::new("b").with_stream([
        Ok(ChatEvent::TextDelta {
            block_id: "t".into(),
            delta: "answer".into(),
        }),
        Ok(finish),
    ]));
    let pipeline = HandoffPipeline::new(
        vec![
            HandoffMember::react(agent("a", a.clone()), ["b"]),
            terminal("b", &b),
        ],
        1,
    )
    .unwrap();
    (pipeline, a, b)
}

#[tokio::test]
async fn stream_has_a_lazy_transfer_boundary_and_one_terminal_event() {
    let (pipeline, a, b) = streaming_pair();
    let mut stream = pipeline.stream("a", Msg::user("ask")).await.unwrap();
    assert_eq!(
        pipeline
            .clone()
            .run("b", Msg::user("busy"))
            .await
            .unwrap_err()
            .cause,
        PipelineFailure::Busy
    );
    let mut seen = Vec::new();
    while let Some(event) = stream.next().await {
        let serialized = serde_json::to_string(&event).unwrap();
        assert_eq!(
            serde_json::from_str::<HandoffEvent>(&serialized).unwrap(),
            event
        );
        match event {
            HandoffEvent::Started { step: 1, .. } => {
                assert!(a.recorded_requests().is_empty());
                seen.push("first");
            }
            HandoffEvent::Agent {
                event: AgentEvent::Finished { .. },
                ..
            } => seen.push("reply"),
            HandoffEvent::Agent { .. } => {}
            HandoffEvent::Transferred { step: 1, from, to } => {
                assert_eq!((from.as_str(), to.as_str()), ("a", "b"));
                assert!(b.recorded_requests().is_empty());
                seen.push("transfer");
            }
            HandoffEvent::Started { step: 2, .. } => seen.push("second"),
            HandoffEvent::Finished { output } => {
                assert_eq!(output.message.text_content("").as_deref(), Some("answer"));
                assert_eq!(output.steps.len(), 2);
                assert!(pipeline.stream("a", Msg::user("released")).await.is_ok());
                seen.push("done");
            }
            _ => panic!("unexpected event"),
        }
    }
    assert_eq!(
        seen,
        ["first", "reply", "transfer", "second", "reply", "done"]
    );
}

#[tokio::test]
async fn cancel_before_dispatch_and_preserve_prior_replies() {
    let (pipeline, _, b) = streaming_pair();
    let mut stream = pipeline.stream("a", Msg::user("ask")).await.unwrap();
    while !matches!(
        stream.next().await.unwrap(),
        HandoffEvent::Transferred { .. }
    ) {}
    pipeline.clone().interrupt_handle().interrupt();
    let Some(HandoffEvent::Error { error }) = stream.next().await else {
        panic!("missing error")
    };
    assert_eq!(error.cause, PipelineFailure::Interrupted);
    assert_eq!(error.completed.len(), 1);
    assert_eq!(error.agent_name.as_deref(), Some("b"));
    assert!(b.recorded_requests().is_empty());
    assert!(stream.next().await.is_none());
}

#[tokio::test]
async fn agent_error_is_attributed_without_retry_or_return_to_sender() {
    let a = Arc::new(MockChatModel::new("a").with_response(transfer("b", "check")));
    let b = Arc::new(MockChatModel::new("b").with_error(ModelError::new("offline")));
    let error = team(&a, &b, 3)
        .run("a", Msg::user("task"))
        .await
        .unwrap_err();
    assert_eq!(error.completed.len(), 1);
    assert_eq!(error.agent_name.as_deref(), Some("b"));
    assert!(
        matches!(error.cause,PipelineFailure::Agent(err) if matches!(*err,AgentError::Model(_)))
    );
    assert_eq!(a.recorded_requests().len(), 1);
    assert_eq!(b.recorded_requests().len(), 1);
}

#[tokio::test]
async fn sender_tool_approval_stops_before_execution_or_transfer() {
    let model = Arc::new(
        MockChatModel::new("sender")
            .with_response(ChatResponse::finished(
                [ToolCallBlock::complete("call", "write", "{}")
                    .unwrap()
                    .into()],
                FinishReason::ToolCalls,
            ))
            .with_response(transfer("b", "check")),
    );
    let tool = Arc::new(
        MockTool::new(ToolDefinition::new("write", "write", json!({"type":"object"})).unwrap())
            .with_output("saved"),
    );
    let mut registry = ToolRegistry::new();
    registry.register_shared(tool.clone()).unwrap();
    let agent = ReActAgent::from_shared("a", model.clone(), ToolExecutor::new(registry))
        .unwrap()
        .with_memory(InMemoryMemory::new())
        .with_tool_confirmation_required("write");
    let idle = Arc::new(MockChatModel::new("b"));
    let pipeline = HandoffPipeline::new(
        vec![HandoffMember::react(agent, ["b"]), terminal("b", &idle)],
        1,
    )
    .unwrap();
    let error = pipeline.run("a", Msg::user("check")).await.unwrap_err();
    assert!(
        matches!(error.cause,PipelineFailure::Agent(err) if matches!(*err, AgentError::ToolConfirmationRequired { .. }))
    );
    assert!(error.completed.is_empty());
    assert!(tool.recorded_invocations().is_empty());
    assert_eq!(model.recorded_requests().len(), 1);
    assert!(idle.recorded_requests().is_empty());
}

#[tokio::test]
async fn dropping_at_transfer_unlocks_pipeline_without_dispatch() {
    let (pipeline, _, b) = streaming_pair();
    let mut stream = pipeline.stream("a", Msg::user("ask")).await.unwrap();
    while !matches!(
        stream.next().await.unwrap(),
        HandoffEvent::Transferred { .. }
    ) {}
    drop(stream);
    assert!(b.recorded_requests().is_empty());
    assert!(pipeline.stream("b", Msg::user("new")).await.is_ok());
}
