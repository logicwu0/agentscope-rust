use std::sync::Arc;

use futures_util::StreamExt;
use serde_json::json;

use crate::*;

fn worker(model: Arc<MockChatModel>) -> ReActAgent {
    ReActAgent::from_shared("specialist", model, ToolExecutor::new(ToolRegistry::new())).unwrap()
}

fn delegate() -> ToolCallBlock {
    ToolCallBlock::complete("task-1", "ask", r#"{"task":"Review this"}"#).unwrap()
}

fn executor(tool: AgentTool) -> ToolExecutor {
    let mut registry = ToolRegistry::new();
    registry.register(tool).unwrap();
    ToolExecutor::new(registry)
}

#[tokio::test]
async fn parent_delegates_only_the_task_and_receives_only_public_output() {
    let child = Arc::new(
        MockChatModel::new("child").with_response(ChatResponse::completed([
            ThinkingBlock::new("private reasoning").into(),
            ContentBlock::from("Looks good"),
            StructuredOutputBlock::complete(json!({}), json!({"score":9}))
                .unwrap()
                .into(),
        ])),
    );
    let tool = AgentTool::new("ask", "Review a draft", worker(child.clone())).unwrap();
    let parent = Arc::new(
        MockChatModel::new("parent")
            .with_response(ChatResponse::finished(
                [delegate().into()],
                FinishReason::ToolCalls,
            ))
            .with_response(ChatResponse::completed([ContentBlock::from("Approved")])),
    );
    let agent = ReActAgent::from_shared("editor", parent.clone(), executor(tool))
        .unwrap()
        .with_system_prompt("private instructions");
    let answer = agent
        .reply(Msg::user("original user request"))
        .await
        .unwrap();
    assert_eq!(answer.text_content("").as_deref(), Some("Approved"));
    let tasks = child.recorded_requests();
    assert_eq!(tasks.len(), 1);
    let [task] = &tasks[0].messages[..] else {
        panic!("expected only the delegated task")
    };
    assert_eq!(task.role, Role::User);
    assert_eq!(task.text_content("").as_deref(), Some("Review this"));
    assert!(task.metadata.is_empty());
    let requests = parent.recorded_requests();
    assert_eq!(requests.len(), 2);
    assert_eq!(requests[0].tools[0].name, "ask");
    let [ContentBlock::ToolResult(result)] = &requests[1].messages.last().unwrap().content[..]
    else {
        panic!("missing observation")
    };
    assert_eq!((result.id(), result.name()), ("task-1", "ask"));
    assert_eq!(
        *result.output(),
        ToolResultOutput::from("Looks good\n{\"score\":9}")
    );
    assert!(
        !serde_json::to_string(&requests[1])
            .unwrap()
            .contains("private reasoning")
    );
}

#[tokio::test]
async fn invalid_tasks_never_reach_the_worker() {
    let child = Arc::new(MockChatModel::new("child"));
    assert!(AgentTool::new(" ", "Review", worker(child.clone())).is_err());
    let tool = AgentTool::new("ask", "Review", worker(child.clone())).unwrap();
    let executor = executor(tool.clone());
    for input in [
        json!({}),
        json!({"task":2}),
        json!({"task":" \t"}),
        json!({"task":"ok","extra":true}),
    ] {
        let call = ToolCallBlock::complete("bad", "ask", input.to_string()).unwrap();
        let result = executor
            .execute_one(&call, ToolContext::new())
            .await
            .unwrap();
        assert_eq!(result.metadata["error"]["code"], "tool_schema_mismatch");
        let err = tool.execute(input, ToolContext::new()).await.unwrap_err();
        assert_eq!(err.code.as_deref(), Some("invalid_tool_input"));
    }
    assert!(child.recorded_requests().is_empty());
}

#[tokio::test]
async fn streaming_parent_waits_for_approval_and_emits_one_worker_result() {
    let child = Arc::new(
        MockChatModel::new("child")
            .with_response(ChatResponse::completed([ContentBlock::from("reviewed")])),
    );
    let tool = AgentTool::from_shared("ask", "Review", Arc::new(worker(child.clone()))).unwrap();
    let model = MockChatModel::new("parent")
        .with_stream([
            Ok(ChatEvent::ToolCallDelta {
                tool_call_id: "task-1".into(),
                tool_name: "ask".into(),
                delta: delegate().input().into(),
            }),
            Ok(ChatEvent::Finished {
                reason: FinishReason::ToolCalls,
            }),
        ])
        .with_stream([
            Ok(ChatEvent::TextDelta {
                block_id: "a".into(),
                delta: "done".into(),
            }),
            Ok(ChatEvent::Finished {
                reason: FinishReason::Completed,
            }),
        ]);
    let agent = ReActAgent::new("editor", model, executor(tool))
        .unwrap()
        .with_memory(InMemoryMemory::new())
        .with_tool_confirmation_required("ask");
    let events = agent
        .stream(Msg::user("go"))
        .await
        .unwrap()
        .collect::<Vec<_>>()
        .await;
    let Some(Ok(AgentEvent::ToolConfirmationRequired { checkpoint, .. })) = events.last() else {
        panic!("expected approval checkpoint")
    };
    assert!(child.recorded_requests().is_empty());
    let events = agent
        .stream_resume_tool_calls(
            checkpoint.reply_id(),
            vec![ToolConfirmation::approve("task-1")],
        )
        .await
        .unwrap()
        .collect::<Vec<_>>()
        .await;
    assert!(matches!(
        events.last(),
        Some(Ok(AgentEvent::Finished { .. }))
    ));
    assert_eq!(
        events
            .iter()
            .filter(|e| matches!(e, Ok(AgentEvent::ToolFinished { result, .. })
        if *result.output() == ToolResultOutput::from("reviewed")))
            .count(),
        1
    );
    assert_eq!(child.recorded_requests().len(), 1);
    assert!(child.recorded_requests()[0].messages[0].metadata.is_empty());
}

#[tokio::test]
async fn worker_failures_do_not_expose_diagnostics_or_private_blocks() {
    let child = Arc::new(
        MockChatModel::new("child")
            .with_error(ModelError::new("sensitive provider diagnostics"))
            .with_response(ChatResponse::completed([ThinkingBlock::new(
                "sensitive thoughts",
            )
            .into()])),
    );
    let executor = executor(AgentTool::new("ask", "Review", worker(child)).unwrap());
    for code in ["agent_failed", "invalid_agent_reply"] {
        let result = executor
            .execute_one(&delegate(), ToolContext::new())
            .await
            .unwrap();
        assert_eq!(result.state(), ToolResultState::Error);
        assert_eq!(result.metadata["error"]["code"], code);
        assert!(
            !serde_json::to_string(&result)
                .unwrap()
                .contains("sensitive")
        );
    }
}

struct PauseOnce(std::sync::atomic::AtomicBool);

impl ModelMiddleware for PauseOnce {
    fn before_model_call<'a>(&'a self, _: ModelRequestContext<'a>) -> MiddlewareFuture<'a> {
        Box::pin(async move {
            if self.0.swap(false, std::sync::atomic::Ordering::SeqCst) {
                std::future::pending::<()>().await;
            }
            Ok(())
        })
    }
}

#[tokio::test]
async fn dropping_a_pending_delegation_frees_the_shared_slot() {
    let model = Arc::new(
        MockChatModel::new("child")
            .with_response(ChatResponse::completed([ContentBlock::from("done")])),
    );
    let child = worker(model.clone()).with_model_middleware(PauseOnce(true.into()));
    let tool = AgentTool::new("ask", "Review", child).unwrap();
    let other = tool.clone();
    let mut first = tool.invoke(&delegate(), ToolContext::new());
    assert!(futures_util::poll!(&mut first).is_pending());
    let busy = other
        .invoke(&delegate(), ToolContext::new())
        .await
        .unwrap_err();
    assert_eq!(busy.code.as_deref(), Some("agent_busy"));
    assert!(busy.retryable);
    drop(first);
    let result = other.invoke(&delegate(), ToolContext::new()).await.unwrap();
    assert_eq!(*result.output(), ToolResultOutput::from("done"));
    assert_eq!(model.recorded_requests().len(), 1);
}

#[tokio::test]
async fn child_approval_remains_separate_and_never_auto_executes() {
    let model = MockChatModel::new("child").with_response(ChatResponse::finished(
        [ToolCallBlock::complete("sensitive-id", "write", "{}")
            .unwrap()
            .into()],
        FinishReason::ToolCalls,
    ));
    let tool = Arc::new(MockTool::new(
        ToolDefinition::new("write", "Write", json!({})).unwrap(),
    ));
    let mut registry = ToolRegistry::new();
    registry.register_shared(tool.clone()).unwrap();
    let child = ReActAgent::new("child", model, ToolExecutor::new(registry))
        .unwrap()
        .with_memory(InMemoryMemory::new())
        .with_tool_confirmation_required("write");
    let adapter = AgentTool::new("ask", "Review", child).unwrap();
    let error = adapter
        .invoke(&delegate(), ToolContext::new())
        .await
        .unwrap_err();
    assert_eq!(error.code.as_deref(), Some("agent_confirmation_required"));
    assert!(!error.message.contains("sensitive-id"));
    assert!(tool.recorded_invocations().is_empty());
}

#[test]
fn uncertain_worker_errors_preserve_the_reconciliation_signal() {
    let confirmation = PendingToolCalls::new("reply".into(), 1, vec![delegate()]);
    let checkpoint = PendingToolExecution::new(
        "private-id".into(),
        confirmation,
        vec![ToolConfirmation::approve("task-1")],
    );
    for error in [
        AgentError::ToolExecutionInDoubt { checkpoint },
        AgentError::Tool(ToolError::in_doubt("private-id")),
    ] {
        let result = super::worker_error(error);
        assert!(result.is_in_doubt());
        assert!(!result.retryable);
        assert!(!result.message.contains("private-id"));
    }
}
