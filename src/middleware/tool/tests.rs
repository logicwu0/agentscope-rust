use std::sync::{Arc, Mutex};

use futures_util::StreamExt;
use serde_json::json;

use crate::*;

fn executor() -> (ToolExecutor, Arc<MockTool>) {
    let definition = ToolDefinition::new(
        "lookup",
        "Lookup by name",
        json!({"type":"object","required":["name"],"properties":{"name":{"type":"string"}}}),
    )
    .unwrap();
    let tool = Arc::new(MockTool::new(definition));
    let mut registry = ToolRegistry::new();
    registry.register_shared(tool.clone()).unwrap();
    (ToolExecutor::new(registry), tool)
}

fn lookup(id: &str, name: &str) -> ToolCallBlock {
    ToolCallBlock::complete(id, "lookup", json!({"name":name}).to_string()).unwrap()
}

#[derive(Default)]
struct Policy(Mutex<Vec<Option<String>>>);

impl ToolMiddleware for Policy {
    fn before_tool_call<'a>(&'a self, ctx: ToolCallContext<'a>) -> MiddlewareFuture<'a> {
        Box::pin(async move {
            assert_eq!(ctx.call.name(), "lookup");
            self.0
                .lock()
                .unwrap()
                .push(ctx.context.idempotency_key().map(str::to_owned));
            if ctx.input["name"] == "private" {
                return Err(MiddlewareError::new("not permitted").with_code("restricted"));
            }
            Ok(())
        })
    }

    fn after_tool_call<'a>(
        &'a self,
        _: ToolCallContext<'a>,
        output: &'a mut ToolResultOutput,
    ) -> ToolOutputFuture<'a> {
        Box::pin(async move {
            assert_eq!(*output, ToolResultOutput::from("raw"));
            *output = "filtered".into();
        })
    }
}

struct Outer;

impl ToolMiddleware for Outer {
    fn after_tool_call<'a>(
        &'a self,
        _: ToolCallContext<'a>,
        output: &'a mut ToolResultOutput,
    ) -> ToolOutputFuture<'a> {
        Box::pin(async move {
            assert_eq!(*output, ToolResultOutput::from("filtered"));
            *output = "safe".into();
        })
    }
}

#[tokio::test]
async fn validated_calls_wrap_dispatch_and_preserve_batch_order() {
    for mode in [ToolExecutionMode::Sequential, ToolExecutionMode::Concurrent] {
        let (executor, tool) = executor();
        tool.push_output(Ok("raw".into()));
        let policy = Arc::new(Policy::default());
        let executor = executor
            .with_mode(mode)
            .with_tool_middleware(Outer)
            .with_shared_tool_middleware(policy.clone());
        let calls = [
            lookup("blocked", "private"),
            ToolCallBlock::complete("invalid", "lookup", "{}").unwrap(),
            lookup("ok", "public"),
        ];
        let results = executor
            .execute_all(&calls, ToolContext::new())
            .await
            .unwrap();
        assert_eq!(results.len(), 3);
        for (call, result) in calls.iter().zip(&results) {
            assert_eq!((result.name(), result.id()), (call.name(), call.id()));
        }
        assert_eq!(results[0].state(), ToolResultState::Denied);
        assert_eq!(results[0].metadata["middleware"]["code"], "restricted");
        assert_eq!(results[1].metadata["error"]["code"], "tool_schema_mismatch");
        assert_eq!(results[2].state(), ToolResultState::Success);
        assert_eq!(*results[2].output(), ToolResultOutput::from("safe"));
        assert_eq!(*policy.0.lock().unwrap(), [None, None]);
        let invocations = tool.recorded_invocations();
        assert_eq!(invocations.len(), 1);
        assert_eq!(invocations[0].input, json!({"name":"public"}));
    }
}

fn confirmation_agent(name: &str) -> (ReActAgent, Arc<MockTool>, Arc<Policy>) {
    let (executor, tool) = executor();
    let policy = Arc::new(Policy::default());
    let model = MockChatModel::new("mock")
        .with_response(ChatResponse::finished(
            [ContentBlock::from(lookup("call", name))],
            FinishReason::ToolCalls,
        ))
        .with_stream([
            Ok(ChatEvent::TextDelta {
                block_id: "a".into(),
                delta: "done".into(),
            }),
            Ok(ChatEvent::Finished {
                reason: FinishReason::Completed,
            }),
        ]);
    let agent = ReActAgent::new("test", model, executor)
        .unwrap()
        .with_memory(InMemoryMemory::new())
        .with_tool_confirmation_required("lookup")
        .with_shared_tool_middleware(policy.clone());
    (agent, tool, policy)
}

async fn request_confirmation(agent: &ReActAgent) -> String {
    let Err(AgentError::ToolConfirmationRequired { checkpoint }) =
        agent.reply(Msg::user("task")).await
    else {
        panic!("expected confirmation")
    };
    checkpoint.reply_id().to_owned()
}

#[tokio::test]
async fn approval_does_not_bypass_policy_and_denial_by_user_skips_dispatch() {
    for approve in [false, true] {
        let (agent, tool, policy) = confirmation_agent("private");
        let id = request_confirmation(&agent).await;
        assert!(policy.0.lock().unwrap().is_empty());
        let decision = if approve {
            ToolConfirmation::approve("call")
        } else {
            ToolConfirmation::deny("call", "no")
        };
        let events = agent
            .stream_resume_tool_calls(id, vec![decision])
            .await
            .unwrap()
            .collect::<Vec<_>>()
            .await;
        assert!(events.iter().any(
            |event| matches!(event, Ok(AgentEvent::ToolFinished { result, .. })
            if result.state() == ToolResultState::Denied)
        ));
        assert!(matches!(
            events.last(),
            Some(Ok(AgentEvent::Finished { .. }))
        ));
        assert_eq!(policy.0.lock().unwrap().len(), usize::from(approve));
        assert!(tool.recorded_invocations().is_empty());
    }
}

struct DenyRetry;

impl ToolMiddleware for DenyRetry {
    fn before_tool_call<'a>(&'a self, _: ToolCallContext<'a>) -> MiddlewareFuture<'a> {
        Box::pin(async { Err(MiddlewareError::new("disabled")) })
    }
}

#[tokio::test]
async fn rejected_retries_cannot_resolve_an_uncertain_execution() {
    let (agent, tool, policy) = confirmation_agent("public");
    tool.push_output(Err(ToolError::in_doubt("unknown outcome")));
    tool.push_output(Ok("raw".into()));
    let id = request_confirmation(&agent).await;
    let error = agent
        .resume_tool_calls(&id, vec![ToolConfirmation::approve("call")])
        .await
        .unwrap_err();
    let AgentError::ToolExecutionInDoubt { checkpoint } = &error else {
        panic!("expected checkpoint")
    };
    let key = checkpoint.idempotency_key("call").unwrap();
    let blocked = agent.clone().with_tool_middleware(DenyRetry);
    assert_eq!(blocked.retry_tool_execution(&id).await.unwrap_err(), error);
    let events = blocked
        .stream_retry_tool_execution(&id)
        .await
        .unwrap()
        .collect::<Vec<_>>()
        .await;
    assert!(matches!(events.last(), Some(Ok(AgentEvent::Error { error: e, .. })) if e == &error));
    assert_eq!(tool.recorded_invocations().len(), 1);
    let events = agent
        .stream_retry_tool_execution(&id)
        .await
        .unwrap()
        .collect::<Vec<_>>()
        .await;
    assert!(events.iter().any(
        |event| matches!(event, Ok(AgentEvent::ToolFinished { result, .. })
        if *result.output() == ToolResultOutput::from("filtered"))
    ));
    assert!(matches!(
        events.last(),
        Some(Ok(AgentEvent::Finished { .. }))
    ));
    assert_eq!(*policy.0.lock().unwrap(), vec![Some(key.clone()); 4]);
    let invocations = tool.recorded_invocations();
    assert_eq!(invocations.len(), 2);
    assert!(
        invocations
            .iter()
            .all(|inv| inv.context.idempotency_key() == Some(key.as_str()))
    );
}
