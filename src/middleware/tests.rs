use std::sync::{Arc, Mutex};

use futures_util::StreamExt;

use crate::*;

fn agent(model: Arc<MockChatModel>) -> ReActAgent {
    ReActAgent::from_shared("test", model, ToolExecutor::new(ToolRegistry::new())).unwrap()
}

struct Reference;

impl ContextAugmenter for Reference {
    fn augment<'a>(&'a self, _: ContextInput<'a>) -> ContextAugmentationFuture<'a> {
        Box::pin(async { Ok(vec!["reference".into()]) })
    }
}

#[derive(Clone, Default)]
struct Trace(Arc<Mutex<Vec<&'static str>>>);

impl AgentHook for Trace {
    fn on_event<'a>(&'a self, event: &'a AgentHookEvent) -> AgentHookFuture<'a> {
        Box::pin(async move {
            match event {
                AgentHookEvent::BeforeModelCall { request, .. } => {
                    assert_eq!(request.options.seed, Some(2));
                    assert_eq!(request.options.max_tokens, Some(100));
                    self.0.lock().unwrap().push("send");
                }
                AgentHookEvent::AfterModelCall { .. } => self.0.lock().unwrap().push("accepted"),
                _ => {}
            }
            Ok(())
        })
    }
}

struct Layer(&'static str, u64, Trace);

impl ModelMiddleware for Layer {
    fn before_model_call<'a>(&'a self, mut ctx: ModelRequestContext<'a>) -> MiddlewareFuture<'a> {
        Box::pin(async move {
            assert_eq!((ctx.agent_name, ctx.step), ("test", 1));
            assert_eq!(ctx.request().options.seed, Some(self.1 - 1));
            assert!(ctx.request().messages.iter().any(|msg| {
                msg.text_content("")
                    .is_some_and(|s| s.ends_with("reference"))
            }));
            ctx.options_mut().seed = Some(self.1);
            ctx.add_system_instruction(self.0);
            self.2.0.lock().unwrap().push(self.0);
            Ok(())
        })
    }

    fn after_model_call<'a>(&'a self, ctx: ModelResponseContext<'a>) -> MiddlewareFuture<'a> {
        Box::pin(async move {
            assert_eq!((ctx.agent_name, ctx.step), ("test", 1));
            assert_eq!(ctx.response.finish_reason, Some(FinishReason::Completed));
            self.2.0.lock().unwrap().push(self.0);
            Ok(())
        })
    }
}

#[tokio::test]
async fn layers_wrap_each_step_without_changing_history_or_defaults() {
    let model = Arc::new(
        MockChatModel::new("mock")
            .with_response(ChatResponse::completed([ContentBlock::from("done")]))
            .with_stream([
                Ok(ChatEvent::TextDelta {
                    block_id: "a".into(),
                    delta: "done".into(),
                }),
                Ok(ChatEvent::Finished {
                    reason: FinishReason::Completed,
                }),
            ]),
    );
    let trace = Trace::default();
    let memory = Arc::new(InMemoryMemory::new());
    let agent = agent(model.clone())
        .with_shared_memory(memory.clone())
        .with_options(GenerateOptions::new().with_seed(0))
        .with_token_budget(TokenBudget::new(4096, 100).unwrap())
        .with_system_prompt("base")
        .with_context_augmenter(Reference)
        .with_model_middleware(Layer("outer", 1, trace.clone()))
        .with_shared_model_middleware(Arc::new(Layer("inner", 2, trace.clone())))
        .with_hook(trace.clone());
    assert_eq!(agent.model_middleware().len(), 2);
    agent.reply(Msg::user("task")).await.unwrap();
    let events = agent
        .stream(Msg::user("next"))
        .await
        .unwrap()
        .collect::<Vec<_>>()
        .await;
    assert!(matches!(
        events.last(),
        Some(Ok(AgentEvent::Finished { .. }))
    ));
    let order = ["outer", "inner", "send", "inner", "outer", "accepted"];
    assert_eq!(*trace.0.lock().unwrap(), order.repeat(2));
    let requests = model.recorded_requests();
    assert_eq!(requests.len(), 2);
    for request in requests {
        for (msg, expected) in request.messages.iter().zip(["base", "outer", "inner"]) {
            assert_eq!(msg.role, Role::System);
            assert_eq!(msg.text_content("").as_deref(), Some(expected));
        }
        assert_eq!(request.messages[3].role, Role::User);
        assert_eq!(request.options.seed, Some(2));
    }
    assert_eq!(memory.messages().await.unwrap().len(), 4);
    assert!(
        !serde_json::to_string(&agent.snapshot().await.unwrap())
            .unwrap()
            .contains("outer")
    );
}

struct Reject;

impl ModelMiddleware for Reject {
    fn before_model_call<'a>(&'a self, _: ModelRequestContext<'a>) -> MiddlewareFuture<'a> {
        Box::pin(async { Err(MiddlewareError::new("denied").with_code("policy")) })
    }
}

#[tokio::test]
async fn rejection_stops_later_layers_and_the_model_in_both_modes() {
    let model = Arc::new(MockChatModel::new("mock"));
    let agent = agent(model.clone())
        .with_model_middleware(Reject)
        .with_model_middleware(Layer("unreachable", 1, Trace::default()));
    let error = agent.reply(Msg::user("task")).await.unwrap_err();
    assert_eq!(
        error,
        AgentError::Middleware(MiddlewareError::new("denied").with_code("policy"))
    );
    let json = serde_json::to_string(&error).unwrap();
    assert_eq!(serde_json::from_str::<AgentError>(&json).unwrap(), error);
    let events = agent
        .stream(Msg::user("task"))
        .await
        .unwrap()
        .collect::<Vec<_>>()
        .await;
    assert!(
        matches!(&events[..], [Ok(AgentEvent::Error { step: Some(1), error: e, .. })] if e == &error)
    );
    assert!(model.recorded_requests().is_empty());
}

struct StepPolicy;

impl ModelMiddleware for StepPolicy {
    fn before_model_call<'a>(&'a self, mut ctx: ModelRequestContext<'a>) -> MiddlewareFuture<'a> {
        Box::pin(async move {
            ctx.add_system_instruction(format!("step {}", ctx.step));
            Ok(())
        })
    }
}

fn tool_agent() -> (ReActAgent, Arc<MockChatModel>, Arc<MockTool>) {
    let model = Arc::new(
        MockChatModel::new("mock")
            .with_response(ChatResponse::finished(
                [ContentBlock::from(
                    ToolCallBlock::complete("call", "lookup", "{}").unwrap(),
                )],
                FinishReason::ToolCalls,
            ))
            .with_response(ChatResponse::completed([ContentBlock::from("done")]))
            .with_stream([
                Ok(ChatEvent::ToolCallDelta {
                    tool_call_id: "call".into(),
                    tool_name: "lookup".into(),
                    delta: "{}".into(),
                }),
                Ok(ChatEvent::Finished {
                    reason: FinishReason::ToolCalls,
                }),
            ]),
    );
    let definition =
        ToolDefinition::new("lookup", "lookup", serde_json::json!({"type":"object"})).unwrap();
    let tool = Arc::new(MockTool::new(definition).with_output("result"));
    let mut registry = ToolRegistry::new();
    registry.register_shared(tool.clone()).unwrap();
    let agent = ReActAgent::from_shared("test", model.clone(), ToolExecutor::new(registry))
        .unwrap()
        .with_memory(InMemoryMemory::new());
    (agent, model, tool)
}

#[tokio::test]
async fn approval_resumes_with_a_fresh_step_policy() {
    let (agent, model, tool) = tool_agent();
    let agent = agent
        .with_tool_confirmation_required("lookup")
        .with_model_middleware(StepPolicy);
    let Err(AgentError::ToolConfirmationRequired { checkpoint }) =
        agent.reply(Msg::user("task")).await
    else {
        panic!("expected confirmation")
    };
    assert!(tool.recorded_invocations().is_empty());
    agent
        .resume_tool_calls(
            checkpoint.reply_id(),
            vec![ToolConfirmation::approve("call")],
        )
        .await
        .unwrap();
    assert_eq!(tool.recorded_invocations().len(), 1);
    let requests = model.recorded_requests();
    assert_eq!(requests.len(), 2);
    for (request, expected) in requests.iter().zip(["step 1", "step 2"]) {
        assert_eq!(
            request.messages[0].text_content("").as_deref(),
            Some(expected)
        );
        assert_eq!(request.messages[1].role, Role::User);
    }
}

struct RejectTools;

impl ModelMiddleware for RejectTools {
    fn after_model_call<'a>(&'a self, ctx: ModelResponseContext<'a>) -> MiddlewareFuture<'a> {
        Box::pin(async move {
            assert_eq!(ctx.response.tool_calls().count(), 1);
            Err(MiddlewareError::new("no tools"))
        })
    }
}

#[tokio::test]
async fn rejected_output_never_reaches_history_or_tools() {
    let (agent, _, tool) = tool_agent();
    let memory = Arc::new(InMemoryMemory::new());
    let agent = agent
        .with_shared_memory(memory.clone())
        .with_model_middleware(RejectTools);
    let error = agent.reply(Msg::user("task")).await.unwrap_err();
    assert_eq!(
        error,
        AgentError::Middleware(MiddlewareError::new("no tools"))
    );
    let events = agent
        .stream(Msg::user("next"))
        .await
        .unwrap()
        .collect::<Vec<_>>()
        .await;
    assert!(matches!(events.last(), Some(Ok(AgentEvent::Error { error: e, .. })) if e == &error));
    assert!(tool.recorded_invocations().is_empty());
    let messages = memory.messages().await.unwrap();
    assert_eq!(messages.len(), 2);
    assert!(messages.iter().all(|msg| msg.role == Role::User));
}

struct Oversized;

impl ModelMiddleware for Oversized {
    fn before_model_call<'a>(&'a self, mut ctx: ModelRequestContext<'a>) -> MiddlewareFuture<'a> {
        Box::pin(async move {
            ctx.add_system_instruction("policy ".repeat(1000));
            Ok(())
        })
    }
}

#[tokio::test]
async fn middleware_cannot_bypass_the_budget() {
    let model = Arc::new(MockChatModel::new("mock"));
    let agent = agent(model.clone())
        .with_token_budget(TokenBudget::new(100, 10).unwrap())
        .with_model_middleware(Oversized);
    assert!(matches!(
        agent.reply(Msg::user("task")).await,
        Err(AgentError::TokenBudget(_))
    ));
    assert!(model.recorded_requests().is_empty());
}

struct Waiting(tokio::sync::Notify);

impl ModelMiddleware for Waiting {
    fn before_model_call<'a>(&'a self, _: ModelRequestContext<'a>) -> MiddlewareFuture<'a> {
        Box::pin(async {
            self.0.notify_one();
            std::future::pending().await
        })
    }
}

#[tokio::test]
async fn pending_middleware_is_interruptible() {
    let model = Arc::new(MockChatModel::new("mock"));
    let layer = Arc::new(Waiting(tokio::sync::Notify::new()));
    let agent = agent(model.clone()).with_shared_model_middleware(layer.clone());
    let handle = agent.interrupt_handle();
    let (result, ()) = tokio::join!(agent.reply(Msg::user("task")), async {
        layer.0.notified().await;
        handle.interrupt();
    });
    assert!(matches!(result, Err(AgentError::Interrupted)));
    assert!(model.recorded_requests().is_empty());
}
