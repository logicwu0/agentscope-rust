//! Offline model middleware example. No network or credentials required.
use agentscope::{
    ChatResponse, ContentBlock, MiddlewareError, MiddlewareFuture, MockChatModel, ModelMiddleware,
    ModelRequestContext, ModelResponseContext, Msg, ReActAgent, ToolExecutor, ToolRegistry,
};
use std::sync::Arc;

struct BriefAnswers;

impl ModelMiddleware for BriefAnswers {
    fn before_model_call<'a>(&'a self, mut ctx: ModelRequestContext<'a>) -> MiddlewareFuture<'a> {
        Box::pin(async move {
            ctx.add_system_instruction("Answer in one short sentence. Do not call tools.");
            ctx.options_mut().max_tokens = Some(64);
            Ok(())
        })
    }

    fn after_model_call<'a>(&'a self, ctx: ModelResponseContext<'a>) -> MiddlewareFuture<'a> {
        Box::pin(async move {
            if ctx.response.tool_calls().next().is_some() {
                return Err(MiddlewareError::new("Expected a direct answer").with_code("no_tools"));
            }
            Ok(())
        })
    }
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let model = Arc::new(
        MockChatModel::new("offline").with_response(ChatResponse::completed([ContentBlock::from(
            "Middleware can adjust requests and check responses.",
        )])),
    );
    let agent = ReActAgent::from_shared(
        "guide",
        model.clone(),
        ToolExecutor::new(ToolRegistry::new()),
    )?
    .with_model_middleware(BriefAnswers);
    let answer = agent.reply(Msg::user("What can middleware do?")).await?;
    let request = &model.recorded_requests()[0];
    println!(
        "Instruction: {}",
        request.messages[0].text_content("").unwrap_or_default()
    );
    println!("Output limit: {:?}", request.options.max_tokens);
    println!("Reply: {}", answer.text_content("").unwrap_or_default());
    Ok(())
}
