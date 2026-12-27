//! Offline delegation: an editor asks a reviewer, then answers the user.
use std::sync::Arc;

use agentscope::{
    AgentTool, ChatResponse, ContentBlock, FinishReason, MockChatModel, Msg, ReActAgent,
    ToolCallBlock, ToolExecutor, ToolRegistry, ToolResultOutput,
};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let reviewer = ReActAgent::new(
        "reviewer",
        MockChatModel::new("reviewer-model").with_response(ChatResponse::completed([
            ContentBlock::from("Use an absolute date instead of 'tomorrow'."),
        ])),
        ToolExecutor::new(ToolRegistry::new()),
    )?;
    let mut registry = ToolRegistry::new();
    registry.register(AgentTool::new(
        "review_draft",
        "Review a draft for clarity",
        reviewer,
    )?)?;

    // The first scripted model turn requests a review. The next sees its result.
    let model = Arc::new(
        MockChatModel::new("editor-model")
            .with_response(ChatResponse::finished(
                [ToolCallBlock::complete(
                    "review-1",
                    "review_draft",
                    r#"{"task":"Check this notice for clarity: Registration opens tomorrow."}"#,
                )?
                .into()],
                FinishReason::ToolCalls,
            ))
            .with_response(ChatResponse::completed([ContentBlock::from(
                "Registration opens on June 12.",
            )])),
    );
    let editor = ReActAgent::from_shared("editor", model.clone(), ToolExecutor::new(registry))?;
    let reply = editor
        .reply(Msg::user(
            "Today is June 11. Improve this notice: Registration opens tomorrow.",
        ))
        .await?;
    let requests = model.recorded_requests();
    for message in &requests[1].messages {
        for block in &message.content {
            if let ContentBlock::ToolResult(result) = block {
                if let ToolResultOutput::Text(review) = result.output() {
                    println!("Reviewer: {review}");
                }
            }
        }
    }
    println!("Editor: {}", reply.text_content("").unwrap_or_default());
    Ok(())
}
