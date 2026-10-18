//! Run with: cargo run -p agentscope-experience --example recall
use agentscope::{
    ChatResponse, ContentBlock, MockChatModel, Msg, ReActAgent, ToolExecutor, ToolRegistry,
};
use agentscope_experience::{Experience, KeywordExperienceRecall};
use std::sync::Arc;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let recall = KeywordExperienceRecall::new(
        vec![Experience {
            keywords: vec!["分页".into(), "page".into()],
            text: "统计分页结果时，先遍历全部页面，再计算总量。".into(),
        }],
        1,
    );
    let model = Arc::new(
        MockChatModel::new("offline").with_response(ChatResponse::completed([ContentBlock::from(
            "Mock reply; not an effectiveness evaluation.",
        )])),
    );
    let agent = ReActAgent::from_shared(
        "researcher",
        model.clone(),
        ToolExecutor::new(ToolRegistry::new()),
    )?
    .with_context_augmenter(recall);
    agent.reply(Msg::user("如何统计分页结果？")).await?;
    for message in &model.recorded_requests()[0].messages {
        println!(
            "{}: {}",
            message.role,
            message.text_content("\n").unwrap_or_default()
        );
    }
    Ok(())
}
