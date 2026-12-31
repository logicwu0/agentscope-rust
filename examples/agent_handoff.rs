//! Offline peer-to-peer support handoff. No classifier or leader is involved.
use agentscope::{
    ChatResponse, ContentBlock, HandoffMember, HandoffPipeline, MockChatModel, Msg, ReActAgent,
    StructuredOutputBlock, ToolExecutor, ToolRegistry,
};
use serde_json::json;
use std::{error::Error, sync::Arc};

fn transfer(target: &str, message: &str) -> Result<ChatResponse, Box<dyn Error>> {
    let decision =
        StructuredOutputBlock::complete(json!({}), json!({"target": target, "message": message}))?;
    Ok(ChatResponse::completed([decision.into()]))
}

fn agent(name: &str, response: ChatResponse) -> Result<ReActAgent, Box<dyn Error>> {
    Ok(ReActAgent::new(
        name,
        MockChatModel::new(name).with_response(response),
        ToolExecutor::new(ToolRegistry::new()),
    )?)
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn Error>> {
    let triage = agent(
        "triage",
        transfer("billing", "Check the status of invoice 42.")?,
    )?;
    let billing = agent("billing", transfer("records", "Was invoice 42 paid?")?)?;
    let records = agent(
        "records",
        ChatResponse::completed([ContentBlock::from("Invoice 42 was paid on June 12.")]),
    )?;
    let team = HandoffPipeline::new(
        vec![
            HandoffMember::react(triage, ["billing", "records"]),
            HandoffMember::react(billing, ["records"]),
            HandoffMember::terminal(Arc::new(records)),
        ],
        2,
    )?;
    let output = team
        .run("triage", Msg::user("Is invoice 42 still outstanding?"))
        .await?;
    for step in output.steps {
        println!("Step {}: {}", step.step, step.agent_name);
    }
    println!(
        "Answer: {}",
        output.message.text_content("").unwrap_or_default()
    );
    Ok(())
}
