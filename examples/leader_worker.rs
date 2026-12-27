//! Offline one-round delegation. All model responses are scripted.
use std::{error::Error, sync::Arc};

use agentscope::{
    Agent, ChatResponse, ContentBlock, LeaderWorkerPipeline, MockChatModel, Msg,
    ParallelBranchOutcome, ReActAgent, StructuredOutputBlock, ToolExecutor, ToolRegistry,
};
use serde_json::json;

fn worker(name: &str, answer: &str) -> Result<Arc<dyn Agent>, Box<dyn Error>> {
    let model = MockChatModel::new(name)
        .with_response(ChatResponse::completed([ContentBlock::from(answer)]));
    Ok(Arc::new(ReActAgent::new(
        name,
        model,
        ToolExecutor::new(ToolRegistry::new()),
    )?))
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn Error>> {
    let plan = StructuredOutputBlock::complete(
        json!({"type":"object"}),
        json!({
            "assignments": [
                {"worker":"editor","task":"Draft a short registration opening notice for June 12."},
                {"worker":"reviewer","task":"Identify what is missing from a June 12 registration notice."}
            ]
        }),
    )?;
    let leader = MockChatModel::new("leader")
        .with_response(ChatResponse::completed([plan.into()]))
        .with_response(ChatResponse::completed([ContentBlock::from(
            "Registration opens June 12. Confirm the time and time zone before publishing.",
        )]));
    let team = LeaderWorkerPipeline::new(
        leader,
        vec![
            (
                worker("reviewer", "The time and time zone are missing.")?,
                "Check missing details".into(),
            ),
            (
                worker("editor", "Registration opens June 12.")?,
                "Write concise notices".into(),
            ),
        ],
        2,
    )?;
    let output = team
        .run(Msg::user(
            "Write and check a registration notice for June 12.",
        ))
        .await?;
    for (assignment, result) in output.plan.assignments.iter().zip(&output.branches) {
        println!("{}: {}", assignment.worker, assignment.task);
        if let ParallelBranchOutcome::Completed(message) = &result.outcome {
            println!("  {}", message.text_content("").unwrap_or_default());
        }
    }
    println!(
        "Leader: {}",
        output.message.text_content("").unwrap_or_default()
    );
    Ok(())
}
