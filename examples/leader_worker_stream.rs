//! Offline, scripted plan, worker streams and leader synthesis.
use agentscope::{
    Agent, AgentEvent, ChatEvent, ChatResponse, FinishReason, LeaderWorkerEvent as Event,
    LeaderWorkerPipeline, MockChatModel, Msg, ReActAgent, StructuredOutputBlock, ToolExecutor,
    ToolRegistry,
};
use futures_util::StreamExt;
use serde_json::json;
use std::{error::Error, sync::Arc};

fn scripted(name: &str, parts: &[&str]) -> MockChatModel {
    let deltas = parts.iter().map(|text| {
        Ok(ChatEvent::TextDelta {
            block_id: "answer".into(),
            delta: (*text).into(),
        })
    });
    MockChatModel::new(name).with_stream(deltas.chain([Ok(ChatEvent::Finished {
        reason: FinishReason::Completed,
    })]))
}

fn worker(name: &str, answer: &str) -> Result<Arc<dyn Agent>, Box<dyn Error>> {
    Ok(Arc::new(ReActAgent::new(
        name,
        scripted(name, &[answer]),
        ToolExecutor::new(ToolRegistry::new()),
    )?))
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn Error>> {
    let plan = StructuredOutputBlock::complete(
        json!({}),
        json!({
            "assignments": [
                {"worker":"editor","task":"Draft a June 12 registration notice."},
                {"worker":"reviewer","task":"Check what details a June 12 notice lacks."}
            ]
        }),
    )?;
    let leader = scripted(
        "leader",
        &[
            "Registration opens June 12.",
            " Confirm the time zone before publishing.",
        ],
    )
    .with_response(ChatResponse::completed([plan.into()]));
    let team = LeaderWorkerPipeline::new(
        leader,
        vec![
            (
                worker("editor", "Registration opens June 12.")?,
                "Draft notices".into(),
            ),
            (
                worker("reviewer", "Missing time zone.")?,
                "Check notices".into(),
            ),
        ],
        2,
    )?;
    let mut stream = team
        .stream(Msg::user("Draft and check a June 12 registration notice."))
        .await?;
    while let Some(event) = stream.next().await {
        match event {
            Event::PlanReady { plan } => {
                for item in plan.assignments {
                    println!("Task for {}: {}", item.worker, item.task);
                }
            }
            Event::WorkerStarted { agent_name, .. } => println!("Starting {agent_name}"),
            Event::WorkerEvent {
                agent_name,
                event: AgentEvent::TextDelta { delta, .. },
                ..
            } => println!("{agent_name}: {delta}"),
            Event::WorkerEvent { .. } => {} // Do not print private reasoning or tool payloads.
            Event::WorkerFinished { result } => println!("Finished {}", result.agent_name),
            Event::SynthesisStarted => println!("Synthesizing..."),
            Event::SynthesisDelta { delta, .. } => println!("Leader delta: {delta}"),
            Event::Finished { output } => println!(
                "Final: {}",
                output.message.text_content("").unwrap_or_default()
            ),
            Event::Error { error } => return Err(error.into()),
        }
    }
    Ok(())
}
