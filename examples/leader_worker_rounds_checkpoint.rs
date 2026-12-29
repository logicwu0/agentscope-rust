//! Pause at a round boundary and resume from saved reports, without a live model.

use agentscope::{
    ChatEvent, ChatResponse, DelegationEvent, DelegationStore, FinishReason,
    InMemoryDelegationStore, LeaderWorkerPipeline, MockChatModel, ModelDelegationPolicy, Msg,
    ReActAgent, StateKey, StructuredOutputBlock, ToolExecutor, ToolRegistry,
};
use futures_util::StreamExt;
use serde_json::json;
use std::{error::Error, sync::Arc};

fn plan(worker: &str, task: &str) -> Result<ChatResponse, Box<dyn Error>> {
    let block = StructuredOutputBlock::complete(
        json!({}),
        json!({"assignments":[{"worker":worker,"task":task}]}),
    )?;
    Ok(ChatResponse::completed([block.into()]))
}

fn streamed(name: &str, answer: &str) -> MockChatModel {
    MockChatModel::new(name).with_stream([
        Ok(ChatEvent::TextDelta {
            block_id: "text".into(),
            delta: answer.into(),
        }),
        Ok(ChatEvent::Finished {
            reason: FinishReason::Completed,
        }),
    ])
}

fn worker(name: &str, answer: &str) -> Result<Arc<ReActAgent>, Box<dyn Error>> {
    Ok(Arc::new(ReActAgent::new(
        name,
        streamed(name, answer),
        ToolExecutor::new(ToolRegistry::new()),
    )?))
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn Error>> {
    let leader = streamed("leader", "Registration opens June 12 at 09:00 UTC.")
        .with_response(plan("editor", "Draft a June 12 registration notice.")?)
        .with_response(plan(
            "reviewer",
            "Check this draft against the 09:00 UTC brief: Registration opens June 12.",
        )?);
    let team = LeaderWorkerPipeline::new(
        leader,
        vec![
            (
                worker("editor", "Registration opens June 12.")?,
                "Draft notices".into(),
            ),
            (
                worker("reviewer", "Add 09:00 UTC.")?,
                "Check details".into(),
            ),
        ],
        2,
    )?;
    let store = InMemoryDelegationStore::new();
    let key = StateKey::new("demo", "two-round-notice")?;
    let policy = &ModelDelegationPolicy;
    let mut events = team
        .stream_rounds_checkpointed(
            &store,
            key.clone(),
            Msg::user("Announce registration on June 12 at 09:00 UTC."),
            policy,
            2,
        )
        .await?;
    while let Some(event) = events.next().await {
        match event {
            DelegationEvent::RoundFinished { round: 1 } => break,
            DelegationEvent::Error { error } => return Err(error.into()),
            _ => {}
        }
    }
    drop(events);
    let saved = store.load(&key).await?.ok_or("missing checkpoint")?;
    assert_eq!(saved.checkpoint.rounds.len(), 1);
    println!("Round 1 saved at revision {}. Resuming…", saved.revision);
    let mut resumed = team
        .resume_rounds_checkpointed_stream(&store, key.clone(), policy)
        .await?;
    while let Some(event) = resumed.next().await {
        match event {
            DelegationEvent::PlanReady { round, plan } => {
                assert_eq!(round, 2);
                println!("Round {round}: {}", plan.assignments[0].worker);
            }
            DelegationEvent::SynthesisDelta { delta, .. } => print!("{delta}"),
            DelegationEvent::Finished { output } => {
                let record = store.load(&key).await?.ok_or("missing result")?;
                assert_eq!(record.checkpoint.finished_output(), Some(output));
                println!("\nFinal revision: {}", record.revision);
                return Ok(());
            }
            DelegationEvent::Error { error } => return Err(error.into()),
            _ => {}
        }
    }
    Err("stream ended without a terminal event".into())
}
