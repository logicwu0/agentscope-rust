//! Offline: stop after one committed worker and resume without repeating it.
use agentscope::{
    ChatEvent, ChatResponse, ContentBlock, FinishReason, InMemoryLeaderWorkerStore,
    LeaderWorkerEvent, LeaderWorkerPipeline, LeaderWorkerStore, MockChatModel, Msg, ReActAgent,
    StateKey, StructuredOutputBlock, ToolExecutor, ToolRegistry,
};
use futures_util::StreamExt;
use serde_json::json;
use std::{error::Error, sync::Arc};

fn worker(name: &str, model: MockChatModel) -> Result<Arc<ReActAgent>, Box<dyn Error>> {
    Ok(Arc::new(ReActAgent::new(
        name,
        model,
        ToolExecutor::new(ToolRegistry::new()),
    )?))
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn Error>> {
    let plan = StructuredOutputBlock::complete(
        json!({}),
        json!({"assignments":[
            {"worker":"writer","task":"Draft a registration notice for June 12."},
            {"worker":"checker","task":"Check which details a June 12 notice should include."}
        ]}),
    )?;
    let leader = MockChatModel::new("leader")
        .with_response(ChatResponse::completed([plan.into()]))
        .with_response(ChatResponse::completed([ContentBlock::from(
            "Registration opens June 12. Confirm the time zone before publishing.",
        )]));
    let writer = worker(
        "writer",
        MockChatModel::new("writer").with_stream([
            Ok(ChatEvent::TextDelta {
                block_id: "draft".into(),
                delta: "Registration opens June 12.".into(),
            }),
            Ok(ChatEvent::Finished {
                reason: FinishReason::Completed,
            }),
        ]),
    )?;
    let checker = worker(
        "checker",
        MockChatModel::new("checker").with_response(ChatResponse::completed([ContentBlock::from(
            "Specify the time zone.",
        )])),
    )?;
    // One slot leaves the second worker Ready when we stop after the first.
    let team = LeaderWorkerPipeline::new(
        leader,
        vec![
            (writer, "Draft notices".into()),
            (checker, "Check missing details".into()),
        ],
        1,
    )?;
    let store = InMemoryLeaderWorkerStore::new();
    let key = StateKey::new("demo", "notice")?;
    let mut events = team
        .stream_checkpointed(
            &store,
            key.clone(),
            Msg::user("Draft and check a June 12 notice."),
        )
        .await?;
    while let Some(event) = events.next().await {
        match event {
            LeaderWorkerEvent::WorkerFinished { result } => {
                println!(
                    "Saved {}. Stopping before the next worker.",
                    result.agent_name
                );
                break;
            }
            LeaderWorkerEvent::Error { error } => return Err(error.into()),
            _ => {}
        }
    }
    drop(events);
    let output = team.resume_checkpointed(&store, key.clone()).await?;
    let saved = store.load(&key).await?.ok_or("missing checkpoint")?;
    assert_eq!(saved.checkpoint.finished_output().as_ref(), Some(&output));
    println!(
        "Revision {}: {}",
        saved.revision,
        output.message.text_content("").unwrap_or_default()
    );
    Ok(())
}
