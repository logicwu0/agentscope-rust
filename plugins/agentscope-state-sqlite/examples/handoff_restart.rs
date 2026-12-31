//! Stop at a committed transfer and reopen the database with a new team.

use agentscope::{
    ChatEvent, ChatResponse, ContentBlock, FinishReason, HandoffEvent, HandoffMember,
    HandoffPipeline, HandoffStore, MockChatModel, Msg, ReActAgent, StateKey, ToolExecutor,
    ToolRegistry,
};
use agentscope_state_sqlite::SQLiteHandoffStore;
use futures_util::StreamExt;
use serde_json::json;
use std::{error::Error, sync::Arc};

fn team(triage: MockChatModel, billing: MockChatModel) -> Result<HandoffPipeline, Box<dyn Error>> {
    let member = |name, model| ReActAgent::new(name, model, ToolExecutor::new(ToolRegistry::new()));
    Ok(HandoffPipeline::new(
        vec![
            HandoffMember::react(member("triage", triage)?, ["billing"]),
            HandoffMember::terminal(Arc::new(member("billing", billing)?)),
        ],
        1,
    )?)
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn Error>> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("example.db");
    let key = StateKey::new("demo", "invoice")?;
    {
        let store = SQLiteHandoffStore::open(&path).await?;
        let triage = MockChatModel::new("triage").with_stream([
            Ok(ChatEvent::StructuredOutputDelta {
                block_id: "handoff".into(),
                schema: json!({}),
                delta: r#"{"target":"billing","message":"Check invoice 42."}"#.into(),
            }),
            Ok(ChatEvent::Finished {
                reason: FinishReason::Completed,
            }),
        ]);
        let pipeline = team(triage, MockChatModel::new("not started"))?;
        let mut events = pipeline
            .stream_checkpointed(
                &store,
                key.clone(),
                "triage",
                Msg::user("Is invoice 42 paid?"),
            )
            .await?;
        while let Some(event) = events.next().await {
            match event {
                HandoffEvent::Transferred { from, to, .. } => {
                    println!("Saved {from} → {to}. Closing the first team.");
                    break;
                }
                HandoffEvent::Error { error } => return Err(error.into()),
                _ => {}
            }
        }
    }
    let store = SQLiteHandoffStore::open(&path).await?;
    let billing =
        MockChatModel::new("billing").with_response(ChatResponse::completed([ContentBlock::from(
            "Invoice 42 is paid.",
        )]));
    // The new triage model has no scripted response: replay would fail.
    let pipeline = team(MockChatModel::new("not replayed"), billing)?;
    let output = pipeline.resume_checkpointed(&store, key.clone()).await?;
    let record = store.load(&key).await?.ok_or("missing checkpoint")?;
    assert_eq!(record.checkpoint.finished_output().as_ref(), Some(&output));
    println!(
        "{}: {}",
        output.message.name,
        output.message.text_content("").unwrap_or_default()
    );
    Ok(())
}
