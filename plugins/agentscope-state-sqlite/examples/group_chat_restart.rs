//! Reopen a discussion after one committed turn. No network or model keys.

use agentscope::{
    ChatEvent, ChatResponse, ContentBlock, FinishReason, GroupChatEvent, GroupChatPipeline,
    GroupChatStore, MockChatModel, Msg, ReActAgent, RoundRobinSpeakerPolicy, StateKey,
    ToolExecutor, ToolRegistry,
};
use agentscope_state_sqlite::SQLiteGroupChatStore;
use futures_util::StreamExt;
use std::{error::Error, sync::Arc};

fn group(
    writer: MockChatModel,
    reviewer: MockChatModel,
) -> Result<GroupChatPipeline, Box<dyn Error>> {
    let agent = |name, model| ReActAgent::new(name, model, ToolExecutor::new(ToolRegistry::new()));
    Ok(GroupChatPipeline::new(vec![
        Arc::new(agent("writer", writer)?),
        Arc::new(agent("reviewer", reviewer)?),
    ])?)
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn Error>> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("chat.db");
    let key = StateKey::new("demo", "review")?;
    let policy = RoundRobinSpeakerPolicy;
    {
        let store = SQLiteGroupChatStore::open(&path).await?;
        let writer = MockChatModel::new("writer").with_stream([
            Ok(ChatEvent::TextDelta {
                block_id: "draft".into(),
                delta: "Maintenance starts at noon.".into(),
            }),
            Ok(ChatEvent::Finished {
                reason: FinishReason::Completed,
            }),
        ]);
        let chat = group(writer, MockChatModel::new("not started"))?;
        let mut events = chat
            .stream_checkpointed(
                &store,
                key.clone(),
                Msg::user("Review the notice."),
                &policy,
                2,
            )
            .await?;
        while let Some(event) = events.next().await {
            match event {
                GroupChatEvent::TurnFinished { contribution } => {
                    println!("Saved {}: {}", contribution.speaker, contribution.text);
                    break;
                }
                GroupChatEvent::Error { error } => return Err(error.into()),
                _ => {}
            }
        }
    }
    let store = SQLiteGroupChatStore::open(&path).await?;
    let reviewer = MockChatModel::new("reviewer").with_response(ChatResponse::completed([
        ContentBlock::from("Include the time zone."),
    ]));
    // A replay of the writer would fail: no scripted reply is available.
    let chat = group(MockChatModel::new("not replayed"), reviewer)?;
    let output = chat
        .resume_checkpointed(&store, key.clone(), &policy)
        .await?;
    let record = store.load(&key).await?.ok_or("missing checkpoint")?;
    assert_eq!(record.checkpoint.finished_output().as_ref(), Some(&output));
    println!(
        "Resumed {}: {}",
        output.message.name,
        output.message.text_content("").unwrap_or_default()
    );
    Ok(())
}
