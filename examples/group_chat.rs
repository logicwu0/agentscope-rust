//! Offline editorial discussion with a replaceable, transcript-driven policy.
use agentscope::{
    Agent, ChatResponse, ContentBlock, GroupChatPipeline, GroupChatStop, MockChatModel, Msg,
    ReActAgent, SpeakerDecision, SpeakerSelectionContext, SpeakerSelectionFuture,
    SpeakerSelectionPolicy, ToolExecutor, ToolRegistry,
};
use std::{error::Error, sync::Arc};

struct ReviewUntilApproved;

impl SpeakerSelectionPolicy for ReviewUntilApproved {
    fn select<'a>(&'a self, ctx: SpeakerSelectionContext<'a>) -> SpeakerSelectionFuture<'a> {
        Box::pin(async move {
            let decision = match ctx.transcript.last() {
                Some(last) if last.speaker == "reviewer" && last.text.trim() == "Approved" => {
                    SpeakerDecision::Finish
                }
                Some(last) if last.speaker == "writer" => SpeakerDecision::Speak("reviewer".into()),
                _ => SpeakerDecision::Speak("writer".into()),
            };
            Ok(decision)
        })
    }
}

fn participant(name: &str, replies: &[&str]) -> Result<Arc<dyn Agent>, Box<dyn Error>> {
    let model = replies
        .iter()
        .fold(MockChatModel::new(name), |model, text| {
            model.with_response(ChatResponse::completed([ContentBlock::from(*text)]))
        });
    Ok(Arc::new(ReActAgent::new(
        name,
        model,
        ToolExecutor::new(ToolRegistry::new()),
    )?))
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn Error>> {
    let chat = GroupChatPipeline::new(vec![
        participant(
            "writer",
            &[
                "Registration opens June 12.",
                "Registration opens June 12 at 09:00 UTC.",
            ],
        )?,
        participant(
            "reviewer",
            &["Please include the opening time and time zone.", "Approved"],
        )?,
    ])?;
    let output = chat
        .run(
            Msg::user("Draft and review a notice for registration opening June 12 at 09:00 UTC."),
            &ReviewUntilApproved,
            6,
        )
        .await?;
    for turn in &output.transcript {
        println!("{}. {}: {}", turn.turn, turn.speaker, turn.text);
    }
    assert_eq!(output.stop, GroupChatStop::Policy);
    println!(
        "Stopped after {} turns: {:?}",
        output.transcript.len(),
        output.stop
    );
    Ok(())
}
