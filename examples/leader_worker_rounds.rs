//! Offline draft → review → optional revision with a custom delegation policy.
use std::{error::Error, sync::Arc};

use agentscope::{
    Agent, ChatResponse, ContentBlock, DelegationContext, DelegationDecision, DelegationFuture,
    DelegationPolicy, LeaderWorkerPipeline, MockChatModel, Msg, ReActAgent, ToolExecutor,
    ToolRegistry, WorkerAssignment, WorkerPlan,
};

struct EditorialPolicy;

impl DelegationPolicy for EditorialPolicy {
    fn decide<'a>(&'a self, ctx: DelegationContext<'a>) -> DelegationFuture<'a> {
        Box::pin(async move {
            let (worker, task) = match ctx.reports {
                [] => ("editor", ctx.input.to_owned()),
                [draft] => (
                    "reviewer",
                    format!(
                        "Check this draft against the brief. Reply OK or give a correction.\nBrief: {}\nDraft: {}",
                        ctx.input, draft.answer
                    ),
                ),
                [draft, review] if review.answer.trim() != "OK" => (
                    "editor",
                    format!(
                        "Revise this draft: {}\nReview: {}",
                        draft.answer, review.answer
                    ),
                ),
                _ => return Ok(DelegationDecision::Finish { usage: None }),
            };
            Ok(DelegationDecision::Delegate(WorkerPlan {
                assignments: vec![WorkerAssignment {
                    worker: worker.into(),
                    task,
                }],
                usage: None,
            }))
        })
    }
}

fn reply(text: &str) -> ChatResponse {
    ChatResponse::completed([ContentBlock::from(text)])
}

fn worker(name: &str, replies: &[&str]) -> Result<Arc<dyn Agent>, Box<dyn Error>> {
    let model = replies
        .iter()
        .fold(MockChatModel::new(name), |model, text| {
            model.with_response(reply(text))
        });
    Ok(Arc::new(ReActAgent::new(
        name,
        model,
        ToolExecutor::new(ToolRegistry::new()),
    )?))
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn Error>> {
    let revised = "Registration opens June 12 at 09:00 UTC.";
    let team = LeaderWorkerPipeline::new(
        MockChatModel::new("leader").with_response(reply(revised)),
        vec![
            (
                worker("editor", &["Registration opens June 12.", revised])?,
                "Write notices".into(),
            ),
            (
                worker("reviewer", &["Include the opening time: 09:00 UTC."])?,
                "Check details".into(),
            ),
        ],
        2,
    )?;
    let result = team
        .run_rounds(
            Msg::user("Announce registration for June 12 at 09:00 UTC."),
            &EditorialPolicy,
            4,
        )
        .await?;
    for (index, round) in result.rounds.iter().enumerate() {
        for task in &round.plan.assignments {
            println!("Round {} → {}: {}", index + 1, task.worker, task.task);
        }
    }
    println!("Stop: {:?}", result.stop);
    println!(
        "Leader: {}",
        result.message.text_content("").unwrap_or_default()
    );
    Ok(())
}
