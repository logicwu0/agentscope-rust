//! Agent-directed transfers: the current agent chooses its successor or answers.

mod api;
mod checkpoint;
mod protocol;
mod store;
mod streaming;

pub use checkpoint::{HANDOFF_CHECKPOINT_VERSION, HandoffCheckpoint};
pub use store::{HandoffRecord, HandoffStore, InMemoryHandoffStore};
pub use streaming::{HandoffEvent, HandoffEventStream, HandoffStreamFuture};

use super::{
    PipelineConfigError, PipelineError, PipelineFailure as Failure, PipelineFuture, PipelineOutput,
    PipelineStep, busy_error, pipeline_error, stages,
};
use crate::{
    Agent, AgentInterruptHandle, AgentInterruptToken, ContentBlock, Msg,
    PipelineCheckpointStatus as Status, ReActAgent, Role,
};
use std::{
    collections::{BTreeMap, BTreeSet},
    fmt,
    sync::Arc,
};
use tokio::sync::Mutex;

/// A registered agent and the exact names to which it may transfer control.
pub struct HandoffMember {
    agent: Arc<dyn Agent>,
    targets: Vec<String>,
}

impl HandoffMember {
    /// Register a custom agent. A text reply finishes; a single completed
    /// structured block requests a transfer or finishes with a null target.
    #[must_use]
    pub fn new(
        agent: Arc<dyn Agent>,
        targets: impl IntoIterator<Item = impl Into<String>>,
    ) -> Self {
        Self {
            agent,
            targets: targets.into_iter().map(Into::into).collect(),
        }
    }

    /// Install the decision schema and instructions for a delegating `ReAct` agent.
    /// Requires a structured-output model. For a text-only specialist use [`Self::terminal`].
    #[must_use]
    pub fn react(agent: ReActAgent, targets: impl IntoIterator<Item = impl Into<String>>) -> Self {
        let targets: Vec<String> = targets.into_iter().map(Into::into).collect();
        if targets.is_empty() {
            return Self::terminal(Arc::new(agent));
        }
        let agent = agent.with_model_middleware(protocol::Protocol {
            targets: targets.clone(),
        });
        Self {
            agent: Arc::new(agent),
            targets,
        }
    }

    /// A specialist that can answer but cannot transfer control.
    #[must_use]
    pub fn terminal(agent: Arc<dyn Agent>) -> Self {
        Self {
            agent,
            targets: Vec::new(),
        }
    }
}

/// Invalid team or transfer permissions. No agent has been run.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum HandoffConfigError {
    Team(PipelineConfigError),
    InvalidTarget { source: String, target: String },
}

impl fmt::Display for HandoffConfigError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Team(error) => error.fmt(f),
            Self::InvalidTarget { source, target } => write!(
                f,
                "invalid or duplicate handoff target {target:?} for {source:?}"
            ),
        }
    }
}

impl std::error::Error for HandoffConfigError {}

/// Bounded peer-to-peer transfers with no classifier or leader synthesis.
///
/// The selected entry receives the original message. Each subsequent agent
/// receives only the explicit transfer text as a new user message named for
/// its predecessor. Agent memory is independent; use separate session keys.
/// An allowlist limits dispatch but does not authorize tools or redact text.
/// Checkpointing is opt-in. No work is automatically retried or rolled back.
#[derive(Clone)]
pub struct HandoffPipeline {
    members: Arc<BTreeMap<String, HandoffMember>>,
    max_handoffs: usize,
    operation: Arc<Mutex<()>>,
    interrupt: AgentInterruptHandle,
}

impl HandoffPipeline {
    /// Create a fixed team. The entry does not consume a transfer; zero permits
    /// only a direct answer. Revisits are allowed within the transfer budget.
    /// # Errors
    /// Rejects empty teams, blank or duplicate names, unknown targets, duplicate
    /// edges and self-transfers.
    pub fn new(
        members: Vec<HandoffMember>,
        max_handoffs: usize,
    ) -> Result<Self, HandoffConfigError> {
        let (agents, permissions): (Vec<_>, Vec<_>) =
            members.into_iter().map(|m| (m.agent, m.targets)).unzip();
        let team: BTreeMap<_, _> = stages(agents)
            .map_err(HandoffConfigError::Team)?
            .into_iter()
            .zip(permissions)
            .map(|(stage, targets)| {
                (
                    stage.name,
                    HandoffMember {
                        agent: stage.agent,
                        targets,
                    },
                )
            })
            .collect();
        for (source, member) in &team {
            let mut seen = BTreeSet::new();
            for target in &member.targets {
                if source == target || !team.contains_key(target) || !seen.insert(target) {
                    return Err(HandoffConfigError::InvalidTarget {
                        source: source.clone(),
                        target: target.clone(),
                    });
                }
            }
        }
        Ok(Self {
            members: Arc::new(team),
            max_handoffs,
            operation: Arc::default(),
            interrupt: AgentInterruptHandle::new(),
        })
    }

    /// Cancel the active operation on any clone without interrupting unrelated agents.
    #[must_use]
    pub fn interrupt_handle(&self) -> AgentInterruptHandle {
        self.interrupt.clone()
    }

    fn start<'a>(&self, entry: String, input: Msg) -> Result<Run<'a>, PipelineError> {
        if !self.members.contains_key(&entry) {
            return Err(PipelineError {
                step: None,
                agent_name: Some(entry),
                completed: Vec::new(),
                cause: Failure::InvalidHandoff("unknown entry agent".into()),
            });
        }
        Ok(Run {
            cp: HandoffCheckpoint {
                version: HANDOFF_CHECKPOINT_VERSION,
                entry: entry.clone(),
                current: entry,
                permissions: self.permissions(),
                max_handoffs: self.max_handoffs,
                completed: Vec::new(),
                status: Status::Ready,
                message: input,
            },
            writer: None,
        })
    }

    /// Follow agent-directed handoffs until an agent answers. The final
    /// message contains visible text and usage only; protect the raw steps.
    /// # Errors
    /// Rejects unknown entries, overlapping runs, invalid decisions and excess
    /// transfers. Preserves agent failures and interruption without fallback.
    #[must_use]
    pub fn run(&self, entry: impl Into<String>, input: Msg) -> PipelineFuture<'_> {
        let entry = entry.into();
        Box::pin(async move {
            let run = self.start(entry, input)?;
            let _guard = self.operation.try_lock().map_err(|_| busy_error())?;
            self.execute(run, self.interrupt.token()).await
        })
    }

    async fn execute(
        &self,
        mut run: Run<'_>,
        mut interrupt: AgentInterruptToken,
    ) -> Result<PipelineOutput, PipelineError> {
        loop {
            run.begin(&interrupt).await?;
            let member = &self.members[&run.cp.current];
            let reply = tokio::select! {
                biased;
                () = interrupt.cancelled() => Err(Failure::Interrupted),
                result = async { member.agent.reply(run.cp.message.clone()).await } =>
                    result.map_err(|e| Failure::Agent(Box::new(e))),
            }
            .map_err(|cause| run.error(cause))?;
            run.advance(reply).await?;
            if run.cp.status == Status::Finished {
                return Ok(run.output());
            }
        }
    }
}

struct Run<'a> {
    cp: HandoffCheckpoint,
    writer: Option<checkpoint::Writer<'a>>,
}

impl Run<'_> {
    fn error(&mut self, cause: Failure) -> PipelineError {
        let step = self.cp.completed.len() + usize::from(self.cp.status != Status::Finished);
        pipeline_error(step, &self.cp.current, &mut self.cp.completed, cause)
    }

    fn output(self) -> PipelineOutput {
        PipelineOutput {
            message: self.cp.message,
            steps: self.cp.completed,
        }
    }

    async fn begin(&mut self, interrupt: &AgentInterruptToken) -> Result<(), PipelineError> {
        if interrupt.is_interrupted() {
            return Err(self.error(Failure::Interrupted));
        }
        self.cp.status = Status::InFlight;
        self.save().await?;
        if interrupt.is_interrupted() {
            return Err(self.error(Failure::Interrupted));
        }
        Ok(())
    }

    // The identical transition checks run for live replies and reconciliation.
    async fn advance(&mut self, reply: Msg) -> Result<(), PipelineError> {
        let cp = &mut self.cp;
        let step = cp.completed.len() + 1;
        let decision = protocol::decode(&reply);
        let usage = reply.usage;
        let valid_sender = reply.name == cp.current;
        cp.completed.push(PipelineStep {
            step,
            agent_name: cp.current.clone(),
            message: reply,
        });
        let mut reject = |reason: &str| {
            pipeline_error(
                step,
                &cp.current,
                &mut cp.completed,
                Failure::InvalidHandoff(reason.into()),
            )
        };
        if !valid_sender {
            return Err(reject("reply must be named for the active agent"));
        }
        let decision =
            decision.ok_or_else(|| reject("expected visible text or one complete decision"))?;
        if let Some(target) = decision.target {
            if !cp.permissions[&cp.current].contains(&target) {
                return Err(reject("target is not allowed for this agent"));
            }
            if step > cp.max_handoffs {
                return Err(reject("handoff limit reached"));
            }
            let source = std::mem::replace(&mut cp.current, target);
            cp.message = Msg::new(source, Role::User, [ContentBlock::from(decision.message)]);
            cp.status = Status::Ready;
        } else {
            cp.message = Msg::assistant(&cp.current, decision.message);
            cp.message.usage = usage;
            cp.status = Status::Finished;
        }
        self.save().await
    }
}

#[cfg(test)]
mod tests;
