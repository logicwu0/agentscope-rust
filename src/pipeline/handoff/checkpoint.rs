//! One revisioned record per handoff chain. Never replay an uncertain dispatch.

use super::{
    Failure, HandoffPipeline, HandoffStore, PipelineError, PipelineOutput, PipelineStep, Run,
    protocol,
};
use crate::{
    ContentBlock, Msg, PipelineCheckpointStatus as Status, Role, StateKey,
    pipeline::checkpoint_error,
};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

pub const HANDOFF_CHECKPOINT_VERSION: u32 = 1;

/// Complete private progress for a peer-to-peer handoff. This does not
/// snapshot the agents' own conversation memories or tool execution state.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct HandoffCheckpoint {
    pub version: u32,
    pub entry: String,
    pub permissions: BTreeMap<String, Vec<String>>,
    pub max_handoffs: usize,
    /// Agent to dispatch, or the author of the final answer.
    pub current: String,
    pub completed: Vec<PipelineStep>,
    pub status: Status,
    /// Pending input for `Ready`/`InFlight`, visible answer for `Finished`.
    pub message: Msg,
}

impl HandoffCheckpoint {
    fn valid(&self) -> bool {
        if self.version != HANDOFF_CHECKPOINT_VERSION
            || !self.permissions.contains_key(&self.entry)
            || self.permissions.iter().any(|(name, targets)| {
                let mut seen = BTreeSet::new();
                name.trim().is_empty()
                    || targets.iter().any(|target| {
                        name == target
                            || !self.permissions.contains_key(target)
                            || !seen.insert(target)
                    })
            })
        {
            return false;
        }
        let mut current = self.entry.clone();
        for (index, step) in self.completed.iter().enumerate() {
            if step.step != index + 1 || step.agent_name != current || step.message.name != current
            {
                return false;
            }
            let Some(decision) = protocol::decode(&step.message) else {
                return false;
            };
            let last = step.step == self.completed.len();
            if let Some(target) = decision.target {
                if step.step > self.max_handoffs || !self.permissions[&current].contains(&target) {
                    return false;
                }
                if last
                    && (!self.matches_text(&current, Role::User, &decision.message)
                        || self.message.usage.is_some())
                {
                    return false;
                }
                current = target;
            } else {
                return last
                    && self.status == Status::Finished
                    && self.current == current
                    && self.matches_text(&current, Role::Assistant, &decision.message)
                    && self.message.usage == step.message.usage;
            }
        }
        self.status != Status::Finished && self.current == current
    }

    fn matches_text(&self, name: &str, role: Role, text: &str) -> bool {
        self.message.name == name
            && self.message.role == role
            && self.message.metadata.is_empty()
            && matches!(&self.message.content[..], [ContentBlock::Text(block)] if block.text == text)
    }

    /// Read the committed answer and raw steps without calling any agent.
    #[must_use]
    pub fn finished_output(&self) -> Option<PipelineOutput> {
        (self.status == Status::Finished && self.valid()).then(|| PipelineOutput {
            message: self.message.clone(),
            steps: self.completed.clone(),
        })
    }
}

pub(super) struct Writer<'a> {
    pub store: &'a dyn HandoffStore,
    pub key: StateKey,
    pub revision: Option<u64>,
}

fn initial_error(cause: Failure) -> PipelineError {
    checkpoint_error(None, None, Vec::new(), cause)
}

impl HandoffPipeline {
    pub(super) fn permissions(&self) -> BTreeMap<String, Vec<String>> {
        self.members
            .iter()
            .map(|(name, member)| (name.clone(), member.targets.clone()))
            .collect()
    }

    pub(super) async fn create<'a>(
        &self,
        store: &'a dyn HandoffStore,
        key: StateKey,
        entry: String,
        input: Msg,
    ) -> Result<Run<'a>, PipelineError> {
        let mut run = self.start(entry, input)?;
        run.writer = Some(Writer {
            store,
            key,
            revision: None,
        });
        run.save().await?;
        Ok(run)
    }

    pub(super) async fn load<'a>(
        &self,
        store: &'a dyn HandoffStore,
        key: StateKey,
        expected: Status,
    ) -> Result<Run<'a>, PipelineError> {
        let record = store
            .load(&key)
            .await
            .map_err(|error| initial_error(Failure::Store(error.to_string())))?
            .ok_or_else(|| {
                initial_error(Failure::UnsafeResume("checkpoint does not exist".into()))
            })?;
        let cp = record.checkpoint;
        if record.revision == 0
            || cp.max_handoffs != self.max_handoffs
            || cp.permissions != self.permissions()
            || !cp.valid()
        {
            return Err(initial_error(Failure::UnsafeResume(
                "invalid handoff history, permissions or limit".into(),
            )));
        }
        let mut run = Run {
            cp,
            writer: Some(Writer {
                store,
                key,
                revision: Some(record.revision),
            }),
        };
        if run.cp.status != expected {
            let reason = match run.cp.status {
                Status::InFlight => {
                    "verify the active agent and reconcile its reply before resuming"
                }
                Status::Finished => "finished; read finished_output instead",
                Status::Ready => "no in-flight handoff to reconcile",
            };
            return Err(run.error(Failure::UnsafeResume(reason.into())));
        }
        Ok(run)
    }
}

impl Run<'_> {
    pub(super) async fn save(&mut self) -> Result<(), PipelineError> {
        let Some(writer) = &mut self.writer else {
            return Ok(());
        };
        let saved = writer
            .store
            .save(writer.key.clone(), writer.revision, self.cp.clone())
            .await;
        match saved {
            Ok(record) if record.revision > writer.revision.unwrap_or(0) => {
                writer.revision = Some(record.revision);
                Ok(())
            }
            Ok(_) => Err(self.error(Failure::Store("store did not advance revision".into()))),
            Err(error) => Err(self.error(Failure::Store(error.to_string()))),
        }
    }
}
