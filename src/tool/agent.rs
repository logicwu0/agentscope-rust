//! Delegate a single task to another agent through the normal tool executor.

use std::sync::Arc;

use serde::Deserialize;
use serde_json::{Value, json};
use tokio::sync::Mutex;

use crate::{Agent, AgentError, ContentBlock, Msg, Role, StructuredOutputState, ToolResultOutput};

use super::{Tool, ToolContext, ToolDefinition, ToolError, ToolFuture, ToolResult};

/// Exposes a worker's [`Agent::reply`] as a tool accepting `{"task": "..."}`.
///
/// Only the task is sent as a new user message. The worker retains its own
/// configuration and memory; use a separate worker per session. Clones of this
/// adapter share a single in-flight slot. Concurrent or recursive calls to a
/// busy adapter fail immediately rather than interleaving conversation turns.
///
/// Dropping the tool future drops the reply future, not the worker's other
/// operations. This does not roll back effects or implement deduplication.
/// Use an idempotency wrapper for keyed retries of side-effecting workers.
#[derive(Clone)]
pub struct AgentTool {
    definition: ToolDefinition,
    worker: Arc<dyn Agent>,
    active: Arc<Mutex<()>>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Task {
    task: String,
}

impl AgentTool {
    /// Exposes an owned worker under an explicit model-visible tool name.
    ///
    /// # Errors
    /// Returns an error for a blank tool name.
    pub fn new<A: Agent + 'static>(
        name: impl Into<String>,
        description: impl Into<String>,
        worker: A,
    ) -> ToolResult<Self> {
        Self::from_shared(name, description, Arc::new(worker))
    }

    /// Exposes a shared worker. Calls made outside this adapter are not gated.
    ///
    /// # Errors
    /// Returns an error for a blank tool name.
    pub fn from_shared(
        name: impl Into<String>,
        description: impl Into<String>,
        worker: Arc<dyn Agent>,
    ) -> ToolResult<Self> {
        let definition = ToolDefinition::new(
            name,
            description,
            json!({
                "type": "object",
                "properties": {
                    "task": {
                        "type": "string",
                        "description": "A self-contained task for the worker",
                        "pattern": r"\S"
                    }
                },
                "required": ["task"],
                "additionalProperties": false
            }),
        )
        .map_err(|err| ToolError::new(err.to_string()).with_code("invalid_tool_definition"))?;
        Ok(Self {
            definition,
            worker,
            active: Arc::default(),
        })
    }
}

impl Tool for AgentTool {
    fn definition(&self) -> &ToolDefinition {
        &self.definition
    }

    fn execute(&self, input: Value, _context: ToolContext) -> ToolFuture<'_, ToolResultOutput> {
        Box::pin(async move {
            // Tool::execute can also be called directly, outside ToolRegistry.
            let Task { task } = serde_json::from_value::<Task>(input)
                .ok()
                .filter(|input| !input.task.trim().is_empty())
                .ok_or_else(|| {
                    ToolError::new("expected only a non-blank string field `task`")
                        .with_code("invalid_tool_input")
                })?;
            let _guard = self.active.try_lock().map_err(|_| {
                ToolError::new("worker is busy")
                    .with_code("agent_busy")
                    .with_retryable(true)
            })?;
            let reply = self
                .worker
                .reply(Msg::user(task))
                .await
                .map_err(worker_error)?;
            public_output(&reply)
        })
    }
}

fn public_output(reply: &Msg) -> ToolResult<ToolResultOutput> {
    let invalid = || {
        ToolError::new("worker did not return a final text or JSON answer")
            .with_code("invalid_agent_reply")
    };
    if reply.role != Role::Assistant {
        return Err(invalid());
    }
    let mut parts = Vec::new();
    for block in &reply.content {
        match block {
            ContentBlock::Text(text) => parts.push(text.text.as_str()),
            ContentBlock::StructuredOutput(json)
                if json.state() == StructuredOutputState::Complete =>
            {
                parts.push(json.raw_output());
            }
            ContentBlock::ToolCall(_) | ContentBlock::StructuredOutput(_) => return Err(invalid()),
            ContentBlock::Thinking(_) | ContentBlock::ToolResult(_) | ContentBlock::Data(_) => {}
        }
    }
    let answer = parts.join("\n");
    if answer.trim().is_empty() {
        return Err(invalid());
    }
    Ok(answer.into())
}

// Tool errors are model-visible. Never forward provider diagnostics or checkpoints.
fn worker_error(error: AgentError) -> ToolError {
    match error {
        AgentError::ToolExecutionInDoubt { .. } => {
            ToolError::in_doubt("worker execution needs reconciliation")
        }
        AgentError::Tool(err) if err.is_in_doubt() => {
            ToolError::in_doubt("worker execution needs reconciliation")
        }
        AgentError::ToolConfirmationRequired { .. } => {
            ToolError::new("worker requires separate tool approval")
                .with_code("agent_confirmation_required")
        }
        AgentError::Interrupted => {
            ToolError::new("worker interrupted").with_code("agent_interrupted")
        }
        _ => ToolError::new("worker failed to complete the task").with_code("agent_failed"),
    }
}

#[cfg(test)]
mod tests;
