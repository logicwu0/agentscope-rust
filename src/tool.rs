//! Asynchronous tool interfaces and deterministic test doubles.

mod agent;
mod core;
mod executor;
mod idempotency;
mod idempotent;
mod mock;
mod registry;

pub use crate::model::ToolDefinition;
pub use agent::AgentTool;
pub use core::{TOOL_IDEMPOTENCY_KEY, Tool, ToolContext, ToolError, ToolFuture, ToolResult};
pub use executor::{ToolExecutionMode, ToolExecutor};
pub use idempotency::{
    IdempotencyClaim, IdempotencyRequest, IdempotencyStore, PersistentIdempotentTool,
};
pub use idempotent::IdempotentTool;
pub use mock::{MockTool, ToolInvocation};
pub use registry::ToolRegistry;

#[cfg(test)]
mod tests;
