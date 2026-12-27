use std::{future::Future, pin::Pin};

use crate::{MiddlewareFuture, ToolCallBlock, ToolContext, ToolResultOutput};

/// A validated invocation. Policies cannot change approved arguments or keys.
#[derive(Clone, Copy)]
pub struct ToolCallContext<'a> {
    /// Original model call, including its name and identifier.
    pub call: &'a ToolCallBlock,
    /// Parsed input checked against the tool's registered JSON Schema.
    pub input: &'a serde_json::Value,
    /// Caller metadata, including any idempotency key.
    pub context: &'a ToolContext,
}

/// An asynchronous transformation of an already successful tool output.
pub type ToolOutputFuture<'a> = Pin<Box<dyn Future<Output = ()> + Send + 'a>>;

/// Per-call policy for a [`crate::ToolExecutor`].
///
/// Checks run in registration order, including on explicit retries. A rejection
/// produces a denied result without dispatch. Its message is visible to the
/// model. Successful outputs pass through the layers in reverse order before
/// agent hooks and memory. Failed or cancelled calls skip output processing.
/// Policies must tolerate cancellation and, in concurrent mode, overlapping calls.
pub trait ToolMiddleware: Send + Sync {
    /// Check a validated call before the tool or its idempotency wrapper runs.
    fn before_tool_call<'a>(&'a self, _ctx: ToolCallContext<'a>) -> MiddlewareFuture<'a> {
        Box::pin(async { Ok(()) })
    }

    /// Transform only the output, never the execution state or call identity.
    fn after_tool_call<'a>(
        &'a self,
        _ctx: ToolCallContext<'a>,
        _output: &'a mut ToolResultOutput,
    ) -> ToolOutputFuture<'a> {
        Box::pin(async {})
    }
}

#[cfg(test)]
mod tests;
