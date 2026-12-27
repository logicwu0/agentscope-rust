//! Policies for model steps and validated tool calls.

mod tool;
pub use tool::{ToolCallContext, ToolMiddleware, ToolOutputFuture};

use std::{fmt, future::Future, pin::Pin};

use serde::{Deserialize, Serialize};

use crate::{ChatRequest, ChatResponse, GenerateOptions, Msg};

/// An asynchronous policy decision. An error rejects the model step or tool call.
pub type MiddlewareFuture<'a> =
    Pin<Box<dyn Future<Output = Result<(), MiddlewareError>> + Send + 'a>>;

/// Application-defined rejection of a request or response.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct MiddlewareError {
    /// Human-readable failure description.
    pub message: String,
    /// Optional stable application-specific code.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub code: Option<String>,
}

impl MiddlewareError {
    /// Creates a rejection without a stable code.
    #[must_use]
    pub fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            code: None,
        }
    }

    /// Attaches an application-specific error code.
    #[must_use]
    pub fn with_code(mut self, code: impl Into<String>) -> Self {
        self.code = Some(code.into());
        self
    }
}

impl fmt::Display for MiddlewareError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        if let Some(code) = &self.code {
            write!(formatter, "{code}: ")?;
        }
        formatter.write_str(&self.message)
    }
}

impl std::error::Error for MiddlewareError {}

/// One augmented request, before token budgeting. Edits apply to this step only.
pub struct ModelRequestContext<'a> {
    /// Name of the calling agent.
    pub agent_name: &'a str,
    /// One-based model step within this reply.
    pub step: usize,
    pub(crate) request: &'a mut ChatRequest,
    pub(crate) next_instruction: &'a mut usize,
}

impl ModelRequestContext<'_> {
    /// Inspects the request including edits by earlier middleware.
    #[must_use]
    pub fn request(&self) -> &ChatRequest {
        self.request
    }

    /// Changes the generation options for this request.
    pub fn options_mut(&mut self) -> &mut GenerateOptions {
        &mut self.request.options
    }

    /// Pins trusted instructions after the configured system prompt and before
    /// summaries, retrieved context and history. Never pass untrusted text here.
    pub fn add_system_instruction(&mut self, text: impl Into<String>) {
        let text = text.into();
        if !text.trim().is_empty() {
            self.request
                .messages
                .insert(*self.next_instruction, Msg::system(text));
            *self.next_instruction += 1;
        }
    }
}

/// A completed response, before the agent stores it or acts on tool calls.
pub struct ModelResponseContext<'a> {
    /// Name of the calling agent.
    pub agent_name: &'a str,
    /// One-based model step within this reply.
    pub step: usize,
    /// Read-only model output. Streamed deltas may already have been delivered.
    pub response: &'a ChatResponse,
}

/// Asynchronous, interruptible middleware for actual `ReAct` model steps.
///
/// Requests run in registration order; completed responses run in reverse.
/// The first rejection stops the chain. Response checks are not cleanup handlers:
/// they do not run on request rejection, model failure or cancellation.
pub trait ModelMiddleware: Send + Sync {
    /// Inspect, adjust or reject the request before budgeting and before-model hooks.
    fn before_model_call<'a>(&'a self, _ctx: ModelRequestContext<'a>) -> MiddlewareFuture<'a> {
        Box::pin(async { Ok(()) })
    }

    /// Check a complete response before after-model hooks and agent processing.
    fn after_model_call<'a>(&'a self, _ctx: ModelResponseContext<'a>) -> MiddlewareFuture<'a> {
        Box::pin(async { Ok(()) })
    }
}

#[cfg(test)]
mod tests;
