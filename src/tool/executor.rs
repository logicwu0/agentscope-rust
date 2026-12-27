//! Batch tool-call execution with stable result ordering.

use std::{fmt, sync::Arc};

use futures_util::future::join_all;
use serde::{Deserialize, Serialize};
use serde_json::json;

use crate::{
    ToolCallContext, ToolMiddleware,
    message::{Metadata, ToolCallBlock, ToolResultBlock, ToolResultState},
};

use super::{ToolContext, ToolError, ToolFuture, ToolRegistry, ToolResult};

/// The scheduling strategy used for a batch of tool calls.
#[derive(Clone, Copy, Debug, Default, Deserialize, Eq, Hash, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ToolExecutionMode {
    /// Wait for each call to finish before starting the next call.
    #[default]
    Sequential,
    /// Start all calls together while preserving their input order in results.
    Concurrent,
}

/// Executes model-produced tool calls through a shared [`ToolRegistry`].
///
/// Ordinary dispatch failures are represented as terminal error
/// [`ToolResultBlock`] values. This lets a batch retain one result per input
/// call even when some calls fail.
#[derive(Clone)]
pub struct ToolExecutor {
    registry: Arc<ToolRegistry>,
    mode: ToolExecutionMode,
    middleware: Vec<Arc<dyn ToolMiddleware>>,
}

impl ToolExecutor {
    /// Creates a sequential executor owning the supplied registry.
    #[must_use]
    pub fn new(registry: ToolRegistry) -> Self {
        Self::from_shared(Arc::new(registry))
    }

    /// Creates a sequential executor backed by a shared registry.
    #[must_use]
    pub const fn from_shared(registry: Arc<ToolRegistry>) -> Self {
        Self {
            registry,
            mode: ToolExecutionMode::Sequential,
            middleware: Vec::new(),
        }
    }

    /// Selects the scheduling strategy for batches.
    #[must_use]
    pub const fn with_mode(mut self, mode: ToolExecutionMode) -> Self {
        self.mode = mode;
        self
    }

    /// Returns the selected scheduling strategy.
    #[must_use]
    pub const fn mode(&self) -> ToolExecutionMode {
        self.mode
    }

    /// Returns the executor's shared tool registry.
    #[must_use]
    pub const fn registry(&self) -> &Arc<ToolRegistry> {
        &self.registry
    }

    pub(crate) fn replace_registry(&mut self, registry: ToolRegistry) {
        self.registry = Arc::new(registry);
    }

    /// Adds a policy for each validated invocation, including calls in batches.
    #[must_use]
    pub fn with_tool_middleware<M: ToolMiddleware + 'static>(self, middleware: M) -> Self {
        self.with_shared_tool_middleware(Arc::new(middleware))
    }

    /// Adds a shared tool policy in request order.
    #[must_use]
    pub fn with_shared_tool_middleware(mut self, middleware: Arc<dyn ToolMiddleware>) -> Self {
        self.middleware.push(middleware);
        self
    }

    /// Returns the tool policies in request order.
    #[must_use]
    pub fn tool_middleware(&self) -> &[Arc<dyn ToolMiddleware>] {
        &self.middleware
    }

    /// Executes one call and converts dispatch failures into error results.
    ///
    /// # Errors
    ///
    /// Returns [`ToolError`] only if a result cannot be constructed from the
    /// already-validated call identity.
    #[must_use]
    pub fn execute_one<'a>(
        &'a self,
        call: &'a ToolCallBlock,
        context: ToolContext,
    ) -> ToolFuture<'a, ToolResultBlock> {
        Box::pin(async move {
            if self.middleware.is_empty() {
                return self
                    .registry
                    .invoke(call, context)
                    .await
                    .or_else(|error| error_result(call, error));
            }
            let (tool, input) = match self.registry.validate_call(call) {
                Ok(validated) => validated,
                Err(error) => return error_result(call, error),
            };
            let ctx = ToolCallContext {
                call,
                input: &input,
                context: &context,
            };
            for layer in &self.middleware {
                if let Err(error) = layer.before_tool_call(ctx).await {
                    let mut metadata = Metadata::new();
                    metadata.insert("middleware".into(), json!(error));
                    return ToolResultBlock::finished(
                        call.id(),
                        call.name(),
                        error.message,
                        ToolResultState::Denied,
                    )
                    .map(|result| result.with_metadata(metadata))
                    .map_err(|err| {
                        ToolError::new(err.to_string()).with_code("invalid_tool_result")
                    });
                }
            }
            let mut result = match tool.invoke(call, context.clone()).await {
                Ok(result) => result,
                Err(error) => return error_result(call, error),
            };
            if result.state() == ToolResultState::Success {
                for layer in self.middleware.iter().rev() {
                    layer.after_tool_call(ctx, result.output_mut()).await;
                }
            }
            Ok(result)
        })
    }

    /// Executes a batch and returns exactly one result per call in input order.
    ///
    /// Sequential mode is the default because tools may have side effects.
    /// Concurrent mode starts every invocation together, but still returns
    /// results in the same order as `calls`.
    ///
    /// # Errors
    ///
    /// Returns [`ToolError`] only if a result cannot be constructed from an
    /// already-validated call identity. Tool lookup, validation, and execution
    /// failures are returned as error result blocks instead.
    #[must_use]
    pub fn execute_all<'a>(
        &'a self,
        calls: &'a [ToolCallBlock],
        context: ToolContext,
    ) -> ToolFuture<'a, Vec<ToolResultBlock>> {
        Box::pin(async move {
            match self.mode {
                ToolExecutionMode::Sequential => {
                    let mut results = Vec::with_capacity(calls.len());
                    for call in calls {
                        results.push(self.execute_one(call, context.clone()).await?);
                    }
                    Ok(results)
                }
                ToolExecutionMode::Concurrent => join_all(
                    calls
                        .iter()
                        .map(|call| self.execute_one(call, context.clone())),
                )
                .await
                .into_iter()
                .collect(),
            }
        })
    }
}

impl fmt::Debug for ToolExecutor {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ToolExecutor")
            .field("registry", &self.registry)
            .field("mode", &self.mode)
            .field("middleware", &self.middleware.len())
            .finish()
    }
}

fn error_result(call: &ToolCallBlock, error: ToolError) -> ToolResult<ToolResultBlock> {
    let mut metadata = Metadata::new();
    metadata.insert(
        "error".to_owned(),
        json!({
            "message": &error.message,
            "code": &error.code,
            "retryable": error.retryable,
        }),
    );
    ToolResultBlock::finished(
        call.id(),
        call.name(),
        error.message,
        ToolResultState::Error,
    )
    .map(|result| result.with_metadata(metadata))
    .map_err(|result_error| {
        ToolError::new(result_error.to_string()).with_code("invalid_tool_result")
    })
}
