use std::sync::Arc;

use crate::{
    AgentError, AgentHookEvent, AgentInterruptToken, AgentResult, ChatRequest, ChatResponse,
    ModelMiddleware, ModelRequestContext, ModelResponseContext, ToolMiddleware,
};

use super::{ReActAgent, ensure_not_interrupted};

impl ReActAgent {
    /// Adds a policy to the agent's tool executor.
    #[must_use]
    pub fn with_tool_middleware<M: ToolMiddleware + 'static>(self, middleware: M) -> Self {
        self.with_shared_tool_middleware(Arc::new(middleware))
    }

    /// Adds a shared policy to the agent's tool executor.
    #[must_use]
    pub fn with_shared_tool_middleware(mut self, middleware: Arc<dyn ToolMiddleware>) -> Self {
        self.tools = self.tools.with_shared_tool_middleware(middleware);
        self
    }

    /// Adds a model middleware. The first registered layer runs first on
    /// requests and last on completed responses.
    #[must_use]
    pub fn with_model_middleware<M: ModelMiddleware + 'static>(self, middleware: M) -> Self {
        self.with_shared_model_middleware(Arc::new(middleware))
    }

    /// Adds a shared model middleware.
    #[must_use]
    pub fn with_shared_model_middleware(mut self, middleware: Arc<dyn ModelMiddleware>) -> Self {
        self.model_middleware.push(middleware);
        self
    }

    /// Returns model middleware in request order.
    #[must_use]
    pub fn model_middleware(&self) -> &[Arc<dyn ModelMiddleware>] {
        &self.model_middleware
    }

    /// Returns the number of additional messages to pin during budgeting.
    pub(super) async fn apply_model_middleware(
        &self,
        step: usize,
        request: &mut ChatRequest,
        interrupt: &AgentInterruptToken,
    ) -> AgentResult<usize> {
        let start = usize::from(self.system_prompt.is_some());
        let mut next_instruction = start;
        for layer in &self.model_middleware {
            let mut cancellation = interrupt.clone();
            tokio::select! {
                biased;
                () = cancellation.cancelled() => return Err(AgentError::Interrupted),
                result = layer.before_model_call(ModelRequestContext {
                    agent_name: &self.name,
                    step,
                    request,
                    next_instruction: &mut next_instruction,
                }) => result.map_err(AgentError::Middleware)?,
            }
        }
        Ok(next_instruction - start)
    }

    pub(super) async fn check_model_response(
        &self,
        step: usize,
        response: &ChatResponse,
        interrupt: &AgentInterruptToken,
    ) -> AgentResult<()> {
        for layer in self.model_middleware.iter().rev() {
            let mut cancellation = interrupt.clone();
            tokio::select! {
                biased;
                () = cancellation.cancelled() => return Err(AgentError::Interrupted),
                result = layer.after_model_call(ModelResponseContext {
                    agent_name: &self.name,
                    step,
                    response,
                }) => result.map_err(AgentError::Middleware)?,
            }
        }
        self.notify_hooks(&AgentHookEvent::AfterModelCall {
            step,
            response: response.clone(),
        })
        .await?;
        ensure_not_interrupted(interrupt)
    }
}
