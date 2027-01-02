//! `AgentScope` for Rust.

#![forbid(unsafe_code)]

pub mod agent;
pub mod context;
pub mod memory;
pub mod message;
pub mod middleware;
pub mod model;
pub mod pipeline;
pub mod tool;

pub use pipeline::{
    DELEGATION_CHECKPOINT_VERSION, DelegationCheckpoint, DelegationContext, DelegationDecision,
    DelegationError, DelegationEvent, DelegationEventStream, DelegationFuture, DelegationOutput,
    DelegationPolicy, DelegationRecord, DelegationRound, DelegationStop, DelegationStore,
    DelegationStreamFuture, GROUP_CHAT_CHECKPOINT_VERSION, GroupChatCheckpoint, GroupChatError,
    GroupChatEvent, GroupChatEventStream, GroupChatFailure, GroupChatOutput, GroupChatPipeline,
    GroupChatRecord, GroupChatStatus, GroupChatStop, GroupChatStore, GroupChatStreamFuture,
    GroupChatTurn, HANDOFF_CHECKPOINT_VERSION, HandoffCheckpoint, HandoffConfigError, HandoffEvent,
    HandoffEventStream, HandoffMember, HandoffPipeline, HandoffRecord, HandoffStore,
    HandoffStreamFuture, InMemoryDelegationStore, InMemoryGroupChatStore, InMemoryHandoffStore,
    InMemoryLeaderWorkerStore, InMemoryParallelStore, InMemoryPipelineStore, InMemoryRoutedStore,
    LEADER_WORKER_CHECKPOINT_VERSION, LeaderWorkerCheckpoint, LeaderWorkerError, LeaderWorkerEvent,
    LeaderWorkerEventStream, LeaderWorkerFailure, LeaderWorkerOutput, LeaderWorkerPipeline,
    LeaderWorkerRecord, LeaderWorkerStore, LeaderWorkerStreamFuture, ModelDelegationPolicy,
    ModelRouter, ModelRouterConfigError, ModelSpeakerPolicy, PARALLEL_CHECKPOINT_VERSION,
    PIPELINE_CHECKPOINT_VERSION, ParallelBranchCheckpoint, ParallelBranchOutcome,
    ParallelBranchResult, ParallelCheckpoint, ParallelError, ParallelEvent, ParallelEventStream,
    ParallelFailure, ParallelFuture, ParallelOutput, ParallelPipeline, ParallelRecord,
    ParallelStore, ParallelStreamFuture, PendingRound, PipelineCheckpoint,
    PipelineCheckpointStatus, PipelineConfigError, PipelineError, PipelineEvent,
    PipelineEventStream, PipelineFailure, PipelineFuture, PipelineOutput, PipelineRecord,
    PipelineStep, PipelineStore, PipelineStoreError, PipelineStoreFuture, PipelineStreamFuture,
    ROUTED_CHECKPOINT_VERSION, RoundRobinSpeakerPolicy, RouteSelection, RouteSelectionError,
    RouteSelectionFuture, RoutedCheckpoint, RoutedCheckpointStatus, RoutedConfigError, RoutedError,
    RoutedEvent, RoutedEventStream, RoutedFailure, RoutedFuture, RoutedOutput, RoutedPipeline,
    RoutedRecord, RoutedStore, RoutedStreamFuture, SequentialPipeline, SpeakerDecision,
    SpeakerSelectionContext, SpeakerSelectionFuture, SpeakerSelectionPolicy, WorkerAssignment,
    WorkerPlan, WorkerReport,
};

pub use agent::{
    AGENT_STATE_VERSION, Agent, AgentError, AgentEvent, AgentEventStream, AgentFuture, AgentHook,
    AgentHookError, AgentHookEvent, AgentHookFuture, AgentHookResult, AgentInterruptHandle,
    AgentInterruptToken, AgentResult, AgentState, ContextManagedAgent, InMemoryStateStore,
    PendingToolCalls, PendingToolExecution, ReActAgent, RecoverableAgent, StateKey, StateRecord,
    StateStore, StateStoreError, StateStoreFuture, StateStoreResult, StatefulAgent,
    ToolConfirmation, ToolConfirmationDecision,
};
pub use context::{
    ChatModelSummarizer, ContextAugmentationError, ContextAugmentationFuture, ContextAugmenter,
    ContextInput, ContextPolicy, ContextSummarizer, ContextSummary, FullContext,
    HeuristicTokenCounter, OffloadStore, OffloadedTextChunk, RecentTurns, SummaryError,
    SummaryFuture, TokenBudget, TokenBudgetError, TokenCount, TokenCountAccuracy, TokenCounter,
    ToolResultOffload, ZeroContextTurns,
};
#[cfg(feature = "sqlite")]
pub use memory::SQLiteMemory;
pub use memory::{InMemoryMemory, Memory, MemoryError, MemoryFuture, MemoryResult};
pub use middleware::{
    MiddlewareError, MiddlewareFuture, ModelMiddleware, ModelRequestContext, ModelResponseContext,
    ToolCallContext, ToolMiddleware, ToolOutputFuture,
};

pub use model::{
    ChatEvent, ChatEventStream, ChatModel, ChatRequest, ChatRequestError, ChatResponse,
    ChatResponseAccumulator, ChatStreamError, FinishReason, GenerateOptions, MockChatModel,
    ModelCapabilities, ModelCapability, ModelError, ModelFuture, ModelResult, OpenAIChatModel,
    OpenAIChatModelBuilder, OpenAIConfigError, RetryPolicy, ToolDefinition,
};

pub use message::{
    Base64Source, ContentBlock, DataBlock, DataBlockError, DataSource, Metadata, Msg,
    PermissionBehavior, PermissionRule, Role, StructuredOutputBlock, StructuredOutputError,
    StructuredOutputState, TextBlock, ThinkingBlock, ThinkingBlockError, ToolCallBlock,
    ToolCallError, ToolCallState, ToolResultBlock, ToolResultContent, ToolResultError,
    ToolResultOutput, ToolResultState, UrlSource, Usage,
};

pub use tool::TOOL_IDEMPOTENCY_KEY;
pub use tool::{
    AgentTool, IdempotencyClaim, IdempotencyRequest, IdempotencyStore, IdempotentTool, MockTool,
    PersistentIdempotentTool, Tool, ToolContext, ToolError, ToolExecutionMode, ToolExecutor,
    ToolFuture, ToolInvocation, ToolRegistry, ToolResult,
};

/// The current crate version.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

#[cfg(test)]
mod tests {
    use super::VERSION;

    #[test]
    fn version_matches_package_version() {
        assert_eq!(VERSION, "0.1.0");
    }
}
