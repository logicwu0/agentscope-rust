# AgentScope Rust

[![CI](https://github.com/logicwu0/agentscope-rust/actions/workflows/ci.yml/badge.svg)](https://github.com/logicwu0/agentscope-rust/actions/workflows/ci.yml)

[English](README.md) | [简体中文](README.zh-CN.md)

A community-driven, Rust-native agent framework inspired by
[AgentScope](https://github.com/agentscope-ai/agentscope).

> [!IMPORTANT]
> This project is in its early design stage. It is not currently affiliated
> with or endorsed by the AgentScope maintainers, and it is not ready for
> production use.

## Vision

AgentScope Rust aims to bring AgentScope's core ideas to the Rust ecosystem
without mechanically translating its Python API.

The project intends to provide:

- Rust-native abstractions for messages, models, tools, memory, and agents
- Async and streaming execution built on the Rust async ecosystem
- Strongly typed, provider-neutral data structures
- Cancellation, timeouts, backpressure, and predictable error handling
- Interoperability through standards such as MCP, A2A, and OpenTelemetry
- Small, reliable binaries suitable for services, CLIs, edge workloads, and
  embedded agent runtimes

Conceptual and protocol compatibility with AgentScope is a goal. Exact API and
behavioral compatibility will be evaluated feature by feature.

## Current Status

**Milestone 4 — minimal agent loop**

The project foundation and continuous integration are in place. The public API
now provides roles, text, thinking, validated multimodal data blocks,
streaming-aware tool calls, multimodal tool results, and streaming structured
JSON output blocks, token usage accounting, provider-neutral chat model
responses, deterministic streaming event accumulation, and an object-safe
asynchronous chat model interface with a deterministic mock. `OpenAIChatModel`
can now call and stream from OpenAI-compatible chat-completions APIs, including
DeepSeek, with tool calls, structured output, token usage, timeouts, and
structured provider errors. The SSE decoder handles arbitrary HTTP chunk
boundaries and provider-side stream errors. The first tool-layer API now adds
an object-safe asynchronous `Tool` trait, invocation contexts, structured tool
errors, a deterministic mock, and a named registry with precompiled local JSON
Schema validation. A batch executor runs calls sequentially by default or
concurrently when requested, preserves input order, and converts individual
dispatch failures into structured tool-result errors. The first non-streaming
`ReActAgent` now connects model generation, tool execution, observations, and
the final response in a bounded loop. An object-safe `Memory` interface and
thread-safe `InMemoryMemory` can preserve complete conversations across agent
replies. The optional `sqlite` feature adds transactional, session-isolated
`SQLiteMemory` persistence for local applications and single-node services. A
serializable `AgentEvent` protocol defines model deltas, tool execution, step
completion, final replies, and terminal errors. `ReActAgent::stream` now emits
those events in real time across the complete model-tool-model loop. Read-only,
object-safe asynchronous `AgentHook`s can observe reply, observation, model,
and tool lifecycle boundaries in deterministic registration order.
`StatefulAgent::observe` stores external messages in configured conversation memory
without triggering a model call. A cloneable `AgentInterruptHandle` provides
cooperative checkpoints around model calls, streaming chunks, and tool
execution. Interrupted tool calls are closed with persisted `interrupted`
results so later conversation state remains structurally valid. Cancellation
does not roll back external side effects already performed by a tool. A
versioned, JSON-serializable `AgentState` can now snapshot and atomically
restore complete conversation history through the object-safe `StatefulAgent` API.
Runtime interruption controls are intentionally excluded from persisted state.
The object-safe `StateStore` API now keys records by user and session, protects
writes with optimistic revision checks, and includes a thread-safe
`InMemoryStateStore`. A bound `ReActAgent` automatically loads and saves state
around replies, streams polled through their terminal event, and observations.
Named tools can now require explicit human confirmation. The agent persists a
`PendingToolCalls` checkpoint, emits a structured pause outcome, rejects
unrelated messages while paused, and resumes with per-call approve or deny
decisions. Denied calls become model-visible `denied` tool results.

```rust
use std::time::Duration;

use agentscope::{ChatModel, ChatRequest, Msg, OpenAIChatModel, RetryPolicy};

let model = OpenAIChatModel::builder()
    .model("deepseek-chat")
    .api_key_from_env("DEEPSEEK_API_KEY")?
    .base_url("https://api.deepseek.com")
    .retry_policy(
        RetryPolicy::new(2)
            .with_initial_delay(Duration::from_millis(250))
            .with_max_delay(Duration::from_secs(10)),
    )
    .build()?;

let response = model
    .generate(ChatRequest::new([Msg::user("Hello")]))
    .await?;
```

Run the complete example without putting the key in source code or a committed
configuration file:

```shell
cargo run --example hooks
cargo run --example middleware
cargo run --example tool_middleware
cargo run --example agent_as_tool
cargo run --example agent_handoff
cargo run --example group_chat
cargo run -p agentscope-state-sqlite --example group_chat_restart
cargo run -p agentscope-state-sqlite --example handoff_restart
cargo run --example leader_worker
cargo run --example leader_worker_stream
cargo run --example leader_worker_checkpoint
cargo run --example leader_worker_rounds
cargo run --example leader_worker_rounds_checkpoint
cargo run --example interruption
cargo run --example state
cargo run --example session_state
cargo run --example tool_confirmation
DEEPSEEK_API_KEY='your-key' cargo run --example deepseek
DEEPSEEK_API_KEY='your-key' cargo run --example deepseek_stream
DEEPSEEK_API_KEY='your-key' cargo run --example deepseek_react
DEEPSEEK_API_KEY='your-key' cargo run --example deepseek_react_stream
```

```rust
let memory = Arc::new(SQLiteMemory::open("agentscope.db", "session-1").await?);
let agent = ReActAgent::new("Friday", model, tool_executor)?
    .with_max_steps(8)?
    .with_shared_memory(memory);

agent.observe(Msg::assistant("planner", "Use exact arithmetic.")).await?;
let reply = agent.reply(Msg::user("What is 6 * 7?")).await?;
```

Enable the persistent backend with `features = ["sqlite"]` in your dependency.
Call `snapshot` or `restore` only while no reply is active on that agent.
State-bound streams must be polled through their terminal event to perform their
final save.
Before an approved tool runs, the agent now persists a `PendingToolExecution`
checkpoint and supplies a stable key through `ToolContext::idempotency_key()`.
If execution stops before its result is saved, a restored agent returns
`AgentError::ToolExecutionInDoubt` instead of automatically running the tool
again. After checking the external system, submit a terminal `ToolResultBlock`
with `resolve_tool_execution` to continue the original reply.

If the application explicitly authorizes another attempt, call
`agent.retry_tool_execution(checkpoint.confirmation().reply_id()).await?`.
This retries all originally approved calls using their original idempotency
keys, including calls that may already have succeeded; denied calls stay denied.
An interrupted retry keeps the same uncertain checkpoint. The method is also
available through `dyn Agent`. No automatic retry is performed.

This prevents silent duplicate execution, but cannot guarantee exactly-once
external side effects by itself. Side-effecting tools should honor the supplied
idempotency key, and applications must reconcile uncertain outcomes before
resuming.

Wrap a side-effecting tool before registering it to enable process-local
deduplication: `registry.register(IdempotentTool::new(my_tool))?`.
Clones of the wrapper share cached results. Identical keys, JSON inputs, and all
context metadata reuse the original result, including errors; conflicting input
or context is rejected. Concurrent duplicates wait for one execution. Calls
without a key run normally; blank/non-string keys are rejected. Cancellation or
panic leaves an uncertain record and blocks another execution until the external
outcome is reconciled via the agent's `resolve_tool_execution` API.

The default capacity is 1024 keys, configurable with `IdempotentTool::with_capacity`.
Records are never evicted; new keyed calls fail when full. These records live only
in that wrapper's memory and are lost on restart. Durable deduplication still
requires a storage plugin or idempotency support in the external service.
Run the offline example with `cargo run --example idempotent_tool`.

### SQLite agent state plugin

`plugins/agentscope-state-sqlite` provides `SQLiteStateStore` independently of
the core crate's `sqlite` memory feature. Bind it with
`agent.with_state_store(key, SQLiteStateStore::open(path).await?)` and configure
`InMemoryMemory` as the agent's working memory. Complete snapshots, including
confirmation and uncertain-execution checkpoints, survive process restarts.
Writes check revisions in an immediate SQLite transaction. Schema version 1 uses
plugin-specific tables; unsupported versions fail without migration.

Run these commands separately to demonstrate an actual process restart (use a
fresh database path). The demo's `resume` command explicitly approves the tools:

```shell
cargo run -p agentscope-state-sqlite --example restart -- pause /tmp/agentscope-demo.db
cargo run -p agentscope-state-sqlite --example restart -- resume /tmp/agentscope-demo.db
```

The plugin persists agent state, not `IdempotentTool`'s result cache. For durable
tool deduplication, use the separate plugin below.

### SQLite idempotency plugin

`agentscope-idempotency-sqlite` implements the core `IdempotencyStore` contract.
Register `PersistentIdempotentTool` with a stable tenant/tool-version namespace:

```rust
let store = SQLiteIdempotencyStore::open("agent.db").await?;
registry.register(PersistentIdempotentTool::new("tenant-a:notes:v1", my_tool, store)?)?;
```

An atomic claim is saved before tool execution. Completed successes and errors
are reused across restarts for the same namespace, tool name, key, JSON input,
and complete context. Conflicting input/context is rejected. Unlike the in-memory
wrapper, concurrent duplicates of an unfinished invocation return
`idempotency_in_doubt` immediately; they do not wait or take over execution.
Cancelled executions, panics, and failed completion writes retain uncertain
records. The agent preserves its execution checkpoint for these outcomes.

After stopping/fencing the original worker and verifying the external outcome,
call `store.reconcile(request, verified_result).await?` with the original
`IdempotencyRequest`. Then `agent.retry_tool_execution(reply_id)` retrieves the
stored result and continues the conversation without invoking that tool again.
Completed results cannot be overwritten. `resolve_tool_execution` alone resolves
agent state; it does not update the separate idempotency store.

Records never expire or auto-retry. The database stores full inputs, context
metadata, and outputs; protect it as application data. External effects are not
transactional with SQLite, so an interrupted invocation still requires outcome
reconciliation. Retention policies are a future extension.

Run these commands as separate processes, using a fresh database for `first`:

```shell
cargo run -p agentscope-idempotency-sqlite --example idempotency_restart -- first /tmp/agentscope-idempotency.db
cargo run -p agentscope-idempotency-sqlite --example idempotency_restart -- replay /tmp/agentscope-idempotency.db
```

The first process executes once; the replay process executes zero tools and
returns the same result. Both SQLite plugins can share the same database file.

### Interactive command-line chat

The `agentscope-chat` workspace example combines streaming chat, human-confirmed
`multiply` calls, SQLite agent state, and durable tool deduplication:

```shell
# No API key or network required:
cargo run -p agentscope-chat -- --offline --session demo
# With DEEPSEEK_API_KEY already exported in your local environment:
cargo run -p agentscope-chat -- --user alice --session deepseek
```

Try `multiply 6 7`, exit with `/quit` while approval is pending, then restart with
the same database, user, and session and enter `/approve`. Use `/history` to see
the restored conversation. Offline mode echoes ordinary messages and only parses
`multiply A B`; it is a deterministic demo, not a language model.

Commands: `/help`, `/status`, `/history`, `/approve` (all pending calls),
`/deny [reason]` (all pending calls), `/retry`, `/resolve CALL_ID VERIFIED_TEXT`,
and `/quit`. Reconciliation accepts verified successful text results and updates
the idempotency store; then `/retry` continues using cached results. Check the
external outcome and stop the original worker before resolving an uncertain call.

Chat and replies after approval/recovery are streamed, with tool start/finish
events shown by the CLI. Use one process per session. `/quit` or EOF between
turns preserves completed state; forcefully exiting during generation can lose
uncommitted text. The default database is `agentscope-chat.db` (gitignored);
`--db PATH` selects another file. API keys are read only from the environment,
never from chat input or a CLI flag. Local `.env` files are not automatically read.
Use different sessions for offline tests and real conversations.

The object-safe agent API now also offers `stream_resume_tool_calls`,
`stream_retry_tool_execution`, and `stream_resolve_tool_execution`. Each returns
an `AgentEventStream`; the existing non-streaming methods remain available.
Validation happens before returning the stream, while tool execution starts only
when polled. Step numbers and the original maximum-step budget are preserved.
Externally supplied results emit `ToolFinished` without a `ToolStarted` event.

Recovery streams save execution checkpoints before tools and save completed tool
observations before continuing the model. Tool start events precede batch
execution; finish events follow batch completion in call order. Consume through
the terminal event for the final save; save failures become terminal errors.
Dropping during tool execution leaves a checkpoint to reconcile/retry. Dropping
during subsequent model output retains tool results but discards partial text;
send a new message to continue from the saved conversation. The original worker
must be stopped before another process retries or reconciles the same session.

### Agent capabilities and migration

The base `Agent` now requires only `name`, `reply`, `stream`, and
`interrupt_handle`. All pipelines depend only on this execution contract.

| Interface | Optional capability |
| --- | --- |
| `StatefulAgent: Agent` | `observe`, `snapshot`, `restore` |
| `ContextManagedAgent: Agent` | `compact_context`, `clear_context_summary` |
| `RecoverableAgent: Agent` | Tool approval, reconciliation, explicit retry, and streaming variants |

`ReActAgent` implements all four traits; inherent method calls are unchanged.
This is a breaking trait migration: move optional methods out of custom
`impl Agent` blocks into the corresponding separate trait implementations.
Consumers must retain the required capability, e.g. `Arc<dyn StatefulAgent>`;
`dyn Agent` no longer exposes snapshots. There is no automatic capability
discovery or unsupported-operation placeholder. Snapshots still use `AgentState`,
not a generic format for arbitrary research algorithm state.

Custom agents can capture an operation-scoped token with `interrupt_handle.token()`
and honor cancellation using `is_interrupted()` or `cancelled().await`.
Keep a handle alive while waiting. Prior interrupts do not cancel new tokens.
See `tests/agent_capabilities.rs` for a minimal implementation exercised through
sequential, parallel, and routed pipelines.

### Algorithm-supplied context

The independent [experience retrieval plugin](plugins/agentscope-experience/README.md)
provides a deterministic keyword/Top-K baseline and an offline request-inspection
example: `cargo run -p agentscope-experience --example recall`. It is not a paper
reproduction or evidence of improved agent performance.

Implement `ContextAugmenter` and register it with `with_context_augmenter` (or
`with_shared_context_augmenter`) to retrieve experience or other reference text
before each actual model step. Providers receive read-only selected messages,
agent name and step number; they cannot rewrite tools, permissions or history.
Run `cargo run --example context_augmentation` for an offline example.

Providers run in order against the same unaugmented input, after summary/context
selection and offload projection. Nonempty results become labeled user-role
reference messages after the system/summary prefix, before conversation history.
They are pinned and counted by the token budget; oversized additions fail before
model invocation. Before-model hooks see the final augmented request. Additions
do not enter memory or snapshots, but can appear in model requests/hook logs.
Labels are not a security boundary against prompt injection.

Streaming and recovery use the same path. Retrieval failure stops the model step;
interruption cancels pending retrieval. Providers must be read-only/cancellation-safe
and bind session/tenant access themselves. Reattach providers when restoring state;
recovery retrieves again and may see changed external data. Summary generation and
automatic-compaction probes do not retrieve context; a later augmented request can
still exceed budget and fail without another compaction attempt. This extension is
not a general planner, an algorithm implementation, or a Python service integration.

### Model middleware

Register a `ModelMiddleware` with `agent.with_model_middleware(policy)` or share
one via `with_shared_model_middleware`. Run `cargo run --example middleware` to
inspect a modified request offline. Unlike read-only lifecycle hooks, middleware
can change generation options and add trusted system instructions for one step.
Use `ContextAugmenter` for retrieved reference data, not system instructions.

1. After context retrieval, `before_model_call` runs in registration order.
   Each layer sees previous edits. Instructions are pinned after the base system
   prompt. Budget checks run next, then the before-model hook sees the final request.
2. On a complete response, `after_model_call` runs in reverse order before the
   after-model hook, assistant memory writes and tool execution. This is a
   read-only check, not a cleanup handler or a filter for already streamed deltas.

Returning `MiddlewareError` stops the chain with `AgentError::Middleware` (a terminal
`AgentEvent::Error` when streaming). It does not roll back user input or earlier
steps. Pending checks can be interrupted. Recovery runs policies again for the
next model step; summaries and compaction probes skip them. Reattach middleware
when restoring state. Request edits are not stored in memory or snapshots.

### Tool middleware

Register `ToolMiddleware` on a `ToolExecutor` or `ReActAgent` with
`with_tool_middleware(policy)` or `with_shared_tool_middleware(shared)`.
Run `cargo run --example tool_middleware` offline to see a private lookup
denied and a public roster reduced to a count.

- After lookup and JSON Schema validation, `before_tool_call` checks the call,
  parsed input and context in registration order. These are read-only, including
  approved arguments and idempotency keys. Returning `MiddlewareError` stops
  that call before dispatch. The model receives a `Denied` result with the
  message; details are in `metadata["middleware"]`. Other calls still run.
- On success, `after_tool_call` can edit the output in reverse registration
  order before agent hooks, memory and tool-finished events. It cannot undo
  side effects or change result metadata, errors or raw idempotency records.
- The same checks apply to streamed replies, approved calls and explicit retries.
  Denying a retry preserves the uncertain execution checkpoint. User-denied
  calls and externally supplied results skip the executor. Direct calls to
  `ToolRegistry::invoke` or the tool itself also bypass executor policies.

Reattach policies on restore. Keep them cancellation-safe and allow for
overlapping calls in concurrent mode. Do not include secrets in rejection messages.

### Agent as Tool

Register any `Agent` as an ordinary tool. The parent model chooses when to call
the worker and uses its answer to continue its own reply. Run the offline
[editor and reviewer example](examples/agent_as_tool.rs) with
`cargo run --example agent_as_tool`.

```rust
let mut registry = ToolRegistry::new();
registry.register(AgentTool::new("review_draft", "Review a draft for clarity", reviewer)?)?;
let editor = ReActAgent::new("editor", model, ToolExecutor::new(registry))?;
```

- The only input is a non-blank string, e.g. `{"task":"Review this draft: ..."}`.
  The worker receives it as a user message, without automatic forwarding of
  parent history, tool metadata or idempotency keys. Final assistant text and
  complete JSON are joined with newlines. Thinking, nested tool results and
  binary blocks are omitted. Empty or unfinished answers fail.
- Parent tool middleware and approvals still apply. A streaming parent emits
  normal tool events and waits for one worker reply, not nested token deltas.
  Worker approval requires separate handling (`agent_confirmation_required`);
  uncertain execution remains in doubt. No automatic approval or retry occurs.
- Use `AgentTool::from_shared` for an `Arc<dyn Agent>`. Keep stateful workers
  separate per session and avoid delegation cycles. One adapter and its clones
  accept one active call at a time (`agent_busy` otherwise). Dropping the call
  stops polling the worker but cannot undo effects. Use an idempotency wrapper
  for keyed retries; the adapter itself does not deduplicate.

### Model-input context policies

`ReActAgent` defaults to `FullContext`, sending the entire history. Opt into a
recent-user-turn window explicitly:

```rust
use agentscope::RecentTurns;

let agent = agent.with_context_policy(RecentTurns::new(3)?);
```

A turn starts at a `Role::User` message and includes subsequent model/tool
messages until the next user message. N includes the current turn and must be
positive. Historical system messages and the configured system prompt are always
retained. Histories with no more than N user turns are unchanged. A boundary
crossing a tool-call/result pair expands backwards to the call's turn, retaining
the complete exchange. This is not a strict message/token limit and does not
repair already malformed histories.

Selection affects only each model request, never the complete history in
`Memory`, snapshots, or `StateStore`. Normal, streaming, confirmation, retry, and
external-result recovery paths share the same assembly logic. Before-model hooks
see the selected request. Policies are runtime configuration, not persisted
state; reconfigure them when rebuilding an agent. Implement the synchronous
`ContextPolicy` trait for custom selection, preserving ordering, the active turn,
and tool-call/result pairs without performing I/O. Use
`with_shared_context_policy` to attach a shared policy.

Retrieval is not included yet. Summarization and oversized text-result offload are
separate opt-in capabilities described below. Run `cargo run --example context` offline: the final model
input contains 2 messages while the snapshot retains all 6 history messages.

### Per-request token budgets

Optionally apply a context-window budget **after** context selection:

```rust
use agentscope::TokenBudget;

// Choose limits appropriate for your model; these are example values.
let agent = agent.with_token_budget(TokenBudget::new(8192, 1024)?);
```

This reserves 1024 output tokens and permits 7168 input tokens, including system
messages, tool definitions, and history. The output reservation must be positive
and smaller than the window. When `GenerateOptions::max_tokens` is absent it is
set to the reservation; a smaller positive value is preserved, but zero or a
larger value is rejected. Do not override that cap with provider-specific options.
The full reservation remains deducted even if the explicit output cap is smaller.

The default `HeuristicTokenCounter` reports **Estimated**, using serialized input
UTF-8 bytes divided by three (rounded up), plus 16. It includes message roles,
names, content, tools, structured-output schema, and extra provider options. It
is not a model tokenizer or a guaranteed upper bound. Leave headroom or attach
a model-specific `TokenCounter` via `with_counter` / `with_shared_counter`; the
counter returns `TokenCount` with `Estimated` or `Exact` accuracy. Exactness is
the custom counter's responsibility, including model-specific wire formatting.
The heuristic rejects multimodal messages/tool results instead of guessing their
cost from URLs or base64. Counter failures stop the request without sending it.

If over budget, complete old user turns are removed and the request is counted
again, retaining system messages and tool dependencies. If protected content
still cannot fit, `AgentError::TokenBudget(TokenBudgetError::Exceeded { .. })`
reports the count, its accuracy, input allowance and output reservation. Streaming
paths emit a terminal error instead of success. Existing context policies must
still preserve the active turn and call/result pairs.

The full history remains stored, including a newly submitted user message on a
budget failure. If overflow occurs after a tool has completed, its observation
is retained; recovery paths also save it and clear the completed checkpoint.
Adjust the budget/policy and continue the saved conversation; do not blindly
retry an already completed tool. As with context policies, budget/counter settings
are runtime configuration and must be reapplied after rebuilding the agent.
This is per-request input budgeting, not a cumulative reply/cost limit or automatic
summarization. Offline example: `cargo run --example token_budget`.

### Explicit history summarization

Configure `ChatModelSummarizer` with a chosen `ChatModel` and its own `TokenBudget`,
then attach it using `with_summarizer` (or `with_shared_summarizer` for a custom
asynchronous `ContextSummarizer`). It may use the same model as the agent or a
separately configured one. Unless automatic compaction is explicitly enabled,
only an explicit call invokes it:

```rust
let summary = agent.compact_context(3).await?; // keep at least 3 recent user turns
// Later, discard only the summary, never the raw history:
agent.clear_context_summary().await?;
```

Both methods support `dyn Agent`. Compaction returns `Some(ContextSummary)` when
committed, or `None` without a model call if there is no newly eligible old prefix.
Only completed old turns with matched terminal tool results are eligible. Active
operations on the same agent/clones return `Busy`; pending confirmation or uncertain
execution checkpoints must be resolved first. Do not modify shared memory directly
or reenter this agent from the summarizer. Separate processes rely on store revisions.

The built-in adapter makes one non-streaming, tool-free model call with the raw
source encoded as data in one user message. It preserves goals, constraints, facts,
decisions, tool outcomes and open tasks by instruction, not by guarantee. System
messages are retained verbatim outside the summary; thinking blocks are not sent
to the summary model. Multimodal sources are not supported by this adapter. Its
separate budget cannot truncate source turns; input too large for that budget
fails without a model call. Empty, truncated or tool-call responses are rejected.
This adapter adds no chunking or extra retry layer. Model-level retries
may still apply, and a real summary model costs tokens and can omit or distort facts.

Original messages are never rewritten. `AgentState` **v4** stores a separate summary,
covered-prefix length and SHA-256 source fingerprint; v1–v3 states without summaries
remain readable. SQLite state persistence needs no database schema change. Older
agent versions cannot restore v4 state. Rebuilding an agent restores the summary
without needing a summarizer, but future compaction requires configuring one again.
`Memory`/`SQLiteMemory` alone stores raw messages, not the summary; use snapshots or
`StateStore` for restartable summaries.

Model input contains the configured system prompt, an assistant-role reference
summary (not a system instruction), retained historical system messages and the
unsummarized suffix. Context selection still applies to that suffix; the summary
is separately pinned during token budgeting. Every normal, streamed and recovery
model call uses the same projection. Modified source prefixes are rejected rather
than silently using stale summaries. The fingerprint is a consistency check, not
proof that a model summary is factually correct or that stored data is authentic.

Compaction re-summarizes the eligible original prefix, not the previous summary,
avoiding repeated summary-of-summary loss. The new projected context must be smaller
in serialized bytes (not a promise of fewer actual tokens), and must pass the agent's
configured token budget before installation. Model/validation failures, interruption
and rejected store writes leave the old summary unchanged. Persisted state is written
before the runtime summary is replaced; if a store acknowledgement is uncertain,
reload to discover what committed. Use `clear_context_summary` to return to raw
context, still subject to the configured context policy and budget.

Offline example with deterministic models: `cargo run --example compaction`.

### Opt-in automatic compaction before new replies

After configuring memory, a summarizer, and the agent's `TokenBudget`, explicitly
enable `agent.with_auto_compaction(1)?`. Use `without_auto_compaction()` to disable
it without deleting summaries. Configuration is runtime-only and defaults to OFF.
Enabling it authorizes extra summary-model calls and their cost. The setting keeps
at least N **existing** recent user turns, in addition to the incoming message;
it never summarizes that new input. This conservative first version may reject a
request even if summarizing more recent material would make it fit.

Before each new `reply`/`stream`, the agent checks projected history plus the incoming
message, after `ContextPolicy` but **before** the budget silently drops old turns.
If it fits, no summarizer is called. Only input overflow triggers one attempt.
Missing configuration, unsupported content and other counter errors fail directly.
The candidate summary must fit with the selected recent context and incoming message
without further budget truncation; otherwise the operation fails instead of retrying
or falling back to silently dropping history. No eligible prefix also fails without
a summary-model call. Model-level retries remain the model's responsibility.

Streams emit `ContextCompactionStarted`, then `ContextCompactionCompleted` on commit
or `ContextCompactionFailed` followed by terminal `Error`. These are pre-model events,
not ReAct steps; `Completed` is emitted only after the summary is durably saved when
a store is bound. Validation errors before an attempt emit only terminal `Error`.
The non-streaming interface returns the result/error without an event stream.
Preflight failure/cancellation preserves the previous summary and does not append
the incoming message. Dropping after `Completed` retains the committed summary but
not the incoming message until polling continues. A later main-model failure does
not undo a successfully committed summary. Uncertain store acknowledgements still
require reloading state to determine what committed.

Each new reply can attempt compaction at most once. Intermediate tool steps and all
confirmation/retry/external-result continuations retain their existing budgeting
behavior and never trigger auto compaction. Pending checkpoints reject new replies
as before. Auto-enabled new replies serialize with operations on the same agent's
clones; don't reenter the same agent from its hooks/models/summarizer. Store revision
checks are still required across independent instances/processes.

Offline SDK demo: `cargo run --example auto_compaction`.
CLI opt-in (example limits, not detected model capabilities):

```shell
cargo run -p agentscope-chat -- --auto-compact 1 --context-window 8192 --output-reserve 1024
```

The CLI shows compaction events and uses the same DeepSeek model for summaries, with
a summary input/output window twice the configured context window and the same output
reservation. Without `--auto-compact`, no auto budget/summary configuration is applied.
With `--offline`, it uses an explicitly labelled placeholder summarizer that tests
the lifecycle but does **not** preserve semantic facts. The estimated counter and
lossy-summary limitations above still apply. No new state-format change is needed.

### Optional large tool-text offload and bounded reads

Core defines `OffloadStore`; the `agentscope-offload-file` plugin implements local
files. This is OFF by default. `with_tool_result_offload` enables projection and
registers `read_offloaded_text`, rejecting an existing tool with that name:

```rust
let store = std::sync::Arc::new(
    agentscope_offload_file::FileOffloadStore::new(".agentscope-offload/session-123")?
);
let agent = agent.with_tool_result_offload(
    agentscope::ToolResultOffload::new(store, 8192, 512, 2048)?
)?;
```

Limits are UTF-8 bytes: threshold, maximum preview, maximum read page. Successful
`ToolResultOutput::Text` above the threshold is durably stored before the model
receives a JSON reference containing ID, length, preview and reader details. The
serialized reference stays within the threshold, including escaping. Read with
`id`, `offset`, `max_bytes`; continue at `next_offset` until `eof`. Offsets must be
character boundaries; read limits must be at least four bytes. Read-page JSON
wrapping/escaping adds overhead, so keep a `TokenBudget`; offload does not guarantee
that every request fits its window.

Projection runs after summary/history selection and before budget checks, through
the common normal, streaming and recovery request path. Read pages are not
recursively offloaded. Raw memory, events, checkpoints and idempotency results are
unchanged, as are call IDs, result states and timestamps. Storage failures stop
the model request, without turning a completed tool into a failed execution or
automatically rerunning it. Summarizers still receive original history and retain
their independent input budget.

The file plugin uses content hashes, temporary files, no-clobber publication and
file/directory sync. Reads are bounded, not whole-file loads. Blocking file I/O
runs in the blocking thread pool; cancellation may leave an unused durable blob.
Use a private per-session directory and restore with the same directory/config.
Sharing directories shares reader access. The directory and all ancestors must
be trusted: this is not a filesystem sandbox and IDs are not user authentication.
Only content IDs are accepted, never arbitrary paths; symlink files are rejected.
Files contain unencrypted original content. Never publish them. The repository
ignores `/.agentscope-offload/`; ignore custom locations yourself.

V1 excludes block/multimodal, error and unfinished results, automatic retention,
quotas and chunked summarization. It does not reduce raw state storage or memory.
Offline SDK demo: `cargo run -p agentscope-offload-file --example offload`.

### Optional local MCP tool plugin

`agentscope-mcp` is an independent stdio tools client, OFF by default. Configure a
trusted executable, args and explicit environment in `StdioConfig`, connect via
`McpClient::connect(config).await?`, then pass `client.registry("local").await?`
to `ToolExecutor`. Namespaced tools (`local__remote_name`) use existing
confirmation, streaming recovery, idempotency wrappers and large-text offload.

V1 covers protocol `2025-11-25` / `2025-06-18` initialize, paginated discovery,
tools/call and ping. Text/structured JSON results and input/output schema checks
are supported; unsupported content is an explicit error. Calls are serialized and
bounded by request time/frame size. No inherited environment or ToolContext
metadata forwarding; server annotations never grant permissions.

Timeout/disconnect/cancellation closes the connection without retries/reconnect.
Effects may have happened: confirmed calls retain uncertain checkpoints and
idempotency wrappers leave uncertain records unresolved. Reconcile externally
before retrying. Generic MCP servers do not guarantee idempotency. `close()` closes
stdin, waits, then kills the direct child if needed, not arbitrary process trees.
Launching a server already executes application-privileged code: this is no sandbox.

HTTP/OAuth, dynamic refresh, resources/prompts and multimodal mapping remain TODO.
This is a tools subset, not a full conformance claim. See the
[plugin README](plugins/agentscope-mcp/README.md). Offline demo on macOS/Linux with
`/usr/bin/python3`, no Python packages: `cargo run -p agentscope-mcp --example stdio`.

### Choosing a multi-agent pattern

Start with who decides which agents run. Each link opens an offline example.

| What you need | Pattern | What you get |
| --- | --- | --- |
| Pass a draft from writer to reviewer in a fixed order | [SequentialPipeline](examples/sequential_pipeline.rs) | The last reply and each stage's output |
| Ask several reviewers the same question independently | [ParallelPipeline](examples/parallel_pipeline.rs) | Separate results in configured order |
| Send a request to one agent chosen by your application | [RoutedPipeline](examples/routed_pipeline.rs) | The selected agent's original reply |
| Let a model choose one specialist from an allowed list | [ModelRouter](examples/model_routed_pipeline.rs) | The selected route and specialist's reply on success |
| Let each agent answer or pass control to an allowed peer | [HandoffPipeline](examples/agent_handoff.rs) | The final visible answer and ordered agent replies |
| Let participants discuss a topic one speaker at a time | [GroupChatPipeline](examples/group_chat.rs) | Shared transcript, last visible reply and stop reason |
| Let a parent agent consult a specialist during its own reasoning loop | [AgentTool](examples/agent_as_tool.rs) | A tool result the parent can use in its next step |
| Let a leader split a request into distinct tasks and combine the answers | [LeaderWorkerPipeline](examples/leader_worker.rs) | The plan, worker results and a synthesized answer |

For example, run `cargo run --example parallel_pipeline` to compare independent
answers, or `cargo run --example leader_worker` to see how a leader assigns
different tasks and writes a single final answer.

### Minimal sequential multi-agent pipeline

`SequentialPipeline` calls a fixed list of `Arc<dyn Agent>` in order, e.g. writer
then reviewer:

```rust
let pipeline = agentscope::SequentialPipeline::new(vec![
    std::sync::Arc::new(writer),
    std::sync::Arc::new(reviewer),
])?;
let result = pipeline.run(agentscope::Msg::user("Draft and review this note")).await?;
println!("{}", result.message.text_content("").unwrap_or_default());
```

The list must be nonempty with unique nonblank agent names. The first agent gets
the original input; later agents receive only the preceding reply's visible text,
joined by newline, in a fresh User message named after the preceding stage. No
original task, full history, thinking, metadata or usage is forwarded; text is
never promoted to system instructions and remains untrusted. Blank/thinking-only
intermediate outputs or replies containing tool, multimodal or structured blocks
stop the handoff rather than silently dropping unsupported content. The final
agent's original reply is returned unchanged.

Supply separate Memory instances and distinct StateKeys if sharing a backend.
The pipeline never merges memories, but cannot detect deliberately shared backing
memory through `dyn Agent`. Overlapping runs on this pipeline or its clones return
Busy. Do not concurrently use its agents elsewhere. New runs reuse existing agent
histories; they do not reset memory.

Results include final `message` and ordered `steps`. `PipelineError` includes the
one-based stage, name, cause and completed replies; approval/in-doubt errors are
preserved and later stages are not dispatched. Invalid handoff identifies the
completed source stage, which is also in `completed`. Original result records may
contain private metadata/thinking: do not expose them as public logs or forward
the whole record to another model.

`pipeline.stream(input).await?` returns a lazy stream of serializable
`PipelineEvent` values. Each stage emits `StageStarted`, its original `AgentEvent`
values wrapped with a separate one-based `pipeline_step` and agent name, then
`StageCompleted`. A fully consumed run ends with exactly one pipeline `Finished`
or `Error`. The next agent starts only after the preceding agent emits `Finished`
and its visible-text handoff validates. Confirmation, agent error, interruption or
invalid handoff emits terminal `Error` and never dispatches a later stage.

The pipeline interrupt handle cancels the active reply future and stops dispatch;
it does not broadcast to unrelated agent operations. Dropping the run also stops
dispatch. Neither rolls back side effects, memory changes or committed state;
active effects may need reconciliation. Agent-level persistence guarantees apply.
Awaiting `stream` reserves the shared run lock without invoking an agent; polling
starts work, and dropping the stream releases the lock without a synthetic terminal
event. Consume through the terminal event when durable agent finalization matters.
The pipeline is not an Agent implementation and has no pipeline-level transaction,
durable checkpoint, auto-resume or retries. Every invocation starts at stage one,
**not a resume**. Do not blindly rerun after failure; use retained agent handles for
approval/reconciliation and explicitly arrange subsequent work.

Offline deterministic examples: `cargo run --example sequential_pipeline` and
`cargo run --example sequential_pipeline_stream`.

For explicit durable stage-boundary recovery, use
`run_checkpointed(&store, key, input)` and later `resume_checkpointed(&store, key)`.
`agentscope-state-sqlite::SQLitePipelineStore` keeps revisioned checkpoints in a
separate table (or use `InMemoryPipelineStore` for non-durable tests). The pipeline
commits `InFlight` **before** invoking each agent and commits `Ready` only after
its reply and next handoff are complete. After a crash, only `Ready` can resume;
`InFlight` is intentionally rejected because its agent may already have performed
effects. A finished run also cannot be resumed. A new run needs a new key. Each
agent still needs its own durable state store/key where applicable; the pipeline
checkpoint does not snapshot agent memory, resume tool approvals, or make agent
and pipeline writes atomic.

The same contract is available for event streams with
`stream_checkpointed(&store, key, input)` and
`resume_checkpointed_stream(&store, key)`. Awaiting creation commits the initial
`Ready` record but does not invoke an agent. Polling commits `InFlight` before
emitting `StageStarted`; a completed boundary is committed before
`StageCompleted`. Dropping before the first poll leaves `Ready`, while dropping,
interrupting, confirmation, or failure after a stage starts leaves `InFlight` for
explicit reconciliation. An agent `Finished` event can precede the boundary
write; if that write fails, the stream ends with pipeline `Error` and never emits
`StageCompleted` or pipeline `Finished`.

After independently verifying an `InFlight` stage's actual final reply and
reconciling its agent/tool state, call
`pipeline.reconcile_checkpointed(&store, key, record.revision, verified_reply).await?`.
The reply must be an Assistant message named for the active agent; that identity
check is **not proof** of the external outcome. The method only commits the
verified reply using compare-and-swap. It never calls an agent or dispatches the
next stage. Call `resume_checkpointed` separately when the resulting checkpoint
is `Ready`; for a final-stage reconciliation, read
`record.checkpoint.finished_output()`. A stale revision, invalid handoff, or
repeated reconciliation leaves the checkpoint unchanged.

### Bounded parallel multi-agent pipeline

`ParallelPipeline` sends an identical clone of the input to each independent agent
and limits concurrent replies:

```rust
let pipeline = agentscope::ParallelPipeline::new(vec![
    std::sync::Arc::new(security_analyst),
    std::sync::Arc::new(reliability_analyst),
], 2)?;
let output = pipeline.run(agentscope::Msg::user("Analyze this service design")).await?;
```

The list must be nonempty with unique nonblank names, and the concurrency limit
must be positive. `ParallelOutput::branches` preserves configuration order, with
one-based branch numbers, agent names and `Completed(Msg)` outcomes. One agent's
failure does not stop other active or queued branches. The run then returns
`ParallelError` with `AgentFailures` and every branch's ordered outcome; each
`Failed` retains the original `AgentError`, including confirmation or uncertain
tool-execution state.

The interrupt handle stops dispatch and drops active reply futures. The error
preserves observed completed/failed results, marks invoked unfinished branches
`Interrupted`, and marks undispatched branches `NotStarted`. Dropping the run also
cancels its active futures, but returns no result. Neither action rolls back
side effects or memory changes. Runs on the pipeline and its clones share a
`Busy` guard; do not concurrently use the same agents elsewhere. Supply separate
Memory instances and distinct durable StateKeys; the pipeline does not merge or
reset their histories.

There is no aggregate final message. To summarize, explicitly construct a new
User message from the original question and selected visible branch text, then
call a separate summary agent. Original replies can contain private thinking,
metadata or usage and should not be forwarded wholesale or logged publicly.
Run the offline three-analyst and explicit-summary example with
`cargo run --example parallel_pipeline`.

`pipeline.stream(input).await?` reserves the same run lock as `run`, including
across clones, and returns a lazy `ParallelEvent` stream without calling an agent.
Polling emits `BranchStarted`, the branch's original `AgentEvent` values wrapped
with its one-based branch number and name, then `BranchFinished` containing its
`Completed` or `Failed` outcome. Agent-local step numbers remain unchanged.
Intermediate events follow readiness order and can interleave; only each
branch's event order is guaranteed. The sole terminal event is `Finished` or
`Error`, with final branch results in configuration order.

The same concurrency bound applies to active agent streams. Agent errors or
tool-confirmation pauses preserve their original events and produce `Failed`
outcomes; other active and queued branches continue before the aggregate
`AgentFailures` error. `BranchStarted` announces selection before the agent is
invoked, so an interruption immediately afterward can still leave that branch
`NotStarted`. Otherwise interruption stops dispatch, drops live streams, and
retains observed terminal replies/errors with the same branch outcome semantics
as `run`.

The stream has no background tasks: unpolled work does not start, and dropping it
releases the run lock without emitting a terminal event. Poll through the terminal
event when agent state finalization matters; side effects already performed are
not rolled back. Offline streaming
demo: `cargo run --example parallel_pipeline_stream`.

For explicit **non-streaming** recovery, use `run_checkpointed(&store, key, input)`
and `resume_checkpointed(&store, key)`. `agentscope-state-sqlite::SQLiteParallelStore`
persists versioned, revisioned branch checkpoints in a separate table;
`InMemoryParallelStore` is process-local. Each branch starts `Ready`, commits
`InFlight` before dispatch, and commits `Completed(Msg)` or `Failed(AgentError)`
before its result is acknowledged. Normal agent failures still allow siblings
to complete. Resume invokes only `Ready` branches with the exact original input,
preserving completed replies and failures without replaying either. It rejects
any `InFlight` branch, already terminal checkpoints, or incompatible version or
agent configuration. Use a fresh key for a new run; read `finished_result()` to
retrieve an all-terminal checkpoint's committed success or aggregate failure.

After stopping the original worker and independently verifying a branch's actual
final reply, reconcile its agent/tool state, then call
`pipeline.reconcile_checkpointed(&store, key, record.revision, branch, verified_reply).await?`.
The one-based branch must be `InFlight` or `Failed`; the supplied message must be
an Assistant reply named for that branch's agent. This identity check is not
proof of the outcome. Revision comparison prevents stale writes; `Ready` and
`Completed` cannot be overwritten. Reconciliation only commits the verified
reply and never invokes an agent. Explicitly resume afterward if any branches
remain `Ready`. There is no automatic retry or tool approval.

Interruption, cancellation or storage errors stop dispatch and drop active
futures. Errors report the last confirmed checkpoint; a committed `InFlight`
marker is conservatively reported as `Interrupted` even if invocation had not
begun. Re-read the store after an ambiguous write result before deciding recovery.
Pipeline and agent writes are not atomic together, and the checkpoint does not
snapshot agent memory: configure each agent's own durable state and distinct key
when needed. Checkpoints contain original inputs, replies and errors, potentially
including private data. Offline committed-boundary resume demo:
`cargo run --example parallel_pipeline_checkpoint`.

The same recovery contract is available for streams through
`stream_checkpointed(&store, key, input)` and
`resume_checkpointed_stream(&store, key)`. Awaiting `stream_checkpointed` reserves
the shared run lock and commits an initial all-`Ready` record without invoking
an agent.
Polling commits a branch's `InFlight` marker before emitting `BranchStarted`.
Original agent `Finished` or `Error` events only report an observed outcome;
`BranchFinished` confirms that its `Completed` or `Failed` checkpoint write
succeeded. A failed write emits terminal pipeline `Error` instead of acknowledging
that branch. Final outcomes remain in configuration order, while active streams
stay bounded and their events interleave. Checkpoint writes are serialized;
there are no background tasks or unbounded event queues.

Dropping a new stream before the first poll leaves the initial `Ready` record.
Dropping, interrupting or a store failure after a branch is marked leaves unfinished work
`InFlight`, including a selected branch whose agent was not yet invoked. Already
committed outcomes remain intact. Resume only dispatches `Ready` branches and
rejects any `InFlight` or all-terminal checkpoint; use the same explicit
`reconcile_checkpointed` method before recovery when external verification is
needed. Poll through the terminal event for agent state finalization. The offline
streaming interruption/resume demo is
`cargo run --example parallel_pipeline_checkpoint_stream`.

### Explicit agent routing

`RoutedPipeline` dispatches a caller-selected route to exactly one agent:

```rust
let pipeline = agentscope::RoutedPipeline::new(vec![
    ("code".into(), std::sync::Arc::new(coder)),
    ("writing".into(), std::sync::Arc::new(writer)),
])?;
let output = pipeline.run("code", agentscope::Msg::user("Review this Rust code")).await?;
```

The route list must be nonempty with unique nonblank keys. Lookup is exact and
case/whitespace sensitive. Agent names do not have to be unique, and several
route keys may alias one agent. The result includes `route`, the agent name
captured at construction, and its original `message`. The input and reply are
passed through unchanged, including thinking, data blocks and private metadata;
select visible content before displaying or sharing the result.

Unknown routes always return `UnknownRoute` with no agent name and invoke no
agent: there is no fallback or broadcast. All routes and pipeline clones share
one run lock; overlapping known-route runs return `Busy`. The interrupt handle
or dropping the future stops the selected reply, without rolling back effects
or agent state. The pipeline does not merge or reset memory. Use independent
Memory instances and distinct durable StateKeys for independent agents, and
do not use the same agents concurrently elsewhere.

Agent failures retain their original `AgentError`, including confirmation and
uncertain tool execution. Keep the original agent handle to approve or reconcile
its checkpoint through the agent API. The router does not automatically continue
the paused reply or retry it. Offline non-streaming demo:
`cargo run --example routed_pipeline`.

`pipeline.stream(route, input).await?` validates the exact route and reserves the
same lock as `run`, including across clones, without invoking an agent. Its first
poll emits `RoutedEvent::RouteStarted`; only a later poll invokes the selected
agent's stream. If interrupted after preparation but before the first poll, it
emits routed `Error` without `RouteStarted`. The start event records selection,
not a guarantee that the agent has been or will be invoked. Unknown routes
return `UnknownRoute` before lock acquisition,
with no start event, fallback or agent call, even while another route is busy.

Original `AgentEvent` values are wrapped with the route and captured agent name.
An agent `Finished`, `Error` or `ToolConfirmationRequired` is forwarded unchanged,
then followed by exactly one routed `Finished` or `Error`; the router does not
consume events after the agent's terminal event. A startup error, stream-item
error or stream ending without a terminal event produces routed `Error`.
Already observed agent terminal results are preserved if interruption arrives
between yields. The final reply retains all content and metadata, so consumers
should select visible text rather than display every event or serialize the
complete output to public logs.

The shared run lock is released before the routed terminal event is emitted.
Dropping the stream releases it and cancels the selected operation without
synthesizing a terminal event, rolling back effects or retrying. Pipeline
interruption does not call the child's interrupt handle. Consume to the terminal
event when agent finalization matters. Model selection is available through the
separate `ModelRouter` below. Offline streaming demo:
`cargo run --example routed_pipeline_stream`.

### Non-streaming routed checkpoints

`run_checkpointed(&store, key, route, input)` starts a new run at an unused key.
Unknown routes are rejected before acquiring the run lock or accessing storage.
The checkpoint records the exact route, captured agent name and original input:
all are retained unchanged. It starts `Ready`, then commits `InFlight` before
invoking the selected agent. A reply or original agent error becomes
`Completed(message)` or `Failed(error)` and is saved before the result is returned.
Once observed, the terminal outcome is retained even if a late interrupt arrives
while saving it. Checkpoint operations share the lock with `run`, `stream` and clones.

`RoutedStore` uses revision-checked compare-and-swap writes. `InMemoryRoutedStore`
is process-local; the `agentscope-state-sqlite` plugin's `SQLiteRoutedStore` keeps
route records in separate tables for restart recovery. A route checkpoint is not
an agent snapshot: keep each child's own memory and durable `StateKey` independent.
Input, replies and errors may contain private data, so protect these records like
agent state.

`resume_checkpointed(&store, key)` executes only `Ready` progress, using its
stored route and unchanged input; it has no replacement-route argument. Validation
checks the positive revision, format, nonblank route/name and the current selected
route's captured agent name. Other routes may change. Names provide symbolic
compatibility, not proof of identical model, credentials, policy or agent state.
Read a committed terminal result with `record.checkpoint.finished_result()`;
`Completed` and `Failed` records cannot be resumed or automatically retried.

Interruption or dropping a run after its fence leaves `InFlight`, even if no
agent call actually occurred. Such progress cannot be resumed without explicit
reconciliation. Store writes are awaited rather than raced against interruption.
A failed or cancelled write can be ambiguous: reload the actual record before
reconciling; error diagnostics are not authorization to replay observed effects.

Stop or externally fence the original worker before independently verifying
external effects and resolving the selected agent's own state, then call
`reconcile_checkpointed(&store, key, inspected_revision, verified_reply)`.
Only `InFlight` or `Failed` can be replaced, using a complete Assistant message
named for the selected agent. Stale revisions, `Ready` and `Completed` are
rejected. This submission does not call an agent/tool, approve tools, retry work
or restore child state. Confirmation and uncertain-execution errors remain
`Failed`: resolve them through the original agent's APIs before submitting its
verified final reply. The offline demo uses a local gated mock with no real
external side effects: `cargo run --example routed_pipeline_checkpoint`.

### Checkpointed routed streaming

`stream_checkpointed(&store, key, route, input).await?` creates `Ready` and reserves
the shared run/stream/clone lock without calling an agent.
`resume_checkpointed_stream(&store, key).await?` loads and validates only `Ready`
progress, including checkpoints prepared by a non-streaming run. The first poll
commits `InFlight` before emitting `RouteStarted`; a later poll invokes only the
selected agent. The start event records selection and the durable dispatch fence,
not a guarantee that the agent has been or will be called. Interruption observed
before emitting `RouteStarted` produces routed `Error` instead.

Original agent events are forwarded unchanged, but the wrapped agent `Finished`,
`Error` or `ToolConfirmationRequired` is **not** a durable acknowledgement. At that
yield, the child stream has been dropped and the record is still `InFlight`.
Continue polling: the router commits `Completed`/`Failed` before emitting its own
`Finished`/agent-failure `Error`. Startup failures, error items and missing-terminal
EOF also commit `Failed`. An already observed terminal outcome survives a late
interrupt; store writes are awaited rather than raced against the interrupt
handle. A routed `Finished` or agent-failure `Error` acknowledges the terminal
write; an interruption or storage `Error` does not.

Dropping or interrupting before the fence leaves `Ready`; after the fence it
leaves `InFlight` unless a terminal write has committed. There are no background
tasks, synthetic drop events, rollback or automatic replay. `InFlight` and terminal
records reject resume; use the existing explicit reconciliation procedure when
needed. A failed or cancelled store write may already have committed, so inspect
the actual record. Agent state remains a separate transaction. The shared lock is
released before the routed terminal event. These APIs work with both
`InMemoryRoutedStore` and the unchanged `SQLiteRoutedStore` schema. Offline demo:
`cargo run --example routed_pipeline_checkpoint_stream`.

### Model-assisted route selection

`ModelRouter` adds a non-streaming classifier to an existing `RoutedPipeline`.
Its nonempty allowlist may contain a subset of registered routes, each with a
nonblank description. Unknown or duplicate entries are rejected at construction.
The selector model must advertise structured-output support. Selection requests
use a fixed 256-output-token budget; long route keys or truncated responses can
fail closed, without retry or fallback.

```rust
let router = agentscope::ModelRouter::from_shared(
    pipeline.clone(),
    selector_model,
    vec![
        ("code".into(), "Rust code, debugging and implementation".into()),
        ("writing".into(), "Drafting and editing prose".into()),
    ],
)?;
let output = router.run(agentscope::Msg::user("Review this Rust code")).await?;
```

`run(input)` selects and invokes exactly one agent under the pipeline's shared
run/stream/clone lock and interrupt token. The selected worker receives the
original `Msg`, and its reply is returned unchanged; independent agent memory is
not merged. Selection sees only the input's text blocks joined with `\n`, not its
role, name, IDs, metadata, thinking, data, tools or conversation history. Input
with no text or only whitespace is rejected before a model call. The selector
receives no tools, but plain text can still contain sensitive information: curate
it before calling an external model.

The response must be complete, normally finished structured output with exactly
`{"route":"exact-allowlisted-key"}` or `{"route":null}`. `null` produces `NoMatch`;
invalid shapes, extra keys and unlisted routes fail without calling a worker.
The router performs no plain-text JSON parsing, normalization, fallback or retry;
the configured model may implement its own transport retries.
The returned schema is not trusted: local allowlist validation is mandatory, and
route selection does not grant tool permission or bypass existing confirmation.
The model can still choose the wrong allowed route, including due to prompt
injection, so expose only appropriate targets in the catalog.
Local selection-validation errors do not expose raw selector output or private
thinking. Provider `ModelError` diagnostics are retained unchanged and may contain
sensitive details, so protect error logs.

`select(input)` calls only the classifier and returns `RouteSelection` with route,
captured agent name and optional selector usage. Hand that route to existing
explicit `run`, `stream` or checkpoint APIs if needed. Selection and a subsequent
call are separate operations, not an atomic locked workflow. For example:

```rust
let selected = router.select(input.clone()).await?;
let output = pipeline.run_checkpointed(&store, key, selected.route, input).await?;
```

This checkpoint retains the already selected route; recovery does not rerun the
classifier. `ModelRouter::run` returns the worker's `RoutedOutput` and does not add
selector tokens to worker usage. Automatic selection checkpoints remain TODO. Offline example:
`cargo run --example model_routed_pipeline`.

`ModelRouter::stream(input).await?` reserves the same shared lock without calling
the selector or an agent. The first event poll performs one non-streaming
classification. Successful selection emits `RouteStarted`; a later poll invokes
the selected target's stream with the original message. Selection failures emit
one unattributed routed `Error` with no start event or worker call. Preparation
returns only `Busy`; other failures arrive as events.

The stream reuses `RoutedEvent`: original target events and step numbers remain
unchanged. Selector output, thinking and usage are not added to worker events.
Selection and streaming retain the same lock and interrupt baseline. Already
observed interruption wins before classification, target startup and resumed
event polls; an observed target terminal survives a later interrupt. The shared
lock is released before the routed terminal event, even if the caller keeps the
stream without polling EOF. Dropping stops local polling without a synthetic
terminal, rollback or replay. Consume through the routed terminal for target
state finalization. This API creates no checkpoint. Offline streaming example:
`cargo run --example model_routed_pipeline_stream`.

### Group chat

Run `cargo run --example group_chat` for an [offline editorial discussion](examples/group_chat.rs).
The reviewer can request another draft or end the discussion by approving it.
The example implements `SpeakerSelectionPolicy` without changing agent code.

```rust
use agentscope::{GroupChatPipeline, Msg, RoundRobinSpeakerPolicy};

let chat = GroupChatPipeline::new(vec![writer, reviewer])?;
let result = chat.run(
    Msg::user("Draft a notice and check the date and time."),
    &RoundRobinSpeakerPolicy,
    4,
).await?;
for turn in result.transcript {
    println!("{}: {}", turn.speaker, turn.text);
}
```

- `RoundRobinSpeakerPolicy` cycles in registration order. The limit counts
  individual contributions: four turns with two participants means two each.
- `ModelSpeakerPolicy::new(model)` asks a structured-output model for one exact
  name, e.g. `{"speaker":"reviewer"}`. After the first contribution it can
  return `{"speaker":null}` to finish. Selection is non-streaming.
- Implement `SpeakerSelectionPolicy::select` to inspect the topic, participant
  names, transcript, next turn and limit. Return `SpeakerDecision::Speak(name)`
  or `Finish`. The pipeline rejects unknown names and an empty discussion.
  It never calls the selector again at the limit.

Each selected agent receives the visible topic and all prior public turns in
a fresh user message. Only assistant text and complete structured output are
shared, not thinking, metadata, tool results or media. Keep agent memories
separate. Limit turns to control context growth. The last reply is not a
summary; use the transcript for earlier drafts.

Use `chat.stream(topic, &policy, limit).await?` for `GroupChatEvent` values.
`SpeakerSelected` precedes dispatch. Show `TurnFinished` for public contributions;
raw `Agent` events may contain private content. Poll through top-level
`Finished` or `Error`. Plain `run` and `stream` do not save progress or retry.

#### Group chat checkpoint recovery

The [offline restart example](plugins/agentscope-state-sqlite/examples/group_chat_restart.rs)
closes SQLite after the writer's turn and resumes with the reviewer.
Start with `run_checkpointed(&store, key, topic, &policy, limit)` or
`stream_checkpointed` under a fresh key. Use `InMemoryGroupChatStore` for
process-local progress or `SQLiteGroupChatStore` for restarts.

After a stop or storage error, inspect `store.load(&key).await?` via `GroupChatStore`.
Rebuild the same ordered group and policy. Both `resume_checkpointed` and
`resume_checkpointed_stream` take `(&store, key, &policy)`, regardless of how the run started.

| Saved status | Next action |
| --- | --- |
| `Selecting` | Resume to select the next speaker using all committed turns. |
| `Ready` | Resume the saved choice without asking the policy again. The stream repeats `SpeakerSelected`. |
| `InFlight` | Stop the old runner and verify effects. Call `reconcile_checkpointed(&store, key, &policy, record.revision, reply)` with the speaker's verified reply. Resume separately if unfinished. |
| `Finished` | Read `record.checkpoint.finished_output()` without running any agent. |

`TurnFinished` follows the durable write; a nested agent's `Finished` does not
confirm it. Revisions prevent stale writes, not external side effects.
Protect the topic and public transcript. Restore private agent sessions separately.
Custom policies must implement `checkpoint_id()` with a stable, non-secret ID and
tolerate repeated selection before a choice is saved. The built-in model policy
uses the model name; policy internals and model settings are not restored.

### Agent handoff

In the [offline example](examples/agent_handoff.rs), triage sends an invoice
question to billing, which passes it to records. Records answers directly.
There is no return to the sender or leader synthesis. Run `cargo run --example agent_handoff`.

```rust
use agentscope::{HandoffMember, HandoffPipeline, Msg};
use std::sync::Arc;

let team = HandoffPipeline::new(vec![
    HandoffMember::react(triage, ["billing", "records"]),
    HandoffMember::react(billing, ["records"]),
    HandoffMember::terminal(Arc::new(records)),
], 2)?;
let output = team.run("triage", Msg::user("Is invoice 42 paid?")).await?;
println!("{}", output.message.text_content("").unwrap_or_default());
```

`HandoffMember::react` installs a structured-output schema and instructions on
a delegating ReAct agent. Use a compatible model. For a custom `Agent`, use
`HandoffMember::new(agent, targets)`. Return one completed structured block:
`{"target":"billing","message":"Check invoice 42."}` to transfer, or
`{"target":null,"message":"Paid."}` to answer. Plain text from custom or
terminal agents is an answer, never a command, even if it looks like JSON.

The entry receives the original input. Each peer gets only the explicit message
as new user text named for its sender. Keep agent memory and session keys
separate. The pipeline checks each sender's target list, but does not redact
the text or grant tool permissions. The limit counts transfers, not the entry.
Revisits are allowed; an unauthorized or over-budget transfer stops before dispatch.

Use `team.stream("triage", input).await?` for `HandoffEvent` values. A
`Transferred` event precedes dispatch. Poll through top-level `Finished` or
`Error`; nested agent events and raw `steps` can include private data.
Interrupting or dropping the stream does not undo side effects. Ordinary
`run` and `stream` do not create checkpoints. No mode retries automatically.

### Handoff checkpoint recovery

Run `cargo run -p agentscope-state-sqlite --example handoff_restart` to
[stop after a transfer and reopen the database](plugins/agentscope-state-sqlite/examples/handoff_restart.rs).
Use `InMemoryHandoffStore` within one process or the [SQLite plugin](plugins/agentscope-state-sqlite/README.md)
for restart recovery.

| Operation | Non-streaming | Streaming |
| --- | --- | --- |
| Start with an unused key | `run_checkpointed(&store, key, entry, input)` | `stream_checkpointed(&store, key, entry, input)` |
| Continue saved work | `resume_checkpointed(&store, key)` | `resume_checkpointed_stream(&store, key)` |

Keep agent names, each ordered target list and the handoff limit unchanged.
The pipeline validates the saved chain and message before continuing. Each
assistant reply must be named for its author. Modes can switch on resume.

- `Ready`: the saved recipient and input can run. A new checkpointed stream
  starts here. `Transferred` confirms this boundary before the next dispatch.
- `InFlight`: committed before `Started`, even if the agent has not yet run.
  A nested agent's `Finished` does not confirm a pipeline write. Never replay
  uncertain work. Verify the agent's state and external effects first, then
  call `team.reconcile_checkpointed(&store, key, revision, reply).await?`.
  This records a verified transfer or final reply without calling an agent.
- `Finished`: read `record.checkpoint.finished_output()` without resuming.
  Only top-level `Finished` confirms a committed answer.

Protect raw replies and inputs in storage. Reload after uncertain writes.
Use one active runner per key. Revisions guard dispatch but do not roll back
effects, approve tools or restore each agent's own memory.

### Leader-Worker delegation

`LeaderWorkerPipeline::run` uses one leader model twice: to assign distinct tasks to a
subset of workers, then to synthesize a final answer. Unlike `ParallelPipeline`,
workers do not all receive the same input. Run the [offline editor/reviewer
example](examples/leader_worker.rs) with `cargo run --example leader_worker`.

```rust
let team = LeaderWorkerPipeline::new(
    leader_model,
    vec![(editor, "Draft notices".into()), (reviewer, "Check missing details".into())],
    2, // maximum concurrent workers
)?;
let output = team.run(Msg::user("Draft and check a June 12 notice.")).await?;
println!("{}", output.message.text_content("").unwrap_or_default());
```

The leader must support structured output. Pass workers as `Arc<dyn Agent>` with
unique names and nonblank descriptions. Only visible input text goes to the
leader. A complete plan must assign at least one task and use each selected
name exactly once. Unknown names, blank tasks, extra fields or plain text JSON
fail before any worker starts. Each worker receives only its task as a user
message. Assignments may include user data; use trusted workers, independent
sessions and their own tool permissions.

On success, `output.plan` and `output.branches` follow plan order. Only visible
text and completed JSON answers go back to the leader with the tasks and original
input. The final message reports synthesis usage only. A worker failure does not
cancel siblings, but skips synthesis. Errors preserve observed outcomes, including
approval checkpoints. Raw branches may contain private data; do not log them publicly.
Clones share a busy guard and interrupt handle. Cancellation cannot undo effects.
Plain `run` and `stream` run one round without creating a checkpoint.

### Streaming Leader-Worker delegation

Run the [offline streaming example](examples/leader_worker_stream.rs) with
`cargo run --example leader_worker_stream`. Use `team.stream(input).await?` and
poll with `StreamExt::next`. Preparation only reserves the same lock as `run`;
an overlapping operation returns `Busy`.

1. The first poll requests one non-streaming structured plan. `PlanReady`
   contains the entire validated plan; no worker starts before the next poll.
2. `WorkerStarted`, `WorkerEvent` and `WorkerFinished` can interleave across
   workers. Branches are numbered from 1 in plan order. Nested agent events
   can contain private reasoning and tool data; select what to display.
3. After all workers succeed, `SynthesisStarted` precedes visible leader
   `SynthesisDelta` fragments. The leader must also support streaming.
   Treat fragments as provisional: only the top-level `Finished` carries the
   validated final answer. A top-level `Error` preserves available outcomes.

The lock is released before the terminal event or on drop. Dropping stops
local polling; use `team.interrupt_handle().interrupt()` and keep reading to
receive interruption diagnostics. Neither action rolls back external effects.

### Leader-Worker checkpoint recovery

Run `cargo run --example leader_worker_checkpoint` for an [offline example](examples/leader_worker_checkpoint.rs)
that stops after one worker commits and resumes in non-streaming mode.
Use `InMemoryLeaderWorkerStore` for local experiments or the [SQLite plugin](plugins/agentscope-state-sqlite/README.md)
for recovery after a restart.

| Operation | Non-streaming | Streaming |
| --- | --- | --- |
| Start with an unused key | `run_checkpointed(&store, key, input)` | `stream_checkpointed(&store, key, input)` |
| Continue saved work | `resume_checkpointed(&store, key)` | `resume_checkpointed_stream(&store, key)` |

The validated plan is the first commit, before worker dispatch. Until then a
cancelled run may have no record. Resume reuses the plan and dispatches only
`Ready` workers. Keep the leader model name and worker catalog unchanged;
the concurrency limit and streaming mode can change. Use a single active
runner per key. Revision checks protect writes, not exactly-once model calls.

- `PlanReady`, `WorkerFinished` and top-level `Finished` acknowledge saved progress.
  Nested worker events and synthesis deltas do not. An unfinished synthesis
  restarts from the saved answers. For a finished run, load the record with
  `store.load(&key).await?` and read `record.checkpoint.finished_output()` instead of resuming.
- An `InFlight` marker blocks resume even if the worker may not have started.
  Failed workers are not retried. Inspect the worker's state and external effects
  first. Supply a verified assistant reply named for the worker via
  `team.reconcile_checkpointed(&store, key, revision, branch, reply).await?`
  for an in-flight, failed or unusable reply. Branch numbers start at 1 in
  plan order. Reload after each correction or uncertain write, then resume.
- The record includes private tasks and raw replies. Protect the store and
  configure each worker's durable session separately. Pipeline recovery does
  not restore agent memory, approve tools or roll back side effects.

### Multi-round Leader-Worker collaboration

Use `run_rounds` when new tasks depend on earlier answers. The built-in
`ModelDelegationPolicy` asks the leader to assign work, then review the visible
reports and either fill gaps or finish. An empty assignments array is valid
only after a successful round.

```rust
use agentscope::{ModelDelegationPolicy, Msg};

let result = team.run_rounds(
    Msg::user("Draft a notice, check for missing details, then revise as needed."),
    &ModelDelegationPolicy,
    3,
).await?;
println!("{:?}: {:?}", result.stop, result.message.text_content(""));
```

Implement `DelegationPolicy::decide` to control assignments from round one.
The [offline example](examples/leader_worker_rounds.rs) passes a draft to a reviewer
and asks the editor to revise only if needed. Run `cargo run --example leader_worker_rounds`.
The policy sees the visible request, worker catalog, round budget and ordered
reports. Include relevant context in each task: workers do not automatically
receive other workers' replies.

Each round validates its entire plan before dispatch. A worker can appear once
per round and return in later rounds. On `Finish` or reaching the positive round
limit, the leader synthesizes all reports once. At the limit the pipeline skips
the next decision. Errors stop the run without retry. Both success and error
retain raw branch results in `rounds`; protect these as private data.

### Multi-round streaming and recovery

Run `cargo run --example leader_worker_rounds_checkpoint` to [pause after the
first round and resume with a reviewer](examples/leader_worker_rounds_checkpoint.rs).
Use `InMemoryDelegationStore` locally or the [SQLite plugin's](plugins/agentscope-state-sqlite/README.md)
`SQLiteDelegationStore` across restarts. Single-round records are separate.

| Operation | Non-streaming | Streaming |
| --- | --- | --- |
| No storage | `run_rounds(input, policy, limit)` | `stream_rounds(input, policy, limit)` |
| New key | `run_rounds_checkpointed(&store, key, input, policy, limit)` | `stream_rounds_checkpointed(&store, key, input, policy, limit)` |
| Continue | `resume_rounds_checkpointed(&store, key, policy)` | `resume_rounds_checkpointed_stream(&store, key, policy)` |

Await the stream, then poll with `StreamExt::next`. Each validated `PlanReady`
is followed by interleaved `WorkerStarted`, `WorkerEvent`, `WorkerFinished`
events and a `RoundFinished` on success. Round and branch numbers start at 1.
`SynthesisStarted` includes the stop reason; `SynthesisDelta` is provisional.
Only top-level `Finished` or `Error` ends the run. Treat raw events as private.

- With storage, the first plan creates the record. Plan, worker outcome, round,
  stop and final answer events follow their writes. A resumed pending plan is
  announced again, but only `Ready` workers run. Interrupted synthesis restarts
  using saved reports and the committed stop decision. For finished runs read
  `record.checkpoint.finished_output()` instead of resuming.
- Keep the leader model name, catalog and policy ID unchanged. The saved limit
  applies; streaming mode and concurrency may change. Custom policies must
  implement `checkpoint_id()` with a stable version/configuration ID and be
  safe to call again from saved context. Policy internals and agent memory are
  not restored. Use one runner per key; revisions do not guarantee exactly-once calls.
- In-flight, failed or unusable replies block resume. Verify worker state and
  external effects, then call `team.reconcile_rounds_checkpointed(&store, key,
  policy, revision, branch, reply).await?` for the pending plan. Reload the
  revision after each correction or uncertain write.

## Roadmap / TODO

The roadmap is intentionally incremental. Interfaces will be stabilized only
after they have been exercised by working examples.

### Milestone 0 — Foundation

- [x] Create the repository and Cargo package
- [x] Adopt the Apache-2.0 license
- [x] Configure Rust 2024, rustfmt, and Clippy
- [x] Forbid unsafe Rust in the initial codebase
- [x] Add continuous integration for formatting, linting, and tests
- [ ] Add contribution and security guidelines

### Milestone 1 — Core Types

- [x] Define `Msg`, roles, metadata, and text content blocks
- [x] Add multimodal data blocks
- [x] Define thinking blocks with provider-specific extension fields
- [x] Define streaming-aware tool-call blocks and permission suggestions
- [x] Define streaming and multimodal tool-result blocks
- [x] Define structured-output blocks
- [x] Introduce a provider-neutral token usage type
- [x] Define shared chat response and finish reason types
- [x] Define model errors and streaming event types
- [x] Define object state snapshot and restore conventions
- [ ] Add JSON serialization and compatibility fixtures

### Milestone 2 — Model Layer

- [x] Define a provider-neutral asynchronous `ChatModel` trait
- [x] Implement an OpenAI-compatible chat model
- [x] Support SSE streaming responses
- [x] Map provider token usage
- [x] Support tool calling and structured output
- [x] Add request timeouts, exponential retries, and `Retry-After` handling
- [ ] Add explicit cancellation support
- [x] Add mock models for deterministic tests

### Milestone 3 — Tools

- [x] Define an object-safe asynchronous tool interface
- [x] Execute tool-call batches sequentially or concurrently
- [x] Add bounded process-local idempotent tool deduplication
- [x] Add durable idempotency records and external-outcome reconciliation
- [ ] Add idempotency record inspection and retention policies
- [ ] Add streaming tool execution
- [x] Implement a tool registry and JSON Schema input validation
- [ ] Generate JSON Schema from Rust types
- [ ] Support tool groups and dynamic tool selection
- [x] Add tool execution middleware
- [x] Expose an agent as a callable tool with `AgentTool`
- [ ] Add a procedural macro for ergonomic Rust tool definitions

### Milestone 4 — Memory and Agents

- [x] Model-input `ContextPolicy` and recent-user-turn selection without pruning durable history
- [x] Per-request input token budgets, output reservation and replaceable token counters
- [x] Explicit asynchronous history summaries, separate persistence, validation and rollback
- [x] Opt-in once-per-new-reply automatic compaction with streaming lifecycle events
- [x] Opt-in large raw-text tool-result offload, local file plugin and bounded reads
- [ ] Chunked summarization, multimodal offload and blob quotas/retention
- [x] Define an object-safe asynchronous `Memory` trait
- [x] Define an object-safe asynchronous `Agent` trait
- [x] Implement thread-safe in-memory conversation history
- [x] Implement transactional SQLite conversation history
- [x] Implement a minimal non-streaming `ReActAgent`
- [x] Define a serializable streaming agent event protocol
- [x] Implement streaming `ReActAgent` execution
- [x] Add read-only asynchronous lifecycle hooks
- [x] Add model request middleware and completed-response checks
- [x] Add direct external-message observation
- [x] Add instance-level cooperative interruption
- [x] Add versioned manual agent state snapshot and atomic restoration
- [x] Add a revisioned per-session `StateStore` and automatic restoration
- [x] Add persisted tool-confirmation checkpoints and resume decisions
- [x] Stream confirmation, retry, and external-result continuations
- [x] Persist approved-tool execution checkpoints and stable idempotency keys
- [x] Reconcile uncertain tool executions with externally supplied results
- [x] Explicitly retry uncertain executions using the original idempotency keys
- [ ] Add external tool execution and persisted permission rules
- [ ] Add per-session resumable interruption
- [x] Add the independent SQLite `StateStore` plugin
- [x] Provide an interactive single-agent CLI with durable session recovery
- [x] Minimal sequential pipeline with non-streaming and streaming writer/reviewer examples
- [x] Revisioned SQLite pipeline checkpoints and safe stage-boundary resume (non-streaming)
- [x] Explicit, revision-checked in-flight stage-result reconciliation
- [x] Checkpointed streaming and safe resume from committed stage boundaries
- [x] Bounded non-streaming parallel execution with ordered outcomes and explicit summary example
- [x] Bounded parallel streaming with branch-aware events and ordered terminal outcomes
- [x] Non-streaming parallel checkpoints, SQLite persistence, safe resume and branch reconciliation
- [x] Parallel checkpointed streaming with committed branch outcomes and safe resume
- [x] Explicit non-streaming routing with exact route lookup and unchanged messages
- [x] Routed streaming events with lazy single-agent dispatch and original terminal outcomes
- [x] Non-streaming routed checkpoints, SQLite persistence, safe resume and explicit reconciliation
- [x] Routed checkpointed streaming and safe resume
- [x] Basic non-streaming model-assisted route selection with strict local allowlists
- [x] Model-selected target streaming with shared cancellation and original events
- [ ] Checkpointed automatic selection/recovery
- [x] Agent-directed handoff with per-sender permissions, a transfer limit and streaming
- [x] Streaming group chat with round-robin, model-based and custom speaker selection
- [x] Group chat checkpoint recovery, verified in-flight replies and SQLite persistence
- [x] Handoff checkpoint recovery, verified replies and SQLite persistence
- [x] Leader-Worker planning, bounded delegation and synthesis
- [x] Leader-Worker streams with worker progress and incremental synthesis
- [x] Leader-Worker checkpointed recovery, SQLite persistence and explicit reconciliation
- [x] Multi-round Leader-Worker collaboration with pluggable delegation policies
- [x] Multi-round events, checkpoint recovery and SQLite persistence

### Storage Plugins

- [ ] Extract SQLite into an `agentscope-memory-sqlite` crate before API stabilization
- [ ] Add an `agentscope-memory-postgres` plugin
- [ ] Add an `agentscope-memory-redis` plugin
- [ ] Add message pagination, retention, and expiration policies
- [ ] Define storage migration and plugin compatibility policies

### Milestone 5 — Interoperability

- [x] Independent MCP client plugin: local stdio, tool discovery and invocation
- [ ] MCP HTTP/OAuth, dynamic refresh, resources/prompts and multimodal mapping
- [ ] Evaluate MCP server support
- [ ] Add A2A interoperability
- [ ] Add OpenTelemetry tracing
- [ ] Evaluate trace compatibility with AgentScope Studio
- [ ] Publish cross-language message compatibility tests

### Milestone 6 — Production Readiness

- [ ] Define a stable public API and compatibility policy
- [ ] Add integration, concurrency, cancellation, and failure-path tests
- [ ] Add benchmarks and memory profiling
- [ ] Audit dependencies and establish an MSRV policy
- [ ] Publish API documentation and runnable tutorials
- [ ] Prepare the first crates.io release

## Non-Goals for the First MVP

The first usable release will focus on a complete model–tool–agent loop. It
will not initially attempt to cover every AgentScope feature, model provider,
voice workflow, RAG integration, training system, or deployment platform.

## Development

The project currently targets Rust 1.85 or newer and the Rust 2024 edition.

```shell
cargo fmt --check
cargo clippy --workspace --all-targets --all-features -- -D warnings
cargo test --workspace --all-features
```

## Contributing

Design discussions, compatibility research, examples, and implementation
contributions are welcome. Because the public API is still being designed,
please open an issue before starting a large change.

## License

Licensed under the Apache License, Version 2.0. See [LICENSE](LICENSE).
