# SQLite state and pipeline stores

This optional workspace plugin provides `SQLiteStateStore` for agent snapshots,
`SQLitePipelineStore` for sequential progress, `SQLiteParallelStore` for parallel
branch progress, `SQLiteLeaderWorkerStore` for single-round delegation,
`SQLiteDelegationStore` for multi-round collaboration, `SQLiteHandoffStore`
for peer-to-peer handoffs, `SQLiteGroupChatStore` for group discussions, and
`SQLiteRoutedStore` for explicit routed progress. Each uses
independent tables and schema metadata, so they can share a database and even a
`StateKey` without overwriting each other. Separate agents still need distinct
state keys to preserve independent conversations.

`SQLiteGroupChatStore::open(path).await?` stores the public transcript, speaker
selection and dispatch status in one revisioned row in
`agentscope_group_chat_checkpoints`. Reopen with the same key, ordered members
and policy. Resume `Selecting` or `Ready`; reconcile `InFlight` only after
verifying the reply and any external effects. See
[group chat recovery](../../README.md#group-chat-checkpoint-recovery) and the
[offline restart example](examples/group_chat_restart.rs):

```bash
cargo run -p agentscope-state-sqlite --example group_chat_restart
```

`SQLiteHandoffStore::open(path).await?` stores each handoff chain in a single
revisioned row in `agentscope_handoff_checkpoints`. A transfer commits its
sender's reply and the recipient's input together. Resume only `Ready` work;
verify external effects before reconciling `InFlight` work. See
[handoff recovery](../../README.md#handoff-checkpoint-recovery) and the
[offline restart example](examples/handoff_restart.rs):

```bash
cargo run -p agentscope-state-sqlite --example handoff_restart
```

`SQLiteLeaderWorkerStore` keeps the plan, worker states and final answer in a
single revisioned row in `agentscope_leader_worker_checkpoints`. Reopen the
same database with the original key and catalog to resume without replanning.

```rust
use agentscope::{LeaderWorkerStore, StateKey};
use agentscope_state_sqlite::SQLiteLeaderWorkerStore;

let store = SQLiteLeaderWorkerStore::open("agentscope.db").await?;
let key = StateKey::new("alice", "notice-1")?;
let output = team.run_checkpointed(&store, key.clone(), input).await?;
// On restart, inspect the saved record before resuming unfinished work.
let record = store.load(&key).await?;
```

For multiple rounds, use `SQLiteDelegationStore::open(path).await?` with
`run_rounds_checkpointed` or `stream_rounds_checkpointed`. The separate
`agentscope_delegation_checkpoints` table stores the round budget, policy ID,
completed rounds, pending plan, worker states, stop decision and final answer
in one revisioned row. Reopen the database with the same policy, model name
and catalog. See [multi-round recovery](../../README.md#multi-round-streaming-and-recovery).

See [single-round recovery rules](../../README.md#leader-worker-checkpoint-recovery) /
[检查点恢复说明](../../README.zh-CN.md#leader-worker-检查点恢复).

```rust
use agentscope::{RoutedStore, StateKey};
use agentscope_state_sqlite::SQLiteRoutedStore;

let store = SQLiteRoutedStore::open("agentscope.db").await?;
let key = StateKey::new("alice", "route-run-1")?;
let output = pipeline.run_checkpointed(&store, key.clone(), "code", input).await?;
let committed = store.load(&key).await?;
```

The routed store persists the complete original input and status payload,
including full replies, thinking/data blocks, metadata, usage, and structured
agent failures. It uses `agentscope_routed_schema` (schema version 1) and
`agentscope_routed_checkpoints`, keyed by user and session. `save` uses an
immediate transaction for compare-and-swap: `None` creates only when absent;
`Some(revision)` updates only that revision. A successful write returns the exact
supplied checkpoint with its incremented positive revision. Independent
connections use a five-second busy timeout. Loading corrupt JSON or nonpositive
stored revisions fails. Unsupported schemas and revision overflow are rejected
without automatic migration or overwriting the existing record.

The storage layer does not validate workflow metadata. The core pipeline checks
checkpoint version, route/captured-name binding and safe recovery state. Names
are symbolic compatibility checks, not proof of identical models, credentials,
policies or agent state. Resume executes
only `Ready`; `InFlight` requires external verification and explicit reconciliation,
and terminal progress is read rather than replayed. The store does not approve
tools, retry an uncertain execution or snapshot the selected agent. Bind that
agent to its own durable state when needed; agent and routed writes are separate
transactions. Stop the original worker before recovery and re-read the store
after an ambiguous write error. Protect this database as private application data.
The same store and schema support `stream_checkpointed` and
`resume_checkpointed_stream`. Preparation creates or validates `Ready` without
calling an agent; polling commits `InFlight` before dispatch. A wrapped agent
terminal event is not a storage acknowledgement: consume the routed `Finished`
or agent-failure `Error` after `Completed`/`Failed` commits. Interruption or store
errors do not acknowledge a terminal write. Dropping after the dispatch fence,
before a terminal write commits, leaves uncertain `InFlight` progress, not
permission to replay it.

## 简体中文

本插件提供 Agent 快照、顺序 Pipeline、并行 Pipeline 和显式路由的四种 SQLite
存储。各自使用独立表和 schema 元数据，同一数据库、同一个 `StateKey` 也不会互相
覆盖；不同 Agent 的会话仍应选择不同状态 key。

`SQLiteRoutedStore` 使用 schema v1 的 `agentscope_routed_schema` 和
`agentscope_routed_checkpoints`，完整保存原始输入、回复、思考/数据块、元数据、
Token 用量与结构化 Agent 错误。即时事务内比较 revision：`None` 仅新建不存在的
记录，`Some(revision)` 仅更新匹配版本；成功后原样返回检查点和递增的正 revision。
独立连接使用五秒 busy timeout。读取损坏 JSON 或非正 revision 时返回错误。
未知 schema 和 revision 溢出会被拒绝，不自动迁移或覆盖已有记录。

存储层不判断流程元数据是否有效；核心 Pipeline 校验版本、route/捕获名称绑定与恢复
状态。名称仅提供符号兼容性，不证明模型、凭证、策略或 Agent 状态相同。
仅 `Ready` 可恢复执行，`InFlight` 需外部核对并显式提交结果；终态读取而不重跑。
插件不会批准工具、重试不确定执行或保存所选 Agent 的记忆。需要时，Agent 仍需单独
绑定持久化状态，Agent 与路由写入不构成原子事务。恢复前停止原工作进程，写入结果
不确定时重新读取记录。数据库可能含私有数据，应作为应用数据保护。
相同存储与 schema 也支持 `stream_checkpointed` 和 `resume_checkpointed_stream`。
准备阶段创建或校验 `Ready`，不调用 Agent；轮询时先提交 `InFlight` 再分发。
包装的 Agent 终态不是存储确认，需继续读取到 `Completed`/`Failed` 提交后的路由
`Finished` 或 Agent 失败的 `Error`；中断或存储错误不确认终态写入。
执行标记后、终态尚未提交时丢弃流会保留不确定的 `InFlight`，不授权自动重放。
