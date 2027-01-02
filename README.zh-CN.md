# AgentScope Rust

[![CI](https://github.com/logicwu0/agentscope-rust/actions/workflows/ci.yml/badge.svg)](https://github.com/logicwu0/agentscope-rust/actions/workflows/ci.yml)

[English](README.md) | [简体中文](README.zh-CN.md)

一个受 [AgentScope](https://github.com/agentscope-ai/agentscope) 启发、由社区驱动的
Rust 原生 Agent 框架。

> [!IMPORTANT]
> 项目尚处于早期设计阶段，目前与 AgentScope 维护团队没有隶属或官方合作关系，
> 也尚未达到生产可用状态。

## 项目愿景

AgentScope Rust 希望把 AgentScope 的核心理念带入 Rust 生态，但不会机械地翻译
Python API。

项目计划提供：

- Rust 原生的消息、模型、工具、记忆和 Agent 抽象
- 基于 Rust 异步生态的异步与流式执行
- 强类型、与模型供应商无关的数据结构
- 取消、超时、背压以及可预测的错误处理
- 通过 MCP、A2A、OpenTelemetry 等标准实现互操作
- 适用于服务端、CLI、边缘负载和嵌入式 Agent Runtime 的小型可靠二进制程序

我们会以兼容 AgentScope 的核心概念和协议为目标；是否追求完全一致的 API 与行为，
将根据每项功能的实际价值分别评估。

## 当前状态

**里程碑 4——最小 Agent 循环**

工程基础和持续集成已经就绪。公开 API 已实现角色、文本、思考、经过校验的多模态
数据块、支持流式参数的工具调用、多模态工具结果、流式结构化 JSON 输出块、
Token 用量统计、与供应商无关的对话模型响应、确定性的流式事件聚合、可作为 trait
对象使用的异步对话模型接口以及确定性 Mock。`OpenAIChatModel` 现已能够调用包括
DeepSeek 在内的 OpenAI 兼容 Chat Completions API，并支持 SSE 流式响应、工具调用、
结构化输出、Token 用量、超时和结构化供应商错误。SSE 解码器可处理任意 HTTP 分片
边界以及供应商返回的流内错误。工具层现已提供可作为 trait 对象使用的异步 `Tool`
接口、调用上下文、结构化工具错误、确定性 Mock，以及使用预编译本地 JSON Schema
校验的具名注册表。批量执行器默认顺序运行工具，也可显式并发执行；它会保持结果顺序，
并将单个调用的分发失败转换为结构化工具错误结果。首个非流式 `ReActAgent` 已将模型
生成、工具执行、观察结果和最终回答连接成带有步数上限的完整循环。可作为 trait 对象
使用的 `Memory` 接口和线程安全的 `InMemoryMemory` 可以在 Agent 的多次回复之间保留
完整对话。可选的 `sqlite` feature 提供 `SQLiteMemory`，为本地应用和单机服务实现具备
事务与会话隔离能力的持久化。可序列化的 `AgentEvent` 协议覆盖模型增量、工具执行、
步骤结束、最终回复和终止错误。`ReActAgent::stream` 现已在完整的模型—工具—模型循环中
实时发送这些事件。只读、可作为 trait 对象使用的异步 `AgentHook` 可以按照确定的注册
顺序观察回复、外部消息、模型和工具生命周期边界。`StatefulAgent::observe` 可以把外部消息写入
已配置的会话 Memory，而不会触发模型调用。可克隆的 `AgentInterruptHandle` 在模型调用、
流式分片和工具执行周围提供协作式检查点。被中断的工具调用会生成并持久化
`interrupted` 结果，保证后续会话状态在结构上仍然完整；但中断不会回滚工具已经产生的
外部副作用。版本化且可序列化为 JSON 的 `AgentState` 现可通过 `StatefulAgent` trait 对象接口
快照完整对话历史，并以原子方式恢复。运行期中断控制不会写入持久化状态。
可作为 trait 对象使用的 `StateStore` 现会按用户和会话定位记录，通过乐观 revision
校验保护写入，并提供线程安全的 `InMemoryStateStore`。绑定状态存储后，`ReActAgent`
会在回复、读取至终止事件的流以及外部消息观察前后自动加载和保存状态。
现在可以把指定工具配置为必须经过人工确认。Agent 会持久化 `PendingToolCalls`
检查点并发出结构化暂停结果；暂停期间拒绝无关消息，收到逐个工具的批准或拒绝决定后
继续执行。被拒绝的调用会转换为模型可见的 `denied` 工具结果。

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
    .generate(ChatRequest::new([Msg::user("你好")]))
    .await?;
```

无需将 Key 写入源码或提交的配置文件，即可运行完整示例：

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
DEEPSEEK_API_KEY='你的-key' cargo run --example deepseek
DEEPSEEK_API_KEY='你的-key' cargo run --example deepseek_stream
DEEPSEEK_API_KEY='你的-key' cargo run --example deepseek_react
DEEPSEEK_API_KEY='你的-key' cargo run --example deepseek_react_stream
```

```rust
let memory = Arc::new(SQLiteMemory::open("agentscope.db", "session-1").await?);
let agent = ReActAgent::new("Friday", model, tool_executor)?
    .with_max_steps(8)?
    .with_shared_memory(memory);

agent.observe(Msg::assistant("planner", "请使用精确计算。")).await?;
let reply = agent.reply(Msg::user("6 乘以 7 等于多少？")).await?;
```

在依赖配置中加入 `features = ["sqlite"]` 即可启用持久化后端。
请仅在目标 Agent 没有正在执行的回复时调用 `snapshot` 或 `restore`。
绑定状态存储的流必须读取到终止事件，才能执行最终保存。
获批工具执行前，Agent 现在会先持久化 `PendingToolExecution` 检查点，并通过
`ToolContext::idempotency_key()` 提供稳定幂等键。如果执行结果尚未保存进程就停止，
恢复后的 Agent 会返回 `AgentError::ToolExecutionInDoubt`，不会自动再次调用工具。
应用检查外部系统后，可通过 `resolve_tool_execution` 提交终态 `ToolResultBlock`，继续
原来的回复。

如果应用明确授权再次执行，可调用
`agent.retry_tool_execution(checkpoint.confirmation().reply_id()).await?`。
它会使用原来的幂等键重试所有原先获批的调用（包括可能已经成功的调用），被拒绝的
调用仍保持拒绝。重试再次中断时保留同一份不确定检查点。此方法也支持 `dyn Agent`，
不会自动触发重试。

这能避免静默重复执行，但框架本身仍无法保证外部副作用严格 exactly-once。具有副作用
的工具应正确处理幂等键，应用也必须先核对结果不确定的执行，再恢复会话。

注册工具前可用 `registry.register(IdempotentTool::new(my_tool))?` 开启进程内去重。
包装器的克隆共享缓存；同键、同 JSON 参数和全部上下文元数据的请求复用原结果（包括
错误），参数或上下文冲突则拒绝。并发重复请求等待同一次执行。未提供幂等键时正常
执行，空白或非字符串键会被拒绝。执行中取消或 panic 会留下不确定记录并阻止重跑，
需通过 Agent 的 `resolve_tool_execution` 提交外部核对结果来恢复会话。

默认容量为 1024 个键，可通过 `IdempotentTool::with_capacity` 配置。记录不会被淘汰，
容量满后拒绝新键。这些记录只保存在该包装器的内存中，重启后丢失；跨进程去重仍需
持久化插件或外部服务支持。离线示例：`cargo run --example idempotent_tool`。

### SQLite Agent 状态插件

`plugins/agentscope-state-sqlite` 提供独立的 `SQLiteStateStore`，无需启用核心库的
`sqlite` 会话记忆功能。通过
`agent.with_state_store(key, SQLiteStateStore::open(path).await?)` 绑定，并配置
`InMemoryMemory` 作为运行时记忆。完整快照（含人工确认、结果不确定的执行检查点）
可跨进程重启恢复。写入在 SQLite 即时事务中检查 revision。数据库 schema v1 使用
插件专属表；遇到未知版本会拒绝打开，不会自动迁移。

分别运行以下命令验证真实进程退出再恢复（使用新的数据库路径）。示例的 `resume`
命令代表调用方明确批准执行：

```shell
cargo run -p agentscope-state-sqlite --example restart -- pause /tmp/agentscope-demo.db
cargo run -p agentscope-state-sqlite --example restart -- resume /tmp/agentscope-demo.db
```

本插件保存 Agent 状态，不保存 `IdempotentTool` 的结果缓存。工具持久化去重使用下面的独立插件。

### SQLite 幂等记录插件

`agentscope-idempotency-sqlite` 实现核心 `IdempotencyStore` 接口。使用稳定的租户/工具版本
命名空间注册 `PersistentIdempotentTool`：

```rust
let store = SQLiteIdempotencyStore::open("agent.db").await?;
registry.register(PersistentIdempotentTool::new("tenant-a:notes:v1", my_tool, store)?)?;
```

工具执行前先原子保存执行权记录。命名空间、工具名、幂等键、JSON 参数及完整上下文
相同的请求，重启后也会复用已完成结果（包括成功和错误）。同键参数或上下文冲突会
被拒绝。与内存包装器不同，未完成调用的并发重复请求立即返回 `idempotency_in_doubt`，
不会等待或接管执行。取消、panic 和完成结果写入失败会留下不确定记录，Agent 也会
保留对应执行检查点。

先确保原工作进程已停止或无法再产生副作用，并核对外部执行结果，再以原
`IdempotencyRequest` 调用 `store.reconcile(request, verified_result).await?`。
随后调用 `agent.retry_tool_execution(reply_id)`，即可读取已核对结果并继续会话，无需
再次执行该工具。已完成结果不可覆盖。单独调用 `resolve_tool_execution` 只更新 Agent
状态，不会同步修改独立的幂等记录。

记录不会自动过期或触发重试。数据库保存完整输入、上下文元数据和输出，应作为应用
数据保护。外部副作用与 SQLite 不在同一事务内，执行中断仍需核对结果；记录保留策略
留作后续扩展。

用两个独立进程运行示例，`first` 使用新的数据库路径：

```shell
cargo run -p agentscope-idempotency-sqlite --example idempotency_restart -- first /tmp/agentscope-idempotency.db
cargo run -p agentscope-idempotency-sqlite --example idempotency_restart -- replay /tmp/agentscope-idempotency.db
```

第一个进程执行一次工具，第二个进程执行零次并返回相同结果。两个 SQLite 插件可共用
一个数据库文件。

### 交互式命令行聊天

workspace 示例 `agentscope-chat` 串联了流式聊天、`multiply` 工具人工确认、SQLite
会话状态与持久化幂等去重：

```shell
# 离线模式，不需要 API Key 或网络：
cargo run -p agentscope-chat -- --offline --session demo
# 本地环境已导出 DEEPSEEK_API_KEY 后：
cargo run -p agentscope-chat -- --user alice --session deepseek
```

输入 `multiply 6 7`，在待确认时 `/quit` 退出；用相同数据库、用户和会话重新启动后，
输入 `/approve` 继续执行。通过 `/history` 查看恢复的对话。离线模式只回显普通消息并
解析 `multiply A B`，用于确定性验证，不是真实语言模型。

命令包括 `/help`、`/status`、`/history`、`/approve`（批准全部待确认调用）、
`/deny [原因]`（拒绝全部）、`/retry`、`/resolve CALL_ID 已核对的结果文本`、`/quit`。
`/resolve` 接受已核对的成功文本结果并写入幂等存储，随后 `/retry` 复用结果继续会话。
处理不确定调用前，应先核对外部结果并停止原执行进程。

普通聊天和批准/恢复后的回答均使用流式输出，CLI 同时显示工具开始、结束事件。同一会话请只运行
一个进程。轮次之间 `/quit` 或输入结束会保留完成状态；生成中强制退出可能丢失尚未
提交的文本。默认数据库为 `agentscope-chat.db`（已加入 gitignore），可用 `--db PATH`
指定其他路径。API Key 仅从环境变量读取，不通过聊天输入或命令行参数传递，也不会
自动读取本地 `.env` 文件。离线测试与真实聊天建议使用不同会话。

可作为 trait 对象使用的 Agent 接口新增 `stream_resume_tool_calls`、
`stream_retry_tool_execution`、`stream_resolve_tool_execution`，均返回
`AgentEventStream`；原有非流式方法继续保留。参数会在返回流之前校验，工具只在轮询
流后执行。恢复时保留原步骤编号和最大步数预算。提交外部结果时会发出 `ToolFinished`，
不产生 `ToolStarted`。

恢复流会在工具执行前保存检查点，在继续调用模型前保存完整工具结果。工具开始事件
先于批量执行，结束事件在批量完成后按调用顺序发出。应读取至终止事件以完成最终保存，
保存失败会返回终止错误。执行工具时丢弃流会留下待核对/重试检查点；后续模型输出期间
丢弃流会保留工具结果，但不保存部分文本，可发送新消息继续已保存的对话。另一个进程
重试或核对同一会话前，必须先停止原执行进程。

### Agent 能力接口与迁移

基础 `Agent` 现在只要求 `name`、`reply`、`stream` 和
`interrupt_handle`，所有 Pipeline 只依赖这四个方法。

| 接口 | 可选能力 |
| --- | --- |
| `StatefulAgent: Agent` | `observe`、`snapshot`、`restore` |
| `ContextManagedAgent: Agent` | `compact_context`、`clear_context_summary` |
| `RecoverableAgent: Agent` | 工具确认、结果核对、显式重试及对应流式方法 |

`ReActAgent` 实现全部接口，直接方法调用保持不变。这是 trait 层面的破坏性变更：
原有自定义 `impl Agent` 中的可选方法需移到对应 trait 的独立实现。
调用方应保存所需能力，例如 `Arc<dyn StatefulAgent>`；`dyn Agent` 不再支持快照。
没有运行时自动发现或“未支持”的占位实现。快照仍使用 `AgentState`，
尚不是任意研究算法的通用状态格式。

自定义 Agent 可在操作开始时用 `interrupt_handle.token()` 取得取消令牌，
通过 `is_interrupted()` 或 `cancelled().await` 响应中断；等待期间需保留 handle。
旧中断不影响之后新建的令牌。最小实现和三类 Pipeline 接入测试见
`tests/agent_capabilities.rs`。

### 算法上下文扩展

独立的[经验检索插件](plugins/agentscope-experience/README.md)提供关键词/Top-K 基线。
运行 `cargo run -p agentscope-experience --example recall` 可离线查看实际注入的请求。
这不是论文复现，也不代表已经验证了 Agent 效果提升。

实现 `ContextAugmenter`，通过 `with_context_augmenter` 或
`with_shared_context_augmenter` 注册，可在每次实际模型调用前检索经验等参考文本。
离线示例：`cargo run --example context_augmentation`，不需要 API Key。

扩展只读访问已选择、摘要投影及卸载处理后的消息、Agent 名称和步骤编号；多个扩展
按注册顺序执行，并读取相同的未增强输入。非空结果作为标注的 user 角色参考数据，
插入系统提示/摘要之后、原始对话之前，不允许修改工具、权限或原始历史。
补充内容固定保留并计入 token 预算，过大则在模型调用前失败；模型调用前 Hook 可看到
最终请求。内容不写入会话或快照，但可能出现在模型请求和 Hook 日志中。
文本标注不是防提示注入的安全保障。

流式、非流式和恢复共用此路径；检索失败会终止当前模型步骤，等待中的检索可被中断。
提供者应只读、可安全取消，并自行绑定租户/会话权限。提供者不会序列化，恢复时需要
重新配置，且恢复会再次检索，结果可能变化。摘要生成及自动压缩预算探测不会调用扩展，
因此后续增强输入仍可能超预算，此时直接失败，不会自动再压缩。
本功能是算法接入点，不是规划算法、ReasoningBank 实现或 Python 服务集成。

### 模型中间件

实现 `ModelMiddleware`，用 `agent.with_model_middleware(policy)` 注册，或通过
`with_shared_model_middleware` 共享实例。运行 `cargo run --example middleware`
可离线查看修改后的请求。与只读 Hook 不同，中间件可以调整本步的生成参数、追加
可信系统指令。检索到的参考资料应交给 `ContextAugmenter`，不要作为系统指令传入。

1. 补充上下文后，按注册顺序调用 `before_model_call`，每层都能看到前面各层的修改。
   新指令固定在原系统提示之后，随后检查 Token 预算，模型调用前 Hook 看到的是最终请求。
2. 收到完整响应后，按注册的逆序调用 `after_model_call`，通过检查后才会执行模型调用后
   Hook、写入助手消息或执行工具。这一步只读，不用于清理资源，也不能撤回已发送的流式增量。

返回 `MiddlewareError` 会停止后续处理并产生 `AgentError::Middleware`（流式为终止事件
`AgentEvent::Error`），不会回滚已写入的用户输入或之前的步骤。等待中的中间件可被中断。
恢复后下一次模型调用会重新运行中间件；摘要生成和自动压缩探测不会运行它。
请求修改不写入会话或快照，恢复状态时需重新配置中间件。

### 工具中间件

在 `ToolExecutor` 或 `ReActAgent` 上通过 `with_tool_middleware(policy)` 或
`with_shared_tool_middleware(shared)` 注册 `ToolMiddleware`。运行离线示例
`cargo run --example tool_middleware`，可看到私有组查询被拒绝，公开组只返回人数。

- 查找到工具且通过 JSON Schema 校验后，按注册顺序执行 `before_tool_call`。
  可以只读检查调用、解析后的参数和工具上下文，不能改写审批参数或幂等键。
  返回 `MiddlewareError` 会阻止本次执行，模型收到带拒绝原因的 `Denied` 结果，
  详细信息在 `metadata["middleware"]` 中。同批其他工具照常执行。
- 执行成功后，逆序调用 `after_tool_call`，可在结果交给 Agent 的完成 Hook、会话
  和工具完成事件前修改输出。它不能撤销已发生的副作用，也不修改结果元数据、
  错误或幂等存储中的原始记录。
- 流式回复、获批执行和显式重试均经过检查。拒绝重试会保留原来的不确定执行检查点。
  用户拒绝的调用和外部核对结果不经过执行器。直接调用 `ToolRegistry::invoke`
  或工具本身也不会运行执行器的中间件。

恢复状态时需重新配置中间件。实现应支持取消，并考虑并发模式下多个调用同时执行。
拒绝信息会进入模型上下文，请勿包含敏感数据。

### Agent as Tool：把 Agent 注册为工具

任何实现 `Agent` 的实例都可以作为工具注册。主模型决定何时委派任务，收到子 Agent 的
结果后再组织最终回复。运行 `cargo run --example agent_as_tool` 可离线体验
[编辑与审稿示例](examples/agent_as_tool.rs)。

```rust
let mut registry = ToolRegistry::new();
registry.register(AgentTool::new("review_draft", "检查文稿是否清晰", reviewer)?)?;
let editor = ReActAgent::new("editor", model, ToolExecutor::new(registry))?;
```

- 只接受一个非空白字符串，例如 `{"task":"请检查这段文稿：……"}`。子 Agent 收到一条
  用户消息，不会自动继承父会话、工具元数据或幂等键。最终回复中的文本和完整 JSON
  按顺序用换行拼接，省略思考、内部工具结果和二进制块。空回复或未完成的回复会报错。
- 主 Agent 的工具中间件和审批仍然生效。流式调用产生常规工具事件，等待子 Agent 的
  一次完整回复，不转发其逐 Token 增量。子 Agent 需要审批时返回
  `agent_confirmation_required`，由应用单独处理；不确定执行保留原有不确定状态。
  适配器不会自动批准或重试。
- 共享实例可用 `AgentTool::from_shared` 接收 `Arc<dyn Agent>`。有记忆的子 Agent
  应按会话隔离，避免循环委派。同一适配器及其克隆一次只接受一个任务，忙时返回
  `agent_busy`。丢弃调用会停止轮询子任务，但不会撤销副作用。需要按幂等键去重时，
  请额外使用幂等工具包装器，适配器本身不去重。

### 模型输入上下文策略

`ReActAgent` 默认使用 `FullContext`，发送完整历史。可显式选择最近 N 个用户轮次：

```rust
use agentscope::RecentTurns;

let agent = agent.with_context_policy(RecentTurns::new(3)?);
```

一个轮次从 `Role::User` 消息开始，包含之后的模型和工具消息，直到下一条用户消息；
N 包含当前轮，必须大于零。系统消息以及 Agent 配置的系统提示词始终保留。历史不足
N 轮时不裁剪。遇到跨轮工具结果会向前扩展到对应调用所在轮，保留完整工具往返，
因此这不是严格的消息数或 Token 上限，也不会修复原本就不完整的历史。

策略只影响每次模型请求，不改变 `Memory`、快照或 `StateStore` 中的完整历史。
普通、流式、确认、重试及外部结果恢复路径共用同一套组装逻辑，模型调用前的 Hook
看到的是裁剪后的请求。策略是运行时配置，重建 Agent 时需要重新设置，不随状态保存。
可实现同步的 `ContextPolicy` trait 自定义选择逻辑；自定义策略必须保证消息顺序、
当前轮和工具调用/结果配对，不应执行 I/O。共享策略使用 `with_shared_context_policy`。

检索尚未实现；摘要和大工具文本卸载需单独显式配置，见下文。离线验证：
`cargo run --example context`，模型最后一次看到 2 条消息，而快照保留全部 6 条历史。

### 每次模型请求的 Token 预算

可在上下文策略裁剪**之后**额外启用窗口预算：

```rust
use agentscope::TokenBudget;

// 示例数值，请根据实际模型配置。
let agent = agent.with_token_budget(TokenBudget::new(8192, 1024)?);
```

以上配置预留 1024 个输出 Token，允许 7168 个输入 Token，输入计入系统消息、工具
定义及历史。输出预留必须大于零且小于窗口。未设置 `GenerateOptions::max_tokens`
时会使用预留值；显式设置更小的正数会保留，零或超过预留的值则报错。不要通过供应商
扩展选项覆盖该上限。即使显式输出上限更小，仍扣除完整预留空间。

默认 `HeuristicTokenCounter` 使用“输入序列化后的 UTF-8 字节数除以三向上取整，再加
16”的启发式估算，计入角色、名称、内容、工具、结构化输出 Schema 和供应商扩展选项，
明确标注为 `Estimated`。它不是模型分词器，也不是保证不超限的上界。应留出余量，或
通过 `with_counter` / `with_shared_counter` 接入模型专用 `TokenCounter`；计数结果
`TokenCount` 区分 `Estimated` 和 `Exact`，精确性由自定义实现负责，包括实际请求编码。
默认估算器不猜测图片、音频等消息或多模态工具结果的成本，会要求专用计数器。
计数失败时不发送模型请求。

超预算时按完整旧用户轮次裁剪并重新计数，保留系统消息及工具依赖。如果当前轮等必须
保留的内容仍放不下，返回 `AgentError::TokenBudget(TokenBudgetError::Exceeded { .. })`，
携带输入计数、精度、输入额度和输出预留；流式路径发送终止错误而不是成功事件。
自定义上下文策略仍须保证当前轮与工具调用/结果完整。

完整历史仍会保存，包括预算失败时刚提交的用户消息。若工具执行后才因结果过大而超限，
工具观察结果不会丢失；恢复路径也会保存结果并清除已完成的检查点。调整预算或策略后可
继续已保存的会话，不应盲目重跑已完成的工具。预算和计数器与上下文策略一样属于运行时
配置，重建 Agent 时需要重新设置。这不是累计费用/回复总 Token 限制，也不包含自动摘要。
离线示例：`cargo run --example token_budget`。

### 显式历史摘要压缩

用选定的 `ChatModel` 和独立 `TokenBudget` 创建 `ChatModelSummarizer`，通过
`with_summarizer` 配置；自定义异步 `ContextSummarizer` 可通过
`with_shared_summarizer` 共享。可以使用同一个模型，也可以单独配置摘要模型。
未显式开启自动压缩时，只有手动调用才会请求摘要：

```rust
let summary = agent.compact_context(3).await?; // 至少保留最近 3 个用户轮次原文
// 以后只清除摘要，不删除任何原始消息：
agent.clear_context_summary().await?;
```

两个方法都支持 `dyn Agent`。提交成功返回 `Some(ContextSummary)`；没有新增可压缩
前缀时返回 `None`，不调用模型。仅处理已完成、工具调用与终态结果完整配对的旧轮次。
同一个 Agent 或其克隆存在活动操作时返回 `Busy`；待确认或执行结果不确定的检查点须
先处理。不要直接并发修改共享 Memory，也不要从摘要器重新调用同一 Agent；独立进程
仍依赖存储 revision 检查来防止覆盖。

内置摘要器只发起一次非流式、无工具的模型请求，把原文作为数据放在一个用户消息中，
通过提示词要求保留目标、约束、事实、决策、工具结果和未完成事项，但不保证不漏信息。
系统消息始终保留原文，不交给摘要器压缩；思考块不发送给摘要模型。此适配器暂不支持
多模态原文。摘要输入超过独立预算会报错，不会静默裁掉待总结原文；空白、截断或请求
工具调用的输出会被拒绝。此适配器不添加分块摘要或额外重试层；模型本身的重试
配置仍可能生效。使用真实模型会产生额外 Token 费用，摘要也可能遗漏或歪曲事实。

`AgentState` 升级为 **v4**，独立保存摘要、覆盖前缀长度及原文 SHA-256 指纹，完整历史
不被改写。仍可读取没有摘要的 v1–v3 状态；SQLite 状态插件无需修改数据库 schema。
旧版本 Agent 无法读取 v4 状态。重建 Agent 后无需摘要器即可使用已保存摘要，但再次
压缩仍需重新配置摘要器。单独的 `Memory` / `SQLiteMemory` 只保存原文，摘要跨重启恢复
需要快照或 `StateStore`。

模型输入由配置的系统提示词、assistant 角色的参考摘要（不是系统指令）、历史系统
消息和未总结的后续原文组成。上下文策略继续处理后续原文，Token 预算会单独保护摘要，
不会为满足预算而静默丢掉它。普通、流式和恢复调用共用同一套组装逻辑；原文前缀被修改
时会拒绝使用过期摘要。指纹只用于一致性检查，不证明摘要事实正确，也不是存储真实性认证。

再次压缩时总结更长的原始前缀，而不是对旧摘要再总结。候选上下文必须在序列化字节数上
变小（不保证实际 Token 一定减少），并通过 Agent 已配置的 Token 预算才会提交。
模型或校验失败、中断及被存储拒绝的写入不会覆盖旧摘要。先保存状态，再更新运行时摘要；
如果存储写入确认不确定，应重新加载确认实际提交结果。清除摘要后可重新使用原文，但仍
受上下文策略和预算限制。

离线示例（确定性 Mock 模型）：`cargo run --example compaction`。

### 可选的新回复前自动压缩

配置 Memory、摘要器和 Agent 的 `TokenBudget` 后，用
`agent.with_auto_compaction(1)?` 显式开启，`without_auto_compaction()` 可关闭但不删除摘要。
默认关闭，属于运行时配置，不随状态保存；开启意味着允许额外摘要模型调用和费用。
参数 N 表示至少保留 N 个**已有**最近用户轮次，此外还会保护本次新输入；不会总结本次输入。
第一版采用这个保守边界，即使压缩更多近期原文可能让请求放得下，也不会自动这样做。

每次新 `reply` / `stream` 开始前，检查“已投影历史 + 当前输入”，位置在 `ContextPolicy`
之后、预算自动丢弃旧轮次之前。预算足够就不调用摘要器，仅输入超预算触发一次尝试。
缺少配置、不支持的内容或其他计数错误直接失败。候选摘要连同保留上下文和当前输入必须
在不进一步裁剪的情况下满足预算，否则报错，不重复摘要，也不静默退回裁剪历史。
没有可压缩前缀时也会报错，但不调用摘要模型。模型自身的重试配置仍可能生效。

流式接口发出 `ContextCompactionStarted`，提交后发出 `ContextCompactionCompleted`；
尝试失败则先发出 `ContextCompactionFailed`，再发终止 `Error`。这些是模型调用前事件，
不占 ReAct 步数。绑定存储时，只有摘要成功保存后才会发完成事件；尝试前的配置等错误
只发终止错误。非流式接口只返回结果或错误。预检失败或取消不会覆盖旧摘要，也不会追加
本次输入；在完成事件后丢弃流会保留已保存摘要，但继续轮询之前不会追加新输入。
后续主模型失败不会撤销已经提交的摘要；存储确认不确定时仍需重新加载确认实际提交结果。

每次新回复最多尝试一次。中途工具步骤，以及确认、重试、外部结果恢复路径继续使用原有
预算行为，不触发自动压缩。待处理检查点仍会拒绝无关新消息。开启自动压缩的新回复会与
同一 Agent 克隆上的操作串行化，不要从 Hook、模型或摘要器重新调用同一 Agent。
独立实例/进程之间仍依赖存储 revision 保护写入。

离线 SDK 示例：`cargo run --example auto_compaction`。CLI 显式开启方式（数值是示例，
不会自动探测模型窗口）：

```shell
cargo run -p agentscope-chat -- --auto-compact 1 --context-window 8192 --output-reserve 1024
```

CLI 会显示压缩事件。真实模式复用 DeepSeek 模型作摘要，摘要窗口设为配置窗口的两倍，
输出预留相同。没有 `--auto-compact` 时不会应用这套自动预算/摘要配置；使用 `--offline`
时采用明确标注的占位摘要器，只验证流程，**不保留语义事实**。估算计数和有损摘要的限制
仍然适用。本次无需升级状态格式。

### 大工具文本卸载与分段读取（可选）

核心提供 `OffloadStore` 接口，`agentscope-offload-file` 插件提供本地文件实现。
默认关闭；通过 `with_tool_result_offload` 启用并自动注册 `read_offloaded_text` 工具。
已有同名工具时拒绝启用。示例配置（应用需依赖本地文件插件）：

```rust
let store = std::sync::Arc::new(
    agentscope_offload_file::FileOffloadStore::new(".agentscope-offload/session-123")?
);
let agent = agent.with_tool_result_offload(
    agentscope::ToolResultOffload::new(store, 8192, 512, 2048)?
)?;
```

三个数分别为卸载阈值、预览上限和单次读回上限，单位均为 UTF-8 字节，不是 Token。
成功的 `ToolResultOutput::Text` 超阈值后，先完整写入存储，再在模型输入中替换为 JSON
引用（ID、原始长度、预览、读取工具名和上限）。JSON 转义后仍会限制引用长度不超过阈值。
模型用 `id`、`offset`、`max_bytes` 读取，按返回的 `next_offset` 继续，直到 `eof`。
偏移必须是 UTF-8 字符边界，读取上限至少为 4 字节；JSON 包装和转义额外占用上下文，
因此仍建议设置 `TokenBudget`，本功能不保证任意请求都能放进模型窗口。

投影位于摘要/历史选择之后、预算检查之前，普通、流式和恢复路径共用；读回页不递归卸载。
原始会话、工具事件、确认检查点和幂等结果不变，工具调用 ID、结果状态及时间戳也保留。
存储失败会停止当前模型请求，不把已成功执行的工具改成失败，也不自动重试工具。
摘要器仍总结原始历史，其独立预算限制不变。

文件插件使用内容哈希去重、临时文件与不可覆盖发布、文件及目录同步；分段读取不会载入
整个文件。文件 I/O 在阻塞线程池执行，中断可能留下已成功写入但尚未使用的文件。
按会话提供私有目录，重启时重新配置相同目录和开关；共享目录会让会话共享读取权限。
目录及祖先目录必须由可信应用控制，本插件不是文件系统沙箱；内容标识不是用户鉴权。
只接受合法内容 ID，不接受任意路径，拒绝符号链接文件。文件含原始敏感内容，不加密，
不要提交或公开目录。仓库已忽略 `/.agentscope-offload/`，自定义目录需自行忽略。

第一版不处理 Blocks/多模态、错误或未完成结果；不提供自动清理、存储配额或分块摘要。
也不减少原始会话存储/内存用量。SDK 离线验收：

```shell
cargo run -p agentscope-offload-file --example offload
```

### 本地 MCP 工具插件（可选）

独立的 `agentscope-mcp` 插件默认不启动程序。通过 `StdioConfig` 明确配置可信程序、
参数和必要环境变量，`McpClient::connect(config).await?` 完成握手，
`client.registry("local").await?` 生成可传给 `ToolExecutor` 的注册表。
工具名为 `local__原名`，沿用确认、流式恢复、幂等包装及大文本结果卸载。

第一版支持协议 `2025-11-25` / `2025-06-18` 的初始化、分页发现、工具调用和 ping，
保留文本/结构化 JSON，校验输入/输出 Schema；不支持的多模态结果显式报错。
同一连接串行调度，有请求时限和帧大小限制。默认不继承环境变量，不转发
`ToolContext` 元数据或幂等键，Server 注解不会自动授予权限。

超时、断连或取消后关闭连接，不自动重连或重试；副作用可能已发生，经过确认的
调用保留“不确定执行”检查点，幂等包装也不会将其缓存为已完成失败。
先核对外部结果再决定恢复，MCP 不保证相同幂等键重试安全。
`close()` 关闭 stdin、等待退出，必要时强制终止直属子进程，不管理整个进程树。
启动 Server 本身就会执行代码，必须信任并授权；本插件不是沙箱。

HTTP/OAuth、动态刷新、资源/提示词和多模态映射留在 TODO；不宣称完整协议兼容。
配置及边界见[插件说明](plugins/agentscope-mcp/README.md)。离线示例（macOS/Linux，
需 `/usr/bin/python3`，无需第三方 Python 包）：
`cargo run -p agentscope-mcp --example stdio`。

### 如何选择多 Agent 协作模式

先看由谁决定哪些 Agent 参与。表中链接均指向可离线运行的示例。

| 你想做什么 | 选择 | 得到什么 |
| --- | --- | --- |
| 固定由作者起草，再交给审稿人 | [SequentialPipeline](examples/sequential_pipeline.rs) | 最后一次回复和各阶段的输出 |
| 让多名审稿人独立回答同一个问题 | [ParallelPipeline](examples/parallel_pipeline.rs) | 按配置顺序排列的独立结果 |
| 由应用指定一个 Agent 处理请求 | [RoutedPipeline](examples/routed_pipeline.rs) | 所选 Agent 的原始回复 |
| 由模型从允许的名单中选择一名专家 | [ModelRouter](examples/model_routed_pipeline.rs) | 成功时返回所选路由和专家的回复 |
| 由当前 Agent 决定直接答复或转交给其他成员 | [HandoffPipeline](examples/agent_handoff.rs) | 最终可见答复及按顺序保存的成员回复 |
| 多名 Agent 围绕同一话题逐个发言 | [GroupChatPipeline](examples/group_chat.rs) | 共享讨论记录、最后一次可见答复和停止原因 |
| 让主 Agent 在推理过程中按需咨询专家 | [AgentTool](examples/agent_as_tool.rs) | 主 Agent 下一步可用的工具结果 |
| 让 Leader 拆分任务、分派给不同成员并汇总 | [LeaderWorkerPipeline](examples/leader_worker.rs) | 分工计划、成员结果和综合答复 |

想比较多个独立答案，运行 `cargo run --example parallel_pipeline`；想看 Leader
如何分派不同任务并写出一份最终答复，运行 `cargo run --example leader_worker`。

### 最小顺序多 Agent Pipeline

`SequentialPipeline` 按固定顺序调用 `Arc<dyn Agent>`，例如“起草 → 审核”：

```rust
let pipeline = agentscope::SequentialPipeline::new(vec![
    std::sync::Arc::new(writer),
    std::sync::Arc::new(reviewer),
])?;
let result = pipeline.run(agentscope::Msg::user("请起草并审核这份说明")).await?;
println!("{}", result.message.text_content("").unwrap_or_default());
```

传入列表必须非空，Agent 名称不可为空或重复。第一位收到原始输入；后续只收到上一位
输出的公开文本（多个文本块以换行连接），作为新的 `User` 消息，来源名为上一阶段名。
不转发原始任务、完整历史、思考块、元数据或 Token 用量，不提升为系统指令；文本本身
仍是不可信输入。仅含思考/空白的中间输出，以及带工具、多模态或结构化内容的混合输出
会停止交接，不静默丢弃这些内容。最终阶段直接保留 Agent 返回的原始消息。

每位 Agent 需配置独立 Memory；使用同一存储后端时，选择不同 `StateKey`。
Pipeline 不读写或合并它们的记忆，但无法检测调用方主动共享的底层 Memory。
同一 Pipeline 及其克隆不允许重叠运行（返回 `Busy`）；不要同时在其他地方运行这些实例。
不同次运行仍使用各自已有的 Agent 历史，不自动清空。

结果包含最终 `message` 和按顺序排列的 `steps`。`PipelineError` 包含一基阶段编号、
Agent 名称、失败原因及已完成输出；确认和“不确定执行”错误原样保留，后续阶段不启动。
中间交接失败时，编号指产生该输出的阶段，该阶段也在 `completed` 中。
这些原始输出可能含思考或私有元数据，不应直接作为公开日志或全部转发给下一个模型。

`pipeline.stream(input).await?` 返回惰性的、可序列化 `PipelineEvent` 事件流。每个阶段依次
发出 `StageStarted`、带独立一基 `pipeline_step` 和 Agent 名称包装的原始 `AgentEvent`，
以及 `StageCompleted`。完整消费时，整条流以唯一一个 Pipeline `Finished` 或 `Error`
结束。只有上一 Agent 发出 `Finished` 且公开文本交接校验通过，下一 Agent 才会启动；
遇到确认、Agent 错误、中断或无效交接时发出终止 `Error`，不会启动后续阶段。

`pipeline.interrupt_handle().interrupt()` 会停止当前 Pipeline 并丢弃活动 reply future，
不广播中断其他 Agent 任务；直接丢弃运行 future 也停止后续调度。已发生的工具副作用、
内存修改或存储提交不回滚；活动步骤可能需要外部核对，持久化仍取决于 Agent 本身。
等待 `stream` 会占用共享运行锁但不调用 Agent，轮询才开始工作；丢弃事件流会释放锁，
但不会补发终止事件。若依赖 Agent 持久化收尾，应消费到终止事件。Pipeline 不是 Agent
的替代实现，也没有 Pipeline 事务、持久化快照、确认后自动续接或自动重试。每次调用都
从第一步开始，**不是恢复**；失败后不要盲目重跑。可通过保留的 Agent 引用处理确认/核对，
然后由调用方显式安排后续工作。

确定性离线示例：`cargo run --example sequential_pipeline` 与
`cargo run --example sequential_pipeline_stream`。

需要显式的阶段边界持久化恢复时，使用 `run_checkpointed(&store, key, input)`，之后可调用
`resume_checkpointed(&store, key)`。`agentscope-state-sqlite::SQLitePipelineStore` 用独立
数据表保存带 revision 的检查点；`InMemoryPipelineStore` 只适合测试或非持久化场景。
每个阶段调用前先提交 `InFlight`，回复与下一阶段交接完成后才提交 `Ready`。重启后仅
`Ready` 可自动继续；`InFlight` 阶段可能已经产生副作用，必须先人工核对，不能自动重试。
已完成的运行也不能恢复；新运行需要新 key。各 Agent 如需持久化，仍须单独配置状态存储
与 key；Pipeline 检查点不会保存 Agent 记忆、自动续接工具确认，Agent 与 Pipeline 的写入
也不构成原子事务。

事件流使用同样的安全约束：通过 `stream_checkpointed(&store, key, input)` 创建，通过
`resume_checkpointed_stream(&store, key)` 从已提交边界恢复。等待创建会先提交初始
`Ready`，但不会调用 Agent；轮询时先提交 `InFlight` 再发 `StageStarted`，完成边界写入
成功后才发 `StageCompleted`。首次轮询前丢弃会保留 `Ready`；阶段开始后丢弃、中断、
等待确认或失败都会保留 `InFlight`，等待显式核对。Agent 的 `Finished` 事件可能早于边界
写入；若写入失败，事件流以 Pipeline `Error` 结束，不会发 `StageCompleted` 或 Pipeline
`Finished`。

在外部独立核实 `InFlight` 阶段的真实最终回复，并核对相应 Agent/工具状态后，可调用
`pipeline.reconcile_checkpointed(&store, key, record.revision, verified_reply).await?`。
回复必须是以当前 Agent 命名的 `Assistant` 消息；这个身份校验**不能证明**外部执行结果。
接口仅通过 revision 比较写入已核实的结果，不调用 Agent，也不会自动启动下一阶段。
若新检查点为 `Ready`，再显式调用 `resume_checkpointed`；若是最后阶段，可读取
`record.checkpoint.finished_output()`。旧 revision、无效交接或重复核对不会修改检查点。

### 有并发上限的多 Agent Pipeline

`ParallelPipeline` 把同一份输入完整克隆给各个独立 Agent，并限制同时执行的回复数：

```rust
let pipeline = agentscope::ParallelPipeline::new(vec![
    std::sync::Arc::new(security_analyst),
    std::sync::Arc::new(reliability_analyst),
], 2)?;
let output = pipeline.run(agentscope::Msg::user("请分析这份服务设计")).await?;
```

列表必须非空，Agent 名称不可为空或重复，并发上限必须大于零。
`ParallelOutput::branches` 按配置顺序返回一基分支编号、Agent 名称和 `Completed(Msg)`。
某个 Agent 失败后，其他活动分支和排队分支仍继续执行；最终返回含 `AgentFailures`
原因的 `ParallelError`，保留所有分支的有序结果。`Failed` 保存原始 `AgentError`，
包括工具待确认或执行结果不确定等状态。

中断句柄会停止调度并丢弃活动 reply future。错误保留已经观察到的成功和失败结果，
已调用但未完成的分支标记为 `Interrupted`，尚未调度的分支标记为 `NotStarted`。
直接丢弃运行 future 也会取消活动 future，但没有返回结果；已产生的副作用和记忆修改
不回滚。同一 Pipeline 及其克隆共享 `Busy` 运行保护，不要同时在其他地方使用这些
Agent。每个 Agent 应使用独立 Memory 与不同持久化 `StateKey`，Pipeline 不合并或
清空它们的历史。

结果不包含自动汇总的最终消息。需要汇总时，由调用方把原始问题与选取的分支公开文本
组成新的 `User` 消息，再显式调用独立的汇总 Agent。原始回复可能包含私有思考、元数据
或 Token 用量，不应整体转发或直接公开记录。
三个角度分析后显式汇总的离线示例：`cargo run --example parallel_pipeline`。

`pipeline.stream(input).await?` 与 `run` 及其克隆共享运行锁，返回惰性的 `ParallelEvent`
流，此时不调用 Agent。轮询后发出 `BranchStarted`，随后以一基分支编号和 Agent 名称
包装原始 `AgentEvent`，再发出包含 `Completed` 或 `Failed` 结果的 `BranchFinished`。
Agent 内部步骤编号保持原样。中间事件按就绪顺序交错，仅保证每个分支内部的事件顺序；
唯一终止事件为 `Finished` 或 `Error`，其中所有分支结果仍按配置顺序排列。

活动 Agent 流遵守相同并发上限。Agent 错误或工具待确认会保留原始事件，并生成
`Failed` 结果；其他活动分支与排队分支继续执行，全部结束后才返回聚合的
`AgentFailures` 错误。`BranchStarted` 在调用 Agent 前宣告已选中分支，因此在该事件后
立即中断时，分支仍可能标记为 `NotStarted`。其他中断行为与 `run` 相同：停止调度、
丢弃活动流，保留已观察到的终态回复或错误，并区分未完成和未启动的分支。

事件流不启动后台任务；不轮询就不启动工作，丢弃会释放运行锁，但不补发终止事件。
需要 Agent 完成状态保存时，应读取到终止事件；已产生的副作用不回滚。
离线流式示例：`cargo run --example parallel_pipeline_stream`。

需要显式的**非流式**持久化恢复时，使用 `run_checkpointed(&store, key, input)`，
之后调用 `resume_checkpointed(&store, key)`。
`agentscope-state-sqlite::SQLiteParallelStore` 用独立数据表保存带版本和 revision 的
分支检查点；`InMemoryParallelStore` 只保存在进程内。分支初始为 `Ready`，调度前先
提交 `InFlight`，确认结果前提交 `Completed(Msg)` 或 `Failed(AgentError)`。普通 Agent
失败仍允许其他分支完成。恢复仅用完全相同的原始输入启动 `Ready` 分支，保留已经
完成或失败的结果，不重跑这两类分支。存在 `InFlight`、检查点已全部终态、版本或
Agent 配置不兼容时拒绝恢复。新运行使用新 key；全部终态的已提交成功或聚合失败结果
可通过 `finished_result()` 读取。

先停止原工作进程，独立核实分支的真实最终回复，并核对相应 Agent/工具状态，再调用
`pipeline.reconcile_checkpointed(&store, key, record.revision, branch, verified_reply).await?`。
一基分支编号对应的状态必须为 `InFlight` 或 `Failed`；提交的消息必须是以该 Agent
命名的 `Assistant` 回复。身份校验不能证明执行结果。revision 比较防止旧版本覆盖，
`Ready` 和 `Completed` 不可覆盖。核对只保存已验证回复，不调用 Agent；若仍有
`Ready` 分支，再显式恢复。不会自动重试或批准工具。

中断、取消或存储错误会停止调度并丢弃活动 future。错误按最后确认的检查点报告；
已提交的 `InFlight` 标记会保守地报告为 `Interrupted`，即使调用尚未开始。写入结果
不确定时，应重新读取存储，再决定恢复方式。Pipeline 与 Agent 写入不构成原子事务，
检查点也不保存 Agent 记忆；需要持久化时，各 Agent 仍需独立状态存储和不同 key。
检查点包含原始输入、回复和错误，可能含私有数据。
已提交边界恢复的离线示例：`cargo run --example parallel_pipeline_checkpoint`。

事件流通过 `stream_checkpointed(&store, key, input)` 和
`resume_checkpointed_stream(&store, key)` 使用相同恢复约束。等待 `stream_checkpointed`
会占用共享运行锁，提交初始全部为 `Ready` 的检查点，但不调用 Agent。轮询先提交分支的
`InFlight`，再发出 `BranchStarted`。原始 Agent `Finished` 或 `Error` 仅表示观察到结果；
`BranchFinished` 才确认该分支的 `Completed` 或 `Failed` 检查点已经成功写入。
写入失败会发出 Pipeline 终止 `Error`，不会确认该分支完成。最终结果保持配置顺序，
活动流仍遵守并发上限、事件可以交错；检查点写入串行进行，不启动后台任务或无界事件队列。

新流首次轮询前丢弃保留初始 `Ready`。分支标记后丢弃、中断或存储失败会让未完成工作
保持 `InFlight`，包括已选中但尚未调用 Agent 的分支；已提交结果继续保留。恢复仅
启动 `Ready`，存在任一 `InFlight` 或检查点已全部终态时拒绝恢复。需要外部验证时，
先通过已有 `reconcile_checkpointed` 显式核对，再恢复。应读取到终止事件，以完成
Agent 状态保存。流式中断与恢复离线示例：
`cargo run --example parallel_pipeline_checkpoint_stream`。

### 显式选择 Agent 的路由

`RoutedPipeline` 根据调用方指定的 route，仅调用一个 Agent：

```rust
let pipeline = agentscope::RoutedPipeline::new(vec![
    ("code".into(), std::sync::Arc::new(coder)),
    ("writing".into(), std::sync::Arc::new(writer)),
])?;
let output = pipeline.run("code", agentscope::Msg::user("请审核这段 Rust 代码")).await?;
```

路由列表必须非空，key 不可为空白或重复。查找精确匹配，区分大小写和空白。
Agent 名称无需唯一，不同 route 可以指向同一 Agent。结果包含 `route`、构造时记录的
Agent 名称和原始 `message`。输入与回复均原样传递，保留思考、数据块和私有元数据；
展示或分享结果时，应主动选择公开内容。

未知路由始终返回不带 Agent 名称的 `UnknownRoute`，不会调用任何 Agent，也不会
回退或广播。所有 route 及 Pipeline 克隆共享一个运行锁，已知 route 重叠运行返回
`Busy`。中断句柄或丢弃运行 future 会停止所选 Agent 的回复，但不会回滚已产生的
副作用或 Agent 状态。Pipeline 不合并或清空记忆；独立 Agent 应使用独立 Memory
和不同持久化 `StateKey`，不要同时在其他地方使用相同 Agent。

失败保留原始 `AgentError`，包括工具待确认和执行结果不确定。调用方需保留原 Agent
引用，通过 Agent API 批准或核对其检查点；路由器不会自动续接暂停的回复或重试。
非流式离线示例：`cargo run --example routed_pipeline`。

`pipeline.stream(route, input).await?` 精确校验路由，占用与 `run` 及克隆共享的运行锁，
但不调用 Agent。首次轮询只发出 `RoutedEvent::RouteStarted`，后续轮询才调用所选
Agent 的流。准备后、首次轮询前若已中断，则直接发出路由 `Error`，不发 `RouteStarted`。
开始事件只表示已选择路由，不保证 Agent 已经或将会调用。未知路由在获取锁前返回
`UnknownRoute`，不发开始事件、不回退也不调用
Agent；即使其他 route 正忙，也仍返回未知路由错误。

原始 `AgentEvent` 以 route 和构造时记录的 Agent 名称包装。Agent 的 `Finished`、
`Error` 或 `ToolConfirmationRequired` 原样转发后，再发出唯一一个路由终态 `Finished`
或 `Error`，不读取 Agent 终态后的尾部事件。启动失败、流内错误或没有终态就结束的流
均产生路由 `Error`。已经观察到的 Agent 终态不会被两次事件之间到达的中断覆盖。
最终回复完整保留内容与元数据，消费者应选择公开文本展示，不应整体公开记录所有
事件或序列化完整输出。

路由终态事件发出前会释放共享运行锁。丢弃流也释放锁并取消所选任务，但不补发终态、
回滚副作用或重试；Pipeline 中断不会调用子 Agent 的中断句柄。需要 Agent 完成收尾时，
应读取到终止事件。模型选择由下方独立的 `ModelRouter` 提供。
流式离线示例：`cargo run --example routed_pipeline_stream`。

### 非流式路由检查点

`run_checkpointed(&store, key, route, input)` 在未使用的 key 下启动新运行。
未知 route 在获取运行锁及访问存储前拒绝。检查点原样记录精确 route、构造时捕获的
Agent 名称和输入，初始为 `Ready`；调用所选 Agent 前先提交 `InFlight`。
原始回复或 Agent 错误分别保存为 `Completed(message)` 或 `Failed(error)`，
保存成功才返回结果。终态已观察到后，即使保存期间到达中断，也不会改写该终态。
这些操作与 `run`、`stream` 及克隆共享运行锁。

`RoutedStore` 使用带 revision 的 CAS 写入。`InMemoryRoutedStore` 仅进程内有效；
`agentscope-state-sqlite` 插件的 `SQLiteRoutedStore` 使用独立表实现重启恢复。
路由检查点不是 Agent 状态快照，每个子 Agent 仍需独立 Memory 和持久化 `StateKey`。
输入、回复和错误可能包含私有数据，存储访问控制应与 Agent 状态一致。

`resume_checkpointed(&store, key)` 只执行 `Ready`，沿用已存 route 和原始输入，
不接受替换 route。恢复校验正 revision、格式版本、非空白 route/名称，以及当前所选
route 对应的捕获名称；其他 route 可以变化。名称只提供符号兼容性，不证明模型、
凭证、策略或 Agent 状态相同。已提交终态通过 `record.checkpoint.finished_result()`
读取；`Completed` 和 `Failed` 都不能恢复执行或自动重试。

提交执行标记后中断或丢弃运行，会保留 `InFlight`，即使 Agent 尚未真正调用。
此状态必须显式核对才能继续，不能自动重放。存储写入会等待确认，不与中断抢占。
失败或被取消的写入可能已经提交；核对前需重新读取实际记录，错误诊断不授权重试副作用。

先停止原工作进程或通过外部机制隔离其执行，再独立核实外部结果并处理所选 Agent 自身状态，然后调用
`reconcile_checkpointed(&store, key, inspected_revision, verified_reply)`。
只允许用名称匹配所选 Agent 的完整 Assistant 消息替换 `InFlight` 或 `Failed`；
陈旧 revision、`Ready` 和 `Completed` 都拒绝。此提交不会调用 Agent/工具、批准工具、
重试或恢复子 Agent 状态。工具待确认及执行不确定错误保留为 `Failed`，需要先通过
原 Agent API 处理，再提交核实后的最终回复。离线示例使用没有真实外部副作用的本地
gate 模型：`cargo run --example routed_pipeline_checkpoint`。

### 路由带检查点的流式执行

`stream_checkpointed(&store, key, route, input).await?` 创建 `Ready` 并占用所有
run/stream/克隆共享的运行锁，不调用 Agent。
`resume_checkpointed_stream(&store, key).await?` 仅加载并校验 `Ready`，也兼容
非流式运行准备的检查点。首次轮询先提交 `InFlight` 再发出 `RouteStarted`，
后续轮询才调用所选 Agent。开始事件表示已选择路由并提交执行标记，不保证 Agent
已经或将会调用；发出 `RouteStarted` 前观察到中断则直接发出路由 `Error`。

Agent 事件仍原样包装，但包装的 Agent `Finished`、`Error` 或
`ToolConfirmationRequired` **不是**持久化确认。该事件发出时子流已丢弃，记录仍为
`InFlight`。继续轮询，提交 `Completed`/`Failed` 后才发出路由自身的 `Finished` 或
Agent 失败的 `Error`。
启动失败、流内错误及无终态 EOF 也保存为 `Failed`。已观察到的终态不会被稍晚到达的
中断覆盖；存储写入等待确认，不与中断句柄抢占。路由 `Finished` 或 Agent 失败的 `Error`
确认终态写入；中断或存储错误的 `Error` 不提供此确认。

标记前丢弃或中断保留 `Ready`，标记后保留 `InFlight`，除非终态写入已经提交。
没有后台任务、丢弃时补发事件、回滚或自动重放。`InFlight` 和终态记录拒绝恢复执行，
需要时沿用已有显式核对流程。失败或被取消的写入可能已经提交，需读取实际记录。
Agent 状态仍是独立事务，路由终态发出前释放共享运行锁。这些 API 同时支持
`InMemoryRoutedStore` 与无需修改 schema 的 `SQLiteRoutedStore`。离线示例：
`cargo run --example routed_pipeline_checkpoint_stream`。

### 模型辅助路由选择

`ModelRouter` 在已有 `RoutedPipeline` 上增加非流式分类模型。白名单必须非空，
可以只包含部分已注册 route，每项都需要非空白描述；未知或重复项在构造时拒绝。
选路模型必须声明支持结构化输出。选择请求固定为 256 个输出 Token 上限；route 过长
或响应截断可能直接失败，不重试或回退。

```rust
let router = agentscope::ModelRouter::from_shared(
    pipeline.clone(),
    selector_model,
    vec![
        ("code".into(), "Rust 代码、调试与实现".into()),
        ("writing".into(), "文章起草与编辑".into()),
    ],
)?;
let output = router.run(agentscope::Msg::user("请审核这段 Rust 代码")).await?;
```

`run(input)` 在 Pipeline 的共享 run/stream/克隆锁与中断 token 下完成选路，并且
只调用一个 Agent。所选 Agent 接收原始 `Msg`，回复也不改写，各自记忆不合并。
分类只读取输入 Text 块，以 `\n` 连接，不读取原始 role、name、ID、metadata、
thinking、data、工具或历史会话。没有文本或文本全空白的输入在调用模型前拒绝。
分类模型不获得工具，但纯文本也可能含敏感信息，调用外部模型前仍应筛选内容。

模型响应必须是完整、正常结束的结构化输出，且严格为
`{"route":"精确白名单key"}` 或 `{"route":null}`。`null` 返回 `NoMatch`；
非法结构、额外字段或白名单外 route 均失败，不调用 Agent。路由器不解析普通文本 JSON，
不标准化、不回退也不重试；配置的模型自身可能实现传输重试。
返回的 schema 不作为信任依据，必须本地校验白名单；
选路不授予工具权限，也不绕过现有工具确认。本地选择校验错误不暴露模型原始输出或
私有思考；提供方 `ModelError` 原样保留，诊断可能含敏感信息，因此应保护错误日志。
模型仍可能选错白名单内的 route，包括受到提示注入影响，因此目录中只应开放合适的目标。

`select(input)` 只调用分类模型，返回包含 route、捕获 Agent 名称及可选选路用量的
`RouteSelection`。可将 route 交给已有显式 `run`、`stream` 或检查点 API；
选路和后续调用是两次独立操作，不构成持锁原子流程。例如：

```rust
let selected = router.select(input.clone()).await?;
let output = pipeline.run_checkpointed(&store, key, selected.route, input).await?;
```

该检查点保存已选 route，恢复时不重新分类。`ModelRouter::run` 只返回所选 Agent 的
`RoutedOutput`，不把分类模型 Token 累加到 Agent 用量。自动选路的检查点 API 仍在 TODO。离线示例：
`cargo run --example model_routed_pipeline`。

`ModelRouter::stream(input).await?` 占用同一个共享锁，准备阶段不调用分类模型或 Agent。
首次轮询事件时进行一次非流式分类；选路成功发出 `RouteStarted`，后续轮询才启动
所选 Agent 的流，原始消息完整传入。选路失败仅发出一个未归属 route 的路由 `Error`，
没有开始事件或 Agent 调用。准备阶段只返回 `Busy`，其他错误通过事件报告。

流复用 `RoutedEvent`，所选 Agent 的事件、step 和消息保持原样，分类模型的输出、
思考和用量不加入 Agent 事件。选路和流式执行共用锁与同一中断基线；分类前、Agent
启动前以及恢复轮询时，已观察到的中断优先。已经观察到的 Agent 终态不会被稍晚的
中断覆盖。路由终态发出前释放共享锁，即使调用方保留流而不轮询 EOF，也不阻塞后续
操作。丢弃流停止本地轮询，不补发终态、不回滚或自动重放。需要 Agent 状态完成收尾时，
应读取到路由终态。这个 API 不创建检查点。离线流式示例：
`cargo run --example model_routed_pipeline_stream`。

### 多 Agent 群聊

运行 `cargo run --example group_chat` 查看[离线审稿示例](examples/group_chat.rs)。
审稿人提出修改意见时，策略让作者继续修订；审稿人确认通过后，策略结束讨论。
自定义选人逻辑只需要实现 `SpeakerSelectionPolicy`，不用修改 Agent。

```rust
use agentscope::{GroupChatPipeline, Msg, RoundRobinSpeakerPolicy};

let chat = GroupChatPipeline::new(vec![writer, reviewer])?;
let result = chat.run(
    Msg::user("起草一份通知，检查日期和时间。"),
    &RoundRobinSpeakerPolicy,
    4,
).await?;
for turn in result.transcript {
    println!("{}: {}", turn.speaker, turn.text);
}
```

- `RoundRobinSpeakerPolicy` 按注册顺序轮流发言。上限按单次发言计算，两个成员发言四次即每人两次。
- `ModelSpeakerPolicy::new(model)` 让支持结构化输出的模型选人，例如
  `{"speaker":"reviewer"}`。至少有一次发言后，可以返回 `{"speaker":null}` 结束。
  选人模型使用非流式调用。
- 实现 `SpeakerSelectionPolicy::select` 可读取话题、成员名单、公开讨论记录、下一次发言序号和上限，
  返回 `SpeakerDecision::Speak(name)` 或 `Finish`。框架拒绝名单外的成员及首次发言前结束，
  达到上限后不会再次调用策略。

每次只调用选中的成员，以新用户消息传入可见话题和此前全部公开发言。成员回复中只有文本和
完整结构化输出会进入讨论记录，思考、元数据、工具结果和媒体不会自动转发。
请为成员配置独立记忆，并限制发言次数以控制上下文长度。最后一条回复不是汇总，
需要查看早先的稿件时请读取 `transcript`。

调用 `chat.stream(topic, &policy, limit).await?` 读取 `GroupChatEvent`。
`SpeakerSelected` 在调用成员前发出。展示公开内容时使用 `TurnFinished`，
原始 `Agent` 事件可能包含隐私信息。请读到顶层 `Finished` 或 `Error`。
普通的 `run` 和 `stream` 不保存进度，也不自动重试。

#### 群聊检查点恢复

[离线重启示例](plugins/agentscope-state-sqlite/examples/group_chat_restart.rs)
在写作者发言后关闭 SQLite，重开数据库后由审稿人接着发言。
使用新键调用 `run_checkpointed(&store, key, topic, &policy, limit)` 或
`stream_checkpointed`。进程内使用 `InMemoryGroupChatStore`，跨重启使用
`SQLiteGroupChatStore`。

中断或存储报错后，导入 `GroupChatStore`，用 `store.load(&key).await?` 查看记录。
按原顺序重建成员，并使用同一策略。普通和流式模式可以互相接续：
`resume_checkpointed` 和 `resume_checkpointed_stream` 都接收 `(&store, key, &policy)`。

| 已保存状态 | 下一步 |
| --- | --- |
| `Selecting` | 恢复后根据已保存的讨论记录选择下一位发言者。 |
| `Ready` | 直接使用已选成员，不再调用选人策略。流式恢复会再次发出 `SpeakerSelected`。 |
| `InFlight` | 先停止旧执行器并核实外部操作，再用该成员已核实的回复调用 `reconcile_checkpointed(&store, key, &policy, record.revision, reply)`。讨论未结束时需另行恢复。 |
| `Finished` | 直接读取 `record.checkpoint.finished_output()`，不再调用成员。 |

群聊保存成功后才会发出 `TurnFinished`，成员内部的 `Finished` 不能作为保存凭据。
版本检查能阻止过期写入，不能撤销外部操作。请保护好话题和公开发言，成员的私有会话需要单独恢复。
自定义选人策略须通过 `checkpoint_id()` 提供稳定、不含敏感信息的标识，并允许在选人结果保存前重复调用。
内置模型策略使用模型名作为标识的一部分；检查点不恢复策略内部状态或模型配置。

### Agent 自主交接

运行 `cargo run --example agent_handoff` 查看[离线示例](examples/agent_handoff.rs)：
分诊 Agent 把发票问题交给账务，账务再转交给记录查询。最后一位直接答复用户，
无需回到发起者或由 Leader 汇总。

```rust
use agentscope::{HandoffMember, HandoffPipeline, Msg};
use std::sync::Arc;

let team = HandoffPipeline::new(vec![
    HandoffMember::react(triage, ["billing", "records"]),
    HandoffMember::react(billing, ["records"]),
    HandoffMember::terminal(Arc::new(records)),
], 2)?;
let output = team.run("triage", Msg::user("42 号发票付过款了吗？")).await?;
println!("{}", output.message.text_content("").unwrap_or_default());
```

`HandoffMember::react` 为可转交的 ReAct 成员添加决策指令和结构化输出约束，请使用支持
结构化输出的模型。自定义 `Agent` 用 `HandoffMember::new(agent, targets)` 注册。
返回一个已完成的结构化输出块，内容为 `{"target":"billing","message":"查询 42 号发票。"}`
表示转交，`{"target":null,"message":"已付款。"}` 表示直接答复。
自定义成员或终点成员返回的普通文本即使看起来像 JSON，也不会触发交接。

入口成员收到原始输入。下一位只收到以转交者命名的新用户消息，内容是显式填写的
`message`。请给各成员配置独立记忆和会话键。框架检查每位转交者的目标名单，
不会自动给文本脱敏或授予工具权限。上限只计算转交次数，不含入口；允许回访，
但目标未获允许或超出次数时会在派发前停止。

调用 `team.stream("triage", input).await?` 读取 `HandoffEvent`。
`Transferred` 在下一位开始前发出，请读到顶层 `Finished` 或 `Error`。
成员内部事件和原始 `steps` 可能含有隐私数据。中断或丢弃流不撤销已有副作用；
交接流程不自动重试。普通的 `run` 和 `stream` 不创建检查点。

### Handoff 检查点恢复

运行 `cargo run -p agentscope-state-sqlite --example handoff_restart`，查看
[离线示例](plugins/agentscope-state-sqlite/examples/handoff_restart.rs)如何在交接后关闭数据库，
重新打开后直接从账务 Agent 继续。进程内可用 `InMemoryHandoffStore`，重启后恢复请用
[SQLite 插件](plugins/agentscope-state-sqlite/README.md)的 `SQLiteHandoffStore`。

| 操作 | 非流式 | 流式 |
| --- | --- | --- |
| 使用新键启动 | `run_checkpointed(&store, key, entry, input)` | `stream_checkpointed(&store, key, entry, input)` |
| 继续已有任务 | `resume_checkpointed(&store, key)` | `resume_checkpointed_stream(&store, key)` |

恢复时保持成员名称、各自的转交名单及顺序、交接次数上限不变，可以切换流式模式。
框架会校验已保存的交接链和消息，每条助手回复须使用对应成员的名字。

- `Ready`：可用保存的输入调用当前成员。新建检查点流后处于此状态。
  收到 `Transferred` 表示交接已保存，下一位尚未启动。
- `InFlight`：在 `Started` 前写入，即使成员可能还没运行，也不会自动重放。
  成员自己的 `Finished` 不代表交接已保存。请先核对成员状态和外部副作用，再调用
  `team.reconcile_checkpointed(&store, key, revision, reply).await?` 补录已核实的
  转交或最终答复。补录不会调用 Agent。
- `Finished`：直接读取 `record.checkpoint.finished_output()`，无需恢复。
  只有顶层 `Finished` 表示最终答复已保存。

记录包含原始输入和回复，请保护存储。同一键只运行一个实例，写入结果不确定时先重新读取。
版本检查可以防止重复派发，不会撤销外部副作用、批准工具或恢复各成员自己的记忆。

### Leader-Worker 任务委派

`LeaderWorkerPipeline::run` 调用同一个 Leader 模型两次：先挑选合适的成员并分配独立任务，
再根据结果生成最终答复。与 `ParallelPipeline` 不同，成员收到的任务可以各不相同。
运行 `cargo run --example leader_worker` 可体验[离线编辑与审稿示例](examples/leader_worker.rs)。

```rust
let team = LeaderWorkerPipeline::new(
    leader_model,
    vec![(editor, "起草通知".into()), (reviewer, "检查遗漏信息".into())],
    2, // 最大并发数
)?;
let output = team.run(Msg::user("请起草并检查 6 月 12 日的报名通知。")).await?;
println!("{}", output.message.text_content("").unwrap_or_default());
```

Leader 模型需要支持结构化输出。成员以 `Arc<dyn Agent>` 传入，名称唯一、描述非空。
Leader 只接收输入中的可见文本。计划必须至少包含一项任务，每名成员最多分配一次。
未知成员、空白任务、额外字段或用普通文本返回的 JSON 都会在执行前被拒绝。
每名成员仅收到分配给自己的任务，角色为用户。任务可能包含原始用户数据，请只注册
可信成员，使用独立会话并分别设置工具权限。

成功时，`output.plan` 和 `output.branches` 按计划顺序对应。汇总请求包含原始可见输入、
各项任务及成员的可见文本和完整 JSON 答案。最终消息只记录汇总用量。某个成员失败
不会取消其他成员，但会跳过汇总。错误中保留已观察到的结果，包括待审批检查点。
原始分支可能含有私密信息，不要直接公开记录。克隆共享运行锁和中断句柄，取消不能
撤销已有副作用。普通的 `run` 和 `stream` 均为单轮委派，默认不创建检查点。

### Leader-Worker 流式执行

运行 `cargo run --example leader_worker_stream` 可体验[离线流式示例](examples/leader_worker_stream.rs)。
调用 `team.stream(input).await?` 后，用 `StreamExt::next` 读取事件。准备阶段只获取与
`run` 共用的运行锁，已有任务执行时返回 `Busy`。

1. 首次读取时以非流式方式生成结构化计划。`PlanReady` 包含校验通过的完整分工，
   再次读取时才开始调度成员。
2. 不同成员的 `WorkerStarted`、`WorkerEvent`、`WorkerFinished` 可交错到达，
   分支编号按计划顺序从 1 开始。内部 Agent 事件可能包含思考和工具数据，请选择性展示。
3. 所有成员成功后先收到 `SynthesisStarted`，随后通过 `SynthesisDelta` 获取 Leader 的
   正文片段。Leader 模型还需支持流式输出。片段仅供预览，只有顶层 `Finished` 包含
   校验通过的最终答复；顶层 `Error` 会保留已观察到的成员结果。

发送终态事件前或丢弃流时释放运行锁。丢弃流会停止本地轮询；要获取中断时的执行状态，
请调用 `team.interrupt_handle().interrupt()` 并继续读取到终态。两种方式都不会回滚外部副作用。

### Leader-Worker 检查点恢复

运行 `cargo run --example leader_worker_checkpoint`，查看[离线示例](examples/leader_worker_checkpoint.rs)
如何在第一名成员的流式结果保存后暂停，再用普通调用恢复。进程内实验可用
`InMemoryLeaderWorkerStore`，重启后恢复请用 [SQLite 插件](plugins/agentscope-state-sqlite/README.md)。

| 操作 | 非流式 | 流式 |
| --- | --- | --- |
| 使用新键启动 | `run_checkpointed(&store, key, input)` | `stream_checkpointed(&store, key, input)` |
| 继续已有任务 | `resume_checkpointed(&store, key)` | `resume_checkpointed_stream(&store, key)` |

分工计划校验通过后、成员执行前才首次写入记录。在此之前取消可能没有检查点。
恢复时复用原计划，只调度 `Ready` 的成员。Leader 模型名、成员名单及描述需保持一致，
可以更换并发数或切换流式模式。同一个键请只运行一个实例；版本检查保护写入，
不保证模型只调用一次。

- `PlanReady`、`WorkerFinished` 和顶层 `Finished` 表示相应进度已经保存。
  成员内部事件和汇总片段不代表写入成功。汇总中断后会用已保存的答案重新汇总。
  已完成的流程通过 `store.load(&key).await?` 读取记录后调用
  `record.checkpoint.finished_output()`，无需恢复。
- 只要存在 `InFlight` 就会阻止恢复，即使成员可能尚未启动。失败的成员不会自动重试。
  请先核对成员状态和外部副作用，再对执行中、失败或回复不可用的成员调用
  `team.reconcile_checkpointed(&store, key, revision, branch, reply).await?`，
  补录以该成员命名的助手回复。`branch` 按计划从 1 编号。每次补录或写入结果不确定时，
  请重新读取记录后再继续。
- 记录包含任务和原始回复，请保护存储并为各成员单独配置持久化会话。
  流程恢复不会代替成员恢复记忆、批准工具或回滚副作用。

### Leader-Worker 多轮协作

当下一轮任务取决于上一轮结果时，可以使用 `run_rounds`。内置的
`ModelDelegationPolicy` 让 Leader 先分工，再根据已有报告决定补派任务还是结束。
至少成功执行一轮后，模型才可以用空的任务列表表示结束。

```rust
use agentscope::{ModelDelegationPolicy, Msg};

let result = team.run_rounds(
    Msg::user("起草一份通知，检查有无遗漏，必要时修改。"),
    &ModelDelegationPolicy,
    3,
).await?;
println!("{:?}: {:?}", result.stop, result.message.text_content(""));
```

实现 `DelegationPolicy::decide` 就能从第一轮开始自定义分工算法。
运行 `cargo run --example leader_worker_rounds`，查看[离线示例](examples/leader_worker_rounds.rs)
如何把初稿交给审稿人，只有收到修改意见才让编辑返工。策略可以读取用户的可见文本、
成员目录、当前轮次、轮数上限和按分工顺序排列的可见报告。成员不会自动收到其他成员的
答复，分配任务时请带上必要的上下文。

每轮先校验完整计划，再按并发上限执行。同一成员每轮最多分配一次，后续轮次可以再次参与。
策略返回 `Finish` 或达到轮数上限（必须为正数）后，Leader 会根据全部报告汇总一次；
达到上限时不会再调用策略。出错时立即停止后续轮次，不自动重试。成功和失败结果的
`rounds` 都保留原始分支结果，请注意保护隐私。

### 多轮流式执行与检查点恢复

运行 `cargo run --example leader_worker_rounds_checkpoint`，查看[离线示例](examples/leader_worker_rounds_checkpoint.rs)
如何在第一轮结束后暂停，恢复时直接进入审稿环节。进程内使用 `InMemoryDelegationStore`，
重启后恢复请使用 [SQLite 插件](plugins/agentscope-state-sqlite/README.md)的
`SQLiteDelegationStore`。多轮记录与单轮记录独立保存。

| 操作 | 非流式 | 流式 |
| --- | --- | --- |
| 不存储 | `run_rounds(input, policy, limit)` | `stream_rounds(input, policy, limit)` |
| 使用新键启动 | `run_rounds_checkpointed(&store, key, input, policy, limit)` | `stream_rounds_checkpointed(&store, key, input, policy, limit)` |
| 继续已有任务 | `resume_rounds_checkpointed(&store, key, policy)` | `resume_rounds_checkpointed_stream(&store, key, policy)` |

等待流创建后，使用 `StreamExt::next` 读取事件。每轮先收到 `PlanReady`，随后各成员的
`WorkerStarted`、`WorkerEvent` 和 `WorkerFinished` 可交错出现。成功后收到
`RoundFinished`。轮次和分支都从 1 编号。`SynthesisStarted` 携带停止原因，
`SynthesisDelta` 是临时片段。只有顶层 `Finished` 或 `Error` 表示结束。原始事件可能包含隐私信息。

- 使用检查点时，首个有效计划创建记录。分工、成员结果、整轮完成、停止决定和最终答复均先写入再通知。
  恢复时会再次通知未完成轮次的计划，但只派发 `Ready` 成员。汇总中断后复用报告和已保存的
  停止决定，重新生成汇总。已完成的任务用 `record.checkpoint.finished_output()` 读取。
- 恢复时保持 Leader 模型名、成员目录和策略标识一致。沿用原轮数上限，可以切换流式模式和并发数。
  自定义策略需实现 `checkpoint_id()`，返回稳定的版本及配置标识，并允许根据已保存的上下文再次决策。
  流程不恢复策略内部状态或成员记忆。同一键只运行一个实例，版本检查不保证模型只调用一次。
- 执行中、失败或回复不可用的成员会阻止恢复。先核对成员状态及外部副作用，再调用
  `team.reconcile_rounds_checkpointed(&store, key, policy, revision, branch, reply).await?`
  补录当前轮次的结果。每次补录或写入结果不确定时，重新读取记录和版本号。

## 路线图 / TODO

项目将采用渐进式开发。只有经过可运行示例验证的接口，才会逐步进入稳定状态。

### 里程碑 0——工程基础

- [x] 创建代码仓库和 Cargo 包
- [x] 采用 Apache-2.0 许可证
- [x] 配置 Rust 2024、rustfmt 和 Clippy
- [x] 初始代码库禁止使用 unsafe Rust
- [x] 添加格式检查、Lint 和测试的持续集成
- [ ] 添加贡献指南和安全策略

### 里程碑 1——核心类型

- [x] 定义 `Msg`、角色、元数据和文本内容块
- [x] 添加多模态数据块
- [x] 定义支持供应商扩展字段的思考内容块
- [x] 定义支持流式参数和权限建议的工具调用内容块
- [x] 定义支持流式和多模态输出的工具结果内容块
- [x] 定义结构化输出内容块
- [x] 引入与供应商无关的 Token 用量类型
- [x] 定义通用对话响应和结束原因类型
- [x] 定义模型错误和流式事件类型
- [x] 定义对象状态快照与恢复约定
- [ ] 添加 JSON 序列化和跨语言兼容测试数据

### 里程碑 2——模型层

- [x] 定义与供应商无关的异步 `ChatModel` trait
- [x] 实现 OpenAI 兼容对话模型
- [x] 支持 SSE 流式响应
- [x] 映射供应商 Token 用量统计
- [x] 支持工具调用和结构化输出
- [x] 支持请求超时、指数退避重试和 `Retry-After`
- [ ] 支持显式取消
- [x] 添加用于确定性测试的模拟模型

### 里程碑 3——工具系统

- [x] 定义可作为 trait 对象使用的异步工具接口
- [x] 支持顺序或并发执行批量工具调用
- [x] 支持有容量上限的进程内工具幂等去重
- [x] 支持持久化幂等记录与外部结果核对
- [ ] 支持幂等记录查询管理与保留策略
- [ ] 支持流式工具执行
- [x] 实现工具注册表和 JSON Schema 输入校验
- [ ] 从 Rust 类型生成 JSON Schema
- [ ] 支持工具分组和动态工具选择
- [x] 添加工具执行中间件
- [x] 使用 `AgentTool` 将 Agent 注册为工具
- [ ] 提供便于定义 Rust 工具的过程宏

### 里程碑 4——记忆与 Agent

- [x] 模型输入 `ContextPolicy` 与最近用户轮次裁剪，保持完整持久化历史
- [x] 每次模型请求的输入 Token 预算、输出预留与可替换计数器
- [x] 显式异步历史摘要、独立持久化、校验与失败回滚
- [x] 显式开启、每次新回复最多一次的自动压缩与流式生命周期事件
- [x] 可选的大工具纯文本结果卸载、本地文件插件与有界读回
- [ ] 分块摘要、多模态结果卸载与卸载文件配额/清理策略
- [x] 定义可作为 trait 对象使用的异步 `Memory` trait
- [x] 定义可作为 trait 对象使用的异步 `Agent` trait
- [x] 实现线程安全的内存会话历史
- [x] 实现具备事务能力的 SQLite 会话历史
- [x] 实现最小可用的非流式 `ReActAgent`
- [x] 定义可序列化的流式 Agent 事件协议
- [x] 实现流式 `ReActAgent` 执行
- [x] 支持只读异步生命周期 Hook
- [x] 支持模型请求中间件与完整响应检查
- [x] 支持直接观察外部消息
- [x] 支持实例级协作式中断
- [x] 支持版本化的手动 Agent 状态快照与原子恢复
- [x] 支持带 revision 的会话级 `StateStore` 与自动恢复
- [x] 支持持久化的工具确认检查点与恢复决定
- [x] 支持工具确认、重试与外部结果恢复的流式续接
- [x] 持久化获批工具的执行检查点并提供稳定幂等键
- [x] 使用外部确认的结果恢复执行结果不确定的工具调用
- [x] 使用原幂等键显式重试结果不确定的工具执行
- [ ] 支持外部工具执行与持久化权限规则
- [ ] 支持会话级可恢复中断
- [x] 添加独立的 SQLite `StateStore` 插件
- [x] 提供带持久化会话恢复的交互式单 Agent 命令行示例
- [x] 最小顺序 Pipeline 与非流式/流式起草审核双 Agent 示例
- [x] 带 revision 的 SQLite Pipeline 检查点与安全阶段边界恢复（非流式）
- [x] 显式提交已核实的执行中阶段结果，并用 revision 防止重复提交
- [x] 带检查点的流式执行与从已提交阶段边界安全恢复
- [x] 有并发上限的非流式并行执行、有序分支结果与显式汇总示例
- [x] 有并发上限的并行流式执行、分支事件与有序终态结果
- [x] 非流式并行检查点、SQLite 持久化、安全恢复与分支结果核对
- [x] 并行带检查点的流式执行、已提交分支结果与安全恢复
- [x] 显式非流式路由、精确 route 查找与原样消息传递
- [x] 路由流式事件、惰性的单 Agent 分发与原始终态结果
- [x] 非流式路由检查点、SQLite 持久化、安全恢复与显式结果核对
- [x] 路由带检查点的流式执行与安全恢复
- [x] 基础非流式模型辅助路由选择与严格本地白名单
- [x] 模型自动选路流式执行、共享中断与原始事件转发
- [ ] 自动选路检查点/恢复
- [x] Agent 自主交接、按成员限制转交目标、交接次数上限与流式事件
- [x] 多 Agent 流式群聊，支持轮询、模型选人和自定义发言策略
- [x] 群聊检查点恢复、执行中回复核实和 SQLite 持久化
- [x] Handoff 检查点恢复、显式结果核对与 SQLite 持久化
- [x] Leader-Worker 规划、有并发上限的任务委派与汇总
- [x] Leader-Worker 成员进度事件与流式汇总
- [x] Leader-Worker 检查点恢复、SQLite 持久化及显式结果核对
- [x] Leader-Worker 多轮协作与可替换的分工策略
- [x] 多轮流式事件、检查点恢复和 SQLite 持久化

### 存储插件

- [ ] 在 API 稳定前将 SQLite 提取为 `agentscope-memory-sqlite` crate
- [ ] 添加 `agentscope-memory-postgres` 插件
- [ ] 添加 `agentscope-memory-redis` 插件
- [ ] 支持消息分页、保留期限和过期策略
- [ ] 定义存储迁移与插件兼容策略

### 里程碑 5——互操作

- [x] 独立 MCP Client 插件：本地 stdio、工具发现与调用
- [ ] MCP HTTP/OAuth、动态刷新、资源/提示词与多模态结果映射
- [ ] 评估 MCP Server 支持
- [ ] 添加 A2A 互操作能力
- [ ] 添加 OpenTelemetry 链路追踪
- [ ] 评估与 AgentScope Studio 的 Trace 兼容性
- [ ] 发布跨语言消息兼容测试

### 里程碑 6——生产就绪

- [ ] 确定稳定的公开 API 与兼容性策略
- [ ] 添加集成、并发、取消和故障路径测试
- [ ] 添加性能基准和内存分析
- [ ] 审计依赖并确定 MSRV 策略
- [ ] 发布 API 文档和可运行教程
- [ ] 准备第一个 crates.io 版本

## 首个 MVP 暂不覆盖

首个可用版本会专注打通完整的“模型—工具—Agent”循环，不会立即覆盖 AgentScope 的
全部功能、所有模型供应商、语音工作流、RAG 集成、训练系统或各种部署平台。

## 开发

项目当前使用 Rust 1.85 或更高版本以及 Rust 2024 Edition。

```shell
cargo fmt --check
cargo clippy --workspace --all-targets --all-features -- -D warnings
cargo test --workspace --all-features
```

## 参与贡献

欢迎参与设计讨论、兼容性研究、示例和代码实现。由于公开 API 尚在设计中，开始较大的
改动前，请先创建 Issue 讨论。

## 许可证

项目使用 Apache License 2.0，详见 [LICENSE](LICENSE)。
