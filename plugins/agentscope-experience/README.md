# Experience retrieval baseline / 经验检索基线

Independent, dependency-light `ContextAugmenter` plugin. No network, model calls,
database, embeddings, automatic experience extraction, or Python integration.
It is not a ReasoningBank/ReMe reproduction and makes no quality-improvement claim.

```sh
cargo run -p agentscope-experience --example recall
cargo test -p agentscope-experience
```

Create `Experience { keywords, text }` entries, construct
`KeywordExperienceRecall::new(entries, top_k)`, and register with
`ReActAgent::with_context_augmenter`. `retrieve(query)` is available independently.
The example prints the actual request sent to a deterministic mock model;
the mock reply does not measure whether recall improves answers.

Ranking counts distinct matched keywords, descending, with insertion-order ties.
Keywords are trimmed and lowercased; matching is substring-based (including Chinese),
not word boundaries, stemming, or Unicode normalization. Repeated occurrences do
not increase scores. Blank entries/keywords and zero-score results are excluded;
zero `top_k` disables recall. The adapter queries the latest user-role message
containing text in the selected context; tool-only messages are skipped.
It does not merge older tasks or use assistant/system text as the query.

Bind the immutable corpus to the caller's authorization scope before registration.
Agent names are not tenant identities. References are untrusted model input;
labels do not prevent prompt injection. Text stays out of durable conversation
history but is sent to the model and visible to request hooks. Top-K bounds entry
count, not bytes or tokens: configure the core token budget to limit model input.
Retrieval scans the corpus synchronously; this baseline is for small curated sets,
not large indexes. Reattach providers after restoring state.

## 中文说明

这是独立的只读经验检索插件，不把检索算法写死在 ReAct 或工作流 Node 中。
应用维护 `Experience` 条目，按关键词命中数量排序，选取 Top-K，
再通过 `ContextAugmenter` 注入本次模型请求。中文使用子串匹配，不做分词。
相同关键词去重，重复出现不加分，同分保持录入顺序，无命中不注入。

仅使用模型可见上下文中最近一条包含文本的 user 消息作为查询；
跳过纯工具消息，不合并旧任务，也不以 system/assistant 内容检索。
经验不会写进会话历史，但会发送给模型，并可能进入 Hook 日志。
应用必须自行绑定授权语料；不能以 Agent 名称代替租户鉴权。
Top-K 只限制条数，输入长度仍需使用核心 token 预算限制。
这是小规模人工经验集的工程基线，不是论文复现，也未证明能提高准确率。

## TODO

- [ ] Labeled retrieval fixtures and recall/precision evaluation / 标注检索集与指标
- [ ] Controlled model-task ablation with cost accounting / 模型任务消融与成本统计
- [ ] Pluggable vector retrieval and persistence / 向量检索与存储扩展
- [ ] Separately authorized experience extraction/writeback / 独立授权的经验提取与写回
