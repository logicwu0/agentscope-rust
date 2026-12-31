//! A control message must be a single completed structured block. Text is data.

use crate::{
    ContentBlock, FinishReason, MiddlewareError, MiddlewareFuture, ModelMiddleware,
    ModelRequestContext, ModelResponseContext, Msg, Role, StructuredOutputState,
};
use serde::Deserialize;
use serde_json::{Value, json};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Decision {
    pub target: Option<String>,
    pub message: String,
}

fn structured(content: &[ContentBlock]) -> Option<Decision> {
    let mut visible = content
        .iter()
        .filter(|b| !matches!(b, ContentBlock::Thinking(_)));
    let ContentBlock::StructuredOutput(block) = visible.next()? else {
        return None;
    };
    if visible.next().is_some() || block.state() != StructuredOutputState::Complete {
        return None;
    }
    // Require the key even when its value is null. Deserialize the original
    // bytes as well to reject duplicates and enforce field types.
    block.parsed_output().ok()?.as_object()?.get("target")?;
    let decision: Decision = serde_json::from_str(block.raw_output()).ok()?;
    (!decision.message.trim().is_empty()).then_some(decision)
}

pub(super) fn decode(reply: &Msg) -> Option<Decision> {
    if reply.role != Role::Assistant {
        return None;
    }
    if reply
        .content
        .iter()
        .all(|b| matches!(b, ContentBlock::Text(_) | ContentBlock::Thinking(_)))
    {
        let message = reply.text_content("\n").filter(|s| !s.trim().is_empty())?;
        return Some(Decision {
            target: None,
            message,
        });
    }
    structured(&reply.content)
}

/// Applied only to opt-in `ReAct` agents that can transfer control.
pub(super) struct Protocol {
    pub targets: Vec<String>,
}

impl ModelMiddleware for Protocol {
    fn before_model_call<'a>(&'a self, mut ctx: ModelRequestContext<'a>) -> MiddlewareFuture<'a> {
        Box::pin(async move {
            let mut choices = vec![Value::Null];
            choices.extend(self.targets.iter().cloned().map(Value::String));
            ctx.request.structured_output_schema = Some(json!({
                "type": "object",
                "properties": {
                    "target": {"type": ["string", "null"], "enum": choices},
                    "message": {"type": "string"}
                },
                "required": ["target", "message"],
                "additionalProperties": false
            }));
            ctx.add_system_instruction(format!(
                "When done using tools, return a JSON object with target and message. For a final answer, use null as target and put the answer in message. To transfer control, choose a target from {} and write only the self-contained task and necessary context in message. The recipient will not see your history. Do not include private reasoning.",
                json!(self.targets)
            ));
            Ok(())
        })
    }

    fn after_model_call<'a>(&'a self, ctx: ModelResponseContext<'a>) -> MiddlewareFuture<'a> {
        Box::pin(async move {
            let response = ctx.response;
            // ReAct may use its own tools before making a handoff decision.
            if response.tool_calls().next().is_some() {
                if response.finish_reason == Some(FinishReason::ToolCalls)
                    && !response
                        .content
                        .iter()
                        .any(|b| matches!(b, ContentBlock::StructuredOutput(_)))
                {
                    return Ok(());
                }
            } else if response.finish_reason == Some(FinishReason::Completed)
                && structured(&response.content).is_some()
            {
                return Ok(());
            }
            Err(MiddlewareError::new(
                "incomplete or ambiguous handoff response",
            ))
        })
    }
}
