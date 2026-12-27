//! Offline per-call policy and output filtering with a mock directory.
use agentscope::{
    MiddlewareError, MiddlewareFuture, MockTool, ToolCallBlock, ToolCallContext, ToolContext,
    ToolDefinition, ToolExecutor, ToolMiddleware, ToolOutputFuture, ToolRegistry, ToolResultOutput,
};
use serde_json::json;

struct DirectoryPolicy;

impl ToolMiddleware for DirectoryPolicy {
    fn before_tool_call<'a>(&'a self, ctx: ToolCallContext<'a>) -> MiddlewareFuture<'a> {
        Box::pin(async move {
            if ctx.call.name() == "directory" && ctx.input["group"] != "public" {
                return Err(
                    MiddlewareError::new("Only public groups are allowed").with_code("restricted")
                );
            }
            Ok(())
        })
    }

    fn after_tool_call<'a>(
        &'a self,
        ctx: ToolCallContext<'a>,
        output: &'a mut ToolResultOutput,
    ) -> ToolOutputFuture<'a> {
        Box::pin(async move {
            if ctx.call.name() == "directory" {
                // Return only the count, not the roster.
                *output = match output {
                    ToolResultOutput::Text(names) => {
                        format!("{} members", names.lines().count()).into()
                    }
                    ToolResultOutput::Blocks(_) => "Roster withheld".into(),
                };
            }
        })
    }
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let definition = ToolDefinition::new(
        "directory",
        "List group members",
        json!({"type":"object","required":["group"],"properties":{"group":{"type":"string"}}}),
    )?;
    let mut registry = ToolRegistry::new();
    registry.register(MockTool::new(definition).with_output("Ada\nLin"))?;
    let executor = ToolExecutor::new(registry).with_tool_middleware(DirectoryPolicy);
    let calls = [
        ToolCallBlock::complete("a", "directory", r#"{"group":"private"}"#)?,
        ToolCallBlock::complete("b", "directory", r#"{"group":"public"}"#)?,
    ];
    for result in executor.execute_all(&calls, ToolContext::new()).await? {
        println!("{}: {} {:?}", result.id(), result.state(), result.output());
    }
    Ok(())
}
