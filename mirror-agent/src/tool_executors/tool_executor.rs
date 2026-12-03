use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;

use crate::tools::{AnyTool, ToolDefinition, ToolOutput};
use mirror_protocol::FunctionCall;
use mirror_protocol::ToolCall;
use mirror_protocol::ToolInventory;
use thiserror::Error;
use uuid::Uuid;

use crate::ApprovalDecision;
use crate::ApprovalKind;
use crate::ExecutionContext;

pub trait ToolExecutor: Send + Sync {
    fn tools(&self) -> &[Arc<dyn AnyTool>];

    fn definitions(&self) -> Vec<ToolDefinition> {
        self.tools().iter().map(|tool| tool.definition()).collect()
    }

    fn definitions_for(&self, context: &ExecutionContext) -> Vec<ToolDefinition> {
        self.definitions()
            .into_iter()
            .filter(|tool| context.tool_enabled(&tool.name))
            .collect()
    }

    /// Authoritative registered tools, with opt-in discovery of nested tools.
    fn inventory(
        &self,
        context: &ExecutionContext,
        include_nested: bool,
    ) -> Pin<Box<dyn Future<Output = ToolInventory> + Send>> {
        let registered = self.tools().to_vec();
        let context = context.clone();
        Box::pin(async move {
            let mut tools = Vec::new();
            for tool in registered {
                tools.extend(tool.inventory(&context, include_nested).await);
            }
            ToolInventory {
                tools,
                ..ToolInventory::default()
            }
        })
    }

    fn needs_approval(&self, name: &str, arguments: &str) -> bool {
        self.tools()
            .iter()
            .find(|tool| tool.name() == name)
            .is_some_and(|tool| tool.call_needs_approval(arguments))
    }

    fn always_asks(&self, name: &str) -> bool {
        self.tools()
            .iter()
            .find(|tool| tool.name() == name)
            .is_some_and(|tool| tool.always_asks())
    }

    fn execute(
        &self,
        batch_id: Uuid,
        calls: &[ToolCall],
        allowed: &[bool],
        context: &ExecutionContext,
    ) -> Pin<Box<dyn Future<Output = Result<Vec<ToolOutput>, ToolExecutorError>> + Send>>;

    fn call_tool(
        &self,
        name: String,
        arguments: String,
        context: ExecutionContext,
    ) -> Pin<Box<dyn Future<Output = Result<ToolOutput, ToolExecutorError>> + Send>> {
        let context = context.for_tool_execution();
        let tool = self
            .tools()
            .iter()
            .find(|tool| tool.name() == name)
            .cloned();
        let kind = tool.as_ref().and_then(|tool| {
            if tool.always_asks() {
                Some(ApprovalKind::AlwaysAsk)
            } else if tool.call_needs_approval(&arguments) {
                Some(ApprovalKind::Ordinary)
            } else {
                None
            }
        });
        // A direct invocation's generated ID is not evidence of a model call.
        let context = if context.tool_call_id().is_none() {
            context.for_direct_tool_call()
        } else {
            context
        };
        let call = ToolCall {
            id: context
                .tool_call_id()
                .map_or_else(|| Uuid::new_v4().to_string(), str::to_owned),
            r#type: "function".to_string(),
            function: Some(FunctionCall {
                name: name.clone(),
                arguments,
            }),
            ..ToolCall::default()
        };
        let batch = Uuid::new_v4();
        let execution = self.execute(batch, std::slice::from_ref(&call), &[true], &context);
        Box::pin(async move {
            let mut trace = super::tool_trace::ToolTrace::new(tool.as_deref(), &call, &context);
            if !context.tool_enabled(&name) {
                return Ok(trace.finish(
                    "disabled",
                    ToolOutput::error(format!("Tool disabled for this chat: {name}")),
                ));
            }
            if tool.is_none() {
                return Ok(trace.finish(
                    "unknown_tool",
                    ToolOutput::failure(format!("Unknown tool: {name}")),
                ));
            }
            if let Some(reason) = context
                .review_tool(&call)
                .await
                .inspect_err(|_| trace.finish("error", ()))?
            {
                return Ok(trace.finish("rejected", ToolOutput::error(reason)));
            }
            if let Some(kind) = kind {
                match context
                    .approval_decision(&call, kind)
                    .await
                    .map(ApprovalDecision::acknowledge)
                {
                    Ok(decision) if !decision.approved => {
                        return Ok(trace.finish(
                            "rejected",
                            ToolOutput::error(
                                decision.denial_message().unwrap_or("Tool call rejected."),
                            ),
                        ));
                    }
                    Ok(_) => {}
                    Err(_) => {
                        return Ok(trace
                            .finish("error", ToolOutput::error("Tool approval is unavailable.")))
                    }
                }
            }
            let outputs =
                super::tool_trace::dispatch(batch, vec![trace], &[true], execution).await?;
            context.check_pre_tool_hooks()?;
            let actual = outputs.len();
            let [output]: [ToolOutput; 1] =
                outputs
                    .try_into()
                    .map_err(|_| ToolExecutorError::ResultCount {
                        expected: 1,
                        actual,
                    })?;
            Ok(output)
        })
    }
}

#[derive(Debug, Error)]
#[non_exhaustive]
pub enum ToolExecutorError {
    #[error(transparent)]
    PreTool(#[from] crate::hooks::PreToolError),
    #[error("tool execution failed: {0}")]
    Execution(String),
    #[error("tool executor returned {actual} results for {expected} calls")]
    ResultCount { expected: usize, actual: usize },
}
