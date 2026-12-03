//! A dispatched tool call, including attempts refused before execution.

use std::cell::RefCell;
use std::future::Future;

use mirror_protocol::ToolCall;
use tracing::{field::Empty, Span};
use uuid::Uuid;

use crate::tools::{AnyTool, ToolExecutorError, ToolOutput};
use crate::ExecutionContext;

pub(crate) struct ToolTrace {
    pub(crate) span: Span,
}

impl ToolTrace {
    pub(crate) fn new(
        tool: Option<&dyn AnyTool>,
        call: &ToolCall,
        context: &ExecutionContext,
    ) -> Self {
        // Unknown function names come directly from the caller or model.
        let span = tracing::info_span!(
            "tool.execute",
            gen_ai.tool.name = tool.map_or("unknown", |tool| tool.name()),
            gen_ai.tool.call.id = call.id.as_str(),
            session.id = context.session_id(),
            turn.id = Empty,
            outcome = Empty,
            otel.status_code = Empty,
        );
        crate::record_current_turn(&span);
        Self { span }
    }

    pub(crate) fn finish<T>(&mut self, outcome: &'static str, output: T) -> T {
        let span = std::mem::replace(&mut self.span, Span::none());
        span.record("outcome", outcome);
        if outcome == "error" {
            span.record("otel.status_code", "ERROR");
        }
        output
    }
}

impl Drop for ToolTrace {
    fn drop(&mut self) {
        self.span.record("outcome", "cancelled");
    }
}

tokio::task_local! {
    // Only the matching batch can claim its approved spans, including during nested tool calls.
    static APPROVED: (Uuid, RefCell<Vec<Option<ToolTrace>>>);
}

pub(super) fn claim(batch: Uuid, index: usize) -> Option<ToolTrace> {
    APPROVED
        .try_with(|(id, slots)| {
            if batch == *id {
                slots.borrow_mut().get_mut(index)?.take()
            } else {
                None
            }
        })
        .ok()
        .flatten()
}

/// Hand spans owned during approval to their individual in-process dispatches.
/// An executor that returns before dispatch (for example, a lost lease) leaves its spans here.
pub(crate) async fn dispatch(
    batch: Uuid,
    traces: Vec<ToolTrace>,
    allowed: &[bool],
    execution: impl Future<Output = Result<Vec<ToolOutput>, ToolExecutorError>>,
) -> Result<Vec<ToolOutput>, ToolExecutorError> {
    let slots = RefCell::new(traces.into_iter().map(Some).collect());
    APPROVED
        .scope((batch, slots), async {
            let result = execution.await;
            APPROVED.with(|(_, slots)| {
                for (index, slot) in slots.borrow_mut().iter_mut().enumerate() {
                    if let Some(trace) = slot {
                        let outcome =
                            match result.as_ref().ok().and_then(|outputs| outputs.get(index)) {
                                None => "error",
                                Some(_) if !allowed[index] => "rejected",
                                Some(output) if output.success => "ok",
                                Some(_) => "error",
                            };
                        trace.finish(outcome, ());
                    }
                }
            });
            result
        })
        .await
}
