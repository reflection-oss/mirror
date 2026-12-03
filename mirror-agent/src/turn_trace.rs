//! Trace attributes shared by all operations inside an agent turn.

use std::collections::HashSet;
use std::future::Future;

use tracing::{Instrument, Span};

use mirror_protocol::AgentMessage;

tokio::task_local! {
    static TURN_ID: Option<String>;
}

/// A runtime may be aborted before the actor can record a terminal outcome.
struct PendingTurn(Option<Span>);

impl Drop for PendingTurn {
    fn drop(&mut self) {
        if let Some(span) = &self.0 {
            span.record("outcome", "abandoned");
        }
    }
}

pub(crate) async fn in_turn<T>(id: Option<String>, span: Span, run: impl Future<Output = T>) -> T {
    let mut pending = PendingTurn(Some(span.clone()));
    let result = TURN_ID.scope(id, run.instrument(span)).await;
    pending.0 = None;
    result
}

/// Record the owning turn on a model or tool span when it runs inside a turn.
pub fn record_current_turn(span: &tracing::Span) {
    let _ = TURN_ID.try_with(|id| span.record("turn.id", id.as_deref()));
}

pub(crate) fn input_origins(entry: &AgentMessage) -> impl Iterator<Item = &str> {
    entry
        .metadata
        .iter()
        .flat_map(|meta| meta.input_trace_parents.iter().map(String::as_str))
}

/// Origins retained through compaction or process handoff, in admission order.
/// Leave room for the runtime link within the SDK's 128-link default limit.
pub(crate) fn active_turn_origins(entries: &[AgentMessage]) -> Vec<String> {
    let turn = entries.last().and_then(|entry| entry.turn_id.as_ref());
    let start = entries
        .iter()
        .rposition(|entry| entry.turn_id.as_ref() != turn)
        .map_or(0, |i| i + 1);
    let mut seen = HashSet::new();
    entries[start..]
        .iter()
        .flat_map(input_origins)
        .filter(|origin| seen.insert(*origin))
        .take(127)
        .map(str::to_owned)
        .collect()
}
