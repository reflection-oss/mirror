//! Invocation identity carried with a completion request, not its model input.

use uuid::Uuid;

/// One logical inference request; retries retain the same identity.
#[derive(Clone, Debug, PartialEq, Eq, serde::Deserialize, serde::Serialize)]
pub struct CompletionMetadata {
    /// The native session that issued the request.
    pub session_id: String,
    /// The logical request ID, distinct from per-send attempt and tool-call IDs.
    pub request_id: Uuid,
    /// The native operation requesting inference.
    pub purpose: CompletionPurpose,
}

/// Why the native runtime requested inference.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Deserialize, serde::Serialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum CompletionPurpose {
    /// An agent step, including native workers or subagents.
    Executor,
    /// Cache preparation.
    Prewarm,
    /// A summary used to compact the active context.
    Compaction,
}
