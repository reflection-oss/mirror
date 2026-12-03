use std::sync::Arc;

use crate::Inbox;
use crate::Store;
use crate::StoreError;
use mirror_protocol::agent_message;
use mirror_protocol::chat_record;
use mirror_protocol::AgentMessage;
use thiserror::Error;
use tokio::sync::mpsc;

use super::Admit;
use super::ContextHooks;
use super::InputGrant;
use super::TurnEnd;
use crate::tools::AnyTool;
use crate::AgentEvent;
use crate::ExecutionContext;

#[derive(Debug, Error)]
#[non_exhaustive]
pub enum ReactContextError {
    #[error(transparent)]
    Store(#[from] StoreError),
    #[error("saved conversation history is invalid: {0}")]
    InvalidHistory(String),
}

pub struct ReactContext {
    session_id: String,
    entries: Vec<AgentMessage>,
    store: Box<dyn Store>,
    append_failed: bool,
    events: mpsc::UnboundedSender<AgentEvent>,
    /// Where a turn asks the conversation's owner for queued inputs, and
    /// where the owner's answers arrive.
    inputs: Option<(
        mpsc::UnboundedSender<Admit>,
        mpsc::UnboundedReceiver<InputGrant>,
    )>,
    /// Inputs the owner handed over that are not committed yet.
    uncommitted: Vec<AgentMessage>,
    /// Prompts the hooks raised at a turn's end, for the owner to queue.
    raised: Vec<AgentMessage>,
    inbox: Option<Arc<dyn Inbox>>,
    execution: ExecutionContext,
    hooks: Vec<Box<dyn ContextHooks>>,
}

impl ReactContext {
    pub fn new(
        session_id: impl Into<String>,
        entries: Vec<AgentMessage>,
        store: Box<dyn Store>,
        execution: ExecutionContext,
    ) -> (Self, mpsc::UnboundedReceiver<AgentEvent>) {
        let (events, event_receiver) = mpsc::unbounded_channel();
        let inbox = store.inbox();
        (
            Self {
                session_id: session_id.into(),
                entries,
                store,
                append_failed: false,
                events,
                inputs: None,
                uncommitted: Vec::new(),
                raised: Vec::new(),
                inbox,
                execution,
                hooks: Vec::new(),
            },
            event_receiver,
        )
    }

    /// Give the context the hooks that follow what it commits.
    #[must_use]
    pub fn with_hooks(mut self, hooks: Vec<Box<dyn ContextHooks>>) -> Self {
        for hook in &hooks {
            hook.hydrate(&self.entries);
        }
        self.hooks = hooks;
        self
    }

    /// Fork the active context without persisting the child or publishing its events.
    pub async fn in_memory_fork(
        &mut self,
        execution: ExecutionContext,
    ) -> Result<Self, ReactContextError> {
        let session_id = uuid::Uuid::new_v4().simple().to_string();
        let entries = crate::compaction::active_window(self.entries.iter())
            .into_iter()
            .cloned()
            .collect();
        let mut store = super::InMemoryStore::from_entries(self.session_id.clone(), entries);
        store.fork(&self.session_id, None, &session_id)?;
        let entries = store.load(&session_id, false).await?;
        execution
            .input()
            .set_inference_config(self.execution.inference_config());
        let (context, _) = Self::new(session_id, entries, Box::new(store), execution);
        Ok(context)
    }

    pub async fn history(
        &mut self,
        offset: u64,
        limit: u32,
    ) -> Result<(Vec<AgentMessage>, u64), StoreError> {
        self.store
            .messages_page(&self.session_id, offset, limit)
            .await
    }

    pub fn entries(&self) -> &[AgentMessage] {
        &self.entries
    }

    pub fn strip_before_active_window(&mut self) -> Result<(), ReactContextError> {
        let start = self
            .entries
            .iter()
            .rposition(|entry| {
                matches!(
                    entry.payload,
                    Some(mirror_protocol::agent_message::Payload::ContextWindow(_))
                )
            })
            .ok_or_else(|| {
                ReactContextError::InvalidHistory(
                    "nonempty conversation is missing a context window".to_string(),
                )
            })?;
        self.entries.drain(..start);
        Ok(())
    }

    pub fn system_prompt(&self) -> Result<&str, ReactContextError> {
        self.entries
            .iter()
            .rev()
            .find_map(|entry| match &entry.payload {
                Some(mirror_protocol::agent_message::Payload::ContextWindow(window)) => {
                    Some(window.system_prompt.as_str())
                }
                _ => None,
            })
            .ok_or_else(|| {
                ReactContextError::InvalidHistory(
                    "nonempty conversation is missing a context window".to_string(),
                )
            })
    }

    pub(crate) fn execution(&self) -> &ExecutionContext {
        &self.execution
    }

    pub fn session_id(&self) -> &str {
        &self.session_id
    }

    pub(crate) fn inbox(&self) -> Option<Arc<dyn Inbox>> {
        self.inbox.clone()
    }

    /// Ask for queued inputs over `requests`; the answers arrive on `granted`.
    pub fn set_inputs(
        &mut self,
        requests: mpsc::UnboundedSender<Admit>,
        granted: mpsc::UnboundedReceiver<InputGrant>,
    ) {
        self.inputs = Some((requests, granted));
    }

    /// The queued inputs a turn may take now. A context nobody admits inputs
    /// to has none.
    pub async fn take_inputs(
        &mut self,
        admit: Admit,
    ) -> Result<Vec<AgentMessage>, ReactContextError> {
        let Some((requests, granted)) = &mut self.inputs else {
            return Ok(Vec::new());
        };
        if requests.send(admit).is_err() {
            return Ok(Vec::new());
        }
        let taken = granted.recv().await.transpose()?.unwrap_or_default();
        self.uncommitted.clone_from(&taken);
        Ok(taken)
    }

    /// The prompts the hooks raised at a turn's end, for the owner to queue
    /// behind what already waits.
    pub fn take_raised(&mut self) -> Vec<AgentMessage> {
        std::mem::take(&mut self.raised)
    }

    /// Give back the inputs handed over that no turn committed, including
    /// any a dropped turn never received.
    pub fn take_uncommitted(&mut self) -> Vec<AgentMessage> {
        let mut uncommitted = std::mem::take(&mut self.uncommitted);
        if let Some((_, granted)) = &mut self.inputs {
            while let Ok(grant) = granted.try_recv() {
                uncommitted.extend(grant.unwrap_or_default());
            }
        }
        uncommitted
    }

    /// Commit `event`'s entries, then whatever the hooks add after them,
    /// publishing both in order.
    pub async fn push(&mut self, mut event: AgentEvent) -> Result<(), ReactContextError> {
        let mut followed = Vec::new();
        match &mut event {
            AgentEvent::Entries(entries) => {
                self.append(entries).await?;
                followed = follow(&self.hooks, &self.entries, entries).await;
                if !followed.is_empty() {
                    self.append(&mut followed).await?;
                }
            }
            AgentEvent::StreamFinal { entry, .. } => {
                self.append(std::slice::from_mut(entry.as_mut())).await?;
            }
            AgentEvent::StreamContent(_)
            | AgentEvent::StreamReasoning(_)
            | AgentEvent::StreamRefusal(_)
            | AgentEvent::StreamToolCall(_)
            | AgentEvent::StreamUsage(_)
            | AgentEvent::StreamAborted
            | AgentEvent::CompactionStarted
            | AgentEvent::ContextUsage(_) => {}
        }
        self.publish(event);
        if !followed.is_empty() {
            self.publish(AgentEvent::Entries(followed));
        }
        Ok(())
    }

    pub(crate) async fn on_turn_end(
        &mut self,
        tools: &[Arc<dyn AnyTool>],
    ) -> Result<(), ReactContextError> {
        let turn = TurnEnd {
            execution: &self.execution,
            tools,
        };
        let mut entries = Vec::new();
        for hook in &self.hooks {
            entries.extend(hook.on_turn_end(&self.entries, turn).await);
        }
        let (records, prompts): (Vec<_>, Vec<_>) = entries
            .into_iter()
            .partition(|entry| entry.to_llm_messages().is_empty());
        if !records.is_empty() {
            self.push(AgentEvent::Entries(records)).await?;
        }
        self.raised.extend(prompts);
        Ok(())
    }

    /// Publish a live view without appending or rewriting durable history.
    pub fn publish(&self, event: AgentEvent) {
        let _ = self.events.send(event);
    }

    pub(crate) fn append_failed(&self) -> bool {
        self.append_failed
    }

    async fn append(&mut self, entries: &mut [AgentMessage]) -> Result<(), ReactContextError> {
        if self.append_failed {
            return Err(StoreError::Persistence(
                "conversation append failed; reopen the session before writing".to_string(),
            )
            .into());
        }
        let mut turn_id = self
            .entries
            .last()
            .and_then(|entry| entry.turn_id.clone())
            .unwrap_or_else(|| uuid::Uuid::new_v4().to_string());
        for entry in entries.iter_mut() {
            if matches!(entry.payload.as_ref(), Some(mirror_protocol::agent_message::Payload::ContextWindow(window)) if window.compaction.is_some())
            {
                // Hosted recovery loads only the latest context window. Its checkpoint
                // carries the input links even if the summarizer dropped the messages.
                let origins = crate::turn_trace::active_turn_origins(&self.entries);
                if !origins.is_empty() {
                    entry
                        .metadata
                        .get_or_insert_with(Default::default)
                        .input_trace_parents = origins;
                }
            }
            turn_id = entry.turn_id.get_or_insert(turn_id).clone();
        }
        if let Err(error) = self
            .store
            .append(&self.session_id, crate::head(&self.entries), entries)
            .await
        {
            self.append_failed = true;
            return Err(error.into());
        }
        self.entries.extend_from_slice(entries);
        self.uncommitted
            .retain(|input| !entries.iter().any(|entry| entry.id == input.id));
        Ok(())
    }
}

/// Records the hooks add after `committed`: the user's own messages drive
/// `on_input`, tool replies drive `on_tool_replies`.
async fn follow(
    hooks: &[Box<dyn ContextHooks>],
    history: &[AgentMessage],
    committed: &[AgentMessage],
) -> Vec<AgentMessage> {
    let input = committed
        .iter()
        .filter(|entry| is_user_input(entry))
        .cloned()
        .collect::<Vec<_>>();
    let replies = committed
        .iter()
        .filter(|entry| is_tool_reply(entry))
        .cloned()
        .collect::<Vec<_>>();
    let mut followed = Vec::new();
    for hook in hooks {
        let input = if hook.extension().is_some() {
            committed
        } else {
            &input
        };
        if !input.is_empty() {
            followed.extend(hook.on_input(history, input).await);
        }
        if !replies.is_empty() {
            followed.extend(hook.on_tool_replies(history, &replies).await);
        }
    }
    followed
}

/// A message the user wrote, as opposed to context injected beside it,
/// which carries a `display`.
fn is_user_input(entry: &AgentMessage) -> bool {
    matches!(
        &entry.payload,
        Some(agent_message::Payload::Chat(chat))
            if chat.display.is_none()
                && matches!(chat.message, Some(chat_record::Message::User(_)))
    )
}

fn is_tool_reply(entry: &AgentMessage) -> bool {
    matches!(entry.chat_message(), Some(chat_record::Message::Tool(_)))
}

#[cfg(test)]
#[path = "context_test.rs"]
mod tests;
