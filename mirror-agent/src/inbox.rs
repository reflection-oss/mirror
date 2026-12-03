use futures_util::future::BoxFuture;
use mirror_protocol::{agent_message, chat_record, AgentMessage, ChatRecord, UserMessage};

use crate::StoreError;

pub trait Inbox: Send + Sync {
    /// Attach the platform admission span to the input before it becomes durable.
    fn record_input_origin(&self, _input: &mut AgentMessage) {}

    /// Link this execution to a previously admitted input, possibly on another node.
    fn link_input_origin(&self, _turn: &tracing::Span, _origin: &str) {}

    fn admit<'a>(
        &'a self,
        session_id: &'a str,
        input: &'a AgentMessage,
    ) -> BoxFuture<'a, Result<InboxAdmission, StoreError>>;

    fn take<'a>(
        &'a self,
        session_id: &'a str,
    ) -> BoxFuture<'a, Result<Vec<AgentMessage>, StoreError>>;

    /// Release an admitted input that no turn has consumed, so it is never
    /// delivered. `false` when the input is unknown or already consumed.
    fn withdraw<'a>(
        &'a self,
        _session_id: &'a str,
        _message_id: &'a str,
    ) -> BoxFuture<'a, Result<bool, StoreError>> {
        Box::pin(async { Ok(false) })
    }

    fn has_unfinished<'a>(
        &'a self,
        _session_id: &'a str,
    ) -> BoxFuture<'a, Result<bool, StoreError>> {
        Box::pin(async { Ok(false) })
    }

    fn complete<'a>(&'a self, _session_id: &'a str) -> BoxFuture<'a, Result<(), StoreError>> {
        Box::pin(async { Ok(()) })
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum InboxAdmission {
    Admitted,
    Pending(AgentMessage),
    Appended(AgentMessage),
}

pub fn input_payload(entry: &AgentMessage) -> Option<agent_message::Payload> {
    match entry.payload.as_ref()? {
        agent_message::Payload::Chat(chat) => {
            let Some(chat_record::Message::User(user)) = &chat.message else {
                return None;
            };
            Some(agent_message::Payload::Chat(ChatRecord {
                message: Some(chat_record::Message::User(UserMessage {
                    checkpoint: None,
                    ..user.clone()
                })),
                ..chat.clone()
            }))
        }
        agent_message::Payload::Extension(extension) => {
            Some(agent_message::Payload::Extension(extension.clone()))
        }
        agent_message::Payload::TaskResult(result) => {
            Some(agent_message::Payload::TaskResult(result.clone()))
        }
        _ => None,
    }
}
