use std::collections::VecDeque;
use std::sync::Arc;

use futures_util::future::BoxFuture;
use mirror_protocol::chat_record;
use mirror_protocol::AgentMessage;

use crate::Inbox;
use crate::StoreError;

/// Which queued inputs a turn may take at this point.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Admit {
    /// Inputs that steer the turn; follow-ups stay queued.
    Steering,
    /// Steering inputs, and the oldest follow-up when none of them gives the
    /// model something to answer: the turn starts here, or would end here.
    SteeringOrElseFollowUp,
}

/// The owner's answer to a running turn that asked for the inputs it may take.
pub type InputGrant = Result<Vec<AgentMessage>, StoreError>;

/// What the inbox holds, read without borrowing the queue so that its owner
/// can go on serving while a slow store answers.
pub type InboxRead = BoxFuture<'static, Result<Vec<AgentMessage>, StoreError>>;

/// A conversation's queued inputs. Its one owner admits, withdraws and hands
/// them out, so none of those can interleave.
pub struct InputQueue {
    session_id: String,
    inbox: Option<Arc<dyn Inbox>>,
    /// Inputs only this process holds, oldest first.
    local: VecDeque<AgentMessage>,
    /// The inbox may hold inputs not yet handed out.
    rung: bool,
    /// IDs of the inbox's inputs last handed out. The inbox still holds them,
    /// so they are no longer anyone's to withdraw.
    handed_inbox: Vec<String>,
}

impl InputQueue {
    pub fn new(session_id: impl Into<String>, inbox: Option<Arc<dyn Inbox>>) -> Self {
        Self {
            session_id: session_id.into(),
            rung: inbox.is_some(),
            inbox,
            local: VecDeque::new(),
            handed_inbox: Vec::new(),
        }
    }

    pub fn push(&mut self, input: AgentMessage) {
        self.local.push_back(input);
    }

    /// Note that the inbox admitted an input.
    pub fn ring(&mut self) {
        self.rung = true;
    }

    pub fn is_empty(&self) -> bool {
        self.local.is_empty() && !self.rung
    }

    /// Every input only this process holds, for a shutdown to persist or
    /// reject. Inputs an inbox holds stay there for the next owner.
    pub fn drain_local(&mut self) -> Vec<AgentMessage> {
        self.local.drain(..).collect()
    }

    /// Hand out the inputs `admit` allows, oldest first. A failed inbox read
    /// takes nothing, and the queue still counts as non-empty.
    pub async fn take(&mut self, admit: Admit) -> Result<Vec<AgentMessage>, StoreError> {
        let held = self.read().await?;
        Ok(self.hand_out(admit, held))
    }

    /// Read what the inbox holds, for `hand_out`. A withdrawal makes a read
    /// begun before it stale.
    pub fn read(&self) -> InboxRead {
        let (inbox, session_id) = (self.inbox.clone(), self.session_id.clone());
        Box::pin(async move {
            match inbox {
                Some(inbox) => inbox.take(&session_id).await,
                None => Ok(Vec::new()),
            }
        })
    }

    /// Hand out the inputs `admit` allows, oldest first, given what the inbox
    /// `held` when last read.
    pub fn hand_out(&mut self, admit: Admit, held: Vec<AgentMessage>) -> Vec<AgentMessage> {
        let (mut waiting, inbox_steering) = split(held.into_iter());
        let (local_follow_ups, mut taken) = split(self.local.drain(..));
        self.local = local_follow_ups;
        self.handed_inbox = inbox_steering
            .iter()
            .map(|input| input.id.clone())
            .collect();
        taken.extend(inbox_steering);
        let answerable = taken
            .iter()
            .any(|input| !input.to_llm_messages().is_empty());
        if admit == Admit::SteeringOrElseFollowUp && !answerable {
            if let Some(follow_up) = self.local.pop_front() {
                taken.push(follow_up);
            } else if let Some(follow_up) = waiting.pop_front() {
                self.handed_inbox.push(follow_up.id.clone());
                taken.push(follow_up);
            }
        }
        self.rung = !waiting.is_empty();
        taken
    }

    /// Queue again, ahead of the rest, what a turn was handed and gave back
    /// uncommitted. The inbox still holds its own, so those are read again.
    pub fn restore(&mut self, uncommitted: Vec<AgentMessage>) {
        for input in uncommitted.into_iter().rev() {
            if self.handed_inbox.contains(&input.id) {
                self.rung = true;
            } else {
                self.local.push_front(input);
            }
        }
        self.handed_inbox.clear();
    }

    /// Take a user's queued message back. `false` once it has been handed to
    /// a turn.
    pub async fn withdraw(&mut self, message_id: &str) -> Result<bool, StoreError> {
        let queued = |input: &AgentMessage| {
            input.id == message_id
                && matches!(input.chat_message(), Some(chat_record::Message::User(_)))
        };
        if let Some(position) = self.local.iter().position(queued) {
            self.local.remove(position);
            return Ok(true);
        }
        match &self.inbox {
            Some(inbox) if !self.handed_inbox.iter().any(|id| id == message_id) => {
                inbox.withdraw(&self.session_id, message_id).await
            }
            _ => Ok(false),
        }
    }
}

/// Follow-ups and the rest, each in arrival order.
fn split(
    inputs: impl Iterator<Item = AgentMessage>,
) -> (VecDeque<AgentMessage>, Vec<AgentMessage>) {
    let (follow_ups, steering): (Vec<_>, Vec<_>) = inputs.partition(|input| input.follow_up);
    (follow_ups.into(), steering)
}
