//! One user-controlled objective per conversation. Only worker records restore authority to continue.

use crate::react::{ContextHooks, ReactContext, ReactContextError, TurnEnd};
use crate::tools::{Tool, ToolError, ToolOutput};
use crate::{AgentEvent, ExecutionContext};
use futures_util::future::BoxFuture;
use mirror_protocol::{agent_message, AgentMessage, ExtensionRecord, LogRecord, UserMessage};
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use tokio::sync::watch;

pub const TOOL: &str = "update_goals";
pub(crate) const EXTENSION: &str = "mirror.goal";
const MAX_BYTES: usize = 4096;
pub(crate) const MAX_TURNS: u32 = 8;

pub(crate) const INPUT: &str = "mirror.goal.input";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Status {
    Active,
    Paused,
    Complete,
    Blocked,
}

#[derive(Clone, Debug)]
pub(crate) struct Goal {
    pub session_id: String,
    pub objective: String,
    pub status: Status,
    pub reason: String,
    pub turns: u32,
}

fn text<'a>(record: &'a ExtensionRecord, name: &str) -> Option<&'a str> {
    match record.data.as_ref()?.fields.get(name)?.kind.as_ref()? {
        prost_types::value::Kind::StringValue(text) => Some(text),
        _ => None,
    }
}

fn unpack(record: &ExtensionRecord) -> Option<Goal> {
    let turns = match record.data.as_ref()?.fields.get("turns")?.kind.as_ref()? {
        prost_types::value::Kind::NumberValue(n)
            if (0.0..=f64::from(MAX_TURNS)).contains(n) && n.fract() == 0.0 =>
        {
            *n as u32
        }
        _ => return None,
    };
    Some(Goal {
        session_id: text(record, "sessionId")?.into(),
        objective: text(record, "objective")?.into(),
        reason: text(record, "reason")?.into(),
        turns,
        status: match text(record, "status")? {
            "Active" => Status::Active,
            "Paused" => Status::Paused,
            "Blocked" => Status::Blocked,
            "Complete" => Status::Complete,
            _ => return None,
        },
    })
}

fn extension<'a>(entry: &'a AgentMessage, name: &str) -> Option<&'a ExtensionRecord> {
    match &entry.payload {
        Some(agent_message::Payload::Extension(r)) if r.extension == name => Some(r),
        _ => None,
    }
}

pub(crate) fn input(entry: &AgentMessage) -> Option<&ExtensionRecord> {
    extension(entry, INPUT)
}

pub(crate) fn validate(record: &ExtensionRecord) -> Result<(), &'static str> {
    if record.model_message.is_some() || record.survives_compaction {
        return Err("Goal input cannot supply model messages or snapshots.");
    }
    let fields = record.data.as_ref().map_or(0, |data| data.fields.len());
    match record.kind.as_str() {
        "set"
            if fields == 1
                && text(record, "objective")
                    .is_some_and(|s| !s.trim().is_empty() && s.len() <= MAX_BYTES) =>
        {
            Ok(())
        }
        "pause" | "resume" | "clear" if fields == 0 => Ok(()),
        _ => Err("Invalid goal input."),
    }
}

/// The newest retained snapshot wins, including a clear or a snapshot owned by a different session.
fn latest_snapshot(mut entries: &[AgentMessage]) -> Option<(&AgentMessage, &ExtensionRecord)> {
    'window: loop {
        for entry in entries.iter().rev() {
            match &entry.payload {
                Some(agent_message::Payload::Extension(record))
                    if record.extension == EXTENSION
                        && record.kind == "snapshot"
                        && record.survives_compaction =>
                {
                    return Some((entry, record));
                }
                Some(agent_message::Payload::ContextWindow(window)) => {
                    entries = &window.compaction.as_ref()?.recent;
                    continue 'window;
                }
                _ => {}
            }
        }
        return None;
    }
}

pub(crate) fn committed(entries: &[AgentMessage], session: &str) -> Option<Option<Goal>> {
    let (_, record) = latest_snapshot(entries)?;
    Some(unpack(record).filter(|goal| goal.session_id == session))
}

pub(crate) fn restore(entries: &[AgentMessage], session: &str) -> Option<Goal> {
    committed(entries, session).flatten()
}

pub(crate) fn active(context: &ReactContext, enabled: bool) -> Option<Goal> {
    if !enabled {
        return None;
    }
    restore(context.entries(), context.session_id()).filter(|goal| goal.status == Status::Active)
}

pub(crate) async fn pause(
    context: &mut ReactContext,
    enabled: bool,
    reason: &str,
) -> Result<bool, ReactContextError> {
    let Some(mut goal) = active(context, enabled) else {
        return Ok(false);
    };
    goal.status = Status::Paused;
    goal.reason = reason.into();
    context
        .push(AgentEvent::Entries(vec![snapshot(Some(&goal))]))
        .await?;
    Ok(true)
}

fn command(
    current: Option<&Goal>,
    record: &ExtensionRecord,
    session: &str,
) -> Result<Option<Goal>, &'static str> {
    match record.kind.as_str() {
        "set" => Ok(Some(Goal {
            session_id: session.into(),
            objective: text(record, "objective")
                .ok_or("Missing goal objective.")?
                .trim()
                .into(),
            status: Status::Active,
            reason: String::new(),
            turns: 1,
        })),
        "clear" => Ok(None),
        "pause" | "resume" => {
            let mut goal = current.cloned().ok_or("No goal set.")?;
            match (record.kind.as_str(), goal.status) {
                ("pause", Status::Active) => goal.status = Status::Paused,
                ("resume", Status::Paused | Status::Blocked) => {
                    goal.status = Status::Active;
                    goal.turns = 1;
                }
                _ => return Err("The goal is not in a state that permits that command."),
            }
            goal.reason.clear();
            Ok(Some(goal))
        }
        _ => Err("Unknown goal control."),
    }
}

fn log(text: String) -> AgentMessage {
    AgentMessage {
        id: uuid::Uuid::new_v4().to_string(),
        payload: Some(agent_message::Payload::Log(LogRecord {
            level: "info".into(),
            text,
        })),
        ..Default::default()
    }
}

pub(crate) fn snapshot(goal: Option<&Goal>) -> AgentMessage {
    let data = goal.map(|g| prost_types::Struct {
        fields: [
            ("sessionId".into(), g.session_id.as_str().into()),
            ("objective".into(), g.objective.as_str().into()),
            ("status".into(), format!("{:?}", g.status).into()),
            ("turns".into(), g.turns.into()),
            ("reason".into(), g.reason.as_str().into()),
        ]
        .into(),
    });
    AgentMessage {
        payload: Some(agent_message::Payload::Extension(ExtensionRecord {
            extension: EXTENSION.into(),
            kind: "snapshot".into(),
            survives_compaction: true,
            data,
            ..Default::default()
        })),
        ..Default::default()
    }
}

fn prompt(goal: &Goal, kind: &str) -> AgentMessage {
    let content = format!(
        "Continue toward this goal: {}\nUse update_goals with evidence when verified complete, \
         or the reason if blocked. Ending a turn does not complete the goal.",
        goal.objective
    );
    AgentMessage {
        payload: Some(agent_message::Payload::Extension(ExtensionRecord {
            extension: EXTENSION.into(),
            kind: kind.into(),
            model_message: Some(UserMessage {
                content,
                ..Default::default()
            }),
            ..Default::default()
        })),
        ..Default::default()
    }
}

/// The session's goal hooks and model tool share the last goal restored from the trace.
#[derive(Clone)]
pub struct Goals {
    session: String,
    goal: watch::Sender<Option<Goal>>,
}

impl Goals {
    pub fn new(session: &str) -> Self {
        Self {
            session: session.into(),
            goal: watch::channel(None).0,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Verdict {
    Complete,
    Blocked,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct Report {
    pub status: Verdict,
    pub reason: String,
}

impl Tool for Goals {
    type Args = Report;
    fn name(&self) -> &str {
        TOOL
    }
    fn description(&self) -> &str {
        "Stop the active goal. Report concrete evidence of completion or why progress requires user input."
    }
    fn parameters(&self) -> Map<String, Value> {
        Map::from_iter([
            ("type".into(), json!("object")),
            (
                "properties".into(),
                json!({"status":{"type":"string","enum":["complete","blocked"]},"reason":{"type":"string"}}),
            ),
            ("required".into(), json!(["status", "reason"])),
            ("additionalProperties".into(), json!(false)),
        ])
    }
    fn supports_remote(&self) -> bool {
        true
    }
    async fn run_remote(
        &self,
        args: Report,
        context: &ExecutionContext,
        _remote: &crate::tools::RemoteToolExecutor,
    ) -> Result<ToolOutput, ToolError> {
        // Goal reports belong to the session, not the remote workspace.
        self.run(args, context).await
    }
    async fn run(&self, args: Report, context: &ExecutionContext) -> Result<ToolOutput, ToolError> {
        if context.model_tool_call_id().is_none() {
            return Err(ToolError::InvalidArguments(
                "Only a model turn can report a goal outcome.".into(),
            ));
        }
        if args.reason.trim().is_empty() || args.reason.len() > MAX_BYTES {
            return Err(ToolError::InvalidArguments(
                "A nonempty reason of at most 4096 bytes is required.".into(),
            ));
        }
        let status = match args.status {
            Verdict::Complete => Status::Complete,
            Verdict::Blocked => Status::Blocked,
        };
        if context.session_id() != Some(&self.session)
            || !self.goal.send_if_modified(|current| {
                let Some(goal) = current.as_mut().filter(|g| g.status == Status::Active) else {
                    return false;
                };
                goal.status = status;
                goal.reason.clone_from(&args.reason);
                true
            })
        {
            return Err(ToolError::InvalidArguments("No active goal.".into()));
        }
        Ok(ToolOutput::success(format!(
            "Goal {status:?}: {}",
            args.reason
        )))
    }
}

/// User controls take precedence over a continuation queued at the end of the last turn.
pub(crate) fn discard_superseded(pending: &mut Vec<AgentMessage>, context: &ReactContext) {
    let superseded = pending
        .iter()
        .filter_map(input)
        .any(|r| matches!(r.kind.as_str(), "set" | "pause" | "clear"));
    pending.retain(|entry| {
        extension(entry, EXTENSION).is_none_or(|r| r.kind != "continue")
            || (!superseded
                && restore(context.entries(), context.session_id()).is_some_and(|g| {
                    g.status == Status::Active && prompt(&g, "continue").payload == entry.payload
                }))
    });
}

pub(crate) fn may_steer(entry: &AgentMessage) -> bool {
    input(entry).is_some_and(|r| matches!(r.kind.as_str(), "set" | "resume"))
}

impl ContextHooks for Goals {
    fn extension(&self) -> Option<&str> {
        Some(EXTENSION)
    }

    fn hydrate(&self, history: &[AgentMessage]) {
        self.goal.send_replace(restore(history, &self.session));
    }

    fn on_tool_replies<'a>(
        &'a self,
        _history: &'a [AgentMessage],
        replies: &'a [AgentMessage],
    ) -> BoxFuture<'a, Vec<AgentMessage>> {
        Box::pin(async move {
            if replies.iter().any(|entry| matches!(&entry.payload, Some(agent_message::Payload::Chat(chat)) if chat.success && matches!(&chat.message, Some(mirror_protocol::chat_record::Message::Tool(reply)) if reply.name.as_deref() == Some(TOOL)))) {
                return self.goal.borrow().as_ref().map(|goal| snapshot(Some(goal))).into_iter().collect();
            }
            Vec::new()
        })
    }

    fn on_input<'a>(
        &'a self,
        history: &'a [AgentMessage],
        entries: &'a [AgentMessage],
    ) -> BoxFuture<'a, Vec<AgentMessage>> {
        Box::pin(async move {
            let session = self.session.as_str();
            let window = entries
                .iter()
                .any(|e| matches!(e.payload, Some(agent_message::Payload::ContextWindow(_))));
            if window || latest_snapshot(entries).is_some() {
                self.hydrate(history);
            }
            let mut records = Vec::new();
            let mut controls = entries.iter().filter_map(input).peekable();
            if controls.peek().is_some() {
                let mut goal = restore(history, session);
                for control in controls {
                    records.push(match command(goal.as_ref(), control, session) {
                        Ok(next) => {
                            goal = next;
                            snapshot(goal.as_ref())
                        }
                        Err(reason) => log(reason.into()),
                    });
                }
                if latest_snapshot(&records).is_some() {
                    self.hydrate(&records);
                    if let Some(goal) = goal.filter(|g| g.status == Status::Active) {
                        records.push(prompt(&goal, "steer"));
                    }
                    return records;
                }
            }
            if window {
                if let Some(goal) = restore(entries, session).filter(|g| g.status == Status::Active)
                {
                    records.push(prompt(&goal, "steer"));
                }
            }
            records
        })
    }

    fn on_turn_end<'a>(
        &'a self,
        history: &'a [AgentMessage],
        turn: TurnEnd<'a>,
    ) -> BoxFuture<'a, Vec<AgentMessage>> {
        Box::pin(async move {
            let Some(goal) = restore(history, &self.session).filter(|g| g.status == Status::Active)
            else {
                return Vec::new();
            };
            let execution = turn.execution;
            let stop = if goal.turns >= MAX_TURNS {
                Some("Goal turn limit reached.")
            } else if !execution.tool_enabled(TOOL) {
                Some("Goal tool disabled.")
            } else if !execution
                .tasks()
                .list()
                .await
                .is_ok_and(|tasks| tasks.is_empty())
            {
                Some("Background task pending; resume when ready.")
            } else {
                None
            };
            match stop {
                Some(reason) => vec![snapshot(Some(&Goal {
                    status: Status::Paused,
                    reason: reason.into(),
                    ..goal
                }))],
                None => {
                    let next = Goal {
                        turns: goal.turns + 1,
                        ..goal
                    };
                    vec![snapshot(Some(&next)), prompt(&next, "continue")]
                }
            }
        })
    }
}
