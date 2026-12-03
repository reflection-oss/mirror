//! Display-only projections of immutable tool results.

use std::collections::HashSet;

use mirror_protocol::daemon::{BatchGetDiffsRequest, BatchGetDiffsResponse, MessageDiff};
use mirror_protocol::{agent_message, chat_record, AgentMessage};
use prost::Message;
use tonic::Status;

fn is_diff(chat: &mirror_protocol::ChatRecord) -> bool {
    chat.success
        && matches!(chat.message, Some(chat_record::Message::Tool(_)))
        && chat.display.as_deref().is_some_and(|patch| {
            patch
                .split(['\r', '\n'])
                .any(|line| line.starts_with("@@ "))
        })
}

/// Strip diff payloads from a response copy without modifying the canonical transcript.
pub fn omit(messages: &mut [AgentMessage]) -> Vec<String> {
    let mut omitted = Vec::new();
    for entry in messages {
        let Some(agent_message::Payload::Chat(chat)) = &mut entry.payload else {
            continue;
        };
        if is_diff(chat)
            && entry
                .metadata
                .as_ref()
                .and_then(|m| m.exit_code)
                .unwrap_or(0)
                == 0
            && !entry.id.is_empty()
            && entry.sequence.is_some_and(|seq| seq > 0 && seq < u64::MAX)
        {
            chat.display = None;
            if let Some(chat_record::Message::Tool(tool)) = &mut chat.message {
                tool.content.clear();
            }
            omitted.push(entry.id.clone());
        }
        if let Some(chat_record::Message::Assistant(assistant)) = &mut chat.message {
            for call in &mut assistant.tool_calls {
                let Some(function) = &mut call.function else {
                    continue;
                };
                if matches!(function.name.as_str(), "edit" | "write" | "apply_patch") {
                    // Call and result can be on different pages. Retain only the filename hint.
                    let args = serde_json::from_str::<serde_json::Value>(&function.arguments).ok();
                    let path = args
                        .as_ref()
                        .and_then(|v| v.get("file_path").or_else(|| v.get("path")))
                        .and_then(|p| p.as_str())
                        .filter(|p| p.len() <= 4096);
                    function.arguments = path
                        .map(|p| serde_json::json!({"file_path":p}).to_string())
                        .unwrap_or_default();
                    call.provider_fields = None;
                }
            }
        }
    }
    omitted
}

/// Validate selectors before issuing storage reads.
pub fn validate(request: &BatchGetDiffsRequest) -> Result<(), Status> {
    let mut seen = HashSet::new();
    if request.session_id.is_empty()
        || !(1..=32).contains(&request.sequences.len())
        || !request
            .sequences
            .iter()
            .all(|&seq| seq > 0 && seq < u64::MAX && seen.insert(seq))
    {
        return Err(Status::invalid_argument(
            "expected a session and 1–32 distinct diff sequences",
        ));
    }
    Ok(())
}

/// Collect only exact, successful patches inside the history RPC frame budget.
#[derive(Default)]
pub struct DiffBatch {
    response: BatchGetDiffsResponse,
}

impl DiffBatch {
    pub fn push(&mut self, sequence: u64, entries: Vec<AgentMessage>) -> Result<(), Status> {
        for entry in entries {
            if entry.sequence != Some(sequence) {
                continue;
            }
            let Some(agent_message::Payload::Chat(chat)) = entry.payload else {
                continue;
            };
            if !is_diff(&chat) {
                continue;
            }
            self.response.diffs.push(MessageDiff {
                sequence,
                message_id: entry.id,
                patch: chat.display.unwrap_or_default(),
            });
            if self.response.encoded_len() > 10 * 1024 * 1024 {
                return Err(Status::resource_exhausted("diff batch exceeds 10 MiB"));
            }
        }
        Ok(())
    }
    pub fn finish(self) -> BatchGetDiffsResponse {
        self.response
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mirror_protocol::{AssistantMessage, ChatRecord, FunctionCall, ToolCall, ToolMessage};
    use pretty_assertions::assert_eq;

    fn tool(sequence: u64, name: &str, content: &str, display: Option<String>) -> AgentMessage {
        AgentMessage {
            id: format!("entry-{sequence}"),
            sequence: Some(sequence),
            payload: Some(agent_message::Payload::Chat(ChatRecord {
                message: Some(chat_record::Message::Tool(ToolMessage {
                    name: Some(name.into()),
                    content: content.into(),
                    tool_call_id: "fixture".into(),
                })),
                display,
                success: true,
                ..Default::default()
            })),
            ..Default::default()
        }
    }

    #[test]
    fn shallow_wire_page_keeps_reads_and_hydrates_only_requested_patches() {
        let patch = format!("@@ -1 +1 @@\n-old\n+{}", "x".repeat(128 * 1024));
        let edit = tool(2, "edit", "ok", Some(patch.clone()));
        let read = tool(3, "read", "ordinary read output", None);
        let call = AgentMessage {payload: Some(agent_message::Payload::Chat(ChatRecord {message: Some(chat_record::Message::Assistant(AssistantMessage {tool_calls: vec![ToolCall {function:Some(FunctionCall{name:"edit".into(),arguments:serde_json::json!({"file_path":"file.rs","old_string": "a".repeat(128*1024)}).to_string()}),..Default::default()}], ..Default::default()})),..Default::default()})), ..Default::default()};
        let mut page = mirror_protocol::daemon::GetTranscriptPageResponse {
            messages: vec![call, edit.clone(), read.clone()],
            ..Default::default()
        };
        assert!(page.encoded_len() > 256 * 1024);
        page.omitted_diff_ids = omit(&mut page.messages);
        assert!(page.encoded_len() < 1024);
        assert_eq!(page.omitted_diff_ids, ["entry-2"]);
        assert_eq!(page.messages[2], read);
        let mut selected = DiffBatch::default();
        selected.push(3, vec![read]).expect("read result");
        selected.push(2, vec![edit]).expect("selected diff");
        assert_eq!(
            selected.finish().diffs,
            [MessageDiff {
                sequence: 2,
                message_id: "entry-2".into(),
                patch
            }]
        );
    }
}
