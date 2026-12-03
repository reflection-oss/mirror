use assert_matches::assert_matches;
use pretty_assertions::assert_eq;

use super::*;

#[test]
fn translates_task_updates_to_runtime_deltas() {
    let started_at = std::time::UNIX_EPOCH + std::time::Duration::from_secs(12);
    let ended_at = started_at + std::time::Duration::from_secs(3);

    let responses = service_responses(ReactServiceEvent::TaskUpdated(TaskInfo {
        id: "1234".to_string(),
        tool_name: "bash".to_string(),
        call_id: Some("call-1".into()),
        display: Some("working".to_string()),
        status: RuntimeTaskStatus::Succeeded,
        started_at,
        ended_at: Some(ended_at),
        detached: true,
    }));

    assert_matches!(
        responses.as_slice(),
        [SessionMessage {
            payload: Some(session_message::Payload::RuntimeDelta(RuntimeDelta {
                payload: Some(runtime_delta::Payload::TaskUpdate(TaskUpdate {
                    id,
                    tool_name,
                    status,
                    detached: true,
                    supports_background_task: true,
                    call_id: Some(call),
                    ..
                })),
                ..
            })),
            ..
        }] if call == "call-1" && id == "1234"
            && tool_name == "bash"
            && *status == ProtocolTaskStatus::Succeeded as i32
    );
}

#[test]
fn child_entries_hide_configuration() {
    let mut entry = AgentMessage {
        inference: Some(InferenceConfig::default()),
        payload: Some(agent_message::Payload::ContextWindow(
            mirror_protocol::ContextWindowRecord {
                system_prompt: "synthetic-secret".into(),
                ..Default::default()
            },
        )),
        ..Default::default()
    };
    redact_child_entry(&mut entry);
    assert_eq!(entry.inference, None);
    assert_matches!(entry.payload, Some(agent_message::Payload::ContextWindow(window))
        if window.system_prompt.is_empty());
}

#[test]
fn preserves_task_timestamps_before_the_unix_epoch() {
    let update = TaskUpdate::from(TaskInfo {
        id: "1234".to_string(),
        tool_name: "bash".to_string(),
        call_id: Some("call-1".into()),
        display: None,
        status: RuntimeTaskStatus::Running,
        started_at: std::time::UNIX_EPOCH - std::time::Duration::from_secs(1),
        ended_at: None,
        detached: false,
    });

    assert_eq!(
        update.started_at,
        Some(prost_types::Timestamp {
            seconds: -1,
            nanos: 0,
        })
    );
}
