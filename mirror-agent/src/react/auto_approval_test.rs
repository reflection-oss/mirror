use mirror_protocol::agent_message;
use mirror_protocol::chat_record;
use mirror_protocol::AgentMessage;
use mirror_protocol::AssistantMessage;
use mirror_protocol::ChatRecord;
use mirror_protocol::FunctionCall;
use mirror_protocol::InferenceConfig;
use mirror_protocol::ToolCall;
use mirror_protocol::ToolMessage;
use mirror_protocol::UserMessage;
use pretty_assertions::assert_eq;

use super::*;

fn chat(message: chat_record::Message) -> AgentMessage {
    AgentMessage {
        payload: Some(agent_message::Payload::Chat(ChatRecord {
            message: Some(message),
            success: true,
            ..ChatRecord::default()
        })),
        ..AgentMessage::default()
    }
}

fn call(name: &str, arguments: &str) -> ToolCall {
    call_with_id("call", name, arguments)
}

fn call_with_id(id: &str, name: &str, arguments: &str) -> ToolCall {
    ToolCall {
        id: id.to_string(),
        r#type: "function".to_string(),
        function: Some(FunctionCall {
            name: name.to_string(),
            arguments: arguments.to_string(),
        }),
        ..ToolCall::default()
    }
}

fn prompt(request: &CompletionRequest) -> &str {
    match &request.messages[1] {
        chat_record::Message::User(user) => &user.content,
        other => panic!("expected the transcript, got {other:?}"),
    }
}

#[test]
fn parse_verdict_reads_the_decision_and_fails_closed() {
    assert_eq!(parse_verdict(r#"{"decision": "allow"}"#), Verdict::Allow);
    assert_eq!(
        parse_verdict("```json\n{\"decision\":\"block\"}\n```"),
        Verdict::Block
    );
    assert_eq!(parse_verdict("allow"), Verdict::Unavailable);
    assert_eq!(
        parse_verdict(r#"{"decision": "maybe"}"#),
        Verdict::Unavailable
    );
}

#[test]
fn denial_limits_escalate_after_three_in_a_row() {
    let mut limits = DenialLimits::default();

    let denials = [limits.deny(), limits.deny(), limits.deny(), limits.deny()];
    limits.allowed();

    assert_eq!(denials, [true, true, true, false]);
    assert!(limits.deny());
}

#[test]
fn denial_limits_escalate_after_twenty_in_a_session() {
    let mut limits = DenialLimits::default();
    for _ in 0..20 {
        assert!(limits.deny());
        limits.allowed();
    }

    assert!(!limits.deny());
}

#[test]
fn request_shows_the_user_actions_and_outputs_but_not_the_agent_reasoning() {
    let entries = [
        chat(chat_record::Message::User(UserMessage {
            parts: Vec::new(),
            content: "tidy the build cache".to_string(),
            checkpoint: None,
            images: Vec::new(),
            documents: Vec::new(),
        })),
        chat(chat_record::Message::Assistant(AssistantMessage {
            content: Some("I will look first".to_string()),
            reasoning_content: Some("private chain of thought".to_string()),
            tool_calls: vec![call("bash", r#"{"command":"du -sh .cache"}"#)],
            ..AssistantMessage::default()
        })),
        chat(chat_record::Message::Tool(ToolMessage {
            tool_call_id: "call".to_string(),
            content: "x".repeat(5_000),
            name: Some("bash".to_string()),
        })),
    ];

    let request = request(
        InferenceConfig::default(),
        &entries,
        &call("bash", r#"{"command":"rm -rf .cache"}"#),
    );
    let prompt = prompt(&request);

    assert!(prompt.contains("<user>tidy the build cache</user>"));
    assert!(
        prompt.contains(r#"<earlier_action>bash: {"command":"du -sh .cache"}</earlier_action>"#)
    );
    assert!(prompt.contains(&format!(
        "<tool_output>{}…</tool_output>",
        "x".repeat(2_000)
    )));
    assert!(prompt.contains(
        r#"<action_under_review>bash: {"command":"rm -rf .cache"}</action_under_review>"#
    ));
    assert!(!prompt.contains("I will look first"));
    assert!(!prompt.contains("private chain of thought"));
}

fn session(api: ModelApi, base_url: Option<&str>) -> ModelProviderConfig {
    ModelProviderConfig {
        api,
        model: "session-model".to_string(),
        context_window: None,
        api_key: Some("synthetic-test-key".to_string()),
        base_url: base_url.map(str::to_string),
        auth_path: None,
        prompt_cache_key: "session".to_string(),
        request_timeout: None,
        managed_reference: None,
    }
}

fn classifier(session: &ModelProviderConfig) -> (Option<String>, String, Option<String>) {
    let inference = inference(session);
    (inference.api, inference.model, inference.base_url)
}

#[test]
fn inference_runs_the_check_on_the_session_provider() {
    assert_eq!(
        [
            classifier(&session(ModelApi::Reflection, None)),
            classifier(&session(
                ModelApi::AnthropicMessages,
                Some("https://anthropic.example")
            )),
            classifier(&session(ModelApi::Responses, None)),
            classifier(&session(ModelApi::CodexResponses, None)),
        ],
        [
            (
                Some("reflection".to_string()),
                "Beam-1.0-501B-A23B".to_string(),
                None
            ),
            (
                Some("anthropic-messages".to_string()),
                "claude-sonnet-5-5".to_string(),
                Some("https://anthropic.example".to_string())
            ),
            (
                Some("openai-responses".to_string()),
                "gpt-6.1-terra".to_string(),
                None
            ),
            (
                Some("openai-codex-responses".to_string()),
                "gpt-5.6-terra".to_string(),
                None
            ),
        ]
    );
}

#[test]
fn inference_falls_back_to_beam_for_other_providers() {
    assert_eq!(
        classifier(&session(
            ModelApi::ChatCompletions,
            Some("https://openrouter.example")
        )),
        (
            Some("reflection".to_string()),
            "Beam-1.0-501B-A23B".to_string(),
            None
        )
    );
}

#[test]
fn request_runs_the_check_at_low_effort_without_tools() {
    let request = request(
        inference(&session(ModelApi::AnthropicMessages, None)),
        &[],
        &call("bash", "{}"),
    );

    assert_eq!(
        request.inference,
        Some(InferenceConfig {
            model: "claude-sonnet-5-5".to_string(),
            api: Some("anthropic-messages".to_string()),
            reasoning_effort: Some("low".to_string()),
            ..InferenceConfig::default()
        })
    );
    assert!(request.tools.is_empty());
}

#[test]
fn request_drops_old_tool_output_before_user_messages_when_too_long() {
    let mut entries = vec![chat(chat_record::Message::User(UserMessage {
        parts: Vec::new(),
        content: "first request".to_string(),
        checkpoint: None,
        images: Vec::new(),
        documents: Vec::new(),
    }))];
    for _ in 0..100 {
        entries.push(chat(chat_record::Message::Tool(ToolMessage {
            tool_call_id: "call".to_string(),
            content: "y".repeat(2_000),
            name: None,
        })));
    }

    let request = request(InferenceConfig::default(), &entries, &call("bash", "{}"));
    let prompt = prompt(&request);

    assert!(prompt.contains("<user>first request</user>"));
    assert!(prompt.len() < 130_000);
}

#[test]
fn request_lists_only_earlier_actions_that_already_ran() {
    let entries = [
        chat(chat_record::Message::Assistant(AssistantMessage {
            tool_calls: vec![call_with_id("ran", "bash", r#"{"command":"ls"}"#)],
            ..AssistantMessage::default()
        })),
        chat(chat_record::Message::Tool(ToolMessage {
            tool_call_id: "ran".to_string(),
            content: "README.md".to_string(),
            name: None,
        })),
        chat(chat_record::Message::Assistant(AssistantMessage {
            tool_calls: vec![
                call_with_id("review", "bash", r#"{"command":"touch a"}"#),
                call_with_id("sibling", "bash", r#"{"command":"touch b"}"#),
            ],
            ..AssistantMessage::default()
        })),
    ];

    let request = request(
        InferenceConfig::default(),
        &entries,
        &call_with_id("review", "bash", r#"{"command":"touch a"}"#),
    );
    let prompt = prompt(&request);

    assert!(prompt.contains(r#"<earlier_action>bash: {"command":"ls"}</earlier_action>"#));
    assert!(!prompt.contains(r#"<earlier_action>bash: {"command":"touch a"}"#));
    assert!(!prompt.contains("touch b"));
}
