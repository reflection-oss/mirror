use std::collections::HashMap;
use std::sync::Mutex;

use futures_util::{stream, Stream, StreamExt};
use mirror_protocol::{AssistantMessage, InferenceConfig, Usage};
use pretty_assertions::assert_eq;
use tracing::instrument::WithSubscriber;

use super::*;
use crate::providers::Completion;
use crate::test_tracing::{register_a_second_dispatcher, Recorder};

struct Scripted {
    events: Mutex<Vec<Result<StreamEvent, LlmError>>>,
}

impl Llm for Scripted {
    fn model(&self) -> &str {
        "scripted"
    }

    fn stream(
        &self,
        _request: CompletionRequest,
    ) -> impl Stream<Item = Result<StreamEvent, LlmError>> + Send {
        stream::iter(std::mem::take(&mut *self.events.lock().expect("events")))
    }
}

fn request(inference: Option<InferenceConfig>) -> CompletionRequest {
    CompletionRequest {
        metadata: None,
        messages: Vec::new(),
        tools: Vec::new(),
        max_tokens: None,
        inference,
    }
}

fn model(events: Vec<Result<StreamEvent, LlmError>>) -> TracedModel<Scripted> {
    TracedModel::new(
        Scripted {
            events: Mutex::new(events),
        },
        "session-1",
    )
}

async fn requested_fields(
    request: CompletionRequest,
    events: Vec<Result<StreamEvent, LlmError>>,
) -> HashMap<&'static str, String> {
    register_a_second_dispatcher();
    let recorder = Recorder::default();
    let model = model(events);
    let _: Vec<_> = async { model.stream(request).collect().await }
        .with_subscriber(recorder.clone())
        .await;
    recorder.fields("model.completion")
}

async fn completion_fields(
    events: Vec<Result<StreamEvent, LlmError>>,
) -> HashMap<&'static str, String> {
    requested_fields(request(None), events).await
}

#[tokio::test]
async fn completion_span_records_first_output_and_usage() {
    let fields = completion_fields(vec![
        Ok(StreamEvent::OutputTokens(3)),
        Ok(StreamEvent::Content(mirror_protocol::StreamContent {
            content: "delta".into(),
        })),
        Ok(StreamEvent::Final(Completion {
            message: AssistantMessage::default(),
            usage: Some(Usage {
                prompt_tokens: 11,
                completion_tokens: 3,
                cached_tokens: 7,
                cache_write_tokens: 2,
            }),
            truncated: false,
        })),
    ])
    .await;

    assert_eq!(fields["gen_ai.request.model"], "scripted");
    assert_eq!(fields["session.id"], "session-1");
    assert_eq!(fields["gen_ai.usage.input_tokens"], "11");
    assert_eq!(fields["gen_ai.usage.output_tokens"], "3");
    assert_eq!(fields["gen_ai.usage.cache_read.input_tokens"], "7");
    assert_eq!(fields["gen_ai.usage.cache_creation.input_tokens"], "2");
    assert_eq!(fields["outcome"], "ok");
    assert!(fields.contains_key("first_output_ms"));
}

#[tokio::test]
async fn empty_deltas_and_usage_only_finals_do_not_report_first_output() {
    let fields = completion_fields(vec![
        Ok(StreamEvent::Content(Default::default())),
        Ok(StreamEvent::Reasoning(Default::default())),
        Ok(StreamEvent::Refusal(Default::default())),
        Ok(StreamEvent::ToolCall(mirror_protocol::StreamToolCall {
            index: 2,
            ..Default::default()
        })),
        Ok(StreamEvent::OutputTokens(9)),
        Ok(StreamEvent::Final(Completion {
            message: AssistantMessage::default(),
            usage: Some(Usage::default()),
            truncated: false,
        })),
    ])
    .await;

    assert_eq!(fields["outcome"], "ok");
    assert_eq!(fields.get("first_output_ms"), None);
}

#[tokio::test]
async fn a_final_only_answer_reports_first_output() {
    let fields = completion_fields(vec![Ok(StreamEvent::Final(Completion {
        message: AssistantMessage {
            content: Some("unstreamed answer".into()),
            ..Default::default()
        },
        usage: None,
        truncated: false,
    }))])
    .await;

    assert!(fields.contains_key("first_output_ms"));
}

#[tokio::test]
async fn completion_span_records_the_tier_the_request_asked_for() {
    let fields = requested_fields(
        request(Some(InferenceConfig {
            extra_body: Some(r#"{"speed":"fast","service_tier":"priority"}"#.to_string()),
            ..InferenceConfig::default()
        })),
        vec![Ok(StreamEvent::OutputTokens(1))],
    )
    .await;

    assert_eq!(fields["gen_ai.request.speed"], "fast");
    assert_eq!(fields["openai.request.service_tier"], "priority");
}

#[tokio::test]
async fn completion_span_names_the_model_the_request_selected() {
    let fields = requested_fields(
        request(Some(InferenceConfig {
            model: "selected".to_string(),
            ..InferenceConfig::default()
        })),
        vec![Ok(StreamEvent::OutputTokens(1))],
    )
    .await;

    assert_eq!(fields["gen_ai.request.model"], "selected");
}

#[tokio::test]
async fn completion_span_records_a_failed_request() {
    let fields = completion_fields(vec![Err(LlmError::Request("rate limited".to_string()))]).await;

    assert_eq!(fields["outcome"], "error");
    assert_eq!(fields["error.kind"], "request");
    assert_eq!(fields["otel.status_code"], "ERROR");
}

#[tokio::test]
async fn completion_span_records_a_request_the_caller_abandoned() {
    register_a_second_dispatcher();
    let recorder = Recorder::default();
    let model = model(vec![
        Ok(StreamEvent::OutputTokens(1)),
        Ok(StreamEvent::OutputTokens(2)),
    ]);

    async {
        let mut stream = std::pin::pin!(model.stream(request(None)));
        stream.next().await;
    }
    .with_subscriber(recorder.clone())
    .await;

    assert_eq!(recorder.fields("model.completion")["outcome"], "cancelled");
}

#[tokio::test]
async fn completion_span_records_a_stream_without_a_final_message() {
    let fields = completion_fields(vec![Ok(StreamEvent::OutputTokens(1))]).await;

    assert_eq!(fields["outcome"], "incomplete");
    assert_eq!(fields.get("first_output_ms"), None);
}
