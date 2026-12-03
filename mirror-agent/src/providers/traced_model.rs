use std::pin::Pin;
use std::time::Instant;

use super::CompletionRequest;
use super::Llm;
use super::LlmError;
use super::StreamEvent;
use futures_util::stream;
use futures_util::Stream;
use futures_util::StreamExt;
use tracing::field::Empty;
use tracing::Instrument;
use tracing::Span;

#[cfg(test)]
#[path = "traced_model_test.rs"]
mod tests;

/// Records the duration, first output and usage of a streaming completion.
pub struct TracedModel<Model> {
    inner: Model,
    session_id: String,
}

impl<Model> TracedModel<Model> {
    pub fn new(inner: Model, session_id: impl Into<String>) -> Self {
        Self {
            inner,
            session_id: session_id.into(),
        }
    }
}

impl<Model: Llm> Llm for TracedModel<Model> {
    fn model(&self) -> &str {
        self.inner.model()
    }

    fn prewarm(&self, request: CompletionRequest) {
        self.inner.prewarm(request);
    }

    fn stream(
        &self,
        request: CompletionRequest,
    ) -> impl Stream<Item = Result<StreamEvent, LlmError>> + Send {
        let requested = request
            .inference
            .as_ref()
            .map(|inference| inference.model.as_str())
            .filter(|model| !model.is_empty())
            .unwrap_or_else(|| self.inner.model());
        let span = tracing::info_span!(
            "model.completion",
            otel.kind = "client",
            session.id = self.session_id.as_str(),
            turn.id = Empty,
            gen_ai.request.model = requested,
            gen_ai.request.speed = Empty,
            openai.request.service_tier = Empty,
            first_output_ms = Empty,
            gen_ai.usage.input_tokens = Empty,
            gen_ai.usage.output_tokens = Empty,
            gen_ai.usage.cache_read.input_tokens = Empty,
            gen_ai.usage.cache_creation.input_tokens = Empty,
            outcome = Empty,
            otel.status_code = Empty,
            error.kind = Empty,
        );
        crate::record_current_turn(&span);
        record_tier(&span, &request);
        let events = span.in_scope(|| self.inner.stream(request));
        let progress = Progress {
            events: Box::pin(events),
            span,
            started: Instant::now(),
            first_output: false,
            outcome: None,
        };
        stream::unfold(progress, |mut progress| async move {
            if progress.outcome == Some(Outcome::Error) {
                return None;
            }
            let span = progress.span.clone();
            let next = progress.events.next().instrument(span).await;
            match &next {
                Some(Ok(event)) => progress.observe(event),
                Some(Err(error)) => progress.fail(error),
                None => progress.settle(Outcome::Incomplete),
            }
            next.map(|item| (item, progress))
        })
    }
}

fn record_tier(span: &Span, request: &CompletionRequest) {
    let Some(extra_body) = request
        .inference
        .as_ref()
        .and_then(|inference| inference.extra_body.as_deref())
    else {
        return;
    };
    let Ok(serde_json::Value::Object(body)) = serde_json::from_str(extra_body) else {
        return;
    };
    if let Some(speed) = body.get("speed").and_then(serde_json::Value::as_str) {
        span.record("gen_ai.request.speed", speed);
    }
    if let Some(tier) = body.get("service_tier").and_then(serde_json::Value::as_str) {
        span.record("openai.request.service_tier", tier);
    }
}

struct Progress<Events> {
    events: Pin<Box<Events>>,
    span: Span,
    started: Instant,
    first_output: bool,
    outcome: Option<Outcome>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Outcome {
    Ok,
    Error,
    Incomplete,
    Cancelled,
}

impl Outcome {
    fn name(self) -> &'static str {
        match self {
            Self::Ok => "ok",
            Self::Error => "error",
            Self::Incomplete => "incomplete",
            Self::Cancelled => "cancelled",
        }
    }
}

fn carries_output(event: &StreamEvent) -> bool {
    match event {
        StreamEvent::Content(delta) => !delta.content.is_empty(),
        StreamEvent::Reasoning(delta) => !delta.reasoning.is_empty(),
        StreamEvent::Refusal(delta) => !delta.refusal.is_empty(),
        StreamEvent::ToolCall(delta) => !delta.name.is_empty() || !delta.arguments.is_empty(),
        StreamEvent::OutputTokens(_) => false,
        StreamEvent::Final(completion) => {
            let message = &completion.message;
            [
                &message.content,
                &message.reasoning_content,
                &message.refusal,
            ]
            .into_iter()
            .flatten()
            .any(|value| !value.is_empty())
                || !message.tool_calls.is_empty()
                || !message.reasoning_details.is_empty()
        }
    }
}

impl<Events> Progress<Events> {
    fn observe(&mut self, event: &StreamEvent) {
        if !self.first_output && carries_output(event) {
            self.first_output = true;
            let elapsed = u64::try_from(self.started.elapsed().as_millis()).unwrap_or(u64::MAX);
            self.span.record("first_output_ms", elapsed);
        }
        if let StreamEvent::Final(completion) = event {
            if let Some(usage) = &completion.usage {
                self.span
                    .record("gen_ai.usage.input_tokens", usage.prompt_tokens)
                    .record("gen_ai.usage.output_tokens", usage.completion_tokens)
                    .record("gen_ai.usage.cache_read.input_tokens", usage.cached_tokens)
                    .record(
                        "gen_ai.usage.cache_creation.input_tokens",
                        usage.cache_write_tokens,
                    );
            }
            self.settle(Outcome::Ok);
        }
    }

    fn fail(&mut self, error: &LlmError) {
        if self.outcome.is_none() {
            self.span.record("otel.status_code", "ERROR");
            self.span.record("error.kind", error.kind());
        }
        self.settle(Outcome::Error);
    }

    fn settle(&mut self, outcome: Outcome) {
        if self.outcome.is_none() {
            self.outcome = Some(outcome);
            self.span.record("outcome", outcome.name());
        }
    }
}

impl<Events> Drop for Progress<Events> {
    fn drop(&mut self) {
        self.settle(Outcome::Cancelled);
    }
}
