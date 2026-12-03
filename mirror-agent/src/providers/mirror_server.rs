//! Native inference through a Mirror server on the execution host's tailnet.

use super::{CompletionRequest, Llm, LlmError, StreamEvent};
use async_stream::try_stream;
use eventsource_stream::Eventsource;
use futures_core::Stream;
use futures_util::StreamExt;
use reqwest::Client;

pub(super) struct MirrorServer {
    pub(super) client: Client,
    pub(super) base_url: String,
    pub(super) model: String,
}

impl Llm for MirrorServer {
    fn model(&self) -> &str {
        &self.model
    }

    fn stream(
        &self,
        mut request: CompletionRequest,
    ) -> impl Stream<Item = Result<StreamEvent, LlmError>> {
        try_stream! {
            let inference = request.inference.get_or_insert_with(Default::default);
            inference.model.clone_from(&self.model);
            inference.api = None;
            inference.base_url = None;
            inference.context_window = None;
            request.metadata = None;
            let response = self.client.post(format!("{}/inference", self.base_url)).json(&request).send().await
                .map_err(|_| LlmError::Request("Mirror inference unavailable".into()))?;
            if !response.status().is_success() {
                Err(LlmError::Request(format!("Mirror inference: HTTP {}", response.status())))?;
            }
            let mut events = response.bytes_stream().eventsource();
            while let Some(frame) = events.next().await {
                let frame = frame.map_err(|_| LlmError::Request("Mirror inference stream interrupted".into()))?;
                if frame.event == "error" {
                    Err(match frame.data.as_str() {
                        "context_overflow" => LlmError::ContextOverflow("Mirror model context exceeded".into()),
                        "format" => LlmError::Format("Mirror model rejected the conversation".into()),
                        _ => LlmError::Request("Mirror model request failed".into()),
                    })?;
                }
                let event = serde_json::from_str(&frame.data).map_err(|_| LlmError::Request("invalid Mirror inference event".into()))?;
                let done = matches!(event, StreamEvent::Final(_));
                yield event;
                if done { return; }
            }
            Err(LlmError::Request("Mirror inference ended without a completion".into()))?;
        }
    }
}
