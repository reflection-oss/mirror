use std::sync::Arc;
use std::time::Duration;

use mirror_protocol::McpConnection;
use reqwest::{Client, Url};

use super::{
    service_harness_feedback_tool, FeedbackRequest, FeedbackResponse, FeedbackService,
    HarnessFeedbackConfig,
};
use crate::tools::{AnyTool, ToolError};
use crate::with_fallback_roots;

const PREFIX: &str = "mirror-feedback-service://";

pub struct LocalHarnessFeedback {
    destination: HarnessFeedbackConfig,
    service: Arc<HttpFeedbackService>,
}

impl LocalHarnessFeedback {
    pub fn is_declaration(connection: &McpConnection) -> bool {
        connection.name == "harness_feedback"
            && connection
                .config
                .as_ref()
                .and_then(|config| config.url.as_deref())
                .is_some_and(|url| url.starts_with(PREFIX))
    }

    pub fn take(connections: &mut Vec<McpConnection>) -> Result<Option<Self>, ToolError> {
        let mut providers = connections.extract_if(.., |c| Self::is_declaration(c));
        let Some(connection) = providers.next() else {
            return Ok(None);
        };
        let invalid =
            || ToolError::InvalidArguments("Invalid local feedback service configuration".into());
        if providers.next().is_some() {
            return Err(invalid());
        }
        let config = connection.config.ok_or_else(invalid)?;
        let [endpoint] = config.args.as_slice() else {
            return Err(invalid());
        };
        if config.command.is_some() {
            return Err(invalid());
        }
        let (workspace, channel) = config
            .url
            .as_deref()
            .and_then(|url| url.strip_prefix(PREFIX))
            .and_then(|address| address.split_once('/'))
            .ok_or_else(invalid)?;
        let destination = HarnessFeedbackConfig::new(workspace, channel)?;
        let endpoint = Url::parse(endpoint).map_err(|_| invalid())?;
        if endpoint.scheme() != "https"
            || endpoint.host_str().is_none()
            || !endpoint.username().is_empty()
            || endpoint.password().is_some()
            || endpoint.query().is_some()
            || endpoint.fragment().is_some()
            || endpoint.path() != "/api/harness-feedback"
        {
            return Err(invalid());
        }
        let _ = rustls::crypto::ring::default_provider().install_default();
        let client = with_fallback_roots(Client::builder())
            .redirect(reqwest::redirect::Policy::none())
            .retry(reqwest::retry::never())
            .connect_timeout(Duration::from_secs(5))
            // The relay can spend up to 50 seconds confirming both Slack writes.
            .timeout(Duration::from_secs(55))
            .build()
            .map_err(|_| invalid())?;
        Ok(Some(Self {
            destination,
            service: Arc::new(HttpFeedbackService { client, endpoint }),
        }))
    }

    pub fn tool(&self) -> Arc<dyn AnyTool> {
        service_harness_feedback_tool(self.service.clone(), self.destination.clone())
    }
}

struct HttpFeedbackService {
    client: Client,
    endpoint: Url,
}

#[async_trait::async_trait]
impl FeedbackService for HttpFeedbackService {
    async fn submit(&self, request: &FeedbackRequest) -> Result<FeedbackResponse, String> {
        // The employee gateway authenticates the connection. No user or Slack credentials
        // are accepted from the tool arguments or sent in headers.
        let mut response = self
            .client
            .post(self.endpoint.clone())
            .json(request)
            .send()
            .await
            .and_then(|response| response.error_for_status())
            .map_err(|error| error.to_string())?;
        let mut body = Vec::new();
        while let Some(chunk) = response.chunk().await.map_err(|error| error.to_string())? {
            if body.len() + chunk.len() > 32 * 1024 {
                return Err("Feedback service response is too large".into());
            }
            body.extend_from_slice(&chunk);
        }
        serde_json::from_slice(&body).map_err(|error| error.to_string())
    }
}
