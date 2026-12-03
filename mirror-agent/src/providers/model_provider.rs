//! Runtime-selected model provider composition.

use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::sync::Arc;
use std::time::Duration;

use crate::providers::CompletionRequest;
use async_stream::try_stream;
use futures_core::Stream;
use futures_util::pin_mut;
use futures_util::StreamExt;
use mirror_protocol::InferenceConfig;
use reqwest::Client;
use thiserror::Error;

use super::omit_images;
use super::AnthropicMessages;
use super::AnthropicMessagesConfig;
use super::ChatCompletions;
use super::ChatCompletionsConfig;
use super::CodexResponses;
use super::CodexResponsesConfig;
use super::Gemini;
use super::LlamaCpp;
use super::Llm;
use super::LlmError;
use super::LocalRequestGuard;
use super::ModelRequestGuard;
use super::PromptCacheLifetime;
use super::Reflection;
use super::ResponsesClient;
use super::ResponsesConfig;
use super::ResponsesWebSocket;
use super::StreamEvent;

/// Immutable provider defaults shared by inference and metadata requests.
#[derive(Clone)]
pub struct ModelProvider {
    default_config: ModelProviderConfig,
    settings_directory: Option<PathBuf>,
    client: Client,
    /// Shared by every llama.cpp request so its connections are reused.
    local_client: Client,
    request_guard: Option<Arc<dyn ModelRequestGuard>>,
    responses_websocket: ResponsesWebSocket,
    vertex_tokens: super::vertex::VertexTokens,
    cache_lifetime: PromptCacheLifetime,
}

/// Configuration shared by root agents and subagents.
#[derive(Clone)]
pub struct ModelProviderConfig {
    pub api: ModelApi,
    pub model: String,
    pub context_window: Option<usize>,
    pub api_key: Option<String>,
    pub base_url: Option<String>,
    pub auth_path: Option<PathBuf>,
    pub prompt_cache_key: String,
    /// The longest one model request may take. `None` leaves it unbounded, so
    /// a long generation is never cut off and resampled; use it only where a
    /// turn deadline bounds the request instead.
    pub request_timeout: Option<Duration>,
    /// The daemon's reference to its managed llama.cpp server, which a `base_url` of
    /// `managed` selects; `None` when this worker may not use it.
    pub managed_reference: Option<String>,
}

impl std::fmt::Debug for ModelProviderConfig {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("ModelProviderConfig")
            .field("api", &self.api)
            .field("model", &self.model)
            .finish_non_exhaustive()
    }
}

/// Model providers and wire protocols supported by the Rust harness.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ModelApi {
    MirrorServer,
    CodexResponses,
    Responses,
    ChatCompletions,
    Reflection,
    /// Gemini Developer API, using Google's OpenAI-compatible endpoint.
    Gemini,
    /// Vercel AI Gateway, using its OpenAI-compatible Chat Completions endpoint.
    Vercel,
    Vertex,
    AnthropicMessages,
    ChatCompletionsNonStreaming,
    /// A loopback llama-server, either a router or one serving a single model.
    LlamaCpp,
}

/// An unsupported model protocol name.
#[derive(Debug, Error, PartialEq, Eq)]
#[error("unsupported model API {0:?}")]
pub struct ModelApiParseError(String);

pub(super) const GEMINI_BASE_URL: &str = "https://generativelanguage.googleapis.com/v1beta/openai";
pub(super) const VERCEL_BASE_URL: &str = "https://ai-gateway.vercel.sh/v1";

impl ModelProvider {
    /// Construct reusable defaults without requiring credentials or a live endpoint.
    pub async fn new(
        config: ModelProviderConfig,
        request_guard: Option<Arc<dyn ModelRequestGuard>>,
    ) -> Result<Self, LlmError> {
        if config
            .context_window
            .is_some_and(|window| window == 0 || window > usize::MAX / 100)
        {
            return Err(LlmError::Request(
                "context-window must be a positive token limit".into(),
            ));
        }
        tokio::task::spawn_blocking(move || {
            let client = super::http_client(config.request_timeout)?;
            Ok(Self {
                responses_websocket: ResponsesWebSocket::spawn(config.request_timeout)?,
                vertex_tokens: super::vertex::VertexTokens::default(),
                client,
                local_client: super::local_model_client(config.request_timeout)?,
                default_config: config,
                settings_directory: None,
                request_guard,
                cache_lifetime: PromptCacheLifetime::default(),
            })
        })
        .await
        .map_err(|error| LlmError::Request(format!("model HTTP client task failed: {error}")))?
    }

    /// Resolve model endpoint hosts with `resolver`, so a host can reach
    /// endpoints through its own relay while TLS and `Host` keep each
    /// endpoint's own name.
    pub async fn with_dns_resolver(
        mut self,
        resolver: Arc<dyn reqwest::dns::Resolve>,
    ) -> Result<Self, LlmError> {
        let timeout = self.default_config.request_timeout;
        self.client = tokio::task::spawn_blocking(move || {
            super::build_http_client(
                super::http_client_builder(timeout)
                    .redirect(reqwest::redirect::Policy::none())
                    .dns_resolver(resolver),
            )
        })
        .await
        .map_err(|error| LlmError::Request(format!("model HTTP client task failed: {error}")))??;
        Ok(self)
    }
}

pub(super) async fn settings_key(
    directory: Option<&Path>,
    file: &str,
) -> Result<Option<String>, LlmError> {
    let Some(directory) = directory else {
        return Ok(None);
    };
    match tokio::fs::read_to_string(directory.join(file)).await {
        Ok(key) if !key.trim().is_empty() => Ok(Some(key.trim().to_owned())),
        Ok(_) => Err(LlmError::Request(
            "API key missing. Connect in Settings → Providers.".into(),
        )),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(_) => Err(LlmError::Request(
            "Could not read the saved provider key.".into(),
        )),
    }
}

impl ModelProviderConfig {
    /// Resolve the same endpoint and credentials for inference and metadata.
    pub(super) async fn connection(&self) -> Result<(String, String), LlmError> {
        self.connection_with_settings(None).await
    }

    async fn connection_with_settings(
        &self,
        directory: Option<&Path>,
    ) -> Result<(String, String), LlmError> {
        let (base_env, base_default, key_env, key_file) = match self.api {
            ModelApi::MirrorServer => {
                let base = self
                    .base_url
                    .as_deref()
                    .and_then(|base| reqwest::Url::parse(base).ok())
                    .filter(|url| {
                        (url.scheme() == "https"
                            || (url.scheme() == "http"
                                && matches!(
                                    url.host_str(),
                                    Some("localhost" | "127.0.0.1" | "[::1]")
                                )))
                            && url.host_str().is_some()
                            && url.username().is_empty()
                            && url.password().is_none()
                            && url.path() == "/v1"
                            && url.query().is_none()
                            && url.fragment().is_none()
                    })
                    .ok_or_else(|| {
                        LlmError::Request(
                            "Mirror server inference requires a secure /v1 endpoint".into(),
                        )
                    })?;
                // Tailnet identity authenticates the execution host; never load a provider key.
                return Ok((base.to_string(), String::new()));
            }
            ModelApi::LlamaCpp => {
                let endpoint = crate::local_models::resolve_endpoint(
                    self.base_url.as_deref(),
                    self.managed_reference.as_deref(),
                )
                .await?;
                return Ok((endpoint, String::new()));
            }
            ModelApi::Gemini => {
                if !super::gemini::supports_developer_api_model(&self.model) {
                    return Err(LlmError::Request(
                        "unsupported Gemini model; select a model from /model gemini".into(),
                    ));
                }
                if self
                    .base_url
                    .as_deref()
                    .is_some_and(|url| url.trim_end_matches('/') != GEMINI_BASE_URL)
                {
                    return Err(LlmError::Request(
                    "gemini uses the Gemini Developer API, not Vertex AI or custom endpoints; use openai-chat-completions for a custom endpoint".into(),
                ));
                }
                let key = settings_key(directory, "gemini_api_key").await?.or_else(|| self.api_key.clone())
                .or_else(|| std::env::var("GEMINI_API_KEY").ok())
                .filter(|key| !key.trim().is_empty())
                .ok_or_else(|| LlmError::Request(
                    "set GEMINI_API_KEY from Google AI Studio and restart Mirror; use a key with paid API access".into(),
                ))?;
                return Ok((GEMINI_BASE_URL.into(), key));
            }
            ModelApi::Vercel => {
                if self
                    .base_url
                    .as_deref()
                    .is_some_and(|url| url.trim_end_matches('/') != VERCEL_BASE_URL)
                {
                    return Err(LlmError::Request(
                    "vercel uses the Vercel AI Gateway endpoint, not custom endpoints; use openai-chat-completions for a custom endpoint".into(),
                ));
                }
                let key = settings_key(directory, "vercel_api_key").await?.or_else(|| self.api_key.clone())
                .or_else(|| std::env::var("AI_GATEWAY_API_KEY").ok())
                .filter(|key| !key.trim().is_empty())
                .ok_or_else(|| LlmError::Request(
                    "set AI_GATEWAY_API_KEY to a Vercel AI Gateway API key and restart Mirror".into(),
                ))?;
                return Ok((VERCEL_BASE_URL.into(), key));
            }
            ModelApi::Vertex => {
                return super::vertex::VertexTokens::default()
                    .connection(self)
                    .await
            }
            ModelApi::CodexResponses => (
                "MIRROR_CODEX_BASE_URL",
                super::codex_responses::DEFAULT_BASE_URL,
                None,
                None,
            ),
            ModelApi::Responses => (
                "OPENAI_BASE_URL",
                "https://api.openai.com/v1",
                Some("OPENAI_API_KEY"),
                Some("openai_api_key"),
            ),
            ModelApi::ChatCompletions | ModelApi::ChatCompletionsNonStreaming => (
                "OPENROUTER_BASE_URL",
                "https://openrouter.ai/api/v1",
                Some("OPENROUTER_API_KEY"),
                Some("openrouter_api_key"),
            ),
            ModelApi::AnthropicMessages => (
                "ANTHROPIC_BASE_URL",
                "https://api.anthropic.com",
                Some("ANTHROPIC_API_KEY"),
                Some("anthropic_api_key"),
            ),
            ModelApi::Reflection => {
                return Ok((
                    super::REFLECTION_BASE_URL.into(),
                    super::reflection::reflection_key(self, directory).await?,
                ))
            }
        };
        let base_url = self
            .base_url
            .clone()
            .or_else(|| std::env::var(base_env).ok())
            .unwrap_or_else(|| base_default.into());
        if let Some(file) = key_file.filter(|_| base_url.trim_end_matches('/') == base_default) {
            if let Some(key) = settings_key(directory, file).await? {
                return Ok((base_url, key));
            }
        }
        let mut key = self
            .api_key
            .clone()
            .or_else(|| key_env.and_then(|name| std::env::var(name).ok()))
            .filter(|key| self.api != ModelApi::AnthropicMessages || !key.trim().is_empty());
        if key.is_none()
            && self.api == ModelApi::AnthropicMessages
            && base_url.trim_end_matches('/') == "https://api.anthropic.com"
        {
            if let Some(home) = std::env::var_os("HOME")
                .map(PathBuf::from)
                .filter(|home| home.is_absolute())
            {
                match tokio::fs::read_to_string(home.join(".mirror/anthropic_api_key")).await {
                    Ok(saved) if !saved.trim().is_empty() => key = Some(saved.trim().to_owned()),
                    Ok(_) => {}
                    Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
                    Err(_) => {
                        return Err(LlmError::Request(
                            "could not read saved Anthropic API key".into(),
                        ))
                    }
                }
            }
        }
        Ok((base_url, key.unwrap_or_else(|| "EMPTY".into())))
    }

    /// Whether the selected model reads images.
    ///
    /// Reflection's models read only text, on the Reflection API and under
    /// their `reflection/` name on a gateway. Any other model is assumed to
    /// read images, and its provider rejects them when it cannot.
    pub fn accepts_images(&self) -> bool {
        self.api != ModelApi::Reflection && !self.model.starts_with("reflection/")
    }

    pub fn for_inference(&self, inference: &InferenceConfig) -> Result<Self, LlmError> {
        let mut config = self.clone();
        if !inference.model.is_empty() {
            config.model = inference.model.clone();
        }
        if let Some(api) = &inference.api {
            if !api.is_empty() {
                config.api = api
                    .parse()
                    .map_err(|error: ModelApiParseError| LlmError::Request(error.to_string()))?;
            }
        }
        if let Some(effort) = &inference.reasoning_effort {
            if !config.api.accepts_reasoning_effort(effort) {
                return Err(LlmError::Request(format!(
                    "invalid reasoning effort: {effort:?} ({})",
                    config.api.reasoning_effort_expectation()
                )));
            }
        }
        if config.api != self.api {
            config.api_key = None;
            config.base_url = None;
        }
        if let Some(base_url) = &inference.base_url {
            config.base_url = (!base_url.is_empty()).then(|| base_url.clone());
        }
        if config.api == ModelApi::MirrorServer {
            if self.api != ModelApi::MirrorServer
                || config
                    .base_url
                    .as_ref()
                    .is_some_and(|url| Some(url) != self.base_url.as_ref())
            {
                return Err(LlmError::Request(
                    "restart the worker to change its inference server".into(),
                ));
            }
            config.base_url.clone_from(&self.base_url);
        }
        if config.base_url != self.base_url {
            config.api_key = None;
        }
        if config.model != self.model || config.api != self.api || config.base_url != self.base_url
        {
            config.context_window = None;
        }
        if let Some(window) = inference.context_window {
            config.context_window = Some(
                usize::try_from(window)
                    .ok()
                    .filter(|window| *window > 0 && *window <= usize::MAX / 100)
                    .ok_or_else(|| {
                        LlmError::Request("context-window must be a positive token limit".into())
                    })?,
            );
        }
        Ok(config)
    }
}

impl ModelProviderConfig {
    /// Reject a separate compaction model that would run on llama.cpp beside a llama.cpp
    /// session: the server answers only for models already loaded, and it holds the session's.
    pub fn check_compaction(&self, compaction: &ModelProviderConfig) -> Result<(), LlmError> {
        if self.api == ModelApi::LlamaCpp && compaction.api == ModelApi::LlamaCpp {
            return Err(LlmError::Request(
                "a separate compaction model cannot run on llama.cpp; choose one on another provider"
                    .into(),
            ));
        }
        Ok(())
    }
}

impl ModelProvider {
    /// Consult local desktop settings on each request, only for the original provider.
    #[must_use]
    pub fn with_settings_directory(mut self, directory: Option<PathBuf>) -> Self {
        self.settings_directory = directory;
        self
    }

    #[must_use]
    pub fn with_cache_lifetime(mut self, lifetime: PromptCacheLifetime) -> Self {
        self.cache_lifetime = lifetime;
        self
    }

    pub(super) async fn connection(
        &self,
        config: &ModelProviderConfig,
    ) -> Result<(String, String), LlmError> {
        let directory = self
            .settings_directory
            .as_deref()
            .filter(|_| config.api == self.default_config.api);
        config.connection_with_settings(directory).await
    }

    /// A client for the llama-server at `base_url`, sharing this provider's connections.
    pub(super) fn llama_cpp(&self, base_url: &str) -> Result<LlamaCpp, LlmError> {
        LlamaCpp::with_client(base_url, self.local_client.clone())
    }

    /// Wait for a local model that is still loading; any other selection is ready at once.
    pub async fn wait_until_loaded(&self, config: &ModelProviderConfig) -> Result<(), LlmError> {
        if config.api != ModelApi::LlamaCpp {
            return Ok(());
        }
        self.verify_request().await?;
        let (base_url, _) = config.connection().await?;
        self.llama_cpp(&base_url)?
            .wait_until_loaded(&config.model)
            .await
    }

    pub(super) async fn verify_request(&self) -> Result<(), LlmError> {
        if let Some(guard) = &self.request_guard {
            guard.verify().await?;
        }
        Ok(())
    }

    pub(crate) async fn verify_connection(
        &self,
        inference: &InferenceConfig,
    ) -> Result<(), LlmError> {
        self.config_for(Some(inference))?.connection().await?;
        Ok(())
    }

    pub fn default_config(&self) -> &ModelProviderConfig {
        &self.default_config
    }

    /// Resolve the runtime selection for inference and the agent's metadata cache.
    pub(crate) fn config_for(
        &self,
        inference: Option<&InferenceConfig>,
    ) -> Result<ModelProviderConfig, LlmError> {
        match inference {
            Some(inference) => self.default_config.for_inference(inference),
            None => Ok(self.default_config.clone()),
        }
    }
}

impl Llm for ModelProvider {
    fn model(&self) -> &str {
        &self.default_config.model
    }

    fn stream(
        &self,
        request: CompletionRequest,
    ) -> impl Stream<Item = Result<StreamEvent, LlmError>> {
        let config = self.config_for(request.inference.as_ref());
        let client = self.client.clone();
        let request_guard = self.request_guard.clone();
        let responses_websocket = self.responses_websocket.clone();
        let local_client = self.local_client.clone();
        let cache_lifetime = self.cache_lifetime;
        try_stream! {
            let config = config?;
            let mut request = request;
            if config.api != ModelApi::MirrorServer {
                for message in &mut request.messages {
                    if let mirror_protocol::chat_record::Message::User(user) = message {
                        user.content = user.text_content();
                        user.documents.clear();
                    }
                }
                if !config.accepts_images() {
                    omit_images(&mut request.messages);
                }
            }
            let (base_url, api_key) = if config.api == ModelApi::Vertex {
                self.vertex_tokens.connection(&config).await?
            } else {
                self.connection(&config).await?
            };
            let websocket = ResponsesWebSocket::serves(&base_url).then_some(responses_websocket);
            match config.api {
                ModelApi::LlamaCpp => {
                    self.verify_request().await?;
                    let local = LlamaCpp::with_client(&base_url, local_client)?;
                    if let Some(effort) = request.inference.as_ref().and_then(|inference| inference.reasoning_effort.as_deref()) {
                        local.check_effort(&config.model, effort).await?;
                    }
                    let guard = LocalRequestGuard {
                        base: config.base_url.as_deref(),
                        reference: config.managed_reference.as_deref(),
                        endpoint: &base_url,
                        upstream: request_guard.as_deref(),
                    };
                    let provider = local.chat_completions(config.model);
                    let stream = provider.stream_guarded(request, Some(&guard), true);
                    pin_mut!(stream);
                    while let Some(event) = stream.next().await {
                        yield event?;
                    }
                }
                ModelApi::CodexResponses => {
                    let provider = CodexResponses::new(
                        CodexResponsesConfig {
                            model: config.model,
                            base_url: Some(base_url),
                            auth_path: config.auth_path,
                            prompt_cache_key: config.prompt_cache_key,
                            websocket,
                        },
                        client,
                    )?;
                    let stream = provider.stream_guarded(request, request_guard.as_deref());
                    pin_mut!(stream);
                    while let Some(event) = stream.next().await {
                        yield event?;
                    }
                }
                ModelApi::Responses => {
                    let provider = ResponsesClient::new(
                        ResponsesConfig {
                            model: config.model,
                            api_key,
                            base_url,
                            prompt_cache_key: Some(config.prompt_cache_key),
                            websocket,
                        },
                        client,
                    );
                    let stream = provider.stream_guarded(request, request_guard.as_deref());
                    pin_mut!(stream);
                    while let Some(event) = stream.next().await {
                        yield event?;
                    }
                }
                ModelApi::Reflection => {
                    let provider = Reflection::new(config.model, api_key, client);
                    let stream = provider.stream_guarded(request, request_guard.as_deref());
                    pin_mut!(stream);
                    while let Some(event) = stream.next().await {
                        yield event?;
                    }
                }
                ModelApi::Gemini | ModelApi::Vertex => {
                    let model = if config.api == ModelApi::Vertex {
                        super::vertex::vertex_model(&config.model)?
                    } else {
                        super::gemini::validate_developer_api_request(&request)?;
                        config.model
                    };
                    let provider = Gemini::new(
                        ChatCompletionsConfig {
                            model,
                            api_key,
                            base_url,
                        },
                        client,
                    );
                    let stream = provider.stream_guarded(request, request_guard.as_deref());
                    pin_mut!(stream);
                    while let Some(event) = stream.next().await {
                        yield event?;
                    }
                }
                ModelApi::MirrorServer => {
                    self.verify_request().await?;
                    let provider = super::mirror_server::MirrorServer { client: local_client, base_url, model: config.model };
                    let events = provider.stream(request);
                    pin_mut!(events);
                    while let Some(event) = events.next().await { yield event?; }
                }
                ModelApi::ChatCompletions
                | ModelApi::ChatCompletionsNonStreaming
                | ModelApi::Vercel => {
                    let provider = ChatCompletions::new(
                        ChatCompletionsConfig {
                            model: config.model,
                            api_key,
                            base_url,
                        },
                        client,
                    );
                    let stream = provider.stream_guarded(
                        request,
                        request_guard.as_deref(),
                        config.api != ModelApi::ChatCompletionsNonStreaming,
                    );
                    pin_mut!(stream);
                    while let Some(event) = stream.next().await {
                        yield event?;
                    }
                }
                ModelApi::AnthropicMessages => {
                    let provider = AnthropicMessages::new(
                        AnthropicMessagesConfig {
                            model: config.model,
                            api_key,
                            base_url,
                            cache_lifetime,
                        },
                        client,
                    );
                    let stream = provider.stream_guarded(request, request_guard.as_deref());
                    pin_mut!(stream);
                    while let Some(event) = stream.next().await {
                        yield event?;
                    }
                }
            }
        }
    }

    fn prewarm(&self, request: CompletionRequest) {
        let Ok(config) = self.config_for(request.inference.as_ref()) else {
            return;
        };
        if !matches!(config.api, ModelApi::Responses | ModelApi::CodexResponses) {
            return;
        }
        let client = self.client.clone();
        let request_guard = self.request_guard.clone();
        let websocket = self.responses_websocket.clone();
        let provider = self.clone();
        tokio::spawn(async move {
            let Ok((base_url, api_key)) = provider.connection(&config).await else {
                return;
            };
            if !ResponsesWebSocket::serves(&base_url) {
                return;
            }
            let guard = request_guard.as_deref();
            let _ = match config.api {
                ModelApi::CodexResponses => {
                    let provider = CodexResponses::new(
                        CodexResponsesConfig {
                            model: config.model,
                            base_url: Some(base_url),
                            auth_path: config.auth_path,
                            prompt_cache_key: config.prompt_cache_key,
                            websocket: Some(websocket),
                        },
                        client,
                    );
                    match provider {
                        Ok(provider) => provider.prewarm(request, guard).await,
                        Err(error) => Err(error),
                    }
                }
                _ => {
                    ResponsesClient::new(
                        ResponsesConfig {
                            model: config.model,
                            api_key,
                            base_url,
                            prompt_cache_key: Some(config.prompt_cache_key),
                            websocket: Some(websocket),
                        },
                        client,
                    )
                    .prewarm(request, guard)
                    .await
                }
            };
        });
    }
}

impl ModelApi {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::MirrorServer => "mirror-server",
            Self::CodexResponses => "openai-codex-responses",
            Self::Responses => "openai-responses",
            Self::ChatCompletions => "openai-chat-completions",
            Self::Reflection => "reflection",
            Self::Gemini => "gemini",
            Self::Vercel => "vercel",
            Self::Vertex => "vertex",
            Self::LlamaCpp => "llama_cpp",
            Self::AnthropicMessages => "anthropic-messages",
            Self::ChatCompletionsNonStreaming => "openai-chat-completions-non-streaming",
        }
    }

    /// Whether a discovered context window stays valid for as long as the selection does.
    ///
    /// A local server's allocation changes when the user reloads the model.
    pub fn caches_context_window(self) -> bool {
        self != Self::LlamaCpp
    }

    /// Validate sampling controls against the selected inference protocol.
    pub fn validate_sampling(self, inference: &InferenceConfig) -> Result<(), LlmError> {
        if !matches!(
            self,
            Self::ChatCompletions
                | Self::ChatCompletionsNonStreaming
                | Self::Reflection
                | Self::Vercel
                | Self::LlamaCpp
        ) && (inference.temperature.is_some()
            || inference.top_p.is_some()
            || inference.seed.is_some())
        {
            return Err(LlmError::Request(
                "sampling controls require openai-chat-completions".into(),
            ));
        }
        if inference
            .temperature
            .is_some_and(|value| !(0.0..=2.0).contains(&value))
        {
            return Err(LlmError::Request(
                "temperature must be between 0 and 2".into(),
            ));
        }
        if inference
            .top_p
            .is_some_and(|value| !(value > 0.0 && value <= 1.0))
        {
            return Err(LlmError::Request(
                "top_p must be greater than 0 and at most 1".into(),
            ));
        }
        Ok(())
    }
}

impl FromStr for ModelApi {
    type Err = ModelApiParseError;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "mirror-server" => Ok(Self::MirrorServer),
            "openai-codex-responses" => Ok(Self::CodexResponses),
            "openai-responses" => Ok(Self::Responses),
            "reflection" => Ok(Self::Reflection),
            "gemini" => Ok(Self::Gemini),
            "vercel" => Ok(Self::Vercel),
            "vertex" => Ok(Self::Vertex),
            "llama_cpp" => Ok(Self::LlamaCpp),
            "openai-chat-completions" | "openrouter" => Ok(Self::ChatCompletions),
            "anthropic-messages" | "anthropic" => Ok(Self::AnthropicMessages),
            "openai-chat-completions-non-streaming" => Ok(Self::ChatCompletionsNonStreaming),
            value => Err(ModelApiParseError(value.to_string())),
        }
    }
}

#[cfg(test)]
mod tests {
    use assert_matches::assert_matches;
    use futures_util::TryStreamExt;
    use mirror_protocol::chat_record;
    use mirror_protocol::ImageContent;
    use mirror_protocol::UserMessage;
    use pretty_assertions::assert_eq;
    use serde_json::json;

    use super::*;
    use crate::tools::web::web_test_server::TestResponse;
    use crate::tools::web::web_test_server::TestServer;

    #[test]
    fn a_llama_cpp_session_compacts_only_with_a_model_elsewhere() {
        let local = ModelProviderConfig {
            api: ModelApi::LlamaCpp,
            model: "org/m:Q4".into(),
            context_window: None,
            api_key: None,
            base_url: None,
            auth_path: None,
            prompt_cache_key: "session".into(),
            request_timeout: None,
            managed_reference: None,
        };
        let cloud = ModelProviderConfig {
            api: ModelApi::AnthropicMessages,
            ..local.clone()
        };

        assert_eq!(local.check_compaction(&cloud), Ok(()));
        assert_matches!(
            local.check_compaction(&local),
            Err(LlmError::Request(message)) if message.contains("another provider")
        );
    }

    #[tokio::test]
    async fn mirror_streams_native_events_without_forwarding_a_personal_key() {
        let reply = "data: {\"Final\":{\"message\":[],\"usage\":null,\"truncated\":false}}\n\n";
        let mut server = TestServer::start(vec![TestResponse::text(200, reply)]).await;
        let config = ModelProviderConfig {
            api: ModelApi::MirrorServer,
            model: "beam".into(),
            base_url: Some(format!("{}/v1", server.base_url)),
            api_key: Some("synthetic-personal-key".into()),
            context_window: None,
            auth_path: None,
            prompt_cache_key: "session".into(),
            request_timeout: None,
            managed_reference: None,
        };
        let provider = ModelProvider::new(config, None).await.expect("worker");
        provider
            .stream(CompletionRequest {
                messages: vec![],
                tools: vec![],
                metadata: None,
                inference: None,
                max_tokens: None,
            })
            .try_collect::<Vec<_>>()
            .await
            .expect("completion");
        let request = server.request().await;
        assert_eq!(request.path, "/v1/inference");
        assert_eq!(request.authorization, None);
        let decoded: CompletionRequest =
            serde_json::from_value(request.body).expect("native request");
        assert_eq!(decoded.inference.expect("selection").model, "beam");
    }

    #[tokio::test]
    async fn text_only_model_gets_a_note_where_another_model_gets_the_image() {
        let reply = "data: {\"choices\":[{\"delta\":{\"content\":\"ok\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n";
        let mut server = TestServer::start(vec![
            TestResponse::text(200, reply),
            TestResponse::text(200, reply),
        ])
        .await;
        let config = ModelProviderConfig {
            api: ModelApi::ChatCompletions,
            model: "reflection/beam".into(),
            api_key: Some("synthetic-key".into()),
            base_url: Some(server.base_url.clone()),
            context_window: None,
            auth_path: None,
            prompt_cache_key: "session".into(),
            request_timeout: None,
            managed_reference: None,
        };
        let provider = ModelProvider::new(config.clone(), None)
            .await
            .expect("provider");
        let text_only = CompletionRequest {
            metadata: None,
            messages: vec![chat_record::Message::User(UserMessage {
                parts: Vec::new(),
                documents: vec![mirror_protocol::TextDocument {
                    name: "notes.md".into(),
                    content: "A description of the image.".into(),
                }],
                content: "[Image #1] what is this?".into(),
                checkpoint: None,
                images: vec![ImageContent {
                    name: "[Image #1]".into(),
                    data: b"\x89PNG\r\n\x1a\npixels".to_vec(),
                }],
            })],
            tools: vec![],
            max_tokens: None,
            inference: None,
        };
        let reads_images = CompletionRequest {
            inference: Some(InferenceConfig {
                model: "vision-model".into(),
                ..Default::default()
            }),
            ..text_only.clone()
        };

        provider
            .stream(text_only)
            .try_collect::<Vec<_>>()
            .await
            .expect("text-only request");
        provider
            .stream(reads_images)
            .try_collect::<Vec<_>>()
            .await
            .expect("image request");

        assert_eq!(
            server.request().await.body["messages"][0]["content"],
            json!(
                "<image name=[Image #1]>image content omitted because you do not support image \
                 input</image>\n[Image #1] what is this?\n\n<document name=\"notes.md\">\nA description of the image.\n</document>"
            )
        );
        assert_eq!(
            server.request().await.body["messages"][0]["content"][1]["type"],
            json!("image_url")
        );
        let reflection_api = ModelProviderConfig {
            api: ModelApi::Reflection,
            model: "Beam-1.0-501B-A23B".into(),
            ..config
        };
        assert!(!reflection_api.accepts_images());
    }

    #[tokio::test]
    async fn gemini_selection_resolves_its_own_endpoint_and_drops_previous_credentials() {
        let original = ModelProviderConfig {
            api: ModelApi::Responses,
            model: "other-model".into(),
            api_key: Some("synthetic-other-key".into()),
            base_url: Some("http://other.invalid".into()),
            context_window: None,
            auth_path: None,
            prompt_cache_key: "session".into(),
            request_timeout: None,
            managed_reference: None,
        };
        let mut selected = original
            .for_inference(&InferenceConfig {
                api: Some("gemini".into()),
                model: "gemini-4-argon".into(),
                ..Default::default()
            })
            .expect("selection");
        assert_eq!(selected.api_key, None);
        assert_eq!(selected.base_url, None);
        selected.api_key = Some("synthetic-gemini-key".into());
        let provider = ModelProvider::new(selected.clone(), None)
            .await
            .expect("provider");
        for model in ["gemini-4-argon", "gemini-4-neon"] {
            selected.model = model.into();
            assert_eq!(
                super::super::model_context_window(&provider, &selected).await,
                1_048_576
            );
            assert_eq!(
                selected.connection().await.expect("connection"),
                (
                    "https://generativelanguage.googleapis.com/v1beta/openai".into(),
                    "synthetic-gemini-key".into(),
                )
            );
        }
        selected.base_url = Some("https://other.invalid".into());
        assert_matches!(selected.connection().await, Err(LlmError::Request(error)) if error.contains("not Vertex AI"));
        selected.base_url = None;
        selected.model = "unverified-model".into();
        assert_matches!(selected.connection().await, Err(LlmError::Request(error)) if error.contains("unsupported Gemini model"));
    }

    #[tokio::test]
    async fn vercel_selection_resolves_its_own_endpoint_and_drops_previous_credentials() {
        let original = ModelProviderConfig {
            api: ModelApi::ChatCompletions,
            model: "other-model".into(),
            api_key: Some("synthetic-other-key".into()),
            base_url: Some("http://other.invalid".into()),
            context_window: None,
            auth_path: None,
            prompt_cache_key: "session".into(),
            request_timeout: None,
            managed_reference: None,
        };
        let mut selected = original
            .for_inference(&InferenceConfig {
                api: Some("vercel".into()),
                model: "reflection/beam".into(),
                ..Default::default()
            })
            .expect("selection");
        assert_eq!(selected.api, ModelApi::Vercel);
        assert_eq!(selected.api_key, None);
        assert_eq!(selected.base_url, None);
        selected.api_key = Some("synthetic-gateway-key".into());
        assert_eq!(
            selected.connection().await.expect("connection"),
            (
                "https://ai-gateway.vercel.sh/v1".into(),
                "synthetic-gateway-key".into(),
            )
        );
        selected.base_url = Some("https://ai-gateway.vercel.sh/v1/".into());
        assert_matches!(selected.connection().await, Ok(_));
        selected.base_url = Some("https://other.invalid".into());
        assert_matches!(selected.connection().await, Err(LlmError::Request(error)) if error.contains("not custom endpoints"));
        selected.base_url = None;
        selected.api_key = Some("  ".into());
        assert_matches!(selected.connection().await, Err(LlmError::Request(error)) if error.contains("AI_GATEWAY_API_KEY"));
    }

    #[test]
    fn vercel_accepts_chat_completions_sampling_controls() {
        assert_matches!(
            ModelApi::Vercel.validate_sampling(&InferenceConfig {
                temperature: Some(0.5),
                top_p: Some(0.9),
                seed: Some(7),
                ..Default::default()
            }),
            Ok(())
        );
    }

    #[test]
    fn parses_supported_api_names() {
        assert_eq!(
            "openai-codex-responses".parse(),
            Ok(ModelApi::CodexResponses)
        );
        assert_eq!("openai-responses".parse(), Ok(ModelApi::Responses));
        assert_eq!(
            "openai-chat-completions".parse(),
            Ok(ModelApi::ChatCompletions)
        );
        assert_eq!("openrouter".parse(), Ok(ModelApi::ChatCompletions));
        assert_eq!("vercel".parse(), Ok(ModelApi::Vercel));
        assert_eq!("vertex".parse(), Ok(ModelApi::Vertex));
        assert_eq!(
            "anthropic-messages".parse(),
            Ok(ModelApi::AnthropicMessages)
        );
        assert_eq!("anthropic".parse(), Ok(ModelApi::AnthropicMessages));
        assert_eq!(
            "openai-chat-completions-non-streaming".parse(),
            Ok(ModelApi::ChatCompletionsNonStreaming)
        );
    }

    #[test]
    fn api_names_parse_back_to_their_api() {
        for api in [
            ModelApi::CodexResponses,
            ModelApi::Responses,
            ModelApi::ChatCompletions,
            ModelApi::Reflection,
            ModelApi::Gemini,
            ModelApi::Vercel,
            ModelApi::AnthropicMessages,
            ModelApi::ChatCompletionsNonStreaming,
        ] {
            assert_eq!(api.as_str().parse(), Ok(api));
        }
    }

    #[tokio::test]
    async fn desktop_requests_pick_up_replacement_and_clear_only_at_the_standard_endpoint() {
        let directory = tempfile::tempdir().expect("private settings");
        let file = directory.path().join("openai_api_key");
        let config = ModelProviderConfig {
            api: ModelApi::Responses,
            model: "fixture".into(),
            api_key: Some("synthetic-inherited".into()),
            base_url: Some("https://api.openai.com/v1".into()),
            context_window: None,
            auth_path: None,
            prompt_cache_key: "session".into(),
            request_timeout: None,
            managed_reference: None,
        };
        let provider = ModelProvider::new(config.clone(), None)
            .await
            .expect("provider")
            .with_settings_directory(Some(directory.path().to_owned()));
        assert_eq!(
            provider.connection(&config).await.expect("fallback").1,
            "synthetic-inherited"
        );
        tokio::fs::write(&file, "synthetic-replacement")
            .await
            .expect("replace");
        assert_eq!(
            provider.connection(&config).await.expect("saved key").1,
            "synthetic-replacement"
        );
        let custom = config
            .for_inference(&InferenceConfig {
                base_url: Some("http://localhost:8080/v1".into()),
                ..Default::default()
            })
            .expect("custom selection");
        assert_ne!(
            provider
                .connection(&custom)
                .await
                .expect("custom endpoint")
                .1,
            "synthetic-replacement"
        );
        tokio::fs::write(file, "").await.expect("clear");
        assert_matches!(provider.connection(&config).await, Err(LlmError::Request(message)) if message.contains("Settings → Providers"));
    }

    #[tokio::test]
    async fn reflection_connection_uses_public_production_endpoint() {
        let config = ModelProviderConfig {
            context_window: Some(super::super::DEFAULT_CONTEXT_WINDOW),
            api: ModelApi::Reflection,
            model: "Beam-501B-A23B".into(),
            api_key: Some("synthetic-reflection-key".into()),
            base_url: None,
            auth_path: None,
            prompt_cache_key: "session".into(),
            request_timeout: None,
            managed_reference: None,
        };

        let (base_url, _) = config.connection().await.expect("Reflection connection");

        assert_eq!(base_url, "https://api.reflection.ai/openai/v1");
    }

    #[tokio::test]
    async fn reflection_switch_does_not_reuse_other_provider_credentials() {
        assert_eq!("reflection".parse(), Ok(ModelApi::Reflection));
        let config = ModelProviderConfig {
            context_window: Some(super::super::DEFAULT_CONTEXT_WINDOW),
            api: ModelApi::ChatCompletions,
            model: "original".into(),
            api_key: Some("synthetic-private-key".into()),
            base_url: Some("https://other.example/v1".into()),
            auth_path: None,
            prompt_cache_key: "session".into(),
            request_timeout: None,
            managed_reference: None,
        };
        assert!(!format!("{config:?}").contains("synthetic-private-key"));
        let provider = ModelProvider::new(config, None).await.expect("provider");
        let selected = provider
            .default_config
            .for_inference(&InferenceConfig {
                api: Some("reflection".into()),
                ..Default::default()
            })
            .expect("selection");
        assert_eq!(selected.api, ModelApi::Reflection);
        assert_eq!(selected.api_key, None);
        assert_eq!(selected.base_url, None);
    }

    #[tokio::test]
    async fn switching_away_from_reflection_drops_its_key() {
        let provider = ModelProvider::new(
            ModelProviderConfig {
                context_window: Some(super::super::DEFAULT_CONTEXT_WINDOW),
                api: ModelApi::Reflection,
                model: "Beam-501B-A23B".into(),
                api_key: Some("synthetic-reflection-key".into()),
                base_url: None,
                auth_path: None,
                prompt_cache_key: "session".into(),
                request_timeout: None,
                managed_reference: None,
            },
            None,
        )
        .await
        .expect("provider");
        for api in [
            "openai-responses",
            "openai-chat-completions",
            "anthropic-messages",
            "vercel",
        ] {
            let config = provider
                .default_config
                .for_inference(&InferenceConfig {
                    api: Some(api.into()),
                    ..Default::default()
                })
                .expect("selection");
            assert_eq!(config.api_key, None);
        }
    }

    #[tokio::test]
    async fn reflection_rejects_custom_endpoints_before_sending_credentials() {
        let provider = ModelProvider::new(
            ModelProviderConfig {
                context_window: Some(super::super::DEFAULT_CONTEXT_WINDOW),
                api: ModelApi::Reflection,
                model: "Beam-501B-A23B".into(),
                api_key: Some("synthetic-reflection-key".into()),
                base_url: Some("http://127.0.0.1:1/v1".into()),
                auth_path: None,
                prompt_cache_key: "session".into(),
                request_timeout: None,
                managed_reference: None,
            },
            None,
        )
        .await
        .expect("provider");
        let stream = provider.stream(CompletionRequest {
            metadata: None,
            messages: vec![],
            tools: vec![],
            max_tokens: None,
            inference: None,
        });
        pin_mut!(stream);
        assert_matches!(stream.next().await, Some(Err(LlmError::Request(message)))
            if message.contains("does not accept a custom base URL"));
    }

    #[test]
    fn rejects_unsupported_api_name() {
        let result = "unknown".parse::<ModelApi>();

        assert_matches!(result, Err(ModelApiParseError(name)) if name == "unknown");
    }

    #[test]
    fn sampling_validation_accepts_boundaries_and_rejects_invalid_values() {
        assert_matches!(
            ModelApi::ChatCompletions.validate_sampling(&InferenceConfig {
                temperature: Some(2.0),
                top_p: Some(1.0),
                seed: Some(i64::MIN),
                ..Default::default()
            }),
            Ok(())
        );
        assert_matches!(ModelApi::ChatCompletions.validate_sampling(&InferenceConfig {
            temperature: Some(-0.1),
            ..Default::default()
        }), Err(LlmError::Request(message)) if message == "temperature must be between 0 and 2");
        assert_matches!(ModelApi::ChatCompletions.validate_sampling(&InferenceConfig {
            top_p: Some(0.0),
            ..Default::default()
        }), Err(LlmError::Request(message)) if message == "top_p must be greater than 0 and at most 1");
        assert_matches!(ModelApi::ChatCompletions.validate_sampling(&InferenceConfig {
            top_p: Some(f64::INFINITY),
            ..Default::default()
        }), Err(LlmError::Request(message)) if message == "top_p must be greater than 0 and at most 1");
        assert_matches!(ModelApi::ChatCompletions.validate_sampling(&InferenceConfig {
            top_p: Some(f64::NAN),
            ..Default::default()
        }), Err(LlmError::Request(message)) if message == "top_p must be greater than 0 and at most 1");
    }

    #[tokio::test]
    async fn selected_provider_rejects_unsupported_sampling() {
        let provider = ModelProvider::new(
            ModelProviderConfig {
                context_window: Some(super::super::DEFAULT_CONTEXT_WINDOW),
                api: ModelApi::ChatCompletions,
                model: "test-model".into(),
                api_key: Some("test-key".into()),
                base_url: Some("http://test/v1".into()),
                auth_path: None,
                prompt_cache_key: "session".into(),
                request_timeout: None,
                managed_reference: None,
            },
            None,
        )
        .await
        .expect("provider");
        let stream = provider.stream(CompletionRequest {
            metadata: None,
            messages: vec![],
            tools: vec![],
            max_tokens: None,
            inference: Some(InferenceConfig {
                api: Some("openai-responses".into()),
                seed: Some(0),
                ..Default::default()
            }),
        });
        pin_mut!(stream);
        assert_matches!(stream.next().await, Some(Err(LlmError::Request(message)))
            if message == "sampling controls require openai-chat-completions");
    }

    #[tokio::test]
    async fn rejects_missing_codex_login_at_inference() {
        let auth_path = std::env::temp_dir().join("mirror-model-provider-missing-auth.json");
        let _ = std::fs::remove_file(&auth_path);

        let provider = ModelProvider::new(
            ModelProviderConfig {
                context_window: Some(super::super::DEFAULT_CONTEXT_WINDOW),
                api: ModelApi::CodexResponses,
                model: "gpt-test".to_string(),
                api_key: None,
                base_url: None,
                auth_path: Some(auth_path),
                prompt_cache_key: "session".to_string(),
                request_timeout: None,
                managed_reference: None,
            },
            None,
        )
        .await
        .expect("missing credentials must not prevent construction");
        let stream = provider.stream(CompletionRequest {
            metadata: None,
            messages: vec![],
            tools: vec![],
            max_tokens: None,
            inference: None,
        });
        pin_mut!(stream);
        assert_matches!(stream.next().await, Some(Err(LlmError::Request(message)))
            if message.contains("codex login --device-auth"));
    }

    #[tokio::test]
    async fn empty_inference_fields_preserve_the_default_config() {
        let provider = ModelProvider::new(
            ModelProviderConfig {
                context_window: Some(super::super::DEFAULT_CONTEXT_WINDOW),
                api: ModelApi::ChatCompletions,
                model: "default-model".to_string(),
                api_key: Some("test-key".to_string()),
                base_url: Some("https://default.example.test/v1".to_string()),
                auth_path: None,
                prompt_cache_key: "session".to_string(),
                request_timeout: None,
                managed_reference: None,
            },
            None,
        )
        .await
        .expect("provider");
        let inference = InferenceConfig {
            model: String::new(),
            api: None,
            base_url: None,
            reasoning_effort: Some("high".to_string()),
            ..Default::default()
        };

        let selected = provider
            .default_config
            .for_inference(&inference)
            .expect("selection");

        assert_eq!(selected.api, ModelApi::ChatCompletions);
        assert_eq!(selected.model, "default-model");
        assert_eq!(
            selected.context_window,
            Some(super::super::DEFAULT_CONTEXT_WINDOW)
        );
        assert_eq!(
            selected.base_url,
            Some("https://default.example.test/v1".to_string())
        );
    }

    #[tokio::test]
    async fn request_inference_overrides_the_default_config() {
        let provider = ModelProvider::new(
            ModelProviderConfig {
                context_window: Some(super::super::DEFAULT_CONTEXT_WINDOW),
                api: ModelApi::ChatCompletions,
                model: "default-model".to_string(),
                api_key: Some("test-key".to_string()),
                base_url: Some("https://default.example.test/v1".to_string()),
                auth_path: None,
                prompt_cache_key: "session".to_string(),
                request_timeout: None,
                managed_reference: None,
            },
            None,
        )
        .await
        .expect("provider");
        let inference = InferenceConfig {
            model: "request-model".to_string(),
            api: Some("openai-responses".to_string()),
            base_url: Some("https://request.example.test/v1".to_string()),
            reasoning_effort: Some("high".to_string()),
            ..Default::default()
        };

        let selected = provider
            .default_config
            .for_inference(&inference)
            .expect("selection");

        assert_eq!(selected.api, ModelApi::Responses);
        assert_eq!(selected.model, "request-model");
        assert_eq!(selected.context_window, None);
        assert_eq!(
            selected.base_url,
            Some("https://request.example.test/v1".to_string())
        );
        assert_eq!(provider.model(), "default-model");
    }

    #[test]
    fn request_inference_names_the_context_window_of_its_model() {
        let config = ModelProviderConfig {
            context_window: Some(272_000),
            api: ModelApi::Responses,
            model: "default-model".to_string(),
            api_key: None,
            base_url: None,
            auth_path: None,
            prompt_cache_key: "session".to_string(),
            request_timeout: None,
            managed_reference: None,
        };
        let selected = config
            .for_inference(&InferenceConfig {
                model: "request-model".to_string(),
                api: Some("anthropic-messages".to_string()),
                context_window: Some(200_000),
                ..Default::default()
            })
            .expect("selection");

        assert_eq!(selected.api, ModelApi::AnthropicMessages);
        assert_eq!(selected.context_window, Some(200_000));
        assert_matches!(
            config.for_inference(&InferenceConfig {
                model: "request-model".to_string(),
                context_window: Some(0),
                ..Default::default()
            }),
            Err(LlmError::Request(error)) if error.contains("context-window")
        );
    }
}
