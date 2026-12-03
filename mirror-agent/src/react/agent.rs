use std::sync::Mutex;
use std::time::{Duration, Instant};

use crate::compaction::active_messages;
use crate::compaction::boundary;
use crate::compaction::completion_budget;
use crate::compaction::context_usage;
use crate::compaction::estimate_tools;
use crate::compaction::measure_compaction;
use crate::compaction::prompt_size;
use crate::compaction::CompactorConfig;
use crate::compaction::{Compactor, CompactorFactory};
use crate::providers::Completion;
use crate::providers::CompletionRequest;
use crate::providers::{session_context_window, ModelProvider, ModelProviderConfig};
use crate::providers::{CompletionMetadata, CompletionPurpose};
use crate::tool_executors::tool_trace::{self, ToolTrace};
use crate::tools::ToolOutput;
use crate::AgentError;
use futures_util::StreamExt;
use mirror_protocol::agent_message;
use mirror_protocol::chat_record;
use mirror_protocol::AgentMessage;
use mirror_protocol::ApprovalSource;
use mirror_protocol::AssistantMessage;
use mirror_protocol::ChatRecord;
use mirror_protocol::Compaction;
use mirror_protocol::ContextWindowRecord;
use mirror_protocol::InferenceConfig;
use mirror_protocol::LogRecord;
use mirror_protocol::ToolApprovalOutcome;
use mirror_protocol::ToolCall;
use mirror_protocol::ToolMessage;
use tracing::Instrument;
use uuid::Uuid;

use crate::providers::Llm;
use crate::providers::LlmError;
use crate::providers::StreamEvent;
use crate::system_prompt::build_system_prompt;
use crate::system_prompt::SystemPromptConfig;
use crate::tools::ToolExecutorError;
use crate::tools::{ToolDefinition, ToolExecutor};
use crate::AgentApprovalMode;
use crate::AgentEvent;
use crate::ApprovalDecision;
use crate::ApprovalKind;
use crate::ExecutionContextError;
use mirror_protocol::SystemPromptReport;

use super::auto_approval;
use super::auto_approval::AutoApprovalAvailability;
use super::auto_approval::DenialLimits;
use super::auto_approval::Verdict;
use super::Admit;
use super::ReactContext;
use super::ReactContextError;

pub struct ReactAgent<Model> {
    model: Model,
    inference_provider: ModelProvider,
    inference_config: Option<InferenceConfig>,
    context_window: Option<usize>,
    context_window_warning: Option<String>,
    compaction_model: Option<Model>,
    compactor_factory: Box<dyn CompactorFactory>,
    pub compaction_refresh: Option<crate::system_prompt::CompactionRefresh>,
    system_prompt: SystemPromptConfig,
    config: ReactAgentConfig,
    denials: Mutex<DenialLimits>,
    executor_request_id: Option<Uuid>,
    compaction_request_id: Option<Uuid>,
}

#[derive(Debug, PartialEq, Eq)]
enum StepOutcome {
    Complete,
    ToolCalls,
    InvalidToolArguments,
}

impl<Model> ReactAgent<Model>
where
    Model: Llm,
{
    pub fn new(
        model: Model,
        inference_provider: ModelProvider,
        compaction_model: Option<Model>,
        compactor_factory: impl CompactorFactory + 'static,
        _tool_executor: &dyn ToolExecutor,
        system_prompt: SystemPromptConfig,
        config: ReactAgentConfig,
    ) -> Result<Self, ReactAgentError> {
        let agent = Self {
            model,
            inference_provider,
            inference_config: None,
            context_window: None,
            context_window_warning: None,
            compaction_model,
            executor_request_id: None,
            compaction_request_id: None,
            compactor_factory: Box::new(compactor_factory),
            compaction_refresh: None,
            system_prompt,
            config,
            denials: Mutex::default(),
        };
        Ok(agent)
    }

    pub(crate) fn auto_approval_availability(&self) -> AutoApprovalAvailability {
        AutoApprovalAvailability::new(self.inference_provider.clone())
    }

    pub fn default_inference(&self) -> &ModelProviderConfig {
        self.inference_provider.default_config()
    }

    pub(crate) fn prompt_injection_policy(&self) -> Option<String> {
        self.system_prompt.prompt_injection_policy.clone()
    }

    fn update_inference(&mut self, config: InferenceConfig) {
        if self.inference_config.as_ref() != Some(&config) {
            self.executor_request_id = None;
            self.compaction_request_id = None;
        }
        let changed_model = match (
            self.inference_provider
                .config_for(self.inference_config.as_ref()),
            self.inference_provider.config_for(Some(&config)),
        ) {
            (Ok(previous), Ok(next)) => {
                previous.model != next.model
                    || previous.api != next.api
                    || previous.base_url != next.base_url
                    || previous.context_window != next.context_window
            }
            _ => true,
        };
        if changed_model {
            self.context_window = None;
            self.context_window_warning = None;
        }
        self.inference_config = Some(config);
    }

    pub async fn refresh_inference(
        &mut self,
        context: &mut ReactContext,
        tool_executor: &dyn ToolExecutor,
    ) -> Result<(), ReactAgentError> {
        let Some(inference) = context.execution().inference_config() else {
            return Ok(());
        };
        if self.inference_config.as_ref() == Some(&inference) {
            return Ok(());
        }
        self.update_inference(inference);
        // The next request reports usage once a local model is ready.
        let Some(context_window) = not_loaded_as_none(self.window().await)? else {
            return Ok(());
        };
        self.report_context_usage(context, tool_executor, context_window)
            .await
    }

    pub async fn context_window(&mut self) -> Result<usize, ReactAgentError> {
        let config = self
            .inference_provider
            .config_for(self.inference_config.as_ref())?;
        self.inference_provider.wait_until_loaded(&config).await?;
        self.window().await
    }

    /// Discover once per model selection, except where the window can change under it.
    async fn window(&mut self) -> Result<usize, ReactAgentError> {
        let config = self
            .inference_provider
            .config_for(self.inference_config.as_ref())?;
        if let Some(window) = self
            .context_window
            .filter(|_| config.api.caches_context_window())
        {
            return Ok(window);
        }
        let window = session_context_window(&self.inference_provider, &config).await?;
        // A rediscovered window only warns again once it has changed.
        if self.context_window != Some(window.tokens) {
            self.context_window_warning = window.warning;
        }
        self.context_window = Some(window.tokens);
        Ok(window.tokens)
    }

    fn compactor(
        &self,
        context_window: usize,
        system_prompt: &str,
        tools: &[ToolDefinition],
    ) -> Result<Box<dyn Compactor>, ReactAgentError> {
        Ok(self.compactor_factory.configure(
            CompactorConfig {
                context_window,
                compaction_threshold: self.config.compaction_threshold,
                max_tokens: self.config.max_tokens,
                tool_result_max_chars: self.config.tool_result_max_chars,
                prompt_injection_policy: self.system_prompt.prompt_injection_policy.clone(),
            },
            tools,
            system_prompt,
        )?)
    }

    fn validate_budget(
        &self,
        context_window: usize,
        system_prompt: &str,
        tools: &[ToolDefinition],
    ) -> Result<(), ReactAgentError> {
        if !self.config.disable_compaction {
            self.compactor(context_window, system_prompt, tools)?;
        }
        Ok(())
    }

    async fn snapshot_system_prompt(
        &self,
        tools: &[ToolDefinition],
    ) -> Result<(String, SystemPromptReport), ReactAgentError> {
        let config = self.system_prompt.clone();
        let (prompt, mut report) =
            tokio::task::spawn_blocking(move || build_system_prompt(&config))
                .await
                .map_err(|error| AgentError::InvalidInput(error.to_string()))?;
        update_tool_report(&mut report, tools);
        Ok((prompt, report))
    }

    pub async fn initialize(
        &mut self,
        context: &mut ReactContext,
        tool_executor: &dyn ToolExecutor,
    ) -> Result<(), ReactAgentError> {
        if let Some(inference) = context.execution().inference_config() {
            self.update_inference(inference);
        }
        // A local model that is still restoring has no window yet. The first request waits
        // for it, then checks the budget and reports usage against the real window.
        let context_window = not_loaded_as_none(self.window().await)?;
        let inference = self.inference_config.clone();
        let tools = tool_executor.definitions_for(context.execution());
        if context.entries().is_empty() {
            let system_prompt = self.snapshot_system_prompt(&tools).await?;
            let validation = context_window.map_or(Ok(()), |window| {
                self.validate_budget(window, &system_prompt.0, &tools)
            });
            let window = self.context_window_record(inference, system_prompt, None);
            if let Err(error) = validation {
                context.publish(AgentEvent::Entries(vec![window]));
                return Err(error);
            }
            context.push(AgentEvent::Entries(vec![window])).await?;
        } else {
            context.strip_before_active_window()?;
            if let Some(mut entry) = context.entries().first().cloned() {
                if let Some(agent_message::Payload::ContextWindow(window)) = &mut entry.payload {
                    if let Some(report) = &mut window.system_prompt_report {
                        update_tool_report(report, &tools);
                        context.publish(AgentEvent::Entries(vec![entry]));
                    }
                }
            }
        }
        if let Some(window) = context_window {
            self.report_context_usage(context, tool_executor, window)
                .await?;
        }
        self.prewarm(context, tool_executor);
        Ok(())
    }

    fn prewarm(&self, context: &ReactContext, tool_executor: &dyn ToolExecutor) {
        self.model.prewarm(CompletionRequest {
            messages: active_messages(context.entries()),
            tools: tool_executor.definitions_for(context.execution()),
            max_tokens: None,
            inference: self.inference_config.clone(),
            metadata: Some(CompletionMetadata {
                session_id: context.session_id().to_owned(),
                request_id: Uuid::new_v4(),
                purpose: CompletionPurpose::Prewarm,
            }),
        });
    }

    pub async fn compact_now(
        &mut self,
        context: &mut ReactContext,
        tool_executor: &dyn ToolExecutor,
    ) -> Result<(), ReactAgentError> {
        if self.config.disable_compaction {
            return Err(AgentError::InvalidInput("compaction is disabled".into()).into());
        }
        self.compaction_request_id = None;
        let window = self.context_window().await?;
        let inference = self.inference_config.clone();
        self.compact(context, tool_executor, window, inference.as_ref())
            .await?;
        Ok(())
    }

    pub async fn run(
        &mut self,
        context: &mut ReactContext,
        tool_executor: &dyn ToolExecutor,
    ) -> Result<(), ReactAgentError> {
        self.executor_request_id = None;
        self.compaction_request_id = None;
        let mut exceptions = 0;
        let mut retry_delay = Duration::ZERO;
        let mut incomplete_completions = 0;
        for iteration in 0..self.config.max_iterations {
            if !retry_delay.is_zero() {
                tokio::time::sleep(retry_delay).await;
            }
            match self.step(context, tool_executor).await {
                Ok(StepOutcome::InvalidToolArguments) => {
                    incomplete_completions = 0;
                    admit_queued_inputs(context, Admit::Steering).await?;
                }
                Ok(outcome) => {
                    exceptions = 0;
                    retry_delay = Duration::ZERO;
                    incomplete_completions = 0;
                    let complete = outcome == StepOutcome::Complete;
                    // A follow-up taken with no iteration left to answer it would be lost.
                    let another_step = iteration + 1 < self.config.max_iterations;
                    let admit = if complete && another_step {
                        Admit::SteeringOrElseFollowUp
                    } else {
                        Admit::Steering
                    };
                    if !admit_queued_inputs(context, admit).await? && complete {
                        context.on_turn_end(tool_executor.tools()).await?;
                        return Ok(());
                    }
                    continue;
                }
                Err(ReactAgentError::IncompleteCompletion) => {
                    incomplete_completions += 1;
                    if incomplete_completions >= 3 {
                        return Err(ReactAgentError::IncompleteCompletion);
                    }
                    context
                        .push(AgentEvent::Entries(vec![log_message(
                            "model returned no tool call or final answer; retrying at most twice",
                            "warning",
                        )]))
                        .await?;
                    continue;
                }
                Err(error @ ReactAgentError::Model(LlmError::ContextOverflow(_)))
                    if self.config.disable_compaction =>
                {
                    return Err(error);
                }
                Err(error) if error.is_retryable() => {
                    context
                        .push(AgentEvent::Entries(vec![log_message(
                            &error.to_string(),
                            "error",
                        )]))
                        .await?;
                }
                Err(error) => return Err(error),
            }
            exceptions += 1;
            retry_delay = retry_delay.saturating_add(Duration::from_secs(1));
            if self.config.max_exceptions > 0 && exceptions >= self.config.max_exceptions {
                context
                    .push(AgentEvent::Entries(vec![assistant_text(&format!(
                        "Reached the maximum of {} exceptions without completing the task.",
                        self.config.max_exceptions
                    ))]))
                    .await?;
                return Err(ReactAgentError::RetriesExhausted(exceptions));
            }
        }
        context
            .push(AgentEvent::Entries(vec![assistant_text(&format!(
                "Reached the maximum of {} iterations without completing the task.",
                self.config.max_iterations
            ))]))
            .await?;
        context.on_turn_end(tool_executor.tools()).await?;
        Ok(())
    }

    async fn step(
        &mut self,
        context: &mut ReactContext,
        tool_executor: &dyn ToolExecutor,
    ) -> Result<StepOutcome, ReactAgentError> {
        if let Some(inference) = context.execution().inference_config() {
            self.update_inference(inference);
        }
        let context_window = self.context_window().await?;
        if let Some(warning) = self.context_window_warning.take() {
            context
                .push(AgentEvent::Entries(vec![AgentMessage {
                    payload: Some(agent_message::Payload::Log(LogRecord {
                        level: "warning".to_string(),
                        text: warning,
                    })),
                    ..AgentMessage::default()
                }]))
                .await?;
        }
        let inference = self.inference_config.clone();
        self.report_context_usage(context, tool_executor, context_window)
            .await?;
        let messages = self
            .maybe_compact(context, tool_executor, context_window, inference.as_ref())
            .await?;
        let prompt = self.prompt_tokens(context, tool_executor, context_window)?;
        let budget = self.completion_budget(context_window, prompt)?;
        let (completion, tokens_per_second, budget) = match self
            .complete(context, tool_executor, messages, budget, inference.as_ref())
            .await
        {
            Ok((completion, tokens_per_second)) => (completion, tokens_per_second, budget),
            Err(ReactAgentError::Model(LlmError::ContextOverflow(detail)))
                if !self.config.disable_compaction =>
            {
                context
                    .push(AgentEvent::Entries(vec![log_message(
                        &format!("{detail}; compacting"),
                        "warning",
                    )]))
                    .await?;
                let messages = self
                    .compact(context, tool_executor, context_window, inference.as_ref())
                    .await?;
                let budget = self.completion_budget(
                    context_window,
                    self.prompt_tokens(context, tool_executor, context_window)?,
                )?;
                let (completion, tokens_per_second) = self
                    .complete(context, tool_executor, messages, budget, inference.as_ref())
                    .await?;
                (completion, tokens_per_second, budget)
            }
            Err(error) => return Err(error),
        };
        let calls = completion.message.tool_calls.clone();
        let truncated = completion.truncated;
        let has_answer = completion
            .message
            .content
            .as_deref()
            .is_some_and(|text| !text.trim().is_empty())
            || completion
                .message
                .refusal
                .as_deref()
                .is_some_and(|text| !text.trim().is_empty());
        context
            .push(AgentEvent::StreamFinal {
                entry: Box::new(assistant_record(completion, inference.clone())),
                tokens_per_second,
            })
            .await?;
        if !calls.is_empty() {
            self.run_tools(context, tool_executor, &calls).await?;
        }
        if !self.config.disable_compaction && truncated && budget < self.config.max_tokens {
            context
                .push(AgentEvent::Entries(vec![log_message(
                    "response was cut short by the completion budget; compacting",
                    "warning",
                )]))
                .await?;
            self.compact(context, tool_executor, context_window, inference.as_ref())
                .await?;
        }
        if calls.is_empty() && (!has_answer || truncated) {
            return Err(ReactAgentError::IncompleteCompletion);
        }
        if calls.is_empty() {
            return Ok(StepOutcome::Complete);
        }
        if self.config.max_exceptions > 0 && calls.iter().all(has_invalid_arguments) {
            return Ok(StepOutcome::InvalidToolArguments);
        }
        Ok(StepOutcome::ToolCalls)
    }

    async fn maybe_compact(
        &mut self,
        context: &mut ReactContext,
        tool_executor: &dyn ToolExecutor,
        context_window: usize,
        inference: Option<&InferenceConfig>,
    ) -> Result<Vec<chat_record::Message>, ReactAgentError> {
        if self.config.disable_compaction {
            context.system_prompt()?;
            return Ok(active_messages(context.entries()));
        }
        let tools = tool_executor.definitions_for(context.execution());
        let compactor = self.compactor(context_window, context.system_prompt()?, &tools)?;
        let prompt = prompt_size(context.entries(), estimate_tools(&tools));
        if compactor.should_compact(context.entries())
            || completion_budget(prompt, context_window, self.config.max_tokens).is_none()
        {
            self.compact(context, tool_executor, context_window, inference)
                .await
        } else {
            Ok(active_messages(context.entries()))
        }
    }

    async fn compact(
        &mut self,
        context: &mut ReactContext,
        tool_executor: &dyn ToolExecutor,
        context_window: usize,
        inference: Option<&InferenceConfig>,
    ) -> Result<Vec<chat_record::Message>, ReactAgentError> {
        let tools = tool_executor.definitions_for(context.execution());
        let mut system_prompt = self.snapshot_system_prompt(&tools).await?;
        let compactor = self.compactor(context_window, &system_prompt.0, &tools)?;
        context.push(AgentEvent::CompactionStarted).await?;
        let (warnings, request) = compactor.prepare(context.entries());
        if !warnings.is_empty() {
            context.push(AgentEvent::Entries(warnings)).await?;
        }
        let used_inference = if request.is_some() && self.compaction_model.is_none() {
            inference.cloned()
        } else {
            None
        };
        let sampled_summary = request.is_some();
        let completion = match request {
            Some(mut request) => {
                request.inference = used_inference.clone();
                request.metadata = Some(CompletionMetadata {
                    session_id: context.session_id().to_owned(),
                    request_id: *self.compaction_request_id.get_or_insert_with(Uuid::new_v4),
                    purpose: CompletionPurpose::Compaction,
                });
                let completion = self.summarize(request).await?;
                self.compaction_request_id = None;
                Some(completion)
            }
            None => None,
        };
        let mut compaction = compactor.finish(context.entries(), completion)?;
        if sampled_summary {
            compaction.model = used_inference
                .as_ref()
                .filter(|config| !config.model.is_empty())
                .map_or_else(
                    || self.compaction_model().model().to_string(),
                    |config| config.model.clone(),
                );
            compaction.inference = used_inference;
        }
        // Sample once after summarization. Never wait for a daemon or change the active catalog before append.
        let pending = self.compaction_refresh.as_ref().and_then(|refresh| {
            let snapshot = refresh.pending.borrow().clone()?;
            let mut config = (*refresh.base).clone();
            config.resolved.as_mut()?.replace_personal(&snapshot);
            let (prompt, mut report) = build_system_prompt(&config);
            self.validate_budget(context_window, &prompt, &tools).ok()?;
            update_tool_report(&mut report, &tools);
            system_prompt = (prompt, report);
            Some((snapshot, config))
        });
        let tool_tokens = estimate_tools(&tools);
        let mut window =
            self.context_window_record(inference.cloned(), system_prompt, Some(compaction));
        if let Some(agent_message::Payload::ContextWindow(record)) = &mut window.payload {
            record.refreshed_context = pending
                .as_ref()
                .map(|(snapshot, _)| snapshot.clone())
                .or_else(|| {
                    context
                        .entries()
                        .iter()
                        .rev()
                        .find_map(|entry| match &entry.payload {
                            Some(agent_message::Payload::ContextWindow(w)) => {
                                w.refreshed_context.clone()
                            }
                            _ => None,
                        })
                });
        }
        measure_compaction(context.entries(), &mut window, tool_tokens);
        context.push(AgentEvent::Entries(vec![window])).await?;
        if let (Some(refresh), Some((_, config))) = (&self.compaction_refresh, pending) {
            if let Some(resolved) = &config.resolved {
                refresh.active.send_replace(resolved.clone());
            }
            self.system_prompt = config;
        }
        context.strip_before_active_window()?;
        // Compaction changes the input, so the next executor call is not a retry.
        self.executor_request_id = None;
        context
            .push(AgentEvent::ContextUsage(context_usage(
                context.entries(),
                tool_tokens,
                context_window,
            )))
            .await?;
        Ok(active_messages(context.entries()))
    }

    async fn complete(
        &mut self,
        context: &mut ReactContext,
        tool_executor: &dyn ToolExecutor,
        messages: Vec<chat_record::Message>,
        max_tokens: usize,
        inference: Option<&InferenceConfig>,
    ) -> Result<(Completion, Option<f64>), ReactAgentError> {
        let started = Instant::now();
        let events = self.model.stream(CompletionRequest {
            messages,
            tools: tool_executor.definitions_for(context.execution()),
            max_tokens: Some(max_tokens.try_into().unwrap_or(u32::MAX)),
            inference: inference.cloned(),
            metadata: Some(CompletionMetadata {
                session_id: context.session_id().to_owned(),
                request_id: *self.executor_request_id.get_or_insert_with(Uuid::new_v4),
                purpose: CompletionPurpose::Executor,
            }),
        });
        futures_util::pin_mut!(events);
        let mut final_completion = None;
        while let Some(event) = events.next().await {
            let event = match event {
                Ok(event) => event,
                Err(error) => {
                    context.push(AgentEvent::StreamAborted).await?;
                    return Err(error.into());
                }
            };
            if final_completion.is_some() && !matches!(event, StreamEvent::Final(_)) {
                context.push(AgentEvent::StreamAborted).await?;
                return Err(ReactAgentError::InvalidStream(
                    "stream produced a partial after its final message".to_string(),
                ));
            }
            match event {
                StreamEvent::Content(content) => {
                    context.push(AgentEvent::StreamContent(content)).await?
                }
                StreamEvent::Reasoning(reasoning) => {
                    context.push(AgentEvent::StreamReasoning(reasoning)).await?
                }
                StreamEvent::Refusal(refusal) => {
                    context.push(AgentEvent::StreamRefusal(refusal)).await?
                }
                StreamEvent::ToolCall(tool_call) => {
                    context.push(AgentEvent::StreamToolCall(tool_call)).await?
                }
                StreamEvent::OutputTokens(completion_tokens) => {
                    context
                        .push(AgentEvent::StreamUsage(mirror_protocol::StreamUsage {
                            completion_tokens,
                            elapsed_seconds: started.elapsed().as_secs_f64(),
                        }))
                        .await?;
                }
                StreamEvent::Final(completion) => {
                    if final_completion.replace(completion).is_some() {
                        context.push(AgentEvent::StreamAborted).await?;
                        return Err(ReactAgentError::InvalidStream(
                            "stream produced more than one final message".to_string(),
                        ));
                    }
                }
            }
        }
        let Some(completion) = final_completion else {
            context.push(AgentEvent::StreamAborted).await?;
            return Err(ReactAgentError::InvalidStream(
                "stream produced no final message".to_string(),
            ));
        };
        self.executor_request_id = None;
        let elapsed = started.elapsed().as_secs_f64();
        let tokens_per_second = completion.usage.as_ref().and_then(|usage| {
            (elapsed > 0.0 && usage.completion_tokens > 0)
                .then_some(usage.completion_tokens as f64 / elapsed)
        });
        Ok((completion, tokens_per_second))
    }

    async fn summarize(&self, request: CompletionRequest) -> Result<Completion, ReactAgentError> {
        let events = self.compaction_model().stream(request);
        futures_util::pin_mut!(events);
        let mut completion = None;
        while let Some(event) = events.next().await {
            let event = event?;
            if completion.is_some() && !matches!(event, StreamEvent::Final(_)) {
                return Err(ReactAgentError::InvalidStream(
                    "summarization stream produced a partial after its final message".to_string(),
                ));
            }
            if let StreamEvent::Final(final_completion) = event {
                if final_completion.truncated {
                    return Err(ReactAgentError::InvalidStream(
                        "summarization stream produced a truncated final message".to_string(),
                    ));
                }
                if completion.replace(final_completion).is_some() {
                    return Err(ReactAgentError::InvalidStream(
                        "summarization stream produced more than one final message".to_string(),
                    ));
                }
            }
        }
        completion.ok_or_else(|| {
            ReactAgentError::InvalidStream(
                "summarization stream produced no final message".to_string(),
            )
        })
    }

    async fn run_tools(
        &self,
        context: &mut ReactContext,
        tool_executor: &dyn ToolExecutor,
        calls: &[ToolCall],
    ) -> Result<(), ReactAgentError> {
        let batch_id = Uuid::new_v4();
        let execution = context.execution().clone().for_tool_execution();
        let mut decisions = Vec::with_capacity(calls.len());
        let mut traces = calls
            .iter()
            .map(|call| {
                let tool = call.function.as_ref().and_then(|function| {
                    tool_executor
                        .tools()
                        .iter()
                        .find(|tool| tool.name() == function.name)
                });
                ToolTrace::new(tool.map(AsRef::as_ref), call, &execution)
            })
            .collect::<Vec<_>>();
        for (index, call) in calls.iter().enumerate() {
            let kind = call.function.as_ref().and_then(|function| {
                if tool_executor.always_asks(&function.name) {
                    Some(ApprovalKind::AlwaysAsk)
                } else if tool_executor.needs_approval(&function.name, &function.arguments) {
                    Some(ApprovalKind::Ordinary)
                } else {
                    None
                }
            });
            let approval = self
                .approve_tool(context, &execution, call, kind)
                .instrument(traces[index].span.clone())
                .await;
            if approval.is_err() {
                for trace in &mut traces {
                    trace.finish("error", ());
                }
            }
            match approval {
                Ok(decision) => {
                    if !decision.approved {
                        traces[index].finish("rejected", ());
                    }
                    decisions.push(decision);
                }
                Err(error @ ReactAgentError::ToolExecutor(ToolExecutorError::PreTool(_))) => {
                    // No call has executed yet; close the entire persisted batch before failing the turn.
                    let replies = calls
                        .iter()
                        .map(|call| tool_record(call, ToolOutput::error(error.to_string())))
                        .collect();
                    context.push(AgentEvent::Entries(replies)).await?;
                    return Err(error);
                }
                Err(error) => return Err(error),
            }
        }
        let allowed = decisions
            .iter()
            .map(|decision| decision.approved)
            .collect::<Vec<_>>();
        let dispatched = tool_executor.execute(batch_id, calls, &allowed, &execution);
        let outputs = tool_trace::dispatch(batch_id, traces, &allowed, dispatched).await?;
        if outputs.len() != calls.len() {
            return Err(ToolExecutorError::ResultCount {
                expected: calls.len(),
                actual: outputs.len(),
            }
            .into());
        }
        let replies = calls
            .iter()
            .zip(outputs)
            .zip(decisions)
            .map(|((call, output), decision)| {
                let output = decision.denial_message().map_or(output, ToolOutput::error);
                tool_record(call, output)
            })
            .collect();
        context.push(AgentEvent::Entries(replies)).await?;
        execution
            .check_pre_tool_hooks()
            .map_err(ToolExecutorError::from)?;
        Ok(())
    }

    async fn approve_tool(
        &self,
        context: &mut ReactContext,
        execution: &crate::ExecutionContext,
        call: &ToolCall,
        kind: Option<ApprovalKind>,
    ) -> Result<ApprovalDecision, ReactAgentError> {
        let decision = if let Some(reason) = execution
            .review_tool(call)
            .await
            .map_err(ToolExecutorError::from)?
        {
            ApprovalDecision {
                reason: Some(reason),
                ..ApprovalDecision::new(false, ApprovalSource::Unspecified)
            }
        } else if let Some(kind) = kind {
            context
                .push(AgentEvent::Entries(vec![AgentMessage::tool_approval(
                    call,
                    ToolApprovalOutcome::Requested,
                    ApprovalSource::Unspecified,
                )]))
                .await?;
            if kind == ApprovalKind::Ordinary
                && context.execution().approval_mode() == AgentApprovalMode::Auto
            {
                self.classified_decision(context, call).await?
            } else {
                context.execution().approval_decision(call, kind).await?
            }
        } else {
            ApprovalDecision::new(true, ApprovalSource::NotRequired)
        };
        let outcome = if decision.approved {
            ToolApprovalOutcome::Approved
        } else {
            ToolApprovalOutcome::Denied
        };
        context
            .push(AgentEvent::Entries(vec![AgentMessage::tool_approval(
                call,
                outcome,
                decision.source,
            )]))
            .await?;
        Ok(decision.acknowledge())
    }

    async fn classified_decision(
        &self,
        context: &mut ReactContext,
        call: &ToolCall,
    ) -> Result<ApprovalDecision, ReactAgentError> {
        let verdict = match self
            .inference_provider
            .config_for(self.inference_config.as_ref())
        {
            Ok(session) => {
                auto_approval::classify(
                    &self.model,
                    auto_approval::inference(&session),
                    context.entries(),
                    call,
                )
                .await
            }
            Err(_) => Verdict::Unavailable,
        };
        let denied = {
            let mut denials = self
                .denials
                .lock()
                .unwrap_or_else(|error| error.into_inner());
            match verdict {
                Verdict::Allow => {
                    denials.allowed();
                    return Ok(ApprovalDecision::new(true, ApprovalSource::Classifier));
                }
                Verdict::Block => denials.deny(),
                Verdict::Unavailable => false,
            }
        };
        if denied {
            return Ok(ApprovalDecision {
                reason: Some(auto_approval::denial_reason()),
                ..ApprovalDecision::new(false, ApprovalSource::Classifier)
            });
        }
        let decision = context
            .execution()
            .approval_decision(call, ApprovalKind::Ordinary)
            .await?;
        if decision.approved {
            self.denials
                .lock()
                .unwrap_or_else(|error| error.into_inner())
                .allowed();
        }
        Ok(decision)
    }

    fn compaction_model(&self) -> &Model {
        self.compaction_model.as_ref().unwrap_or(&self.model)
    }

    async fn report_context_usage(
        &self,
        context: &mut ReactContext,
        tool_executor: &dyn ToolExecutor,
        context_window: usize,
    ) -> Result<(), ReactAgentError> {
        let tool_tokens = self.checked_tool_tokens(context, tool_executor, context_window)?;
        context
            .push(AgentEvent::ContextUsage(context_usage(
                context.entries(),
                tool_tokens,
                context_window,
            )))
            .await?;
        Ok(())
    }

    fn prompt_tokens(
        &self,
        context: &ReactContext,
        tool_executor: &dyn ToolExecutor,
        context_window: usize,
    ) -> Result<usize, ReactAgentError> {
        let tool_tokens = self.checked_tool_tokens(context, tool_executor, context_window)?;
        Ok(prompt_size(context.entries(), tool_tokens))
    }

    fn checked_tool_tokens(
        &self,
        context: &ReactContext,
        tool_executor: &dyn ToolExecutor,
        context_window: usize,
    ) -> Result<usize, ReactAgentError> {
        let system_prompt = context.system_prompt()?;
        let tools = tool_executor.definitions_for(context.execution());
        if !self.config.disable_compaction {
            self.compactor(context_window, system_prompt, &tools)?;
        }
        Ok(estimate_tools(&tools))
    }

    fn completion_budget(
        &self,
        context_window: usize,
        prompt: usize,
    ) -> Result<usize, ReactAgentError> {
        if self.config.disable_compaction {
            let room = context_window.saturating_sub(prompt);
            if room == 0 {
                return Err(LlmError::ContextOverflow(format!(
                    "prompt ({prompt}) exhausts context window ({context_window}); compaction is disabled"
                ))
                .into());
            }
            return Ok(self.config.max_tokens.min(room));
        }
        completion_budget(prompt, context_window, self.config.max_tokens).ok_or_else(|| {
            ReactAgentError::NeedsCompaction(format!(
                "prompt ({prompt}) leaves no room under boundary={}",
                boundary(context_window)
            ))
        })
    }

    fn context_window_record(
        &self,
        inference: Option<InferenceConfig>,
        system_prompt: (String, SystemPromptReport),
        compaction: Option<Compaction>,
    ) -> AgentMessage {
        AgentMessage {
            inference,
            payload: Some(agent_message::Payload::ContextWindow(ContextWindowRecord {
                metadata: None,
                system_prompt: system_prompt.0,
                system_prompt_report: Some(system_prompt.1),
                refreshed_context: None,
                compaction,
            })),
            ..AgentMessage::default()
        }
    }
}

fn has_invalid_arguments(call: &ToolCall) -> bool {
    call.function.as_ref().is_some_and(|function| {
        !function.arguments.trim().is_empty()
            && serde_json::from_str::<serde_json::Value>(&function.arguments).is_err()
    })
}

fn update_tool_report(report: &mut SystemPromptReport, tools: &[ToolDefinition]) {
    report.tool_tokens = Some(estimate_tools(tools) as u64);
    report.tools = tools
        .iter()
        .map(|tool| mirror_protocol::system_prompt_report::Part {
            source: tool.name.clone(),
            estimated_tokens: estimate_tools(std::slice::from_ref(tool)) as u64,
        })
        .collect();
}

#[derive(Debug, Clone, Copy)]
pub struct ReactAgentConfig {
    pub max_iterations: usize,
    pub max_exceptions: usize,
    pub compaction_threshold: Option<usize>,
    pub disable_compaction: bool,
    pub max_tokens: usize,
    pub tool_result_max_chars: usize,
}

impl Default for ReactAgentConfig {
    fn default() -> Self {
        Self {
            max_iterations: usize::MAX,
            max_exceptions: 5,
            compaction_threshold: None,
            disable_compaction: false,
            max_tokens: 64_000,
            tool_result_max_chars: 2000,
        }
    }
}

#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum ReactAgentError {
    #[error(transparent)]
    Model(#[from] LlmError),
    #[error(transparent)]
    Context(#[from] ReactContextError),
    #[error(transparent)]
    Execution(#[from] ExecutionContextError),
    #[error(transparent)]
    ToolExecutor(#[from] ToolExecutorError),
    #[error(transparent)]
    Agent(#[from] AgentError),
    #[error("model context requires compaction: {0}")]
    NeedsCompaction(String),
    #[error("invalid model stream: {0}")]
    InvalidStream(String),
    #[error("model returned no complete final answer or tool call after bounded retries")]
    IncompleteCompletion,
    #[error("stopped after {0} consecutive failed model steps")]
    RetriesExhausted(usize),
}

/// `None` when a local model is not loaded yet, which is not a failure to report.
fn not_loaded_as_none<T>(result: Result<T, ReactAgentError>) -> Result<Option<T>, ReactAgentError> {
    match result {
        Err(ReactAgentError::Model(LlmError::ModelNotLoaded)) => Ok(None),
        other => other.map(Some),
    }
}

impl ReactAgentError {
    /// A bounded name for the failure, for span, log and turn-end fields.
    pub fn kind(&self) -> &'static str {
        match self {
            Self::Model(LlmError::Request(_)) => "model_request",
            Self::Model(LlmError::ContextOverflow(_)) => "context_overflow",
            Self::Model(LlmError::Format(_)) => "model_format",
            Self::Model(LlmError::ModelNotLoaded) => "model_not_loaded",
            Self::Context(_) => "context",
            Self::Execution(_) => "execution",
            Self::ToolExecutor(_) => "tool_executor",
            Self::Agent(_) => "agent",
            Self::NeedsCompaction(_) => "needs_compaction",
            Self::InvalidStream(_) => "invalid_stream",
            Self::IncompleteCompletion => "incomplete_completion",
            Self::RetriesExhausted(_) => "retries_exhausted",
        }
    }

    fn is_retryable(&self) -> bool {
        if matches!(
            self,
            Self::Agent(AgentError::InvalidConfiguration(_)) | Self::Model(LlmError::Format(_))
        ) {
            return false;
        }
        matches!(
            self,
            Self::Model(_) | Self::Agent(_) | Self::NeedsCompaction(_) | Self::InvalidStream(_)
        )
    }
}

/// Commit the queued inputs `admit` allows and report whether they give the
/// model something to answer.
async fn admit_queued_inputs(
    context: &mut ReactContext,
    admit: Admit,
) -> Result<bool, ReactAgentError> {
    let pending = match context.take_inputs(admit).await {
        Ok(pending) => pending,
        // A failed read leaves the inbox holding its inputs, so whoever reads
        // next still finds them.
        Err(ReactContextError::Store(crate::StoreError::Persistence(error))) => {
            tracing::warn!(%error, "could not read queued inputs; the turn goes on without them");
            Vec::new()
        }
        Err(error) => return Err(error.into()),
    };
    if pending.is_empty() {
        return Ok(false);
    }
    if let Some(inbox) = context.inbox() {
        let turn = tracing::Span::current();
        for origin in pending.iter().flat_map(crate::turn_trace::input_origins) {
            inbox.link_input_origin(&turn, origin);
        }
    }
    // What the hooks add after the inputs can give the model something to answer too.
    let start = context.entries().len();
    context.push(AgentEvent::Entries(pending)).await?;
    Ok(context.entries()[start..]
        .iter()
        .any(|entry| !entry.to_llm_messages().is_empty()))
}

fn chat_record_message(message: chat_record::Message) -> AgentMessage {
    AgentMessage {
        payload: Some(agent_message::Payload::Chat(ChatRecord {
            message: Some(message),
            success: true,
            ..ChatRecord::default()
        })),
        ..AgentMessage::default()
    }
}

fn assistant_record(completion: Completion, inference: Option<InferenceConfig>) -> AgentMessage {
    AgentMessage {
        inference,
        payload: Some(agent_message::Payload::Chat(ChatRecord {
            message: Some(chat_record::Message::Assistant(completion.message)),
            usage: completion.usage,
            success: true,
            truncated: completion.truncated,
            ..ChatRecord::default()
        })),
        ..AgentMessage::default()
    }
}

fn assistant_text(content: &str) -> AgentMessage {
    chat_record_message(chat_record::Message::Assistant(AssistantMessage {
        content: Some(content.to_string()),
        ..AssistantMessage::default()
    }))
}

fn log_message(text: &str, level: &str) -> AgentMessage {
    AgentMessage {
        payload: Some(agent_message::Payload::Log(LogRecord {
            level: level.to_string(),
            text: text.to_string(),
        })),
        ..AgentMessage::default()
    }
}

fn tool_record(call: &ToolCall, result: ToolOutput) -> AgentMessage {
    AgentMessage {
        metadata: result.metadata(),
        payload: Some(agent_message::Payload::Chat(ChatRecord {
            message: Some(chat_record::Message::Tool(ToolMessage {
                tool_call_id: call.id.clone(),
                content: result.content,
                name: call.function.as_ref().map(|function| function.name.clone()),
            })),
            display: result.display,
            success: result.success,
            ..ChatRecord::default()
        })),
        ..AgentMessage::default()
    }
}

#[cfg(test)]
#[path = "agent_test.rs"]
mod tests;
