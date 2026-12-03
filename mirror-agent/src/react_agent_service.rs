use std::collections::HashMap;
use std::collections::HashSet;
use std::future;
use std::future::Future;
use std::panic::AssertUnwindSafe;
use std::path::PathBuf;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::Duration;

use crate::tools::ToolOutput;
use crate::Store;
use crate::StoreError;
use futures_util::future::join3;
use futures_util::future::BoxFuture;
use futures_util::stream::FuturesUnordered;
use futures_util::FutureExt;
use futures_util::StreamExt;
use mirror_protocol::agent_message;
use mirror_protocol::chat_record;
use mirror_protocol::AgentMessage;
use mirror_protocol::ApprovalSource;
use mirror_protocol::ChatRecord;
use mirror_protocol::FunctionCall;
use mirror_protocol::HitlRequest;
use mirror_protocol::InferenceConfig;
use mirror_protocol::SetToolEnabled;
use mirror_protocol::SkillSummary;
use mirror_protocol::TaskResultRecord;
use mirror_protocol::ToolApprovalOutcome;
use mirror_protocol::ToolCall;
use mirror_protocol::ToolInventory;
use mirror_protocol::ToolMessage;
use mirror_protocol::TurnEndRecord;
use mirror_protocol::TurnOutcome;
use mirror_protocol::UserMessage;
use thiserror::Error;
use tokio::sync::broadcast;
use tokio::sync::mpsc;
use tokio::sync::oneshot;
use tokio::time::Instant;
use tracing::field::Empty;
use tracing::{Instrument, Span};
use uuid::Uuid;

use crate::goal;
use crate::input_payload;
use crate::providers::Llm;
use crate::providers::LlmError;
use crate::providers::ModelProviderConfig;
use crate::react::Admit;
use crate::react::AutoApprovalAvailability;
use crate::react::ContextHooks;
use crate::react::InboxRead;
use crate::react::InputGrant;
use crate::react::InputQueue;
use crate::react::ReactAgent;
use crate::react::ReactAgentError;
use crate::react::ReactContext;
use crate::react::ReactContextError;
use crate::system_prompt::Skill;
use crate::task_manager::TaskEvent;
use crate::task_manager::TaskManager;
use crate::tools::ToolExecutor;
use crate::tools::ToolExecutorError;
use crate::web::WebProviderConfig;
use crate::AgentApprovalMode;
use crate::AgentEvent;
use crate::ApprovalDecision;
use crate::ApprovalHook;
use crate::ApprovalKind;
use crate::ApprovalRequest;
use crate::ExecutionContext;
use crate::ExecutionContextInput;
use crate::HostToolRequest;
use crate::Inbox;
use crate::InboxAdmission;
use crate::MentionedSkills;
use crate::TaskInfo;
use crate::TaskManagerHandle;
use crate::ToolAccess;

pub struct ReactAgentService<Model> {
    agent: ReactAgent<Model>,
    tool_executor: Box<dyn ToolExecutor>,
    busy: Arc<AtomicBool>,
    context: ReactContext,
    context_events: mpsc::UnboundedReceiver<AgentEvent>,
    execution_input: ExecutionContextInput,
    approval_mode_store: Option<Arc<dyn ApprovalModeStore>>,
    auto_approval: AutoApprovalAvailability,
    approval_requests: mpsc::UnboundedReceiver<ApprovalRequest>,
    host_tool_requests: Option<mpsc::UnboundedReceiver<HostToolRequest>>,
    commands: mpsc::UnboundedReceiver<Command>,
    events: broadcast::Sender<ReactServiceEvent>,
    tasks: TaskManagerHandle,
    task_events: mpsc::UnboundedReceiver<TaskEvent>,
    pending_approvals: PendingApprovals,
    approval_resolutions: FuturesUnordered<BoxFuture<'static, ()>>,
    pending_host_tools: HashMap<String, PendingHostTool>,
    external_tools: Vec<oneshot::Sender<()>>,
    inputs: HashMap<String, agent_message::Payload>,
    /// The inputs waiting for a turn, and the running turn's requests for them.
    queue: InputQueue,
    requested_inputs: mpsc::UnboundedReceiver<Admit>,
    granted_inputs: mpsc::UnboundedSender<InputGrant>,
    inbox: Option<Arc<dyn Inbox>>,
    resume_turn: bool,
    goals_enabled: bool,
}

/// Select a model for later requests, refusing one the session's provider cannot serve.
fn apply_inference(
    default: &ModelProviderConfig,
    input: &ExecutionContextInput,
    inference: InferenceConfig,
) -> Result<(), ReactServiceError> {
    default
        .for_inference(&inference)
        .map_err(ReactServiceError::InvalidInference)?;
    input.set_inference_config(Some(inference));
    Ok(())
}

/// Where a worker lists a tool: among top-level tools, or only in the nested inventory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ToolListing {
    TopLevel,
    Nested,
}

impl ToolListing {
    fn includes_nested(self) -> bool {
        matches!(self, Self::Nested)
    }
}

/// The Agent Skills format's limit on a skill's `description`, in characters.
const MAX_SKILL_DESCRIPTION_CHARS: usize = 1024;
/// Encoded skill summaries' share of a `ToolInventory`, well under the 10 MiB message limit
/// that workers and the daemon enforce, since an oversized inventory fails the session.
const MAX_SKILL_SUMMARY_BYTES: usize = 1024 * 1024;

/// Summarize skills for `ToolInventory` within its byte budget, in load order.
///
/// Descriptions are flattened to one line and cut to the format's limit; skill files read
/// without a size cap, and commands keep their raw frontmatter. Skills past the budget are
/// left out of the list but stay invocable.
fn skill_summaries(skills: &[Skill]) -> Arc<[SkillSummary]> {
    let mut remaining = MAX_SKILL_SUMMARY_BYTES;
    let mut summaries = Vec::with_capacity(skills.len());
    for skill in skills {
        let summary = SkillSummary {
            name: skill.name.clone(),
            // Built lazily, so a long description is never copied whole.
            description: skill
                .description
                .split_whitespace()
                .flat_map(|word| std::iter::once(' ').chain(word.chars()))
                .skip(1)
                .take(MAX_SKILL_DESCRIPTION_CHARS)
                .collect(),
        };
        // The entry as `ToolInventory.skills` encodes it: tag, length, then the message.
        let length = prost::Message::encoded_len(&summary);
        let Some(left) = remaining.checked_sub(1 + prost::length_delimiter_len(length) + length)
        else {
            tracing::warn!(
                listed = summaries.len(),
                total = skills.len(),
                "skill list exceeds its inventory budget"
            );
            break;
        };
        remaining = left;
        summaries.push(summary);
    }
    summaries.into()
}

// The receiver stays alive while a CallTool future is owned outside the actor, including cancellation.
fn track_external_tool(
    active: &mut Vec<oneshot::Sender<()>>,
    execution: BoxFuture<'static, Result<ToolOutput, ToolExecutorError>>,
) -> BoxFuture<'static, Result<ToolOutput, ToolExecutorError>> {
    active.retain(|tool| !tool.is_closed());
    let (sender, receiver) = oneshot::channel();
    active.push(sender);
    Box::pin(async move {
        let result = execution.await;
        drop(receiver);
        result
    })
}

const INBOX_READ_RETRY_DELAYS: [Duration; 4] = [
    Duration::from_millis(250),
    Duration::from_secs(1),
    Duration::from_secs(5),
    Duration::from_secs(10),
];

#[derive(Clone)]
pub struct ReactAgentServiceHandle {
    goals_enabled: bool,
    session_id: String,
    records_turn_ends: bool,
    busy: Arc<AtomicBool>,
    commands: mpsc::UnboundedSender<Command>,
    events: broadcast::Sender<ReactServiceEvent>,
    observers: Arc<AtomicUsize>,
    skills: Arc<[SkillSummary]>,
    pub compaction_refresh: Option<crate::system_prompt::CompactionRefresh>,
}

pub struct ServiceObserver {
    events: broadcast::Receiver<ReactServiceEvent>,
    observers: Arc<AtomicUsize>,
}

#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum ReactServiceEvent {
    Agent(AgentEvent),
    HitlRequest(HitlRequest),
    HitlResolved { call_id: String, approved: bool },
    TaskUpdated(TaskInfo),
    TaskAgentEvent(TaskInfo, Box<AgentEvent>),
    HostToolCall(ToolCall),
    TurnStarted { turn_id: Option<String> },
    TurnCompleted,
    TurnInterrupted,
    TurnError(String),
    InputRejected { message_id: String },
    ToolInventory(ToolInventory),
    Closed,
}

#[derive(Debug, Error)]
#[non_exhaustive]
pub enum ReactServiceError {
    #[error("agent service closed")]
    Closed,
    #[error("cannot modify the conversation while a turn is running")]
    ConversationBusy,
    #[error("message ID {0:?} was reused for different input")]
    MessageIdConflict(String),
    #[error(transparent)]
    Store(#[from] StoreError),
    #[error("agent failed: {0}")]
    Agent(String),
    #[error("{0}")]
    ApprovalModeUnavailable(String),
    #[error(transparent)]
    InvalidInference(LlmError),
}

#[derive(Debug, Clone, PartialEq)]
pub struct LiveSettings {
    pub disabled_tools: std::collections::BTreeSet<String>,
    pub web_provider: Option<WebProviderConfig>,
    pub inference: Option<InferenceConfig>,
    pub approval_mode: AgentApprovalMode,
}

impl LiveSettings {
    fn of(input: &ExecutionContextInput) -> Self {
        Self {
            disabled_tools: input.tool_access().disabled,
            web_provider: input.web_provider(),
            inference: input.inference_config(),
            approval_mode: input.approval_mode(),
        }
    }
}

enum Command {
    InspectTools {
        include_nested: bool,
        response: oneshot::Sender<BoxFuture<'static, ToolInventory>>,
    },
    SetToolEnabled {
        change: SetToolEnabled,
        result: oneshot::Sender<Result<(), ReactServiceError>>,
    },
    ForkWorkspace {
        checkpoints: crate::Checkpoints,
        destination: PathBuf,
        name: String,
        response: oneshot::Sender<Result<(u64, PathBuf), ReactServiceError>>,
    },
    CallTool {
        name: String,
        arguments: String,
        web_provider: Option<WebProviderConfig>,
        response: oneshot::Sender<BoxFuture<'static, Result<ToolOutput, ToolExecutorError>>>,
    },
    GetMessages {
        offset: u64,
        limit: u32,
        response: oneshot::Sender<Result<(Vec<AgentMessage>, u64), ReactServiceError>>,
    },
    Execute {
        message: Box<AgentMessage>,
        origin: Span,
        accepted: Option<oneshot::Sender<Result<(), ReactServiceError>>>,
    },
    Compact(oneshot::Sender<Result<(), ReactServiceError>>),
    Interrupt(oneshot::Sender<bool>),
    RespondToHitl {
        call_id: String,
        approved: bool,
        source: ApprovalSource,
        reason: Option<String>,
        result: oneshot::Sender<bool>,
    },
    RespondToHostTool {
        call_id: String,
        response: ToolOutput,
        result: oneshot::Sender<bool>,
    },
    CancelTask {
        task_id: String,
        result: oneshot::Sender<Result<bool, ReactServiceError>>,
    },
    Withdraw {
        message_id: String,
        result: oneshot::Sender<Result<bool, ReactServiceError>>,
    },
    DetachTools {
        task_id: Option<String>,
        result: oneshot::Sender<Result<usize, ReactServiceError>>,
    },
    PendingApprovals(oneshot::Sender<Vec<HitlRequest>>),
    Settings(oneshot::Sender<LiveSettings>),
    SetApprovalMode {
        mode: AgentApprovalMode,
        requested: bool,
        result: oneshot::Sender<Result<(), ReactServiceError>>,
    },
    SetInferenceConfig {
        inference: InferenceConfig,
        result: oneshot::Sender<Result<(), ReactServiceError>>,
    },
    SetWebProvider {
        provider: WebProviderConfig,
        result: oneshot::Sender<()>,
    },
    CloseIfIdle(oneshot::Sender<bool>),
    Ring,
    Close(oneshot::Sender<()>),
    Abandon(oneshot::Sender<()>),
}

#[derive(Debug)]
enum OperationOutcome {
    Completed,
    Failed(OperationFailure),
    Interrupted,
    Closing {
        persist_pending: bool,
        response: oneshot::Sender<()>,
    },
}

/// Why an operation failed: a bounded kind for grouping and the message shown to clients.
#[derive(Debug)]
struct OperationFailure {
    kind: &'static str,
    message: String,
}

/// A decision a client still owes, with the call it was asked about.
struct PendingApproval {
    call: ToolCall,
    kind: ApprovalKind,
    response: oneshot::Sender<ApprovalDecision>,
}

type PendingApprovals = HashMap<String, PendingApproval>;

struct PendingHostTool {
    response: oneshot::Sender<ToolOutput>,
    deadline: Instant,
}

/// Durable home for a session's approval mode, written before a change takes effect.
pub trait ApprovalModeStore: Send + Sync {
    fn save(&self, mode: AgentApprovalMode) -> BoxFuture<'_, Result<(), StoreError>>;
}

/// The approval mode a service starts in, and where it saves later changes.
pub struct SessionApprovalMode {
    mode: AgentApprovalMode,
    store: Option<Arc<dyn ApprovalModeStore>>,
}

impl SessionApprovalMode {
    /// Start in `mode` and save every later change to `store` before applying it.
    #[must_use]
    pub fn saved(mode: AgentApprovalMode, store: Arc<dyn ApprovalModeStore>) -> Self {
        Self {
            mode,
            store: Some(store),
        }
    }
}

impl From<AgentApprovalMode> for SessionApprovalMode {
    fn from(mode: AgentApprovalMode) -> Self {
        Self { mode, store: None }
    }
}

impl<Model: Llm + 'static> ReactAgentService<Model> {
    #[allow(clippy::too_many_arguments)]
    pub async fn start(
        mut agent: ReactAgent<Model>,
        tool_executor: Box<dyn ToolExecutor>,
        mut store: Box<dyn Store>,
        session_id: impl Into<String>,
        approval_mode: impl Into<SessionApprovalMode>,
        skills: Vec<Skill>,
        mut hooks: Vec<Box<dyn ContextHooks>>,
        host_tool_requests: Option<mpsc::UnboundedReceiver<HostToolRequest>>,
        events: broadcast::Sender<ReactServiceEvent>,
        approval_parent: Option<&ExecutionContext>,
        pre_tool_hooks: Vec<crate::hooks::PreToolHook>,
    ) -> Result<(ReactAgentServiceHandle, impl Future<Output = ()> + Send), ReactServiceError> {
        let session_id = session_id.into();
        let approval_mode = approval_mode.into();
        let entries = store.load(&session_id, false).await?;
        let entries = repair_saved_history(store.as_mut(), &session_id, entries).await?;
        let inputs = entries
            .iter()
            .filter_map(|entry| input_payload(entry).map(|payload| (entry.id.clone(), payload)))
            .collect();
        let inference = entries
            .iter()
            .rev()
            .find_map(|entry| entry.inference.clone());
        let (commands, command_receiver) = mpsc::unbounded_channel();
        let (approval_hook, approval_requests) = ApprovalHook::channel();
        let (task_manager, tasks, task_events, task_runner) = TaskManager::new();
        let mut execution = ExecutionContext::new(
            approval_mode.mode,
            Some(approval_hook),
            tasks.clone(),
            approval_parent,
            agent.prompt_injection_policy(),
            pre_tool_hooks,
        );
        execution.set_session_id_if_unset(&session_id);
        let execution_input = execution.input();
        execution_input.set_inference_config(inference);
        execution_input.set_disabled_tools(ToolAccess::restore(&entries)?.disabled);
        let skill_summaries = skill_summaries(&skills);
        let compaction_refresh = agent.compaction_refresh.clone();
        let mut mentions = MentionedSkills::new(skills);
        mentions.active = compaction_refresh.as_ref().map(|r| r.active.subscribe());
        hooks.insert(0, Box::new(mentions));
        let goals_enabled = hooks
            .iter()
            .any(|hook| hook.extension() == Some(goal::EXTENSION));
        let (context, mut context_events) =
            ReactContext::new(session_id.clone(), entries, store, execution);
        let mut context = context.with_hooks(hooks);
        goal::pause(
            &mut context,
            goals_enabled,
            "Worker restarted; resume explicitly.",
        )
        .await
        .map_err(service_error)?;
        let inbox = context.inbox();
        let (input_requests, requested_inputs) = mpsc::unbounded_channel();
        let (granted_inputs, input_grants) = mpsc::unbounded_channel();
        context.set_inputs(input_requests, input_grants);
        let queue = InputQueue::new(session_id.clone(), inbox.clone());
        let records_turn_ends = inbox.is_some();
        let unfinished = match &inbox {
            Some(inbox) => inbox.has_unfinished(&session_id).await?,
            None => false,
        };
        let resume_turn = unfinished && awaits_model(context.entries());
        if unfinished && !resume_turn {
            if let Some(inbox) = &inbox {
                inbox.complete(&session_id).await?;
            }
        }
        let initialized = agent.initialize(&mut context, tool_executor.as_ref()).await;
        while let Ok(event) = context_events.try_recv() {
            publish_context_event(&events, event);
        }
        initialized.map_err(agent_error)?;
        let busy = Arc::new(AtomicBool::new(false));
        let service = Self {
            auto_approval: agent.auto_approval_availability(),
            agent,
            tool_executor,
            busy: busy.clone(),
            context,
            context_events,
            execution_input,
            approval_mode_store: approval_mode.store,
            approval_requests,
            host_tool_requests,
            commands: command_receiver,
            events: events.clone(),
            tasks: tasks.clone(),
            task_events,
            pending_approvals: HashMap::new(),
            approval_resolutions: FuturesUnordered::new(),
            pending_host_tools: HashMap::new(),
            external_tools: Vec::new(),
            inputs,
            queue,
            requested_inputs,
            granted_inputs,
            inbox,
            resume_turn,
            goals_enabled,
        };
        let runner = async move {
            join3(service.run(), task_manager.run(), task_runner).await;
        };
        Ok((
            ReactAgentServiceHandle {
                goals_enabled,
                session_id,
                records_turn_ends,
                busy,
                commands,
                events,
                observers: Arc::new(AtomicUsize::new(0)),
                skills: skill_summaries,
                compaction_refresh,
            },
            runner,
        ))
    }
}

impl ServiceObserver {
    pub async fn recv(&mut self) -> Result<ReactServiceEvent, broadcast::error::RecvError> {
        self.events.recv().await
    }
}

/// Reads a service's live settings without keeping the service running.
#[derive(Clone)]
pub struct SettingsReader {
    commands: mpsc::WeakUnboundedSender<Command>,
}

impl SettingsReader {
    pub async fn settings(&self) -> Result<LiveSettings, ReactServiceError> {
        let (result, receiver) = oneshot::channel();
        self.commands
            .upgrade()
            .ok_or(ReactServiceError::Closed)?
            .send(Command::Settings(result))
            .map_err(|_| ReactServiceError::Closed)?;
        receiver.await.map_err(|_| ReactServiceError::Closed)
    }
}

impl Drop for ServiceObserver {
    fn drop(&mut self) {
        self.observers.fetch_sub(1, Ordering::AcqRel);
    }
}

impl ReactAgentServiceHandle {
    async fn request<T>(
        &self,
        command: impl FnOnce(oneshot::Sender<T>) -> Command,
    ) -> Result<T, ReactServiceError> {
        let (result, receiver) = oneshot::channel();
        self.commands
            .send(command(result))
            .map_err(|_| ReactServiceError::Closed)?;
        receiver.await.map_err(|_| ReactServiceError::Closed)
    }

    pub fn session_id(&self) -> &str {
        &self.session_id
    }

    pub fn records_turn_ends(&self) -> bool {
        self.records_turn_ends
    }

    #[must_use]
    pub fn is_closed(&self) -> bool {
        self.commands.is_closed()
    }

    #[must_use]
    pub fn is_busy(&self) -> bool {
        self.busy.load(Ordering::Acquire)
    }

    #[must_use]
    pub fn subscriber_count(&self) -> usize {
        self.events
            .receiver_count()
            .saturating_sub(self.observers.load(Ordering::Acquire))
    }

    pub fn events(&self) -> broadcast::Receiver<ReactServiceEvent> {
        self.events.subscribe()
    }

    #[must_use]
    pub fn observe(&self) -> ServiceObserver {
        let events = self.events.subscribe();
        self.observers.fetch_add(1, Ordering::AcqRel);
        ServiceObserver {
            events,
            observers: self.observers.clone(),
        }
    }

    pub async fn open(&self) -> Result<Vec<AgentMessage>, ReactServiceError> {
        self.messages().await
    }

    pub async fn messages(&self) -> Result<Vec<AgentMessage>, ReactServiceError> {
        self.messages_page(0, u32::MAX)
            .await
            .map(|(entries, _)| entries)
    }

    pub async fn messages_page(
        &self,
        offset: u64,
        limit: u32,
    ) -> Result<(Vec<AgentMessage>, u64), ReactServiceError> {
        self.request(|response| Command::GetMessages {
            offset,
            limit,
            response,
        })
        .await?
    }

    /// Pair an idle durable conversation boundary with a new snapshot-backed checkout.
    pub async fn fork_workspace(
        &self,
        checkpoints: crate::Checkpoints,
        destination: PathBuf,
        name: String,
    ) -> Result<(u64, PathBuf), ReactServiceError> {
        self.request(|response| Command::ForkWorkspace {
            checkpoints,
            destination,
            name,
            response,
        })
        .await?
    }

    /// Inspect tools and invocable skills without a model turn; nested inventory may
    /// contact external servers.
    pub async fn inspect_tools(
        &self,
        include_nested: bool,
    ) -> Result<ToolInventory, ReactServiceError> {
        let mut inventory = self
            .request(|response| Command::InspectTools {
                include_nested,
                response,
            })
            .await?
            .await;
        inventory.skills = self.compaction_refresh.as_ref().map_or_else(
            || self.skills.to_vec(),
            |r| skill_summaries(&r.active.borrow().skills).to_vec(),
        );
        Ok(inventory)
    }

    /// Persist a chat-local access change while idle, independently of approval mode.
    pub async fn set_tool_enabled(&self, change: SetToolEnabled) -> Result<(), ReactServiceError> {
        let Some(listing) = self.tool_listing(&change.name).await? else {
            return Err(ReactServiceError::Agent(format!(
                "unknown tool: {}",
                change.name
            )));
        };
        self.request(|result| Command::SetToolEnabled { change, result })
            .await??;
        let inventory = self.inspect_tools(listing.includes_nested()).await?;
        let _ = self
            .events
            .send(ReactServiceEvent::ToolInventory(inventory));
        Ok(())
    }

    /// Where the worker lists `name`, or `None` if nowhere.
    ///
    /// Reads tool availability alone; only reported inventories carry the skill list.
    async fn tool_listing(&self, name: &str) -> Result<Option<ToolListing>, ReactServiceError> {
        for listing in [ToolListing::TopLevel, ToolListing::Nested] {
            let inventory = self
                .request(|response| Command::InspectTools {
                    include_nested: listing.includes_nested(),
                    response,
                })
                .await?
                .await;
            if inventory.tools.iter().any(|tool| tool.name == name) {
                return Ok(Some(listing));
            }
        }
        Ok(None)
    }

    pub async fn call_tool(
        &self,
        name: String,
        arguments: String,
    ) -> Result<ToolOutput, ReactServiceError> {
        self.call_tool_with_web_provider(name, arguments, None)
            .await
    }

    pub async fn call_tool_with_web_provider(
        &self,
        name: String,
        arguments: String,
        web_provider: Option<WebProviderConfig>,
    ) -> Result<ToolOutput, ReactServiceError> {
        let execution = self
            .request(|response| Command::CallTool {
                name,
                arguments,
                web_provider,
                response,
            })
            .await?;
        tokio::select! {
            biased;
            () = self.commands.closed() => Err(ReactServiceError::Closed),
            result = execution => result.map_err(|error| ReactServiceError::Agent(error.to_string())),
        }
    }

    pub fn execute(&self, message: AgentMessage) -> Result<(), ReactServiceError> {
        self.queue_execute(message, None)
    }

    /// Wait until the actor admits the input: committed to the session's inbox
    /// when it has one, otherwise queued in memory.
    pub async fn accept(&self, message: AgentMessage) -> Result<(), ReactServiceError> {
        let (accepted, receipt) = oneshot::channel();
        self.queue_execute(message, Some(accepted))?;
        receipt.await.map_err(|_| ReactServiceError::Closed)?
    }

    fn queue_execute(
        &self,
        mut message: AgentMessage,
        accepted: Option<oneshot::Sender<Result<(), ReactServiceError>>>,
    ) -> Result<(), ReactServiceError> {
        validate_input(&message, self.goals_enabled)?;
        if let Some(agent_message::Payload::Chat(ChatRecord {
            message: Some(chat_record::Message::User(user)),
            ..
        })) = &mut message.payload
        {
            user.render_parts();
        }
        self.commands
            .send(Command::Execute {
                message: Box::new(message),
                origin: Span::current(),
                accepted,
            })
            .map_err(|_| ReactServiceError::Closed)
    }

    pub fn ring(&self) -> Result<(), ReactServiceError> {
        self.commands
            .send(Command::Ring)
            .map_err(|_| ReactServiceError::Closed)
    }

    pub fn interrupt(&self) -> Result<oneshot::Receiver<bool>, ReactServiceError> {
        let (result, running) = oneshot::channel();
        self.commands
            .send(Command::Interrupt(result))
            .map_err(|_| ReactServiceError::Closed)?;
        Ok(running)
    }

    pub async fn respond_to_hitl(
        &self,
        call_id: String,
        approved: bool,
        source: ApprovalSource,
    ) -> Result<bool, ReactServiceError> {
        self.respond_to_hitl_with_reason(call_id, approved, source, None)
            .await
    }

    /// Answer an approval request with an optional model-visible denial reason.
    pub async fn respond_to_hitl_with_reason(
        &self,
        call_id: String,
        approved: bool,
        source: ApprovalSource,
        reason: Option<String>,
    ) -> Result<bool, ReactServiceError> {
        self.request(|result| Command::RespondToHitl {
            call_id,
            approved,
            source,
            reason,
            result,
        })
        .await
    }

    pub async fn respond_to_host_tool(
        &self,
        call_id: String,
        response: ToolOutput,
    ) -> Result<bool, ReactServiceError> {
        self.request(|result| Command::RespondToHostTool {
            call_id,
            response,
            result,
        })
        .await
    }

    pub async fn cancel_task(&self, task_id: String) -> Result<bool, ReactServiceError> {
        self.request(|result| Command::CancelTask { task_id, result })
            .await?
    }

    /// Take back an input that is still queued. `false` once a turn has taken
    /// it.
    pub async fn withdraw(&self, message_id: String) -> Result<bool, ReactServiceError> {
        self.request(|result| Command::Withdraw { message_id, result })
            .await?
    }

    /// Accept compaction only while idle; completion uses the normal turn events.
    pub async fn compact(&self) -> Result<(), ReactServiceError> {
        self.request(Command::Compact).await?
    }

    pub async fn detach_tools(&self, task_id: Option<String>) -> Result<usize, ReactServiceError> {
        self.request(|result| Command::DetachTools { task_id, result })
            .await?
    }

    /// Calls that are still waiting for an approval decision.
    pub async fn pending_approvals(&self) -> Result<Vec<HitlRequest>, ReactServiceError> {
        self.request(Command::PendingApprovals).await
    }

    pub async fn settings(&self) -> Result<LiveSettings, ReactServiceError> {
        self.request(Command::Settings).await
    }

    #[must_use]
    pub fn settings_reader(&self) -> SettingsReader {
        SettingsReader {
            commands: self.commands.downgrade(),
        }
    }

    /// Apply `mode` once it is saved; a failed save leaves the previous mode in effect.
    pub async fn set_approval_mode(
        &self,
        mode: AgentApprovalMode,
    ) -> Result<(), ReactServiceError> {
        self.request(|result| Command::SetApprovalMode {
            mode,
            requested: true,
            result,
        })
        .await?
    }

    /// Reapply a mode this session already accepted, without requiring auto's safety check to be reachable.
    pub async fn restore_approval_mode(
        &self,
        mode: AgentApprovalMode,
    ) -> Result<(), ReactServiceError> {
        self.request(|result| Command::SetApprovalMode {
            mode,
            requested: false,
            result,
        })
        .await?
    }

    pub async fn set_web_provider(
        &self,
        provider: WebProviderConfig,
    ) -> Result<(), ReactServiceError> {
        self.request(|result| Command::SetWebProvider { provider, result })
            .await
    }

    /// Select a model for the next turn, refusing one the session's provider cannot serve.
    pub async fn set_inference_config(
        &self,
        inference: InferenceConfig,
    ) -> Result<(), ReactServiceError> {
        self.request(|result| Command::SetInferenceConfig { inference, result })
            .await?
    }

    pub async fn close(&self) -> Result<(), ReactServiceError> {
        match self.request(Command::Close).await {
            Ok(()) | Err(ReactServiceError::Closed) => Ok(()),
            Err(error) => Err(error),
        }
    }

    pub async fn close_if_idle(&self) -> Result<bool, ReactServiceError> {
        self.request(Command::CloseIfIdle).await
    }

    pub async fn abandon(&self) -> Result<(), ReactServiceError> {
        match self.request(Command::Abandon).await {
            Ok(()) | Err(ReactServiceError::Closed) => Ok(()),
            Err(error) => Err(error),
        }
    }
}

impl<Model: Llm> ReactAgentService<Model> {
    fn call_tool(
        &mut self,
        name: String,
        arguments: String,
        web_provider: Option<WebProviderConfig>,
    ) -> BoxFuture<'static, Result<ToolOutput, ToolExecutorError>> {
        track_external_tool(
            &mut self.external_tools,
            self.tool_executor.call_tool(
                name,
                arguments,
                self.context
                    .execution()
                    .clone()
                    .with_web_provider(web_provider),
            ),
        )
    }

    async fn fork_workspace(
        &mut self,
        checkpoints: crate::Checkpoints,
        destination: PathBuf,
        name: String,
    ) -> Result<(u64, PathBuf), ReactServiceError> {
        self.external_tools.retain(|tool| !tool.is_closed());
        let tasks_idle = self.tasks.list().await.is_ok_and(|tasks| tasks.is_empty());
        self.publish_task_events().await;
        if !tasks_idle
            || !self.external_tools.is_empty()
            || !self.queue.is_empty()
            || !self.pending_approvals.is_empty()
            || !self.pending_host_tools.is_empty()
            || !self.approval_resolutions.is_empty()
        {
            return Err(ReactServiceError::ConversationBusy);
        }
        // Reload the durable boundary rather than using a possibly failed in-memory append.
        let (entries, _) = self.context.history(0, u32::MAX).await?;
        let head = crate::head(&entries);
        let workspace = checkpoints
            .fork(&destination, &name)
            .await
            .map_err(|error| ReactServiceError::Agent(error.to_string()))?;
        Ok((head, workspace))
    }

    async fn run(mut self) {
        let mut inbox_read_failures = 0;
        let mut inbox_retry_at = None;
        loop {
            if let Err(error) = self
                .agent
                .refresh_inference(&mut self.context, self.tool_executor.as_ref())
                .await
            {
                let _ = self
                    .events
                    .send(ReactServiceEvent::TurnError(error.to_string()));
            }
            // A hook's follow-up must not overtake queued controls or task results.
            if self.goals_enabled && inbox_retry_at.is_none() && !self.queue.is_empty() {
                if let Ok(command) = self.commands.try_recv() {
                    if !self.handle_command(command).await {
                        return;
                    }
                    continue;
                }
                self.publish_task_events().await;
            }
            // Only the retry timer re-enables reads; other actor traffic must
            // neither bypass nor restart the backoff.
            let pending = if inbox_retry_at.is_none() && !self.queue.is_empty() {
                // A turn waiting to resume already has its input; a follow-up
                // taken now would join it unanswered, so it takes steering only.
                let admit = if self.resume_turn {
                    Admit::Steering
                } else {
                    Admit::SteeringOrElseFollowUp
                };
                match self.queue.take(admit).await {
                    Ok(mut pending) => {
                        inbox_read_failures = 0;
                        goal::discard_superseded(&mut pending, &self.context);
                        pending
                    }
                    Err(StoreError::Persistence(_))
                        if inbox_read_failures < INBOX_READ_RETRY_DELAYS.len() =>
                    {
                        inbox_retry_at =
                            Some(Instant::now() + INBOX_READ_RETRY_DELAYS[inbox_read_failures]);
                        inbox_read_failures += 1;
                        Vec::new()
                    }
                    Err(error) => {
                        let _ = self
                            .events
                            .send(ReactServiceEvent::TurnError(error.to_string()));
                        self.stop(false).await;
                        return;
                    }
                }
            } else {
                Vec::new()
            };
            if !pending.is_empty() || (self.resume_turn && inbox_read_failures == 0) {
                if !self.run_turn(pending).await {
                    return;
                }
                continue;
            }
            let host_tool_timeout = next_host_tool_timeout(&self.pending_host_tools);
            tokio::select! {
                () = async {
                    match inbox_retry_at {
                        Some(deadline) => tokio::time::sleep_until(deadline).await,
                        None => future::pending().await,
                    }
                } => {
                    inbox_retry_at = None;
                }
                Some(()) = self.approval_resolutions.next() => {}
                call_id = wait_for_host_tool_timeout(host_tool_timeout) => {
                    if let Some(call_id) = call_id {
                        timeout_host_tool(&mut self.pending_host_tools, &call_id);
                    }
                }
                command = self.commands.recv() => {
                    let Some(command) = command else {
                        self.stop(true).await;
                        return;
                    };
                    if !self.handle_command(command).await {
                        return;
                    }
                }
                Some(event) = self.context_events.recv() => {
                    publish_context_event(&self.events, event);
                }
                Some(request) = self.approval_requests.recv() => {
                    handle_approval(
                        self.execution_input.approval_mode(),
                        &mut self.pending_approvals,
                        &self.events,
                        request,
                    );
                }
                request = receive_host_tool(&mut self.host_tool_requests) => {
                    if let Some(request) = request {
                        forward_host_tool(
                            &mut self.pending_host_tools,
                            &self.events,
                            request,
                        );
                    } else {
                        self.host_tool_requests = None;
                    }
                }
                Some(event) = self.task_events.recv() => {
                    handle_task_event(
                        self.inbox.as_deref(),
                        self.context.session_id(),
                        &mut self.queue,
                        &self.events,
                        event,
                    )
                    .await;
                }
            }
        }
    }

    async fn set_tool_enabled(&mut self, change: SetToolEnabled) -> Result<(), ReactServiceError> {
        let SetToolEnabled { name, enabled } = change;
        let mut access = ToolAccess {
            disabled: self.context.execution().disabled_tools(),
        };
        if enabled {
            access.disabled.remove(&name);
        } else {
            access.disabled.insert(name);
        }
        self.context
            .push(AgentEvent::Entries(vec![access.record()]))
            .await
            .map_err(|error| ReactServiceError::Agent(error.to_string()))?;
        self.execution_input.set_disabled_tools(access.disabled);
        Ok(())
    }

    async fn handle_command(&mut self, command: Command) -> bool {
        match command {
            Command::InspectTools {
                include_nested,
                response,
            } => {
                let _ = response.send(
                    self.tool_executor
                        .inventory(self.context.execution(), include_nested),
                );
            }
            Command::SetToolEnabled { change, result } => {
                let _ = result.send(self.set_tool_enabled(change).await);
            }
            Command::ForkWorkspace {
                checkpoints,
                destination,
                name,
                response,
            } => {
                let result = self.fork_workspace(checkpoints, destination, name).await;
                let _ = response.send(result);
            }
            Command::CallTool {
                name,
                arguments,
                web_provider,
                response,
            } => {
                let _ = response.send(self.call_tool(name, arguments, web_provider));
            }
            Command::GetMessages {
                offset,
                limit,
                response,
            } => {
                let _ = response.send(
                    self.context
                        .history(offset, limit)
                        .await
                        .map_err(ReactServiceError::from),
                );
            }
            Command::Execute {
                message,
                origin,
                accepted,
            } => {
                let result = admit_input(
                    self.inbox.as_deref(),
                    self.context.session_id(),
                    &mut self.queue,
                    &mut self.inputs,
                    *message,
                )
                .instrument(origin)
                .await;
                if let Some(accepted) = accepted {
                    let _ = accepted.send(result.map(|_| ()));
                } else if let Err(error) = result {
                    self.reject_turn(error);
                }
            }
            Command::Compact(result) => {
                let tasks_idle = self.tasks.list().await.is_ok_and(|tasks| tasks.is_empty());
                if !tasks_idle
                    || !self.queue.is_empty()
                    || !self.pending_approvals.is_empty()
                    || !self.pending_host_tools.is_empty()
                {
                    let _ = result.send(Err(ReactServiceError::ConversationBusy));
                } else {
                    let _ = result.send(Ok(()));
                    return self.run_compaction().await;
                }
            }
            Command::Interrupt(result) => {
                let paused =
                    goal::pause(&mut self.context, self.goals_enabled, "Interrupted.").await;
                match paused {
                    Ok(active) => {
                        let _ = result.send(active);
                    }
                    Err(error) => {
                        self.reject_turn(service_error(error));
                        let _ = result.send(false);
                    }
                }
            }
            Command::RespondToHitl {
                call_id,
                approved,
                source,
                reason,
                result,
            } => {
                self.approval_resolutions.push(resolve_hitl(
                    &mut self.pending_approvals,
                    &self.events,
                    call_id,
                    approved,
                    source,
                    reason,
                    Some(result),
                ));
            }
            Command::RespondToHostTool {
                call_id,
                response,
                result,
            } => {
                let _ = result.send(resolve_host_tool(
                    &mut self.pending_host_tools,
                    &call_id,
                    response,
                ));
            }
            Command::CancelTask { task_id, result } => {
                let response = self
                    .tasks
                    .cancel(&task_id)
                    .await
                    .map_err(|error| ReactServiceError::Agent(error.to_string()));
                let _ = result.send(response);
            }
            Command::Withdraw { message_id, result } => {
                let withdrawn =
                    withdraw_input(&mut self.queue, &mut self.inputs, &message_id).await;
                let _ = result.send(withdrawn);
            }
            Command::DetachTools { task_id, result } => {
                let response = self
                    .tasks
                    .detach_foreground(task_id)
                    .await
                    .map_err(|error| ReactServiceError::Agent(error.to_string()));
                let _ = result.send(response);
            }
            Command::PendingApprovals(result) => {
                let _ = result.send(pending_requests(&self.pending_approvals));
            }
            Command::Settings(result) => {
                let _ = result.send(LiveSettings::of(&self.execution_input));
            }
            Command::SetApprovalMode {
                mode,
                requested,
                result,
            } => {
                let saved = change_approval_mode(
                    requested.then_some(&self.auto_approval),
                    self.execution_input.inference_config(),
                    self.approval_mode_store.as_deref(),
                    mode,
                )
                .await;
                if saved.is_ok() {
                    set_approval_mode(
                        &self.execution_input,
                        &mut self.pending_approvals,
                        &mut self.approval_resolutions,
                        &self.events,
                        mode,
                    );
                }
                let _ = result.send(saved);
            }
            Command::SetWebProvider { provider, result } => {
                self.execution_input.set_web_provider(provider);
                let _ = result.send(());
            }
            Command::SetInferenceConfig { inference, result } => {
                let applied = apply_inference(
                    self.agent.default_inference(),
                    &self.execution_input,
                    inference,
                );
                let _ = result.send(applied);
            }
            Command::CloseIfIdle(result) => {
                let tasks_idle = self.tasks.list().await.is_ok_and(|tasks| tasks.is_empty());
                self.publish_task_events().await;
                self.external_tools.retain(|tool| !tool.is_closed());
                if !tasks_idle
                    || !self.queue.is_empty()
                    || self.resume_turn
                    || !self.external_tools.is_empty()
                    || !self.pending_approvals.is_empty()
                    || !self.pending_host_tools.is_empty()
                    || !self.approval_resolutions.is_empty()
                {
                    let _ = result.send(false);
                    return true;
                }
                self.stop(true).await;
                let _ = result.send(true);
                return false;
            }
            Command::Ring => self.queue.ring(),
            Command::Close(result) => {
                self.stop(true).await;
                let _ = result.send(());
                return false;
            }
            Command::Abandon(result) => {
                self.stop(false).await;
                let _ = result.send(());
                return false;
            }
        }
        true
    }

    async fn run_turn(&mut self, mut pending: Vec<AgentMessage>) -> bool {
        let _busy = BusyFlag::raise(self.busy.clone());
        let may_start = pending.is_empty()
            || pending
                .iter()
                .any(|entry| !entry.to_llm_messages().is_empty() || goal::may_steer(entry));
        if !may_start {
            return self.run_pending(pending, false).await;
        }
        let resumed_id = self
            .context
            .entries()
            .last()
            .filter(|_| self.resume_turn)
            .and_then(|entry| entry.turn_id.clone());
        let turn_id = if let Some(first) = pending.first_mut() {
            // New admissions join the same unfinished turn when its actor resumes.
            let id = resumed_id.unwrap_or_else(|| Uuid::new_v4().to_string());
            first.turn_id = Some(id.clone());
            Some(id)
        } else {
            resumed_id
        };
        let span = tracing::info_span!(
            parent: None,
            "session.turn",
            session.id = self.context.execution().session_id(),
            turn.id = turn_id.as_deref(),
            outcome = Empty,
            error.kind = Empty,
            otel.status_code = Empty,
        );
        span.follows_from(Span::current());
        if let Some(inbox) = &self.inbox {
            if self.resume_turn {
                for origin in crate::turn_trace::active_turn_origins(self.context.entries()) {
                    inbox.link_input_origin(&span, &origin);
                }
            }
            for origin in pending.iter().flat_map(crate::turn_trace::input_origins) {
                inbox.link_input_origin(&span, origin);
            }
        }
        crate::turn_trace::in_turn(turn_id, span, self.run_pending(pending, true)).await
    }

    async fn run_pending(&mut self, pending: Vec<AgentMessage>, traced: bool) -> bool {
        let resume = pending.is_empty();
        let start = self.context.entries().len();
        if !resume {
            let pending_ids = pending
                .iter()
                .map(|entry| entry.id.clone())
                .collect::<Vec<_>>();
            if let Err(error) = self.context.push(AgentEvent::Entries(pending)).await {
                if traced {
                    Span::current()
                        .record("outcome", "error")
                        .record("error.kind", "append")
                        .record("otel.status_code", "ERROR");
                }
                self.reject_turn(service_error(error));
                for pending_id in pending_ids {
                    if !self.context.entries()[start..]
                        .iter()
                        .any(|entry| entry.id == pending_id)
                        && self.inputs.remove(&pending_id).is_some()
                        && self.inbox.is_none()
                    {
                        let _ = self.events.send(ReactServiceEvent::InputRejected {
                            message_id: pending_id,
                        });
                    }
                }
                self.stop(false).await;
                return false;
            }
        }
        if !resume
            && !self.context.entries()[start..]
                .iter()
                .any(|entry| !entry.to_llm_messages().is_empty())
        {
            if !self.resume_turn {
                self.complete_inputs().await;
            }
            return true;
        }
        // Draining non-model inputs alone does not satisfy a pending resume.
        self.resume_turn = false;
        let turn_id = self
            .context
            .entries()
            .last()
            .and_then(|entry| entry.turn_id.clone());
        let outcome = self
            .drive_operation(turn_id.clone(), |agent, context, tools| {
                agent.run(context, tools).boxed()
            })
            .await;
        let (name, mut failure_kind) = match &outcome {
            OperationOutcome::Completed => ("ok", None),
            OperationOutcome::Failed(failure) => ("error", Some(failure.kind)),
            OperationOutcome::Interrupted => ("interrupted", None),
            OperationOutcome::Closing {
                persist_pending: true,
                ..
            } => ("closed", None),
            OperationOutcome::Closing {
                persist_pending: false,
                ..
            } => ("abandoned", None),
        };
        let mut end = self
            .inbox
            .as_ref()
            .and_then(|_| turn_end_record(turn_id, &outcome));
        let interrupted = matches!(
            outcome,
            OperationOutcome::Interrupted | OperationOutcome::Closing { .. }
        );
        let closing = matches!(outcome, OperationOutcome::Closing { .. });
        if !closing && !self.context.append_failed() && !self.complete_inputs().await {
            failure_kind.get_or_insert("inbox");
        }
        if interrupted && !self.context.append_failed() {
            reject_pending_approvals(&mut self.pending_approvals, &self.events);
            cancel_foreground_tasks(&self.tasks).await;
            self.publish_task_events().await;
            let mut pending_messages = if closing {
                Vec::new()
            } else {
                self.take_interrupted_messages().await
            };
            if let Err(error) = self.finalize_interrupted_tools(end.take()).await {
                failure_kind.get_or_insert("interrupted_tools");
                let _ = self
                    .events
                    .send(ReactServiceEvent::TurnError(error.to_string()));
            }
            if !pending_messages.is_empty() {
                let has_user_input = pending_messages.iter().any(|message| {
                    matches!(message.chat_message(), Some(chat_record::Message::User(_)))
                });
                if has_user_input {
                    // The interrupted turn is complete. Persist the next turn's identity
                    // now so both this actor and a replacement resume the same batch.
                    pending_messages[0].turn_id = Some(Uuid::new_v4().to_string());
                }
                let pending_ids = pending_messages
                    .iter()
                    .map(|message| message.id.clone())
                    .collect::<Vec<_>>();
                match self
                    .context
                    .push(AgentEvent::Entries(pending_messages))
                    .await
                {
                    Ok(()) => self.resume_turn = has_user_input,
                    Err(error) => {
                        for pending_id in pending_ids {
                            if self.inputs.remove(&pending_id).is_some() && self.inbox.is_none() {
                                let _ = self.events.send(ReactServiceEvent::InputRejected {
                                    message_id: pending_id,
                                });
                            }
                        }
                        let _ = self
                            .events
                            .send(ReactServiceEvent::TurnError(error.to_string()));
                    }
                }
            }
        }
        let keep_running = self.finish_operation(outcome, end).await;
        if self.context.append_failed() {
            failure_kind.get_or_insert("append");
        }
        let span = Span::current();
        if let Some(kind) = failure_kind {
            span.record("outcome", "error")
                .record("error.kind", kind)
                .record("otel.status_code", "ERROR");
        } else {
            span.record("outcome", name);
        }
        keep_running
    }

    fn complete_inputs(&self) -> impl Future<Output = bool> + Send + 'static {
        let inbox = self.inbox.clone();
        let session_id = self.context.session_id().to_string();
        let events = self.events.clone();
        async move {
            let Some(inbox) = inbox else {
                return true;
            };
            if let Err(error) = inbox.complete(&session_id).await {
                let _ = events.send(ReactServiceEvent::TurnError(error.to_string()));
                return false;
            }
            true
        }
    }

    async fn run_compaction(&mut self) -> bool {
        let _busy = BusyFlag::raise(self.busy.clone());
        let outcome = self
            .drive_operation(None, |agent, context, tools| {
                agent.compact_now(context, tools).boxed()
            })
            .await;
        let end = self
            .inbox
            .as_ref()
            .and_then(|_| turn_end_record(None, &outcome));
        self.finish_operation(outcome, end).await
    }

    /// Keep session controls responsive while an operation owns the agent and context.
    async fn drive_operation(
        &mut self,
        turn_id: Option<String>,
        operation: impl for<'a> FnOnce(
            &'a mut ReactAgent<Model>,
            &'a mut ReactContext,
            &'a dyn ToolExecutor,
        ) -> BoxFuture<'a, Result<(), ReactAgentError>>,
    ) -> OperationOutcome {
        let _ = self.events.send(ReactServiceEvent::TurnStarted { turn_id });
        let events = self.events.clone();
        let commands = &mut self.commands;
        let context_events = &mut self.context_events;
        let approval_requests = &mut self.approval_requests;
        let host_tool_requests = &mut self.host_tool_requests;
        let task_events = &mut self.task_events;
        let tasks = &self.tasks;
        let pending_approvals = &mut self.pending_approvals;
        let approval_resolutions = &mut self.approval_resolutions;
        let pending_host_tools = &mut self.pending_host_tools;
        let external_tools = &mut self.external_tools;
        let inputs = &mut self.inputs;
        let queue = &mut self.queue;
        let requested_inputs = &mut self.requested_inputs;
        let granted_inputs = &self.granted_inputs;
        let inbox = self.inbox.clone();
        let session_id = self.context.session_id().to_string();
        let execution_input = &self.execution_input;
        let approval_mode_store = self.approval_mode_store.clone();
        let auto_approval = self.auto_approval.clone();
        let mut approval_mode = execution_input.approval_mode();
        let execution = self.context.execution().clone();
        let tool_executor = self.tool_executor.as_ref();
        let default_inference = self.agent.default_inference().clone();
        let mut next_turn_inference = None;
        // The inbox read the turn's request for inputs is waiting on.
        let mut reading: Option<(Admit, InboxRead)> = None;
        let goals_enabled = self.goals_enabled;
        let mut goal_active = goal::active(&self.context, goals_enabled).is_some();
        let publish = |event: AgentEvent, active: &mut bool| {
            if goals_enabled {
                if let AgentEvent::Entries(entries) = &event {
                    if let Some(next) = goal::committed(entries, &session_id) {
                        *active = next.is_some_and(|goal| goal.status == goal::Status::Active);
                    }
                }
            }
            publish_context_event(&events, event);
        };
        let outcome = {
            let run =
                AssertUnwindSafe(operation(&mut self.agent, &mut self.context, tool_executor))
                    .catch_unwind();
            tokio::pin!(run);
            loop {
                let host_tool_timeout = next_host_tool_timeout(pending_host_tools);
                tokio::select! {
                    Some(()) = approval_resolutions.next() => {}
                    call_id = wait_for_host_tool_timeout(host_tool_timeout) => {
                        if let Some(call_id) = call_id {
                            timeout_host_tool(pending_host_tools, &call_id);
                        }
                    }
                    command = commands.recv() => match command.unwrap_or_else(|| {
                        let (response, _) = oneshot::channel();
                        Command::Close(response)
                    }) {
                        Command::Execute { message, origin, accepted } => {
                            let stop = goal::input(&message).is_some_and(|r| matches!(r.kind.as_str(), "pause" | "clear"));
                            if stop {
                                // The model may already have resolved the goal before this control arrived.
                                while let Ok(event) = context_events.try_recv() { publish(event, &mut goal_active); }
                            }
                            let stop = stop && goal_active;
                            let result = admit_input(inbox.as_deref(), &session_id, queue, inputs, *message).instrument(origin).await;
                            let stop = stop && matches!(result, Ok(true));
                            if let Some(accepted) = accepted {
                                let _ = accepted.send(result.map(|_| ()));
                            } else if let Err(error) = result {
                                let _ = events.send(ReactServiceEvent::TurnError(error.to_string()));
                            }
                            reread(&mut reading, queue);
                            if stop { break OperationOutcome::Interrupted; }
                        }
                        Command::ForkWorkspace { response, .. } => {
                            let _ = response.send(Err(ReactServiceError::ConversationBusy));
                        }
                        Command::Compact(result) => {
                            let _ = result.send(Err(ReactServiceError::ConversationBusy));
                        }
                        Command::Interrupt(result) => {
                            let _ = result.send(true);
                            break OperationOutcome::Interrupted;
                        }
                        Command::RespondToHitl { call_id, approved, source, reason, result } => {
                            approval_resolutions.push(resolve_hitl(
                                pending_approvals, &events, call_id, approved, source, reason, Some(result),
                            ));
                        }
                        Command::RespondToHostTool {
                            call_id,
                            response,
                            result,
                        } => {
                            let _ = result.send(resolve_host_tool(
                                pending_host_tools,
                                &call_id,
                                response,
                            ));
                        }
                        Command::CancelTask { task_id, result } => {
                            let response = tasks
                                .cancel(&task_id)
                                .await
                                .map_err(|error| ReactServiceError::Agent(error.to_string()));
                            let _ = result.send(response);
                        }
                        Command::Withdraw { message_id, result } => {
                            // A read begun before the withdrawal may still hold the
                            // input, and a paused one may hold the connection the
                            // withdrawal needs.
                            let waiting = reading.take().map(|(admit, _)| admit);
                            // A store can make a withdrawal wait for the write the
                            // turn has in progress, so the turn keeps running meanwhile.
                            let finished = {
                                let withdrawal = withdraw_input(queue, inputs, &message_id);
                                tokio::pin!(withdrawal);
                                let (withdrawn, finished) = tokio::select! {
                                    biased;
                                    withdrawn = &mut withdrawal => (withdrawn, None),
                                    finished = run.as_mut() => (withdrawal.await, Some(finished)),
                                };
                                let _ = result.send(withdrawn);
                                finished
                            };
                            if let Some(finished) = finished {
                                break operation_outcome(finished, &events);
                            }
                            reading = waiting.map(|admit| (admit, queue.read()));
                        }
                        Command::DetachTools { task_id, result } => {
                            let response = tasks
                                .detach_foreground(task_id)
                                .await
                                .map_err(|error| ReactServiceError::Agent(error.to_string()));
                            let _ = result.send(response);
                        }
                        Command::PendingApprovals(result) => {
                            let _ = result.send(pending_requests(pending_approvals));
                        }
                        Command::Settings(result) => {
                            let _ = result.send(LiveSettings::of(execution_input));
                        }
                        Command::SetApprovalMode {
                            mode,
                            requested,
                            result,
                        } => {
                            let saved = change_approval_mode(
                                requested.then_some(&auto_approval),
                                execution_input.inference_config(),
                                approval_mode_store.as_deref(),
                                mode,
                            )
                            .await;
                            if saved.is_ok() {
                                approval_mode = mode;
                                set_approval_mode(
                                    execution_input,
                                    pending_approvals,
                                    approval_resolutions,
                                    &events,
                                    mode,
                                );
                            }
                            let _ = result.send(saved);
                        }
                        Command::InspectTools { include_nested, response } => {
                            let _ = response.send(tool_executor.inventory(&execution, include_nested));
                        }
                        Command::SetToolEnabled { result, .. } => {
                            let _ = result.send(Err(ReactServiceError::ConversationBusy));
                        }
                        Command::SetWebProvider { provider, result } => {
                            execution_input.set_web_provider(provider);
                            let _ = result.send(());
                        }
                        Command::SetInferenceConfig { inference, result } => {
                            let checked = default_inference
                                .for_inference(&inference)
                                .map(drop)
                                .map_err(ReactServiceError::InvalidInference);
                            if checked.is_ok() {
                                next_turn_inference = Some(inference);
                            }
                            let _ = result.send(checked);
                        }
                        Command::CallTool { name, arguments, web_provider, response } => {
                            let _ = response.send(track_external_tool(external_tools, tool_executor.call_tool(name, arguments, execution.clone().with_web_provider(web_provider))));
                        }
                        Command::GetMessages { response, .. } => {
                            let _ = response.send(Err(ReactServiceError::ConversationBusy));
                        }
                        Command::CloseIfIdle(result) => {
                            let _ = result.send(false);
                        }
                        Command::Ring => {
                            queue.ring();
                            reread(&mut reading, queue);
                        }
                        Command::Close(result) => {
                            break OperationOutcome::Closing { persist_pending: true, response: result };
                        }
                        Command::Abandon(result) => {
                            break OperationOutcome::Closing { persist_pending: false, response: result };
                        }
                    },
                    result = run.as_mut() => break operation_outcome(result, &events),
                    Some(event) = context_events.recv() => publish(event, &mut goal_active),
                    Some(request) = approval_requests.recv() => {
                        handle_approval(
                            approval_mode,
                            pending_approvals,
                            &events,
                            request,
                        );
                    }
                    request = receive_host_tool(host_tool_requests) => {
                        if let Some(request) = request {
                            forward_host_tool(pending_host_tools, &events, request);
                        } else {
                            *host_tool_requests = None;
                        }
                    }
                    Some(event) = task_events.recv() => {
                        handle_task_event(inbox.as_deref(), &session_id, queue, &events, event).await;
                        reread(&mut reading, queue);
                    }
                    Some(admit) = requested_inputs.recv() => {
                        // The read runs beside this loop: a slow inbox must not
                        // hold up interrupts and approvals.
                        reading = Some((admit, queue.read()));
                    }
                    held = inbox_read(&mut reading) => {
                        if let Some((admit, _)) = reading.take() {
                            let _ = granted_inputs.send(held.map(|held| queue.hand_out(admit, held)));
                        }
                    }
                    else => break OperationOutcome::Failed(OperationFailure {
                        kind: "abandoned",
                        message: OPERATION_ABANDONED.to_string(),
                    }),
                }
            }
        };
        if let Some(inference) = next_turn_inference {
            self.execution_input.set_inference_config(Some(inference));
        }
        while let Some(Some(())) = self.approval_resolutions.next().now_or_never() {}
        self.pending_host_tools
            .retain(|_, pending| !pending.response.is_closed());
        // A turn that was dropped may have left a request unanswered, or an
        // answer uncommitted; neither may be lost or served to the next turn.
        while self.requested_inputs.try_recv().is_ok() {}
        self.queue.restore(self.context.take_uncommitted());
        for prompt in self.context.take_raised() {
            self.queue.push(prompt);
        }
        outcome
    }

    async fn finish_operation(
        &mut self,
        outcome: OperationOutcome,
        end: Option<AgentMessage>,
    ) -> bool {
        if !matches!(
            outcome,
            OperationOutcome::Completed | OperationOutcome::Closing { .. }
        ) && !self.context.append_failed()
        {
            if let Err(error) = goal::pause(
                &mut self.context,
                self.goals_enabled,
                "Turn interrupted or failed.",
            )
            .await
            {
                self.reject_turn(service_error(error));
            }
        }
        let interrupted = matches!(
            outcome,
            OperationOutcome::Interrupted | OperationOutcome::Closing { .. }
        );
        let close = match outcome {
            OperationOutcome::Closing {
                persist_pending,
                response,
            } => Some((persist_pending, response)),
            _ => None,
        };
        if let Some(end) = end.filter(|_| close.is_none() && !self.context.append_failed()) {
            if let Err(error) = self.context.push(AgentEvent::Entries(vec![end])).await {
                let _ = self
                    .events
                    .send(ReactServiceEvent::TurnError(error.to_string()));
            }
        }
        let closing = close.is_some() || self.context.append_failed();
        if closing {
            let persist_pending = close.as_ref().is_some_and(|(persist, _)| *persist)
                && !self.context.append_failed();
            self.stop(persist_pending).await;
        }
        self.publish_context_events();
        if interrupted {
            let _ = self.events.send(ReactServiceEvent::TurnInterrupted);
        }
        let _ = self.events.send(ReactServiceEvent::TurnCompleted);
        if let Some((_, response)) = close {
            let _ = response.send(());
        }
        !closing
    }

    async fn finalize_interrupted_tools(
        &mut self,
        end: Option<AgentMessage>,
    ) -> Result<(), ReactServiceError> {
        let mut repaired = repair_unanswered_tools(self.context.entries())?;
        let unchanged = unchanged_prefix(self.context.entries(), &repaired);
        if unchanged != self.context.entries().len() {
            return Err(invalid_history(
                "active conversation requires historical tool repair",
            ));
        }
        let mut repairs = repaired.split_off(unchanged);
        repairs.extend(end);
        if repairs.is_empty() {
            return Ok(());
        }
        self.context
            .push(AgentEvent::Entries(repairs))
            .await
            .map_err(service_error)
    }

    async fn take_interrupted_messages(&mut self) -> Vec<AgentMessage> {
        match self.queue.take(Admit::SteeringOrElseFollowUp).await {
            Ok(pending) => pending,
            Err(error) => {
                let _ = self
                    .events
                    .send(ReactServiceEvent::TurnError(error.to_string()));
                Vec::new()
            }
        }
    }

    fn publish_context_events(&mut self) {
        while let Ok(event) = self.context_events.try_recv() {
            publish_context_event(&self.events, event);
        }
    }

    async fn publish_task_events(&mut self) {
        while let Ok(event) = self.task_events.try_recv() {
            handle_task_event(
                self.inbox.as_deref(),
                self.context.session_id(),
                &mut self.queue,
                &self.events,
                event,
            )
            .await;
        }
    }

    async fn stop(&mut self, persist_pending: bool) {
        reject_pending_approvals(&mut self.pending_approvals, &self.events);
        fail_host_tools(&mut self.pending_host_tools);
        let _ = self.tasks.close().await;
        self.publish_task_events().await;
        // Admitted inbox inputs stay durable for the next actor; only volatile
        // inputs belong to this shutdown drain.
        let pending = self.queue.drain_local();
        let discard = !persist_pending || self.context.append_failed();
        if discard {
            for dropped in &pending {
                if self.inputs.remove(&dropped.id).is_some() {
                    let _ = self.events.send(ReactServiceEvent::InputRejected {
                        message_id: dropped.id.clone(),
                    });
                }
            }
        } else if !pending.is_empty() {
            if let Err(error) = self.context.push(AgentEvent::Entries(pending)).await {
                let _ = self
                    .events
                    .send(ReactServiceEvent::TurnError(error.to_string()));
            }
        }
        self.commands.close();
        while let Some(command) = self.commands.recv().await {
            if let Command::Execute {
                message,
                accepted: None,
                ..
            } = command
            {
                let _ = self.events.send(ReactServiceEvent::InputRejected {
                    message_id: message.id,
                });
            }
        }
        self.publish_context_events();
        let _ = self.events.send(ReactServiceEvent::Closed);
    }

    fn reject_turn(&self, error: ReactServiceError) {
        let _ = self
            .events
            .send(ReactServiceEvent::TurnError(error.to_string()));
        let _ = self.events.send(ReactServiceEvent::TurnCompleted);
    }
}

async fn cancel_foreground_tasks(tasks: &TaskManagerHandle) {
    let Ok(listed) = tasks.list().await else {
        return;
    };
    for task in listed {
        if !task.detached {
            let _ = tasks.cancel(&task.id).await;
        }
    }
}

struct BusyFlag(Arc<AtomicBool>);

impl BusyFlag {
    fn raise(flag: Arc<AtomicBool>) -> Self {
        flag.store(true, Ordering::Release);
        Self(flag)
    }
}

impl Drop for BusyFlag {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}

fn panic_message(payload: Box<dyn std::any::Any + Send>) -> String {
    payload
        .downcast_ref::<&str>()
        .map(|message| (*message).to_string())
        .or_else(|| payload.downcast_ref::<String>().cloned())
        .unwrap_or_else(|| "unknown panic".to_string())
}

fn validate_input(message: &AgentMessage, goals_enabled: bool) -> Result<(), ReactServiceError> {
    match message.payload.as_ref() {
        Some(agent_message::Payload::Chat(ChatRecord {
            message: Some(chat_record::Message::User(user)),
            ..
        })) => validate_user_attachments(user),
        Some(agent_message::Payload::Extension(record))
            if record.extension == ToolAccess::EXTENSION =>
        {
            Err(ReactServiceError::Agent(
                "tool access snapshots are worker-owned".into(),
            ))
        }
        Some(agent_message::Payload::Extension(record)) if record.extension == goal::EXTENSION => {
            Err(ReactServiceError::Agent(
                "goal snapshots are worker-owned".into(),
            ))
        }
        Some(agent_message::Payload::Extension(record)) if record.extension == goal::INPUT => {
            if !goals_enabled {
                return Err(ReactServiceError::Agent(
                    "Goals are disabled for this worker.".into(),
                ));
            }
            goal::validate(record).map_err(|error| ReactServiceError::Agent(error.into()))
        }
        Some(agent_message::Payload::Extension(record)) => record
            .model_message
            .as_ref()
            .map_or(Ok(()), validate_user_attachments),
        _ => Err(ReactServiceError::Agent(
            "service input is not a user or extension message".to_string(),
        )),
    }
}

/// The largest image whose base64 form fits the 5 MiB a provider accepts.
const MAX_IMAGE_BYTES: usize = 5 * 1024 * 1024 / 4 * 3;
/// Keeps a message, and the record stored for it, inside one 10 MiB RPC frame.
const MAX_MESSAGE_IMAGE_BYTES: usize = 2 * MAX_IMAGE_BYTES;

/// Validate attachments before they enter durable history.
pub fn validate_user_attachments(message: &UserMessage) -> Result<(), ReactServiceError> {
    if message.documents.len() > 10
        || message
            .documents
            .iter()
            .any(|document| document.name.len() > 1024 || document.content.contains('\0'))
        || message
            .documents
            .iter()
            .map(|document| document.content.len())
            .sum::<usize>()
            > 256 * 1024
    {
        return Err(ReactServiceError::Agent(
            "Attach at most 10 text documents, totalling at most 256 KiB.".into(),
        ));
    }
    let mut total = 0;
    for image in &message.images {
        let (name, size) = (&image.name, image.data.len());
        if image.media_type().is_none() {
            return Err(ReactServiceError::Agent(format!(
                "image {name:?} is not a PNG, JPEG, GIF, or WebP"
            )));
        }
        if size > MAX_IMAGE_BYTES {
            return Err(ReactServiceError::Agent(format!(
                "image {name:?} is {size} bytes; an image can be at most {MAX_IMAGE_BYTES} bytes"
            )));
        }
        total += size;
    }
    if total > MAX_MESSAGE_IMAGE_BYTES {
        return Err(ReactServiceError::Agent(format!(
            "images total {total} bytes; one message can carry at most {MAX_MESSAGE_IMAGE_BYTES} bytes"
        )));
    }
    Ok(())
}

async fn admit_input(
    inbox: Option<&dyn Inbox>,
    session_id: &str,
    queue: &mut InputQueue,
    inputs: &mut HashMap<String, agent_message::Payload>,
    mut message: AgentMessage,
) -> Result<bool, ReactServiceError> {
    message.turn_id = None;
    if message.id.is_empty() {
        message.id = Uuid::new_v4().to_string();
    }
    let payload = input_payload(&message).ok_or_else(|| {
        ReactServiceError::Agent("service input is not a durable message".to_string())
    })?;
    if let Some(previous) = inputs.get(&message.id) {
        return same_input(&message.id, Some(previous), &payload).map(|()| false);
    }
    let Some(inbox) = inbox else {
        let message_id = message.id.clone();
        queue.push(message);
        inputs.insert(message_id, payload);
        return Ok(true);
    };
    inbox.record_input_origin(&mut message);
    let admission = match inbox.admit(session_id, &message).await {
        Ok(admission) => admission,
        Err(StoreError::MessageIdConflict { .. }) => {
            return Err(ReactServiceError::MessageIdConflict(message.id));
        }
        Err(error) => return Err(error.into()),
    };
    let fresh = matches!(admission, InboxAdmission::Admitted);
    match admission {
        InboxAdmission::Admitted => {}
        InboxAdmission::Pending(previous) => {
            same_input(&message.id, input_payload(&previous).as_ref(), &payload)?;
        }
        InboxAdmission::Appended(previous) => {
            return same_input(&message.id, input_payload(&previous).as_ref(), &payload)
                .map(|()| false);
        }
    }
    queue.ring();
    inputs.insert(message.id, payload);
    Ok(fresh)
}

/// How an operation ended on its own.
fn operation_outcome(
    result: Result<Result<(), ReactAgentError>, Box<dyn std::any::Any + Send>>,
    events: &broadcast::Sender<ReactServiceEvent>,
) -> OperationOutcome {
    let failure = match result {
        Ok(Ok(())) => return OperationOutcome::Completed,
        Ok(Err(error)) => OperationFailure {
            kind: error.kind(),
            message: error.to_string(),
        },
        Err(payload) => OperationFailure {
            kind: "panic",
            message: format!("agent panicked: {}", panic_message(payload)),
        },
    };
    let _ = events.send(ReactServiceEvent::TurnError(failure.message.clone()));
    OperationOutcome::Failed(failure)
}

/// The read `reading` waits on, or never when there is none.
async fn inbox_read(
    reading: &mut Option<(Admit, InboxRead)>,
) -> Result<Vec<AgentMessage>, StoreError> {
    match reading {
        Some((_, read)) => read.await,
        None => std::future::pending().await,
    }
}

/// Start the read `reading` waits on again: an input was admitted after it
/// began, and a steering input it missed would lose its turn to a follow-up.
fn reread(reading: &mut Option<(Admit, InboxRead)>, queue: &InputQueue) {
    if let Some((_, read)) = reading {
        *read = queue.read();
    }
}

/// Take a client's queued input back while no turn has taken it.
async fn withdraw_input(
    queue: &mut InputQueue,
    inputs: &mut HashMap<String, agent_message::Payload>,
    message_id: &str,
) -> Result<bool, ReactServiceError> {
    let withdrawn = queue.withdraw(message_id).await?;
    if withdrawn {
        inputs.remove(message_id);
    }
    Ok(withdrawn)
}

fn same_input(
    message_id: &str,
    previous: Option<&agent_message::Payload>,
    payload: &agent_message::Payload,
) -> Result<(), ReactServiceError> {
    if previous == Some(payload) {
        Ok(())
    } else {
        Err(ReactServiceError::MessageIdConflict(message_id.to_string()))
    }
}

fn agent_error(error: ReactAgentError) -> ReactServiceError {
    match error {
        ReactAgentError::Context(error) => service_error(error),
        error => ReactServiceError::Agent(error.to_string()),
    }
}

fn service_error(error: ReactContextError) -> ReactServiceError {
    match error {
        ReactContextError::Store(error) => ReactServiceError::Store(error),
        error => ReactServiceError::Agent(error.to_string()),
    }
}

fn publish_context_event(events: &broadcast::Sender<ReactServiceEvent>, event: AgentEvent) {
    let _ = events.send(ReactServiceEvent::Agent(event));
}

async fn receive_host_tool(
    requests: &mut Option<mpsc::UnboundedReceiver<HostToolRequest>>,
) -> Option<HostToolRequest> {
    match requests {
        Some(requests) => requests.recv().await,
        None => future::pending().await,
    }
}

fn forward_host_tool(
    pending: &mut HashMap<String, PendingHostTool>,
    events: &broadcast::Sender<ReactServiceEvent>,
    request: HostToolRequest,
) {
    let call_id = loop {
        let candidate = Uuid::new_v4().to_string();
        if !pending.contains_key(&candidate) {
            break candidate;
        }
    };
    pending.insert(
        call_id.clone(),
        PendingHostTool {
            response: request.response,
            deadline: Instant::now() + request.timeout,
        },
    );
    let event = ReactServiceEvent::HostToolCall(ToolCall {
        id: call_id.clone(),
        r#type: "function".to_string(),
        function: Some(FunctionCall {
            name: request.name,
            arguments: request.arguments,
        }),
        provider_fields: None,
        parent_tool_call_id: request.parent_tool_call_id,
    });
    if events.send(event).is_err() {
        if let Some(pending) = pending.remove(&call_id) {
            let _ = pending
                .response
                .send(ToolOutput::error("host tool session is unavailable"));
        }
    }
}

fn next_host_tool_timeout(pending: &HashMap<String, PendingHostTool>) -> Option<(String, Instant)> {
    pending
        .iter()
        .min_by_key(|(_, pending)| pending.deadline)
        .map(|(call_id, pending)| (call_id.clone(), pending.deadline))
}

async fn wait_for_host_tool_timeout(timeout: Option<(String, Instant)>) -> Option<String> {
    let Some((call_id, deadline)) = timeout else {
        return future::pending().await;
    };
    tokio::time::sleep_until(deadline).await;
    Some(call_id)
}

fn timeout_host_tool(pending: &mut HashMap<String, PendingHostTool>, call_id: &str) {
    if let Some(pending) = pending.remove(call_id) {
        let _ = pending
            .response
            .send(ToolOutput::error("host tool call timed out"));
    }
}

fn resolve_host_tool(
    pending: &mut HashMap<String, PendingHostTool>,
    call_id: &str,
    response: ToolOutput,
) -> bool {
    let Some(pending) = pending.remove(call_id) else {
        return false;
    };
    pending.response.send(response).is_ok()
}

fn fail_host_tools(pending: &mut HashMap<String, PendingHostTool>) {
    for (_, pending) in pending.drain() {
        let _ = pending
            .response
            .send(ToolOutput::error("host tool session closed"));
    }
}

fn handle_approval(
    mode: AgentApprovalMode,
    pending: &mut PendingApprovals,
    events: &broadcast::Sender<ReactServiceEvent>,
    request: ApprovalRequest,
) {
    if request.response.is_closed() {
        return;
    }
    if mode.skips_approval() && request.kind == ApprovalKind::Ordinary {
        let _ = request
            .response
            .send(ApprovalDecision::new(true, ApprovalSource::Automatic));
    } else {
        let call_id = request.call.id.clone();
        let announcement = hitl_request(&request.call, request.kind);
        pending.insert(
            call_id,
            PendingApproval {
                call: request.call,
                kind: request.kind,
                response: request.response,
            },
        );
        let _ = events.send(ReactServiceEvent::HitlRequest(announcement));
    }
}

fn resolve_hitl(
    pending: &mut PendingApprovals,
    events: &broadcast::Sender<ReactServiceEvent>,
    call_id: String,
    approved: bool,
    source: ApprovalSource,
    reason: Option<String>,
    result: Option<oneshot::Sender<bool>>,
) -> BoxFuture<'static, ()> {
    let response = match pending.get(&call_id) {
        Some(waiting)
            if waiting.kind == ApprovalKind::AlwaysAsk && !answered_by_person(approved, source) =>
        {
            None
        }
        _ => pending.remove(&call_id).map(|pending| pending.response),
    };
    let events = events.clone();
    Box::pin(async move {
        let accepted = if let Some(response) = response {
            let (committed, receipt) = oneshot::channel();
            let _ = response.send(ApprovalDecision {
                approved,
                source,
                reason,
                committed: Some(committed),
            });
            let accepted = receipt.await.is_ok();
            let _ = events.send(ReactServiceEvent::HitlResolved {
                call_id,
                approved: approved && accepted,
            });
            accepted
        } else {
            false
        };
        if let Some(result) = result {
            let _ = result.send(accepted);
        }
    })
}

fn answered_by_person(approved: bool, source: ApprovalSource) -> bool {
    !approved
        || !matches!(
            source,
            ApprovalSource::Automatic
                | ApprovalSource::NotRequired
                | ApprovalSource::RememberedExact
                | ApprovalSource::RememberedPrefix
                | ApprovalSource::Classifier
        )
}

fn hitl_request(call: &ToolCall, kind: ApprovalKind) -> HitlRequest {
    HitlRequest {
        call: Some(call.clone()),
        always_ask: kind == ApprovalKind::AlwaysAsk,
    }
}

fn pending_requests(pending: &PendingApprovals) -> Vec<HitlRequest> {
    pending
        .values()
        .filter(|pending| !pending.response.is_closed())
        .map(|pending| hitl_request(&pending.call, pending.kind))
        .collect()
}

fn reject_pending_approvals(
    pending: &mut PendingApprovals,
    events: &broadcast::Sender<ReactServiceEvent>,
) {
    for (call_id, pending) in pending.drain() {
        let _ = pending
            .response
            .send(ApprovalDecision::new(false, ApprovalSource::Unspecified));
        let _ = events.send(ReactServiceEvent::HitlResolved {
            call_id,
            approved: false,
        });
    }
}

async fn change_approval_mode(
    auto_approval: Option<&AutoApprovalAvailability>,
    session: Option<InferenceConfig>,
    store: Option<&dyn ApprovalModeStore>,
    mode: AgentApprovalMode,
) -> Result<(), ReactServiceError> {
    if let Some(auto_approval) = auto_approval.filter(|_| mode == AgentApprovalMode::Auto) {
        auto_approval
            .check(session.as_ref())
            .await
            .map_err(ReactServiceError::ApprovalModeUnavailable)?;
    }
    save_approval_mode(store, mode).await
}

/// Changes are saved one at a time, in the order this service applies them.
async fn save_approval_mode(
    store: Option<&dyn ApprovalModeStore>,
    mode: AgentApprovalMode,
) -> Result<(), ReactServiceError> {
    match store {
        Some(store) => Ok(store.save(mode).await?),
        None => Ok(()),
    }
}

fn set_approval_mode(
    input: &ExecutionContextInput,
    pending: &mut PendingApprovals,
    resolutions: &mut FuturesUnordered<BoxFuture<'static, ()>>,
    events: &broadcast::Sender<ReactServiceEvent>,
    mode: AgentApprovalMode,
) {
    input.set_approval_mode(mode);
    if mode.skips_approval() {
        let ordinary: Vec<String> = pending
            .iter()
            .filter(|(_, approval)| approval.kind == ApprovalKind::Ordinary)
            .map(|(call_id, _)| call_id.clone())
            .collect();
        for call_id in ordinary {
            resolutions.push(resolve_hitl(
                pending,
                events,
                call_id,
                true,
                ApprovalSource::Automatic,
                None,
                None,
            ));
        }
    }
}

async fn handle_task_event(
    inbox: Option<&dyn Inbox>,
    session_id: &str,
    queue: &mut InputQueue,
    events: &broadcast::Sender<ReactServiceEvent>,
    event: TaskEvent,
) {
    match event {
        TaskEvent::Updated(info) => {
            let _ = events.send(ReactServiceEvent::TaskUpdated(info));
        }
        TaskEvent::Agent(info, event) => {
            let _ = events.send(ReactServiceEvent::TaskAgentEvent(info, event));
        }
        TaskEvent::Finished(info, result, delivery) => {
            let mut message = task_result_message(info, result);
            let Some(inbox) = inbox else {
                queue.push(message);
                return;
            };
            // Admit under the producer's delivery span, never an unrelated active turn.
            let admission = delivery.in_scope(|| {
                inbox.record_input_origin(&mut message);
                inbox.admit(session_id, &message)
            });
            let result = admission.instrument(delivery).await;
            match result {
                Ok(_) => queue.ring(),
                Err(error) => {
                    let _ = events.send(ReactServiceEvent::TurnError(error.to_string()));
                    queue.push(message);
                }
            }
        }
    }
}

/// Seal unanswered tool calls before extending a restored or forked trace.
pub async fn repair_saved_history(
    store: &mut dyn Store,
    session_id: &str,
    mut entries: Vec<AgentMessage>,
) -> Result<Vec<AgentMessage>, ReactServiceError> {
    let mut repairs = history_repairs(&entries)?;
    if repairs.is_empty() {
        return Ok(entries);
    }
    store
        .append(session_id, crate::head(&entries), &mut repairs)
        .await?;
    entries.extend(repairs);
    Ok(entries)
}

/// Return missing trailing tool results without rewriting committed history.
pub fn history_repairs(entries: &[AgentMessage]) -> Result<Vec<AgentMessage>, ReactServiceError> {
    let mut repaired = repair_unanswered_tools(entries)?;
    let unchanged = unchanged_prefix(entries, &repaired);
    if unchanged == repaired.len() {
        return Ok(Vec::new());
    }
    if unchanged != entries.len() {
        return Err(invalid_history(
            "saved conversation requires historical tool repair",
        ));
    }
    Ok(repaired.split_off(unchanged))
}

fn awaits_model(entries: &[AgentMessage]) -> bool {
    entries.iter().rev().find_map(owes_model).unwrap_or(false)
}

fn owes_model(entry: &AgentMessage) -> Option<bool> {
    match entry.payload.as_ref()? {
        agent_message::Payload::Chat(chat) => Some(match chat.message.as_ref()? {
            chat_record::Message::Assistant(assistant) => {
                chat.truncated || !assistant.tool_calls.is_empty()
            }
            chat_record::Message::User(_) | chat_record::Message::Tool(_) => true,
            chat_record::Message::System(_) => false,
        }),
        agent_message::Payload::ContextWindow(window) => {
            let compaction = window.compaction.as_ref()?;
            compaction
                .recent
                .iter()
                .rev()
                .find_map(owes_model)
                .or_else(|| {
                    compaction
                        .summary
                        .as_deref()
                        .is_some_and(|summary| !summary.is_empty())
                        .then_some(true)
                })
        }
        agent_message::Payload::TaskResult(_) => Some(true),
        agent_message::Payload::Fork(_) => Some(false),
        agent_message::Payload::Extension(extension) => {
            // Startup pauses goals; an unconsumed continuation alone cannot resume the worker.
            extension
                .model_message
                .as_ref()
                .map(|_| extension.extension != goal::EXTENSION || extension.kind != "continue")
        }
        agent_message::Payload::Log(_)
        | agent_message::Payload::ToolApproval(_)
        | agent_message::Payload::TurnEnd(_) => None,
    }
}

const OPERATION_ABANDONED: &str = "the operation stopped before it finished";

fn turn_end_record(turn_id: Option<String>, outcome: &OperationOutcome) -> Option<AgentMessage> {
    let (outcome, failure) = match outcome {
        OperationOutcome::Completed => (TurnOutcome::Completed, None),
        OperationOutcome::Failed(failure) => (TurnOutcome::Failed, Some(failure)),
        OperationOutcome::Interrupted => (TurnOutcome::Interrupted, None),
        OperationOutcome::Closing { .. } => return None,
    };
    Some(AgentMessage {
        turn_id,
        payload: Some(agent_message::Payload::TurnEnd(TurnEndRecord {
            outcome: outcome.into(),
            error: failure.map(|failure| failure.message.clone()),
            error_kind: failure.map(|failure| failure.kind.to_string()),
        })),
        ..AgentMessage::default()
    })
}

fn unchanged_prefix(saved: &[AgentMessage], repaired: &[AgentMessage]) -> usize {
    saved
        .iter()
        .zip(repaired)
        .take_while(|(saved, repaired)| saved == repaired)
        .count()
}

fn repair_unanswered_tools(
    entries: &[AgentMessage],
) -> Result<Vec<AgentMessage>, ReactServiceError> {
    let mut repaired = Vec::with_capacity(entries.len());
    let mut pending: Vec<(ToolCall, Option<ToolApprovalOutcome>)> = Vec::new();
    let mut call_ids = HashSet::new();
    for entry in entries {
        if matches!(
            entry.payload,
            Some(agent_message::Payload::ContextWindow(_))
        ) {
            append_interrupted_tools(&mut repaired, &mut pending);
            call_ids.clear();
        }
        if let Some(agent_message::Payload::ToolApproval(record)) = &entry.payload {
            let Some((_, outcome)) = pending
                .iter_mut()
                .find(|(call, _)| call.id == record.call_id)
            else {
                return Err(invalid_history("approval has no unanswered call"));
            };
            *outcome = Some(record.outcome());
        }
        for message in entry.to_llm_messages() {
            match message {
                chat_record::Message::Assistant(assistant) => {
                    append_interrupted_tools(&mut repaired, &mut pending);
                    for call in &assistant.tool_calls {
                        if call.id.is_empty() {
                            return Err(invalid_history("tool call ID is empty"));
                        }
                        if !call_ids.insert(call.id.clone()) {
                            return Err(invalid_history(&format!(
                                "tool call ID {:?} is duplicated",
                                call.id
                            )));
                        }
                    }
                    pending = assistant
                        .tool_calls
                        .into_iter()
                        .map(|call| (call, None))
                        .collect();
                }
                chat_record::Message::Tool(tool) => {
                    let Some(index) = pending
                        .iter()
                        .position(|(call, _)| call.id == tool.tool_call_id)
                    else {
                        return Err(invalid_history(&format!(
                            "tool result {:?} has no unanswered call",
                            tool.tool_call_id
                        )));
                    };
                    pending.remove(index);
                }
                _ => append_interrupted_tools(&mut repaired, &mut pending),
            }
        }
        repaired.push(entry.clone());
    }
    append_interrupted_tools(&mut repaired, &mut pending);
    Ok(repaired)
}

fn append_interrupted_tools(
    repaired: &mut Vec<AgentMessage>,
    pending: &mut Vec<(ToolCall, Option<ToolApprovalOutcome>)>,
) {
    let turn_id = repaired.last().and_then(|entry| entry.turn_id.clone());
    for (call, approval) in pending.drain(..) {
        if approval == Some(ToolApprovalOutcome::Requested) {
            repaired.push(AgentMessage {
                turn_id: turn_id.clone(),
                ..AgentMessage::tool_approval(
                    &call,
                    ToolApprovalOutcome::Canceled,
                    ApprovalSource::Unspecified,
                )
            });
        }
        repaired.push(AgentMessage {
            turn_id: turn_id.clone(),
            ..interrupted_tool(&call)
        });
    }
}

fn invalid_history(detail: &str) -> ReactServiceError {
    ReactServiceError::Agent(format!("saved conversation history is invalid: {detail}"))
}

fn interrupted_tool(call: &ToolCall) -> AgentMessage {
    AgentMessage {
        payload: Some(agent_message::Payload::Chat(ChatRecord {
            message: Some(chat_record::Message::Tool(ToolMessage {
                tool_call_id: call.id.clone(),
                content: "Tool interrupted before its result was saved; it may or may not have run. Check the current state before retrying.".to_string(),
                name: call.function.as_ref().map(|function| function.name.clone()),
            })),
            success: false,
            ..ChatRecord::default()
        })),
        ..AgentMessage::default()
    }
}

fn task_result_message(info: TaskInfo, result: ToolOutput) -> AgentMessage {
    AgentMessage {
        id: Uuid::new_v4().to_string(),
        payload: Some(agent_message::Payload::TaskResult(TaskResultRecord {
            task_id: info.id,
            tool_name: info.tool_name,
            content: result.content,
            display: result.display,
            success: result.success,
        })),
        ..AgentMessage::default()
    }
}

#[cfg(test)]
#[path = "react_agent_service_test.rs"]
pub(crate) mod tests;
