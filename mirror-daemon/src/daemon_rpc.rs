//! Canonical DaemonRPC transport; attachment metadata is the execution boundary.

use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::time::Duration;

use futures_core::Stream;
use mirror_protocol::agent_rpc_server::AgentRpc;
use mirror_protocol::daemon::{
    self, daemon_rpc_server::DaemonRpc as DaemonService, exec_response, BatchGetDiffsRequest,
    BatchGetDiffsResponse, DaemonRpcBatchGetDiffsRequest, DaemonRpcBatchGetDiffsResponse,
    ExecRequest, ExecResponse,
};
use mirror_protocol::mirror::{
    mirror_rpc_server::MirrorRpc, DeleteSessionRequest, DeleteSessionResponse, ForkSessionRequest,
    ForkSessionResponse, ForkWorkspaceRequest, ForkWorkspaceResponse, GetSessionRequest,
    GetSessionResponse, ListSessionsRequest, ListSessionsResponse, StartSessionRequest,
    StartSessionResponse, WatchSessionsRequest, WatchSessionsResponse,
};
use mirror_protocol::{
    CallToolRequest, CallToolResponse, ClientMessage, GetMessagesRequest, GetMessagesResponse,
    SessionMessage,
};
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWriteExt};
use tokio::sync::{mpsc, oneshot, watch};
use tokio_stream::wrappers::ReceiverStream;
use tonic::{Request, Response, Status, Streaming};

use crate::workspace::Workspace;
use crate::{AttachmentRecovery, ExecutionLease, HistorySearch, Upgrade, WorkspaceRegistry};

/// No frontend adapter owns worker configuration, history or persisted identity.
#[derive(Clone, Debug)]
pub struct DaemonRpc {
    registry: WorkspaceRegistry,
    database: PathBuf,
    search: HistorySearch,
    info: daemon::GetDaemonInfoResponse,
    upgrades: mpsc::Sender<Upgrade>,
    upgrading: watch::Receiver<bool>,
}

impl DaemonRpc {
    fn check_identity<T>(&self, request: &Request<T>) -> Result<(), Status> {
        if let Some(expected) = request.metadata().get("mirror-daemon-id") {
            if expected.to_str().ok() != Some(self.info.instance_id.as_str()) {
                return Err(Status::failed_precondition(
                    "daemon changed; reconnect explicitly",
                ));
            }
        }
        Ok(())
    }

    async fn remote_request<W, T>(
        &self,
        request: Request<W>,
        unpack: impl FnOnce(W) -> (String, Option<T>),
    ) -> Result<(crate::workspace::Remote, Request<T>), Status> {
        self.check_identity(&request)?;
        let (metadata, _, wrapper) = request.into_parts();
        let (endpoint, inner) = unpack(wrapper);
        let mut upstream =
            Request::new(inner.ok_or_else(|| Status::invalid_argument("missing remote request"))?);
        // Carry only call-scoped tracing and the caller's deadline to the live origin.
        for key in ["traceparent", "grpc-timeout"] {
            if let Some(value) = metadata.get(key) {
                upstream.metadata_mut().insert(key, value.clone());
            }
        }
        let remote = self
            .registry
            .remote_connections
            .connect(&endpoint, "")
            .await?;
        Ok((remote, upstream))
    }

    pub fn new(
        registry: WorkspaceRegistry,
        database: PathBuf,
        info: daemon::GetDaemonInfoResponse,
        upgrades: mpsc::Sender<Upgrade>,
        upgrading: watch::Receiver<bool>,
    ) -> Self {
        Self {
            search: HistorySearch::start(database.clone(), registry.stopping()),
            registry,
            database,
            info,
            upgrades,
            upgrading,
        }
    }
}

#[tonic::async_trait]
impl DaemonService for DaemonRpc {
    async fn get_daemon_info(
        &self,
        _: Request<daemon::GetDaemonInfoRequest>,
    ) -> Result<Response<daemon::GetDaemonInfoResponse>, Status> {
        let mut info = self.info.clone();
        info.upgrading = *self.upgrading.borrow();
        Ok(Response::new(info))
    }

    async fn upgrade_daemon(
        &self,
        request: Request<daemon::UpgradeDaemonRequest>,
    ) -> Result<Response<daemon::UpgradeDaemonResponse>, Status> {
        self.check_identity(&request)?;
        let request = request.into_inner();
        if request.expected_instance_id != self.info.instance_id {
            return Err(Status::aborted("daemon changed before upgrade"));
        }
        let desired = request
            .application_version
            .parse::<pep440_rs::Version>()
            .map_err(|_| Status::invalid_argument("invalid application version"))?;
        let current = self
            .info
            .application_version
            .parse::<pep440_rs::Version>()
            .map_err(|_| Status::internal("invalid running application version"))?;
        if desired <= current {
            return Ok(Response::new(daemon::UpgradeDaemonResponse {}));
        }
        let (reply, result) = oneshot::channel();
        self.upgrades
            .try_send((request, reply))
            .map_err(|_| Status::unavailable("daemon upgrade already in progress"))?;
        result
            .await
            .map_err(|_| Status::unavailable("daemon upgrade stopped"))??;
        Ok(Response::new(daemon::UpgradeDaemonResponse {}))
    }

    async fn configure_daemon(
        &self,
        request: Request<daemon::ConfigureDaemonRequest>,
    ) -> Result<Response<daemon::ConfigureDaemonResponse>, Status> {
        self.registry.configure(request.into_inner()).await?;
        Ok(Response::new(daemon::ConfigureDaemonResponse {}))
    }

    async fn get_frontend_defaults(
        &self,
        request: Request<daemon::GetFrontendDefaultsRequest>,
    ) -> Result<Response<daemon::GetFrontendDefaultsResponse>, Status> {
        self.check_identity(&request)?;
        Ok(Response::new(self.registry.frontend_defaults().await?))
    }

    async fn resolve_directory(
        &self,
        request: Request<daemon::ResolveDirectoryRequest>,
    ) -> Result<Response<daemon::ResolveDirectoryResponse>, Status> {
        self.check_identity(&request)?;
        Ok(Response::new(
            self.registry
                .resolve_directory(request.into_inner())
                .await?,
        ))
    }

    async fn list_conversations(
        &self,
        request: Request<daemon::ListConversationsRequest>,
    ) -> Result<Response<daemon::ListConversationsResponse>, Status> {
        self.check_identity(&request)?;
        let mut request = request.into_inner();
        if request.limit > 500 || request.session_ids.len() > 500 {
            return Err(Status::invalid_argument(
                "conversation limit and identity count must not exceed 500",
            ));
        }
        if (request.recent_first
            && request.before_updated_at.is_some() == request.after_id.is_empty())
            || (!request.recent_first && request.before_updated_at.is_some())
        {
            return Err(Status::invalid_argument(
                "activity pagination requires both timestamp and identity",
            ));
        }
        let limit = if request.limit == 0 {
            100
        } else {
            request.limit
        };
        let recent_first = request.recent_first;
        request.limit = limit + 1;
        let database = self.database.clone();
        let mut conversations = tokio::task::spawn_blocking(move || {
            mirror_agent::local::list_conversations(&database, &request)
        })
        .await
        .map_err(|error| Status::internal(error.to_string()))?
        .map_err(|error| Status::failed_precondition(error.to_string()))?;
        let more = conversations.len() > limit as usize;
        conversations.truncate(limit as usize);
        let last = conversations.last().filter(|_| more);
        let next_after_id = last.map(|entry| entry.id.clone()).unwrap_or_default();
        let next_before_updated_at = last
            .filter(|_| recent_first)
            .map(|entry| entry.updated_at.unwrap_or_default());
        Ok(Response::new(daemon::ListConversationsResponse {
            conversations,
            next_after_id,
            next_before_updated_at,
        }))
    }

    async fn search_conversations(
        &self,
        request: Request<daemon::SearchConversationsRequest>,
    ) -> Result<Response<daemon::SearchConversationsResponse>, Status> {
        let request = request.into_inner();
        if request.query.len() > 1024
            || request.query.chars().count() > 256
            || request.limit > 50
            || request.session_ids.len() > 10_000
        {
            return Err(Status::invalid_argument(
                "conversation search exceeds query, limit or identity bounds",
            ));
        }
        Ok(Response::new(self.search.search(request).await?))
    }

    async fn get_prompt_history(
        &self,
        request: Request<daemon::GetPromptHistoryRequest>,
    ) -> Result<Response<daemon::GetPromptHistoryResponse>, Status> {
        self.check_identity(&request)?;
        let request = request.into_inner();
        if request.limit > 1000 {
            return Err(Status::invalid_argument("prompt limit exceeds 1000"));
        }
        let limit = if request.limit == 0 {
            1000
        } else {
            request.limit
        };
        let database = self.database.clone();
        let messages = tokio::task::spawn_blocking(move || {
            mirror_agent::local::prompt_history(&database, &request.session_id, limit)
        })
        .await
        .map_err(|error| Status::internal(error.to_string()))?
        .map_err(|error| Status::failed_precondition(error.to_string()))?;
        #[allow(deprecated)]
        let response = daemon::GetPromptHistoryResponse {
            prompts: messages
                .iter()
                .map(|message| message.content.clone())
                .collect(),
            messages,
        };
        Ok(Response::new(response))
    }

    async fn batch_get_diffs(
        &self,
        request: Request<DaemonRpcBatchGetDiffsRequest>,
    ) -> Result<Response<DaemonRpcBatchGetDiffsResponse>, Status> {
        self.check_identity(&request)?;
        let request = request.into_inner();
        let request = BatchGetDiffsRequest {
            session_id: request.session_id,
            sequences: request.sequences,
        };
        crate::transcript_diffs::validate(&request)?;
        let response = |batch: BatchGetDiffsResponse| {
            Response::new(DaemonRpcBatchGetDiffsResponse { diffs: batch.diffs })
        };
        if let Some(session) = self.registry.live_session(&request.session_id) {
            if session.settings().kind() == daemon::WorkspaceKind::Remote {
                return session.batch_get_diffs(request).await.map(response);
            }
        } else if self.registry.changes().borrow().workspaces.iter().any(|w| {
            w.session_id == request.session_id && w.kind() == daemon::WorkspaceKind::Remote
        }) {
            return Err(Status::failed_precondition(
                "reconnect to load hosted diffs",
            ));
        }
        let database = self.database.clone();
        tokio::task::spawn_blocking(move || {
            let mut diffs = crate::transcript_diffs::DiffBatch::default();
            for sequence in request.sequences {
                let page = mirror_agent::local::conversation_messages(
                    &database,
                    &daemon::GetConversationMessagesRequest {
                        session_id: request.session_id.clone(),
                        before_sequence: Some(sequence + 1),
                        limit: 1,
                        ..Default::default()
                    },
                )
                .map_err(|error| Status::failed_precondition(error.to_string()))?;
                diffs.push(sequence, page.messages)?;
            }
            Ok(response(diffs.finish()))
        })
        .await
        .map_err(|error| Status::internal(error.to_string()))?
    }

    async fn get_conversation_messages(
        &self,
        request: Request<daemon::GetConversationMessagesRequest>,
    ) -> Result<Response<daemon::GetConversationMessagesResponse>, Status> {
        self.check_identity(&request)?;
        let request = request.into_inner();
        if request.session_id.is_empty() || request.limit > 128 {
            return Err(Status::invalid_argument(
                "session identity is required; message limit must not exceed 128",
            ));
        }
        let summarize = request.omit_diffs;
        let response = |mut page: daemon::GetConversationMessagesResponse| {
            if summarize {
                page.omitted_diff_ids
                    .extend(crate::transcript_diffs::omit(&mut page.messages));
            }
            Response::new(page)
        };
        let include_runtime = request.include_runtime && request.before_sequence.is_none();
        if let Some(session) = self.registry.live_session(&request.session_id) {
            if include_runtime {
                return session.snapshot(request.limit).await.map(response);
            }
            if let Some(before) = request.before_sequence {
                if session.settings().kind() == daemon::WorkspaceKind::Remote {
                    return session
                        .hosted_history_before(
                            &request.session_id,
                            before,
                            request.limit,
                            summarize,
                        )
                        .await
                        .map(response);
                }
            }
        } else if request.before_sequence.is_some()
            && self.registry.changes().borrow().workspaces.iter().any(|w| {
                w.session_id == request.session_id && w.kind() == daemon::WorkspaceKind::Remote
            })
        {
            return Err(Status::failed_precondition(
                "reconnect to load earlier hosted messages",
            ));
        }
        let session_id = request.session_id.clone();
        let limit = request.limit;
        let database = self.database.clone();
        // History reads must not queue behind the registry's worker startup.
        let mut page = tokio::task::spawn_blocking(move || {
            mirror_agent::local::conversation_messages(&database, &request)
        })
        .await
        .map_err(|error| Status::internal(error.to_string()))?
        .map_err(|error| Status::failed_precondition(error.to_string()))?;
        if include_runtime {
            // A worker may have become available while the durable tail was read.
            if let Some(session) = self.registry.live_session(&session_id) {
                return session.snapshot(limit).await.map(response);
            }
            page.runtime = Some(daemon::ConversationRuntime::default());
        }
        Ok(response(page))
    }

    async fn export_conversation(
        &self,
        request: Request<daemon::ExportConversationRequest>,
    ) -> Result<Response<daemon::ExportConversationResponse>, Status> {
        self.check_identity(&request)?;
        let request = request.into_inner();
        let catalog = self
            .registry
            .snapshot(daemon::WatchWorkspacesRequest {
                include_closed: true,
                include_unmanaged: true,
                ..Default::default()
            })
            .await?;
        let source = catalog
            .workspaces
            .into_iter()
            .find(|w| {
                w.id == request.workspace_id
                    && w.session_id == request.session_id
                    && w.kind() == daemon::WorkspaceKind::Directory
            })
            .ok_or_else(|| {
                Status::failed_precondition("source is no longer a local folder or worktree")
            })?;
        let database = self.database.clone();
        let history = tokio::task::spawn_blocking(move || {
            crate::conversation_export::history(&database, request.session_id)
        })
        .await
        .map_err(|error| Status::internal(error.to_string()))??;
        let checkpoint = if request.snapshot {
            Some(
                mirror_agent::Checkpoints::new(source.directory.into())
                    .capture()
                    .await
                    .map_err(|e| Status::failed_precondition(e.to_string()))?
                    .ok_or_else(|| Status::failed_precondition("no repository to snapshot"))?,
            )
        } else {
            None
        };
        Ok(Response::new(daemon::ExportConversationResponse {
            personal_context: Some(self.registry.promotion_context().await?),
            history,
            checkpoint,
        }))
    }

    type WatchWorkspacesStream =
        Pin<Box<dyn Stream<Item = Result<daemon::WatchWorkspacesResponse, Status>> + Send>>;
    async fn watch_workspaces(
        &self,
        request: Request<daemon::WatchWorkspacesRequest>,
    ) -> Result<Response<Self::WatchWorkspacesStream>, Status> {
        self.check_identity(&request)?;
        let request = request.into_inner();
        if request
            .directory
            .as_ref()
            .is_some_and(|directory| !Path::new(directory).is_absolute())
        {
            return Err(Status::invalid_argument(
                "directory filter must be absolute",
            ));
        }
        if request.limit > 500 {
            return Err(Status::invalid_argument("workspace limit exceeds 500"));
        }
        let registry = self.registry.clone();
        let mut changes = registry.changes();
        let mut stopping = registry.stopping();
        let stream = async_stream::try_stream! {
            let mut refresh = tokio::time::interval(std::time::Duration::from_secs(2));
            refresh.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
            refresh.tick().await;
            let mut previous = None;
            loop {
                changes.borrow_and_update();
                if *stopping.borrow() { Err(Status::cancelled("daemon stopped"))?; }
                let snapshot = tokio::select! {
                    biased;
                    _ = stopping.changed() => Err(Status::cancelled("daemon stopped")),
                    snapshot = registry.snapshot(request.clone()) => snapshot,
                }?;
                if previous.as_ref() != Some(&snapshot) { previous = Some(snapshot.clone()); yield snapshot; }
                tokio::select! {
                    biased;
                    _ = stopping.changed() => Err(Status::cancelled("daemon stopped")),
                    changed = changes.changed() => {
                        if changed.is_err() { break; }
                        Ok(())
                    },
                    _ = refresh.tick(), if request.directory.is_some() => Ok(()),
                }?;
            }
        };
        Ok(Response::new(Box::pin(stream)))
    }

    async fn create_workspace(
        &self,
        request: Request<daemon::CreateWorkspaceRequest>,
    ) -> Result<Response<daemon::CreateWorkspaceResponse>, Status> {
        self.check_identity(&request)?;
        Ok(Response::new(daemon::CreateWorkspaceResponse {
            workspace: Some(self.registry.create(request.into_inner()).await?),
        }))
    }
    async fn update_workspace(
        &self,
        request: Request<daemon::UpdateWorkspaceRequest>,
    ) -> Result<Response<daemon::UpdateWorkspaceResponse>, Status> {
        self.check_identity(&request)?;
        Ok(Response::new(daemon::UpdateWorkspaceResponse {
            workspace: Some(self.registry.update(request.into_inner()).await?),
        }))
    }
    async fn switch_workspace_session(
        &self,
        request: Request<daemon::SwitchWorkspaceSessionRequest>,
    ) -> Result<Response<daemon::SwitchWorkspaceSessionResponse>, Status> {
        self.check_identity(&request)?;
        Ok(Response::new(daemon::SwitchWorkspaceSessionResponse {
            workspace: Some(self.registry.switch_session(request.into_inner()).await?),
        }))
    }
    async fn open_workspace(
        &self,
        request: Request<daemon::OpenWorkspaceRequest>,
    ) -> Result<Response<daemon::OpenWorkspaceResponse>, Status> {
        self.check_identity(&request)?;
        Ok(Response::new(daemon::OpenWorkspaceResponse {
            workspace: Some(
                self.registry
                    .open(request.into_inner().workspace_id)
                    .await?,
            ),
        }))
    }
    async fn close_workspace(
        &self,
        request: Request<daemon::CloseWorkspaceRequest>,
    ) -> Result<Response<daemon::CloseWorkspaceResponse>, Status> {
        self.check_identity(&request)?;
        self.registry
            .close(request.into_inner().workspace_id)
            .await?;
        Ok(Response::new(daemon::CloseWorkspaceResponse {}))
    }
    async fn fork_side_chat(
        &self,
        request: Request<daemon::ForkSideChatRequest>,
    ) -> Result<Response<daemon::ForkSideChatResponse>, Status> {
        self.check_identity(&request)?;
        let attachment = attachment_id(&request)?;
        let request = request.into_inner();
        let snapshot = request
            .snapshot
            .ok_or_else(|| Status::invalid_argument("missing fork snapshot"))?;
        uuid::Uuid::parse_str(&request.session_id)
            .map_err(|_| Status::invalid_argument("child session ID must be a UUID"))?;
        let child = self
            .registry
            .fork(
                attachment,
                ForkSessionRequest {
                    source_session_id: request.source_session_id,
                    session_id: request.session_id,
                    snapshot: Some(snapshot),
                    ..Default::default()
                },
                true,
            )
            .await?;
        Ok(Response::new(daemon::ForkSideChatResponse {
            session_id: child.session_id,
        }))
    }
    async fn delete_side_chat(
        &self,
        request: Request<daemon::DeleteSideChatRequest>,
    ) -> Result<Response<daemon::DeleteSideChatResponse>, Status> {
        self.check_identity(&request)?;
        self.registry.delete_side_chat(request.into_inner()).await?;
        Ok(Response::new(daemon::DeleteSideChatResponse {}))
    }
    async fn delete_workspace(
        &self,
        request: Request<daemon::DeleteWorkspaceRequest>,
    ) -> Result<Response<daemon::DeleteWorkspaceResponse>, Status> {
        self.check_identity(&request)?;
        self.registry.delete(request.into_inner()).await?;
        Ok(Response::new(daemon::DeleteWorkspaceResponse {}))
    }
    async fn delete_hosted_workspace(
        &self,
        request: Request<daemon::DeleteHostedWorkspaceRequest>,
    ) -> Result<Response<daemon::DeleteHostedWorkspaceResponse>, Status> {
        self.check_identity(&request)?;
        let cleanup_error = self
            .registry
            .delete_hosted(daemon::DeleteWorkspaceRequest {
                workspace_id: request.into_inner().workspace_id,
                delete_files: false,
            })
            .await?;
        Ok(Response::new(daemon::DeleteHostedWorkspaceResponse {
            cleanup_error,
        }))
    }
    async fn list_remote_workspaces(
        &self,
        request: Request<daemon::ListRemoteWorkspacesRequest>,
    ) -> Result<Response<daemon::ListRemoteWorkspacesResponse>, Status> {
        let (remote, request) = self
            .remote_request(request, |r| {
                (
                    r.remote_endpoint,
                    Some(mirror_protocol::mirror::ListWorkspacesRequest {}),
                )
            })
            .await?;
        let response = remote
            .runtime()
            .max_decoding_message_size(crate::MAX_FRAME_BYTES)
            .list_workspaces(request)
            .await?
            .into_inner();
        Ok(Response::new(daemon::ListRemoteWorkspacesResponse {
            workspaces: response.workspaces,
        }))
    }

    async fn list_remote_sessions(
        &self,
        request: Request<daemon::ListRemoteSessionsRequest>,
    ) -> Result<Response<daemon::ListRemoteSessionsResponse>, Status> {
        let (remote, request) = self
            .remote_request(request, |r| (r.remote_endpoint, r.request))
            .await?;
        let response = remote
            .lifecycle()
            .max_decoding_message_size(crate::MAX_FRAME_BYTES)
            .list_sessions(request)
            .await?
            .into_inner();
        Ok(Response::new(daemon::ListRemoteSessionsResponse {
            response: Some(response),
        }))
    }

    async fn start_remote_session(
        &self,
        request: Request<daemon::StartRemoteSessionRequest>,
    ) -> Result<Response<daemon::StartRemoteSessionResponse>, Status> {
        let (remote, request) = self
            .remote_request(request, |r| (r.remote_endpoint, r.request))
            .await?;
        let response = remote
            .lifecycle()
            .start_session(request)
            .await?
            .into_inner();
        Ok(Response::new(daemon::StartRemoteSessionResponse {
            response: Some(response),
        }))
    }

    async fn attach_workspace(
        &self,
        request: Request<daemon::AttachWorkspaceRequest>,
    ) -> Result<Response<daemon::AttachWorkspaceResponse>, Status> {
        if request
            .get_ref()
            .expected_daemon_id
            .as_ref()
            .is_some_and(|expected| expected != &self.info.instance_id)
        {
            return Err(Status::failed_precondition(
                "daemon changed; reconnect explicitly",
            ));
        }
        let mut response = self.registry.attach(request.into_inner()).await?;
        response.daemon_instance_id = self.info.instance_id.clone();
        Ok(Response::new(response))
    }

    type TerminalStream = ReceiverStream<Result<daemon::TerminalResponse, Status>>;
    async fn terminal(
        &self,
        request: Request<Streaming<daemon::TerminalRequest>>,
    ) -> Result<Response<Self::TerminalStream>, Status> {
        self.check_identity(&request)?;
        let (workspace, mut lease, terminals) =
            self.registry.execution(attachment_id(&request)?).await?;
        let mut input = request.into_inner();
        let first = tokio::select! {
            _ = lease.closed() => return Err(Status::cancelled("attachment closed")),
            first = tokio::time::timeout(Duration::from_secs(10), input.message()) => first.map_err(|_| Status::deadline_exceeded("terminal open timed out"))??,
        };
        use daemon::terminal_request::Payload;
        let (output, stream) = mpsc::channel(8);
        let size = match first.and_then(|frame| frame.payload) {
            Some(Payload::Open(size)) => size,
            Some(operation) => {
                terminals
                    .handle(operation, workspace, lease, input, output)
                    .await?;
                return Ok(Response::new(ReceiverStream::new(stream)));
            }
            None => return Err(Status::invalid_argument("missing terminal operation")),
        };
        crate::workspace::terminal_size(size)?;
        tokio::spawn(async move {
            if lease.is_closed() {
                return;
            }
            if let Err(error) = workspace
                .terminal(size, Box::pin(input), &output, &mut lease)
                .await
            {
                tokio::select! { _ = lease.closed() => {}, _ = output.send(Err(error)) => {} }
            }
        });
        Ok(Response::new(ReceiverStream::new(stream)))
    }

    type OpenPreviewStream = ReceiverStream<Result<daemon::OpenPreviewResponse, Status>>;
    async fn open_preview(
        &self,
        request: Request<daemon::OpenPreviewRequest>,
    ) -> Result<Response<Self::OpenPreviewStream>, Status> {
        self.check_identity(&request)?;
        let (workspace, mut lease, _) = self.registry.execution(attachment_id(&request)?).await?;
        let port = u16::try_from(request.into_inner().port)
            .ok()
            .filter(|p| *p >= 1024)
            .ok_or_else(|| Status::invalid_argument("invalid preview port"))?;
        let dir = tempfile::Builder::new()
            .permissions(std::os::unix::fs::PermissionsExt::from_mode(0o700))
            .prefix("mr-preview-")
            .tempdir_in("/tmp")
            .map_err(|_| Status::internal("preview directory unavailable"))?;
        let path = dir.path().join("site");
        let listener = tokio::net::UnixListener::bind(&path)
            .map_err(|_| Status::internal("preview socket unavailable"))?;
        let (send, stream) = mpsc::channel(1);
        send.try_send(Ok(daemon::OpenPreviewResponse {
            socket_path: path.to_string_lossy().into_owned(),
        }))
        .map_err(|_| Status::internal("preview closed"))?;
        tokio::spawn(async move {
            let _directory = dir;
            let mut connections = tokio::task::JoinSet::new();
            loop {
                tokio::select! {
                    biased;
                    _ = send.closed() => break,
                    _ = lease.closed() => break,
                    _ = connections.join_next(), if !connections.is_empty() => {},
                    opened = listener.accept(), if connections.len() < 32 => {
                        let Ok((socket, _)) = opened else { break };
                        let workspace = workspace.clone();
                        connections.spawn(async move { workspace.preview(port, socket).await });
                    }
                }
            }
        });
        Ok(Response::new(ReceiverStream::new(stream)))
    }

    type ExecStream = ReceiverStream<Result<ExecResponse, Status>>;
    async fn exec(
        &self,
        request: Request<ExecRequest>,
    ) -> Result<Response<Self::ExecStream>, Status> {
        let id = attachment_id(&request)?;
        self.check_identity(&request)?;
        let request = request.into_inner();
        if request.argv.is_empty()
            || request.argv.len() > 1024
            || request.argv.iter().map(String::len).sum::<usize>() > 65536
        {
            return Err(Status::invalid_argument(
                "invalid process argument count or size",
            ));
        }
        let (workspace, lease, _) = self.registry.execution(id).await?;
        let (output, stream) = mpsc::channel(16);
        tokio::spawn(async move {
            let result = run_process(workspace.as_ref(), lease, request, &output).await;
            if let Err(error) = result {
                let _ = output.send(Err(error)).await;
            }
        });
        Ok(Response::new(ReceiverStream::new(stream)))
    }
}

#[tonic::async_trait]
impl AgentRpc for DaemonRpc {
    type SessionStream = Pin<Box<dyn Stream<Item = Result<SessionMessage, Status>> + Send>>;
    async fn session(
        &self,
        request: Request<Streaming<ClientMessage>>,
    ) -> Result<Response<Self::SessionStream>, Status> {
        let id = attachment_id(&request)?;
        let (session, lease) = self.registry.authorize(id.clone(), None, false).await?;
        let recovery = match request
            .metadata()
            .get("mirror-resynchronize")
            .and_then(|value| value.to_str().ok())
        {
            Some("1")
                if request
                    .metadata()
                    .get("mirror-atomic-display")
                    .is_some_and(|value| value == "1") =>
            {
                AttachmentRecovery::InBandWithSnapshot
            }
            Some("1") => AttachmentRecovery::InBand,
            Some("history") => AttachmentRecovery::InBandWithHistory,
            _ => AttachmentRecovery::Reconnect,
        };
        Ok(Response::new(Box::pin(
            session
                .attach(id, request.into_inner(), lease, recovery)
                .await?,
        )))
    }
    async fn get_messages(
        &self,
        request: Request<GetMessagesRequest>,
    ) -> Result<Response<GetMessagesResponse>, Status> {
        let id = attachment_id(&request)?;
        let (session, _lease) = self
            .registry
            .authorize(id, Some(request.get_ref().session_id.clone()), false)
            .await?;
        session
            .get_messages(request.into_inner())
            .await
            .map(Response::new)
    }
    async fn call_tool(
        &self,
        request: Request<CallToolRequest>,
    ) -> Result<Response<CallToolResponse>, Status> {
        let id = attachment_id(&request)?;
        let (session, lease) = self
            .registry
            .authorize(id, Some(request.get_ref().session_id.clone()), true)
            .await?;
        session
            .call_tool(request.into_inner(), lease)
            .await
            .map(Response::new)
    }
}

#[tonic::async_trait]
impl MirrorRpc for DaemonRpc {
    async fn start_session(
        &self,
        _request: Request<StartSessionRequest>,
    ) -> Result<Response<StartSessionResponse>, Status> {
        Err(Status::unimplemented("use DaemonRPC workspace lifecycle"))
    }

    async fn list_sessions(
        &self,
        request: Request<ListSessionsRequest>,
    ) -> Result<Response<ListSessionsResponse>, Status> {
        self.check_identity(&request)?;
        let remote = self.registry.hosted_catalog().await?;
        let mut request = Request::new(request.into_inner());
        request.set_timeout(Duration::from_secs(120));
        remote.lifecycle().list_sessions(request).await
    }

    async fn get_session(
        &self,
        request: Request<GetSessionRequest>,
    ) -> Result<Response<GetSessionResponse>, Status> {
        self.check_identity(&request)?;
        let remote = self.registry.hosted_catalog().await?;
        let mut request = Request::new(request.into_inner());
        request.set_timeout(Duration::from_secs(120));
        remote.lifecycle().get_session(request).await
    }

    async fn delete_session(
        &self,
        request: Request<DeleteSessionRequest>,
    ) -> Result<Response<DeleteSessionResponse>, Status> {
        self.check_identity(&request)?;
        let remote = self.registry.hosted_catalog().await?;
        let mut request = Request::new(request.into_inner());
        request.set_timeout(Duration::from_secs(120));
        remote.lifecycle().delete_session(request).await
    }

    type WatchSessionsStream =
        Pin<Box<dyn Stream<Item = Result<WatchSessionsResponse, Status>> + Send>>;

    async fn watch_sessions(
        &self,
        request: Request<WatchSessionsRequest>,
    ) -> Result<Response<Self::WatchSessionsStream>, Status> {
        self.check_identity(&request)?;
        let remote = self.registry.hosted_catalog().await?;
        let stream = remote
            .lifecycle()
            .watch_sessions(request.into_inner())
            .await?;
        Ok(Response::new(Box::pin(stream.into_inner())))
    }

    async fn fork_workspace(
        &self,
        request: Request<ForkWorkspaceRequest>,
    ) -> Result<Response<ForkWorkspaceResponse>, Status> {
        self.registry
            .fork_workspace(attachment_id(&request)?, request.into_inner())
            .await
            .map(Response::new)
    }

    async fn fork_session(
        &self,
        request: Request<ForkSessionRequest>,
    ) -> Result<Response<ForkSessionResponse>, Status> {
        self.check_identity(&request)?;
        self.registry
            .fork(attachment_id(&request)?, request.into_inner(), false)
            .await
            .map(Response::new)
    }
}

async fn run_process(
    workspace: &dyn Workspace,
    mut lease: ExecutionLease,
    request: ExecRequest,
    output: &mpsc::Sender<Result<ExecResponse, Status>>,
) -> Result<(), Status> {
    if output.is_closed() || lease.is_closed() {
        return Err(Status::cancelled("process attachment closed before launch"));
    }
    let mut process = workspace.exec(&request.argv).await?;
    let stdin = process
        .stdin
        .take()
        .ok_or_else(|| Status::internal("process stdin unavailable"))?;
    let stdout = process
        .stdout
        .take()
        .ok_or_else(|| Status::internal("process stdout unavailable"))?;
    let stderr = process
        .stderr
        .take()
        .ok_or_else(|| Status::internal("process stderr unavailable"))?;
    let feeding = async {
        let mut stdin = stdin;
        if let Err(error) = stdin.write_all(request.stdin.as_bytes()).await {
            if error.kind() != std::io::ErrorKind::BrokenPipe {
                return Err(Status::failed_precondition("process stdin failed"));
            }
        }
        drop(stdin);
        Ok::<_, Status>(())
    };
    let result = {
        let streaming = async {
            let (_, _, _, code) = tokio::try_join!(
                feeding,
                pipe_process_output(stdout, output, true),
                pipe_process_output(stderr, output, false),
                process.wait(),
            )?;
            Ok::<_, Status>(code)
        };
        tokio::select! {
            biased;
            _ = output.closed() => Err(Status::cancelled("process client disconnected")),
            _ = lease.closed() => Err(Status::cancelled("session closed")),
            result = streaming => result,
            _ = tokio::time::sleep(Duration::from_secs(24 * 60 * 60)) => Err(Status::deadline_exceeded("workspace process timed out")),
        }
    };
    let code = match result {
        Ok(code) => code,
        Err(error) => {
            process.cancel().await?;
            return Err(error);
        }
    };
    output
        .send(Ok(ExecResponse {
            payload: Some(exec_response::Payload::ExitCode(code)),
        }))
        .await
        .map_err(|_| Status::cancelled("process client disconnected"))
}

async fn pipe_process_output(
    mut reader: impl AsyncRead + Unpin,
    output: &mpsc::Sender<Result<ExecResponse, Status>>,
    stdout: bool,
) -> Result<(), Status> {
    let mut buffer = vec![0; 65536];
    loop {
        let size = reader
            .read(&mut buffer)
            .await
            .map_err(|_| Status::internal("process output failed"))?;
        if size == 0 {
            return Ok(());
        }
        let bytes = buffer[..size].to_vec();
        let payload = if stdout {
            exec_response::Payload::Stdout(bytes)
        } else {
            exec_response::Payload::Stderr(bytes)
        };
        output
            .send(Ok(ExecResponse {
                payload: Some(payload),
            }))
            .await
            .map_err(|_| Status::cancelled("process client disconnected"))?;
    }
}

fn attachment_id<T>(request: &Request<T>) -> Result<String, Status> {
    request
        .metadata()
        .get("mirror-attachment-id")
        .and_then(|value| value.to_str().ok())
        .filter(|id| !id.is_empty())
        .map(str::to_owned)
        .ok_or_else(|| Status::unauthenticated("mirror-attachment-id metadata is required"))
}
