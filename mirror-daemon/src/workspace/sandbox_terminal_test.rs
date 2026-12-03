use std::os::unix::fs::PermissionsExt;
use std::path::Path;

use assert_matches::assert_matches;
use futures_util::{stream, StreamExt};
use mirror_protocol::daemon::{terminal_request::Payload, TerminalRequest, TerminalSize};
use mirror_sandbox::{
    run_command_request::Input, run_command_response::Event, run_command_result::Outcome,
    sandboxd_server::Sandboxd, CancelRequest, CancelResponse, EgressEvent, EgressUpdate,
    ExecuteEvent, ExecuteRequest, RunCommandRequest, RunCommandResponse, RunCommandResult,
};
use pretty_assertions::assert_eq;
use prost::Message;
use tokio::sync::{mpsc, watch};
use tokio_stream::wrappers::ReceiverStream;
use tonic::{
    codec::{DecodeBuf, Decoder, EncodeBody, EncodeBuf, Encoder},
    Request, Response, Status, Streaming,
};

use super::*;
use crate::ExecutionLease;

// Keep the attachment input open after its first frame; only lease loss should cancel it.
struct Frame;
impl Encoder for Frame {
    type Item = TerminalRequest;
    type Error = Status;
    fn encode(&mut self, item: TerminalRequest, buf: &mut EncodeBuf<'_>) -> Result<(), Status> {
        item.encode(buf).unwrap();
        Ok(())
    }
}
impl Decoder for Frame {
    type Item = TerminalRequest;
    type Error = Status;
    fn decode(&mut self, buf: &mut DecodeBuf<'_>) -> Result<Option<TerminalRequest>, Status> {
        Ok(Some(TerminalRequest::decode(buf).unwrap()))
    }
}
fn input() -> Streaming<TerminalRequest> {
    terminal_input(b"echo fixture > host-fallback\n")
}
fn terminal_input(bytes: &[u8]) -> Streaming<TerminalRequest> {
    let frames = stream::iter([TerminalRequest {
        payload: Some(Payload::Input(bytes.to_vec())),
    }])
    .chain(stream::pending());
    Streaming::new_request(
        Frame,
        EncodeBody::new_client(Frame, frames.map(Ok), None, None),
        None,
        None,
    )
}

fn sandbox(root: &Path) -> Sandbox {
    let options = AgentOptions {
        executable: root.join("worker"),
        bundle: root.into(),
        database: root.join("db"),
        home: root.into(),
        runtime_directory: root.join("run"),
        state_directory: root.join("state"),
        path: "/usr/bin:/bin".into(),
    };
    Sandbox::new(
        Local::new(options, root.into()),
        WorkerSandbox {
            id: "fixture".into(),
            source: Some(Default::default()),
            ..Default::default()
        },
    )
}

#[tokio::test]
async fn missing_checked_transport_does_not_start_a_host_shell() {
    let home = tempfile::tempdir().unwrap();
    let (_attachment, attachment) = watch::channel(());
    let (_worker, worker) = watch::channel(());
    let (output, _stream) = mpsc::channel(1);
    let result = sandbox(home.path())
        .terminal(
            TerminalSize { rows: 24, cols: 80 },
            Box::pin(input()),
            &output,
            &mut ExecutionLease { attachment, worker },
        )
        .await;
    assert_matches!(result, Err(status) if status.code() == tonic::Code::Unavailable);
    assert!(!home.path().join("host-fallback").exists());
}

type Events = mpsc::Sender<Result<RunCommandResponse, Status>>;
struct Probe {
    requests: mpsc::Sender<(Streaming<RunCommandRequest>, Events)>,
    cancels: mpsc::Sender<String>,
}
#[tonic::async_trait]
impl Sandboxd for Probe {
    type RunCommandStream = ReceiverStream<Result<RunCommandResponse, Status>>;
    async fn run_command(
        &self,
        request: Request<Streaming<RunCommandRequest>>,
    ) -> Result<Response<Self::RunCommandStream>, Status> {
        let (tx, rx) = mpsc::channel(2);
        self.requests
            .send((request.into_inner(), tx))
            .await
            .unwrap();
        Ok(Response::new(ReceiverStream::new(rx)))
    }
    async fn cancel(
        &self,
        request: Request<CancelRequest>,
    ) -> Result<Response<CancelResponse>, Status> {
        self.cancels
            .send(request.into_inner().call_id)
            .await
            .unwrap();
        Ok(Response::new(CancelResponse {}))
    }
    type ExecuteStream = ReceiverStream<Result<ExecuteEvent, Status>>;
    async fn execute(
        &self,
        _: Request<ExecuteRequest>,
    ) -> Result<Response<Self::ExecuteStream>, Status> {
        Err(Status::unimplemented("terminal fixture"))
    }
    type EgressStream = ReceiverStream<Result<EgressEvent, Status>>;
    async fn egress(
        &self,
        _: Request<Streaming<EgressUpdate>>,
    ) -> Result<Response<Self::EgressStream>, Status> {
        Err(Status::unimplemented("terminal fixture"))
    }
}

struct Call {
    home: tempfile::TempDir,
    attachment: watch::Sender<()>,
    _worker: watch::Sender<()>,
    _output: mpsc::Receiver<Result<mirror_protocol::daemon::TerminalResponse, Status>>,
    frames: Streaming<RunCommandRequest>,
    events: Events,
    cancelled: mpsc::Receiver<String>,
    result: tokio::task::JoinHandle<Result<(), Status>>,
    id: String,
}

async fn connect() -> Call {
    let home = tempfile::tempdir().unwrap();
    let root = home.path();
    let guest = tokio::net::TcpListener::bind((std::net::Ipv4Addr::LOCALHOST, 0))
        .await
        .unwrap();
    let port = guest.local_addr().unwrap().port();
    let sandbox = sandbox(root);
    let launcher = &sandbox.local.options.executable;
    std::fs::write(
        launcher,
        format!(
            r#"#!/bin/bash
set -eu
[ "$1" = sandbox ]
printf '%s\n' "$2" >> "$HOME/calls"
if [ "$2" = quarantine ]; then [ "$3" = fixture ]; exit; fi
[ "$2" = connect ] && [ "$4" = "$HOME" ] || exit 1
exec 3<>/dev/tcp/127.0.0.1/{port} 4<&0
cat <&4 >&3 &
exec cat <&3
"#
        ),
    )
    .unwrap();
    std::fs::set_permissions(launcher, std::fs::Permissions::from_mode(0o700)).unwrap();
    let (requests, mut calls) = mpsc::channel(1);
    let (cancels, cancelled) = mpsc::channel(1);
    tokio::spawn(async move {
        let (stream, _) = guest.accept().await.unwrap();
        let (reader, writer) = stream.into_split();
        mirror_sandbox::serve_connection(
            reader,
            writer,
            Probe { requests, cancels },
            watch::channel(false).0,
        )
        .await
        .unwrap();
    });
    let (attachment_tx, attachment) = watch::channel(());
    let (worker_tx, worker) = watch::channel(());
    let (output, stream) = mpsc::channel(1);
    let call = tokio::spawn(async move {
        sandbox
            .terminal(
                TerminalSize { rows: 24, cols: 80 },
                Box::pin(input()),
                &output,
                &mut ExecutionLease { attachment, worker },
            )
            .await
    });
    let (mut frames, events) = calls.recv().await.unwrap();
    let Some(Input::Terminal(start)) = frames.message().await.unwrap().unwrap().input else {
        panic!("expected terminal admission")
    };
    Call {
        home,
        attachment: attachment_tx,
        _worker: worker_tx,
        _output: stream,
        frames,
        events,
        cancelled,
        result: call,
        id: start.call_id,
    }
}

async fn emit(events: &Events, event: Event) {
    events
        .send(Ok(RunCommandResponse { event: Some(event) }))
        .await
        .unwrap();
}
fn completed(outcome: Outcome) -> Event {
    Event::Completed(RunCommandResult {
        outcome: Some(outcome),
    })
}

#[tokio::test]
async fn admission_refusal_neither_replays_nor_quarantines() {
    let c = connect().await;
    emit(&c.events, completed(Outcome::Rejected("fixture".into()))).await;
    assert_eq!(
        c.result.await.unwrap().unwrap_err().code(),
        tonic::Code::FailedPrecondition
    );
    assert_eq!(
        std::fs::read_to_string(c.home.path().join("calls")).unwrap(),
        "connect\n"
    );
    assert!(!c.home.path().join("host-fallback").exists());
}

#[tokio::test]
async fn lease_closed_during_admission_does_not_forward_buffered_input() {
    let mut c = connect().await;
    drop(c.attachment);
    emit(&c.events, Event::Accepted(true)).await;
    assert_eq!(c.cancelled.recv().await.unwrap(), c.id);
    emit(&c.events, completed(Outcome::Cancelled(true))).await;
    assert!(c.frames.message().await.unwrap().is_none());
    assert_eq!(
        c.result.await.unwrap().unwrap_err().code(),
        tonic::Code::FailedPrecondition
    );
}

#[tokio::test]
async fn unknown_outcome_after_input_quarantines_once_without_replay() {
    let mut c = connect().await;
    emit(&c.events, Event::Accepted(true)).await;
    assert_matches!(c.frames.message().await.unwrap().unwrap().input, Some(Input::Stdin(bytes)) if bytes == b"echo fixture > host-fallback\n");
    drop(c.attachment);
    assert_eq!(c.cancelled.recv().await.unwrap(), c.id);
    emit(&c.events, completed(Outcome::Cancelled(false))).await;
    assert_eq!(
        c.result.await.unwrap().unwrap_err().code(),
        tonic::Code::Aborted
    );
    assert_eq!(
        std::fs::read_to_string(c.home.path().join("calls")).unwrap(),
        "connect\nquarantine\n"
    );
    assert!(!c.home.path().join("host-fallback").exists());
}

#[tokio::test]
async fn hosted_reattach_preserves_one_guest_call_until_explicit_end() {
    use crate::workspace::{PersistentTerminals, RemoteConnections};
    use mirror_protocol::daemon::{terminal_response, PersistentTerminal};
    use mirror_sandbox::sandboxd_server::SandboxdServer;
    use std::sync::Arc;
    use tokio_stream::wrappers::TcpListenerStream;

    let listener = tokio::net::TcpListener::bind((std::net::Ipv4Addr::LOCALHOST, 0))
        .await
        .unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let (requests, mut calls) = mpsc::channel(1);
    let (cancels, mut cancelled) = mpsc::channel(1);
    tokio::spawn(
        tonic::transport::Server::builder()
            .add_service(SandboxdServer::with_interceptor(
                Probe { requests, cancels },
                |r: Request<()>| {
                    assert_eq!(
                        r.metadata().get("x-mirror-session-id").unwrap(),
                        "hosted-session"
                    );
                    Ok(r)
                },
            ))
            .serve_with_incoming(TcpListenerStream::new(listener)),
    );
    let workspace = Arc::new(
        RemoteConnections::default()
            .connect(&url, "hosted-session")
            .await
            .unwrap(),
    );
    let terminals = PersistentTerminals::default();
    let id = uuid::Uuid::new_v4().to_string();
    let open = |resume| {
        Payload::Persistent(PersistentTerminal {
            id: id.clone(),
            size: Some(TerminalSize { rows: 24, cols: 80 }),
            resume,
        })
    };
    let (_worker, worker) = watch::channel(());
    let (first, attachment) = watch::channel(());
    let (output, mut view) = mpsc::channel(8);
    terminals
        .handle(
            open(false),
            workspace.clone(),
            ExecutionLease {
                attachment,
                worker: worker.clone(),
            },
            input(),
            output,
        )
        .await
        .unwrap();
    let (mut frames, events) = calls.recv().await.unwrap();
    let Some(Input::Terminal(start)) = frames.message().await.unwrap().unwrap().input else {
        panic!("expected guest PTY")
    };
    emit(&events, Event::Accepted(true)).await;
    emit(&events, Event::Stdout(b"guest output".to_vec())).await;
    let _ = view.recv().await.unwrap().unwrap(); // Initial empty scrollback.
    assert_matches!(view.recv().await.unwrap().unwrap().payload, Some(terminal_response::Payload::Output(bytes)) if bytes == b"guest output");
    drop(first);
    assert!(view.recv().await.is_none());
    let (_second, attachment) = watch::channel(());
    let (output, mut replay) = mpsc::channel(8);
    terminals
        .handle(
            open(true),
            workspace.clone(),
            ExecutionLease {
                attachment: attachment.clone(),
                worker: worker.clone(),
            },
            input(),
            output,
        )
        .await
        .unwrap();
    assert_matches!(replay.recv().await.unwrap().unwrap().payload, Some(terminal_response::Payload::Replay(bytes)) if bytes == b"guest output");
    emit(&events, Event::Stdout(b"still live".to_vec())).await;
    assert_matches!(replay.recv().await.unwrap().unwrap().payload, Some(terminal_response::Payload::Output(bytes)) if bytes == b"still live");
    let (output, mut ack) = mpsc::channel(1);
    terminals
        .handle(
            Payload::End(id.clone()),
            workspace.clone(),
            ExecutionLease {
                attachment: attachment.clone(),
                worker: worker.clone(),
            },
            input(),
            output,
        )
        .await
        .unwrap();
    assert_eq!(cancelled.recv().await.unwrap(), start.call_id);
    assert_matches!(ack.try_recv(), Err(mpsc::error::TryRecvError::Empty));
    let (output, _view) = mpsc::channel(1);
    assert_matches!(terminals.handle(open(false), workspace, ExecutionLease {attachment,worker}, input(), output).await, Err(status) if status.code() == tonic::Code::AlreadyExists);
    emit(&events, completed(Outcome::Cancelled(true))).await;
    assert_matches!(
        ack.recv().await.unwrap().unwrap().payload,
        Some(terminal_response::Payload::Ended(true))
    );
}

#[tokio::test]
async fn local_job_survives_reattachment_and_releases_its_pipe_on_expiry() {
    use crate::workspace::PersistentTerminals;
    use mirror_protocol::daemon::PersistentTerminal;
    use tokio::io::AsyncReadExt;

    let root = tempfile::tempdir().unwrap();
    let pipe = root.path().join("job");
    nix::unistd::mkfifo(&pipe, nix::sys::stat::Mode::S_IRWXU).unwrap();
    let workspace = std::sync::Arc::new(sandbox(root.path()).local);
    let terminals = PersistentTerminals::default();
    let (client, attachment) = watch::channel(());
    let (_worker, worker) = watch::channel(());
    let (output, mut events) = mpsc::channel(16);
    let open = PersistentTerminal {
        id: uuid::Uuid::new_v4().to_string(),
        size: Some(TerminalSize { rows: 24, cols: 80 }),
        resume: false,
    };
    terminals
        .handle(
            Payload::Persistent(open.clone()),
            workspace.clone(),
            ExecutionLease {
                attachment,
                worker: worker.clone(),
            },
            terminal_input(b"sh -c 'exec 9>job; printf R >&9; exec cat >&9'\n"),
            output,
        )
        .await
        .unwrap();
    let mut reader = tokio::fs::File::open(pipe).await.unwrap();
    assert_eq!(reader.read_u8().await.unwrap(), b'R');
    drop(client);
    while events.recv().await.is_some() {}
    let (second, attachment) = watch::channel(());
    let (output, mut replay) = mpsc::channel(16);
    terminals
        .handle(
            Payload::Persistent(PersistentTerminal {
                resume: true,
                ..open
            }),
            workspace,
            ExecutionLease { attachment, worker },
            terminal_input(b"reattached\n"),
            output,
        )
        .await
        .unwrap();
    let mut response = [0; 11];
    reader.read_exact(&mut response).await.unwrap();
    assert_eq!(&response, b"reattached\n");
    advance_past_reconnect_grace().await;
    assert!(!replay.is_closed());
    drop(second);
    while replay.recv().await.is_some() {}
    advance_past_reconnect_grace().await;
    assert_eq!(reader.read(&mut [0]).await.unwrap(), 0);
}

// Only advance time in the local PTY test; the hosted HTTP/2 transport has its own deadlines.
async fn advance_past_reconnect_grace() {
    tokio::time::pause();
    tokio::time::advance(std::time::Duration::from_secs(61)).await;
    tokio::time::resume();
}
