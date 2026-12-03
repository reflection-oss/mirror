//! Workspace-owned PTYs; only the current authorized view can submit input.

use super::{terminal_size, TerminalOutput, Workspace};
use crate::ExecutionLease;
use mirror_protocol::daemon::{
    terminal_request::Payload as Request, terminal_response::Payload, TerminalList,
    TerminalRequest, TerminalResponse, TerminalSize,
};
use std::{collections::VecDeque, sync::Arc};
use tokio::sync::{mpsc, oneshot, watch};
use tokio_stream::wrappers::ReceiverStream;
use tonic::{Status, Streaming};
use uuid::Uuid;

#[derive(Clone)]
pub struct PersistentTerminals(mpsc::Sender<Command>);

const RECONNECT_GRACE: std::time::Duration = std::time::Duration::from_secs(60);
const HISTORY_BYTES: usize = 256 * 1024;

struct Shell {
    id: Uuid,
    views: Option<mpsc::Sender<View>>,
    finished: watch::Receiver<Option<Result<(), Status>>>,
}

struct Command {
    operation: Request,
    workspace: Arc<dyn Workspace>,
    lease: ExecutionLease,
    input: Streaming<TerminalRequest>,
    output: TerminalOutput,
    reply: oneshot::Sender<Result<(), Status>>,
}

impl Default for PersistentTerminals {
    fn default() -> Self {
        let (tx, mut rx) = mpsc::channel::<Command>(16);
        tokio::spawn(async move {
            let mut shells = Vec::new();
            while let Some(command) = rx.recv().await {
                let result = dispatch(
                    &mut shells,
                    command.operation,
                    command.workspace,
                    command.lease,
                    command.input,
                    command.output,
                );
                let _ = command.reply.send(result);
            }
        });
        Self(tx)
    }
}

struct View {
    id: Uuid,
    size: TerminalSize,
    input: Streaming<TerminalRequest>,
    output: TerminalOutput,
    lease: ExecutionLease,
}

fn response(payload: Payload) -> TerminalResponse {
    TerminalResponse {
        payload: Some(payload),
    }
}

impl PersistentTerminals {
    pub async fn handle(
        &self,
        operation: Request,
        workspace: Arc<dyn Workspace>,
        lease: ExecutionLease,
        input: Streaming<TerminalRequest>,
        output: TerminalOutput,
    ) -> Result<(), Status> {
        let (reply, result) = oneshot::channel();
        self.0
            .try_send(Command {
                operation,
                workspace,
                lease,
                input,
                output,
                reply,
            })
            .map_err(|_| Status::unavailable("terminal registry busy or closed"))?;
        result
            .await
            .map_err(|_| Status::unavailable("terminal registry closed"))?
    }
}

fn dispatch(
    shells: &mut Vec<Shell>,
    operation: Request,
    workspace: Arc<dyn Workspace>,
    lease: ExecutionLease,
    input: Streaming<TerminalRequest>,
    output: TerminalOutput,
) -> Result<(), Status> {
    if lease.is_closed() {
        return Err(Status::cancelled("attachment closed"));
    }
    shells.retain(|shell| !matches!(*shell.finished.borrow(), Some(Ok(()))));
    let result = match operation {
        Request::List(true) => Payload::Terminals(TerminalList {
            ids: shells.iter().map(|shell| shell.id.to_string()).collect(),
        }),
        Request::End(id) => {
            let id = parse_id(&id)?;
            if let Some(shell) = shells.iter_mut().find(|s| s.id == id) {
                shell.views.take();
                let mut finished = shell.finished.clone();
                tokio::spawn(async move {
                    let outcome = match finished.wait_for(Option::is_some).await {
                        Ok(value) => value.clone().expect("waited for completion"),
                        Err(_) => Err(Status::aborted("terminal termination unconfirmed")),
                    };
                    let _ = output
                        .send(outcome.map(|()| response(Payload::Ended(true))))
                        .await;
                });
                return Ok(());
            }
            Payload::Ended(true)
        }
        Request::Persistent(open) => {
            let size = open
                .size
                .ok_or_else(|| Status::invalid_argument("missing dimensions"))?;
            terminal_size(size)?;
            let id = parse_id(&open.id)?;
            let view = View {
                id,
                size,
                input,
                output,
                lease,
            };
            if open.resume {
                let shell = shells
                    .iter()
                    .find(|s| s.id == id)
                    .ok_or_else(|| Status::not_found("terminal exited"))?;
                shell
                    .views
                    .as_ref()
                    .ok_or_else(|| Status::failed_precondition("terminal stopping"))?
                    .try_send(view)
                    .map_err(|_| Status::unavailable("terminal unavailable"))?;
            } else {
                if shells.iter().any(|s| s.id == id) {
                    return Err(Status::already_exists("terminal exists"));
                }
                if shells.len() >= 8 {
                    return Err(Status::resource_exhausted(
                        "workspace terminal limit reached",
                    ));
                }
                let (tx, rx) = mpsc::channel(1);
                let (complete, finished) = watch::channel(None);
                shells.push(Shell {
                    id,
                    views: Some(tx),
                    finished,
                });
                tokio::spawn(async move {
                    complete.send_replace(Some(run(workspace, view, rx).await));
                });
            }
            return Ok(());
        }
        _ => return Err(Status::invalid_argument("invalid terminal operation")),
    };
    output
        .try_send(Ok(response(result)))
        .map_err(|_| Status::cancelled("terminal disconnected"))
}

fn parse_id(id: &str) -> Result<Uuid, Status> {
    Uuid::parse_str(id).map_err(|_| Status::invalid_argument("invalid terminal id"))
}

async fn run(
    workspace: Arc<dyn Workspace>,
    first: View,
    mut views: mpsc::Receiver<View>,
) -> Result<(), Status> {
    if first.lease.is_closed() {
        return Ok(());
    }
    let size = first.size;
    // The backend is cancelled by explicit end or worker shutdown, not a view disconnect.
    let (lifetime, attachment) = watch::channel(());
    let mut lease = ExecutionLease {
        attachment,
        worker: first.lease.worker.clone(),
    };
    let mut stopping = lease.worker.clone();
    let (commands, input) = mpsc::channel(1);
    let (output, mut events) = mpsc::channel(8);
    let backend = tokio::spawn(async move {
        if let Err(error) = workspace
            .terminal(
                size,
                Box::pin(ReceiverStream::new(input)),
                &output,
                &mut lease,
            )
            .await
        {
            let unknown = error.code() == tonic::Code::Aborted;
            let _ = output.send(Err(error.clone())).await;
            if unknown {
                return Err(error);
            }
        }
        Ok(())
    });
    let mut history = VecDeque::new();
    let mut current = Some(first);
    loop {
        let service = async {
            let Some(view) = current.as_mut() else {
                // Output must not renew a detached terminal’s lease. Reattachment drops the timer.
                let drain = async {
                    while let Some(event) = events.recv().await {
                        remember(&mut history, &event);
                    }
                };
                let _ = tokio::time::timeout(RECONNECT_GRACE, drain).await;
                return true;
            };
            view.serve(&commands, &mut events, &mut history).await
        };
        tokio::select! {
            _ = stopping.changed() => break,
            next = views.recv() => { if next.is_none() { break; } current = next; },
            ended = service => { if ended { break; } current = None; },
        }
    }
    drop(lifetime);
    drop(events);
    backend
        .await
        .map_err(|_| Status::aborted("terminal termination unconfirmed"))?
}

impl View {
    /// Returns true on backend exit, false when only this view should be detached.
    async fn serve(
        &mut self,
        commands: &mpsc::Sender<Result<TerminalRequest, Status>>,
        events: &mut mpsc::Receiver<Result<TerminalResponse, Status>>,
        history: &mut VecDeque<u8>,
    ) -> bool {
        let receive = async {
            commands
                .send(Ok(TerminalRequest {
                    payload: Some(Request::Resize(self.size)),
                }))
                .await
                .ok()?;
            while let Ok(Some(frame)) = self.input.message().await {
                match &frame.payload {
                    Some(Request::Input(bytes)) if bytes.len() <= 65536 => {}
                    Some(Request::Resize(size)) if terminal_size(*size).is_ok() => {}
                    Some(Request::End(id)) if Uuid::parse_str(id) == Ok(self.id) => return Some(()),
                    _ => break,
                }
                commands.send(Ok(frame)).await.ok()?;
            }
            None::<()>
        };
        let transmit = async {
            if self
                .output
                .send(Ok(response(Payload::Replay(
                    history.iter().copied().collect(),
                ))))
                .await
                .is_err()
            {
                return false;
            }
            while let Some(event) = events.recv().await {
                remember(history, &event);
                if self.output.send(event).await.is_err() {
                    return false;
                }
            }
            true
        };
        tokio::select! { biased;
            _ = self.lease.closed() => false,
            _ = self.output.closed() => false,
            end = receive => end.is_some(),
            ended = transmit => ended,
        }
    }
}

fn remember(history: &mut VecDeque<u8>, event: &Result<TerminalResponse, Status>) {
    if let Ok(TerminalResponse {
        payload: Some(Payload::Output(bytes)),
    }) = event
    {
        let bytes = &bytes[bytes.len().saturating_sub(HISTORY_BYTES)..];
        history.drain(..(history.len() + bytes.len()).saturating_sub(HISTORY_BYTES));
        history.extend(bytes);
    }
}
