//! Forward one attachment to an admitted guest call. Never reconnect or replay frames.

use std::time::Duration;

use super::{TerminalInput, TerminalOutput};
use crate::ExecutionLease;
use futures_util::TryStreamExt;
use mirror_protocol::daemon::{
    terminal_request, terminal_response, TerminalResponse, TerminalSize,
};
use mirror_sandbox::{
    run_command_request::Input, run_command_response::Event, run_command_result::Outcome,
    sandboxd_client::SandboxdClient, CommandRpc, CommandStart, SandboxTransportError,
    TerminalStart,
};
use tonic::{metadata::MetadataMap, transport::Channel, Status};

pub(super) async fn run(
    client: SandboxdClient<Channel>,
    metadata: MetadataMap,
    size: TerminalSize,
    input: TerminalInput,
    output: &TerminalOutput,
    lease: &mut ExecutionLease,
) -> Result<(), SandboxTransportError> {
    let frames = futures_util::stream::try_unfold(input, |mut input| async move {
        let frame = match input
            .try_next()
            .await
            .map_err(|_| closed())?
            .and_then(|frame| frame.payload)
        {
            Some(terminal_request::Payload::Input(bytes)) => Input::Stdin(bytes),
            Some(terminal_request::Payload::Resize(size)) => Input::Resize(dimensions(size)),
            _ => return Err(closed()),
        };
        Ok(Some((frame, input)))
    });
    let sink = futures_util::sink::unfold(output, |output, event| async move {
        match event {
            Event::Accepted(true) => {}
            Event::Stdout(bytes) => send(output, terminal_response::Payload::Output(bytes)).await?,
            _ => {
                return Err(SandboxTransportError::Failed(
                    "unexpected terminal event".into(),
                ))
            }
        }
        Ok(output)
    });
    if lease.is_closed() || output.is_closed() {
        return Err(closed());
    }
    let rpc = CommandRpc {
        start: CommandStart::Terminal(TerminalStart {
            call_id: uuid::Uuid::new_v4().to_string(),
            timeout_millis: Duration::from_hours(24).as_millis() as u64,
            size: Some(dimensions(size)),
        }),
        input: Box::pin(frames),
        output: Box::pin(sink),
        cancellation: Box::pin(async {
            tokio::select! { _ = output.closed() => {}, _ = lease.closed() => {} }
        }),
    };
    let completion = rpc.run(client, metadata, Duration::from_secs(30)).await?;
    if let Some(error) = completion.interruption {
        return Err(error);
    }
    match completion.result.outcome {
        Some(Outcome::ExitCode(code)) => {
            tokio::select! {
                _ = lease.closed() => Err(closed()),
                sent = send(output, terminal_response::Payload::ExitCode(code)) => sent,
            }
        }
        _ => Err(SandboxTransportError::Failed(
            "guest terminal unavailable".into(),
        )),
    }
}

fn dimensions(size: TerminalSize) -> mirror_sandbox::TerminalSize {
    mirror_sandbox::TerminalSize {
        rows: size.rows,
        cols: size.cols,
    }
}

async fn send(
    output: &TerminalOutput,
    payload: terminal_response::Payload,
) -> Result<(), SandboxTransportError> {
    output
        .send(Ok(TerminalResponse {
            payload: Some(payload),
        }))
        .await
        .map_err(|_| closed())
}

fn closed() -> SandboxTransportError {
    SandboxTransportError::Failed("terminal closed".into())
}

pub(super) fn status(error: SandboxTransportError) -> Status {
    if matches!(error, SandboxTransportError::OutcomeUnknown(_)) {
        Status::aborted("guest terminal outcome unknown; input was not replayed")
    } else {
        Status::failed_precondition("guest terminal unavailable or disconnected")
    }
}
