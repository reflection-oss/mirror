//! One controlling terminal in the configured guest workspace, owned by its RPC.

use std::future::Future;
use std::io;
use std::path::Path;
use std::process::Stdio;
use std::time::Duration;

use mirror_sandbox::{
    run_command_request::Input, run_command_response::Event, run_command_result::Outcome,
    RunCommandRequest, RunCommandResponse, TerminalSize, TerminalStart, COMMAND_CHUNK_BYTES,
    SANDBOXD_WORKSPACE_VARIABLE, STOP_GRACE,
};
use pty_process::{Pty, Size};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::process::Child;
use tokio::sync::mpsc;

use crate::guest::Guest;
use crate::terminal_supervisor::SHELL_ENV_PREFIX;
use crate::tool_runner::refresh_workspace_cache;

fn size(dimensions: TerminalSize) -> Option<Size> {
    dimensions
        .valid()
        .then(|| Size::new(dimensions.rows as u16, dimensions.cols as u16))
}

fn open(guest: Option<&Guest>, initial: Size) -> Result<(Pty, Child), &'static str> {
    let workspace =
        std::env::var_os(SANDBOXD_WORKSPACE_VARIABLE).ok_or("guest workspace is not configured")?;
    if !Path::new(&workspace).is_absolute() {
        return Err("guest workspace must be absolute");
    }
    let (pty, slave) = pty_process::open().map_err(|_| "could not allocate guest terminal")?;
    pty.resize(initial)
        .map_err(|_| "could not size guest terminal")?;
    let mut command = pty_process::Command::new(
        std::env::current_exe().map_err(|_| "sandboxd executable unavailable")?,
    )
    .arg("terminal-supervisor")
    .stdin(Stdio::piped())
    .stdout(Stdio::piped())
    .env_clear()
    .env(
        "HOME",
        std::env::var_os("HOME").unwrap_or_else(|| workspace.clone()),
    )
    .env("PATH", "/usr/local/bin:/usr/bin:/bin")
    .env("TERM", "xterm-256color")
    .env("LANG", "C.UTF-8");
    if let Some(guest) = guest {
        command = command.envs(
            guest
                .environment()
                .iter()
                .map(|(key, value)| (format!("{SHELL_ENV_PREFIX}{key}"), value)),
        );
    }
    let supervisor = command
        .current_dir(workspace)
        .kill_on_drop(true)
        .spawn(slave)
        .map_err(|_| "could not start terminal supervisor")?;
    Ok((pty, supervisor))
}

pub(super) async fn run(
    start: TerminalStart,
    guest: Option<&Guest>,
    input: &mut tonic::Streaming<RunCommandRequest>,
    events: &mpsc::Sender<RunCommandResponse>,
    cancelled: impl Future<Output = ()>,
) -> Outcome {
    let Some(initial) = start.size.and_then(size) else {
        return Outcome::Rejected("invalid terminal dimensions".into());
    };
    if !(1..=86_400_000).contains(&start.timeout_millis) {
        return Outcome::Rejected("invalid terminal deadline".into());
    }
    if refresh_workspace_cache().await.is_err() {
        return Outcome::Rejected("could not refresh shared workspace".into());
    }
    let (mut pty, mut supervisor) = match open(guest, initial) {
        Ok(pair) => pair,
        Err(reason) => return Outcome::Rejected(reason.into()),
    };
    let control = supervisor.stdin.take().expect("piped supervisor control");
    let mut proof = supervisor.stdout.take().expect("piped supervisor result");
    let (mut reader, mut writer) = pty.split();
    let receive = async {
        while let Some(request) = input.message().await.map_err(io::Error::other)? {
            match request.input {
                Some(Input::Stdin(bytes)) if bytes.len() <= COMMAND_CHUNK_BYTES => {
                    writer.write_all(&bytes).await?
                }
                Some(Input::Resize(dimensions)) => writer
                    .resize(size(dimensions).ok_or_else(|| io::Error::other("invalid dimensions"))?)
                    .map_err(io::Error::other)?,
                _ => return Err(io::Error::other("invalid terminal input")),
            }
        }
        Ok::<_, io::Error>(())
    };
    let drain = async {
        let mut buffer = [0; 16384];
        loop {
            let count = match reader.read(&mut buffer).await {
                Ok(0) => break,
                Err(e) if e.raw_os_error() == Some(nix::libc::EIO) => break,
                read => read?,
            };
            events
                .send(RunCommandResponse {
                    event: Some(Event::Stdout(buffer[..count].to_vec())),
                })
                .await
                .map_err(|_| io::Error::other("terminal closed"))?;
        }
        Ok::<(), io::Error>(())
    };
    let finish = async { tokio::try_join!(wait_clean(&mut supervisor), drain) };
    let interruption = tokio::select! {
        biased;
        () = cancelled => Some(Outcome::Cancelled(true)),
        () = tokio::time::sleep(Duration::from_millis(start.timeout_millis)) => Some(Outcome::DeadlineExceeded(true)),
        result = finish => result.err().map(|_| Outcome::Failed("terminal output closed".into())),
        result = receive => Some(match result { Ok(()) => Outcome::Cancelled(true), Err(_) => Outcome::Failed("invalid or closed terminal input".into()) }),
    };
    // Close the control pipe, not the PTY, so teardown can finish with job control intact.
    drop(control);
    let evidence = async {
        wait_clean(&mut supervisor).await?;
        proof.read_u8().await
    };
    match tokio::time::timeout(STOP_GRACE.saturating_mul(2), evidence).await {
        Ok(Ok(code)) => interruption.unwrap_or(Outcome::ExitCode(i32::from(code))),
        _ => Outcome::Cancelled(false),
    }
}

async fn wait_clean(supervisor: &mut Child) -> io::Result<()> {
    if supervisor.wait().await?.success() {
        Ok(())
    } else {
        Err(io::Error::other("terminal cleanup unconfirmed"))
    }
}

#[cfg(test)]
#[path = "guest_terminal_test.rs"]
mod tests;
