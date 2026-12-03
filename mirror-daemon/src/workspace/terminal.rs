//! An interactive local shell scoped to its execution lease.

use std::{os::unix::process::ExitStatusExt, path::Path, time::Duration};

use futures_util::TryStreamExt;
use mirror_protocol::daemon::{
    terminal_request, terminal_response::Payload, TerminalRequest, TerminalResponse, TerminalSize,
};
use pty_process::{Pty, Size};
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    process::Child,
    sync::mpsc,
};
use tonic::Status;

use crate::ExecutionLease;

pub struct Terminal {
    pty: Pty,
    shell: Child,
}

pub type TerminalInput = futures_util::stream::BoxStream<'static, Result<TerminalRequest, Status>>;

pub type TerminalOutput = mpsc::Sender<Result<TerminalResponse, Status>>;

pub fn terminal_size(size: TerminalSize) -> Result<Size, Status> {
    if !(1..=1000).contains(&size.rows) || !(1..=1000).contains(&size.cols) {
        return Err(Status::invalid_argument("invalid terminal dimensions"));
    }
    Ok(Size::new(size.rows as u16, size.cols as u16))
}

impl Terminal {
    pub fn open(directory: &Path, home: &Path, path: &str, size: Size) -> Result<Self, Status> {
        let (pty, slave) =
            pty_process::open().map_err(|_| Status::unavailable("could not allocate terminal"))?;
        pty.resize(size)
            .map_err(|_| Status::internal("could not size terminal"))?;
        // The daemon has a clean environment; the OS account owns the shell choice.
        let account = nix::unistd::User::from_uid(nix::unistd::getuid())
            .ok()
            .flatten()
            .filter(|user| user.shell.is_absolute())
            .ok_or_else(|| Status::failed_precondition("could not determine login shell"))?;
        let command = pty_process::Command::new(&account.shell).env_clear();
        #[cfg(target_os = "macos")]
        let command = command.arg("-l").env("CLICOLOR", "1");
        let shell = command
            .env("HOME", home)
            .env("PATH", path)
            .env("USER", &account.name)
            .env("LOGNAME", &account.name)
            .env("SHELL", &account.shell)
            .env("TERM", "xterm-256color")
            .env("COLORTERM", "truecolor")
            .env(
                "LC_CTYPE",
                if cfg!(target_os = "macos") {
                    "en_US.UTF-8"
                } else {
                    "C.UTF-8"
                },
            )
            .env("HISTFILE", "/dev/null")
            .current_dir(directory)
            .kill_on_drop(true)
            .spawn(slave)
            .map_err(|_| Status::unavailable("could not start workspace shell"))?;
        Ok(Self { pty, shell })
    }

    pub async fn serve(
        mut self,
        mut input: TerminalInput,
        output: &TerminalOutput,
        lease: &mut ExecutionLease,
    ) -> Result<(), Status> {
        let (mut reader, mut writer) = self.pty.split();
        let receive = async {
            while let Some(message) = input.try_next().await? {
                match message.payload {
                    Some(terminal_request::Payload::Input(bytes)) if bytes.len() <= 65536 => writer
                        .write_all(&bytes)
                        .await
                        .map_err(|_| Status::unavailable("terminal input closed"))?,
                    Some(terminal_request::Payload::Resize(size)) => writer
                        .resize(terminal_size(size)?)
                        .map_err(|_| Status::internal("could not resize terminal"))?,
                    _ => return Err(Status::invalid_argument("invalid terminal input")),
                }
            }
            Err(Status::cancelled("terminal input closed"))
        };
        let finish = async {
            let mut buffer = [0; 16384];
            let mut exited = None;
            loop {
                // After shell exit, don't wait forever on a job holding the slave open.
                // Never time out delivery of bytes already read from the terminal.
                let next = if exited.is_some() {
                    match tokio::time::timeout(Duration::from_millis(100), reader.read(&mut buffer))
                        .await
                    {
                        Ok(result) => result,
                        Err(_) => break,
                    }
                } else {
                    tokio::select! {
                        status = self.shell.wait() => {
                            exited = Some(status);
                            continue;
                        }
                        result = reader.read(&mut buffer) => result,
                    }
                };
                match next {
                    Ok(0) => break,
                    Err(e) if e.raw_os_error() == Some(nix::libc::EIO) => break,
                    Err(_) => return Err(Status::unavailable("terminal output closed")),
                    Ok(n) => send(output, Payload::Output(buffer[..n].to_vec())).await?,
                }
            }
            let status = match exited {
                Some(result) => result,
                None => self.shell.wait().await,
            }
            .map_err(|_| Status::internal("could not reap workspace shell"))?;
            send(
                output,
                Payload::ExitCode(
                    status
                        .code()
                        .unwrap_or_else(|| 128 + status.signal().unwrap_or(0)),
                ),
            )
            .await
        };
        let result = tokio::select! {
            _ = lease.closed() => Err(Status::cancelled("attachment closed")),
            _ = output.closed() => Err(Status::cancelled("terminal closed")),
            result = receive => result,
            result = finish => result,
        };
        // Closing the master hangs up the foreground job; reap the shell even if it ignores HUP.
        drop(self.pty);
        if result.is_err() {
            self.shell
                .kill()
                .await
                .map_err(|_| Status::aborted("shell termination unconfirmed"))?;
        }
        result
    }
}

async fn send(output: &TerminalOutput, payload: Payload) -> Result<(), Status> {
    output
        .send(Ok(TerminalResponse {
            payload: Some(payload),
        }))
        .await
        .map_err(|_| Status::cancelled("terminal closed"))
}
