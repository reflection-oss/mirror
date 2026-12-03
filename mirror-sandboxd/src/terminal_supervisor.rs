//! Per-PTY subreaper: job control and daemonization do not change ownership of descendants.

use std::fs::{self, OpenOptions};
use std::io::{self, Write};
use std::os::fd::AsFd;
use std::path::Path;
use std::process::Command;
use std::time::Duration;

use nix::errno::Errno;
use nix::sys::signal::{kill, Signal};
use nix::sys::wait::{waitpid, WaitPidFlag, WaitStatus};
use nix::unistd::Pid;
use tokio::io::AsyncReadExt;
use tokio::net::unix::pipe::Receiver;
use tokio::signal::unix::{signal, SignalKind};

pub(crate) const SHELL_ENV_PREFIX: &str = "MIRROR_TERMINAL_ENV_";

/// Run one interactive shell and report its exit code only after all of its jobs are gone.
pub async fn supervise_terminal() -> io::Result<()> {
    #[cfg(target_os = "linux")]
    nix::sys::prctl::set_child_subreaper(true)?;
    if !cfg!(target_os = "linux") {
        return Err(io::Error::other(
            "guest terminal requires a Linux subreaper",
        ));
    }
    let mut control = Receiver::from_owned_fd(io::stdin().as_fd().try_clone_to_owned()?)?;
    let tty = OpenOptions::new().read(true).write(true).open("/dev/tty")?;
    let mut command = if Path::new("/bin/bash").exists() {
        let mut bash = Command::new("/bin/bash");
        bash.args(["--noprofile", "--norc"]);
        bash
    } else {
        Command::new("/bin/sh")
    };
    // Profile variables configure the shell, not the supervisor or its dynamic loader.
    command.env_clear();
    for key in ["HOME", "PATH", "TERM", "LANG"] {
        if let Some(value) = std::env::var_os(key) {
            command.env(key, value);
        }
    }
    for (key, value) in std::env::vars_os() {
        if let Some(name) = key.to_str().and_then(|k| k.strip_prefix(SHELL_ENV_PREFIX)) {
            command.env(name, value);
        }
    }
    let mut changed = signal(SignalKind::child())?;
    let mut shell = command
        .env("HISTFILE", "/dev/null")
        .arg("-i")
        .stdin(tty.try_clone()?)
        .stdout(tty.try_clone()?)
        .stderr(tty)
        .spawn()?;
    let pid = Pid::from_raw(shell.id() as i32);
    let mut byte = [0];
    // Collect adopted jobs as they exit; a long-lived terminal must not accumulate zombies.
    let code = loop {
        match next_child()? {
            WaitStatus::Exited(child, code) if child == pid => break code,
            WaitStatus::Signaled(child, signal, _) if child == pid => break 128 + signal as i32,
            WaitStatus::StillAlive => tokio::select! {
                _ = changed.recv() => {},
                _ = control.read(&mut byte) => { shell.kill()?; break 128 + Signal::SIGKILL as i32; }
            },
            _ => {}
        }
    };
    tokio::time::timeout(mirror_sandbox::STOP_GRACE, reap_descendants()).await??;
    // Only the supervisor writes this pipe, and only after waitpid reports ECHILD.
    io::stdout().lock().write_all(&[code as u8])
}

fn next_child() -> nix::Result<WaitStatus> {
    let flags = WaitPidFlag::WNOHANG;
    #[cfg(target_os = "linux")]
    let flags = flags | WaitPidFlag::__WALL;
    loop {
        match waitpid(Pid::from_raw(-1), Some(flags)) {
            Err(Errno::EINTR) => continue,
            result => return result,
        }
    }
}

async fn reap_descendants() -> io::Result<()> {
    loop {
        match next_child() {
            Err(Errno::ECHILD) => return Ok(()),
            Err(err) => return Err(err.into()),
            Ok(WaitStatus::StillAlive) => {}
            Ok(_) => continue,
        }
        // Only signal our own unreaped children. Their PIDs cannot be recycled before waitpid.
        for child in fs::read_to_string("/proc/thread-self/children")?.split_whitespace() {
            let pid = child.parse::<i32>().map_err(io::Error::other)?;
            if pid <= 1 {
                return Err(io::Error::other("invalid child PID"));
            }
            match kill(Pid::from_raw(pid), Signal::SIGKILL) {
                Ok(()) | Err(Errno::ESRCH) => {}
                Err(err) => return Err(err.into()),
            }
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
}
