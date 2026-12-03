use std::process::Stdio;
use std::time::Duration;

use assert_matches::assert_matches;
use mirror_sandbox::{
    connect, run_command_request::Input, run_command_response::Event, run_command_result::Outcome,
    RunCommandRequest, TerminalSize, TerminalStart,
};
use pretty_assertions::assert_eq;
use tokio::sync::{mpsc, watch};
use tokio_stream::wrappers::ReceiverStream;

type Client = mirror_sandbox::sandboxd_client::SandboxdClient<tonic::transport::Channel>;

async fn guest(workspace: &std::path::Path) -> (tokio::process::Child, Client) {
    let mut guest =
        tokio::process::Command::new(std::env::var_os("SANDBOXD_BIN").expect("guest binary"))
            .arg("serve")
            .arg(workspace)
            .env("MIRROR_PRIVATE_CANARY", "not-for-the-shell")
            .kill_on_drop(true)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .expect("sandboxd");
    let client = connect(
        guest.stdout.take().unwrap(),
        guest.stdin.take().unwrap(),
        watch::channel(false).0,
    )
    .await
    .unwrap();
    (guest, client)
}
async fn terminal(
    client: &mut Client,
    id: &str,
) -> (
    mpsc::Sender<RunCommandRequest>,
    tonic::Streaming<mirror_sandbox::RunCommandResponse>,
) {
    let (send, recv) = mpsc::channel(4);
    frame(
        &send,
        Input::Terminal(TerminalStart {
            call_id: id.into(),
            timeout_millis: 30_000,
            size: Some(TerminalSize { rows: 24, cols: 80 }),
        }),
    )
    .await;
    let mut events = client
        .run_command(ReceiverStream::new(recv))
        .await
        .unwrap()
        .into_inner();
    assert_matches!(
        events.message().await.unwrap().unwrap().event,
        Some(Event::Accepted(true))
    );
    (send, events)
}

async fn frame(send: &mpsc::Sender<RunCommandRequest>, input: Input) {
    send.send(RunCommandRequest { input: Some(input) })
        .await
        .unwrap();
}

#[tokio::test]
async fn guest_terminal_has_a_tty_and_drains_binary_output_before_exit() {
    let workspace = tempfile::tempdir().unwrap();
    let (_guest, mut client) = guest(workspace.path()).await;
    let (send, mut events) = terminal(&mut client, "binary").await;
    frame(
        &send,
        Input::Resize(TerminalSize {
            rows: 39,
            cols: 106,
        }),
    )
    .await;
    frame(&send, Input::Stdin(b"test -t 0 && test -t 1 && test -t 2 && test -z \"${MIRROR_PRIVATE_CANARY+x}\" && stty size > size || exit 9; printf 'caf\\303\\251' > unicode; stty -opost; head -c 131072 /dev/zero; printf '\\377\\001'; exit 7\n".to_vec())).await;
    let mut bytes = Vec::new();
    let result = tokio::time::timeout(Duration::from_secs(10), async {
        loop {
            match events.message().await.unwrap().unwrap().event.unwrap() {
                Event::Stdout(chunk) => bytes.extend(chunk),
                Event::Completed(result) => break result,
                _ => panic!("unexpected terminal stream event"),
            }
        }
    })
    .await
    .expect("bounded guest exit");
    assert_eq!(result.outcome, Some(Outcome::ExitCode(7)));
    let mut tail = vec![0; 131072];
    tail.extend([255, 1]);
    assert!(bytes.windows(tail.len()).any(|window| window == tail));
    assert_eq!(
        std::fs::read_to_string(workspace.path().join("size")).unwrap(),
        "39 106\n"
    );
    assert_eq!(
        std::fs::read_to_string(workspace.path().join("unicode")).unwrap(),
        "café"
    );
}

async fn completion(events: &mut tonic::Streaming<mirror_sandbox::RunCommandResponse>) -> Outcome {
    tokio::time::timeout(Duration::from_secs(10), async {
        loop {
            if let Some(Event::Completed(result)) = events.message().await.unwrap().unwrap().event {
                break result.outcome.unwrap();
            }
        }
    })
    .await
    .expect("bounded terminal cleanup")
}

async fn jobs(
    workspace: &std::path::Path,
    send: &mpsc::Sender<RunCommandRequest>,
    events: &mut tonic::Streaming<mirror_sandbox::RunCommandResponse>,
) -> [nix::unistd::Pid; 2] {
    // A bounded, HUP-immune job in a different job-control group with no PTY descriptors.
    frame(send, Input::Stdin(b"trap '' HUP; sleep 60 </dev/null >job.log 2>&1 & echo $$ $! > pids; printf '%s%s\\n' jobs -ready\n".to_vec())).await;
    ready(events, b"jobs-ready").await;
    let ids = std::fs::read_to_string(workspace.join("pids")).unwrap();
    let pids: Vec<_> = ids
        .split_whitespace()
        .map(|pid| nix::unistd::Pid::from_raw(pid.parse().unwrap()))
        .collect();
    let [shell, job] = pids.try_into().unwrap();
    assert_ne!(
        nix::unistd::getpgid(Some(shell)).unwrap(),
        nix::unistd::getpgid(Some(job)).unwrap()
    );
    [shell, job]
}

async fn ready(events: &mut tonic::Streaming<mirror_sandbox::RunCommandResponse>, marker: &[u8]) {
    let mut output = Vec::new();
    tokio::time::timeout(Duration::from_secs(10), async {
        while !output.windows(marker.len()).any(|w| w == marker) {
            let Some(Event::Stdout(bytes)) = events.message().await.unwrap().unwrap().event else {
                panic!("shell closed before readiness marker")
            };
            output.extend(bytes);
        }
    })
    .await
    .expect("readiness marker");
}

fn assert_reaped(pids: [nix::unistd::Pid; 2]) {
    for pid in pids {
        assert_matches!(
            nix::sys::signal::kill(pid, None),
            Err(nix::errno::Errno::ESRCH)
        );
    }
}

#[tokio::test]
async fn closing_one_terminal_reaps_its_jobs_and_leaves_the_other_running() {
    let first = tempfile::tempdir().unwrap();
    let (_guest, mut client) = guest(first.path()).await;
    let (send, mut events) = terminal(&mut client, "first").await;
    let first_pids = jobs(first.path(), &send, &mut events).await;
    let (other_input, mut other_events) = terminal(&mut client, "second").await;
    let other_pids = jobs(first.path(), &other_input, &mut other_events).await;

    frame(
        &send,
        Input::Stdin(
            b"sh -c 'echo $$ > fg-pid; printf \"%s%s\\n\" fg -ready; exec sleep 60'\n".to_vec(),
        ),
    )
    .await;
    ready(&mut events, b"fg-ready").await;
    let foreground = std::fs::read_to_string(first.path().join("fg-pid")).unwrap();
    drop(send);
    assert_eq!(completion(&mut events).await, Outcome::Cancelled(true));
    assert_reaped(first_pids);
    assert_matches!(
        nix::sys::signal::kill(
            nix::unistd::Pid::from_raw(foreground.trim().parse().unwrap()),
            None
        ),
        Err(nix::errno::Errno::ESRCH)
    );
    // Normal shell exit has the same teardown guarantee, without losing the exit code.
    frame(
        &other_input,
        Input::Stdin(b"kill -0 \"$!\" && exit 7; exit 42\n".to_vec()),
    )
    .await;
    assert_eq!(completion(&mut other_events).await, Outcome::ExitCode(7));
    assert_reaped(other_pids);
}
