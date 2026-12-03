//! Capabilities of an explicitly authorized execution workspace.

use std::fmt::Debug;
use std::path::PathBuf;
use std::sync::Arc;

use mirror_protocol::daemon::AgentConfiguration;
use mirror_protocol::WorkerSandbox;
use tonic::transport::Channel;
use tonic::Status;

use crate::{AgentOptions, AgentProcess, AgentStartError};

use super::{Local, Process, Sandbox};

/// Workspace execution differs by location; session identity and admission do not.
#[tonic::async_trait]
pub trait Workspace: Debug + Send + Sync {
    /// Open the agent connection; only local workspaces own an agent subprocess.
    ///
    /// `managed_reference` is the daemon's reference to its managed llama.cpp server, for an
    /// agent that runs on the host.
    async fn start_agent(
        &self,
        session_id: &str,
        configuration: &AgentConfiguration,
        managed_reference: &str,
    ) -> Result<(Option<AgentProcess>, Channel), AgentStartError>;

    /// Start a piped process in the same execution environment as agent tools.
    async fn exec(&self, argv: &[String]) -> Result<Process, Status>;

    async fn preview(&self, port: u16, mut socket: tokio::net::UnixStream) -> Result<(), Status> {
        use tokio::io::{copy, AsyncWriteExt};
        let mut process = self
            .exec(&[
                mirror_sandbox::SANDBOXD_PATH.into(),
                "preview-connect".into(),
                port.to_string(),
            ])
            .await?;
        let mut input = process
            .stdin
            .take()
            .ok_or_else(|| Status::internal("missing preview input"))?;
        let mut output = process
            .stdout
            .take()
            .ok_or_else(|| Status::internal("missing preview output"))?;
        let (mut reader, mut writer) = socket.split();
        let upload = async {
            copy(&mut reader, &mut input).await?;
            input.shutdown().await
        };
        let download = async {
            copy(&mut output, &mut writer).await?;
            writer.shutdown().await
        };
        tokio::pin!(download);
        tokio::select! {
            result = &mut download => result,
            result = upload => match result { Ok(()) => download.await, Err(error) => Err(error) },
        }
        .map_err(|_| Status::unavailable("preview connection ended"))
    }

    async fn terminal(
        &self,
        _size: mirror_protocol::daemon::TerminalSize,
        _input: super::TerminalInput,
        _output: &super::TerminalOutput,
        _lease: &mut crate::ExecutionLease,
    ) -> Result<(), Status> {
        Err(Status::unimplemented(
            "this workspace does not support terminals",
        ))
    }

    /// Stop execution without deleting the workspace or its history.
    async fn stop(&self) -> Result<(), Status>;
}

/// Runtime configuration comes from a live client, never from saved metadata.
pub fn from_configuration(
    options: &AgentOptions,
    directory: PathBuf,
    sandbox: Option<WorkerSandbox>,
) -> Arc<dyn Workspace> {
    let local = Local::new(options.clone(), directory);
    match sandbox {
        Some(configuration) => Arc::new(Sandbox::new(local, configuration)),
        None => Arc::new(local),
    }
}
