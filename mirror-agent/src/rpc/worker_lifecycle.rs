//! Conditional retirement exposed only to the owning daemon.

use mirror_protocol::worker_lifecycle_service_server;
use mirror_protocol::{CloseIfIdleRequest, CloseIfIdleResponse};
use tonic::{Request, Response, Status};

use crate::ReactAgentServiceHandle;

/// The service actor serializes retirement with inputs, tools and approvals.
#[derive(Clone)]
pub struct WorkerLifecycle(pub ReactAgentServiceHandle);

#[tonic::async_trait]
impl worker_lifecycle_service_server::WorkerLifecycleService for WorkerLifecycle {
    async fn close_if_idle(
        &self,
        _: Request<CloseIfIdleRequest>,
    ) -> Result<Response<CloseIfIdleResponse>, Status> {
        let closed = self
            .0
            .close_if_idle()
            .await
            .map_err(|_| Status::unavailable("worker lifecycle unavailable"))?;
        Ok(Response::new(CloseIfIdleResponse { closed }))
    }
}
