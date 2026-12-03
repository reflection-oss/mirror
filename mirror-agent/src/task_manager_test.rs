use std::future;
use std::task::Poll;

use assert_matches::assert_matches;
use pretty_assertions::assert_eq;
use tokio::sync::oneshot;
use tracing::instrument::WithSubscriber;

use super::*;
use crate::test_tracing::{register_a_second_dispatcher, Recorder};

fn start_handle() -> (TaskManagerHandle, mpsc::UnboundedReceiver<TaskEvent>) {
    let (manager, handle, events, task_runner) = TaskManager::new();
    tokio::spawn(manager.run());
    tokio::spawn(task_runner);
    (handle, events)
}

#[tokio::test]
async fn reports_lifecycle_updates_and_detached_completion() {
    let (handle, mut events) = start_handle();
    let (release, released) = oneshot::channel();
    let task_id = handle
        .spawn(
            "test",
            Some("starting".to_string()),
            TaskBehavior::Detach,
            |context| async move {
                context.update(Some("working".to_string()));
                context.agent_event(crate::AgentEvent::StreamContent(
                    mirror_protocol::StreamContent {
                        content: "partial answer".into(),
                    },
                ));
                released.await.expect("released");
                ToolOutput::success("done")
            },
        )
        .await
        .expect("spawn");

    assert_eq!(task_id, "1000");
    assert_matches!(
        events.recv().await,
        Some(TaskEvent::Updated(TaskInfo {
            status: TaskStatus::Running,
            display: Some(display),
            ..
        })) if display == "starting"
    );
    assert_matches!(
        events.recv().await,
        Some(TaskEvent::Updated(TaskInfo {
            status: TaskStatus::Running,
            display: Some(display),
            ..
        })) if display == "working"
    );
    assert_matches!(events.recv().await, Some(TaskEvent::Agent(info, event))
        if info.id == task_id && matches!(*event, crate::AgentEvent::StreamContent(ref content) if content.content == "partial answer"));

    release.send(()).expect("release");
    assert_eq!(
        handle.wait(&task_id).await.expect("wait"),
        ToolOutput::success("done")
    );
    assert_matches!(
        events.recv().await,
        Some(TaskEvent::Updated(TaskInfo {
            status: TaskStatus::Succeeded,
            ..
        }))
    );
    assert_matches!(
        events.recv().await,
        Some(TaskEvent::Finished(_, ToolOutput { success: true, .. }, _))
    );
    assert_eq!(handle.list().await.expect("list"), Vec::new());
}

#[tokio::test]
async fn detaches_foreground_work_without_cancelling_it() {
    let (handle, _events) = start_handle();
    let (release, released) = oneshot::channel();
    let task_id = handle
        .spawn("test", None, TaskBehavior::Wait, |_| async move {
            released.await.expect("released");
            ToolOutput::success("done")
        })
        .await
        .expect("spawn");
    let resolver_handle = handle.clone();
    let resolver_id = task_id.clone();
    let resolver = tokio::spawn(async move { resolver_handle.resolve(&resolver_id).await });
    tokio::task::yield_now().await;

    assert_eq!(handle.detach_foreground(None).await.expect("detach"), 1);
    assert_eq!(
        resolver.await.expect("resolver").expect("resolve"),
        TaskResolution::Detached
    );
    assert_eq!(handle.detach_foreground(None).await.expect("detach"), 0);

    release.send(()).expect("release");
    assert_eq!(
        handle.wait(&task_id).await.expect("wait"),
        ToolOutput::success("done")
    );
}

#[tokio::test]
async fn backgrounding_one_task_leaves_its_sibling_in_the_foreground() {
    let (handle, _events) = start_handle();
    let server = handle
        .spawn("server", None, TaskBehavior::Wait, |_| future::pending())
        .await
        .expect("start server");
    let (release, released) = oneshot::channel();
    let tests = handle
        .spawn("tests", None, TaskBehavior::Wait, |_| async move {
            released.await.expect("release tests");
            ToolOutput::success("passed")
        })
        .await
        .expect("start tests");
    assert_eq!(
        handle
            .detach_foreground(Some(server.clone()))
            .await
            .expect("background server"),
        1
    );
    assert_eq!(
        handle.resolve(&server).await.expect("server wait"),
        TaskResolution::Detached
    );
    release.send(()).expect("finish tests");
    assert_eq!(
        handle.resolve(&tests).await.expect("tests wait"),
        TaskResolution::Finished(ToolOutput::success("passed"))
    );
    assert_eq!(
        handle
            .detach_foreground(Some(tests))
            .await
            .expect("finished task"),
        0
    );
    handle.close().await.expect("stop server");
}

#[tokio::test]
async fn dropping_foreground_resolution_cancels_the_task() {
    let (handle, _events) = start_handle();
    let task_id = handle
        .spawn("test", None, TaskBehavior::Wait, |_| future::pending())
        .await
        .expect("spawn");
    let resolver_handle = handle.clone();
    let resolver_id = task_id.clone();
    let resolver = tokio::spawn(async move { resolver_handle.resolve(&resolver_id).await });
    tokio::task::yield_now().await;

    resolver.abort();
    assert_matches!(
        handle.wait(&task_id).await,
        Err(TaskError::Cancelled(id)) if id == task_id
    );
    assert_eq!(
        handle
            .get(&task_id)
            .await
            .expect("get")
            .expect("task")
            .status,
        TaskStatus::Cancelled
    );
}

#[tokio::test]
async fn dropping_detached_resolution_does_not_cancel_the_task() {
    let (handle, _events) = start_handle();
    let task_id = handle
        .spawn("test", None, TaskBehavior::Detach, |_| future::pending())
        .await
        .expect("spawn");
    let mut resolution = Box::pin(handle.resolve(&task_id));

    assert_matches!(futures_util::poll!(resolution.as_mut()), Poll::Pending);
    drop(resolution);
    tokio::task::yield_now().await;

    assert_eq!(handle.list().await.expect("list")[0].id, task_id);
    assert!(handle.cancel(&task_id).await.expect("cancel"));
}

#[tokio::test]
async fn paginates_logs_without_cancelling_a_dropped_waiter() {
    let (handle, _events) = start_handle();
    let (release, released) = oneshot::channel();
    let task_id = handle
        .spawn("test", None, TaskBehavior::Detach, |context| async move {
            context.log("progress", "first");
            context.log("progress", "second");
            context.log("result", "third");
            released.await.expect("released");
            ToolOutput::success("done")
        })
        .await
        .expect("spawn");
    tokio::task::yield_now().await;

    let (entries, total) = handle.logs(&task_id, 1, 1).await.expect("logs");
    assert_eq!(total, 3);
    assert_eq!(entries.len(), 1);
    assert_eq!(entries[0].content, "second");

    let waiter_handle = handle.clone();
    let waiter_id = task_id.clone();
    let waiter = tokio::spawn(async move { waiter_handle.wait(&waiter_id).await });
    tokio::task::yield_now().await;
    waiter.abort();
    assert_eq!(handle.list().await.expect("list").len(), 1);

    release.send(()).expect("release");
    assert_eq!(
        handle.wait(&task_id).await.expect("wait"),
        ToolOutput::success("done")
    );
}

#[tokio::test]
async fn cancelling_spawn_does_not_leave_a_running_task() {
    let (handle, mut events) = start_handle();
    let mut spawn =
        Box::pin(handle.spawn("test", None, TaskBehavior::Detach, |_| future::pending()));

    assert_matches!(futures_util::poll!(spawn.as_mut()), Poll::Pending);
    drop(spawn);
    tokio::task::yield_now().await;

    assert_eq!(handle.list().await.expect("list"), Vec::new());
    assert_matches!(events.try_recv(), Err(mpsc::error::TryRecvError::Empty));
}

#[tokio::test]
async fn panicking_task_finishes_as_a_failed_result() {
    let (handle, _events) = start_handle();
    let task_id = handle
        .spawn("test", None, TaskBehavior::Detach, |_| async {
            panic!("broken");
        })
        .await
        .expect("spawn");

    let result = handle.wait(&task_id).await.expect("wait");

    assert_eq!(result, ToolOutput::error("broken"));
    assert_eq!(
        handle
            .get(&task_id)
            .await
            .expect("get")
            .expect("task")
            .status,
        TaskStatus::Failed
    );
}

#[tokio::test]
async fn cancel_and_close_wait_for_task_cleanup() {
    let (handle, _events) = start_handle();
    let first = handle
        .spawn("first", None, TaskBehavior::Detach, |_| future::pending())
        .await
        .expect("spawn first");
    let second = handle
        .spawn("second", None, TaskBehavior::Detach, |_| future::pending())
        .await
        .expect("spawn second");

    assert!(handle.cancel(&first).await.expect("cancel"));
    assert!(!handle.cancel(&first).await.expect("cancel again"));
    assert_eq!(handle.list().await.expect("list")[0].id, second);

    handle.close().await.expect("close");
    assert_matches!(handle.list().await, Err(TaskError::Closed));
}

struct TracesDelivery {
    context: TaskContext,
    producer: Span,
}

impl Drop for TracesDelivery {
    fn drop(&mut self) {
        self.context.trace_delivery(&self.producer);
    }
}

#[tokio::test]
async fn a_cancelled_detached_task_still_traces_its_delivery() {
    register_a_second_dispatcher();
    let recorder = Recorder::default();
    let (output, delivery) = async {
        let (manager, handle, mut events, runner) = TaskManager::new();
        tokio::spawn(manager.run().with_subscriber(recorder.clone()));
        tokio::spawn(runner.with_subscriber(recorder.clone()));
        let (ready, guarded) = oneshot::channel();
        let task_id = handle
            .spawn("test", None, TaskBehavior::Detach, |context| async move {
                let _delivery = TracesDelivery {
                    context,
                    producer: tracing::info_span!("producer"),
                };
                let _ = ready.send(());
                future::pending::<()>().await;
                ToolOutput::success("unreachable")
            })
            .await
            .expect("spawn");

        guarded.await.expect("delivery guard in place");
        assert!(handle.cancel(&task_id).await.expect("cancel"));
        tokio::time::timeout(std::time::Duration::from_secs(10), async {
            loop {
                if let Some(TaskEvent::Finished(_, output, delivery)) = events.recv().await {
                    return (output, delivery);
                }
            }
        })
        .await
        .expect("finished event")
    }
    .with_subscriber(recorder.clone())
    .await;

    assert!(!output.success);
    assert!(!delivery.is_none());
    assert!(recorder.follows("task.delivery", "producer"));
}
