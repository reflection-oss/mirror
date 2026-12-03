use crate::Store;
use assert_matches::assert_matches;
use futures_util::future::BoxFuture;
use mirror_protocol::AgentMessage;
use mirror_protocol::ChatRecord;
use mirror_protocol::ToolMessage;
use mirror_protocol::UserMessage;
use pretty_assertions::assert_eq;

use super::*;
use crate::react::InMemoryStore;
use crate::task_manager::TaskManager;
use crate::AgentApprovalMode;
use crate::ExecutionContext;

fn execution_context() -> ExecutionContext {
    let (_manager, tasks, _task_events, _task_runner) = TaskManager::new();
    ExecutionContext::new(
        AgentApprovalMode::Bypass,
        None,
        tasks,
        None,
        None,
        Vec::new(),
    )
}

/// Follows input and tool replies with a note saying what it saw.
struct Recorder;

impl ContextHooks for Recorder {
    fn on_input<'a>(
        &'a self,
        history: &'a [AgentMessage],
        input: &'a [AgentMessage],
    ) -> BoxFuture<'a, Vec<AgentMessage>> {
        Box::pin(async move {
            vec![note(&format!(
                "after {} input with {} in history",
                input.len(),
                history.len()
            ))]
        })
    }

    fn on_tool_replies<'a>(
        &'a self,
        _history: &'a [AgentMessage],
        replies: &'a [AgentMessage],
    ) -> BoxFuture<'a, Vec<AgentMessage>> {
        Box::pin(async move { vec![note(&format!("after {} replies", replies.len()))] })
    }
}

fn user(content: &str) -> AgentMessage {
    AgentMessage {
        payload: Some(agent_message::Payload::Chat(ChatRecord {
            message: Some(chat_record::Message::User(UserMessage {
                parts: Vec::new(),
                documents: Vec::new(),
                checkpoint: None,
                images: Vec::new(),
                content: content.to_string(),
            })),
            ..ChatRecord::default()
        })),
        ..AgentMessage::default()
    }
}

/// Injected context: a user-role record with a `display`, not the user's own words.
fn note(content: &str) -> AgentMessage {
    AgentMessage {
        payload: Some(agent_message::Payload::Chat(ChatRecord {
            message: Some(chat_record::Message::User(UserMessage {
                parts: Vec::new(),
                documents: Vec::new(),
                checkpoint: None,
                images: Vec::new(),
                content: content.to_string(),
            })),
            display: Some("note".to_string()),
            ..ChatRecord::default()
        })),
        ..AgentMessage::default()
    }
}

fn user_contents(entries: &[AgentMessage]) -> Vec<&str> {
    entries
        .iter()
        .filter_map(|entry| match entry.chat_message() {
            Some(chat_record::Message::User(user)) => Some(user.content.as_str()),
            _ => None,
        })
        .collect()
}

#[tokio::test]
async fn hooks_follow_committed_input_and_tool_replies_in_the_same_push() {
    let (context, mut events) = ReactContext::new(
        "session",
        Vec::new(),
        Box::new(InMemoryStore::default()),
        execution_context(),
    );
    let mut context = context.with_hooks(vec![Box::new(Recorder)]);

    context
        .push(AgentEvent::Entries(vec![user("hello"), note("injected")]))
        .await
        .expect("append input");

    assert_eq!(
        user_contents(context.entries()),
        ["hello", "injected", "after 1 input with 2 in history"]
    );
    assert_matches!(events.recv().await, Some(AgentEvent::Entries(committed)) if committed.len() == 2);
    assert_matches!(
        events.recv().await,
        Some(AgentEvent::Entries(followed)) if followed.len() == 1 && followed[0].sequence == Some(3)
    );

    context
        .push(AgentEvent::Entries(vec![AgentMessage {
            payload: Some(agent_message::Payload::Chat(ChatRecord {
                message: Some(chat_record::Message::Tool(ToolMessage::default())),
                ..ChatRecord::default()
            })),
            ..AgentMessage::default()
        }]))
        .await
        .expect("append tool reply");
    context
        .push(AgentEvent::StreamFinal {
            entry: Box::default(),
            tokens_per_second: None,
        })
        .await
        .expect("append assistant reply");

    assert_eq!(
        user_contents(context.entries()).last(),
        Some(&"after 1 replies")
    );
    assert_eq!(context.entries().len(), 6);
}

#[tokio::test]
async fn goal_followup_cannot_steer_a_replacement_goal() {
    use crate::goal::{snapshot, Goal, Goals, Status};

    let (manager, tasks, _events, _runner) = TaskManager::new();
    tokio::spawn(manager.run());
    let execution = ExecutionContext::new(AgentApprovalMode::Auto, None, tasks, None, None, vec![]);
    let (context, _) = ReactContext::new(
        "session",
        vec![],
        Box::new(InMemoryStore::default()),
        execution.clone(),
    );
    let hooks = Goals::new("session");
    let mut context = context.with_hooks(vec![Box::new(hooks)]);
    let goal = Goal {
        session_id: "session".into(),
        objective: "First".into(),
        status: Status::Active,
        reason: String::new(),
        turns: 1,
    };
    context
        .push(AgentEvent::Entries(vec![snapshot(Some(&goal))]))
        .await
        .expect("first goal");
    context.on_turn_end(&[]).await.expect("commit end hook");
    let mut pending = context.take_raised();
    assert_matches!(pending.as_slice(), [prompt] if prompt.turn_id.is_none() && !prompt.to_llm_messages().is_empty());
    let replacement = Goal {
        objective: "Second".into(),
        ..goal
    };
    context
        .push(AgentEvent::Entries(vec![snapshot(Some(&replacement))]))
        .await
        .expect("replace goal");
    crate::goal::discard_superseded(&mut pending, &context);
    assert!(pending.is_empty());
}

#[tokio::test]
async fn goal_continuation_commits_its_count_with_its_prompt() {
    use crate::goal::{self, Goal, Goals, Status};

    let (manager, tasks, _events, _runner) = TaskManager::new();
    tokio::spawn(manager.run());
    let execution = ExecutionContext::new(AgentApprovalMode::Auto, None, tasks, None, None, vec![]);
    let hooks = Goals::new("session");
    let turn = TurnEnd {
        execution: &execution,
        tools: &[],
    };
    let mut entry = goal::snapshot(Some(&Goal {
        session_id: "session".into(),
        objective: "Check fixture".into(),
        status: Status::Active,
        reason: String::new(),
        turns: 1,
    }));
    entry.id = "active-snapshot".into();
    let mut history = vec![entry];
    let continuation = hooks.on_turn_end(&history, turn).await;
    assert_matches!(continuation.as_slice(), [state, prompt] if state.to_llm_messages().is_empty() && !prompt.to_llm_messages().is_empty());
    history.extend(continuation);
    assert_eq!(
        goal::restore(&history, "session")
            .expect("persisted goal")
            .turns,
        2
    );
}

#[tokio::test]
async fn remote_goal_report_hydrates_from_the_session_trace() {
    use crate::goal::{self, Goal, Goals, Report, Status, Verdict};
    use crate::tools::{RemoteToolExecutor, Tool, ToolExecutor};

    let mut execution = execution_context();
    execution.set_session_id_if_unset("session");
    let goals = Goals::new("session");
    let trace = [goal::snapshot(Some(&Goal {
        session_id: "session".into(),
        objective: "Check fixture".into(),
        status: Status::Active,
        reason: String::new(),
        turns: 1,
    }))];
    goals.hydrate(&trace);
    let report = Report {
        status: Verdict::Complete,
        reason: "Fixture passed".into(),
    };
    let mut other = execution_context().with_tool_call_id("report".into());
    other.set_session_id_if_unset("other");
    assert!(goals.run(report.clone(), &other).await.is_err());
    let remote = RemoteToolExecutor::new(
        vec![Arc::new(goals.clone())],
        "http://127.0.0.1:0".parse().expect("URL"),
    )
    .expect("remote executor");
    let call = mirror_protocol::ToolCall {
        id: "report".into(),
        r#type: "function".into(),
        function: Some(mirror_protocol::FunctionCall {
            name: goal::TOOL.into(),
            arguments: serde_json::to_string(&report).expect("arguments"),
        }),
        ..Default::default()
    };
    let results = remote
        .execute(uuid::Uuid::new_v4(), &[call], &[true], &execution)
        .await
        .expect("execute");
    assert_matches!(results.as_slice(), [result] if result.success && result.content == "Goal Complete: Fixture passed");
    assert!(goals
        .run(report, &execution.with_tool_call_id("duplicate".into()))
        .await
        .is_err());
}

#[tokio::test]
async fn in_memory_fork_preserves_the_window_and_commits_only_to_the_child() {
    let mut store = InMemoryStore::default();
    let mut history = vec![AgentMessage::default()];
    store
        .append("parent", 0, &mut history)
        .await
        .expect("old history");
    let mut entries = vec![
        AgentMessage {
            payload: Some(mirror_protocol::agent_message::Payload::ContextWindow(
                mirror_protocol::ContextWindowRecord {
                    system_prompt: "frozen".to_string(),
                    ..Default::default()
                },
            )),
            ..Default::default()
        },
        AgentMessage::default(),
    ];
    store
        .append("parent", 1, &mut entries)
        .await
        .expect("active window");
    history.extend_from_slice(&entries);
    let (mut parent, mut events) = ReactContext::new(
        "parent",
        entries.clone(),
        Box::new(store),
        execution_context(),
    );
    let mut child = parent
        .in_memory_fork(execution_context())
        .await
        .expect("fork after final entry");
    assert_eq!(child.entries(), entries);
    child
        .push(AgentEvent::Entries(vec![AgentMessage::default()]))
        .await
        .expect("child append");
    assert_eq!(
        child.entries().last().expect("child entry").sequence,
        Some(4)
    );
    assert_eq!(
        parent.history(0, 100).await.expect("parent history").0,
        history
    );
    assert!(events.try_recv().is_err());
    parent
        .push(AgentEvent::Entries(vec![AgentMessage::default()]))
        .await
        .expect("parent append");
    assert_ne!(
        child.entries().last().expect("child").id,
        parent.entries().last().expect("parent").id
    );
    assert_eq!(
        child.history(0, 100).await.expect("child history").0.len(),
        3
    );
}

#[tokio::test]
async fn publishes_committed_entries_and_keeps_ephemeral_events_out_of_history() {
    let mut store = InMemoryStore::default();
    let mut initial = vec![AgentMessage::default()];
    store
        .append("session", 0, &mut initial)
        .await
        .expect("seed history");
    let (mut context, mut events) =
        ReactContext::new("session", initial, Box::new(store), execution_context());

    context
        .push(AgentEvent::Entries(vec![AgentMessage::default()]))
        .await
        .expect("append entry");
    let Some(AgentEvent::Entries(committed)) = events.recv().await else {
        panic!("expected committed entries");
    };
    assert_eq!(committed, context.entries()[1..]);
    assert_eq!(committed[0].sequence, Some(2));
    assert!(!committed[0].id.is_empty());
    let turn_id = committed[0].turn_id.clone().expect("turn ID");
    assert!(uuid::Uuid::parse_str(&turn_id).is_ok());

    context
        .push(AgentEvent::CompactionStarted)
        .await
        .expect("publish ephemeral event");
    assert_matches!(events.recv().await, Some(AgentEvent::CompactionStarted));
    context
        .push(AgentEvent::StreamFinal {
            entry: Box::default(),
            tokens_per_second: Some(42.0),
        })
        .await
        .expect("append stream final");
    let Some(AgentEvent::StreamFinal {
        entry: committed,
        tokens_per_second,
    }) = events.recv().await
    else {
        panic!("expected committed stream final");
    };
    assert_eq!(context.entries().len(), 3);
    assert_eq!(*committed, context.entries()[2]);
    assert_eq!(committed.sequence, Some(3));
    assert_eq!(committed.turn_id, Some(turn_id));
    assert_eq!(tokens_per_second, Some(42.0));
}

#[tokio::test]
async fn input_retries_before_the_window_fail_at_persistence() {
    let mut store = InMemoryStore::default();
    let mut history = vec![AgentMessage {
        id: "old".to_string(),
        ..Default::default()
    }];
    store
        .append("session", 0, &mut history)
        .await
        .expect("old input");
    let mut window = vec![AgentMessage {
        payload: Some(mirror_protocol::agent_message::Payload::ContextWindow(
            mirror_protocol::ContextWindowRecord {
                system_prompt: "system".to_string(),
                ..Default::default()
            },
        )),
        ..Default::default()
    }];
    store
        .append("session", 1, &mut window)
        .await
        .expect("checkpoint");
    let (mut context, _) =
        ReactContext::new("session", window, Box::new(store), execution_context());
    let pending = vec![history[0].clone(), AgentMessage::default()];
    assert_matches!(
        context.push(AgentEvent::Entries(pending)).await,
        Err(ReactContextError::Store(
            StoreError::MessageIdConflict { .. }
        ))
    );
    assert_eq!(context.entries().len(), 1);
    assert_eq!(
        context
            .history(0, 100)
            .await
            .expect("unchanged history")
            .0
            .len(),
        2
    );
}

#[tokio::test]
async fn push_persists_and_publishes_input_when_checkpoint_capture_fails() {
    let directory = tempfile::tempdir().expect("database directory");
    let workspace = tempfile::tempdir().expect("workspace");
    assert!(std::process::Command::new("git")
        .args(["init", "--quiet"])
        .current_dir(workspace.path())
        .status()
        .expect("Git init")
        .success());
    let nested = workspace.path().join("nested");
    std::fs::create_dir(&nested).expect("nested repository");
    assert!(std::process::Command::new("git")
        .args(["init", "--quiet"])
        .current_dir(&nested)
        .status()
        .expect("nested Git init")
        .success());
    let mut store = crate::local::SQLiteStore::open(
        &directory.path().join("state.db"),
        "session",
        workspace.path(),
        true,
        false,
    )
    .expect("open store");
    store.checkpoints_enabled = true;
    let (mut context, mut events) =
        ReactContext::new("session", Vec::new(), Box::new(store), execution_context());

    context
        .push(AgentEvent::Entries(vec![user("first")]))
        .await
        .expect("capture failure must not reject input");
    assert_matches!(context.entries()[0].chat_message(), Some(chat_record::Message::User(user)) if user.checkpoint.is_none());
    assert_matches!(events.try_recv(), Ok(AgentEvent::Entries(entries)) if entries == context.entries());

    std::fs::remove_dir_all(nested).expect("remove unborn nested repository");
    context
        .push(AgentEvent::Entries(vec![user("second")]))
        .await
        .expect("later input must still succeed");
    assert_matches!(context.entries()[1].chat_message(), Some(chat_record::Message::User(user)) if user.checkpoint.is_some());
    assert_matches!(events.try_recv(), Ok(AgentEvent::Entries(entries)) if entries == context.entries()[1..]);
    assert_eq!(user_contents(context.entries()), ["first", "second"]);
    assert_eq!(
        context.history(0, 100).await.expect("persisted history").0,
        context.entries()
    );
}

#[tokio::test]
async fn stale_push_does_not_mutate_or_publish_history() {
    let mut store = InMemoryStore::default();
    let mut initial = vec![AgentMessage::default()];
    store
        .append("session", 0, &mut initial)
        .await
        .expect("seed history");
    store
        .append("session", 1, &mut [AgentMessage::default()])
        .await
        .expect("advance beyond the context's snapshot");
    let (mut context, mut events) = ReactContext::new(
        "session",
        initial.clone(),
        Box::new(store),
        execution_context(),
    );

    assert_matches!(
        context
            .push(AgentEvent::Entries(vec![AgentMessage::default()]))
            .await,
        Err(ReactContextError::Store(StoreError::Stale))
    );
    assert_eq!(context.entries(), initial);
    assert!(events.try_recv().is_err());
    assert_matches!(
        context.push(AgentEvent::Entries(vec![user("retry")])).await,
        Err(ReactContextError::Store(StoreError::Persistence(message)))
            if message.contains("reopen the session")
    );
}

#[tokio::test]
async fn stripping_before_the_active_window_drops_older_entries_and_keeps_the_head() {
    let mut store = InMemoryStore::default();
    let mut history = vec![
        window("first"),
        AgentMessage {
            id: "old".to_string(),
            ..Default::default()
        },
        window("second"),
        AgentMessage {
            id: "recent".to_string(),
            ..Default::default()
        },
    ];
    store
        .append("session", 0, &mut history)
        .await
        .expect("seed history");
    let (mut context, _) = ReactContext::new(
        "session",
        history.clone(),
        Box::new(store),
        execution_context(),
    );

    context
        .strip_before_active_window()
        .expect("history has a window");

    assert_eq!(context.entries(), &history[2..]);
    assert_eq!(context.system_prompt().expect("system prompt"), "second");
    context
        .push(AgentEvent::Entries(vec![AgentMessage::default()]))
        .await
        .expect("append after retaining");
    assert_eq!(context.entries().len(), 3);
    assert_eq!(context.entries()[2].sequence, Some(5));
    assert_eq!(
        context
            .history(0, 100)
            .await
            .expect("stored history")
            .0
            .len(),
        5
    );
}

#[tokio::test]
async fn gives_back_the_inputs_it_took_unless_it_committed_them() {
    let (mut context, _) = ReactContext::new(
        "session",
        Vec::new(),
        Box::new(InMemoryStore::default()),
        execution_context(),
    );
    let (requests, _requested) = mpsc::unbounded_channel();
    let (granted, grants) = mpsc::unbounded_channel();
    context.set_inputs(requests, grants);
    let input = |id: &str| AgentMessage {
        id: id.to_string(),
        ..user(id)
    };

    granted.send(Ok(vec![input("committed")])).expect("grant");
    let mut committed = context.take_inputs(Admit::Steering).await.expect("take");
    committed.push(window("compacted"));
    context
        .push(AgentEvent::Entries(committed))
        .await
        .expect("commit");
    // Compaction drops the committed input from memory, not from the conversation.
    context.strip_before_active_window().expect("window");
    assert_eq!(context.take_uncommitted(), []);

    granted
        .send(Ok(vec![input("dropped before commit")]))
        .expect("grant");
    context.take_inputs(Admit::Steering).await.expect("take");
    granted
        .send(Ok(vec![input("dropped before receipt")]))
        .expect("grant");
    assert_eq!(
        context.take_uncommitted(),
        [
            input("dropped before commit"),
            input("dropped before receipt")
        ]
    );
}

fn window(system_prompt: &str) -> AgentMessage {
    AgentMessage {
        payload: Some(mirror_protocol::agent_message::Payload::ContextWindow(
            mirror_protocol::ContextWindowRecord {
                system_prompt: system_prompt.to_string(),
                ..Default::default()
            },
        )),
        ..Default::default()
    }
}

#[tokio::test]
async fn stripping_without_a_window_is_an_invalid_history() {
    let (mut context, _) = ReactContext::new(
        "session",
        vec![AgentMessage::default()],
        Box::new(InMemoryStore::default()),
        execution_context(),
    );

    assert_matches!(
        context.strip_before_active_window(),
        Err(ReactContextError::InvalidHistory(_))
    );
    assert_eq!(context.entries().len(), 1);
}

#[tokio::test]
async fn compaction_keeps_only_the_current_turns_input_links() {
    let (mut context, _events) = ReactContext::new(
        "session",
        Vec::new(),
        Box::new(InMemoryStore::default()),
        execution_context(),
    );
    let admitted = |id: &str, origin: &str| AgentMessage {
        turn_id: Some(id.to_string()),
        metadata: Some(mirror_protocol::MetadataRecord {
            input_trace_parents: vec![origin.to_string()],
            ..Default::default()
        }),
        ..user("input")
    };
    context
        .push(AgentEvent::Entries(vec![
            admitted("previous", "previous-input"),
            admitted("active", "first"),
            admitted("active", "second"),
        ]))
        .await
        .expect("append inputs");
    context
        .push(AgentEvent::Entries(vec![AgentMessage {
            payload: Some(agent_message::Payload::ContextWindow(
                mirror_protocol::ContextWindowRecord {
                    compaction: Some(Default::default()),
                    ..Default::default()
                },
            )),
            ..Default::default()
        }]))
        .await
        .expect("append compacted context");
    context
        .strip_before_active_window()
        .expect("keep checkpoint");
    assert_eq!(context.entries().len(), 1);
    assert_eq!(
        crate::turn_trace::active_turn_origins(context.entries()),
        ["first", "second"]
    );
}
