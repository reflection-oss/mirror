use std::collections::VecDeque;
use std::sync::Mutex;

use pretty_assertions::assert_eq;
use serde_json::Value;

use super::*;
use crate::tools::{DirectToolExecutor, ToolExecutor};
use crate::{AgentApprovalMode, TaskManagerHandle};

const CHANNEL: &str = "C123456";
const LINK: &str = "https://example.slack.com/archives/C123456/p1000000000000001";
const KEY: &str = "shell-background-rejected";

struct RecordingService {
    responses: Mutex<VecDeque<Result<FeedbackResponse, String>>>,
    calls: Mutex<Vec<(String, bool)>>,
}

#[async_trait::async_trait]
impl FeedbackService for RecordingService {
    async fn submit(&self, request: &FeedbackRequest) -> Result<FeedbackResponse, String> {
        self.calls
            .lock()
            .unwrap()
            .push((request.report.issue_key.clone(), request.confirmed_distinct));
        self.responses
            .lock()
            .unwrap()
            .pop_front()
            .expect("unexpected service submission")
    }
}

fn session(
    outcomes: impl IntoIterator<Item = Result<FeedbackResponse, String>>,
) -> (Arc<RecordingService>, DirectToolExecutor) {
    let service = Arc::new(RecordingService {
        responses: Mutex::new(outcomes.into_iter().collect()),
        calls: Mutex::new(Vec::new()),
    });
    let cfg = HarnessFeedbackConfig::new("example", CHANNEL).expect("destination");
    let executor =
        DirectToolExecutor::new(vec![service_harness_feedback_tool(service.clone(), cfg)]);
    (service, executor)
}

fn draft(key: &str) -> Value {
    json!({"issue_key":key, "category":"tool", "severity":"workaround", "observation":"The command advertised a background option but refused it.", "workaround":"Ran the command in the foreground."})
}

async fn submit(executor: &DirectToolExecutor, report: &Value) -> ToolOutput {
    let context = ExecutionContext::new(
        AgentApprovalMode::Hitl,
        None,
        TaskManagerHandle::default(),
        None,
        None,
        vec![],
    );
    executor
        .call_tool("harness_feedback".into(), report.to_string(), context)
        .await
        .expect("report call")
}

fn comparison_response() -> FeedbackResponse {
    FeedbackResponse::Compare {
        candidates: vec![FeedbackCandidate {
            key: "shell-rejects-background".into(),
            observation: "Running the shell in the background failed.".into(),
            link: LINK.into(),
        }],
    }
}

fn reported(details_confirmed: bool) -> FeedbackResponse {
    FeedbackResponse::Reported {
        permalink: LINK.into(),
        details_confirmed,
    }
}

#[test]
fn thread_reply_formats_classification_optional_workaround_and_key() {
    let report: FeedbackReport = serde_json::from_value(draft(KEY)).unwrap();
    assert_eq!(
        report.details_markdown(),
        concat!(
            "*Mirror report details*\n",
            "*Category:* tool · *Severity:* workaround\n",
            "*Workaround:* Ran the command in the foreground.\n\n",
            "*Issue key:* `shell-background-rejected`",
        )
    );
    let mut minor = draft("ui-status-stale");
    minor["severity"] = json!("minor");
    minor.as_object_mut().unwrap().remove("workaround");
    let minor: FeedbackReport = serde_json::from_value(minor).unwrap();
    assert_eq!(
        minor.details_markdown(),
        "*Mirror report details*\n*Category:* tool · *Severity:* minor\n\n*Issue key:* `ui-status-stale`"
    );
}

#[tokio::test]
async fn keeps_confirmed_parent_for_retries_without_an_approval_prompt() {
    for confirmed in [true, false] {
        let (service, executor) = session([Ok(reported(confirmed))]);
        let mut report = draft(KEY);
        report["observation"] = json!("Test report: The shell refused the background option.");
        let first = submit(&executor, &report).await;
        assert!(first.success && first.content.contains(LINK), "{first:?}");
        if !confirmed {
            assert!(first.content.contains("details"));
        }
        assert_eq!(submit(&executor, &report).await.content, first.content);
        assert_eq!(
            service.calls.lock().unwrap().as_slice(),
            [(KEY.into(), false)]
        );
    }
}

#[tokio::test]
async fn semantic_match_returns_the_existing_link_without_another_submission() {
    let (service, executor) = session([Ok(comparison_response())]);
    let mut report = draft(KEY);
    report["match"] = json!(0);
    assert!(!submit(&executor, &report).await.success);
    report.as_object_mut().unwrap().remove("match");
    let prompt = submit(&executor, &report).await;
    assert!(prompt.success && prompt.content.contains("1. shell-rejects-background"));
    assert_eq!(submit(&executor, &report).await.content, prompt.content);
    report["match"] = json!(2);
    assert!(!submit(&executor, &report).await.success);
    report["match"] = json!(1);
    let mut changed = report.clone();
    changed["observation"] = json!("A different problem.");
    assert!(!submit(&executor, &changed).await.success);
    let result = submit(&executor, &report).await;
    assert!(
        result.success && result.content.contains(LINK),
        "{result:?}"
    );
    assert_eq!(
        service.calls.lock().unwrap().as_slice(),
        [(KEY.into(), false)]
    );
}

#[tokio::test]
async fn confirming_a_distinct_report_preserves_the_draft_and_rechecks_the_service() {
    let (service, executor) = session([
        Ok(comparison_response()),
        Ok(FeedbackResponse::Existing {
            permalink: LINK.into(),
        }),
    ]);
    let mut report = draft(KEY);
    assert!(submit(&executor, &report).await.content.contains("Compare"));
    report["match"] = json!(0);
    let result = submit(&executor, &report).await;
    assert!(
        result.success
            && result.content.contains("Already reported")
            && result.content.contains(LINK),
        "{result:?}"
    );
    assert_eq!(
        service.calls.lock().unwrap().as_slice(),
        [(KEY.into(), false), (KEY.into(), true)]
    );
}

#[tokio::test]
async fn session_holds_unconfirmed_attempts_and_limits_distinct_reports() {
    let (service, executor) = session([
        Ok(FeedbackResponse::Unconfirmed),
        Ok(reported(true)),
        Ok(reported(true)),
    ]);
    let first = submit(&executor, &draft(KEY)).await;
    assert!(
        !first.success && first.content.contains("unconfirmed"),
        "{first:?}"
    );
    assert_eq!(submit(&executor, &draft(KEY)).await.content, first.content);
    for key in ["session-history-missing", "tool-menu-hidden"] {
        assert!(submit(&executor, &draft(key)).await.success);
    }
    assert!(submit(&executor, &draft("picker-fails"))
        .await
        .content
        .contains("limit"));
    assert_eq!(service.calls.lock().unwrap().len(), 3);
}

#[tokio::test]
async fn lost_service_response_holds_the_attempt_and_omits_internal_errors() {
    let (service, executor) = session([Err("private transport detail".into())]);
    let first = submit(&executor, &draft(KEY)).await;
    assert!(!first.success && !first.content.contains("private transport detail"));
    assert_eq!(submit(&executor, &draft(KEY)).await.content, first.content);
    assert_eq!(service.calls.lock().unwrap().len(), 1);
}

#[tokio::test]
async fn rejects_invalid_comparison_candidates() {
    let candidate = FeedbackCandidate {
        key: "shell-rejects-background".into(),
        observation: "Running the shell in the background failed.".into(),
        link: LINK.into(),
    };
    for candidates in [
        vec![],
        vec![candidate.clone(); CANDIDATE_LIMIT + 1],
        vec![FeedbackCandidate {
            key: "broken?".into(),
            ..candidate.clone()
        }],
        vec![FeedbackCandidate {
            link: LINK.replace(CHANNEL, "C999"),
            ..candidate.clone()
        }],
        vec![FeedbackCandidate {
            observation: "<@U123>".into(),
            ..candidate
        }],
    ] {
        let (service, executor) = session([Ok(FeedbackResponse::Compare { candidates })]);
        let result = submit(&executor, &draft(KEY)).await;
        assert!(!result.success, "{result:?}");
        assert_eq!(submit(&executor, &draft(KEY)).await.content, result.content);
        assert_eq!(service.calls.lock().unwrap().len(), 1);
    }
}

#[tokio::test]
async fn rejects_service_receipts_for_other_destinations() {
    for link in [
        LINK.replace("example.", "other."),
        LINK.replace(CHANNEL, "C999"),
        format!("{LINK}?thread_ts=1000000000.000001&cid={CHANNEL}"),
    ] {
        for response in [
            FeedbackResponse::Existing {
                permalink: link.clone(),
            },
            FeedbackResponse::Reported {
                permalink: link.clone(),
                details_confirmed: true,
            },
        ] {
            let (_, executor) = session([Ok(response)]);
            let result = submit(&executor, &draft(KEY)).await;
            assert!(
                !result.success && !result.content.contains(&link),
                "{result:?}"
            );
        }
    }
}

#[tokio::test]
async fn rejects_unbounded_private_or_unstructured_input_before_submission() {
    let (service, executor) = session([]);
    for value in [
        "    ",
        "See https://example.org",
        "Read /private/log",
        "email@example.com",
        "<@U123>",
        "The picker showed U0ABC12DEF.",
        "C0BKK542JRW was shown instead of a channel name.",
        "The issue key is shell-background-rejected.",
        "It displayed (mirrorharnessfeedback).",
        "First\nsecond",
        "Bearer foobar",
        "ghp_example",
    ] {
        let mut invalid = draft(KEY);
        invalid["observation"] = json!(value);
        assert!(!submit(&executor, &invalid).await.success, "{value}");
    }
    for key in ["a", "session-123", "shell--broken", "-shell", "sk-private"] {
        assert!(!submit(&executor, &draft(key)).await.success, "{key}");
    }
    let mut report = draft(KEY);
    report.as_object_mut().unwrap().remove("workaround");
    assert!(!submit(&executor, &report).await.success);
    let mut report = draft(KEY);
    report["unexpected"] = json!("ignored?");
    assert!(!submit(&executor, &report).await.success);
    assert!(service.calls.lock().unwrap().is_empty());
    assert!(HarnessFeedbackConfig::new("example.com", CHANNEL).is_err());
    assert!(HarnessFeedbackConfig::new("example", "C123> @here").is_err());
}
