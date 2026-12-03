//! Skills the user names with `$skill`, or `/skill` as a message's first word, injected
//! as context.

use futures_util::future::BoxFuture;
use mirror_protocol::agent_message;
use mirror_protocol::chat_record;
use mirror_protocol::AgentMessage;
use mirror_protocol::ChatRecord;
use mirror_protocol::UserMessage;

use crate::react::ContextHooks;
use crate::system_prompt::mentioned_skills;
use crate::system_prompt::Skill;

/// Follows each user message with the full body of every skill it mentions.
pub struct MentionedSkills {
    skills: Vec<Skill>,
    pub(crate) active:
        Option<tokio::sync::watch::Receiver<crate::system_prompt::ResolvedInstructions>>,
}

impl MentionedSkills {
    pub fn new(skills: Vec<Skill>) -> Self {
        Self {
            skills,
            active: None,
        }
    }
}

impl ContextHooks for MentionedSkills {
    fn on_input<'a>(
        &'a self,
        _history: &'a [AgentMessage],
        input: &'a [AgentMessage],
    ) -> BoxFuture<'a, Vec<AgentMessage>> {
        let active = self.active.as_ref().map(|r| r.borrow());
        let skills = active
            .as_ref()
            .map_or(self.skills.as_slice(), |r| r.skills.as_slice());
        let mentioned = input
            .iter()
            .filter_map(|entry| match entry.chat_message() {
                Some(chat_record::Message::User(user)) => Some(user.content.as_str()),
                _ => None,
            })
            .flat_map(|content| {
                let (first, arguments) = content
                    .trim()
                    .split_once(char::is_whitespace)
                    .unwrap_or((content.trim(), ""));
                mentioned_skills(content, skills)
                    .into_iter()
                    .map(move |skill| {
                        let mut skill = skill.clone();
                        let invoked = first.strip_prefix('$').or_else(|| first.strip_prefix('/'));
                        if skill.name.contains(':') && invoked == Some(&skill.name) {
                            skill.body = skill.body.replace("$ARGUMENTS", arguments.trim());
                        }
                        skill
                    })
            })
            .collect::<Vec<_>>();
        Box::pin(async move { skill_context(mentioned.iter()) })
    }
}

/// Persisted user context invoking each distinct skill, in mention order.
pub fn skill_context<'a>(skills: impl IntoIterator<Item = &'a Skill>) -> Vec<AgentMessage> {
    let mut seen = std::collections::HashSet::new();
    skills
        .into_iter()
        .filter(|skill| seen.insert(skill.name.as_str()))
        .map(|skill| AgentMessage {
            payload: Some(agent_message::Payload::Chat(ChatRecord {
                message: Some(chat_record::Message::User(UserMessage {
                    parts: Vec::new(),
                    documents: Vec::new(),
                    checkpoint: None,
                    images: Vec::new(),
                    content: skill.invocation_content(),
                })),
                success: true,
                display: Some(format!("${}", skill.name)),
                ..ChatRecord::default()
            })),
            ..AgentMessage::default()
        })
        .collect()
}
