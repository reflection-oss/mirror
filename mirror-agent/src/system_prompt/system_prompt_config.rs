//! System-prompt configuration.

use std::path::PathBuf;

use super::{EnvironmentInfo, Skill};

/// Inputs controlling system-prompt composition.
#[derive(Debug, Clone)]
pub struct SystemPromptConfig {
    /// Instructions added before opted-in project context and skills.
    pub custom_prompt: Option<String>,
    /// Shared safety policy, independent of agent identity and task instructions.
    pub prompt_injection_policy: Option<String>,
    pub resolved: Option<ResolvedInstructions>,
    /// Where project instructions and skills are discovered when `resolved`
    /// is unset.
    pub working_directory: Option<PathBuf>,
    /// Facts about the client-selected workspace, rendered as the
    /// `# Environment` section only when present.
    pub environment: Option<EnvironmentInfo>,
    pub include_project_instructions: bool,
    pub include_skills: bool,
    /// Client-provided skills; user and project skills take precedence by name.
    pub additional_skills: Vec<Skill>,
    pub global_instructions_dir: Option<PathBuf>,
    /// The user's `PINNED_MEMORIES.md`, present only when the session has
    /// memory. Its bullets are loaded into the prompt at every snapshot, hand
    /// edits included.
    pub pinned_memories: Option<PathBuf>,
    pub global_skills_dir: Option<PathBuf>,
}

impl Default for SystemPromptConfig {
    fn default() -> Self {
        Self {
            custom_prompt: None,
            prompt_injection_policy: None,
            resolved: None,
            working_directory: None,
            environment: None,
            include_project_instructions: true,
            include_skills: true,
            additional_skills: Vec::new(),
            global_instructions_dir: None,
            pinned_memories: None,
            global_skills_dir: None,
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct ResolvedInstructions {
    pub instructions: Vec<(String, String)>,
    pub skills: Vec<Skill>,
}

/// An upload is pending until the replacement window commits; skill consumers see only the active window.
#[derive(Clone, Debug)]
pub struct CompactionRefresh {
    pub active: tokio::sync::watch::Sender<ResolvedInstructions>,
    pub(crate) pending: tokio::sync::watch::Sender<Option<mirror_protocol::PersonalContext>>,
    pub(crate) base: std::sync::Arc<SystemPromptConfig>,
}

impl CompactionRefresh {
    pub fn new(
        base: SystemPromptConfig,
        active: tokio::sync::watch::Sender<ResolvedInstructions>,
    ) -> Self {
        Self {
            active,
            base: std::sync::Arc::new(base),
            pending: tokio::sync::watch::channel(None).0,
        }
    }

    pub fn stage(&self, snapshot: mirror_protocol::PersonalContext) -> std::io::Result<()> {
        super::validate_instruction_snapshot(&snapshot.personal_instructions)?;
        super::validate_personal_skills(&snapshot.skills)?;
        self.pending.send_replace(Some(snapshot));
        Ok(())
    }
}

impl ResolvedInstructions {
    pub fn replace_personal(&mut self, snapshot: &mirror_protocol::PersonalContext) {
        self.instructions
            .retain(|(source, _)| source != "Personal instructions");
        self.instructions.splice(
            0..0,
            super::render_instructions(&snapshot.personal_instructions)
                .into_iter()
                .map(|(_, text)| ("Personal instructions".into(), text)),
        );
        self.skills
            .retain(|s| !s.path.starts_with("~/.mirror/skills"));
        for s in &snapshot.skills {
            if !self.skills.iter().any(|existing| existing.name == s.name) {
                self.skills.push(Skill {
                    path: format!("~/.mirror/skills/{}/SKILL.md", s.name).into(),
                    name: s.name.clone(),
                    description: s.description.clone(),
                    body: s.body.replace("</skill", "<\\/skill"),
                    disable_model_invocation: s.disable_model_invocation,
                });
            }
        }
    }
}
