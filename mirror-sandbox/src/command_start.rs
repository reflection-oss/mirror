//! Admission data shared by the host and guest command paths.

use crate::{run_command_request::Input, RunCommandStart, TerminalStart};

#[derive(Debug)]
pub enum CommandStart {
    Pipe(RunCommandStart),
    Terminal(TerminalStart),
}

impl CommandStart {
    pub fn call_id(&self) -> &str {
        match self {
            Self::Pipe(s) => &s.call_id,
            Self::Terminal(s) => &s.call_id,
        }
    }

    pub fn timeout_millis(&self) -> u64 {
        match self {
            Self::Pipe(s) => s.timeout_millis,
            Self::Terminal(s) => s.timeout_millis,
        }
    }

    pub fn from_input(input: Option<Input>) -> Option<Self> {
        match input {
            Some(Input::Start(s)) => Some(Self::Pipe(s)),
            Some(Input::Terminal(s)) => Some(Self::Terminal(s)),
            _ => None,
        }
    }
}
