use std::path::{Path, PathBuf};

use super::shell_syntax;

const READ_ONLY_PROGRAMS: &[&str] = &[
    "basename", "cat", "cmp", "comm", "cut", "diff", "dirname", "du", "echo", "egrep", "false",
    "fgrep", "grep", "head", "ls", "nl", "printf", "pwd", "readlink", "realpath", "rev", "stat",
    "tac", "tail", "test", "tr", "true", "wc", "which",
];
const FIND_ACTIONS: &[&str] = &[
    "-L", "-delete", "-exec", "-execdir", "-fls", "-follow", "-fprint", "-fprint0", "-fprintf",
    "-ok", "-okdir",
];
const RG_RUNNING_OPTIONS: &[&str] = &["--follow", "--hostname-bin", "--pre"];
const GREP_FOLLOWING_OPTIONS: &[&str] = &["dereference-recursive"];
const DIFF_FOLLOWING_OPTIONS: &[&str] = &["recursive"];
const MAX_RESOLVED_PATHS: usize = 4_096;
const SORT_WRITING_OPTIONS: &[&str] = &["compress-program", "output"];
const GIT_READ_SUBCOMMANDS: &[&str] = &[
    "blame",
    "diff",
    "grep",
    "log",
    "ls-files",
    "rev-parse",
    "show",
    "status",
];
const GIT_RUNNING_OR_WRITING_OPTIONS: &[&str] =
    &["ext-diff", "open-files-in-pager", "output", "textconv"];

pub(super) fn is_read_only(script: &str, roots: &[PathBuf], workspace: Option<&Path>) -> bool {
    shell_syntax::simple_commands(script).is_some_and(|commands| {
        !commands.is_empty()
            && commands.iter().all(|words| read_only(words, roots))
            && workspace.is_none_or(|workspace| resolves_in_roots(&commands, roots, workspace))
    })
}

fn resolves_in_roots(commands: &[Vec<String>], roots: &[PathBuf], workspace: &Path) -> bool {
    let mut directory = workspace.to_path_buf();
    let mut budget = MAX_RESOLVED_PATHS;
    for words in commands {
        if let [program, target] = words.as_slice() {
            if program == "cd" {
                match std::fs::canonicalize(directory.join(target)) {
                    Ok(resolved) if in_roots(&resolved, roots) => {
                        directory = resolved;
                        continue;
                    }
                    _ => return false,
                }
            }
        }
        let stay = words
            .iter()
            .skip(1)
            .filter(|word| *word != "/dev/null")
            .flat_map(|word| word.split('='))
            .map(attached_value)
            .all(|path| {
                let base = if path.starts_with('/') {
                    PathBuf::from("/")
                } else {
                    directory.clone()
                };
                let segments: Vec<&str> = path
                    .split('/')
                    .filter(|segment| !segment.is_empty())
                    .collect();
                segments.is_empty() || resolves(base, &segments, roots, &mut budget)
            });
        if !stay {
            return false;
        }
    }
    true
}

fn resolves(base: PathBuf, segments: &[&str], roots: &[PathBuf], budget: &mut usize) -> bool {
    let Some((segment, rest)) = segments.split_first() else {
        return in_roots(&base, roots);
    };
    if *budget == 0 {
        return false;
    }
    *budget -= 1;
    let pattern = segment
        .contains(['*', '?', '['])
        .then(|| globset::Glob::new(segment).ok())
        .flatten()
        .map(|glob| glob.compile_matcher());
    let candidates = match pattern {
        Some(pattern) => match std::fs::read_dir(&base) {
            Ok(entries) => entries
                .filter_map(Result::ok)
                .filter(|entry| pattern.is_match(entry.file_name()))
                .map(|entry| entry.path())
                .collect(),
            Err(_) => Vec::new(),
        },
        None => vec![base.join(segment)],
    };
    candidates
        .into_iter()
        .all(|candidate| match std::fs::canonicalize(candidate) {
            Ok(resolved) => resolves(resolved, rest, roots, budget),
            Err(_) => true,
        })
}

fn in_roots(path: &Path, roots: &[PathBuf]) -> bool {
    roots.iter().any(|root| path.starts_with(root))
}

fn read_only(words: &[String], roots: &[PathBuf]) -> bool {
    let Some((program, arguments)) = words.split_first() else {
        return false;
    };
    if !words.iter().all(|word| stays_in_roots(word, roots)) {
        return false;
    }
    match program.as_str() {
        "cd" => matches!(arguments, [directory] if directory != "-"),
        "find" => !arguments
            .iter()
            .any(|argument| FIND_ACTIONS.contains(&argument.as_str())),
        "rg" => !arguments.iter().any(|argument| {
            short_flags_contain(argument, 'L')
                || RG_RUNNING_OPTIONS
                    .iter()
                    .any(|option| argument.starts_with(option))
        }),
        "grep" | "egrep" | "fgrep" => !arguments.iter().any(|argument| {
            abbreviates_any(argument, GREP_FOLLOWING_OPTIONS) || short_flags_contain(argument, 'R')
        }),
        "diff" => !arguments.iter().any(|argument| {
            abbreviates_any(argument, DIFF_FOLLOWING_OPTIONS) || short_flags_contain(argument, 'r')
        }),
        "sort" => !arguments.iter().any(|argument| {
            abbreviates_any(argument, SORT_WRITING_OPTIONS) || short_flags_contain(argument, 'o')
        }),
        "uniq" => {
            arguments
                .iter()
                .filter(|argument| !argument.starts_with('-'))
                .count()
                <= 1
        }
        "sed" => matches!(
            arguments,
            [flag, script, files @ ..]
                if flag == "-n"
                    && is_line_range(script)
                    && !files.iter().any(|file| file.starts_with('-'))
        ),
        "git" => read_only_git(arguments),
        program => READ_ONLY_PROGRAMS.contains(&program),
    }
}

fn read_only_git(arguments: &[String]) -> bool {
    let mut rest = arguments;
    loop {
        rest = match rest {
            [flag, tail @ ..] if flag == "--no-pager" => tail,
            [flag, _, tail @ ..] if flag == "-C" => tail,
            _ => break,
        };
    }
    let Some((subcommand, options)) = rest.split_first() else {
        return false;
    };
    GIT_READ_SUBCOMMANDS.contains(&subcommand.as_str())
        && !options.iter().any(|option| {
            abbreviates_any(option, GIT_RUNNING_OR_WRITING_OPTIONS)
                || short_flags_contain(option, 'O')
        })
}

fn abbreviates_any(argument: &str, options: &[&str]) -> bool {
    let Some(long) = argument.strip_prefix("--") else {
        return false;
    };
    let name = long.split('=').next().unwrap_or_default();
    !name.is_empty() && options.iter().any(|option| option.starts_with(name))
}

fn short_flags_contain(argument: &str, flag: char) -> bool {
    argument
        .strip_prefix('-')
        .is_some_and(|flags| !flags.starts_with('-') && flags.contains(flag))
}

fn is_line_range(script: &str) -> bool {
    let Some(range) = script.strip_suffix('p') else {
        return false;
    };
    let mut bounds = range.splitn(2, ',');
    let first = bounds.next().unwrap_or_default();
    let last_is_valid = match bounds.next() {
        Some(last) => last == "$" || is_line_number(last),
        None => true,
    };
    is_line_number(first) && last_is_valid
}

fn is_line_number(text: &str) -> bool {
    !text.is_empty() && text.chars().all(|character| character.is_ascii_digit())
}

fn stays_in_roots(word: &str, roots: &[PathBuf]) -> bool {
    word == "/dev/null"
        || word
            .split('=')
            .all(|value| readable_path(attached_value(value), roots))
}

fn readable_path(path: &str, roots: &[PathBuf]) -> bool {
    let segments_stay = path.split('/').all(|segment| {
        segment != ".." && !(segment.starts_with('.') && segment.contains(['*', '?']))
    });
    let under_a_root = !path.starts_with('/')
        || roots
            .iter()
            .any(|root| root.parent().is_some() && Path::new(path).starts_with(root));
    segments_stay && under_a_root
}

fn attached_value(value: &str) -> &str {
    match value.strip_prefix('-') {
        Some(flags) => flags
            .trim_start_matches('-')
            .trim_start_matches(|character: char| character.is_ascii_alphabetic()),
        None => value,
    }
}

#[cfg(test)]
#[path = "read_only_command_test.rs"]
mod tests;
