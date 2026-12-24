//! Plan/Build mode gate and shell-free git snapshot argv helpers (`opencode` pattern).

use serde::{Deserialize, Serialize};

/// Session edit authority mode.
#[derive(Debug, Clone, Copy, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum AgentMode {
    /// Read-only inspection and planning; mutating tools are blocked.
    Plan,
    /// Full edit and execution authority under the active OS sandbox.
    #[default]
    Build,
}

const MUTATING_TOOLS: &[&str] = &[
    "write_file",
    "edit_file",
    "hashline_edit",
    "apply_patch",
    "delete_file",
];

/// Check whether `tool_name` may execute in `mode`.
///
/// Returns `Err(reason)` when `mode == AgentMode::Plan` blocks a mutating tool.
pub fn check_tool_allowed(mode: AgentMode, tool_name: &str, is_mutating: bool) -> Result<(), String> {
    if mode == AgentMode::Build {
        return Ok(());
    }
    if is_mutating || MUTATING_TOOLS.contains(&tool_name) {
        return Err(format!(
            "blocked `{tool_name}` in Plan mode (read-only). Switch to Build mode to apply edits."
        ));
    }
    Ok(())
}

/// Build shell-free `git` argv to create an ephemeral pre-edit snapshot commit.
/// Uses `git stash create` so the working tree and branch refs stay untouched.
pub fn git_snapshot_argv() -> (&'static str, Vec<String>) {
    ("git", vec!["stash".to_owned(), "create".to_owned()])
}

/// Build shell-free `git` argv to restore a previously captured snapshot hash.
pub fn git_restore_argv(commit: &str) -> Result<(&'static str, Vec<String>), String> {
    if commit.is_empty()
        || commit.len() > 64
        || !commit.chars().all(|c| c.is_ascii_hexdigit())
    {
        return Err("invalid snapshot commit hash".into());
    }
    Ok((
        "git",
        vec![
            "checkout".to_owned(),
            commit.to_owned(),
            "--".to_owned(),
            ".".to_owned(),
        ],
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plan_mode_blocks_mutating_tools_and_allows_reads() {
        assert!(check_tool_allowed(AgentMode::Plan, "read_file", false).is_ok());
        assert!(check_tool_allowed(AgentMode::Plan, "write_file", false).is_err());
        assert!(check_tool_allowed(AgentMode::Plan, "custom_tool", true).is_err());
        assert!(check_tool_allowed(AgentMode::Build, "write_file", true).is_ok());
    }

    #[test]
    fn restore_argv_validates_hex_commit_only() {
        assert!(git_restore_argv("deadbeef1234").is_ok());
        assert!(git_restore_argv("--hard HEAD").is_err());
        assert!(git_restore_argv("").is_err());
    }
}
