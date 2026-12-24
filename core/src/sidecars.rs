//! Phase 4 native sidecar descriptors (LSP, DAP, persistent `zish`, CDP, MCP).
//!
//! Pure argv specifications with fail-closed validation — never invokes a shell
//! string or interpolates untrusted arguments.

use std::collections::BTreeMap;
use std::path::PathBuf;

use serde::{Deserialize, Serialize};

/// Supported native sidecar roles.
#[derive(Debug, Clone, Copy, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum SidecarKind {
    Lsp,
    Dap,
    ZishKernel,
    CdpBrowser,
    McpClient,
}

/// Declarative spawn spec for one long-lived stdio/socket sidecar process.
#[derive(Debug, Clone, Deserialize, Serialize, PartialEq, Eq)]
pub struct SidecarSpec {
    pub id: String,
    pub kind: SidecarKind,
    pub program: PathBuf,
    #[serde(default)]
    pub args: Vec<String>,
    #[serde(default)]
    pub env: BTreeMap<String, String>,
    /// Clear inherited environment except explicit allowlist keys.
    #[serde(default = "default_true")]
    pub clear_env: bool,
    /// Optional working directory for the sidecar process.
    #[serde(default)]
    pub workdir: Option<PathBuf>,
}

const fn default_true() -> bool {
    true
}

impl SidecarSpec {
    /// Validate invariants before spawning a sidecar process.
    pub fn validate(&self) -> Result<(), String> {
        if self.id.trim().is_empty() || self.id.contains('/') || self.id.contains("..") {
            return Err("invalid sidecar id".into());
        }
        let prog = self.program.to_string_lossy();
        if prog.trim().is_empty() {
            return Err("sidecar program path is empty".into());
        }
        if prog.contains('\0') {
            return Err("sidecar program path contains NUL".into());
        }
        if self.args.iter().any(|a| a.contains('\0')) {
            return Err("sidecar argument contains NUL".into());
        }
        Ok(())
    }

    /// Build a `tokio::process::Command` without invoking an intermediate shell.
    pub fn to_command(&self) -> Result<tokio::process::Command, String> {
        self.validate()?;
        let mut cmd = tokio::process::Command::new(&self.program);
        cmd.args(&self.args);
        if self.clear_env {
            cmd.env_clear();
        }
        cmd.envs(&self.env);
        if let Some(ref wd) = self.workdir {
            cmd.current_dir(wd);
        }
        cmd.stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped());
        Ok(cmd)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_and_builds_shell_free_sidecar_command() {
        let spec = SidecarSpec {
            id: "rust-analyzer".into(),
            kind: SidecarKind::Lsp,
            program: PathBuf::from("/usr/bin/rust-analyzer"),
            args: vec!["--stdio".into()],
            env: BTreeMap::new(),
            clear_env: true,
            workdir: None,
        };
        assert!(spec.validate().is_ok());
        assert!(spec.to_command().is_ok());

        let bad = SidecarSpec {
            id: "../escape".into(),
            ..spec
        };
        assert!(bad.validate().is_err());
    }
}
