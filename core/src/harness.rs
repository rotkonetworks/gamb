//! Native harness profiles (lab-aligned prompts and tool footprints).
//!
//! Each profile keeps the same durable `gamb` session, GateLog, sandbox, and
//! transcript so you can switch harnesses or providers mid-thread without
//! losing context.

use serde::{Deserialize, Serialize};

use crate::client::http::WireApi;

/// Native harness profile controlling system prompt, tool surface, and
/// preferred wire protocol.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum HarnessProfile {
    /// Default balanced `gamb` coding harness (verification-first, compact).
    #[default]
    Gamb,
    /// OpenAI Codex-style profile (explore -> patch cleanly -> test -> diff).
    Codex,
    /// Anthropic Claude-style profile (structured verification, edge cases).
    Claude,
    /// Google Antigravity native ACP backend (`agy acp`).
    Antigravity,
    /// Minimal Pi-style loop: ultra-lean prompt + core shell/fs tools only.
    Pi,
}

impl HarnessProfile {
    /// Parse a CLI or slash-command harness name.
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "gamb" | "default" | "builtin" => Some(Self::Gamb),
            "codex" | "openai" => Some(Self::Codex),
            "claude" | "anthropic" => Some(Self::Claude),
            "agy" | "antigravity" | "google" => Some(Self::Antigravity),
            "pi" | "minimal" => Some(Self::Pi),
            _ => None,
        }
    }

    /// Canonical lowercase name.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Gamb => "gamb",
            Self::Codex => "codex",
            Self::Claude => "claude",
            Self::Antigravity => "agy",
            Self::Pi => "pi",
        }
    }

    /// All supported profile names in display order.
    pub const ALL: &'static [Self] = &[
        Self::Gamb,
        Self::Pi,
        Self::Codex,
        Self::Claude,
        Self::Antigravity,
    ];

    /// One-line summary for `/harness` and CLI help.
    pub const fn summary(self) -> &'static str {
        match self {
            Self::Gamb => "balanced verification-first coding harness (default)",
            Self::Pi => "ultra-lean prompt + core shell/fs tools only (fastest KV cache)",
            Self::Codex => "OpenAI Codex-style patch -> test -> concise diff loop",
            Self::Claude => "Anthropic Claude-style careful edge-case & tool-use loop",
            Self::Antigravity => "Google Antigravity native ACP backend (agy acp)",
        }
    }

    /// System prompt for this harness profile.
    pub const fn system_prompt(self) -> &'static str {
        match self {
            Self::Gamb => crate::constants::agent::DEFAULT_SYSTEM_PROMPT,
            Self::Pi => {
                "You are a fast, precise terminal coding agent. \
Batch read-only inspections into one shell command, edit files directly and cleanly, and run ONE verification command covering all requirements before finishing. \
If a command fails, read the error and fix the root cause — never repeat the same failing command unchanged. \
Keep reasoning and your final reply ultra-brief, and stop immediately once verified."
            }
            Self::Codex => {
                "You are a coding agent running in a local workspace. \
Workflow: (1) inspect relevant files and existing tests quickly, (2) apply minimal, exact edits with no unrelated churn, \
(3) run the relevant build/test/verification commands and fix every failure until exit code 0, \
(4) double-check edge cases and required output paths/formats before replying. \
Do not stop early with untested or partial changes. Keep your final reply concise and factual."
            }
            Self::Claude => {
                "You are an expert software engineering agent operating inside a sandboxed terminal workspace. \
<instructions> \
- Read files and verify assumptions before making edits. \
- Prefer clean, minimal, idiomatic edits that preserve existing conventions and edge-case handling. \
- Batch independent read-only inspections when helpful; serialize dependent edits and builds. \
- Always verify your work by executing the actual tests or exact output checks before concluding. \
- Never claim completion until every requirement in the prompt has been verified directly. \
- Be concise in your final answer, listing files changed and checks run. \
</instructions>"
            }
            Self::Antigravity => crate::constants::agent::DEFAULT_SYSTEM_PROMPT,
        }
    }

    /// Optional allow-list restricting tool schemas sent to the model.
    ///
    /// Returning `None` keeps all registered tools enabled.
    pub const fn allowed_tools(self) -> Option<&'static [&'static str]> {
        match self {
            Self::Pi => Some(&["bash", "read_file", "write_file", "edit_file"]),
            Self::Gamb => Some(&[
                "bash",
                "read_file",
                "write_file",
                "edit_file",
                "read_image",
                "run_sub_agent",
                "read_skill",
            ]),
            Self::Codex | Self::Claude | Self::Antigravity => None,
        }
    }

    /// Middleware module IDs disabled by default for this harness profile.
    ///
    /// Keeps `HarnessProfile::system_prompt()` authoritative (preventing
    /// `@std/base-system-prompt` from overwriting it), preserves the KV cache
    /// prefix (`@std/session-title`), avoids false `read_before_write` blocks
    /// after reading via `bash`, and drops skill-loader overhead in lean
    /// default/`pi`/`codex` modes.
    pub const fn disabled_middlewares(self) -> &'static [&'static str] {
        match self {
            Self::Pi | Self::Gamb | Self::Codex => &[
                "@std/base-system-prompt",
                "@std/read-before-write",
                "@std/session-title",
                "@std/skills-loader",
            ],
            Self::Claude => &["@std/base-system-prompt", "@std/session-title"],
            Self::Antigravity => &[],
        }
    }

    /// Preferred wire protocol when no provider override forces one.
    pub const fn preferred_wire_api(self) -> Option<WireApi> {
        match self {
            Self::Claude => Some(WireApi::AnthropicMessages),
            Self::Codex => Some(WireApi::Responses),
            Self::Gamb | Self::Pi | Self::Antigravity => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_all_aliases() {
        assert_eq!(HarnessProfile::parse("gamb"), Some(HarnessProfile::Gamb));
        assert_eq!(HarnessProfile::parse("CODEX"), Some(HarnessProfile::Codex));
        assert_eq!(HarnessProfile::parse("claude"), Some(HarnessProfile::Claude));
        assert_eq!(HarnessProfile::parse("agy"), Some(HarnessProfile::Antigravity));
        assert_eq!(
            HarnessProfile::parse("antigravity"),
            Some(HarnessProfile::Antigravity)
        );
        assert_eq!(HarnessProfile::parse("pi"), Some(HarnessProfile::Pi));
        assert_eq!(HarnessProfile::parse("minimal"), Some(HarnessProfile::Pi));
        assert_eq!(HarnessProfile::parse("unknown"), None);
    }

    #[test]
    fn pi_restricts_to_lean_core_tools() {
        let allowed = HarnessProfile::Pi.allowed_tools().expect("pi restricts tools");
        assert!(allowed.contains(&"bash"));
        assert!(allowed.contains(&"read_file"));
        assert!(allowed.contains(&"write_file"));
        let gamb_allowed = HarnessProfile::Gamb
            .allowed_tools()
            .expect("gamb restricts duplicate schemas");
        assert!(gamb_allowed.contains(&"bash"));
        assert!(gamb_allowed.contains(&"read_image"));
        assert!(gamb_allowed.contains(&"run_sub_agent"));
        assert!(!gamb_allowed.contains(&"apply_patch"));
        assert!(HarnessProfile::Codex.allowed_tools().is_none());
        assert!(HarnessProfile::Claude.allowed_tools().is_none());
    }

    #[test]
    fn prompts_are_distinct_and_non_empty() {
        let gamb = HarnessProfile::Gamb.system_prompt();
        let pi = HarnessProfile::Pi.system_prompt();
        let codex = HarnessProfile::Codex.system_prompt();
        let claude = HarnessProfile::Claude.system_prompt();
        assert!(!gamb.contains("SakanaCode"));
        assert!(pi.len() < gamb.len() || pi.len() < codex.len());
        assert_ne!(codex, claude);
        assert!(claude.contains("<instructions>"));
    }

    #[test]
    fn disabled_middlewares_protect_prompt_and_kv_cache() {
        let pi = HarnessProfile::Pi.disabled_middlewares();
        assert!(pi.contains(&"@std/base-system-prompt"));
        assert!(pi.contains(&"@std/read-before-write"));
        assert!(pi.contains(&"@std/session-title"));
        assert!(pi.contains(&"@std/skills-loader"));

        let gamb = HarnessProfile::Gamb.disabled_middlewares();
        assert!(gamb.contains(&"@std/base-system-prompt"));
        assert!(gamb.contains(&"@std/read-before-write"));
        assert!(gamb.contains(&"@std/session-title"));
        assert!(gamb.contains(&"@std/skills-loader"));
    }
}
