//! Remote delegation & `.patch` exchange over a CDP browser sidecar.
//!
//! Packs local git repository state (`remote`, `branch`, `HEAD`, optional dirty
//! diff) into a structured task prompt, dispatches it to a `SidecarKind::CdpBrowser`
//! sidecar over line-delimited JSON stdio, extracts any unified diff (`.patch`)
//! returned by the remote assistant, and verifies/applies it locally with
//! optional `git stash create` snapshotting and post-apply verification.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs::OpenOptions;
use std::fs::TryLockError;
use std::path::Path;
use std::path::PathBuf;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering;
use std::time::Duration;
use std::time::Instant;

use serde::Deserialize;
use serde::Serialize;
use sha2::Digest;
use sha2::Sha256;
use tokio::io::AsyncBufReadExt;
use tokio::io::AsyncWriteExt;
use tokio::io::BufReader;
use tokio::process::Command;

use crate::agent_mode::git_restore_argv;
use crate::agent_mode::git_snapshot_argv;
use crate::agent_mode::AgentMode;
use crate::constants::path::GAMB_DIR;
use crate::project_config::global_config_path;
use crate::project_config::load_raw_runtime_section;
use crate::project_config::load_runtime_section;
use crate::project_config::project_config_path;
use crate::project_config::save_runtime_section;
use crate::project_config::ConfigError;
use crate::sidecars::SidecarKind;
use crate::sidecars::SidecarSpec;

const DEFAULT_CDP_ENDPOINT: &str = "http://127.0.0.1:9222";
const DEFAULT_TARGET_URL: &str = "https://gemini.google.com/u/1/app?pageId=none";
const DEFAULT_REMOTE_NAME: &str = "origin";
const DEFAULT_TIMEOUT_SECS: u64 = 300;
const DEFAULT_MAX_CONCURRENT_TABS: usize = 4;
const MAX_INLINE_DIFF_BYTES: usize = 32 * 1024;
const SESSION_FILE_REL: &str = "sessions/remote_patch.json";

/// How `gamb delegate` handles a verified `.patch` returned by the remote model.
#[derive(Debug, Clone, Copy, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum PatchApplyMode {
    /// Save `.patch`, snapshot tree, apply automatically, and run `verify_cmd`.
    Auto,
    /// Save `.patch`, show `git apply --stat`, and prompt before applying.
    #[default]
    Ask,
    /// Save `.patch` under `.gamb/patches/` without touching the working tree.
    SaveOnly,
}

/// How `gamb delegate` reaches the CDP browser bridge sidecar.
#[derive(Debug, Clone, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum BridgeTransport {
    /// Run the CDP bridge locally against loopback Chromium.
    #[default]
    Local,
    /// Run the CDP bridge on a remote browser host over `rotkonetworks/quicnet`
    /// (`quicnet --peer <peer_id> <peer_id>@<addr> -- <remote_program> <remote_script>`).
    QuicNet {
        peer_id: String,
        addr: String,
        #[serde(default = "default_quic_bin")]
        quic_bin: String,
        #[serde(default = "default_node_bin")]
        remote_program: String,
        remote_script: String,
    },
}

fn default_quic_bin() -> String {
    "quicnet".to_owned()
}

fn default_node_bin() -> String {
    "node".to_owned()
}

/// Configuration for `[runtime.remote_patch]` in global or project `config.toml`.
#[derive(Debug, Clone, Deserialize, Serialize, PartialEq, Eq)]
pub struct RemotePatchConfig {
    /// Apply policy: `auto`, `ask`, or `save_only`.
    #[serde(default)]
    pub mode: PatchApplyMode,
    /// Local stdio or remote `rotkonetworks/quicnet` bridge transport.
    #[serde(default)]
    pub transport: BridgeTransport,
    /// Chromium DevTools Protocol HTTP/WebSocket endpoint.
    #[serde(default = "default_cdp_endpoint")]
    pub cdp_endpoint: String,
    /// Initial web app URL opened when starting a new remote session.
    #[serde(default = "default_target_url")]
    pub target_url: String,
    /// Git remote name sent to the remote model (default: `origin`).
    #[serde(default = "default_remote_name")]
    pub remote_name: String,
    /// Sidecar executable (`node` by default when `sidecar_script` is set).
    #[serde(default)]
    pub sidecar_program: Option<PathBuf>,
    /// Path to `bridge.mjs` (or custom sidecar script).
    #[serde(default)]
    pub sidecar_script: Option<PathBuf>,
    /// Optional external selectors JSON path passed to the CDP bridge.
    #[serde(default)]
    pub selectors_path: Option<PathBuf>,
    /// Take an ephemeral `git stash create` snapshot before `git apply`.
    #[serde(default = "default_true")]
    pub snapshot_before: bool,
    /// Pass `--3way` to `git apply` for resilient hunk placement.
    #[serde(default = "default_true")]
    pub three_way: bool,
    /// Include uncommitted local `git diff` (truncated to 32 KiB) in the prompt.
    #[serde(default = "default_true")]
    pub include_dirty_diff: bool,
    /// Optional post-apply verification argv (e.g. `["cargo", "check"]`).
    #[serde(default)]
    pub verify_argv: Vec<String>,
    /// Sidecar turn timeout in seconds.
    #[serde(default = "default_timeout_secs")]
    pub timeout_secs: u64,
    /// Whether consent prompts in the web UI are auto-approved.
    ///
    /// The bridge auto-allows by default; `auto_allow = false` in config
    /// disables modal dismissal (it will then time out on approval).
    #[serde(default = "default_auto_allow")]
    pub auto_allow: bool,
    /// Open a dedicated background CDP tab per request and close it on finish.
    #[serde(default = "default_true")]
    pub new_tab: bool,
    /// Maximum concurrent CDP tabs allowed per endpoint across processes.
    #[serde(default = "default_max_concurrent_tabs")]
    pub max_concurrent_tabs: usize,
    /// Optional override for the per-repo state directory (`.gamb`).
    ///
    /// When set, `patches/` and `sessions/remote_patch.json` live there
    /// instead of `<cwd>/.gamb`, so a read-only `.gamb` mount can still
    /// persist remote patches. Falls back to `$GAMB_STATE_DIR`.
    #[serde(default)]
    pub state_dir: Option<PathBuf>,
}

impl Default for RemotePatchConfig {
    fn default() -> Self {
        Self {
            mode: PatchApplyMode::Ask,
            transport: BridgeTransport::Local,
            cdp_endpoint: default_cdp_endpoint(),
            target_url: default_target_url(),
            remote_name: default_remote_name(),
            sidecar_program: None,
            sidecar_script: None,
            selectors_path: None,
            snapshot_before: true,
            three_way: true,
            include_dirty_diff: true,
            verify_argv: Vec::new(),
            timeout_secs: DEFAULT_TIMEOUT_SECS,
            auto_allow: true,
            new_tab: true,
            max_concurrent_tabs: DEFAULT_MAX_CONCURRENT_TABS,
            state_dir: None,
        }
    }
}

fn default_cdp_endpoint() -> String {
    DEFAULT_CDP_ENDPOINT.to_owned()
}

fn default_target_url() -> String {
    DEFAULT_TARGET_URL.to_owned()
}

fn default_remote_name() -> String {
    DEFAULT_REMOTE_NAME.to_owned()
}

const fn default_true() -> bool {
    true
}

const fn default_timeout_secs() -> u64 {
    DEFAULT_TIMEOUT_SECS
}

const fn default_auto_allow() -> bool {
    true
}

const fn default_max_concurrent_tabs() -> usize {
    DEFAULT_MAX_CONCURRENT_TABS
}

/// Resolve the per-repo state directory for `cwd`.
///
/// Prefers the ambient `$GAMB_STATE_DIR` (or legacy `$SAKANA_STATE_DIR`),
/// then the config's [`RemotePatchConfig::state_dir`], then `<cwd>/.gamb`.
/// The env var is checked first so a single process-wide override always
/// wins over any per-config value, matching how `$GAMB_HOME` takes
/// precedence over the default `~/.gamb`.
#[must_use]
pub fn state_dir_for(cwd: &Path, cfg: &RemotePatchConfig) -> PathBuf {
    if let Some(dir) = crate::constants::envkey::var_os_fallback(
        crate::constants::envkey::STATE_DIR,
        crate::constants::envkey::LEGACY_STATE_DIR,
    ) {
        if !dir.is_empty() {
            return PathBuf::from(dir);
        }
    }
    if let Some(dir) = cfg.state_dir.as_ref().filter(|d| !d.as_os_str().is_empty()) {
        return dir.clone();
    }
    cwd.join(GAMB_DIR)
}

impl RemotePatchConfig {
    /// Load `[runtime.remote_patch]` from `path`, defaulting when absent.
    ///
    /// # Errors
    /// Returns [`ConfigError`] if the file exists but cannot be read or parsed.
    pub fn load(path: &Path) -> Result<Self, ConfigError> {
        Ok(load_runtime_section(path, "remote_patch")?.unwrap_or_default())
    }

    /// Persist `[runtime.remote_patch]` to `path`, preserving sibling sections.
    ///
    /// # Errors
    /// Returns [`ConfigError`] if writing or serializing fails.
    pub fn save(&self, path: &Path) -> Result<(), ConfigError> {
        save_runtime_section(path, "remote_patch", self)
    }

    /// Load global config from `$GAMB_HOME/config.toml`, falling back to defaults.
    #[must_use]
    pub fn load_global() -> Self {
        global_config_path().map_or_else(Self::default, |path| {
            Self::load(&path).unwrap_or_else(|error| {
                log::warn!(
                    "remote_patch config {}: {error}; using defaults",
                    path.display()
                );
                Self::default()
            })
        })
    }

    /// Load effective config for `cwd`: merge the project
    /// `[runtime.remote_patch]` over global config. Fields the project
    /// omits keep global values (project-level `sidecar_script` /
    /// `cdp_endpoint` alone must not reset `verify_argv`, `mode`, etc.).
    #[must_use]
    pub fn load_effective(cwd: &Path) -> Self {
        // Project-level `[runtime.remote_patch]` is sparse by design:
        // merge it over the global config instead of replacing it.
        let mut global = Self::load_global();
        let project_path = project_config_path(cwd);
        if let Ok(Some(raw)) = load_raw_runtime_section(&project_path, "remote_patch") {
            global.merge_from_raw(&raw);
        }
        global
    }

    /// Layer a partial `[runtime.remote_patch]` table over this config.
    ///
    /// Only keys present in `raw` overwrite fields; absent keys (including
    /// empty arrays, which `serde` would treat as "set") keep current
    /// values. Implemented by probing each key on the raw TOML value so the
    /// global config can be layered without losing field defaults.
    fn merge_from_raw(&mut self, raw: &toml::Value) {
        let Some(table) = raw.as_table() else {
            return;
        };
        let get_str = |key: &str| -> Option<String> {
            table.get(key).and_then(|v| v.as_str()).map(str::to_owned)
        };
        let get_bool =
            |key: &str| -> Option<bool> { table.get(key).and_then(toml::Value::as_bool) };
        let get_u64 = |key: &str| -> Option<u64> {
            table
                .get(key)
                .and_then(toml::Value::as_integer)
                .and_then(|i| u64::try_from(i).ok())
        };
        if let Some(v) = get_str("mode") {
            if let Ok(mode) = toml::from_str::<PatchApplyMode>(&format!("\"{v}\"")) {
                self.mode = mode;
            }
        }
        if let Some(v) = get_str("cdp_endpoint") {
            self.cdp_endpoint = v;
        }
        if let Some(v) = get_str("target_url") {
            self.target_url = v;
        }
        if let Some(v) = get_str("remote_name") {
            self.remote_name = v;
        }
        if let Some(v) = get_str("sidecar_script") {
            self.sidecar_script = Some(PathBuf::from(v));
        }
        if let Some(v) = get_str("sidecar_program") {
            self.sidecar_program = Some(PathBuf::from(v));
        }
        if let Some(v) = get_str("selectors_path") {
            self.selectors_path = Some(PathBuf::from(v));
        }
        if let Some(v) = get_bool("snapshot_before") {
            self.snapshot_before = v;
        }
        if let Some(v) = get_bool("three_way") {
            self.three_way = v;
        }
        if let Some(v) = get_bool("include_dirty_diff") {
            self.include_dirty_diff = v;
        }
        if let Some(v) = get_bool("auto_allow") {
            self.auto_allow = v;
        }
        if let Some(v) = get_bool("new_tab") {
            self.new_tab = v;
        }
        if let Some(v) = get_u64("max_concurrent_tabs") {
            self.max_concurrent_tabs = usize::try_from(v)
                .unwrap_or(DEFAULT_MAX_CONCURRENT_TABS)
                .clamp(1, 16);
        }
        if let Some(v) = get_str("state_dir") {
            self.state_dir = Some(PathBuf::from(v));
        }
        if let Some(v) = get_u64("timeout_secs") {
            self.timeout_secs = v;
        }
        if let Some(arr) = table.get("verify_argv").and_then(toml::Value::as_array) {
            let items: Vec<String> = arr
                .iter()
                .filter_map(|v| v.as_str().map(str::to_owned))
                .collect();
            if items.len() == arr.len() {
                self.verify_argv = items;
            }
        }
        if let Some(t) = table.get("transport") {
            if let Ok(transport) = toml::Value::try_into::<BridgeTransport>(t.clone()) {
                self.transport = transport;
            }
        }
    }
}

/// Snapshot of local git metadata packed into the remote delegation prompt.
#[derive(Debug, Clone, Deserialize, Serialize, PartialEq, Eq)]
pub struct RepoContext {
    pub remote_name: String,
    pub remote_url: String,
    pub branch: String,
    pub head_sha: String,
    pub is_dirty: bool,
    pub dirty_diff: Option<String>,
}

/// Persisted remote conversation state stored under `<state_dir>/sessions/remote_patch.json`.
///
/// The state dir defaults to `<cwd>/.gamb`; see [`state_dir_for`].
#[derive(Debug, Clone, Default, Deserialize, Serialize, PartialEq, Eq)]
pub struct RemotePatchSession {
    pub conversation_url: Option<String>,
    pub last_patch_path: Option<PathBuf>,
}

/// Single JSON-line request written to the CDP bridge sidecar's stdin.
#[derive(Debug, Clone, Deserialize, Serialize, PartialEq, Eq)]
pub struct BridgeRequest {
    pub cdp_endpoint: String,
    pub target_url: String,
    pub conversation_url: Option<String>,
    pub prompt: String,
    pub timeout_secs: u64,
    pub selectors_path: Option<PathBuf>,
    /// Whether the bridge auto-approves consent/approval prompts.
    #[serde(default = "default_auto_allow")]
    pub auto_allow: bool,
    /// Open a dedicated background CDP tab for this request and close it when done.
    #[serde(default = "default_true")]
    pub new_tab: bool,
}

/// Single JSON-line response read from the CDP bridge sidecar's stdout.
#[derive(Debug, Clone, Deserialize, Serialize, PartialEq, Eq)]
pub struct BridgeResponse {
    pub ok: bool,
    #[serde(default)]
    pub conversation_url: Option<String>,
    #[serde(default)]
    pub text: String,
    #[serde(default)]
    pub patches: Vec<String>,
    #[serde(default)]
    pub error: Option<String>,
}

/// Outcome of verifying and optionally applying a patch.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PatchApplyOutcome {
    pub applied: bool,
    pub snapshot_commit: Option<String>,
    pub stat_output: String,
    pub rolled_back: bool,
    pub verify_error: Option<String>,
}

/// Collect git remote, branch, HEAD SHA, and optional uncommitted diff in `cwd`.
///
/// # Errors
/// Returns an error if `cwd` is not a git repository or the configured remote
/// does not exist.
pub async fn collect_repo_context(
    cwd: &Path,
    remote_name: &str,
    include_dirty_diff: bool,
) -> Result<RepoContext, String> {
    let remote_url = run_git_capture(cwd, &["remote", "get-url", remote_name]).await?;
    let branch = run_git_capture(cwd, &["rev-parse", "--abbrev-ref", "HEAD"]).await?;
    let head_sha = run_git_capture(cwd, &["rev-parse", "HEAD"]).await?;
    let status = run_git_capture(cwd, &["status", "--porcelain"]).await?;
    let is_dirty = !status.trim().is_empty();

    let dirty_diff = if is_dirty && include_dirty_diff {
        let raw = run_git_capture(cwd, &["diff", "-U3", "HEAD"])
            .await
            .unwrap_or_default();
        if raw.trim().is_empty() {
            None
        } else if raw.len() > MAX_INLINE_DIFF_BYTES {
            // `MAX_INLINE_DIFF_BYTES` may split a multi-byte UTF-8 sequence;
            // back up to the last char boundary instead of panicking.
            let mut end = MAX_INLINE_DIFF_BYTES;
            while !raw.is_char_boundary(end) {
                end -= 1;
            }
            let mut truncated = raw[..end].to_owned();
            truncated.push_str("\n... [truncated dirty diff]\n");
            Some(truncated)
        } else {
            Some(raw)
        }
    } else {
        None
    };

    Ok(RepoContext {
        remote_name: remote_name.to_owned(),
        remote_url: remote_url.trim().to_owned(),
        branch: branch.trim().to_owned(),
        head_sha: head_sha.trim().to_owned(),
        is_dirty,
        dirty_diff,
    })
}

/// Format the delegation prompt sent to the remote web assistant.
#[must_use]
pub fn build_delegation_prompt(task: &str, ctx: &RepoContext, continuing_thread: bool) -> String {
    let mut out = String::new();
    if continuing_thread {
        let _ = writeln!(
            out,
            "Continue working on repository `{}` (branch `{}`, HEAD `{}`).",
            ctx.remote_url, ctx.branch, ctx.head_sha
        );
    } else {
        let _ = writeln!(out, "Repository context:");
        let _ = writeln!(out, "- Remote ({}): {}", ctx.remote_name, ctx.remote_url);
        let _ = writeln!(out, "- Branch: {}", ctx.branch);
        let _ = writeln!(out, "- Base commit: {}", ctx.head_sha);
        let _ = writeln!(out, "- Working tree dirty: {}", ctx.is_dirty);
    }

    if let Some(ref diff) = ctx.dirty_diff {
        let _ = writeln!(
            out,
            "\nLocal uncommitted changes on top of base commit:\n```diff\n{diff}\n```"
        );
    }

    let _ = writeln!(out, "\nTask:\n{}", task.trim());
    let _ = writeln!(
        out,
        "\nOutput requirements:\n\
         1. Clone or fetch the repository at the branch/commit above and implement the task.\n\
         2. Include a brief plain-text summary of what changed and any verification steps.\n\
         3. Always emit the complete changes as a single standard unified git patch inside a ```diff fenced block (`diff --git a/... b/...` with paths relative to repo root) so `git apply --3way` succeeds cleanly against the base commit.\n\
         4. Do NOT install toolchains (rustup, cargo, zig, npm) or run slow full builds in the remote container; inspect the source files directly and emit a clean unified diff — local verification runs automatically after git apply."
    );
    out
}

/// Extract unified `diff --git` patch content from a markdown/plain-text response.
///
/// Prefers fenced ```diff / ```patch blocks containing `diff --git`; falls back
/// to scanning raw `diff --git` sections if no fenced block is present.
#[must_use]
pub fn extract_unified_patch(response: &str) -> Option<String> {
    let normalized = response.replace("\r\n", "\n");
    let mut fenced_diffs = Vec::new();
    let mut in_fence = false;
    let mut fence_is_diff = false;
    let mut current = String::new();

    for line in normalized.lines() {
        let trimmed = line.trim_start();
        if let Some(rest) = trimmed.strip_prefix("```") {
            if in_fence {
                if fence_is_diff && contains_unified_diff(&current) {
                    fenced_diffs.push(current.clone());
                }
                in_fence = false;
                fence_is_diff = false;
                current.clear();
            } else {
                let lang = rest.trim().to_ascii_lowercase();
                in_fence = true;
                fence_is_diff = lang.is_empty() || lang == "diff" || lang == "patch";
                current.clear();
            }
            continue;
        }
        if in_fence && fence_is_diff {
            current.push_str(line);
            current.push('\n');
        }
    }

    if !fenced_diffs.is_empty() {
        return Some(fenced_diffs.join("\n"));
    }

    // Fallback: extract from first `diff --git ` line to end of text.
    let start = normalized.find("diff --git ")?;
    let candidate = &normalized[start..];
    contains_unified_diff(candidate).then(|| {
        let mut s = candidate.to_owned();
        if !s.ends_with('\n') {
            s.push('\n');
        }
        s
    })
}

fn contains_unified_diff(text: &str) -> bool {
    text.contains("diff --git ") || (text.contains("--- a/") && text.contains("+++ b/"))
}

/// Build a shell-free [`SidecarSpec`] for the CDP browser bridge.
///
/// # Errors
/// Returns an error if no sidecar script or executable is configured or if the
/// resulting spec fails validation.
pub fn build_sidecar_spec(cfg: &RemotePatchConfig, cwd: &Path) -> Result<SidecarSpec, String> {
    let mut env = BTreeMap::new();
    for key in [
        "PATH",
        "HOME",
        "XDG_CONFIG_HOME",
        "XDG_RUNTIME_DIR",
        "NODE_PATH",
    ] {
        if let Ok(val) = std::env::var(key) {
            env.insert(key.to_owned(), val);
        }
    }

    let (program, args) = match &cfg.transport {
        BridgeTransport::Local => {
            let program = cfg
                .sidecar_program
                .clone()
                .unwrap_or_else(|| PathBuf::from("node"));
            let mut args = Vec::new();
            if let Some(ref script) = cfg.sidecar_script {
                args.push(script.to_string_lossy().into_owned());
            } else {
                let default_script = cwd.join("sidecars/gemini-cdp-bridge/bridge.mjs");
                if default_script.exists() {
                    args.push(default_script.to_string_lossy().into_owned());
                } else {
                    return Err(
                        "no CDP bridge sidecar configured; set `[runtime.remote_patch] sidecar_script` or pass `--sidecar`"
                            .to_owned(),
                    );
                }
            }
            (program, args)
        }
        BridgeTransport::QuicNet {
            peer_id,
            addr,
            quic_bin,
            remote_program,
            remote_script,
        } => {
            if peer_id.trim().is_empty()
                || peer_id.starts_with('-')
                || !peer_id.bytes().all(|b| b.is_ascii_alphanumeric())
            {
                return Err("invalid quicnet peer_id".to_owned());
            }
            if addr.trim().is_empty()
                || addr.starts_with('-')
                || addr.chars().any(char::is_whitespace)
                || !addr.contains(':')
            {
                return Err("invalid quicnet addr (expected host:port)".to_owned());
            }
            if quic_bin.trim().is_empty()
                || quic_bin.starts_with('-')
                || quic_bin.chars().any(char::is_whitespace)
            {
                return Err("invalid quicnet binary".to_owned());
            }
            if remote_program.trim().is_empty()
                || remote_program.starts_with('-')
                || remote_program.chars().any(char::is_whitespace)
            {
                return Err("invalid remote bridge program".to_owned());
            }
            if remote_script.trim().is_empty() || remote_script.starts_with('-') {
                return Err("invalid remote bridge script path".to_owned());
            }
            (
                PathBuf::from(quic_bin),
                vec![
                    "--peer".to_owned(),
                    peer_id.clone(),
                    format!("{peer_id}@{addr}"),
                    "--".to_owned(),
                    remote_program.clone(),
                    remote_script.clone(),
                ],
            )
        }
    };

    let spec = SidecarSpec {
        id: "gemini-cdp-bridge".to_owned(),
        kind: SidecarKind::CdpBrowser,
        program,
        args,
        env,
        clear_env: true,
        workdir: Some(cwd.to_path_buf()),
    };
    spec.validate()?;
    Ok(spec)
}

/// Send one [`BridgeRequest`] to the CDP sidecar over stdio and parse its reply.
///
/// # Errors
/// Returns an error if spawning, writing, timing out, or parsing the response fails.
pub async fn invoke_cdp_bridge(
    spec: &SidecarSpec,
    request: &BridgeRequest,
) -> Result<BridgeResponse, String> {
    let mut cmd = spec.to_command()?;
    let mut child = cmd.spawn().map_err(|e| {
        format!(
            "failed to spawn CDP sidecar `{}`: {e}",
            spec.program.display()
        )
    })?;

    let mut stdin = child
        .stdin
        .take()
        .ok_or_else(|| "CDP sidecar stdin not piped".to_owned())?;
    let stdout = child
        .stdout
        .take()
        .ok_or_else(|| "CDP sidecar stdout not piped".to_owned())?;
    let stderr = child
        .stderr
        .take()
        .ok_or_else(|| "CDP sidecar stderr not piped".to_owned())?;

    let mut payload =
        serde_json::to_string(request).map_err(|e| format!("serialize bridge request: {e}"))?;
    payload.push('\n');
    stdin
        .write_all(payload.as_bytes())
        .await
        .map_err(|e| format!("write to CDP sidecar stdin: {e}"))?;
    stdin
        .shutdown()
        .await
        .map_err(|e| format!("close CDP sidecar stdin: {e}"))?;
    drop(stdin);

    let timeout = Duration::from_secs(request.timeout_secs.max(10));
    let read_fut = async {
        let mut reader = BufReader::new(stdout);
        let mut line = String::new();
        reader
            .read_line(&mut line)
            .await
            .map_err(|e| format!("read CDP sidecar stdout: {e}"))?;
        let mut err_reader = BufReader::new(stderr);
        let mut err_buf = String::new();
        let _ = tokio::io::AsyncReadExt::read_to_string(&mut err_reader, &mut err_buf).await;
        let status = child
            .wait()
            .await
            .map_err(|e| format!("wait for CDP sidecar: {e}"))?;
        Ok::<(String, String, std::process::ExitStatus), String>((line, err_buf, status))
    };

    let (line, err_buf, status) = tokio::time::timeout(timeout, read_fut)
        .await
        .map_err(|_| format!("CDP sidecar timed out after {}s", request.timeout_secs))??;

    if line.trim().is_empty() {
        return Err(format!(
            "CDP sidecar exited ({status}) with empty stdout; stderr: {}",
            err_buf.trim()
        ));
    }

    let response: BridgeResponse = serde_json::from_str(line.trim()).map_err(|e| {
        format!(
            "invalid JSON from CDP sidecar: {e}; stderr: {}",
            err_buf.trim()
        )
    })?;
    if !response.ok {
        return Err(response
            .error
            .unwrap_or_else(|| "CDP sidecar reported failure".to_owned()));
    }
    Ok(response)
}

/// Build shell-free `git apply --check` argv.
#[must_use]
pub fn git_apply_check_argv(patch_path: &Path, three_way: bool) -> (&'static str, Vec<String>) {
    let mut args = vec!["apply".to_owned(), "--check".to_owned()];
    if three_way {
        args.push("--3way".to_owned());
    }
    args.push(patch_path.to_string_lossy().into_owned());
    ("git", args)
}

/// Build shell-free `git apply --stat` argv.
#[must_use]
pub fn git_apply_stat_argv(patch_path: &Path) -> (&'static str, Vec<String>) {
    (
        "git",
        vec![
            "apply".to_owned(),
            "--stat".to_owned(),
            patch_path.to_string_lossy().into_owned(),
        ],
    )
}

/// Build shell-free `git apply` argv.
#[must_use]
pub fn git_apply_argv(patch_path: &Path, three_way: bool) -> (&'static str, Vec<String>) {
    let mut args = vec!["apply".to_owned()];
    if three_way {
        args.push("--3way".to_owned());
    }
    args.push(patch_path.to_string_lossy().into_owned());
    ("git", args)
}

/// Verify a patch with `git apply --check` and return `git apply --stat` output.
///
/// # Errors
/// Returns an error if `git apply --check` rejects the patch.
pub async fn verify_patch_file(
    cwd: &Path,
    patch_path: &Path,
    three_way: bool,
) -> Result<String, String> {
    let (prog, check_args) = git_apply_check_argv(patch_path, three_way);
    run_argv_checked(cwd, prog, &check_args).await?;
    let (stat_prog, stat_args) = git_apply_stat_argv(patch_path);
    run_argv_checked(cwd, stat_prog, &stat_args).await
}

/// Save a `.patch` file under `<state_dir>/patches/<timestamp>.patch`.
///
/// `state_dir` should come from [`state_dir_for`] so a read-only `<cwd>/.gamb`
/// mount can still persist patches when `$GAMB_STATE_DIR` is set.
///
/// # Errors
/// Returns an error if creating the directory or writing the file fails.
pub fn save_patch_artifact(state_dir: &Path, patch_text: &str) -> Result<PathBuf, String> {
    save_patch_artifact_named(state_dir, "remote", patch_text)
}

/// Save a patch artifact under `<state_dir>/patches/` with a collision-safe name.
///
/// Sanitizes `label` to `[a-z0-9_-]` and appends millisecond timestamp plus a
/// monotonic counter so parallel swarm workers never overwrite each other.
///
/// # Errors
/// Returns an error if creating the directory or writing the file fails.
pub fn save_patch_artifact_named(
    state_dir: &Path,
    label: &str,
    patch_text: &str,
) -> Result<PathBuf, String> {
    static SEQ: AtomicU64 = AtomicU64::new(0);

    let dir = state_dir.join("patches");
    std::fs::create_dir_all(&dir).map_err(|e| format!("create patches dir: {e}"))?;
    let clean_label: String = label
        .trim()
        .to_ascii_lowercase()
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '-'
            }
        })
        .take(40)
        .collect();
    let slug = if clean_label.trim_matches('-').is_empty() {
        "remote"
    } else {
        clean_label.trim_matches('-')
    };
    let ts_ms = jiff::Timestamp::now().as_millisecond();
    let pid = std::process::id();
    let seq = SEQ.fetch_add(1, Ordering::Relaxed);
    let path = dir.join(format!("{slug}-{ts_ms}-{pid}-{seq}.patch"));
    std::fs::write(&path, patch_text).map_err(|e| format!("write patch file: {e}"))?;
    Ok(path)
}

/// Try to fix a malformed unified patch returned by a remote model.
///
/// `git apply` rejects patched hunks whose header promises more lines
/// than the body contains (e.g. `@@ -38,5 +38,5 @@` with only 4 body
/// lines). This rewrites each hunk header's old/new line counts from the
/// actual body: count ` `, `-`, and `+` lines (ignoring `\\` continuations).
///
/// Returns the corrected patch when at least one hunk was adjusted, or
/// `None` when the patch is already consistent (or is not a parseable
/// unified diff). Purely textual — lines are never added or removed, so
/// it cannot invent content the model did not send.
#[must_use]
pub fn repair_hunk_headers(patch_text: &str) -> Option<String> {
    let lines: Vec<&str> = patch_text.split('\n').collect();
    let mut out = Vec::with_capacity(lines.len());
    let mut i = 0;
    let mut changed = false;
    while i < lines.len() {
        let line = lines[i];
        if let Some(rest) = line.strip_prefix("@@ ") {
            // Parse "@@ -a,b +c,d @@ ..." — old/new start and counts.
            let mut parts = rest.split(" @@");
            let header = parts.next()?;
            let after = parts.next().unwrap_or("");
            let (old_part, new_part) = header.split_once(' ')?;
            let (old_start, old_declared) = split_range(old_part.strip_prefix('-')?)?;
            let (new_start, new_declared) = split_range(new_part.strip_prefix('+')?)?;
            // Scan the body until the next @@, diff, file marker, or EOF.
            let mut j = i + 1;
            let mut old_count = 0usize;
            let mut new_count = 0usize;
            while j < lines.len() {
                let b = lines[j];
                if b.starts_with("@@ ")
                    || b.starts_with("diff --git ")
                    || b.starts_with("--- ")
                    || b.starts_with("+++ ")
                {
                    break;
                }
                if let Some(c) = b.chars().next() {
                    match c {
                        ' ' => {
                            old_count += 1;
                            new_count += 1;
                        }
                        '-' => old_count += 1,
                        '+' => new_count += 1,
                        _ => {}
                    }
                }
                j += 1;
            }
            if old_declared != old_count as u64 || new_declared != new_count as u64 {
                changed = true;
                out.push(format!(
                    "@@ -{old_start},{old_count} +{new_start},{new_count} @@{after}"
                ));
            } else {
                out.push(line.to_owned());
            }
            // Preserve the hunk body verbatim.
            out.extend(lines[i + 1..j].iter().map(|l| (*l).to_owned()));
            i = j;
        } else {
            out.push(line.to_owned());
            i += 1;
        }
    }
    changed.then(|| out.join("\n"))
}

/// Split a `start` or `start,count` range token.
fn split_range(token: &str) -> Option<(u64, u64)> {
    match token.split_once(',') {
        Some((start, count)) => Some((start.parse().ok()?, count.parse().ok()?)),
        None => Some((token.parse().ok()?, 1)),
    }
}

/// Verify a patch and, when the only failure is hunk header line counts,
/// retry with a repaired copy.
///
/// Returns `(stat_output, repaired_text)`: `repaired_text` is `Some` when
/// the original failed but the count-corrected version passed
/// `git apply --check`. This salvages truncated model output (e.g.
/// `@@ -38,5 +38,5 @@` with only 4 body lines) without ever adding
/// lines the model did not send.
///
/// # Errors
/// Returns an error when neither the original nor a repaired copy passes.
pub async fn verify_patch_file_repaired(
    cwd: &Path,
    patch_path: &Path,
    three_way: bool,
) -> Result<(String, Option<String>), String> {
    match verify_patch_file(cwd, patch_path, three_way).await {
        Ok(stat) => Ok((stat, None)),
        Err(_) => {
            let raw = std::fs::read_to_string(patch_path).map_err(|e| e.to_string())?;
            let repaired = repair_hunk_headers(&raw).ok_or_else(|| {
                format!("patch verification failed and no hunk-header repair was possible: {patch_path:?}")
            })?;
            if repaired == raw {
                return Err(format!("patch verification failed: {patch_path:?}"));
            }
            let repaired_path = {
                let mut p = patch_path.to_path_buf();
                p.set_extension("repaired.patch");
                std::fs::write(&p, &repaired).map_err(|e| e.to_string())?;
                p
            };
            let stat = verify_patch_file(cwd, &repaired_path, three_way).await?;
            let _ = std::fs::remove_file(&repaired_path);
            Ok((stat, Some(repaired)))
        }
    }
}

/// Apply a verified patch file with optional `git stash create` snapshot and
/// post-apply verification command (rolling back on failure).
///
/// # Errors
/// Returns an error if blocked by `AgentMode::Plan` or if `git apply` fails.
pub async fn apply_patch_file(
    cwd: &Path,
    patch_path: &Path,
    cfg: &RemotePatchConfig,
    agent_mode: AgentMode,
) -> Result<PatchApplyOutcome, String> {
    if agent_mode == AgentMode::Plan {
        return Err("blocked patch apply in Plan mode (read-only)".to_owned());
    }

    let stat_output = verify_patch_file(cwd, patch_path, cfg.three_way).await?;

    // Snapshot *both* HEAD and the pre-apply working tree: `git stash create`
    // returns empty output on a clean tree, so snapshot_commit alone cannot
    // restore state whose only anchor is HEAD. The working-tree state below
    // records `--porcelain` output so rollback can tell tracked vs untracked.
    let snapshot_commit = if cfg.snapshot_before {
        let (prog, args) = git_snapshot_argv();
        let out = run_argv_checked(cwd, prog, &args).await.unwrap_or_default();
        let trimmed = out.trim();
        (!trimmed.is_empty()).then(|| trimmed.to_owned())
    } else {
        None
    };

    // Pre-apply working tree: record untracked file bytes so a rollback
    // restores files the patch deleted and re-creates ones the patch added.
    let pre_apply_status = run_git_capture(cwd, &["status", "--porcelain"])
        .await
        .unwrap_or_default();
    let pre_apply_untracked: BTreeMap<PathBuf, Vec<u8>> =
        parse_porcelain_untracked(cwd, &pre_apply_status);

    let (apply_prog, apply_args) = git_apply_argv(patch_path, cfg.three_way);
    if let Err(err) = run_argv_checked(cwd, apply_prog, &apply_args).await {
        return Err(format!("git apply failed: {err}"));
    }

    if !cfg.verify_argv.is_empty() {
        let prog = &cfg.verify_argv[0];
        let args = &cfg.verify_argv[1..];
        if let Err(verify_err) = run_argv_checked(cwd, prog, args).await {
            // Rollback order: reverse the patch (restores tracked files to
            // their pre-apply content AND removes files the patch created),
            // then restore the exact pre-apply working tree (stash snapshot /
            // HEAD / untracked contents). Reverse-apply is the patch's own
            // inverse, so it runs even without a snapshot; the snapshot only
            // guards pre-existing dirty state the patch did not touch.
            // Falling back to `git checkout <snapshot> -- .` alone would
            // leak added files.
            let mut rolled_back = false;
            let (rp, ra) = reverse_apply_argv(patch_path, cfg.three_way);
            let reverse_ok = run_argv_checked(cwd, rp, &ra).await.is_ok();
            if let Some(ref commit) = snapshot_commit {
                if let Ok((rprog, rargs)) = git_restore_argv(commit) {
                    rolled_back = run_argv_checked(cwd, rprog, &rargs).await.is_ok();
                }
                // `git checkout <snapshot> -- .` restores tracked paths
                // only; restore untracked contents captured before apply.
                let _ = restore_pre_apply_untracked(cwd, &pre_apply_untracked);
                rolled_back = rolled_back || reverse_ok;
            } else if cfg.snapshot_before {
                // Clean tree: HEAD is the only anchor.
                let head_ok = run_git_capture(cwd, &["checkout", "HEAD", "--", "."])
                    .await
                    .is_ok();
                let _ = restore_pre_apply_untracked(cwd, &pre_apply_untracked);
                rolled_back = reverse_ok || head_ok;
            } else {
                let _ = restore_pre_apply_untracked(cwd, &pre_apply_untracked);
                rolled_back = reverse_ok;
            }
            return Ok(PatchApplyOutcome {
                applied: !rolled_back,
                snapshot_commit,
                stat_output,
                rolled_back,
                verify_error: Some(verify_err),
            });
        }
    }

    Ok(PatchApplyOutcome {
        applied: true,
        snapshot_commit,
        stat_output,
        rolled_back: false,
        verify_error: None,
    })
}

/// Build shell-free `git apply --reverse` argv for undoing a patch while
/// rolling back a failed verification.
#[must_use]
pub fn reverse_apply_argv(patch_path: &Path, three_way: bool) -> (&'static str, Vec<String>) {
    let mut args = vec!["apply".to_owned(), "--reverse".to_owned()];
    if three_way {
        args.push("--3way".to_owned());
    }
    args.push(patch_path.to_string_lossy().into_owned());
    ("git", args)
}

/// Capture untracked (`??`) file contents from `git status --porcelain`.
///
/// Binary files are stored as raw bytes; unreadable paths are skipped.
fn parse_porcelain_untracked(cwd: &Path, status: &str) -> BTreeMap<PathBuf, Vec<u8>> {
    let mut map = BTreeMap::new();
    for line in status.lines() {
        let Some((xy, path)) = line.split_once(' ') else {
            continue;
        };
        if xy != "??" {
            continue;
        }
        let rel = path.trim();
        if rel.is_empty() || rel == "/" || rel.contains("..") {
            continue;
        }
        if let Ok(bytes) = std::fs::read(cwd.join(rel)) {
            map.insert(PathBuf::from(rel), bytes);
        }
    }
    map
}

/// Restore untracked files captured before apply.
///
/// Best-effort: paths that cannot be written keep the reverse-apply result.
/// Every captured path is reconsidered regardless of how the tracked tree
/// was restored, since untracked contents are invisible to `git checkout`.
fn restore_pre_apply_untracked(
    cwd: &Path,
    captured: &BTreeMap<PathBuf, Vec<u8>>,
) -> Result<(), String> {
    for (rel, bytes) in captured {
        let full = cwd.join(rel);
        if std::fs::read(&full).ok().as_deref() == Some(bytes.as_slice()) {
            continue;
        }
        if let Some(parent) = full.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        let _ = std::fs::write(&full, bytes);
    }
    Ok(())
}

/// Load persisted remote session state from `<state_dir>/sessions/remote_patch.json`.
///
/// Missing or unparseable files return the default session; state is
/// best-effort until a patch is received.
#[must_use]
pub fn load_session(state_dir: &Path) -> RemotePatchSession {
    let path = state_dir.join(SESSION_FILE_REL);
    std::fs::read_to_string(&path)
        .ok()
        .and_then(|raw| serde_json::from_str(&raw).ok())
        .unwrap_or_default()
}

/// Persist remote session state to `<state_dir>/sessions/remote_patch.json`.
///
/// Callers are expected to have resolved `state_dir` via
/// [`state_dir_for`] so a writable override is used when `<cwd>/.gamb`
/// is read-only.
///
/// # Errors
/// Returns an error if writing the session JSON file fails.
pub fn save_session(state_dir: &Path, session: &RemotePatchSession) -> Result<(), String> {
    static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

    let path = state_dir.join(SESSION_FILE_REL);
    let parent = path
        .parent()
        .ok_or_else(|| "session path has no parent directory".to_owned())?;
    std::fs::create_dir_all(parent).map_err(|e| format!("create sessions dir: {e}"))?;
    let body = serde_json::to_string_pretty(session)
        .map_err(|e| format!("serialize remote session: {e}"))?;
    let pid = std::process::id();
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp = parent.join(format!(".remote_patch.{pid}.{seq}.tmp"));
    std::fs::write(&tmp, body).map_err(|e| format!("write temp remote session: {e}"))?;
    std::fs::rename(&tmp, &path).map_err(|e| {
        let _ = std::fs::remove_file(&tmp);
        format!("rename remote session: {e}")
    })
}

/// Held cross-process lock representing one active tab slot on a CDP endpoint.
#[derive(Debug)]
pub struct CdpSlotGuard {
    file: std::fs::File,
    slot_index: usize,
    path: PathBuf,
}

impl CdpSlotGuard {
    /// Zero-based slot index acquired in the endpoint's lock pool.
    #[must_use]
    pub fn slot_index(&self) -> usize {
        self.slot_index
    }

    /// Filesystem path of the held lock file.
    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for CdpSlotGuard {
    fn drop(&mut self) {
        let _ = self.file.unlock();
    }
}

/// Resolve a writable directory for cross-process CDP tab slot locks.
#[must_use]
pub fn default_cdp_slots_dir() -> PathBuf {
    if let Ok(state_dir) = std::env::var("GAMB_STATE_DIR") {
        let trimmed = state_dir.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed).join("cdp-slots");
        }
    }
    if let Ok(runtime_dir) = std::env::var("XDG_RUNTIME_DIR") {
        let trimmed = runtime_dir.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed).join("gamb-cdp-slots");
        }
    }
    std::env::temp_dir().join("gamb-cdp-slots")
}

/// Acquire one cross-process tab slot for `endpoint` in the default slot pool.
///
/// # Errors
/// Returns an error if creating the lock directory fails or no slot frees up
/// before `timeout`.
pub async fn acquire_cdp_slot(
    endpoint: &str,
    max_slots: usize,
    timeout: Duration,
) -> Result<CdpSlotGuard, String> {
    let root = default_cdp_slots_dir();
    acquire_cdp_slot_in(&root, endpoint, max_slots, timeout).await
}

/// Acquire one cross-process tab slot for `endpoint` under `slots_root`.
///
/// # Errors
/// Returns an error if creating the lock directory fails or no slot frees up
/// before `timeout`.
pub async fn acquire_cdp_slot_in(
    slots_root: &Path,
    endpoint: &str,
    max_slots: usize,
    timeout: Duration,
) -> Result<CdpSlotGuard, String> {
    let limit = max_slots.clamp(1, 16);
    let endpoint_key = endpoint_hash(endpoint);
    let dir = slots_root.join(endpoint_key);
    std::fs::create_dir_all(&dir)
        .map_err(|e| format!("create CDP slot dir {}: {e}", dir.display()))?;

    let deadline = Instant::now() + timeout;
    loop {
        for slot in 0..limit {
            let path = dir.join(format!("slot-{slot}.lock"));
            let file = OpenOptions::new()
                .read(true)
                .write(true)
                .create(true)
                .truncate(false)
                .open(&path)
                .map_err(|e| format!("open CDP slot lock {}: {e}", path.display()))?;
            match file.try_lock() {
                Ok(()) => {
                    return Ok(CdpSlotGuard {
                        file,
                        slot_index: slot,
                        path,
                    });
                }
                Err(TryLockError::WouldBlock) => continue,
                Err(TryLockError::Error(e)) => {
                    return Err(format!("lock CDP slot {}: {e}", path.display()));
                }
            }
        }
        if Instant::now() >= deadline {
            return Err(format!(
                "timed out waiting for a free CDP tab slot on {endpoint} (max_concurrent_tabs={limit})"
            ));
        }
        tokio::time::sleep(Duration::from_millis(250)).await;
    }
}

fn endpoint_hash(endpoint: &str) -> String {
    let digest = Sha256::digest(endpoint.trim().as_bytes());
    let mut hex = String::with_capacity(12);
    for byte in &digest[..6] {
        let _ = write!(&mut hex, "{byte:02x}");
    }
    hex
}

async fn run_git_capture(cwd: &Path, args: &[&str]) -> Result<String, String> {
    let owned: Vec<String> = args.iter().map(|s| (*s).to_owned()).collect();
    run_argv_checked(cwd, "git", &owned).await
}

async fn run_argv_checked(cwd: &Path, program: &str, args: &[String]) -> Result<String, String> {
    let output = Command::new(program)
        .args(args)
        .current_dir(cwd)
        .output()
        .await
        .map_err(|e| format!("spawn `{program}`: {e}"))?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let stdout = String::from_utf8_lossy(&output.stdout);
        return Err(format!(
            "`{program} {}` exited {}: {}{}",
            args.join(" "),
            output.status,
            stderr.trim(),
            if stdout.trim().is_empty() {
                String::new()
            } else {
                format!(" | {}", stdout.trim())
            }
        ));
    }
    Ok(String::from_utf8_lossy(&output.stdout).into_owned())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn config_round_trips_without_clobbering_siblings() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("config.toml");
        std::fs::write(&path, "[runtime.pool]\norder = [\"local\"]\n").unwrap();

        let cfg = RemotePatchConfig {
            mode: PatchApplyMode::Auto,
            cdp_endpoint: "http://127.0.0.1:9333".to_owned(),
            verify_argv: vec!["cargo".to_owned(), "check".to_owned()],
            ..RemotePatchConfig::default()
        };
        cfg.save(&path).unwrap();

        let loaded = RemotePatchConfig::load(&path).unwrap();
        assert_eq!(loaded, cfg);

        let raw = std::fs::read_to_string(&path).unwrap();
        assert!(raw.contains("[runtime.pool]"));
    }

    #[test]
    fn extracts_fenced_and_raw_unified_patches() {
        let fenced = "Done!\n\n```diff\ndiff --git a/src/lib.rs b/src/lib.rs\n--- a/src/lib.rs\n+++ b/src/lib.rs\n@@ -1 +1 @@\n-old\n+new\n```\n";
        let patch = extract_unified_patch(fenced).expect("fenced diff");
        assert!(patch.starts_with("diff --git a/src/lib.rs b/src/lib.rs\n"));
        assert!(patch.contains("+new\n"));

        let raw = "Summary line\ndiff --git a/foo.txt b/foo.txt\n--- a/foo.txt\n+++ b/foo.txt\n@@ -1 +1 @@\n-a\n+b\n";
        let raw_patch = extract_unified_patch(raw).expect("raw diff");
        assert!(raw_patch.starts_with("diff --git a/foo.txt"));

        assert!(extract_unified_patch("No patch here.").is_none());
    }

    #[test]
    fn builds_prompt_with_repo_metadata() {
        let ctx = RepoContext {
            remote_name: "origin".to_owned(),
            remote_url: "https://github.com/rotkonetworks/gamb.git".to_owned(),
            branch: "main".to_owned(),
            head_sha: "deadbeef".to_owned(),
            is_dirty: false,
            dirty_diff: None,
        };
        let prompt = build_delegation_prompt("add cdp bridge", &ctx, false);
        assert!(prompt.contains("https://github.com/rotkonetworks/gamb.git"));
        assert!(prompt.contains("deadbeef"));
        assert!(prompt.contains("add cdp bridge"));
        assert!(prompt.contains("git apply --3way"));
    }

    #[test]
    fn builds_shell_free_git_apply_argv() {
        let path = Path::new("/tmp/test.patch");
        let (prog, args) = git_apply_check_argv(path, true);
        assert_eq!(prog, "git");
        assert_eq!(args, vec!["apply", "--check", "--3way", "/tmp/test.patch"]);
    }

    #[test]
    fn builds_fail_closed_quicnet_cdp_sidecar_spec() {
        let cfg = RemotePatchConfig {
            transport: BridgeTransport::QuicNet {
                peer_id: "desktopPeer01".to_owned(),
                addr: "100.64.0.2:4433".to_owned(),
                quic_bin: "quicnet".to_owned(),
                remote_program: "node".to_owned(),
                remote_script: "/home/tomek/gamb/sidecars/gemini-cdp-bridge/bridge.mjs".to_owned(),
            },
            ..RemotePatchConfig::default()
        };
        let spec = build_sidecar_spec(&cfg, Path::new("/tmp")).expect("valid quicnet spec");
        assert_eq!(spec.program, PathBuf::from("quicnet"));
        assert_eq!(
            spec.args,
            vec![
                "--peer",
                "desktopPeer01",
                "desktopPeer01@100.64.0.2:4433",
                "--",
                "node",
                "/home/tomek/gamb/sidecars/gemini-cdp-bridge/bridge.mjs",
            ]
        );

        let bad = RemotePatchConfig {
            transport: BridgeTransport::QuicNet {
                peer_id: "-bad".to_owned(),
                addr: "100.64.0.2:4433".to_owned(),
                quic_bin: "quicnet".to_owned(),
                remote_program: "node".to_owned(),
                remote_script: "bridge.mjs".to_owned(),
            },
            ..RemotePatchConfig::default()
        };
        assert!(build_sidecar_spec(&bad, Path::new("/tmp")).is_err());
    }

    #[test]
    fn project_config_merge_preserves_global_fields() {
        // A sparse project `[runtime.remote_patch]` (e.g. only a local
        // sidecar_script) must not reset global mode/verify/snapshot.
        let mut base = RemotePatchConfig {
            mode: PatchApplyMode::Auto,
            cdp_endpoint: "http://127.0.0.1:9222".to_owned(),
            sidecar_script: Some(PathBuf::from("/global/bridge.mjs")),
            verify_argv: vec!["cargo".to_owned(), "check".to_owned()],
            ..RemotePatchConfig::default()
        };
        let raw: toml::Value =
            toml::from_str("[runtime.remote_patch]\nsidecar_script = \"/project/bridge.mjs\"\n")
                .unwrap();
        base.merge_from_raw(
            raw.get("runtime")
                .and_then(|r| r.get("remote_patch"))
                .unwrap(),
        );
        assert_eq!(base.mode, PatchApplyMode::Auto);
        assert_eq!(base.cdp_endpoint, "http://127.0.0.1:9222");
        assert_eq!(base.verify_argv, vec!["cargo", "check"]);
        assert_eq!(
            base.sidecar_script.as_deref(),
            Some(Path::new("/project/bridge.mjs"))
        );
        assert!(base.snapshot_before && base.three_way);
    }

    #[test]
    fn builds_reverse_apply_argv() {
        let (prog, args) = reverse_apply_argv(Path::new("/tmp/test.patch"), true);
        assert_eq!(prog, "git");
        assert_eq!(
            args,
            vec!["apply", "--reverse", "--3way", "/tmp/test.patch"]
        );
        let (_, args) = reverse_apply_argv(Path::new("/tmp/test.patch"), false);
        assert_eq!(args, vec!["apply", "--reverse", "/tmp/test.patch"]);
    }

    #[test]
    fn parse_untracked_restores_missing_file_content() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("keep.txt"), b"keep me").unwrap();
        let cap = parse_porcelain_untracked(dir.path(), "?? keep.txt\n");
        assert_eq!(cap.len(), 1);
        std::fs::remove_file(dir.path().join("keep.txt")).unwrap();
        restore_pre_apply_untracked(dir.path(), &cap).unwrap();
        assert_eq!(
            std::fs::read(dir.path().join("keep.txt")).unwrap(),
            b"keep me"
        );
    }

    #[tokio::test]
    async fn apply_rolls_back_added_file_when_verify_fails() {
        let dir = tempfile::tempdir().unwrap();
        let cwd = dir.path();
        let git = |args: &[&str]| {
            std::process::Command::new("git")
                .args(args)
                .current_dir(cwd)
                .output()
                .unwrap()
        };
        assert!(git(&["init", "-q"]).status.success());
        assert!(git(&["config", "user.email", "t@t"]).status.success());
        assert!(git(&["config", "user.name", "t"]).status.success());
        std::fs::write(cwd.join("base.txt"), "base\n").unwrap();
        assert!(git(&["add", "."]).status.success());
        assert!(git(&["commit", "-qm", "init"]).status.success());

        // Patch adds `new.txt`; verify (`false`) must fail and roll back.
        let patch = "diff --git a/new.txt b/new.txt\nnew file mode 100644\n--- /dev/null\n+++ b/new.txt\n@@ -0,0 +1 @@\n+hello\n";
        let patch_path = cwd.join("change.patch");
        std::fs::write(&patch_path, patch).unwrap();

        let cfg = RemotePatchConfig {
            snapshot_before: true,
            three_way: false,
            verify_argv: vec!["false".to_owned()],
            ..RemotePatchConfig::default()
        };
        let outcome = apply_patch_file(cwd, &patch_path, &cfg, AgentMode::Build)
            .await
            .expect("apply+rollback should return outcome");
        assert!(outcome.verify_error.is_some());
        assert!(outcome.rolled_back);
        assert!(
            !cwd.join("new.txt").exists(),
            "added file must be removed on rollback"
        );
        assert_eq!(
            std::fs::read_to_string(cwd.join("base.txt")).unwrap(),
            "base\n"
        );
    }

    #[tokio::test]
    async fn apply_rolls_back_without_snapshot_when_verify_fails() {
        // No snapshot: reverse-apply alone must undo the patch.
        let dir = tempfile::tempdir().unwrap();
        let cwd = dir.path();
        let git = |args: &[&str]| {
            std::process::Command::new("git")
                .args(args)
                .current_dir(cwd)
                .output()
                .unwrap()
        };
        assert!(git(&["init", "-q"]).status.success());
        assert!(git(&["config", "user.email", "t@t"]).status.success());
        assert!(git(&["config", "user.name", "t"]).status.success());
        std::fs::write(cwd.join("base.txt"), "base\n").unwrap();
        assert!(git(&["add", "."]).status.success());
        assert!(git(&["commit", "-qm", "init"]).status.success());

        let patch = "diff --git a/base.txt b/base.txt\n--- a/base.txt\n+++ b/base.txt\n@@ -1 +1 @@\n-base\n+changed\n";
        let patch_path = cwd.join("change.patch");
        std::fs::write(&patch_path, patch).unwrap();

        let cfg = RemotePatchConfig {
            snapshot_before: false,
            three_way: false,
            verify_argv: vec!["false".to_owned()],
            ..RemotePatchConfig::default()
        };
        let outcome = apply_patch_file(cwd, &patch_path, &cfg, AgentMode::Build)
            .await
            .expect("apply+rollback should return outcome");
        assert!(outcome.verify_error.is_some());
        assert!(outcome.rolled_back);
        assert_eq!(
            std::fs::read_to_string(cwd.join("base.txt")).unwrap(),
            "base\n"
        );
    }

    #[test]
    fn repair_hunk_headers_fixes_overstated_counts() {
        // The exact malformed hunk from the live README diff run: header
        // promises 5/5 but the body has only 4 lines (3 context + 1 add).
        let patch = "diff --git a/README.md b/README.md\n--- a/README.md\n+++ b/README.md\n@@ -38,5 +38,5 @@\n context\n context\n context\n+fixed\n";
        let repaired = repair_hunk_headers(patch).expect("bad counts must be repaired");
        assert!(repaired.contains("@@ -38,3 +38,4 @@"), "{repaired}");
        // Body lines are never added or removed.
        assert_eq!(repaired.lines().count(), patch.lines().count());
        assert!(repaired.contains("+fixed"));
    }

    #[test]
    fn repair_hunk_headers_leaves_consistent_patch_alone() {
        let patch =
            "diff --git a/x.txt b/x.txt\n--- a/x.txt\n+++ b/x.txt\n@@ -1 +1 @@\n-old\n+new\n";
        assert!(repair_hunk_headers(patch).is_none());
        assert!(repair_hunk_headers("not a patch at all").is_none());
    }

    #[test]
    fn state_dir_for_prefers_env_then_config_then_cwd() {
        let cwd = Path::new("/repo");
        let mut cfg = RemotePatchConfig::default();
        assert_eq!(state_dir_for(cwd, &cfg), Path::new("/repo/.gamb"));

        cfg.state_dir = Some(PathBuf::from("/cfg/state"));
        assert_eq!(state_dir_for(cwd, &cfg), Path::new("/cfg/state"));

        std::env::set_var(crate::constants::envkey::STATE_DIR, "/env/state");
        assert_eq!(state_dir_for(cwd, &cfg), Path::new("/env/state"));
        std::env::remove_var(crate::constants::envkey::STATE_DIR);
        assert_eq!(state_dir_for(cwd, &cfg), Path::new("/cfg/state"));
    }

    #[tokio::test]
    async fn verify_patch_file_repaired_salvages_bad_counts() {
        let dir = tempfile::tempdir().unwrap();
        let cwd = dir.path();
        let git = |args: &[&str]| {
            std::process::Command::new("git")
                .args(args)
                .current_dir(cwd)
                .output()
                .unwrap()
        };
        assert!(git(&["init", "-q"]).status.success());
        assert!(git(&["config", "user.email", "t@t"]).status.success());
        assert!(git(&["config", "user.name", "t"]).status.success());
        std::fs::write(cwd.join("base.txt"), "one\ntwo\n").unwrap();
        assert!(git(&["add", "."]).status.success());
        assert!(git(&["commit", "-qm", "init"]).status.success());

        // Header declares 2/2 but body is 2 context + 1 add (needs 2/3).
        let patch = "diff --git a/base.txt b/base.txt\n--- a/base.txt\n+++ b/base.txt\n@@ -1,2 +1,2 @@\n one\n+fixed\n two\n";
        let patch_path = cwd.join("bad.patch");
        std::fs::write(&patch_path, patch).unwrap();
        assert!(verify_patch_file(cwd, &patch_path, false).await.is_err());

        let (stat, repaired) = verify_patch_file_repaired(cwd, &patch_path, false)
            .await
            .expect("repaired patch should verify");
        assert!(!stat.is_empty());
        let repaired = repaired.expect("repair should be reported");
        assert!(repaired.contains("@@ -1,2 +1,3 @@"), "{repaired}");
        assert!(
            !cwd.join("bad.repaired.patch").exists(),
            "temp file should be cleaned up"
        );
    }

    #[test]
    fn bridge_request_and_config_default_new_tab_true() {
        let cfg = RemotePatchConfig::default();
        assert!(cfg.new_tab);
        assert_eq!(cfg.max_concurrent_tabs, 4);

        let raw = r#"{"cdp_endpoint":"http://127.0.0.1:9222","target_url":"https://example.com","conversation_url":null,"prompt":"hi","timeout_secs":30,"selectors_path":null}"#;
        let req: BridgeRequest = serde_json::from_str(raw).unwrap();
        assert!(req.new_tab);
    }

    #[test]
    fn save_patch_artifact_named_is_collision_safe_and_sanitized() {
        let dir = tempfile::tempdir().unwrap();
        let p1 = save_patch_artifact_named(dir.path(), "Task 1 / Foo!", "diff 1").unwrap();
        let p2 = save_patch_artifact_named(dir.path(), "Task 1 / Foo!", "diff 2").unwrap();
        assert_ne!(p1, p2);
        let name1 = p1.file_name().unwrap().to_str().unwrap();
        let pid_seg = format!("-{}-", std::process::id());
        assert!(name1.starts_with("task-1---foo-"), "{name1}");
        assert!(name1.contains(&pid_seg), "{name1}");
        assert_eq!(std::fs::read_to_string(&p1).unwrap(), "diff 1");
        assert_eq!(std::fs::read_to_string(&p2).unwrap(), "diff 2");
    }

    #[test]
    fn save_session_writes_atomically_without_leaving_temp_files() {
        let dir = tempfile::tempdir().unwrap();
        let session = RemotePatchSession {
            conversation_url: Some("https://gemini.google.com/u/0/app/abc".to_owned()),
            last_patch_path: Some(dir.path().join("patches/one.patch")),
        };
        save_session(dir.path(), &session).unwrap();
        let loaded = load_session(dir.path());
        assert_eq!(loaded, session);
        let entries: Vec<_> = std::fs::read_dir(dir.path().join("sessions"))
            .unwrap()
            .map(|e| e.unwrap().file_name().into_string().unwrap())
            .collect();
        assert_eq!(entries, vec!["remote_patch.json"]);
    }

    #[tokio::test]
    async fn cdp_slot_pool_limits_concurrency_and_releases_on_drop() {
        let dir = tempfile::tempdir().unwrap();
        let ep1 = "http://127.0.0.1:9222";
        let ep2 = "http://127.0.0.1:9223";

        let s1 = acquire_cdp_slot_in(dir.path(), ep1, 2, Duration::from_millis(200))
            .await
            .unwrap();
        let s2 = acquire_cdp_slot_in(dir.path(), ep1, 2, Duration::from_millis(200))
            .await
            .unwrap();
        assert_ne!(s1.slot_index(), s2.slot_index());

        let blocked = acquire_cdp_slot_in(dir.path(), ep1, 2, Duration::from_millis(100)).await;
        assert!(blocked.is_err());

        // Different endpoint uses its own independent slot pool.
        let other = acquire_cdp_slot_in(dir.path(), ep2, 1, Duration::from_millis(200))
            .await
            .unwrap();
        assert_eq!(other.slot_index(), 0);

        let freed_idx = s1.slot_index();
        drop(s1);
        let s3 = acquire_cdp_slot_in(dir.path(), ep1, 2, Duration::from_millis(200))
            .await
            .unwrap();
        assert_eq!(s3.slot_index(), freed_idx);
        drop(s2);
        drop(s3);
        drop(other);
    }
}
