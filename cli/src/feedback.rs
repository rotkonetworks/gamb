//! Thin client-side feedback sender (`gamb feedback` and TUI `/feedback`).
//!
//! Redacts obvious secrets before transmission and posts a single JSON payload
//! to `TIK_URL` / `GAMB_TICKET_URL` / `[runtime.tickets].endpoint`. When no
//! remote endpoint is configured, appends the redacted report to
//! `$GAMB_HOME/feedback-outbox.jsonl` so feedback still works offline.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use anyhow::{bail, ensure, Context, Result};
use clap::ValueEnum;
use sakanacode_core::project_config::{global_config_dir_for_write, TicketsConfig};
use serde::Serialize;
use serde_json::{json, Value};

use crate::spawn::ClientSettings;

const FEEDBACK_TIMEOUT: Duration = Duration::from_secs(15);
const OUTBOX_FILE: &str = "feedback-outbox.jsonl";
const SECRET_PREFIXES: &[&str] = &[
    "sk-or-v1-",
    "sk-ant-",
    "sk-proj-",
    "sk-",
    "AIza",
    "ghp_",
    "gho_",
    "ghu_",
    "ghs_",
    "ghr_",
    "github_pat_",
    "xoxb-",
    "xoxp-",
    "AKIA",
];

/// Feedback category sent to `tikd`.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize, ValueEnum)]
#[serde(rename_all = "lowercase")]
pub enum FeedbackKind {
    Bug,
    Feature,
    Perf,
    Security,
    Ux,
    #[default]
    Feedback,
}

/// Feedback severity sent to `tikd`.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize, ValueEnum)]
#[serde(rename_all = "lowercase")]
pub enum FeedbackSeverity {
    Low,
    #[default]
    Medium,
    High,
    Critical,
}

/// Outcome returned from [`submit_feedback`].
#[derive(Clone, Debug)]
pub struct FeedbackOutcome {
    pub id: String,
    pub status: String,
    pub deduplicated: bool,
    pub duplicate_count: u64,
    /// Set when no remote endpoint is configured and the item was queued locally.
    pub saved_local: Option<PathBuf>,
}

/// Optional parameters for [`submit_feedback`].
#[derive(Clone, Debug, Default)]
pub struct FeedbackOptions<'a> {
    pub kind: FeedbackKind,
    pub severity: FeedbackSeverity,
    pub app: Option<&'a str>,
    pub repo: Option<&'a str>,
    pub repro: Option<&'a str>,
    pub contact: Option<&'a str>,
    pub no_diagnostics: bool,
    pub server: Option<&'a str>,
    pub app_token: Option<&'a str>,
}

/// Redact common API keys and `Bearer` tokens without pulling in the `regex` crate.
pub fn redact_secrets(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut i = 0;
    while i < input.len() {
        let rest = &input[i..];

        if let Some(after_bearer) = rest.strip_prefix("Bearer ") {
            let tok_len = after_bearer
                .bytes()
                .take_while(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-' | b'+'))
                .count();
            if tok_len >= 12 {
                out.push_str("[REDACTED]");
                i += "Bearer ".len() + tok_len;
                continue;
            }
        }

        let mut matched_prefix = false;
        for prefix in SECRET_PREFIXES {
            if let Some(after) = rest.strip_prefix(prefix) {
                let tail_len = after
                    .bytes()
                    .take_while(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-'))
                    .count();
                if tail_len >= 12 {
                    out.push_str("[REDACTED]");
                    i += prefix.len() + tail_len;
                    matched_prefix = true;
                    break;
                }
            }
        }
        if matched_prefix {
            continue;
        }

        if let Some(ch) = rest.chars().next() {
            out.push(ch);
            i += ch.len_utf8();
        } else {
            break;
        }
    }
    out
}

/// Collect minimal non-sensitive runtime diagnostics for bug triage.
pub fn collect_diagnostics(settings: &ClientSettings, cwd: &Path) -> Value {
    let branch = git_output(cwd, &["rev-parse", "--abbrev-ref", "HEAD"]);
    let dirty = git_output(cwd, &["status", "--porcelain"]).map(|s| !s.is_empty());
    json!({
        "gamb_version": crate::update::VERSION,
        "os": std::env::consts::OS,
        "arch": std::env::consts::ARCH,
        "provider": settings.provider,
        "model": settings.model,
        "effort": settings.effort,
        "pool": settings.pool,
        "git_branch": branch,
        "git_dirty": dirty,
    })
}

/// Submit a redacted feedback report to `tikd`, or queue locally if offline.
pub async fn submit_feedback(
    message: &str,
    opts: FeedbackOptions<'_>,
    client_settings: &ClientSettings,
    cwd: &Path,
) -> Result<FeedbackOutcome> {
    let trimmed = message.trim();
    ensure!(!trimmed.is_empty(), "feedback message must not be empty");

    let cfg = TicketsConfig::load_global();
    let app = opts
        .app
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .or(cfg.app)
        .unwrap_or_else(|| "gamb".to_owned());

    let endpoint = resolve_env_or_cfg(opts.server, &["TIK_URL", "GAMB_TICKET_URL"], cfg.endpoint);
    let app_token = resolve_env_or_cfg(
        opts.app_token,
        &["TIK_APP_TOKEN", "GAMB_TICKET_APP_TOKEN"],
        cfg.app_token,
    );

    let (raw_title, raw_body) = split_title_body(trimmed);
    let title = redact_secrets(&raw_title);
    let body = redact_secrets(&raw_body);
    let repro = opts
        .repro
        .map(|s| redact_secrets(s.trim()))
        .filter(|s| !s.is_empty());
    let contact = opts
        .contact
        .map(|s| redact_secrets(s.trim()))
        .filter(|s| !s.is_empty());
    let diagnostics = if opts.no_diagnostics {
        json!({})
    } else {
        collect_diagnostics(client_settings, cwd)
    };

    let payload = json!({
        "app": app,
        "repo": opts.repo.map(str::trim).filter(|s| !s.is_empty()),
        "app_version": crate::update::VERSION,
        "kind": opts.kind,
        "severity": opts.severity,
        "title": title,
        "body": body,
        "repro": repro,
        "diagnostics": diagnostics,
        "contact": contact,
    });

    let Some(base_url) = endpoint else {
        return save_local_outbox(&payload);
    };

    let url = format!("{}/v1/tickets", base_url.trim_end_matches('/'));
    let bytes = serde_json::to_vec(&payload).context("serialize feedback payload")?;
    let http = reqwest::Client::builder()
        .timeout(FEEDBACK_TIMEOUT)
        .build()
        .context("build feedback HTTP client")?;
    let mut req = http
        .post(&url)
        .header("content-type", "application/json")
        .body(bytes);
    if let Some(tok) = app_token {
        req = req.header("X-App-Token", tok);
    }
    let resp = req
        .send()
        .await
        .with_context(|| format!("send feedback to {url}"))?;
    let status = resp.status();
    let text = resp.text().await.unwrap_or_default();
    if !status.is_success() {
        bail!("feedback server returned HTTP {status}: {}", text.trim());
    }
    let parsed: Value =
        serde_json::from_str(&text).with_context(|| format!("parse response from {url}"))?;
    Ok(FeedbackOutcome {
        id: parsed["id"].as_str().unwrap_or("unknown").to_owned(),
        status: parsed["status"].as_str().unwrap_or("open").to_owned(),
        deduplicated: parsed["deduplicated"].as_bool().unwrap_or(false),
        duplicate_count: parsed["duplicate_count"].as_u64().unwrap_or(0),
        saved_local: None,
    })
}

/// CLI handler for `gamb feedback ...`.
#[allow(clippy::too_many_arguments)]
pub async fn run_feedback(
    message: &str,
    kind: FeedbackKind,
    severity: FeedbackSeverity,
    app: Option<&str>,
    repo: Option<&str>,
    repro: Option<&str>,
    contact: Option<&str>,
    no_diagnostics: bool,
    server: Option<&str>,
    app_token: Option<&str>,
    client_settings: &ClientSettings,
    cwd: &Path,
    as_json: bool,
) -> Result<()> {
    let outcome = submit_feedback(
        message,
        FeedbackOptions {
            kind,
            severity,
            app,
            repo,
            repro,
            contact,
            no_diagnostics,
            server,
            app_token,
        },
        client_settings,
        cwd,
    )
    .await?;

    if as_json {
        println!(
            "{}",
            serde_json::to_string_pretty(&json!({
                "id": outcome.id,
                "status": outcome.status,
                "deduplicated": outcome.deduplicated,
                "duplicate_count": outcome.duplicate_count,
                "saved_local": outcome.saved_local.as_ref().map(|p| p.display().to_string()),
            }))?
        );
    } else if let Some(path) = outcome.saved_local {
        println!(
            "Feedback saved offline: {} -> {} (set TIK_URL to submit remotely)",
            outcome.id,
            path.display()
        );
    } else if outcome.deduplicated {
        println!(
            "Feedback recorded (duplicate #{} of {} — status: {})",
            outcome.duplicate_count, outcome.id, outcome.status
        );
    } else {
        println!("Feedback submitted: {} (status: {})", outcome.id, outcome.status);
    }
    Ok(())
}

fn resolve_env_or_cfg(
    flag: Option<&str>,
    env_names: &[&str],
    cfg_val: Option<String>,
) -> Option<String> {
    if let Some(v) = flag.map(str::trim).filter(|s| !s.is_empty()) {
        return Some(v.to_owned());
    }
    for name in env_names {
        if let Ok(v) = std::env::var(name) {
            let trimmed = v.trim();
            if !trimmed.is_empty() {
                return Some(trimmed.to_owned());
            }
        }
    }
    cfg_val.map(|s| s.trim().to_owned()).filter(|s| !s.is_empty())
}

fn save_local_outbox(payload: &Value) -> Result<FeedbackOutcome> {
    let dir = global_config_dir_for_write().context("resolve GAMB_HOME for offline outbox")?;
    std::fs::create_dir_all(&dir)
        .with_context(|| format!("create feedback dir {}", dir.display()))?;
    let path = dir.join(OUTBOX_FILE);
    let ts_ms = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64;
    let id = format!("local_{ts_ms}");

    let mut entry = payload.clone();
    if let Some(obj) = entry.as_object_mut() {
        obj.insert("id".to_owned(), Value::String(id.clone()));
        obj.insert("created_ms".to_owned(), Value::Number(ts_ms.into()));
    }
    let mut line = serde_json::to_string(&entry)?;
    line.push('\n');

    let mut file = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&path)
        .with_context(|| format!("open {}", path.display()))?;
    file.write_all(line.as_bytes())
        .with_context(|| format!("write {}", path.display()))?;

    Ok(FeedbackOutcome {
        id,
        status: "queued_offline".to_owned(),
        deduplicated: false,
        duplicate_count: 0,
        saved_local: Some(path),
    })
}

fn split_title_body(message: &str) -> (String, String) {
    if let Some((first, rest)) = message.split_once('\n') {
        (first.trim().to_owned(), rest.trim().to_owned())
    } else if message.chars().count() <= 100 {
        (message.to_owned(), String::new())
    } else {
        let title: String = message.chars().take(100).collect();
        (title, message.to_owned())
    }
}

fn git_output(dir: &Path, args: &[&str]) -> Option<String> {
    let out = std::process::Command::new("git")
        .current_dir(dir)
        .args(args)
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let s = String::from_utf8_lossy(&out.stdout).trim().to_owned();
    (!s.is_empty()).then_some(s)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn redacts_common_secret_prefixes_and_bearer_tokens() {
        let raw = "openai=sk-1234567890abcdef ant=sk-ant-1234567890abcdef \
                   or=sk-or-v1-1234567890abcdef gem=AIzaSyA1234567890abcdef \
                   gh=ghp_1234567890abcdef Bearer eyJhbGciOiJIUzI1NiJ9.payload";
        let scrubbed = redact_secrets(raw);
        for leaked in [
            "sk-1234567890",
            "sk-ant-1234567890",
            "sk-or-v1-1234567890",
            "AIzaSyA1234567890",
            "ghp_1234567890",
            "eyJhbGciOiJIUzI1NiJ9",
        ] {
            assert!(!scrubbed.contains(leaked), "leaked {leaked} in {scrubbed}");
        }
        assert!(scrubbed.contains("[REDACTED]"));
        assert_eq!(redact_secrets("normal task-description"), "normal task-description");
    }

    #[test]
    fn split_title_body_preserves_multiline_and_caps_single_line() {
        assert_eq!(
            split_title_body("short note"),
            ("short note".to_owned(), String::new())
        );
        assert_eq!(
            split_title_body("first\nsecond\nthird"),
            ("first".to_owned(), "second\nthird".to_owned())
        );
        let long = "x".repeat(120);
        let (title, body) = split_title_body(&long);
        assert_eq!(title.chars().count(), 100);
        assert_eq!(body, long);
    }
}
