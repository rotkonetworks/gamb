//! Per-provider `gamb login` and `gamb logout` flows.
//!
//! Each provider stores its key in an isolated vault namespace
//! (`provider/<id>/api_key`) via `sakanacode_core::credentials`, so logging
//! into one provider never overwrites or leaks into another.

use std::io::{self, BufRead, IsTerminal, Write};

use anyhow::{bail, Context as _, Result};
use sakanacode_core::credentials;
use sakanacode_core::login::{self, BrowserLogin};
use sakanacode_core::providers::{self, Provider};

use crate::promotion_credit::PromotionCredit;

/// Resolve common shorthand aliases to canonical provider ids.
pub fn resolve_alias(raw: &str) -> &str {
    sakanacode_core::providers::resolve_provider_alias(raw)
}

fn display_label(p: &Provider) -> &str {
    p.display_name.as_deref().unwrap_or(&p.id)
}

fn remote_providers() -> Vec<Provider> {
    providers::all()
        .into_iter()
        .filter(|p| !p.is_loopback())
        .collect()
}

fn method_hint(p: &Provider) -> &'static str {
    if p.openrouter_console_url().is_some() {
        "browser PKCE"
    } else if p.sakana_console_url().is_some() {
        "browser"
    } else {
        "API key"
    }
}

fn picker_hint(p: &Provider) -> &'static str {
    if p.openrouter_console_url().is_some() {
        "1-click browser PKCE"
    } else if p.id.eq_ignore_ascii_case("venice") {
        "API key / ZEC topup"
    } else if p.sakana_console_url().is_some() {
        "browser"
    } else {
        "API key"
    }
}

fn auth_state(p: &Provider) -> String {
    if p.api_key_from_env().is_some() {
        let var = p.api_key_env_name().unwrap_or("env");
        format!("[env {var}]")
    } else if credentials::load_provider_api_key(&p.id).is_some() {
        "[vault]".to_owned()
    } else {
        "[not set]".to_owned()
    }
}

fn has_command(name: &str) -> bool {
    let Some(path) = std::env::var_os("PATH") else {
        return false;
    };
    std::env::split_paths(&path).any(|dir| {
        let candidate = dir.join(name);
        candidate.is_file()
    })
}

/// Print authentication status for every non-loopback provider.
pub fn print_status() {
    let remotes = remote_providers();
    println!("Provider login status:");
    for p in &remotes {
        println!(
            "  {:<12} {:<16} {:<24} ({})",
            p.id,
            display_label(p),
            auth_state(p),
            method_hint(p)
        );
    }
    if has_command("agy") {
        println!();
        println!("Google Antigravity CLI detected — run: gamb --engine agy");
    }
}

fn lookup_provider(raw: &str) -> Result<Provider> {
    let canonical = resolve_alias(raw);
    providers::by_id(canonical).with_context(|| {
        let known: Vec<String> = remote_providers().into_iter().map(|p| p.id).collect();
        format!(
            "unknown provider `{raw}` (known: {})",
            known.join(", ")
        )
    })
}

fn pick_provider_interactive(remotes: &[Provider]) -> Result<Provider> {
    eprintln!("Choose a provider to sign in:");
    for (idx, p) in remotes.iter().enumerate() {
        let connected = if p.api_key_from_env().is_some()
            || credentials::load_provider_api_key(&p.id).is_some()
        {
            " [connected]"
        } else {
            ""
        };
        eprintln!(
            "  {}. {} ({}){}",
            idx + 1,
            display_label(p),
            picker_hint(p),
            connected
        );
    }
    eprint!("Select number or provider id: ");
    io::stderr().flush().ok();

    let mut line = String::new();
    io::stdin()
        .lock()
        .read_line(&mut line)
        .context("read provider selection")?;
    let trimmed = line.trim();
    if trimmed.is_empty() {
        bail!("no provider selected");
    }
    if let Ok(num) = trimmed.parse::<usize>() {
        if let Some(chosen) = num.checked_sub(1).and_then(|i| remotes.get(i)) {
            return Ok(chosen.clone());
        }
        bail!("selection `{trimmed}` out of range (1..={})", remotes.len());
    }
    lookup_provider(trimmed)
}

fn resolve_login_target(
    positional: Option<&str>,
    flag_provider: Option<&str>,
) -> Result<Provider> {
    if let Some(raw) = positional.or(flag_provider) {
        return lookup_provider(raw);
    }
    if io::stdin().is_terminal() {
        let remotes = remote_providers();
        if remotes.is_empty() {
            bail!("no remote providers configured");
        }
        return pick_provider_interactive(&remotes);
    }
    Ok(providers::active().clone())
}

/// Run `gamb login [provider] [url] [--manual] [--browser] [--status]`.
pub async fn run_login(
    positional: Option<&str>,
    url_arg: Option<&str>,
    flag_provider: Option<&str>,
    manual: bool,
    browser: bool,
    status: bool,
    browser_unavailable: bool,
) -> Result<()> {
    if status {
        print_status();
        return Ok(());
    }

    if let Some(raw) = positional.or(flag_provider) {
        let lower = raw.trim().to_ascii_lowercase();
        if lower == "tee" || lower == "enclave" {
            return login_tee(url_arg).await;
        }
    }

    let p = resolve_login_target(positional, flag_provider)?;
    if p.is_loopback() {
        println!(
            "{} ({}) is a local endpoint — no API key required.",
            display_label(&p),
            p.resolved_base_url()
        );
        return Ok(());
    }

    // 1. OpenRouter 1-click browser PKCE flow.
    if let Some(console) = p.openrouter_console_url() {
        if !manual {
            let key = login::openrouter_pkce_login(console, !browser_unavailable || browser).await?;
            let store = credentials::store_provider_api_key(&p.id, &key)?;
            print_success(&p, &store);
            return Ok(());
        }
    }

    // 2. Sakana browser callback flow.
    if let Some(console) = p.sakana_console_url() {
        if !manual && (!browser_unavailable || browser) {
            let session = BrowserLogin::start(&console)
                .await
                .context("start Sakana browser login")?;
            eprintln!("Opening browser to complete login:\n\n  {}\n", session.url);
            eprintln!(
                "(If the browser does not open, copy the URL above. Stuck? Try `gamb login {} --manual`.)",
                p.id
            );
            login::open_browser(&session.url);
            let callback = session.finish().await.context("wait for browser login callback")?;
            let store = credentials::store_provider_api_key(&p.id, &callback.api_key)?;
            print_success(&p, &store);
            if let Some(credit) = PromotionCredit::from_callback(&callback.extra) {
                eprintln!("{}", credit.grant_message(&jiff::tz::TimeZone::system()));
            }
            return Ok(());
        }
    }

    // 3. API-key flow (or explicit `--manual` / headless fallback).
    if let Some(url) = p.api_key_url.as_deref() {
        eprintln!("Get an API key for {} at:\n\n  {url}\n", display_label(&p));
        if browser && !browser_unavailable {
            login::open_browser(url);
        }
    } else if let Some(console) = p.sakana_console_url() {
        eprintln!(
            "Open this URL in a browser, sign in, then paste the API key below:\n\n  {console}/cli-auth?manual=1\n"
        );
        if browser && !browser_unavailable {
            login::open_browser(&format!("{console}/cli-auth?manual=1"));
        }
    }

    let raw_key = read_secret_line(&format!("{} API key: ", display_label(&p)))?;
    let key = raw_key.trim();
    if key.is_empty() {
        bail!("empty API key is not allowed");
    }
    let store = credentials::store_provider_api_key(&p.id, key)?;
    print_success(&p, &store);
    Ok(())
}

/// Normalize a Rotko TEE enclave origin URL (`https://...`, no trailing slash).
pub fn normalize_tee_url(raw: &str) -> Result<String> {
    let trimmed = raw.trim().trim_end_matches('/');
    if trimmed.is_empty() {
        bail!("enclave URL is required (e.g. gamb login tee https://<id>.tee.rotko.net)");
    }
    let url = if trimmed.contains("://") {
        trimmed.to_owned()
    } else {
        format!("https://{trimmed}")
    };
    let is_loopback_http = url.starts_with("http://127.0.0.1")
        || url.starts_with("http://localhost")
        || url.starts_with("http://[::1]");
    if !url.starts_with("https://") && !is_loopback_http {
        bail!("refusing non-HTTPS enclave URL `{url}`");
    }
    Ok(url)
}

/// Upsert the 4 TEE-proxied provider entries into a `providers.json` document,
/// preserving any existing user providers.
pub fn upsert_tee_providers_json(existing: Option<&str>, base_url: &str) -> Result<String> {
    let base = base_url.trim_end_matches('/');
    let mut root: serde_json::Value = existing
        .and_then(|s| serde_json::from_str(s).ok())
        .unwrap_or_else(|| serde_json::json!({ "providers": [] }));
    if !root.get("providers").is_some_and(serde_json::Value::is_array) {
        root["providers"] = serde_json::json!([]);
    }
    let arr = root["providers"]
        .as_array_mut()
        .expect("providers array ensured");

    let defs = [
        ("tee-openrouter", "TEE OpenRouter", "openrouter", "chat_completions"),
        ("tee-anthropic", "TEE Anthropic", "anthropic", "anthropic_messages"),
        ("tee-openai", "TEE OpenAI", "openai", "responses"),
        ("tee-venice", "TEE Venice AI", "venice", "chat_completions"),
    ];
    for (id, display_name, secret_name, wire_api) in defs {
        let entry = serde_json::json!({
            "id": id,
            "display_name": display_name,
            "base_url": format!("{base}/proxy/{secret_name}"),
            "wire_api": wire_api,
            "reasoning_efforts": ["low", "medium", "high", "xhigh"],
            "model_list": { "method": "models_api" }
        });
        if let Some(slot) = arr
            .iter_mut()
            .find(|v| v.get("id").and_then(serde_json::Value::as_str) == Some(id))
        {
            *slot = entry;
        } else {
            arr.push(entry);
        }
    }
    serde_json::to_string_pretty(&root).context("serialize providers.json")
}

async fn login_tee(url_arg: Option<&str>) -> Result<()> {
    let raw_url = if let Some(u) = url_arg {
        u.to_owned()
    } else if io::stdin().is_terminal() {
        eprint!("Rotko TEE enclave URL (e.g. https://5cdd9ad6.tee.rotko.net): ");
        io::stderr().flush().ok();
        let mut line = String::new();
        io::stdin()
            .lock()
            .read_line(&mut line)
            .context("read enclave URL")?;
        line
    } else {
        bail!("enclave URL required: gamb login tee https://<id>.tee.rotko.net");
    };
    let origin = normalize_tee_url(&raw_url)?;
    let attest_url = format!("{origin}/.well-known/attestation");
    eprintln!("Checking hardware attestation at {attest_url} ...");

    let http = reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(15))
        .build()
        .context("build HTTP client")?;
    let resp = http
        .get(&attest_url)
        .send()
        .await
        .with_context(|| format!("fetch attestation from {attest_url}"))?;
    let status = resp.status();
    let body_text = resp.text().await.context("read attestation response")?;
    if !status.is_success() {
        bail!("attestation endpoint returned HTTP {status}");
    }
    let att: serde_json::Value =
        serde_json::from_str(&body_text).context("parse attestation JSON")?;
    let tee_kind = att.get("tee").and_then(serde_json::Value::as_str).unwrap_or("");
    if tee_kind != "amd-sev-snp" {
        bail!("refusing enclave: expected tee=\"amd-sev-snp\", got {tee_kind:?}");
    }

    let processor = att.get("processor").and_then(serde_json::Value::as_str).unwrap_or("unknown");
    let release = att
        .get("release")
        .and_then(|r| r.get("version"))
        .and_then(serde_json::Value::as_str)
        .unwrap_or("unknown");
    let roothash = att
        .get("dm_verity")
        .and_then(|d| d.get("roothash"))
        .and_then(serde_json::Value::as_str)
        .unwrap_or("none");
    let tls_sha = att
        .get("tls_cert_sha256")
        .and_then(serde_json::Value::as_str)
        .unwrap_or("none");
    let claimed = att
        .get("claimed")
        .and_then(serde_json::Value::as_bool)
        .unwrap_or(false);

    eprintln!("Enclave attested (AMD SEV-SNP):");
    eprintln!("  processor  {processor}");
    eprintln!("  release    {release}");
    eprintln!("  dm-verity  {roothash}");
    eprintln!("  tls sha256 {tls_sha}");
    eprintln!("  claimed    {claimed}");
    eprintln!();
    eprintln!("Paste your scoped zallow_... agent token from {origin} (no raw API keys stored locally).");

    let raw_tok = read_secret_line("Enclave zallow_ token: ")?;
    let tok = raw_tok.trim();
    if tok.is_empty() {
        bail!("empty token is not allowed");
    }

    let mut last_store = None;
    for id in ["tee-openrouter", "tee-anthropic", "tee-openai", "tee-venice"] {
        last_store = Some(credentials::store_provider_api_key(id, tok)?);
    }

    let cfg_dir = sakanacode_core::project_config::global_config_dir_for_write()
        .context("no home directory for providers.json")?;
    std::fs::create_dir_all(&cfg_dir).context("create gamb config directory")?;
    let providers_path = cfg_dir.join("providers.json");
    let existing = std::fs::read_to_string(&providers_path).ok();
    let updated = upsert_tee_providers_json(existing.as_deref(), &origin)?;
    std::fs::write(&providers_path, format!("{updated}\n"))
        .with_context(|| format!("write {}", providers_path.display()))?;

    if let Some(store) = last_store {
        eprintln!("TEE proxy connected. Token saved to {store}.");
    }
    eprintln!("Updated {}.", providers_path.display());
    eprintln!("Run with zero raw keys on disk:");
    eprintln!("  gamb --provider tee-openrouter");
    eprintln!("  gamb --provider tee-anthropic");
    eprintln!("  gamb --provider tee-openai");
    eprintln!("  gamb --provider tee-venice");
    Ok(())
}

fn print_success(p: &Provider, store: &credentials::KeyStore) {
    let _ = crate::prefs::save_provider(&p.id);
    eprintln!(
        "Logged in to {}. Key saved to {store}.",
        display_label(p)
    );
    eprintln!("Run: gamb (default provider set to {})", p.id);
    if p.id.eq_ignore_ascii_case("venice") || p.id.eq_ignore_ascii_case("openrouter") {
        eprintln!("Top up with ZEC: gamb topup {} --zec", p.id);
    }
}

/// Run `gamb logout [provider] [--all]`.
pub fn run_logout(
    positional: Option<&str>,
    flag_provider: Option<&str>,
    all: bool,
) -> Result<()> {
    if all {
        let mut removed = Vec::new();
        for p in remote_providers() {
            if credentials::delete_provider_api_key(&p.id)? {
                removed.push(p.id);
            }
        }
        if credentials::delete_api_key()? && !removed.iter().any(|id| id == "sakana") {
            removed.push("system (legacy)".to_owned());
        }
        if removed.is_empty() {
            eprintln!("No stored provider keys found.");
        } else {
            eprintln!("Removed stored keys for: {}", removed.join(", "));
        }
        return Ok(());
    }

    if let Some(raw) = positional.or(flag_provider) {
        let p = lookup_provider(raw)?;
        if credentials::delete_provider_api_key(&p.id)? {
            eprintln!("Logged out from {}. Key removed from this machine.", display_label(&p));
            print_revoke_hint(&p);
        } else {
            eprintln!("Not logged in to {}.", display_label(&p));
        }
        return Ok(());
    }

    let active = providers::active();
    let removed_provider = credentials::delete_provider_api_key(&active.id)?;
    let removed_legacy = credentials::delete_api_key()?;
    if removed_provider || removed_legacy {
        eprintln!("Logged out. Key removed from this machine.");
        print_revoke_hint(active);
    } else {
        eprintln!("Not logged in.");
    }
    eprintln!("Tip: use `gamb logout <provider>` or `gamb logout --all`.");
    Ok(())
}

fn print_revoke_hint(p: &Provider) {
    if let Some(url) = p.api_key_url.as_deref() {
        eprintln!("To revoke the key server-side, delete it at {url}");
    } else if let Some(console) = p.sakana_console_url() {
        eprintln!("To revoke the key server-side, delete it at {console}/api-keys");
    }
}

/// Read one line from stdin, disabling terminal echo on Unix TTYs.
fn read_secret_line(prompt: &str) -> Result<String> {
    eprint!("{prompt}");
    io::stderr().flush().ok();

    if !io::stdin().is_terminal() {
        let mut line = String::new();
        io::stdin().lock().read_line(&mut line).context("read API key")?;
        return Ok(line);
    }

    #[cfg(unix)]
    let _guard = EchoOffGuard::enable();

    let mut line = String::new();
    let res = io::stdin().lock().read_line(&mut line).context("read API key");
    eprintln!();
    res?;
    Ok(line)
}

#[cfg(unix)]
struct EchoOffGuard {
    fd: libc::c_int,
    saved: libc::termios,
}

#[cfg(unix)]
impl EchoOffGuard {
    fn enable() -> Option<Self> {
        let fd = libc::STDIN_FILENO;
        let mut term: libc::termios = unsafe { std::mem::zeroed() };
        if unsafe { libc::tcgetattr(fd, &mut term) } != 0 {
            return None;
        }
        let saved = term;
        term.c_lflag &= !libc::ECHO;
        if unsafe { libc::tcsetattr(fd, libc::TCSANOW, &term) } != 0 {
            return None;
        }
        Some(Self { fd, saved })
    }
}

#[cfg(unix)]
impl Drop for EchoOffGuard {
    fn drop(&mut self) {
        unsafe {
            let _ = libc::tcsetattr(self.fd, libc::TCSANOW, &self.saved);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolves_common_provider_aliases() {
        assert_eq!(resolve_alias("or"), "openrouter");
        assert_eq!(resolve_alias("OR"), "openrouter");
        assert_eq!(resolve_alias("claude"), "anthropic");
        assert_eq!(resolve_alias("gpt"), "openai");
        assert_eq!(resolve_alias("codex"), "openai");
        assert_eq!(resolve_alias("venice.ai"), "venice");
        assert_eq!(resolve_alias("venice"), "venice");
    }

    #[test]
    fn lookup_finds_bundled_remote_providers() {
        assert_eq!(lookup_provider("or").unwrap().id, "openrouter");
        assert_eq!(lookup_provider("claude").unwrap().id, "anthropic");
        assert_eq!(lookup_provider("codex").unwrap().id, "openai");
        assert_eq!(lookup_provider("venice").unwrap().id, "venice");
        assert!(lookup_provider("does-not-exist").is_err());
    }

    #[test]
    fn normalizes_tee_url_and_upserts_providers_preserving_existing() {
        assert_eq!(
            normalize_tee_url("5cdd9ad6.tee.rotko.net/").unwrap(),
            "https://5cdd9ad6.tee.rotko.net"
        );
        assert!(normalize_tee_url("http://evil.example").is_err());
        assert_eq!(
            normalize_tee_url("http://127.0.0.1:8080/").unwrap(),
            "http://127.0.0.1:8080"
        );

        let existing = r#"{"providers":[{"id":"glimmer-quic","base_url":"http://127.0.0.1:8096/v1"}]}"#;
        let merged = upsert_tee_providers_json(Some(existing), "https://enc.tee.rotko.net").unwrap();
        let v: serde_json::Value = serde_json::from_str(&merged).unwrap();
        let arr = v["providers"].as_array().unwrap();
        assert_eq!(arr.len(), 5);
        assert_eq!(arr[0]["id"], "glimmer-quic");
        assert_eq!(arr[1]["id"], "tee-openrouter");
        assert_eq!(arr[1]["base_url"], "https://enc.tee.rotko.net/proxy/openrouter");
        assert_eq!(arr[2]["wire_api"], "anthropic_messages");
    }
}
