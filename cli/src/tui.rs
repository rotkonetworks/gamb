//! Interactive terminal UI. The chat renders INLINE in the main terminal
//! buffer (see [`render`]): finalized output becomes real scrollback, and
//! only a small live tail repaints. This layer owns the pieces both the
//! session loop and the alt-screen onboarding flow share — client and engine
//! setup, the input thread, model discovery — and the event fold seam
//! ([`app::App`]) is the same in-process seam the Tauri GUI drives.

mod app;
mod banner;
mod editor;
mod edits;
mod fish;
mod input;
mod markdown;
mod notice;
mod onboarding;
// `main` takes the terminal's token through this before any thread starts.
pub mod program_resume;
mod progress;
mod render;
mod runtime;
mod session_picker;
mod speak;
mod status;
mod terminal;
mod theme;
mod toolcard;
mod ui;
mod voice;
mod working;

use std::path::PathBuf;
use std::sync::Arc;

use anyhow::Result;
use sakanacode_core::client::LlmClient;
use sakanacode_core::providers::{self, Quota};
use sakanacode_core::session::store::SessionStore;
use tokio::sync::oneshot;

use crate::cli::PermissionMode;
use crate::spawn::ClientSettings;

/// The client a TUI session runs on.
fn client(settings: &ClientSettings) -> Result<LlmClient> {
    let base = settings
        .client()?
        .with_metadata([("client", "gamb")])
        .with_client_name(&format!("gamb-cli/{}", crate::update::VERSION));
    // Pools handle failover across providers directly without an outer retry loop.
    if base.is_pool() {
        Ok(base)
    } else {
        Ok(base.with_retry())
    }
}

/// Parse project activation BEFORE any screen setup so config errors remain
/// visible in the normal terminal. Shared by both surfaces.
fn middleware_notes(cwd: &std::path::Path) -> Vec<String> {
    match crate::module::middleware_health(cwd) {
        crate::module::MiddlewareHealth::Ok => Vec::new(),
        crate::module::MiddlewareHealth::ConfigError(e) => vec![format!(
            "· .gamb/config.toml unreadable — middleware disabled ({e})"
        )],
        crate::module::MiddlewareHealth::Broken(modules) => vec![format!(
            "· user middleware failed to load — {}",
            modules.join("; ")
        )],
    }
}

/// Model discovery: one background fetch, from the same env the client was
/// built from. It refreshes core's model catalog and cache, which sessions
/// read live, and answers the `/model` picker with the live list.
pub(crate) fn spawn_model_discovery(provider_id: Option<&str>) -> oneshot::Receiver<Vec<String>> {
    let (models_tx, models_rx) = oneshot::channel();
    let provider = resolve_provider(provider_id);
    let api_key = api_key_for(&provider);
    tokio::spawn(async move {
        if let Ok(models) = sakanacode_core::model_catalog::refresh_for(&provider, &api_key).await {
            let _ = models_tx.send(models);
        }
    });
    models_rx
}

/// Ask a loopback OpenAI-compatible router (such as `glimmer-rdna4 router`) to
/// swap `model` into VRAM via `POST {base_url}/models/load`. Returns `None` for
/// non-loopback providers so cloud endpoints are never probed.
pub(crate) fn spawn_model_load(
    provider_id: Option<&str>,
    model: String,
) -> Option<oneshot::Receiver<Result<String, String>>> {
    let provider = resolve_provider(provider_id);
    if !provider.is_loopback() {
        return None;
    }
    let url = format!("{}/models/load", provider.base_url.trim_end_matches('/'));
    let api_key = api_key_for(&provider);
    let (tx, rx) = oneshot::channel();
    tokio::spawn(async move {
        let client = match reqwest::Client::builder()
            .timeout(std::time::Duration::from_secs(200))
            .build()
        {
            Ok(c) => c,
            Err(e) => {
                let _ = tx.send(Err(format!("client error: {e}")));
                return;
            }
        };
        let payload = serde_json::json!({ "model": model }).to_string();
        let mut req = client
            .post(&url)
            .header("content-type", "application/json")
            .body(payload);
        if !api_key.trim().is_empty() {
            req = req.bearer_auth(api_key.trim());
        }
        let res = match req.send().await {
            Ok(r) => r,
            Err(e) => {
                let _ = tx.send(Err(format!("model load request failed: {e}")));
                return;
            }
        };
        let status = res.status();
        // Plain vLLM / llama.cpp / Radiance backends without a router return 404/405/501.
        if matches!(status.as_u16(), 404 | 405 | 501) {
            let _ = tx.send(Ok(String::new()));
            return;
        }
        let bytes = res.bytes().await.unwrap_or_default();
        if !status.is_success() {
            let msg = serde_json::from_slice::<serde_json::Value>(&bytes)
                .ok()
                .and_then(|v| {
                    v.get("error")
                        .and_then(|e| e.get("message"))
                        .and_then(serde_json::Value::as_str)
                        .map(ToOwned::to_owned)
                })
                .unwrap_or_else(|| format!("HTTP {status}"));
            let _ = tx.send(Err(msg));
            return;
        }
        let val = serde_json::from_slice::<serde_json::Value>(&bytes).ok();
        let load_status = val
            .as_ref()
            .and_then(|v| v.get("status"))
            .and_then(serde_json::Value::as_str)
            .unwrap_or("");
        if load_status == "already_loaded" {
            let _ = tx.send(Ok(String::new()));
            return;
        }
        let elapsed_ms = val
            .as_ref()
            .and_then(|v| v.get("elapsed_ms"))
            .and_then(serde_json::Value::as_u64)
            .unwrap_or(0);
        let note = if elapsed_ms > 0 {
            format!("· Server loaded {model} ({:.1}s)", elapsed_ms as f64 / 1000.0)
        } else {
            format!("· Server loaded {model}")
        };
        let _ = tx.send(Ok(note));
    });
    Some(rx)
}

/// Background-refresh live model catalogs for every authenticated provider in
/// a multi-provider pool so `provider_models` stays warm across failovers.
pub(crate) fn spawn_pool_model_discovery(pool_specs: Vec<String>) {
    for spec in pool_specs {
        let canonical = sakanacode_core::providers::ModelRef::parse(&spec)
            .map(|mr| mr.provider)
            .unwrap_or_else(|| crate::auth::resolve_alias(&spec).to_owned());
        let Some(provider) = providers::by_id(&canonical) else {
            continue;
        };
        let api_key = api_key_for(&provider);
        if !provider.is_loopback() && api_key.trim().is_empty() {
            continue;
        }
        tokio::spawn(async move {
            let _ = sakanacode_core::model_catalog::refresh_for(&provider, &api_key).await;
        });
    }
}

fn resolve_provider(provider_id: Option<&str>) -> providers::Provider {
    provider_id
        .and_then(providers::by_id)
        .unwrap_or_else(|| providers::active().clone())
}

/// The key the client is built with: the environment's, else the stored one.
fn api_key_for(provider: &providers::Provider) -> String {
    provider
        .api_key_from_env()
        .or_else(|| sakanacode_core::credentials::load_provider_api_key(&provider.id))
        .or_else(sakanacode_core::credentials::load_api_key)
        .unwrap_or_default()
}

/// Ask the provider for the user's quota, for `/usage`.
pub(crate) fn spawn_quota_query(provider_id: Option<&str>) -> oneshot::Receiver<Quota> {
    let (quota_tx, quota_rx) = oneshot::channel();
    let provider = resolve_provider(provider_id);
    let api_key = api_key_for(&provider);
    tokio::spawn(async move {
        let _ = quota_tx.send(provider.quota(&api_key).await);
    });
    quota_rx
}

/// Which session a launch opens on.
///
/// Ids are resolved by the caller (`main`), before any screen setup: an id
/// that names nothing has to fail in the user's shell, not inside a UI that
/// would quietly start a new session instead.
pub enum Resume {
    /// Start a new session — the default.
    Fresh,
    /// Reopen this exact session, replaying its transcript into the view.
    Session(String),
    /// Open a copy of this session (`resume --fork`), made once the launch
    /// can no longer be called off.
    Fork(String),
    /// Open the `/resume` picker as soon as the UI is up; Esc leaves the
    /// fresh session that was started underneath it.
    Pick,
}

/// Launch the TUI in `cwd`: spawn the conversation, then run the input +
/// core event loop until the user quits.
pub async fn run(
    cwd: PathBuf,
    mode: PermissionMode,
    allow_network: bool,
    client: ClientSettings,
    engine: Option<String>,
    resume: Resume,
    store: Arc<SessionStore>,
) -> Result<()> {
    runtime::run(cwd, mode, allow_network, client, engine, resume, store).await
}
