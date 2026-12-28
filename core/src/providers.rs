//! The model provider: the first entry of `~/.gamb/providers.json` (the
//! pre-rebrand `~/.sakana/` file still counts), or the bundled default when
//! neither exists.
//!
//! The app never writes that file, so a change to the bundled default still
//! reaches everyone who didn't make one.

use std::borrow::Cow;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::LazyLock;

use anyhow::Context;
use serde::{Deserialize, Serialize};

use crate::client::LlmError;
use crate::constants::llm_api::{LIST_MODELS_TIMEOUT, QUERY_QUOTA_TIMEOUT};
use crate::constants::path::PROVIDERS_FILE;
use crate::model_catalog::ModelMetadata;

const BUNDLED_FILE: &str = include_str!("../providers.json");

#[derive(Deserialize)]
struct ProvidersFile {
    providers: Vec<Provider>,
}

#[derive(Clone, Debug, Default, Deserialize, Eq, PartialEq)]
#[serde(tag = "method", rename_all = "snake_case")]
enum Login {
    #[default]
    NotSupported,
    Sakana {
        console_url: String,
    },
    OpenRouterPkce {
        console_url: String,
    },
}

/// Struct contains environment variable keys for overriding variables.
#[derive(Clone, Debug, Default, Deserialize, Eq, PartialEq)]
struct EnvKeys {
    base_url: Option<String>,
    api_key: Option<String>,
    sakana_console_url: Option<String>,
}

/// Method for model listing
#[derive(Clone, Debug, Deserialize, Eq, PartialEq)]
#[serde(tag = "method", rename_all = "snake_case")]
enum ModelListOp {
    ModelsApi {
        #[serde(default)]
        extra_headers: Vec<(String, String)>,
    },
}

impl Default for ModelListOp {
    fn default() -> Self {
        Self::ModelsApi {
            extra_headers: Vec::default(),
        }
    }
}

/// Method for querying the user's quota.
#[derive(Clone, Debug, Default, Deserialize, Eq, PartialEq)]
#[serde(tag = "method", rename_all = "snake_case")]
enum QuotaMethod {
    #[default]
    Unknown,
    Sakana,
    OpenRouter,
}

/// Pay-as-you-go balance, in micro-USD.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct PaygUsage {
    pub available_amount_micro_usd: i64,
}

/// A usage share of a limit that resets at `reset_at`. The Sakana AI API sends
/// no reset for a period without usage yet.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
pub struct TimedLimit {
    pub usage_percent: f64,
    #[serde(default)]
    pub reset_at: Option<jiff::Timestamp>,
}

#[derive(Clone, Debug, Default, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum BillingMode {
    Subscription,
    #[serde(rename = "subscription_then_payasyougo")]
    SubscriptionThenPayg,
    #[serde(rename = "payasyougo")]
    Payg,
    PostpaidInvoice,
    #[default]
    #[serde(other)]
    Unknown,
}

/// The user's quota as the provider reports it.
///
/// Every section is optional: a provider may report only some of them, and the
/// default (all `None`) means "no quota information".
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
pub struct Quota {
    #[serde(default)]
    pub billing_mode: BillingMode,
    #[serde(default)]
    pub window_usage: Option<TimedLimit>,
    #[serde(default)]
    pub weekly_usage: Option<TimedLimit>,
    #[serde(default)]
    pub pay_as_you_go: Option<PaygUsage>,
}

impl Quota {
    /// Return a quota with no known usage or balance information.
    pub fn unknown() -> Self {
        Self {
            window_usage: None,
            weekly_usage: None,
            pay_as_you_go: None,
            billing_mode: BillingMode::Unknown,
        }
    }
}

impl Default for Quota {
    fn default() -> Self {
        Self::unknown()
    }
}

/// One `providers.json` entry.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq)]
pub struct Provider {
    pub id: String,
    pub base_url: String,
    /// The efforts this provider's models accept.
    pub reasoning_efforts: Vec<String>,
    /// Local overrides for `/models` metadata, keyed by model id.
    #[serde(default)]
    model_override: BTreeMap<String, serde_json::Value>,
    /// Definition of overridable variables.
    #[serde(default)]
    env_keys: EnvKeys,
    /// Method for model listing
    #[serde(default)]
    model_list: ModelListOp,
    /// Provider specific method for obtaining a key.
    ///
    /// Currently only supported for sakana providers.
    #[serde(default)]
    login: Login,
    /// Wire protocol (`"responses"`, `"chat_completions"`, or `"anthropic_messages"`).
    #[serde(default)]
    wire_api: Option<String>,
    /// Method for querying the user's quota.
    #[serde(default)]
    quota: QuotaMethod,
    /// Optional default model id for this provider when none is configured.
    #[serde(default)]
    pub default_model: Option<String>,
    /// Optional human-friendly display name.
    #[serde(default)]
    pub display_name: Option<String>,
    /// Optional URL where users can manage API keys.
    #[serde(default)]
    pub api_key_url: Option<String>,
    /// Optional URL where users can top up credits / generate crypto invoices.
    #[serde(default)]
    pub topup_url: Option<String>,
}

impl Provider {
    /// Default model id configured for this provider, if any.
    pub fn default_model(&self) -> Option<&str> {
        self.default_model.as_deref()
    }

    /// The efforts `model_id` accepts: its own list, else the provider's.
    pub fn efforts_for(&self, model_id: &str) -> Cow<'_, [String]> {
        self.model_override
            .get(model_id)
            .and_then(|d| d.get("reasoning_efforts"))
            .and_then(|value| value.as_array())
            .map(|arr| {
                Cow::Owned(
                    arr.iter()
                        .filter_map(|x| x.as_str().map(ToOwned::to_owned))
                        .collect(),
                )
            })
            .unwrap_or(Cow::Borrowed(&self.reasoning_efforts))
    }

    /// Resolve this provider's URL, honoring the environment variable when set.
    pub fn resolved_base_url(&self) -> String {
        self.env_keys
            .base_url
            .as_ref()
            .and_then(|key| env_var(key))
            .unwrap_or_else(|| self.base_url.clone())
    }

    /// Whether the resolved endpoint targets loopback (`127.0.0.1`, `localhost`, `[::1]`).
    pub fn is_loopback(&self) -> bool {
        let url = self.resolved_base_url();
        let lower = url.to_ascii_lowercase();
        lower.starts_with("http://127.0.0.1")
            || lower.starts_with("http://localhost")
            || lower.starts_with("http://[::1]")
    }

    /// Select wire protocol: explicit `wire_api`, else `ChatCompletions` for
    /// non-`sakana` loopback endpoints, else `Responses`.
    pub fn wire_api(&self) -> crate::client::http::WireApi {
        if let Some(raw) = self.wire_api.as_deref() {
            if raw.eq_ignore_ascii_case("chat_completions")
                || raw.eq_ignore_ascii_case("chat-completions")
            {
                return crate::client::http::WireApi::ChatCompletions;
            }
            if raw.eq_ignore_ascii_case("anthropic")
                || raw.eq_ignore_ascii_case("anthropic_messages")
                || raw.eq_ignore_ascii_case("anthropic-messages")
            {
                return crate::client::http::WireApi::AnthropicMessages;
            }
            return crate::client::http::WireApi::Responses;
        }
        if self.is_loopback() && self.id != "sakana" {
            crate::client::http::WireApi::ChatCompletions
        } else {
            crate::client::http::WireApi::Responses
        }
    }

    /// Fetch this provider's models, applying local metadata overrides.
    ///
    /// An empty key sends no Authorization header. An empty model list is allowed;
    /// the caller decides whether to fall back to its default choices.
    pub async fn list_models(&self, api_key: &str) -> Result<Vec<ModelMetadata>, LlmError> {
        match &self.model_list {
            ModelListOp::ModelsApi { extra_headers } => {
                self.list_models_by_models_api(api_key, extra_headers).await
            }
        }
    }

    fn new_request(&self, api_key: &str, rel_path: &str) -> reqwest::RequestBuilder {
        let url = format!(
            "{}/{}",
            self.resolved_base_url().trim_end_matches('/'),
            rel_path
        );
        let mut request = reqwest::Client::new().get(&url);
        if !api_key.trim().is_empty() {
            request = request.bearer_auth(api_key);
        }
        request
    }

    async fn list_models_by_models_api(
        &self,
        api_key: &str,
        extra_headers: &[(String, String)],
    ) -> Result<Vec<ModelMetadata>, LlmError> {
        #[derive(Deserialize, Debug)]
        struct ModelsResponse {
            data: Vec<serde_json::Value>,
        }

        let mut request = self
            .new_request(api_key, "models")
            .timeout(LIST_MODELS_TIMEOUT);
        for (name, value) in extra_headers {
            request = request.header(name, value);
        }

        let response = request
            .send()
            .await
            .map_err(|e| LlmError::Transport(format!("list models: {e}")))?;
        let status = response.status();
        if !status.is_success() {
            let body = response.text().await.unwrap_or_default();
            return Err(LlmError::from_http_status(status.as_u16(), body, None));
        }
        let parsed: ModelsResponse = response
            .json()
            .await
            .map_err(|e| LlmError::Transport(format!("list models: bad response: {e}")))?;

        let mut models: Vec<ModelMetadata> = Vec::with_capacity(parsed.data.len());
        for mut value in parsed.data {
            let updates = value
                .get("id")
                .and_then(serde_json::Value::as_str)
                .and_then(|id| self.model_override.get(id.trim()))
                .and_then(serde_json::Value::as_object);
            if let (Some(base), Some(updates)) = (value.as_object_mut(), updates) {
                for (key, replacement) in updates {
                    base.insert(key.clone(), replacement.clone());
                }
            }
            let model = ModelMetadata::from_json_value(value)
                .map_err(|e| LlmError::Transport(format!("list models: bad response: {e}")))?;
            if !model.id.is_empty() && !model.disabled && !models.iter().any(|m| m.id == model.id) {
                models.push(model);
            }
        }
        Ok(models)
    }

    async fn quota_by_sakana_api(&self, api_key: &str) -> Result<Quota, LlmError> {
        let request = self
            .new_request(api_key, "usage")
            .timeout(QUERY_QUOTA_TIMEOUT);
        let response = request
            .send()
            .await
            .map_err(|e| LlmError::Transport(format!("query quota: {e}")))?;
        let status = response.status();
        if !status.is_success() {
            let body = response.text().await.unwrap_or_default();
            return Err(LlmError::from_http_status(status.as_u16(), body, None));
        }
        let quota: Quota = response
            .json()
            .await
            .map_err(|e| LlmError::Transport(format!("query quota: bad response: {e}")))?;
        Ok(quota)
    }

    async fn quota_by_openrouter_api(&self, api_key: &str) -> Result<Quota, LlmError> {
        let request = self
            .new_request(api_key, "credits")
            .timeout(QUERY_QUOTA_TIMEOUT);
        let response = request
            .send()
            .await
            .map_err(|e| LlmError::Transport(format!("query openrouter credits: {e}")))?;
        let status = response.status();
        if !status.is_success() {
            let body = response.text().await.unwrap_or_default();
            return Err(LlmError::from_http_status(status.as_u16(), body, None));
        }
        let val: serde_json::Value = response
            .json()
            .await
            .map_err(|e| LlmError::Transport(format!("query openrouter credits: bad response: {e}")))?;
        let total = val.pointer("/data/total_credits").and_then(serde_json::Value::as_f64).unwrap_or(0.0);
        let used = val.pointer("/data/total_usage").and_then(serde_json::Value::as_f64).unwrap_or(0.0);
        let avail_micro = ((total - used) * 1_000_000.0).round() as i64;
        Ok(Quota {
            billing_mode: BillingMode::Payg,
            window_usage: None,
            weekly_usage: None,
            pay_as_you_go: Some(PaygUsage {
                available_amount_micro_usd: avail_micro,
            }),
        })
    }

    /// Return the OpenRouter console URL if this provider uses OpenRouter PKCE login.
    pub fn openrouter_console_url(&self) -> Option<&str> {
        match &self.login {
            Login::OpenRouterPkce { console_url } => Some(console_url.as_str()),
            _ => None,
        }
    }

    /// Return the Sakana AI console URL when this provider uses Sakana AI login.
    ///
    /// This URL can be overridden by the environmental variable
    /// `GAMB_CONSOLE_URL` (or the legacy `SAKANA_CONSOLE_URL`).
    pub fn sakana_console_url(&self) -> Option<Cow<'_, str>> {
        if let Login::Sakana { console_url } = &self.login {
            Some(
                self.env_keys
                    .sakana_console_url
                    .as_ref()
                    .and_then(|key| env_var(key))
                    .map_or_else(|| Cow::Borrowed(console_url.as_str()), Cow::Owned),
            )
        } else {
            None
        }
    }

    /// Return API key from the environment variable, if configured.
    /// Configured environment variable name for this provider's API key.
    #[must_use]
    pub fn api_key_env_name(&self) -> Option<&str> {
        self.env_keys.api_key.as_deref()
    }

    pub fn api_key_from_env(&self) -> Option<String> {
        self.env_keys.api_key.as_ref().and_then(|k| env_var(k))
    }

    /// Return the user's quota, as reported by this provider.
    ///
    /// Quota is informational: a provider without a quota API, and a query
    /// that fails, both report the default (unknown) quota instead of an error.
    pub async fn quota(&self, api_key: &str) -> Quota {
        match self.quota {
            QuotaMethod::Unknown => Quota::unknown(),
            QuotaMethod::Sakana => self.quota_by_sakana_api(api_key).await.unwrap_or_else(|e| {
                log::warn!("sakanacode: can't query quota: {e}");
                Quota::unknown()
            }),
            QuotaMethod::OpenRouter => self
                .quota_by_openrouter_api(api_key)
                .await
                .unwrap_or_else(|e| {
                    log::warn!("gamb: can't query openrouter credits: {e}");
                    Quota::unknown()
                }),
        }
    }
}

/// Logical model role for per-role local/remote routing.
#[derive(Debug, Clone, Copy, Eq, Hash, PartialEq, Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum ModelRole {
    Main,
    Worker,
    Critic,
    Compact,
    Title,
}

/// Resolve common shorthand aliases to canonical provider ids.
pub fn resolve_provider_alias(raw: &str) -> &str {
    match raw.trim().to_ascii_lowercase().as_str() {
        "or" => "openrouter",
        "claude" => "anthropic",
        "gpt" | "codex" => "openai",
        "google" | "google-ai" => "gemini",
        "venice.ai" => "venice",
        _ => raw.trim(),
    }
}

/// Qualified `provider:model` reference (uses `:` so OpenRouter slugs such as
/// `openrouter:anthropic/claude-sonnet-4` parse unambiguously).
#[derive(Debug, Clone, Eq, PartialEq, Deserialize, Serialize)]
pub struct ModelRef {
    pub provider: String,
    pub model: String,
}

impl ModelRef {
    /// Parse a `provider:model` string, resolving provider aliases and verifying
    /// that the prefix names a known provider.
    pub fn parse(raw: &str) -> Option<Self> {
        let (raw_provider, raw_model) = raw.trim().split_once(':')?;
        let model = raw_model.trim();
        if model.is_empty() {
            return None;
        }
        let canonical = resolve_provider_alias(raw_provider);
        let provider = by_id(canonical)?;
        Some(Self {
            provider: provider.id,
            model: model.to_owned(),
        })
    }
}

impl std::fmt::Display for ModelRef {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}:{}", self.provider, self.model)
    }
}

/// Optional per-role override pointing at a specific provider/model.
#[derive(Debug, Clone, Eq, PartialEq, Deserialize, Serialize)]
pub struct RoleRoute {
    /// Optional provider id from `providers.json` (preferred over raw `base_url`).
    #[serde(default)]
    pub provider: Option<String>,
    #[serde(default)]
    pub base_url: String,
    pub model: String,
    #[serde(default)]
    pub api_key_env: Option<String>,
    #[serde(default)]
    pub reasoning_effort: Option<String>,
}

impl RoleRoute {
    /// Resolve `(base_url, api_key, wire_api)` using `provider` when set, else
    /// falling back to the explicit `base_url` + `api_key_env` fields.
    pub fn resolved_endpoint(&self) -> anyhow::Result<(String, String, crate::client::http::WireApi)> {
        if let Some(raw_provider) = self.provider.as_deref() {
            let canonical = resolve_provider_alias(raw_provider);
            let p = by_id(canonical)
                .with_context(|| format!("unknown provider `{raw_provider}` in role route"))?;
            let api_key = self
                .api_key_env
                .as_deref()
                .and_then(env_var)
                .or_else(|| p.api_key_from_env())
                .or_else(|| crate::credentials::load_provider_api_key(&p.id))
                .or_else(|| p.is_loopback().then(|| "local".to_owned()))
                .unwrap_or_default();
            let base_url = if self.base_url.trim().is_empty() {
                p.resolved_base_url()
            } else {
                self.base_url.clone()
            };
            return Ok((base_url, api_key, p.wire_api()));
        }
        let base_url = self.base_url.trim().to_owned();
        if base_url.is_empty() {
            anyhow::bail!("role route must specify either `provider` or `base_url`");
        }
        let api_key = self
            .api_key_env
            .as_deref()
            .and_then(env_var)
            .unwrap_or_default();
        let lower = base_url.to_ascii_lowercase();
        let wire_api = if lower.starts_with("http://127.0.0.1")
            || lower.starts_with("http://localhost")
            || lower.starts_with("http://[::1]")
        {
            crate::client::http::WireApi::ChatCompletions
        } else {
            crate::client::http::WireApi::Responses
        };
        Ok((base_url, api_key, wire_api))
    }
}

/// Client-side per-role model router (zero server-side router dependency).
#[derive(Debug, Clone, Default, Eq, PartialEq, Deserialize, Serialize)]
pub struct RoleRouter {
    #[serde(default)]
    pub main: Option<RoleRoute>,
    #[serde(default)]
    pub worker: Option<RoleRoute>,
    #[serde(default)]
    pub critic: Option<RoleRoute>,
    #[serde(default)]
    pub compact: Option<RoleRoute>,
    #[serde(default)]
    pub title: Option<RoleRoute>,
}

impl RoleRouter {
    /// Resolve `role` deterministically: explicit role override, else `main`.
    pub fn resolve(&self, role: ModelRole) -> Option<&RoleRoute> {
        let specific = match role {
            ModelRole::Main => self.main.as_ref(),
            ModelRole::Worker => self.worker.as_ref(),
            ModelRole::Critic => self.critic.as_ref(),
            ModelRole::Compact => self.compact.as_ref(),
            ModelRole::Title => self.title.as_ref(),
        };
        specific.or(self.main.as_ref())
    }
}

/// Parse all entries from a `providers.json` document (multi-provider registry).
pub fn parse_all_providers(text: &str) -> anyhow::Result<Vec<Provider>> {
    let file: ProvidersFile = serde_json::from_str(text)?;
    Ok(file.providers)
}

/// Return all known providers (user file entries override bundled entries by id).
pub fn all() -> Vec<Provider> {
    let mut out = parse_all_providers(BUNDLED_FILE).expect("bundled providers.json parses");
    if let Some(user_text) = file_path().and_then(|p| std::fs::read_to_string(p).ok()) {
        if let Ok(user_providers) = parse_all_providers(&user_text) {
            for up in user_providers {
                if let Some(slot) = out.iter_mut().find(|p| p.id == up.id) {
                    *slot = up;
                } else {
                    out.push(up);
                }
            }
        }
    }
    out
}

/// Look up a provider by id across user and bundled `providers.json`.
pub fn by_id(id: &str) -> Option<Provider> {
    all().into_iter().find(|p| p.id.eq_ignore_ascii_case(id))
}

/// The active provider, read once per process.
pub fn active() -> &'static Provider {
    static ACTIVE: LazyLock<Provider> = LazyLock::new(|| {
        file_path()
            .and_then(|path| first_provider(&path).ok())
            .unwrap_or_else(|| {
                parse_first_provider(BUNDLED_FILE).expect("bundled providers.json parses")
            })
    });
    &ACTIVE
}

/// The API-key variables of every provider in the user's file and the bundled
/// one, so what the shell tools hide does not depend on the active provider.
pub(crate) fn api_key_envs() -> &'static [String] {
    static NAMES: LazyLock<Vec<String>> = LazyLock::new(|| {
        let user = file_path().and_then(|path| std::fs::read_to_string(path).ok());
        [Some(BUNDLED_FILE), user.as_deref()]
            .into_iter()
            .flatten()
            .flat_map(api_key_envs_in)
            .collect()
    });
    &NAMES
}

/// The API-key variables named in `text`, with the legacy `SAKANA_*` twin of
/// every `GAMB_*` name included: the sandbox strips by variable name, so both
/// spellings must be listed. None when the text does not parse.
fn api_key_envs_in(text: &str) -> Vec<String> {
    serde_json::from_str::<ProvidersFile>(text)
        .map_or_else(|_| Vec::new(), |file| file.providers)
        .into_iter()
        .filter_map(|provider| provider.env_keys.api_key)
        .flat_map(|key| {
            let legacy = legacy_env_name(&key);
            match legacy {
                Some(legacy) => vec![key, legacy],
                None => vec![key],
            }
        })
        .collect()
}

/// Read the trimmed, non-empty value of a configured env key; a `GAMB_*` name
/// also falls back to its `SAKANA_*` twin (and vice versa).
fn env_var(key: &str) -> Option<String> {
    let value = std::env::var(key).ok().map(|v| v.trim().to_owned());
    let found = value.filter(|v| !v.is_empty());
    if found.is_some() {
        return found;
    }
    legacy_env_name(key)
        .and_then(|legacy| std::env::var(legacy).ok().map(|v| v.trim().to_owned()))
        .filter(|v| !v.is_empty())
}

/// The pre-rebrand twin of a rebrand-prefixed env name, or `None` when the
/// name is neither `GAMB_*` nor `SAKANA_*`.
fn legacy_env_name(name: &str) -> Option<String> {
    name.strip_prefix("GAMB_").map_or_else(
        || name.strip_prefix("SAKANA_").map(|rest| format!("GAMB_{rest}")),
        |rest| Some(format!("SAKANA_{rest}")),
    )
}

/// Errors if `~/.gamb/providers.json` (or the pre-rebrand `~/.sakana/` copy)
/// exists but can't be used. Clients stop
/// on this at startup: falling back to the bundled provider would send the
/// user's key to the wrong endpoint.
pub fn check() -> anyhow::Result<()> {
    file_path().map_or(Ok(()), |path| check_at(&path))
}

fn file_path() -> Option<PathBuf> {
    Some(crate::project_config::global_config_dir()?.join(PROVIDERS_FILE))
}

fn check_at(path: &Path) -> anyhow::Result<()> {
    if path.exists() {
        first_provider(path).with_context(|| {
            format!(
                "can't use {} (fix or delete it, then restart)",
                path.display()
            )
        })?;
    }
    Ok(())
}

/// The first entry of the file at `path`.
fn first_provider(path: &Path) -> anyhow::Result<Provider> {
    parse_first_provider(&std::fs::read_to_string(path)?)
}

fn parse_first_provider(text: &str) -> anyhow::Result<Provider> {
    let file: ProvidersFile = serde_json::from_str(text)?;
    file.providers
        .into_iter()
        .next()
        .context("it lists no providers")
}

#[cfg(test)]
mod tests {
    use super::*;
    use wiremock::matchers::{header, method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    fn provider_for(server: &MockServer) -> Provider {
        let mut provider = parse_all_providers(BUNDLED_FILE)
            .unwrap()
            .into_iter()
            .find(|p| p.id == "sakana")
            .unwrap();
        provider.base_url = server.uri();
        provider
    }

    fn write(dir: &tempfile::TempDir, body: &str) -> PathBuf {
        let path = dir.path().join(PROVIDERS_FILE);
        std::fs::write(&path, body).unwrap();
        path
    }

    #[test]
    fn api_key_envs_cover_every_listed_provider() {
        let listed = r#"{"providers": [
            {"id": "a", "base_url": "https://a.invalid", "reasoning_efforts": [],
             "env_keys": {"api_key": "A_API_KEY"}},
            {"id": "b", "base_url": "https://b.invalid", "reasoning_efforts": [],
             "env_keys": {"api_key": "B_API_KEY"}},
            {"id": "c", "base_url": "https://c.invalid", "reasoning_efforts": []}
        ]}"#;
        assert_eq!(api_key_envs_in(listed), ["A_API_KEY", "B_API_KEY"]);
        let bundled_envs = api_key_envs_in(BUNDLED_FILE);
        for expected in [
            "GAMB_API_KEY",
            "SAKANA_API_KEY",
            "VENICE_API_KEY",
            "OPENROUTER_API_KEY",
            "ANTHROPIC_API_KEY",
            "OPENAI_API_KEY",
            "GEMINI_API_KEY",
        ] {
            assert!(
                bundled_envs.iter().any(|k| k == expected),
                "missing {expected} in {bundled_envs:?}"
            );
        }
        assert!(api_key_envs_in("{ not json").is_empty());
    }

    #[test]
    fn first_entry_wins_and_bad_files_are_errors() {
        let dir = tempfile::tempdir().unwrap();
        assert!(first_provider(&dir.path().join("missing.json")).is_err());
        assert!(first_provider(&write(&dir, "{ not json")).is_err());
        assert!(first_provider(&write(&dir, r#"{"providers": []}"#)).is_err());
        let no_efforts =
            r#"{"providers": [{"id": "openai", "base_url": "https://api.openai.com/v1"}]}"#;
        assert!(first_provider(&write(&dir, no_efforts)).is_err());

        let path = write(
            &dir,
            r#"{"providers": [
                {"id": "openai", "base_url": "https://api.openai.com/v1", "reasoning_efforts": []},
                {"id": "sakana", "base_url": "https://api.sakana.ai/v1", "reasoning_efforts": ["high"]}
            ]}"#,
        );
        let provider = first_provider(&path).unwrap();
        assert_eq!(provider.id, "openai");
        assert_eq!(provider.base_url, "https://api.openai.com/v1");
        assert!(provider.reasoning_efforts.is_empty());
    }

    #[test]
    fn check_allows_a_missing_file_and_names_a_bad_one() {
        let dir = tempfile::tempdir().unwrap();
        assert!(check_at(&dir.path().join("missing.json")).is_ok());

        let path = write(&dir, "{ not json");
        let message = format!("{:#}", check_at(&path).unwrap_err());
        assert!(message.contains(&path.display().to_string()), "{message}");
    }

    #[test]
    fn a_models_own_efforts_win_over_the_providers() {
        let provider = parse_first_provider(
            r#"{"providers": [{
                "id": "openai",
                "base_url": "https://api.openai.com/v1",
                "reasoning_efforts": ["low", "high"],
                "model_override": {"gpt-5": {"reasoning_efforts": ["minimal"]}}
            }]}"#,
        )
        .unwrap();
        assert_eq!(provider.efforts_for("gpt-5").into_owned(), vec!["minimal"]);
        assert_eq!(
            provider.efforts_for("gpt-4o").into_owned(),
            vec!["low", "high"]
        );
    }

    #[test]
    fn login_method_controls_sakana_console_url() {
        let without_login = parse_first_provider(
            r#"{"providers": [{
                "id": "openai",
                "base_url": "https://api.openai.com/v1",
                "reasoning_efforts": []
            }]}"#,
        )
        .unwrap();
        assert_eq!(without_login.sakana_console_url(), None);

        let with_sakana_login = parse_first_provider(
            r#"{"providers": [{
                "id": "sakana",
                "base_url": "https://api.sakana.ai/v1",
                "reasoning_efforts": ["high"],
                "login": {
                    "method": "sakana",
                    "console_url": "https://console.example.test"
                }
            }]}"#,
        )
        .unwrap();
        assert_eq!(
            with_sakana_login.sakana_console_url().as_deref(),
            Some("https://console.example.test")
        );
    }

    #[tokio::test]
    async fn lists_deduped_ids_in_order_with_bearer_auth() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/models"))
            .and(header("authorization", "Bearer key"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "data": [
                    {"id": "testfugu"},
                    {"id": " testfugu-ultra "},
                    {"id": "testfugu"},
                    {"id": ""},
                ]
            })))
            .mount(&server)
            .await;

        let models = provider_for(&server)
            .list_models("key")
            .await
            .expect("list");
        let ids: Vec<&str> = models.iter().map(|m| m.id.as_str()).collect();
        assert_eq!(
            ids,
            vec!["testfugu", "testfugu-ultra"],
            "trimmed, deduped, ordered"
        );
    }

    #[tokio::test]
    async fn reads_metadata_and_drops_malformed_values() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/models"))
            .and(header("X-Sakana-Include-Model-Metadata", "true"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "data": [
                    {"id": "listed", "context_window": 400_000, "is_representative": true},
                    {"id": "missing"},
                    {"id": "zero", "context_window": 0},
                    {"id": "text", "context_window": "1000000", "is_representative": "yes"},
                    {"id": "float", "context_window": 1.5},
                ]
            })))
            .mount(&server)
            .await;

        let models = provider_for(&server)
            .list_models("key")
            .await
            .expect("list");
        assert_eq!(models[0].context_window, Some(400_000));
        assert_eq!(models[0].is_representative, Some(true));
        assert_eq!(models.len(), 5, "every model stays listed");
        for model in &models[1..] {
            assert_eq!(model.context_window, None, "{}", model.id);
            assert_eq!(model.is_representative, None, "{}", model.id);
        }
    }

    #[tokio::test]
    async fn applies_provider_override_without_dropping_other_models() {
        let mut provider = parse_first_provider(
            r#"{"providers": [{
            "id": "sakana", "base_url": "https://example.invalid/v1", "reasoning_efforts": [],
            "model_override": {"preferred": {"is_preferred": true}}
        }]}"#,
        )
        .unwrap();
        let server = MockServer::start().await;
        provider.base_url = server.uri();
        Mock::given(method("GET"))
            .and(path("/models"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "data": [
                    {"id": " preferred ", "is_representative": false},
                    {"id": "other-model", "is_preferred": false},
                ]
            })))
            .mount(&server)
            .await;

        let models = provider.list_models("").await.expect("list");
        assert_eq!(models[0].id, "preferred");
        assert_eq!(models[0].is_representative, Some(false));
        assert_eq!(models[0].is_preferred, Some(true));
        assert_eq!(models[1].is_preferred, Some(false));
    }

    #[tokio::test]
    async fn error_status_surfaces_as_http_error_and_empty_data_is_ok() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/models"))
            .respond_with(ResponseTemplate::new(500).set_body_string("boom"))
            .mount(&server)
            .await;
        let err = provider_for(&server).list_models("").await.unwrap_err();
        assert!(matches!(err, LlmError::Http { status: 500, .. }));

        // The caller, rather than the provider, decides what an empty offering means.
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/models"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({"data": []})))
            .mount(&server)
            .await;
        assert_eq!(
            provider_for(&server).list_models("").await.expect("ok"),
            Vec::<ModelMetadata>::new()
        );
    }

    #[tokio::test]
    async fn an_item_with_a_bad_id_fails_the_listing() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/models"))
            .respond_with(
                ResponseTemplate::new(200).set_body_json(serde_json::json!({"data": [{"id": 1}]})),
            )
            .mount(&server)
            .await;

        let err = provider_for(&server).list_models("").await.unwrap_err();
        assert!(matches!(&err, LlmError::Transport(m) if m.contains("bad response")));
    }

    #[test]
    fn a_usage_response_parses_with_the_ignored_fields_dropped() {
        let quota: Quota = serde_json::from_str(
            r#"{
                "billing_mode": "subscription",
                "plan": null,
                "window_seconds": 18000,
                "window_usage": {
                    "usage_percent": 10.164691041666666,
                    "reset_at": "2026-11-20T10:43:32Z"
                },
                "weekly_usage": {
                    "usage_percent": 13.250057826086955,
                    "reset_at": "2026-11-23T00:00:00Z"
                },
                "pay_as_you_go": {"available_amount_micro_usd": 0}
            }"#,
        )
        .unwrap();

        let window = quota.window_usage.expect("window usage");
        assert_eq!(window.usage_percent, 10.164691041666666);
        assert_eq!(window.reset_at, "2026-11-20T10:43:32Z".parse().ok());
        let weekly = quota.weekly_usage.expect("weekly usage");
        assert_eq!(weekly.reset_at, "2026-11-23T00:00:00Z".parse().ok());
        assert_eq!(
            quota
                .pay_as_you_go
                .map(|payg| payg.available_amount_micro_usd),
            Some(0)
        );
    }

    #[test]
    fn a_negative_payg_balance_preserves_subscription_usage() {
        let quota: Quota = serde_json::from_str(
            r#"{
                "billing_mode": "subscription",
                "window_usage": {"usage_percent": 25.0},
                "pay_as_you_go": {"available_amount_micro_usd": -10000}
            }"#,
        )
        .unwrap();

        assert_eq!(quota.window_usage.unwrap().usage_percent, 25.0);
        assert_eq!(
            quota.pay_as_you_go.unwrap().available_amount_micro_usd,
            -10_000
        );
    }

    #[test]
    fn a_limit_without_a_reset_parses() {
        let quota: Quota = serde_json::from_str(
            r#"{
                "billing_mode": "subscription",
                "window_usage": {"usage_percent": 0.0, "reset_at": null},
                "weekly_usage": {"usage_percent": 100.0, "reset_at": "2026-11-30T00:00:00Z"}
            }"#,
        )
        .unwrap();

        let window = quota.window_usage.expect("window usage");
        assert_eq!((window.usage_percent, window.reset_at), (0.0, None));
        let weekly = quota.weekly_usage.expect("weekly usage");
        assert_eq!(weekly.reset_at, "2026-11-30T00:00:00Z".parse().ok());
    }

    #[test]
    fn absent_sections_read_as_unknown() {
        let quota: Quota =
            serde_json::from_str(r#"{"window_usage": null, "weekly_usage": null}"#).unwrap();
        assert_eq!(quota, Quota::default());
    }

    #[tokio::test]
    async fn quota_comes_from_the_usage_endpoint_of_the_bundled_provider() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/usage"))
            .and(header("authorization", "Bearer key"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "billing_mode": "subscription",
                "window_usage": {
                    "usage_percent": 10.5,
                    "reset_at": "2026-11-20T10:43:32Z"
                }
            })))
            .mount(&server)
            .await;

        let quota = provider_for(&server).quota("key").await;
        assert_eq!(
            quota.window_usage.expect("window usage").usage_percent,
            10.5
        );
        assert_eq!(quota.weekly_usage, None);
    }

    #[tokio::test]
    async fn a_provider_without_a_quota_api_answers_without_a_request() {
        let provider = parse_first_provider(
            r#"{"providers": [{
                "id": "openai", "base_url": "https://example.invalid/v1", "reasoning_efforts": []
            }]}"#,
        )
        .unwrap();
        assert_eq!(provider.quota("key").await, Quota::default());

        // A failed query is likewise reported as unknown, not as an error.
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/usage"))
            .respond_with(ResponseTemplate::new(500).set_body_string("boom"))
            .mount(&server)
            .await;
        assert_eq!(provider_for(&server).quota("key").await, Quota::default());
    }

    #[test]
    fn role_router_falls_back_to_main() {
        let main = RoleRoute {
            provider: None,
            base_url: "http://127.0.0.1:8080/v1".into(),
            model: "qwen3-coder-30b".into(),
            api_key_env: None,
            reasoning_effort: None,
        };
        let worker = RoleRoute {
            provider: None,
            base_url: "http://127.0.0.1:8081/v1".into(),
            model: "qwen3-7b".into(),
            api_key_env: None,
            reasoning_effort: Some("low".into()),
        };
        let router = RoleRouter {
            main: Some(main.clone()),
            worker: Some(worker.clone()),
            ..RoleRouter::default()
        };
        assert_eq!(router.resolve(ModelRole::Worker), Some(&worker));
        assert_eq!(router.resolve(ModelRole::Critic), Some(&main));
        assert_eq!(router.resolve(ModelRole::Compact), Some(&main));
    }

    #[test]
    fn bundled_providers_include_major_labs_and_privacy_endpoints() {
        let all = parse_all_providers(BUNDLED_FILE).unwrap();
        let ids: Vec<&str> = all.iter().map(|p| p.id.as_str()).collect();
        for want in ["local", "venice", "openrouter", "anthropic", "openai", "gemini", "sakana"] {
            assert!(ids.contains(&want), "missing provider {want}");
        }
        let ant = all.iter().find(|p| p.id == "anthropic").unwrap();
        assert_eq!(ant.wire_api(), crate::client::http::WireApi::AnthropicMessages);
        let ven = all.iter().find(|p| p.id == "venice").unwrap();
        assert_eq!(ven.wire_api(), crate::client::http::WireApi::ChatCompletions);
        let or = all.iter().find(|p| p.id == "openrouter").unwrap();
        assert_eq!(or.openrouter_console_url(), Some("https://openrouter.ai"));
        assert_eq!(or.topup_url.as_deref(), Some("https://openrouter.ai/credits"));
        assert_eq!(or.default_model(), Some("anthropic/claude-sonnet-4"));
        let ven = all.iter().find(|p| p.id == "venice").unwrap();
        assert_eq!(ven.default_model(), Some("llama-3.3-70b"));
        assert_eq!(ant.default_model(), Some("claude-sonnet-4-20250514"));
        let oai = all.iter().find(|p| p.id == "openai").unwrap();
        assert_eq!(oai.default_model(), Some("gpt-4.1"));
        let gem = all.iter().find(|p| p.id == "gemini").unwrap();
        assert_eq!(gem.wire_api(), crate::client::http::WireApi::ChatCompletions);
        assert_eq!(gem.default_model(), Some("gemini-2.5-pro"));
        let local = all.iter().find(|p| p.id == "local").unwrap();
        assert_eq!(local.default_model(), None);
        let sak = all.iter().find(|p| p.id == "sakana").unwrap();
        assert_eq!(sak.default_model(), Some("fugu-max"));
    }

    #[test]
    fn model_ref_parses_provider_colon_model_and_aliases() {
        assert_eq!(
            ModelRef::parse("openrouter:anthropic/claude-sonnet-4"),
            Some(ModelRef {
                provider: "openrouter".into(),
                model: "anthropic/claude-sonnet-4".into(),
            })
        );
        assert_eq!(
            ModelRef::parse("claude:claude-sonnet-4-20250514"),
            Some(ModelRef {
                provider: "anthropic".into(),
                model: "claude-sonnet-4-20250514".into(),
            })
        );
        assert_eq!(
            ModelRef::parse("google:gemini-2.5-pro"),
            Some(ModelRef {
                provider: "gemini".into(),
                model: "gemini-2.5-pro".into(),
            })
        );
        assert_eq!(
            ModelRef::parse("local:qwen3-coder-30b").unwrap().to_string(),
            "local:qwen3-coder-30b"
        );
        // OpenRouter org/model slugs must NOT be treated as provider prefixes.
        assert_eq!(ModelRef::parse("anthropic/claude-sonnet-4"), None);
        assert_eq!(ModelRef::parse("unknown:model"), None);
        assert_eq!(ModelRef::parse("gemini:  "), None);
    }

    #[test]
    fn role_route_resolves_by_provider_or_base_url() {
        let by_prov = RoleRoute {
            provider: Some("google".into()),
            base_url: String::new(),
            model: "gemini-2.5-flash".into(),
            api_key_env: None,
            reasoning_effort: None,
        };
        let (url, _, wire) = by_prov.resolved_endpoint().unwrap();
        assert!(url.contains("generativelanguage.googleapis.com"), "{url}");
        assert_eq!(wire, crate::client::http::WireApi::ChatCompletions);

        let local_route = RoleRoute {
            provider: None,
            base_url: "http://127.0.0.1:8080/v1".into(),
            model: "qwen3-8b".into(),
            api_key_env: None,
            reasoning_effort: None,
        };
        let (url, key, wire) = local_route.resolved_endpoint().unwrap();
        assert_eq!(url, "http://127.0.0.1:8080/v1");
        assert_eq!(key, "");
        assert_eq!(wire, crate::client::http::WireApi::ChatCompletions);
    }
}
