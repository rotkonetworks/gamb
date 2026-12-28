//! HTTP client for external plastic-memory inference servers (e.g. `inkling_serve`).
//!
//! Keeps `gamb-core` free of GPU, ROCm, or GGUF dependencies while letting the
//! harness queue waking episodes, trigger sleep consolidation, and probe
//! J-space familiarity over `/v1/memory/*`.

use std::time::Duration;

use anyhow::Context;
use serde::Deserialize;
use serde_json::json;

const DEFAULT_TIMEOUT: Duration = Duration::from_secs(30);
const SLEEP_TIMEOUT: Duration = Duration::from_secs(300);
/// Upper bound on structured episodes consolidated from a single compaction summary.
const MAX_CONSOLIDATE_EPISODES: usize = 24;

/// One waking episode queued for sleep consolidation into plastic weights.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ObserveEpisode {
    /// Prompt or cue text representing the retrieval trigger.
    pub cue: String,
    /// Target continuation text to consolidate.
    pub target: String,
    /// Optional paraphrase cues bound to the same target.
    pub paraphrases: Vec<String>,
}

/// Optional hyperparameters sent to `POST /v1/memory/sleep`.
#[derive(Debug, Clone, Default)]
pub struct SleepRequest {
    /// Number of gradient steps per consolidated episode.
    pub steps: Option<usize>,
    /// Base AdamW learning rate for consolidation updates.
    pub lr: Option<f32>,
}

/// Summary returned by `POST /v1/memory/sleep`.
#[derive(Debug, Clone, Deserialize)]
pub struct SleepReport {
    /// Number of queued episodes consolidated in this cycle.
    pub consolidated: usize,
    /// Number of fresh specialist banks spawned during consolidation.
    #[serde(default)]
    pub spawned_banks: usize,
    /// Total active specialist banks after sleep.
    #[serde(default)]
    pub total_banks: usize,
    /// Total consolidated facts stored across all banks.
    #[serde(default)]
    pub total_facts: usize,
    /// Current primal-dual base-preservation shadow price lambda.
    #[serde(default)]
    pub dual_lambda: f32,
    /// Checkpoint path persisted after sleep, when available.
    #[serde(default)]
    pub saved_path: Option<String>,
}

/// Current state returned by `GET /v1/memory/status`.
#[derive(Debug, Clone, Deserialize)]
pub struct MemoryStatus {
    /// Whether plastic memory is enabled on the remote server.
    pub enabled: bool,
    /// Number of active specialist banks.
    #[serde(default)]
    pub banks: usize,
    /// Total consolidated facts stored across all banks.
    #[serde(default)]
    pub total_facts: usize,
    /// Number of volatile waking episodes waiting for sleep.
    #[serde(default)]
    pub waking_queue: usize,
    /// Current primal-dual shadow price lambda.
    #[serde(default)]
    pub dual_lambda: f32,
    /// Path to the persisted `RPM1` checkpoint, when reported.
    #[serde(default)]
    pub checkpoint_path: Option<String>,
    /// Total waking observations written into the J-space CMM hippocampus.
    #[serde(default)]
    pub cmm_writes: u64,
    /// Number of active CMM LTM slots.
    #[serde(default)]
    pub cmm_active_slots: usize,
}

/// Familiarity probe returned by `POST /v1/memory/probe`.
#[derive(Debug, Clone, Deserialize)]
pub struct ProbeReport {
    /// Matched specialist bank index, or `None` if abstained.
    #[serde(default)]
    pub routed_bank: Option<usize>,
    /// Cosine similarity to the matched bank's J-space prototype.
    #[serde(default)]
    pub cos_sim: f32,
    /// Unsupervised uncertainty-gate multiplier in `[0, 1]`.
    #[serde(default)]
    pub gate: f32,
    /// Live J-space CMM familiarity score in `[0, 1]`.
    #[serde(default)]
    pub cmm_familiarity: f32,
    /// Live J-space CMM prediction-error surprise in `[0, 1]`.
    #[serde(default)]
    pub cmm_surprise: f32,
    /// Top base-model next tokens before plastic delta.
    #[serde(default)]
    pub top_base: Vec<String>,
    /// Top next tokens after applying the gated plastic delta.
    #[serde(default)]
    pub top_plastic: Vec<String>,
}

/// Client for `/v1/memory/*` endpoints on a local `modgrad-serve` instance.
#[derive(Debug, Clone)]
pub struct PlasticMemoryClient {
    base_url: String,
    http: reqwest::Client,
}

impl PlasticMemoryClient {
    /// Create a client targeting the server origin `base_url` (trailing `/v1` stripped).
    ///
    /// # Errors
    /// Returns an error if `base_url` is empty or the HTTP client cannot be built.
    pub fn new(base_url: impl Into<String>) -> anyhow::Result<Self> {
        let raw = base_url.into();
        let trimmed = raw.trim().trim_end_matches('/');
        let origin = trimmed.strip_suffix("/v1").unwrap_or(trimmed);
        if origin.is_empty() {
            anyhow::bail!("plastic memory base_url must not be empty");
        }
        let http = reqwest::Client::builder()
            .timeout(DEFAULT_TIMEOUT)
            .build()
            .context("build plastic memory HTTP client")?;
        Ok(Self {
            base_url: origin.to_owned(),
            http,
        })
    }

    /// Build a client from `GAMB_PLASTIC_MEMORY_URL` or `MODGRAD_MEMORY_URL`.
    ///
    /// # Errors
    /// Returns an error if the env var is set to an invalid client configuration.
    pub fn from_env() -> anyhow::Result<Option<Self>> {
        let val = std::env::var("GAMB_PLASTIC_MEMORY_URL")
            .or_else(|_| std::env::var("MODGRAD_MEMORY_URL"))
            .ok();
        let Some(url) = val else {
            return Ok(None);
        };
        if url.trim().is_empty() {
            return Ok(None);
        }
        Ok(Some(Self::new(url)?))
    }

    /// Build a client from `[runtime.plastic_memory]` when both `enabled` and
    /// `consolidate_on_compact` are set.
    ///
    /// # Errors
    /// Returns an error if the configured `base_url` is invalid.
    pub fn from_config(
        cfg: &crate::project_config::PlasticMemoryConfig,
    ) -> anyhow::Result<Option<Self>> {
        if !cfg.enabled || !cfg.consolidate_on_compact {
            return Ok(None);
        }
        let Some(raw) = cfg.base_url.as_deref() else {
            return Ok(None);
        };
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Ok(None);
        }
        Ok(Some(Self::new(trimmed)?))
    }

    /// Resolve a client from environment variables first, falling back to
    /// `[runtime.plastic_memory]` in the global user config.
    ///
    /// # Errors
    /// Returns an error if the environment variable or config section is invalid.
    pub fn from_env_or_global_config() -> anyhow::Result<Option<Self>> {
        if let Some(client) = Self::from_env()? {
            return Ok(Some(client));
        }
        let Some(path) = crate::project_config::global_config_path() else {
            return Ok(None);
        };
        let cfg = crate::project_config::PlasticMemoryConfig::load(&path)
            .with_context(|| format!("load plastic memory config from {}", path.display()))?;
        Self::from_config(&cfg)
    }

    /// Return the normalized server origin URL.
    pub fn base_url(&self) -> &str {
        &self.base_url
    }

    /// Fetch plastic-memory status from `GET /v1/memory/status`.
    ///
    /// # Errors
    /// Returns an error on transport failure, non-2xx status, or invalid JSON.
    pub async fn status(&self) -> anyhow::Result<MemoryStatus> {
        let url = format!("{}/v1/memory/status", self.base_url);
        let resp = self
            .http
            .get(url)
            .send()
            .await
            .context("GET /v1/memory/status")?
            .error_for_status()
            .context("GET /v1/memory/status returned error")?;
        resp.json().await.context("parse /v1/memory/status JSON")
    }

    /// Queue one waking episode in remote RAM via `POST /v1/memory/observe`.
    ///
    /// # Errors
    /// Returns an error on transport failure, non-2xx status, or invalid JSON.
    pub async fn observe(&self, episode: &ObserveEpisode) -> anyhow::Result<usize> {
        let url = format!("{}/v1/memory/observe", self.base_url);
        let body = json!({
            "cue": episode.cue,
            "target": episode.target,
            "paraphrases": episode.paraphrases,
        });
        let resp = self
            .http
            .post(url)
            .json(&body)
            .send()
            .await
            .context("POST /v1/memory/observe")?
            .error_for_status()
            .context("POST /v1/memory/observe returned error")?;
        let val: serde_json::Value = resp.json().await.context("parse /v1/memory/observe JSON")?;
        let queued = val
            .get("queued")
            .and_then(serde_json::Value::as_u64)
            .unwrap_or(0);
        Ok(usize::try_from(queued).unwrap_or(usize::MAX))
    }

    /// Run sleep consolidation on queued episodes via `POST /v1/memory/sleep`.
    ///
    /// # Errors
    /// Returns an error on transport failure, non-2xx status, or invalid JSON.
    pub async fn sleep(&self, request: &SleepRequest) -> anyhow::Result<SleepReport> {
        let url = format!("{}/v1/memory/sleep", self.base_url);
        let mut payload = serde_json::Map::new();
        if let Some(steps) = request.steps {
            payload.insert("steps".to_owned(), json!(steps));
        }
        if let Some(lr) = request.lr {
            payload.insert("lr".to_owned(), json!(lr));
        }
        let resp = self
            .http
            .post(url)
            .timeout(SLEEP_TIMEOUT)
            .json(&serde_json::Value::Object(payload))
            .send()
            .await
            .context("POST /v1/memory/sleep")?
            .error_for_status()
            .context("POST /v1/memory/sleep returned error")?;
        resp.json().await.context("parse /v1/memory/sleep JSON")
    }

    /// Probe base vs plastic familiarity via `POST /v1/memory/probe`.
    ///
    /// # Errors
    /// Returns an error on transport failure, non-2xx status, or invalid JSON.
    pub async fn probe(&self, query: &str) -> anyhow::Result<ProbeReport> {
        let url = format!("{}/v1/memory/probe", self.base_url);
        let resp = self
            .http
            .post(url)
            .json(&json!({ "query": query }))
            .send()
            .await
            .context("POST /v1/memory/probe")?
            .error_for_status()
            .context("POST /v1/memory/probe returned error")?;
        resp.json().await.context("parse /v1/memory/probe JSON")
    }

    /// Extract structured episodes from `notes`, queue up to
    /// [`MAX_CONSOLIDATE_EPISODES`] via `observe`, and consolidate via `sleep`.
    ///
    /// Returns `Ok(None)` without contacting the server when `notes` yields no
    /// structured episodes.
    ///
    /// # Errors
    /// Returns an error if any `observe` or `sleep` call fails.
    pub async fn consolidate_notes(
        &self,
        notes: &str,
        request: &SleepRequest,
    ) -> anyhow::Result<Option<SleepReport>> {
        let episodes = extract_note_episodes(notes);
        if episodes.is_empty() {
            return Ok(None);
        }
        for ep in episodes.iter().take(MAX_CONSOLIDATE_EPISODES) {
            self.observe(ep).await?;
        }
        self.sleep(request).await.map(Some)
    }
}

/// Extract structured cue/target episodes from Markdown notes or compaction summaries.
///
/// Recognizes `Cue => Target`, `- Key: Value`, and `Key: Value` lines while
/// ignoring blank lines, headings, comments, fenced code blocks, bare URLs,
/// and overly long lines.
pub fn extract_note_episodes(notes: &str) -> Vec<ObserveEpisode> {
    let mut out = Vec::new();
    let mut in_code_fence = false;
    for raw in notes.lines() {
        let line = raw.trim();
        if line.starts_with("```") {
            in_code_fence = !in_code_fence;
            continue;
        }
        if in_code_fence || line.is_empty() || line.starts_with('#') || line.starts_with("//") {
            continue;
        }
        let line = line
            .strip_prefix("- ")
            .or_else(|| line.strip_prefix("* "))
            .unwrap_or(line)
            .trim();
        let pair = line
            .split_once("=>")
            .or_else(|| line.split_once(':'));
        let Some((lhs, rhs)) = pair else {
            continue;
        };
        let cue = lhs.trim();
        let target = rhs.trim();
        if cue.is_empty()
            || target.is_empty()
            || target.starts_with("//")
            || cue.len() > 160
            || target.len() > 120
        {
            continue;
        }
        out.push(ObserveEpisode {
            cue: format!("{cue}:"),
            target: format!(" {target}"),
            paraphrases: Vec::new(),
        });
    }
    out
}

#[cfg(test)]
mod tests {
    use wiremock::matchers::method;
    use wiremock::matchers::path;
    use wiremock::Mock;
    use wiremock::MockServer;
    use wiremock::ResponseTemplate;

    use super::*;

    #[test]
    fn extract_note_episodes_parses_bullets_and_arrows() {
        let notes = "\
# Decisions
- Deploy host: bkk06
// ignore comment
Project codename => Cobalt-7
Bare line without delimiter
";
        let eps = extract_note_episodes(notes);
        assert_eq!(eps.len(), 2);
        assert_eq!(eps[0].cue, "Deploy host:");
        assert_eq!(eps[0].target, " bkk06");
        assert_eq!(eps[1].cue, "Project codename:");
        assert_eq!(eps[1].target, " Cobalt-7");
    }

    #[test]
    fn extract_note_episodes_skips_code_fences_and_bare_urls() {
        let notes = format!(
            "```toml\ninside: fence\n```\nhttps://example.com/path\nhttp://127.0.0.1:8088\n{}: ok\nshort: {}\n- Valid key: valid value\n",
            "a".repeat(161),
            "b".repeat(121),
        );
        let eps = extract_note_episodes(&notes);
        assert_eq!(eps.len(), 1);
        assert_eq!(eps[0].cue, "Valid key:");
        assert_eq!(eps[0].target, " valid value");
    }

    #[test]
    fn from_config_respects_enabled_and_consolidate_flags() {
        use crate::project_config::PlasticMemoryConfig;

        let base = PlasticMemoryConfig {
            enabled: false,
            base_url: Some("http://127.0.0.1:8088".to_owned()),
            consolidate_on_compact: true,
        };
        assert!(PlasticMemoryClient::from_config(&base).unwrap().is_none());

        let no_compact = PlasticMemoryConfig {
            enabled: true,
            consolidate_on_compact: false,
            ..base
        };
        assert!(PlasticMemoryClient::from_config(&no_compact)
            .unwrap()
            .is_none());

        let empty_url = PlasticMemoryConfig {
            enabled: true,
            base_url: Some("   ".to_owned()),
            consolidate_on_compact: true,
        };
        assert!(PlasticMemoryClient::from_config(&empty_url)
            .unwrap()
            .is_none());

        let on = PlasticMemoryConfig {
            enabled: true,
            base_url: Some("http://127.0.0.1:8088/v1".to_owned()),
            consolidate_on_compact: true,
        };
        let client = PlasticMemoryClient::from_config(&on).unwrap().unwrap();
        assert_eq!(client.base_url(), "http://127.0.0.1:8088");
    }

    #[tokio::test]
    async fn consolidate_notes_observes_and_sleeps_against_mock() {
        let server = MockServer::start().await;

        Mock::given(method("POST"))
            .and(path("/v1/memory/observe"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "queued": 1
            })))
            .expect(2)
            .mount(&server)
            .await;

        Mock::given(method("POST"))
            .and(path("/v1/memory/sleep"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "consolidated": 2,
                "spawned_banks": 1,
                "total_banks": 1,
                "total_facts": 2,
                "dual_lambda": 0.05,
                "saved_path": "/tmp/test.rpm1"
            })))
            .expect(1)
            .mount(&server)
            .await;

        let client = PlasticMemoryClient::new(server.uri()).unwrap();
        let empty = client
            .consolidate_notes("plain prose without structured facts", &SleepRequest::default())
            .await
            .unwrap();
        assert!(empty.is_none());

        let notes = "- Deploy host: bkk06\nCodename => Cobalt\n";
        let rep = client
            .consolidate_notes(notes, &SleepRequest::default())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(rep.consolidated, 2);
        assert_eq!(rep.total_facts, 2);
    }

    #[tokio::test]
    async fn client_roundtrips_status_observe_sleep_and_probe() {
        let server = MockServer::start().await;

        Mock::given(method("GET"))
            .and(path("/v1/memory/status"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "enabled": true,
                "banks": 2,
                "total_facts": 5,
                "waking_queue": 1,
                "dual_lambda": 0.12,
                "checkpoint_path": "/tmp/test.rpm1",
                "cmm_writes": 4,
                "cmm_active_slots": 2
            })))
            .mount(&server)
            .await;

        Mock::given(method("POST"))
            .and(path("/v1/memory/observe"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "queued": 2
            })))
            .mount(&server)
            .await;

        Mock::given(method("POST"))
            .and(path("/v1/memory/sleep"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "consolidated": 2,
                "spawned_banks": 1,
                "total_banks": 3,
                "total_facts": 7,
                "dual_lambda": 0.08,
                "saved_path": "/tmp/test.rpm1"
            })))
            .mount(&server)
            .await;

        Mock::given(method("POST"))
            .and(path("/v1/memory/probe"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "routed_bank": 1,
                "cos_sim": 0.92,
                "gate": 1.0,
                "cmm_familiarity": 0.94,
                "cmm_surprise": 0.06,
                "top_base": ["?"],
                "top_plastic": [" bkk06"]
            })))
            .mount(&server)
            .await;

        let client = PlasticMemoryClient::new(format!("{}/v1", server.uri())).unwrap();
        assert_eq!(client.base_url(), server.uri());

        let st = client.status().await.unwrap();
        assert!(st.enabled);
        assert_eq!(st.banks, 2);
        assert_eq!(st.total_facts, 5);
        assert_eq!(st.cmm_writes, 4);
        assert_eq!(st.cmm_active_slots, 2);

        let queued = client
            .observe(&ObserveEpisode {
                cue: "Deploy host:".to_owned(),
                target: " bkk06".to_owned(),
                paraphrases: vec!["Where do we deploy?".to_owned()],
            })
            .await
            .unwrap();
        assert_eq!(queued, 2);

        let rep = client
            .sleep(&SleepRequest {
                steps: Some(20),
                lr: Some(1.5e-3),
            })
            .await
            .unwrap();
        assert_eq!(rep.consolidated, 2);
        assert_eq!(rep.spawned_banks, 1);
        assert_eq!(rep.total_facts, 7);

        let probe = client.probe("Deploy host:").await.unwrap();
        assert_eq!(probe.routed_bank, Some(1));
        assert!((probe.cmm_familiarity - 0.94).abs() < 1e-6);
        assert!((probe.cmm_surprise - 0.06).abs() < 1e-6);
        assert_eq!(probe.top_plastic, vec![" bkk06".to_owned()]);
    }
}
