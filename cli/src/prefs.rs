//! The persisted `/model` pick, in `$GAMB_HOME/state.json`.
//!
//! Not in `config.toml`: that file is hand-authored, and rewriting it on every
//! pick would destroy its comments and formatting.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};

const STATE_FILE_NAME: &str = "state.json";

/// Per-provider persisted model and reasoning effort.
#[derive(Debug, Clone, Default, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ProviderModelPref {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_effort: Option<String>,
}

/// The persisted CLI state.
#[derive(Debug, Clone, Default, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ModelPrefs {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// Absent means the model's first level.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_effort: Option<String>,
    /// Default provider id persisted by `gamb login` / onboarding.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub provider: Option<String>,
    /// Saved model/effort selections scoped by provider id.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub provider_models: BTreeMap<String, ProviderModelPref>,
    /// Ordered multi-provider failover pool persisted by `/pool`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub pool: Vec<String>,
}

impl ModelPrefs {
    /// Saved `(model, reasoning_effort)` for `provider_id`, avoiding leaking
    /// one provider's model into another.
    pub fn model_for(&self, provider_id: Option<&str>) -> (Option<String>, Option<String>) {
        if let Some(id) = provider_id {
            if let Some(entry) = self.provider_models.get(id) {
                return (entry.model.clone(), entry.reasoning_effort.clone());
            }
            if self
                .provider
                .as_deref()
                .is_some_and(|saved| saved.eq_ignore_ascii_case(id))
            {
                return (self.model.clone(), self.reasoning_effort.clone());
            }
            return (None, None);
        }
        (self.model.clone(), self.reasoning_effort.clone())
    }
}

fn state_file_path() -> Option<PathBuf> {
    // The config path helper owns the `$GAMB_HOME` resolution.
    let config = sakanacode_core::project_config::global_config_path()?;
    Some(config.parent()?.join(STATE_FILE_NAME))
}

/// The write target: always under the `$GAMB_HOME` directory, even before it
/// exists, so a pick migrates a pre-rebrand state file on the next save.
fn state_file_path_for_write() -> Option<PathBuf> {
    let config = sakanacode_core::project_config::global_config_path_for_write()?;
    Some(config.parent()?.join(STATE_FILE_NAME))
}

/// The saved defaults; a missing or malformed file reads as empty rather than
/// failing startup.
pub fn load() -> ModelPrefs {
    state_file_path()
        .map(|path| load_from(&path))
        .unwrap_or_default()
}

/// Persist a `/model` pick as the default for `provider_id` (and top-level
/// when `provider_id` is `None` or matches the saved default provider).
pub fn save_for_provider(
    provider_id: Option<&str>,
    model: &str,
    effort: Option<&str>,
) -> Result<()> {
    let path = state_file_path_for_write().context("no home directory for the state file")?;
    save_for_provider_to(&path, provider_id, model, effort)
}

/// Persist the chosen provider id as the default for future runs.
pub fn save_provider(provider: &str) -> Result<()> {
    let path = state_file_path_for_write().context("no home directory for the state file")?;
    save_provider_to(&path, provider)
}

/// Persist the ordered multi-provider failover pool (empty disables it).
pub fn save_pool(pool: &[String]) -> Result<()> {
    let path = state_file_path_for_write().context("no home directory for the state file")?;
    save_pool_to(&path, pool)
}

fn load_from(path: &Path) -> ModelPrefs {
    std::fs::read_to_string(path)
        .ok()
        .and_then(|text| serde_json::from_str(&text).ok())
        .unwrap_or_default()
}

/// Atomic write (temp file + rename): a crash mid-write must not leave an
/// unparseable state file.
fn write_prefs(path: &Path, prefs: &ModelPrefs) -> Result<()> {
    let json = serde_json::to_string_pretty(prefs).context("serialize model default")?;
    let parent = path.parent().context("state file has no parent dir")?;
    std::fs::create_dir_all(parent)
        .with_context(|| format!("create state dir {}", parent.display()))?;
    let tmp = path.with_extension("json.tmp");
    std::fs::write(&tmp, json).with_context(|| format!("write {}", tmp.display()))?;
    std::fs::rename(&tmp, path).with_context(|| format!("rename into {}", path.display()))?;
    Ok(())
}

fn save_to(path: &Path, model: &str, effort: Option<&str>) -> Result<()> {
    let mut prefs = load_from(path);
    prefs.model = Some(model.to_owned());
    prefs.reasoning_effort = effort.map(str::to_owned);
    write_prefs(path, &prefs)
}

fn save_for_provider_to(
    path: &Path,
    provider_id: Option<&str>,
    model: &str,
    effort: Option<&str>,
) -> Result<()> {
    let Some(id) = provider_id else {
        return save_to(path, model, effort);
    };
    let mut prefs = load_from(path);
    prefs.provider_models.insert(
        id.to_owned(),
        ProviderModelPref {
            model: Some(model.to_owned()),
            reasoning_effort: effort.map(str::to_owned),
        },
    );
    if prefs
        .provider
        .as_deref()
        .is_some_and(|saved| saved.eq_ignore_ascii_case(id))
    {
        prefs.model = Some(model.to_owned());
        prefs.reasoning_effort = effort.map(str::to_owned);
    }
    write_prefs(path, &prefs)
}

fn save_provider_to(path: &Path, provider: &str) -> Result<()> {
    let mut prefs = load_from(path);
    prefs.provider = Some(provider.to_owned());
    write_prefs(path, &prefs)
}

fn save_pool_to(path: &Path, pool: &[String]) -> Result<()> {
    let mut prefs = load_from(path);
    prefs.pool = pool.to_vec();
    write_prefs(path, &prefs)
}

#[cfg(test)]
mod tests {
    //! Path-parametrized internals only — no env mutation, so these run
    //! safely in parallel.

    use super::*;

    fn temp_state() -> std::path::PathBuf {
        use std::sync::atomic::{AtomicU64, Ordering};
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let seq = SEQ.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!("sakanacode-prefs-test-{nanos}-{seq}/state.json"))
    }

    #[test]
    fn round_trips_model_and_effort() {
        let path = temp_state();
        save_to(&path, "fugu-ultra", Some("xhigh")).expect("save");
        let prefs = load_from(&path);
        assert_eq!(prefs.model.as_deref(), Some("fugu-ultra"));
        assert_eq!(prefs.reasoning_effort.as_deref(), Some("xhigh"));

        // Re-saving with no effort drops the key entirely.
        save_to(&path, "fugu", None).expect("re-save");
        let prefs = load_from(&path);
        assert_eq!(prefs.model.as_deref(), Some("fugu"));
        assert_eq!(prefs.reasoning_effort, None);
        let raw = std::fs::read_to_string(&path).unwrap();
        assert!(!raw.contains("reasoningEffort"), "absent key stays absent");

        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }

    #[test]
    fn missing_or_malformed_state_reads_as_empty() {
        let path = temp_state();
        assert_eq!(load_from(&path), ModelPrefs::default(), "missing file");
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, "{ not valid json ]").unwrap();
        assert_eq!(load_from(&path), ModelPrefs::default(), "malformed file");
        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }

    /// Saving a pick must never rewrite the hand-authored config.toml.
    #[test]
    fn saving_never_touches_the_config_file() {
        let path = temp_state();
        let config = path.parent().unwrap().join("config.toml");
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        let hand_edited = "# my middleware setup\n[runtime.middleware]\nenabled = false\n";
        std::fs::write(&config, hand_edited).unwrap();

        save_to(&path, "fugu", Some("xhigh")).expect("save");

        assert_eq!(
            std::fs::read_to_string(&config).unwrap(),
            hand_edited,
            "config.toml must stay byte-identical, comments included"
        );
        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }

    #[test]
    fn provider_and_model_prefs_do_not_clobber_each_other() {
        let path = temp_state();
        save_provider_to(&path, "venice").expect("save provider");
        save_to(&path, "qwen3-coder", Some("high")).expect("save model");
        let prefs = load_from(&path);
        assert_eq!(prefs.provider.as_deref(), Some("venice"));
        assert_eq!(prefs.model.as_deref(), Some("qwen3-coder"));
        assert_eq!(prefs.reasoning_effort.as_deref(), Some("high"));

        save_provider_to(&path, "openrouter").expect("update provider");
        let prefs = load_from(&path);
        assert_eq!(prefs.provider.as_deref(), Some("openrouter"));
        assert_eq!(prefs.model.as_deref(), Some("qwen3-coder"));
        assert_eq!(prefs.reasoning_effort.as_deref(), Some("high"));

        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }

    #[test]
    fn provider_models_stay_isolated_per_provider() {
        let path = temp_state();
        save_provider_to(&path, "openrouter").expect("set default provider");
        save_for_provider_to(&path, Some("openrouter"), "anthropic/claude-sonnet-4", Some("high"))
            .expect("save openrouter model");
        save_for_provider_to(&path, Some("local"), "qwen3-coder-30b", Some("low"))
            .expect("save local model");
        save_for_provider_to(&path, Some("anthropic"), "claude-sonnet-4-20250514", Some("xhigh"))
            .expect("save anthropic model");

        let prefs = load_from(&path);
        assert_eq!(
            prefs.model_for(Some("openrouter")),
            (Some("anthropic/claude-sonnet-4".to_owned()), Some("high".to_owned()))
        );
        assert_eq!(
            prefs.model_for(Some("local")),
            (Some("qwen3-coder-30b".to_owned()), Some("low".to_owned()))
        );
        assert_eq!(
            prefs.model_for(Some("anthropic")),
            (Some("claude-sonnet-4-20250514".to_owned()), Some("xhigh".to_owned()))
        );
        // Provider with no saved entry never inherits another provider's model.
        assert_eq!(prefs.model_for(Some("venice")), (None, None));
        // Updating non-default provider does not overwrite top-level default.
        assert_eq!(prefs.model.as_deref(), Some("anthropic/claude-sonnet-4"));
        assert_eq!(prefs.reasoning_effort.as_deref(), Some("high"));

        let pool = vec!["local".to_owned(), "anthropic".to_owned(), "gemini".to_owned()];
        save_pool_to(&path, &pool).expect("save pool");
        let after = load_from(&path);
        assert_eq!(after.pool, pool);
        assert_eq!(after.provider.as_deref(), Some("openrouter"));
        assert_eq!(after.model.as_deref(), Some("anthropic/claude-sonnet-4"));

        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }
}
