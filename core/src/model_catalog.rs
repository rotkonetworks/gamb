//! The active provider's models: read from the `models.json` cache at first
//! use, then replaced by each successful `/models` fetch.
//!
//! Lookup is exact-id only: an id missing from the list falls back to
//! conservative defaults rather than inheriting a family's values.
//!
//! The auto-compaction limit leaves headroom below the window because the
//! compaction trigger only runs at turn boundaries — a tool-heavy turn grows
//! the context well past the point where the check last looked.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::{LazyLock, Once, RwLock};

use serde::{Deserialize, Serialize};

use crate::client::LlmError;
use crate::constants::agent::{AUTO_COMPACT_WINDOW_PERCENT, FALLBACK_AUTO_COMPACT_TOKEN_LIMIT};
use crate::constants::path::{LEGACY_SAKANA_DIR, MODELS_CACHE_FILE};
use crate::providers;

static ACTIVE_PROVIDER: LazyLock<RwLock<String>> =
    LazyLock::new(|| RwLock::new(providers::active().id.to_ascii_lowercase()));

static MODELS: LazyLock<RwLock<BTreeMap<String, Vec<ModelMetadata>>>> = LazyLock::new(|| {
    let mut map = BTreeMap::new();
    let initial = providers::active().id.to_ascii_lowercase();
    let cached = load_cached_models(&initial);
    map.insert(initial, cached);
    RwLock::new(map)
});

fn load_cached_models(provider_id: &str) -> Vec<ModelMetadata> {
    // Prefer the `.gamb` cache; a still-unmigrated `.sakana` cache is the
    // only copy of fetched lists until the next refresh overwrites it.
    let mut cached = cache_path().map_or_default(|path| CacheFile::read(&path).take(provider_id));
    if cached.is_empty() {
        cached =
            legacy_cache_path().map_or_default(|path| CacheFile::read(&path).take(provider_id));
    }
    cached
}

/// Select the active provider for the in-memory model catalog and lazily load
/// its cached list without discarding other providers' in-memory catalogs.
pub fn select_provider(provider_id: &str) {
    let key = provider_id.to_ascii_lowercase();
    {
        let mut active = ACTIVE_PROVIDER.write().unwrap();
        if *active != key {
            *active = key.clone();
        }
    }
    let already_loaded = MODELS.read().unwrap().contains_key(&key);
    if !already_loaded {
        let cached = load_cached_models(&key);
        MODELS.write().unwrap().entry(key).or_insert(cached);
    }
}

/// The provider id currently backing the in-memory model catalog.
pub fn active_provider_id() -> String {
    ACTIVE_PROVIDER.read().unwrap().clone()
}

/// One model from `/models`, including local overrides, stored in `models.json`.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct ModelMetadata {
    pub id: String,
    /// Context window the endpoint reports.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context_window: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub is_representative: Option<bool>,
    /// Whether the model should appear first in the picker.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub is_preferred: Option<bool>,
    /// If True, this model will not be registered in Sakana Code.
    #[serde(default)]
    pub disabled: bool,
}

impl ModelMetadata {
    /// One `/models` item. Metadata stays untyped so a malformed value only
    /// drops that field: failing the listing would also fail the GUI's API key
    /// check.
    pub(crate) fn from_json_value(value: serde_json::Value) -> serde_json::Result<Self> {
        #[derive(Deserialize)]
        struct Item {
            id: String,
            #[serde(default)]
            context_window: serde_json::Value,
            #[serde(default)]
            max_model_len: serde_json::Value,
            #[serde(default)]
            meta: serde_json::Value,
            #[serde(default)]
            is_representative: serde_json::Value,
            #[serde(default)]
            is_preferred: serde_json::Value,
            #[serde(default)]
            disabled: serde_json::Value,
        }

        let item: Item = serde_json::from_value(value)?;
        Ok(Self {
            id: item.id.trim().to_owned(),
            context_window: item
                .context_window
                .as_u64()
                .or_else(|| item.max_model_len.as_u64())
                .or_else(|| item.meta.get("n_ctx").and_then(serde_json::Value::as_u64))
                .filter(|&w| w > 0),
            is_representative: item.is_representative.as_bool(),
            is_preferred: item.is_preferred.as_bool(),
            disabled: item.disabled.as_bool().unwrap_or_default(),
        })
    }
}

/// Compute the auto-compaction limit as a share of the context window.
///
/// Use `u128` so even `u64::MAX` cannot overflow during multiplication.
const fn limit_for_window(context_window: u64) -> u64 {
    (context_window as u128 * AUTO_COMPACT_WINDOW_PERCENT as u128 / 100) as u64
}

/// Fetch the active provider's models, then store and cache them. Returns the
/// ids in listing order.
pub async fn refresh(api_key: &str) -> Result<Vec<String>, LlmError> {
    refresh_for(providers::active(), api_key).await
}

/// Fetch `provider`'s models, then store and cache them under `provider.id`.
/// Returns the ids in listing order.
pub async fn refresh_for(
    provider: &providers::Provider,
    api_key: &str,
) -> Result<Vec<String>, LlmError> {
    let fetched = provider.list_models(api_key).await?;
    let ids = fetched.iter().map(|m| m.id.clone()).collect();
    update_for(&provider.id, fetched);
    Ok(ids)
}

/// Replace the active provider's models with a fetched list. The write lock
/// spans the cache update, so two refreshes can't interleave it.
#[cfg(test)]
#[allow(dead_code)]
pub(crate) fn update(fetched: Vec<ModelMetadata>) {
    update_for(&active_provider_id(), fetched);
}

fn update_for(provider_id: &str, fetched: Vec<ModelMetadata>) {
    let key = provider_id.to_ascii_lowercase();
    let mut models = MODELS.write().unwrap();
    if let Some(path) = cache_path_for_write() {
        save(&path, provider_id, &fetched);
    }
    models.insert(key, fetched);
}

/// Model ids cached or fetched for `provider_id`, in listing order.
pub fn model_ids_for(provider_id: &str) -> Vec<String> {
    let key = provider_id.to_ascii_lowercase();
    if let Some(list) = MODELS.read().unwrap().get(&key) {
        return list.iter().map(|m| m.id.clone()).collect();
    }
    let cached = load_cached_models(&key);
    let ids = cached.iter().map(|m| m.id.clone()).collect();
    MODELS.write().unwrap().entry(key).or_insert(cached);
    ids
}

/// The active provider's model ids, cached or fetched, in listing order.
pub fn model_ids() -> Vec<String> {
    model_ids_for(&active_provider_id())
}

/// The efforts `model_id` accepts for `provider_id`, or the active catalog
/// provider when `provider_id` is `None`.
pub fn reasoning_efforts_for(provider_id: Option<&str>, model_id: &str) -> Vec<String> {
    let provider = provider_id
        .and_then(providers::by_id)
        .or_else(|| providers::by_id(&active_provider_id()))
        .unwrap_or_else(|| providers::active().clone());
    provider.efforts_for(model_id).to_vec()
}

/// The efforts `model_id` accepts, from `providers.json`.
pub fn reasoning_efforts(model_id: &str) -> Vec<String> {
    reasoning_efforts_for(None, model_id)
}

/// Whether a picker should list `model_id`: anything its provider doesn't mark
/// `false`, since only Sakana AI reports the flag.
pub fn is_representative(model_id: &str) -> bool {
    read_model(model_id, |model| model.is_representative).unwrap_or(true)
}

/// Exact-id lookup. `None` for models not in the catalog; callers use the
/// `FALLBACK_*` constants.
pub fn lookup(model_id: &str) -> Option<ModelMetadata> {
    read_model(model_id, |model| Some(model.clone()))
}

/// Get the model's reported context window, or zero when it is unknown.
pub fn context_window(model_id: Option<&str>) -> u64 {
    model_id
        .and_then(|id| read_model(id, |model| model.context_window.filter(|&w| w > 0)))
        .unwrap_or(0)
}

/// Whether `model_id` should appear first in the picker; absent means false.
pub fn is_preferred(model_id: &str) -> bool {
    read_model(model_id, |model| model.is_preferred).unwrap_or(false)
}

/// `model_id`'s entry for the active provider, read under the lock; only what
/// `f` returns escapes.
fn read_model<T>(model_id: &str, f: impl FnOnce(&ModelMetadata) -> Option<T>) -> Option<T> {
    let key = active_provider_id();
    MODELS
        .read()
        .unwrap()
        .get(&key)
        .and_then(|list| list.iter().find(|m| m.id == model_id))
        .and_then(f)
}

/// The default auto-compaction limit for a model: a share of its window, or the
/// conservative fallback when that's unknown.
fn default_auto_compact_limit(model_id: &str) -> u64 {
    read_model(model_id, |model| model.context_window.filter(|&w| w > 0))
        .map_or(FALLBACK_AUTO_COMPACT_TOKEN_LIMIT, limit_for_window)
}

/// The auto-compaction limit for a model, honoring an optional user override.
///
/// The override can lower the trigger but not raise it past the model's
/// default limit (warned when clamped): the compaction check runs at the turn
/// boundary against the *previous* request's size, so the headroom above the
/// default is what absorbs a turn's growth — a trigger at the window itself
/// would overflow instead of compacting. A `None` model id (a client with no
/// model notion) resolves to the conservative fallback.
pub fn auto_compact_limit(model_id: Option<&str>, user_override: Option<u64>) -> u64 {
    static CLAMP_WARNING: Once = Once::new();

    let ceiling = model_id.map_or(
        FALLBACK_AUTO_COMPACT_TOKEN_LIMIT,
        default_auto_compact_limit,
    );
    match user_override {
        Some(n) if n > ceiling => {
            CLAMP_WARNING.call_once(|| {
                log::warn!(
                    "sakanacode: auto-compact limit {n} exceeds the {} limit; clamped to {ceiling}",
                    model_id.map_or_else(|| "default".to_owned(), |m| format!("model {m}")),
                );
            });
            ceiling
        }
        Some(n) => n,
        None => ceiling,
    }
}

fn cache_path() -> Option<PathBuf> {
    // Tests share the process-wide list: a cache under `GAMB_HOME` /
    // `SAKANA_HOME` would carry one run's models into the next, or replace the
    // developer's own.
    if cfg!(test) {
        return None;
    }
    Some(crate::project_config::global_config_dir()?.join(MODELS_CACHE_FILE))
}

/// The cache path for writing: always under `~/.gamb`, even before it exists.
fn cache_path_for_write() -> Option<PathBuf> {
    if cfg!(test) {
        return None;
    }
    Some(
        crate::project_config::global_config_dir_for_write()?.join(MODELS_CACHE_FILE),
    )
}

/// The pre-rebrand `~/.sakana` cache, consulted only when no `.gamb` cache
/// has been written yet.
fn legacy_cache_path() -> Option<PathBuf> {
    if cfg!(test) {
        return None;
    }
    let home = std::env::home_dir()?;
    Some(home.join(LEGACY_SAKANA_DIR).join(MODELS_CACHE_FILE))
}

/// Store `fetched` as `provider`'s list in the cache at `path`, keeping the
/// other providers' lists.
fn save(path: &Path, provider: &str, fetched: &[ModelMetadata]) {
    let mut file = CacheFile::read(path);
    file.take(provider);
    file.providers.push(CachedProvider {
        id: provider.to_owned(),
        models: fetched.to_vec(),
    });
    if let Err(e) = file.write(path) {
        log::warn!("sakanacode: can't write {}: {e}", path.display());
    }
}

/// The `models.json` layout, mirroring `providers.json`.
#[derive(Default, Deserialize, Serialize)]
struct CacheFile {
    providers: Vec<CachedProvider>,
}

#[derive(Deserialize, Serialize)]
struct CachedProvider {
    id: String,
    models: Vec<ModelMetadata>,
}

impl CacheFile {
    /// The file at `path`; empty when missing, and logged when malformed.
    fn read(path: &Path) -> Self {
        let Ok(text) = std::fs::read_to_string(path) else {
            return Self::default();
        };
        serde_json::from_str(&text).unwrap_or_else(|e| {
            log::warn!("sakanacode: ignoring {}: {e}", path.display());
            Self::default()
        })
    }

    /// Remove and return `provider`'s models.
    fn take(&mut self, provider: &str) -> Vec<ModelMetadata> {
        match self.providers.iter().position(|p| p.id == provider) {
            Some(index) => self.providers.remove(index).models,
            None => Vec::new(),
        }
    }

    /// Atomic replace, so a crash or a second app never leaves a torn file.
    fn write(&self, path: &Path) -> std::io::Result<()> {
        let bytes = serde_json::to_vec_pretty(self)?;
        crate::ioutils::write_atomic(path, &bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::constants::agent::FALLBACK_CONTEXT_WINDOW;

    fn model(id: &str) -> ModelMetadata {
        ModelMetadata {
            id: id.to_owned(),
            context_window: Some(1_000_000),
            is_representative: None,
            is_preferred: None,
            disabled: false,
        }
    }

    #[test]
    fn tabby_style_model_uses_max_model_len() {
        let entry: serde_json::Value = serde_json::json!({
            "id": "Muse-Glimmer-1.5-30B-EXL3-3.5bpw",
            "meta": { "n_ctx": 131072, "n_ctx_train": 1048576 },
            "max_model_len": 131072,
        });
        assert_eq!(ModelMetadata::from_json_value(entry).unwrap().context_window, Some(131_072));
    }

    #[test]
    fn tabby_style_model_falls_back_to_meta_n_ctx() {
        let entry: serde_json::Value = serde_json::json!({
            "id": "glimmer",
            "meta": { "n_ctx": 131072 },
        });
        assert_eq!(ModelMetadata::from_json_value(entry).unwrap().context_window, Some(131_072));
    }

    #[test]
    fn context_window_field_wins_over_max_model_len() {
        let entry: serde_json::Value = serde_json::json!({
            "id": "m",
            "context_window": 400000,
            "max_model_len": 131072,
        });
        assert_eq!(ModelMetadata::from_json_value(entry).unwrap().context_window, Some(400_000));
    }

    #[test]
    fn limit_is_the_exact_share_of_the_window() {
        assert_eq!(limit_for_window(100), 85);
        assert_eq!(limit_for_window(1_000_000), 850_000);
        assert_eq!(limit_for_window(u64::MAX), 15_679_732_462_653_118_872);
    }

    #[test]
    fn save_replaces_the_providers_list_and_keeps_the_others() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join(MODELS_CACHE_FILE);
        save(&path, "openai", &[model("gpt")]);
        save(&path, "sakana", &[model("fugu"), model("retired")]);
        save(&path, "sakana", &[model("fugu"), model("new")]);

        let mut file = CacheFile::read(&path);
        assert_eq!(file.take("sakana"), [model("fugu"), model("new")]);
        assert_eq!(file.take("openai"), [model("gpt")]);
    }

    /// Deleting the file, or the whole config dir, while the app runs only
    /// means the next fetch recreates them.
    #[test]
    fn save_recreates_a_deleted_cache_and_dir() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("sakana").join(MODELS_CACHE_FILE);
        save(&path, "sakana", &[model("fugu")]);

        std::fs::remove_dir_all(path.parent().unwrap()).unwrap();
        save(&path, "sakana", &[model("fugu")]);
        assert_eq!(CacheFile::read(&path).take("sakana"), [model("fugu")]);
    }

    #[test]
    fn missing_or_malformed_cache_reads_as_empty() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join(MODELS_CACHE_FILE);
        assert!(CacheFile::read(&path).providers.is_empty());
        std::fs::write(&path, "{ not json").unwrap();
        assert!(CacheFile::read(&path).providers.is_empty());
    }

    #[test]
    fn unknown_ids_fall_back_conservatively() {
        assert!(lookup("no-such-model").is_none(), "no prefix inheritance");
        assert_eq!(
            default_auto_compact_limit("no-such-model"),
            FALLBACK_AUTO_COMPACT_TOKEN_LIMIT
        );
    }

    /// Override precedence and clamping of the auto-compaction limit.
    #[test]
    fn auto_compact_limit_resolution() {
        // No override: the catalog default (or the fallback).
        assert_eq!(
            auto_compact_limit(None, None),
            FALLBACK_AUTO_COMPACT_TOKEN_LIMIT
        );

        // An override can lower the trigger, but not raise it past the
        // catalog default.
        assert_eq!(auto_compact_limit(Some("fugu"), Some(100_000)), 100_000);
        assert_eq!(
            auto_compact_limit(Some("fugu-ultra"), Some(1_000_000)),
            FALLBACK_AUTO_COMPACT_TOKEN_LIMIT
        );
        assert_eq!(
            auto_compact_limit(Some("no-such-model"), Some(500_000)),
            FALLBACK_AUTO_COMPACT_TOKEN_LIMIT
        );
        // However large the override, the resolved limit keeps headroom below
        // every cataloged window.
        for m in [
            Some("fugu"),
            Some("fugu-ultra"),
            Some("fugu-ultra-v1.1"),
            Some("fugu-max"),
            Some("fugu-ultra-v2.0"),
            None,
        ] {
            let window = m
                .and_then(lookup)
                .and_then(|meta| meta.context_window)
                .unwrap_or(FALLBACK_CONTEXT_WINDOW);
            assert!(
                auto_compact_limit(m, Some(u64::MAX)) < window,
                "{m:?}: resolved limit must stay below the window"
            );
        }
    }

    #[test]
    fn select_provider_updates_active_id_and_efforts() {
        let prev = active_provider_id();
        select_provider("sakana");
        assert_eq!(active_provider_id(), "sakana");
        assert_eq!(reasoning_efforts("fugu-max"), vec!["high", "xhigh"]);
        assert_eq!(
            reasoning_efforts_for(Some("openrouter"), "anthropic/claude-sonnet-4"),
            vec!["low", "medium", "high", "xhigh"]
        );

        select_provider("local");
        assert_eq!(active_provider_id(), "local");
        assert_eq!(
            reasoning_efforts("any-local-model"),
            vec!["low", "medium", "high", "xhigh"]
        );

        // Concurrent provider catalogs coexist without overwriting each other.
        {
            let mut map = MODELS.write().unwrap();
            map.insert("test-prov-a".to_owned(), vec![model("model-a")]);
            map.insert("test-prov-b".to_owned(), vec![model("model-b")]);
        }
        assert_eq!(model_ids_for("test-prov-a"), vec!["model-a"]);
        assert_eq!(model_ids_for("test-prov-b"), vec!["model-b"]);
        select_provider("test-prov-a");
        assert_eq!(model_ids(), vec!["model-a"]);
        select_provider("test-prov-b");
        assert_eq!(model_ids(), vec!["model-b"]);
        {
            let mut map = MODELS.write().unwrap();
            map.remove("test-prov-a");
            map.remove("test-prov-b");
        }

        // Restore prior provider for other tests sharing the process.
        select_provider(&prev);
    }
}
