//! Namespaced credential vault.
//!
//! Opaque secret blobs keyed by `(namespace, key)`. The vault never
//! interprets a blob — each consumer (the system login today, wasm tool
//! modules next) owns its own format, so adding a provider never touches
//! this file.
//!
//! A build has exactly one store, chosen here and nowhere else:
//! - `keychain` feature on: the OS credential store (`keychain.rs`). Only the
//!   signed macOS release builds enable it — an unstable ad-hoc signature
//!   makes the keychain ask for the login password on every rebuild.
//! - off: `~/.sakana/credentials.json` (`file_store.rs`).

#[cfg(not(feature = "keychain"))]
mod file_store;
#[cfg(feature = "keychain")]
mod keychain;

use std::path::PathBuf;

use anyhow::Result;

#[cfg(not(feature = "keychain"))]
use file_store as store;
#[cfg(feature = "keychain")]
use keychain as store;

/// Where a stored blob ended up.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum KeyStore {
    Keychain,
    File(PathBuf),
}

impl std::fmt::Display for KeyStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Keychain => write!(f, "OS keychain"),
            Self::File(p) => write!(f, "{}", p.display()),
        }
    }
}

/// The blob stored for `(namespace, key)`, if any.
pub fn get(namespace: &str, key: &str) -> Option<String> {
    store::get(&qualified(namespace, key).ok()?)
}

/// Store `value` under `(namespace, key)`, replacing any previous blob.
///
/// # Errors
/// When the names are invalid or the store is not writable.
pub fn set(namespace: &str, key: &str, value: &str) -> Result<KeyStore> {
    store::set(&qualified(namespace, key)?, value)
}

/// Remove the blob for `(namespace, key)`. Returns whether one existed.
///
/// # Errors
/// When the names are invalid or the store cannot be updated.
pub fn delete(namespace: &str, key: &str) -> Result<bool> {
    store::delete(&qualified(namespace, key)?)
}

/// `<namespace>/<key>` — the name a blob is stored under in either store.
///
/// Namespaces admit `/` (module ids look like `@example/gws`); keys never
/// do, so a qualified name splits unambiguously at its last `/` and two
/// distinct `(namespace, key)` pairs can never collide.
fn qualified(namespace: &str, key: &str) -> Result<String> {
    validate("namespace", namespace, true)?;
    validate("key", key, false)?;
    Ok(format!("{namespace}/{key}"))
}

/// Non-empty printable ASCII, keeping keychain account names sane.
fn validate(what: &str, part: &str, allow_separator: bool) -> Result<()> {
    anyhow::ensure!(!part.is_empty(), "credential {what} is empty");
    anyhow::ensure!(
        part.bytes()
            .all(|b| b.is_ascii_graphic() && (allow_separator || b != b'/')),
        "credential {what} {part:?} may only contain printable ASCII{}",
        if allow_separator { "" } else { " without '/'" }
    );
    Ok(())
}

// ---- The system (sakana) API key ---------------------------------------
// One well-known tenant of the vault: namespace `system`, key `api_key`.

pub(crate) const SYSTEM_NAMESPACE: &str = "system";
const SYSTEM_KEY: &str = "api_key";

/// API key saved by a previous `sakana login`.
pub fn load_api_key() -> Option<String> {
    get(SYSTEM_NAMESPACE, SYSTEM_KEY)
}

/// Store the system API key.
///
/// # Errors
/// When the store is not writable.
pub fn store_api_key(key: &str) -> Result<KeyStore> {
    set(SYSTEM_NAMESPACE, SYSTEM_KEY, key)
}

/// Returns true if a key existed and was removed.
///
/// # Errors
/// When the store cannot be updated.
pub fn delete_api_key() -> Result<bool> {
    delete(SYSTEM_NAMESPACE, SYSTEM_KEY)
}

// ---- Per-provider API keys ---------------------------------------------
// Each provider gets its own vault namespace (`provider/<id>`) so logging
// into one provider never overwrites or leaks into another.

/// Canonical vault namespace for a provider id (e.g. `provider/openrouter`).
#[must_use]
pub fn provider_namespace(provider_id: &str) -> String {
    format!("provider/{}", provider_id.trim().to_ascii_lowercase())
}

/// API key saved for `provider_id`, falling back to the legacy
/// `system/api_key` slot only for `sakana`.
#[must_use]
pub fn load_provider_api_key(provider_id: &str) -> Option<String> {
    get(&provider_namespace(provider_id), SYSTEM_KEY).or_else(|| {
        if provider_id.trim().eq_ignore_ascii_case("sakana") {
            load_api_key()
        } else {
            None
        }
    })
}

/// Store an API key under `provider_id`'s isolated namespace.
///
/// For `sakana`, also updates the legacy `system/api_key` slot so existing
/// callers keep working.
///
/// # Errors
/// When the provider id is invalid or the store is not writable.
pub fn store_provider_api_key(provider_id: &str, key: &str) -> Result<KeyStore> {
    let store = set(&provider_namespace(provider_id), SYSTEM_KEY, key)?;
    if provider_id.trim().eq_ignore_ascii_case("sakana") {
        let _ = store_api_key(key)?;
    }
    Ok(store)
}

/// Remove the stored API key for `provider_id`. Returns whether one existed.
///
/// For `sakana`, also removes the legacy `system/api_key` slot.
///
/// # Errors
/// When the provider id is invalid or the store cannot be updated.
pub fn delete_provider_api_key(provider_id: &str) -> Result<bool> {
    let removed_provider = delete(&provider_namespace(provider_id), SYSTEM_KEY)?;
    let removed_legacy = if provider_id.trim().eq_ignore_ascii_case("sakana") {
        delete_api_key()?
    } else {
        false
    };
    Ok(removed_provider || removed_legacy)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn names_are_validated() {
        assert_eq!(qualified("system", "api_key").unwrap(), "system/api_key");
        assert!(qualified("", "api_key").is_err());
        assert!(qualified("system", "").is_err());
        assert!(qualified("a", "b/c").is_err()); // separator in key
        assert!(qualified("a b", "c").is_err()); // whitespace
        assert!(qualified("gws", "oauth\n").is_err()); // control char
        assert!(qualified("embedded:gws", "oauth").is_ok()); // module-id shapes
        assert!(qualified("@example/gws", "oauth").is_ok()); // '/' ok in namespace
    }

    /// Keys are `/`-free, so qualified names from distinct pairs can never
    /// collide even though namespaces contain `/`.
    #[test]
    fn slashed_namespaces_cannot_collide() {
        assert_eq!(
            qualified("@example/gws", "oauth").unwrap(),
            "@example/gws/oauth"
        );
        // The only other split of that string puts '/' in the key — rejected.
        assert!(qualified("@example", "gws/oauth").is_err());
    }

    #[test]
    fn provider_namespaces_are_normalized_and_isolated() {
        let or_ns = provider_namespace("OpenRouter");
        let ven_ns = provider_namespace(" venice ");
        let ant_ns = provider_namespace("anthropic");
        assert_eq!(or_ns, "provider/openrouter");
        assert_eq!(ven_ns, "provider/venice");
        assert_eq!(
            qualified(&or_ns, SYSTEM_KEY).unwrap(),
            "provider/openrouter/api_key"
        );
        assert_ne!(
            qualified(&or_ns, SYSTEM_KEY).unwrap(),
            qualified(&ant_ns, SYSTEM_KEY).unwrap()
        );
    }
}
