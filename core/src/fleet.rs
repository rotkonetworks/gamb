//! Phase 3 fleet supervisor primitives over `zish`'s `bus`, `ask`, and `budget`.
//!
//! Ensembles sleep at 0 VRAM / 0 live tokens when idle and wake only on unread
//! `bus` cursor deltas passing hop-limit and ownership checks. Human UIs read
//! only green-edge escalations permitted by each ensemble's [`EscalationPolicy`].

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::ask_queue::AskEntry;
use crate::bus_tail::BusMessage;

/// Ownership scope for an ensemble node in the fleet graph.
#[derive(Debug, Clone, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Owner {
    Human(String),
    Shared,
    External,
}

/// Controls whether an ensemble may page humans directly (green edge).
#[derive(Debug, Clone, Copy, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum EscalationPolicy {
    #[default]
    Allow,
    CoordinatorOnly,
    Never,
}

/// Live lifecycle state of a hibernating `zish`-resident ensemble.
#[derive(Debug, Clone, Copy, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum EnsembleState {
    #[default]
    Sleeping,
    Queued,
    Running,
    Blocked,
    Error,
}

/// Declarative spec tracked by the fleet supervisor per ensemble.
#[derive(Debug, Clone, Deserialize, Serialize, PartialEq, Eq)]
pub struct EnsembleSpec {
    pub id: String,
    pub owner: Owner,
    #[serde(default)]
    pub escalation: EscalationPolicy,
    #[serde(default)]
    pub state: EnsembleState,
    /// Subscribed `zish bus` channel names.
    #[serde(default)]
    pub channels: Vec<String>,
    /// Last processed `bus` cursor for this ensemble.
    #[serde(default)]
    pub cursor: Option<String>,
    /// Optional `zish budget` subtree reference.
    #[serde(default)]
    pub budget_ref: Option<String>,
    /// Optional llama.cpp `slot_id` affinity to keep warm KV prefixes.
    #[serde(default)]
    pub slot_id: Option<i64>,
    /// Storm-breaker cap on `bus` message hops.
    #[serde(default = "default_max_hop")]
    pub max_hop: u32,
}

const fn default_max_hop() -> u32 {
    16
}

/// Outcome of screening a `bus` message before waking a sleeping ensemble.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WakeDecision {
    Wake,
    IgnoreWrongChannel,
    IgnoreSeenCursor,
    DropHopLimit,
}

/// Decide whether `msg` on `channel` should wake `spec` from hibernation.
pub fn wake_decision(spec: &EnsembleSpec, channel: &str, msg: &BusMessage) -> WakeDecision {
    if !spec.channels.iter().any(|c| c == channel) {
        return WakeDecision::IgnoreWrongChannel;
    }
    if spec
        .cursor
        .as_deref()
        .is_some_and(|seen| msg.cursor.as_str() <= seen)
    {
        return WakeDecision::IgnoreSeenCursor;
    }
    if msg.hop.unwrap_or(0) >= spec.max_hop {
        return WakeDecision::DropHopLimit;
    }
    WakeDecision::Wake
}

/// One green-edge escalation item surfaced to the human inbox.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EscalationItem<'a> {
    pub ensemble_id: &'a str,
    pub owner: &'a Owner,
    pub ask: &'a AskEntry,
}

/// Filter pending `zish ask` entries to only those permitted to page humans.
///
/// Matches an ask to an ensemble when `ask.id` starts with `<ensemble_id>-`
/// (or equals `<ensemble_id>`). Unmatched asks default to `Allow` so
/// operator-launched standalone `ask` prompts are never silently dropped.
pub fn escalation_inbox<'a>(
    asks: &'a [AskEntry],
    ensembles: &'a [EnsembleSpec],
) -> Vec<EscalationItem<'a>> {
    let mut out = Vec::new();
    for ask in asks {
        let matched = ensembles.iter().find(|e| {
            ask.id == e.id || ask.id.starts_with(&format!("{}-", e.id))
        });
        match matched {
            Some(e) if e.escalation == EscalationPolicy::Allow => {
                out.push(EscalationItem {
                    ensemble_id: &e.id,
                    owner: &e.owner,
                    ask,
                });
            }
            Some(_) => {
                // CoordinatorOnly / Never: do not page humans directly.
            }
            None => {
                out.push(EscalationItem {
                    ensemble_id: "standalone",
                    owner: &Owner::Shared,
                    ask,
                });
            }
        }
    }
    out
}


/// Default shared manifest directory: `~/.zish/ensembles`.
pub fn default_ensembles_dir() -> Option<PathBuf> {
    Some(dirs::home_dir()?.join(".zish").join("ensembles"))
}

/// Load declarative `*.toml` ensemble manifests shared between SakanaCode-spawned
/// and standalone `zish` instances.
///
/// Rejects manifests whose `id` does not match the filename stem so one file
/// cannot spoof another ensemble's identity.
pub fn load_ensemble_manifests(dir: &Path) -> std::io::Result<Vec<EnsembleSpec>> {
    let entries = match std::fs::read_dir(dir) {
        Ok(e) => e,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(e) => return Err(e),
    };
    let mut specs = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        if path.extension().and_then(|e| e.to_str()) != Some("toml") {
            continue;
        }
        let Some(stem) = path.file_stem().and_then(|s| s.to_str()) else {
            continue;
        };
        if stem.starts_with('.') || stem.contains('/') || stem.contains("..") {
            continue;
        }
        let Ok(raw) = std::fs::read_to_string(&path) else {
            continue;
        };
        let Ok(spec) = toml::from_str::<EnsembleSpec>(&raw) else {
            continue;
        };
        if spec.id != stem {
            continue;
        }
        specs.push(spec);
    }
    specs.sort_by(|a, b| a.id.cmp(&b.id));
    Ok(specs)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wake_decision_enforces_channel_cursor_and_hop_breaker() {
        let spec = EnsembleSpec {
            id: "worker-a".into(),
            owner: Owner::Shared,
            escalation: EscalationPolicy::Never,
            state: EnsembleState::Sleeping,
            channels: vec!["tasks".into()],
            cursor: Some("0002".into()),
            budget_ref: None,
            slot_id: Some(1),
            max_hop: 8,
        };
        let msg = |cursor: &str, hop: Option<u32>| BusMessage {
            cursor: cursor.into(),
            ts: 0,
            from: "captain".into(),
            thread: None,
            hop,
            refs: Vec::new(),
            text: "go".into(),
        };
        assert_eq!(wake_decision(&spec, "other", &msg("0003", Some(1))), WakeDecision::IgnoreWrongChannel);
        assert_eq!(wake_decision(&spec, "tasks", &msg("0002", Some(1))), WakeDecision::IgnoreSeenCursor);
        assert_eq!(wake_decision(&spec, "tasks", &msg("0003", Some(8))), WakeDecision::DropHopLimit);
        assert_eq!(wake_decision(&spec, "tasks", &msg("0003", Some(2))), WakeDecision::Wake);
    }

    #[test]
    fn escalation_inbox_hides_non_human_paging_ensembles() {
        let ensembles = vec![
            EnsembleSpec {
                id: "captain".into(),
                owner: Owner::Human("alice".into()),
                escalation: EscalationPolicy::Allow,
                state: EnsembleState::Running,
                channels: vec![],
                cursor: None,
                budget_ref: None,
                slot_id: None,
                max_hop: 16,
            },
            EnsembleSpec {
                id: "worker".into(),
                owner: Owner::Shared,
                escalation: EscalationPolicy::Never,
                state: EnsembleState::Sleeping,
                channels: vec![],
                cursor: None,
                budget_ref: None,
                slot_id: None,
                max_hop: 16,
            },
        ];
        let asks = vec![
            AskEntry { id: "captain-01".into(), question: "Approve?".into(), options: vec![], multi: false, source_path: "a".into() },
            AskEntry { id: "worker-01".into(), question: "Internal?".into(), options: vec![], multi: false, source_path: "b".into() },
        ];
        let inbox = escalation_inbox(&asks, &ensembles);
        assert_eq!(inbox.len(), 1);
        assert_eq!(inbox[0].ensemble_id, "captain");
    }

    #[test]
    fn loads_manifests_and_rejects_id_stem_mismatch() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("scout.toml"),
            "id = \"scout\"\nowner = \"external\"\nescalation = \"never\"\nchannels = [\"tasks\"]\n",
        )
        .unwrap();
        std::fs::write(
            dir.path().join("spoof.toml"),
            "id = \"captain\"\nowner = { human = \"alice\" }\n",
        )
        .unwrap();
        let loaded = load_ensemble_manifests(dir.path()).unwrap();
        assert_eq!(loaded.len(), 1);
        assert_eq!(loaded[0].id, "scout");
        assert_eq!(loaded[0].owner, Owner::External);
        assert_eq!(loaded[0].escalation, EscalationPolicy::Never);
        assert_eq!(loaded[0].channels, vec!["tasks"]);
    }
}
