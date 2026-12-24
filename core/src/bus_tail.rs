//! Read-only tailer over `zish`'s append-only `bus` directory (`~/.zish/bus/`).
//!
//! Matches `zish/feats/bus/main.zig`: one JSON file per message, named
//! `<16-digit-microseconds>-<seq>`, so lexicographic order is chronological.

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

/// One message record stored by `zish bus pub`.
#[derive(Debug, Clone, Deserialize, Serialize, PartialEq, Eq)]
pub struct BusMessage {
    pub cursor: String,
    pub ts: i64,
    pub from: String,
    #[serde(default)]
    pub thread: Option<String>,
    #[serde(default)]
    pub hop: Option<u32>,
    #[serde(default)]
    pub refs: Vec<String>,
    pub text: String,
}

/// Default bus root: `$ZISH_BUS` if non-empty, else `~/.zish/bus`.
pub fn default_root() -> Option<PathBuf> {
    if let Ok(val) = std::env::var("ZISH_BUS") {
        if !val.trim().is_empty() {
            return Some(PathBuf::from(val));
        }
    }
    Some(dirs::home_dir()?.join(".zish").join("bus"))
}

/// List channel directories under `root` (skipping `blobs/` used by `digest`).
pub fn list_channels(root: &Path) -> std::io::Result<Vec<String>> {
    let entries = match std::fs::read_dir(root) {
        Ok(e) => e,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(e) => return Err(e),
    };
    let mut names: Vec<String> = entries
        .flatten()
        .filter(|e| e.file_type().map(|t| t.is_dir()).unwrap_or(false))
        .filter_map(|e| e.file_name().into_string().ok())
        .filter(|name| name != "blobs" && !name.starts_with('.'))
        .collect();
    names.sort();
    Ok(names)
}

/// Read messages from `root/<channel>` strictly after `after` cursor.
pub fn read_channel(
    root: &Path,
    channel: &str,
    after: Option<&str>,
    limit: usize,
) -> std::io::Result<Vec<BusMessage>> {
    if channel.is_empty() || channel.contains('/') || channel.contains("..") {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "invalid bus channel",
        ));
    }
    let dir = root.join(channel);
    let entries = match std::fs::read_dir(&dir) {
        Ok(e) => e,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(e) => return Err(e),
    };
    let mut files: Vec<String> = entries
        .flatten()
        .filter(|e| e.file_type().map(|t| t.is_file()).unwrap_or(false))
        .filter_map(|e| e.file_name().into_string().ok())
        .filter(|name| !name.starts_with('.'))
        .filter(|name| after.is_none_or(|cursor| name.as_str() > cursor))
        .collect();
    files.sort();

    let mut out = Vec::new();
    for cursor in files.into_iter().take(limit) {
        let Ok(raw) = std::fs::read_to_string(dir.join(&cursor)) else {
            continue;
        };
        let Ok(val) = serde_json::from_str::<serde_json::Value>(&raw) else {
            continue;
        };
        out.push(BusMessage {
            cursor,
            ts: val.get("ts").and_then(serde_json::Value::as_i64).unwrap_or(0),
            from: val
                .get("from")
                .and_then(serde_json::Value::as_str)
                .unwrap_or_default()
                .to_owned(),
            thread: val
                .get("thread")
                .and_then(serde_json::Value::as_str)
                .map(str::to_owned),
            hop: val
                .get("hop")
                .and_then(serde_json::Value::as_u64)
                .and_then(|v| u32::try_from(v).ok()),
            refs: val
                .get("refs")
                .and_then(serde_json::Value::as_array)
                .map(|arr| {
                    arr.iter()
                        .filter_map(|v| v.as_str().map(str::to_owned))
                        .collect()
                })
                .unwrap_or_default(),
            text: val
                .get("text")
                .and_then(serde_json::Value::as_str)
                .unwrap_or_default()
                .to_owned(),
        });
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_messages_after_cursor_and_skips_blobs_dir() {
        let root = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(root.path().join("blobs")).unwrap();
        std::fs::create_dir_all(root.path().join("tasks")).unwrap();
        std::fs::write(
            root.path().join("tasks/0000000000000001-000"),
            r#"{"ts":1,"from":"a","text":"first"}"#,
        )
        .unwrap();
        std::fs::write(
            root.path().join("tasks/0000000000000002-000"),
            r#"{"ts":2,"from":"b","hop":2,"refs":["abc"],"text":"second"}"#,
        )
        .unwrap();

        assert_eq!(list_channels(root.path()).unwrap(), vec!["tasks"]);
        let msgs = read_channel(root.path(), "tasks", Some("0000000000000001-000"), 10).unwrap();
        assert_eq!(msgs.len(), 1);
        assert_eq!(msgs[0].from, "b");
        assert_eq!(msgs[0].hop, Some(2));
        assert_eq!(msgs[0].refs, vec!["abc"]);
    }
}
