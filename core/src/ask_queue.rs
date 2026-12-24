//! Bridge over `zish`'s file-backed `ask` queue (`~/.zish/asks/`).
//!
//! `zish/feats/ask/main.zig` writes `<id>.json` and polls `<id>.answer`.
//! Both human escalation inboxes (SakanaCode UI) and agent-to-agent
//! coordinators can share this exact queue with zero extra protocol.

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

/// One pending question written by `zish ask`.
#[derive(Debug, Clone, Deserialize, Serialize, PartialEq, Eq)]
pub struct AskEntry {
    pub id: String,
    #[serde(default)]
    pub question: String,
    #[serde(default)]
    pub options: Vec<String>,
    #[serde(default)]
    pub multi: bool,
    #[serde(default)]
    pub source_path: PathBuf,
}

/// Default queue directory: `~/.zish/asks`.
pub fn default_dir() -> Option<PathBuf> {
    Some(dirs::home_dir()?.join(".zish").join("asks"))
}

/// List all unanswered `<id>.json` questions in `dir`, oldest first by id.
pub fn list_pending(dir: &Path) -> std::io::Result<Vec<AskEntry>> {
    let entries = match std::fs::read_dir(dir) {
        Ok(e) => e,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(e) => return Err(e),
    };
    let mut pending = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        if path.extension().and_then(|e| e.to_str()) != Some("json") {
            continue;
        }
        let Some(stem) = path.file_stem().and_then(|s| s.to_str()) else {
            continue;
        };
        if dir.join(format!("{stem}.answer")).exists() {
            continue;
        }
        let Ok(raw) = std::fs::read_to_string(&path) else {
            continue;
        };
        let Ok(val) = serde_json::from_str::<serde_json::Value>(&raw) else {
            continue;
        };
        let question = val
            .get("question")
            .or_else(|| val.get("prompt"))
            .or_else(|| val.get("text"))
            .and_then(serde_json::Value::as_str)
            .unwrap_or_default()
            .to_owned();
        let options = val
            .get("options")
            .and_then(serde_json::Value::as_array)
            .map(|arr| {
                arr.iter()
                    .filter_map(|v| v.as_str().map(str::to_owned))
                    .collect()
            })
            .unwrap_or_default();
        let multi = val
            .get("multi")
            .and_then(serde_json::Value::as_bool)
            .unwrap_or(false);
        pending.push(AskEntry {
            id: stem.to_owned(),
            question,
            options,
            multi,
            source_path: path,
        });
    }
    pending.sort_by(|a, b| a.id.cmp(&b.id));
    Ok(pending)
}

/// Atomically write `<id>.answer` (temp file + rename) so `zish ask` never
/// observes a partial response.
pub fn answer(dir: &Path, id: &str, response: &str) -> std::io::Result<()> {
    if id.is_empty() || id.contains('/') || id.contains("..") {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "invalid ask id",
        ));
    }
    std::fs::create_dir_all(dir)?;
    let target = dir.join(format!("{id}.answer"));
    let tmp = dir.join(format!(".{id}.answer.tmp"));
    std::fs::write(&tmp, response)?;
    std::fs::rename(&tmp, &target)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lists_pending_and_hides_answered() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("001.json"),
            r#"{"question":"Ship?","options":["yes","no"]}"#,
        )
        .unwrap();
        let pending = list_pending(dir.path()).unwrap();
        assert_eq!(pending.len(), 1);
        assert_eq!(pending[0].id, "001");
        assert_eq!(pending[0].question, "Ship?");

        answer(dir.path(), "001", "0").unwrap();
        assert!(list_pending(dir.path()).unwrap().is_empty());
        assert_eq!(
            std::fs::read_to_string(dir.path().join("001.answer")).unwrap(),
            "0"
        );
    }
}
