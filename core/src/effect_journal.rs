//! Durable-before-external effect journal (`nanocode` / `harnesslang` pattern).
//!
//! Records side-effecting tool calls durably (`fsync`) *before* execution.
//! On crash recovery, any `Mutating` or `External` call left `Pending` is
//! surfaced as [`EffectStatus::Unknown`] so recovery never silently runs an
//! irreversible side effect twice. `ReadOnly` calls may be safely replayed.

use std::collections::BTreeMap;
use std::fs::{File, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::path::Path;

use serde::{Deserialize, Serialize};

/// Side-effect classification for a tool call.
#[derive(Debug, Clone, Copy, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum EffectKind {
    ReadOnly,
    Mutating,
    External,
}

/// Lifecycle state stored in the append-only journal.
#[derive(Debug, Clone, Copy, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum EffectStatus {
    Pending,
    Completed,
    Unknown,
}

/// One append-only line in the effect journal.
#[derive(Debug, Clone, Deserialize, Serialize, PartialEq, Eq)]
pub struct JournalRecord {
    pub call_id: String,
    pub tool: String,
    pub kind: EffectKind,
    pub status: EffectStatus,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exit_code: Option<i32>,
}

/// Outcome of folding a journal after restart/crash.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RecoveryReport {
    /// Side-effecting calls left open at crash time (must NOT auto-replay).
    pub unknown_effects: Vec<JournalRecord>,
    /// Read-only calls left open at crash time (safe to replay).
    pub replayable_reads: Vec<JournalRecord>,
    /// Calls durably completed before exit.
    pub completed: usize,
}

fn append_synced(path: &Path, rec: &JournalRecord) -> std::io::Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let mut file = OpenOptions::new().create(true).append(true).open(path)?;
    let line = serde_json::to_string(rec)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
    file.write_all(line.as_bytes())?;
    file.write_all(b"\n")?;
    file.sync_all()?;
    Ok(())
}

/// Durably record intent *before* invoking a tool.
pub fn begin(path: &Path, call_id: &str, tool: &str, kind: EffectKind) -> std::io::Result<()> {
    append_synced(
        path,
        &JournalRecord {
            call_id: call_id.to_owned(),
            tool: tool.to_owned(),
            kind,
            status: EffectStatus::Pending,
            exit_code: None,
        },
    )
}

/// Durably record completion *after* a tool returns.
pub fn finish(
    path: &Path,
    call_id: &str,
    tool: &str,
    kind: EffectKind,
    exit_code: Option<i32>,
) -> std::io::Result<()> {
    append_synced(
        path,
        &JournalRecord {
            call_id: call_id.to_owned(),
            tool: tool.to_owned(),
            kind,
            status: EffectStatus::Completed,
            exit_code,
        },
    )
}

/// Replay `path` to classify open calls after a crash.
pub fn recover(path: &Path) -> std::io::Result<RecoveryReport> {
    let file = match File::open(path) {
        Ok(f) => f,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(RecoveryReport::default()),
        Err(e) => return Err(e),
    };
    let mut latest: BTreeMap<String, JournalRecord> = BTreeMap::new();
    for line in BufReader::new(file).lines() {
        let Ok(raw) = line else {
            // Torn trailing line from a crash is ignored safely.
            break;
        };
        if let Ok(rec) = serde_json::from_str::<JournalRecord>(&raw) {
            latest.insert(rec.call_id.clone(), rec);
        }
    }

    let mut report = RecoveryReport::default();
    for mut rec in latest.into_values() {
        match rec.status {
            EffectStatus::Completed => report.completed += 1,
            EffectStatus::Pending | EffectStatus::Unknown => match rec.kind {
                EffectKind::ReadOnly => report.replayable_reads.push(rec),
                EffectKind::Mutating | EffectKind::External => {
                    rec.status = EffectStatus::Unknown;
                    report.unknown_effects.push(rec);
                }
            },
        }
    }
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn marks_open_external_as_unknown_and_keeps_reads_replayable() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("effects.jsonl");

        begin(&path, "c1", "write_file", EffectKind::Mutating).unwrap();
        finish(&path, "c1", "write_file", EffectKind::Mutating, Some(0)).unwrap();
        begin(&path, "c2", "bus_pub", EffectKind::External).unwrap();
        begin(&path, "c3", "read_file", EffectKind::ReadOnly).unwrap();

        let rec = recover(&path).unwrap();
        assert_eq!(rec.completed, 1);
        assert_eq!(rec.unknown_effects.len(), 1);
        assert_eq!(rec.unknown_effects[0].call_id, "c2");
        assert_eq!(rec.unknown_effects[0].status, EffectStatus::Unknown);
        assert_eq!(rec.replayable_reads.len(), 1);
        assert_eq!(rec.replayable_reads[0].call_id, "c3");
    }
}
