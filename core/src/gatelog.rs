//! Durable append-only turn log inspired by Nanocode's `gatelog`.
//!
//! Stores one zstd-compressed row per turn in SQLite (WAL mode), spills large
//! JSON string values (> `INLINE_MAX`) into deduplicated content-addressed
//! zstd side blobs, writes keyframes every `KEYFRAME_EVERY` turns so cold
//! resume reads only the latest keyframe plus a short tail, and fences external
//! side effects against double execution across crashes.

use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{anyhow, Context, Result};
use rusqlite::{params, Connection, OptionalExtension};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

/// Maximum inline string payload size (bytes) before spilling to a side blob.
pub const INLINE_MAX: usize = 4096;

/// Write a full keyframe row every `KEYFRAME_EVERY` turns (plus seq 0).
pub const KEYFRAME_EVERY: u64 = 32;

const ZSTD_LEVEL: i32 = 3;

/// Reference to a content-addressed blob stored under `<root>/blobs/`.
#[derive(Debug, Clone, Deserialize, Serialize, PartialEq, Eq)]
pub struct BlobRef {
    pub sha256: String,
    pub bytes: usize,
}

/// One decoded turn row from `turns`.
#[derive(Debug, Clone, PartialEq)]
pub struct TurnRow {
    pub seq: u64,
    pub kind: String,
    pub ts_ms: i64,
    pub payload: Value,
}

/// Result of resuming a session from the latest keyframe + tail delta rows.
#[derive(Debug, Clone, PartialEq)]
pub struct ResumedSession {
    pub keyframe_seq: Option<u64>,
    pub rows: Vec<TurnRow>,
}

/// Single-writer SQLite + content-addressed blob store.
pub struct GateLog {
    conn: Connection,
    blobs_dir: PathBuf,
}

impl GateLog {
    /// Open (or create) `<root>/gatelog.sqlite` and `<root>/blobs/`.
    pub fn open(root: &Path) -> Result<Self> {
        std::fs::create_dir_all(root).with_context(|| format!("mkdir {}", root.display()))?;
        let blobs_dir = root.join("blobs");
        std::fs::create_dir_all(&blobs_dir)
            .with_context(|| format!("mkdir {}", blobs_dir.display()))?;
        let db_path = root.join("gatelog.sqlite");
        let conn = Connection::open(&db_path)
            .with_context(|| format!("open sqlite {}", db_path.display()))?;
        conn.execute_batch(
            "PRAGMA journal_mode = WAL;
             PRAGMA synchronous = NORMAL;
             CREATE TABLE IF NOT EXISTS turns (
                 session_id   TEXT    NOT NULL,
                 seq          INTEGER NOT NULL,
                 kind         TEXT    NOT NULL,
                 ts_ms        INTEGER NOT NULL,
                 payload_zstd BLOB    NOT NULL,
                 PRIMARY KEY (session_id, seq)
             );
             CREATE TABLE IF NOT EXISTS effects (
                 session_id TEXT    NOT NULL,
                 effect_key TEXT    NOT NULL,
                 status     TEXT    NOT NULL,
                 ts_ms      INTEGER NOT NULL,
                 PRIMARY KEY (session_id, effect_key)
             );",
        )?;
        Ok(Self { conn, blobs_dir })
    }

    fn now_ms() -> i64 {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_millis() as i64
    }

    fn blob_path(&self, sha256: &str) -> Result<PathBuf> {
        if sha256.len() != 64 || !sha256.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(anyhow!("invalid blob sha256: {sha256}"));
        }
        Ok(self.blobs_dir.join(format!("{sha256}.zst")))
    }

    /// Compress and atomically store `data` by SHA-256 hex digest (deduplicated).
    pub fn spill_blob(&self, data: &[u8]) -> Result<BlobRef> {
        let mut hasher = Sha256::new();
        hasher.update(data);
        let digest = hasher.finalize();
        let mut sha256 = String::with_capacity(64);
        for b in digest {
            use std::fmt::Write;
            let _ = write!(&mut sha256, "{b:02x}");
        }
        let dst = self.blob_path(&sha256)?;
        if !dst.exists() {
            let compressed = zstd::bulk::compress(data, ZSTD_LEVEL)
                .context("zstd compress blob")?;
            let tmp = self.blobs_dir.join(format!(".{sha256}.{}.tmp", std::process::id()));
            std::fs::write(&tmp, &compressed)
                .with_context(|| format!("write temp blob {}", tmp.display()))?;
            std::fs::rename(&tmp, &dst)
                .with_context(|| format!("rename blob to {}", dst.display()))?;
        }
        Ok(BlobRef {
            sha256,
            bytes: data.len(),
        })
    }

    /// Read and decompress a content-addressed blob.
    pub fn read_blob(&self, sha256: &str) -> Result<Vec<u8>> {
        let path = self.blob_path(sha256)?;
        let compressed = std::fs::read(&path)
            .with_context(|| format!("read blob {}", path.display()))?;
        zstd::stream::decode_all(compressed.as_slice()).context("zstd decompress blob")
    }

    /// Recursively spill JSON string values larger than `INLINE_MAX` into side blobs.
    pub fn spill_large_values(&self, value: &Value) -> Result<Value> {
        match value {
            Value::String(s) if s.len() > INLINE_MAX => {
                let bref = self.spill_blob(s.as_bytes())?;
                Ok(json!({
                    "$blob": bref.sha256,
                    "bytes": bref.bytes,
                }))
            }
            Value::Array(items) => {
                let mut out = Vec::with_capacity(items.len());
                for item in items {
                    out.push(self.spill_large_values(item)?);
                }
                Ok(Value::Array(out))
            }
            Value::Object(map) => {
                let mut out = serde_json::Map::with_capacity(map.len());
                for (k, v) in map {
                    out.insert(k.clone(), self.spill_large_values(v)?);
                }
                Ok(Value::Object(out))
            }
            _ => Ok(value.clone()),
        }
    }

    /// Reverse `spill_large_values`, hydrating `{"$blob": "<sha256>", "bytes": N}` nodes.
    pub fn hydrate_values(&self, value: &Value) -> Result<Value> {
        match value {
            Value::Object(map) => {
                if map.len() == 2 && map.contains_key("bytes") {
                    if let Some(sha) = map.get("$blob").and_then(Value::as_str) {
                        let raw = self.read_blob(sha)?;
                        let text = String::from_utf8(raw)
                            .with_context(|| format!("blob {sha} is not valid UTF-8"))?;
                        return Ok(Value::String(text));
                    }
                }
                let mut out = serde_json::Map::with_capacity(map.len());
                for (k, v) in map {
                    out.insert(k.clone(), self.hydrate_values(v)?);
                }
                Ok(Value::Object(out))
            }
            Value::Array(items) => {
                let mut out = Vec::with_capacity(items.len());
                for item in items {
                    out.push(self.hydrate_values(item)?);
                }
                Ok(Value::Array(out))
            }
            _ => Ok(value.clone()),
        }
    }

    /// Commit one turn row (spilling large strings and zstd-compressing the row).
    /// Returns the assigned sequence number.
    pub fn commit_turn(
        &self,
        session_id: &str,
        turn_json: &Value,
        snapshot_json: Option<&Value>,
    ) -> Result<u64> {
        let next_seq: i64 = self
            .conn
            .query_row(
                "SELECT COALESCE(MAX(seq) + 1, 0) FROM turns WHERE session_id = ?1",
                params![session_id],
                |r| r.get(0),
            )?;
        let seq = next_seq as u64;
        let is_keyframe = snapshot_json.is_some() || seq == 0 || seq % KEYFRAME_EVERY == 0;
        let kind = if is_keyframe { "keyframe" } else { "delta" };

        let body = if let Some(snap) = snapshot_json {
            json!({ "turn": turn_json, "snapshot": snap })
        } else {
            turn_json.clone()
        };
        let spilled = self.spill_large_values(&body)?;
        let encoded = serde_json::to_vec(&spilled)?;
        let compressed = zstd::bulk::compress(&encoded, ZSTD_LEVEL)
            .context("zstd compress turn row")?;

        self.conn.execute(
            "INSERT INTO turns (session_id, seq, kind, ts_ms, payload_zstd)
             VALUES (?1, ?2, ?3, ?4, ?5)",
            params![session_id, next_seq, kind, Self::now_ms(), compressed],
        )?;
        Ok(seq)
    }

    /// Resume from the latest `keyframe` row and all subsequent `delta` rows.
    pub fn resume_tail(&self, session_id: &str) -> Result<ResumedSession> {
        let kf_seq: Option<i64> = self
            .conn
            .query_row(
                "SELECT MAX(seq) FROM turns WHERE session_id = ?1 AND kind = 'keyframe'",
                params![session_id],
                |r| r.get(0),
            )
            .optional()?
            .flatten();
        let start_seq = kf_seq.unwrap_or(0);

        let mut stmt = self.conn.prepare(
            "SELECT seq, kind, ts_ms, payload_zstd
             FROM turns
             WHERE session_id = ?1 AND seq >= ?2
             ORDER BY seq ASC",
        )?;
        let iter = stmt.query_map(params![session_id, start_seq], |r| {
            let seq: i64 = r.get(0)?;
            let kind: String = r.get(1)?;
            let ts_ms: i64 = r.get(2)?;
            let blob: Vec<u8> = r.get(3)?;
            Ok((seq as u64, kind, ts_ms, blob))
        })?;

        let mut rows = Vec::new();
        for item in iter {
            let (seq, kind, ts_ms, compressed) = item?;
            let raw = zstd::stream::decode_all(compressed.as_slice())
                .context("zstd decompress turn row")?;
            let payload: Value = serde_json::from_slice(&raw)?;
            rows.push(TurnRow {
                seq,
                kind,
                ts_ms,
                payload,
            });
        }

        Ok(ResumedSession {
            keyframe_seq: kf_seq.map(|s| s as u64),
            rows,
        })
    }

    /// Fence an external side effect so it executes at most once per session.
    /// Returns `true` if newly fenced, `false` if already present.
    pub fn fence_effect(&self, session_id: &str, effect_key: &str) -> Result<bool> {
        let changed = self.conn.execute(
            "INSERT OR IGNORE INTO effects (session_id, effect_key, status, ts_ms)
             VALUES (?1, ?2, 'fenced', ?3)",
            params![session_id, effect_key, Self::now_ms()],
        )?;
        Ok(changed == 1)
    }

    /// Return the total number of committed rows for `session_id`.
    pub fn row_count(&self, session_id: &str) -> Result<u64> {
        let n: i64 = self.conn.query_row(
            "SELECT COUNT(*) FROM turns WHERE session_id = ?1",
            params![session_id],
            |r| r.get(0),
        )?;
        Ok(n as u64)
    }
}

#[cfg(test)]
mod sim {
    use super::*;

    #[test]
    fn crash_before_commit_leaves_zero_partial_rows() {
        let dir = tempfile::tempdir().unwrap();
        let log = GateLog::open(dir.path()).unwrap();
        assert_eq!(log.row_count("s1").unwrap(), 0);
        // Simulate un-committed work dropped before commit_turn.
        drop(log);
        let reopened = GateLog::open(dir.path()).unwrap();
        let resumed = reopened.resume_tail("s1").unwrap();
        assert_eq!(resumed.keyframe_seq, None);
        assert!(resumed.rows.is_empty());
    }

    #[test]
    #[ignore]
    fn gatelog_durability_bench() {
        use std::time::Instant;
        for &turns in &[100usize, 1000, 6400] {
            let dir = tempfile::tempdir().unwrap();
            let log = GateLog::open(dir.path()).unwrap();
            let t0 = Instant::now();
            for i in 0..turns {
                let turn = json!({
                    "i": i,
                    "role": "assistant",
                    "tool": "bash",
                    "output": format!("line {i} {}", "x".repeat(256)),
                });
                log.commit_turn("bench", &turn, None).unwrap();
            }
            let write_ms = t0.elapsed().as_secs_f64() * 1000.0;
            drop(log);

            let db_path = dir.path().join("gatelog.sqlite");
            let db_bytes = std::fs::metadata(&db_path).map(|m| m.len()).unwrap_or(0);

            let r0 = Instant::now();
            let reopened = GateLog::open(dir.path()).unwrap();
            let resumed = reopened.resume_tail("bench").unwrap();
            let resume_ms = r0.elapsed().as_secs_f64() * 1000.0;
            assert!(resumed.rows.len() <= KEYFRAME_EVERY as usize);
            println!(
                "turns={turns:>4} db_bytes={db_bytes:>7} write_total_ms={write_ms:>8.2} write_per_turn_ms={:>6.3} resume_ms={resume_ms:>6.2} resume_rows={}",
                write_ms / turns as f64,
                resumed.rows.len()
            );
        }
    }

    #[test]
    fn hundred_turn_keyframe_resume_reads_at_most_keyframe_every_rows() {
        let dir = tempfile::tempdir().unwrap();
        let log = GateLog::open(dir.path()).unwrap();
        for i in 0..100u64 {
            let seq = log
                .commit_turn("s-100", &json!({ "i": i, "msg": "turn" }), None)
                .unwrap();
            assert_eq!(seq, i);
        }
        assert_eq!(log.row_count("s-100").unwrap(), 100);
        let resumed = log.resume_tail("s-100").unwrap();
        assert_eq!(resumed.keyframe_seq, Some(96));
        assert!(resumed.rows.len() <= KEYFRAME_EVERY as usize);
        assert_eq!(resumed.rows.len(), 4);
        assert_eq!(resumed.rows[0].kind, "keyframe");
        assert_eq!(resumed.rows[3].seq, 99);
    }

    #[test]
    fn large_identical_outputs_deduplicate_to_one_blob_and_hydrate() {
        let dir = tempfile::tempdir().unwrap();
        let log = GateLog::open(dir.path()).unwrap();
        let huge = "A".repeat(INLINE_MAX + 512);
        let turn = json!({ "tool": "rg", "output": huge });
        log.commit_turn("s-blob", &turn, None).unwrap();
        log.commit_turn("s-blob", &turn, None).unwrap();

        let blob_count = std::fs::read_dir(dir.path().join("blobs"))
            .unwrap()
            .filter_map(Result::ok)
            .filter(|e| e.path().extension().and_then(|s| s.to_str()) == Some("zst"))
            .count();
        assert_eq!(blob_count, 1, "identical large outputs must deduplicate");

        let resumed = log.resume_tail("s-blob").unwrap();
        assert!(resumed.rows[0].payload.get("output").unwrap().get("$blob").is_some());
        let hydrated = log.hydrate_values(&resumed.rows[0].payload).unwrap();
        assert_eq!(hydrated["output"], huge);
    }

    #[test]
    fn fence_effect_prevents_duplicate_side_effects_across_restarts() {
        let dir = tempfile::tempdir().unwrap();
        {
            let log = GateLog::open(dir.path()).unwrap();
            assert!(log.fence_effect("s-eff", "post-pr-comment:42").unwrap());
            assert!(!log.fence_effect("s-eff", "post-pr-comment:42").unwrap());
        }
        let reopened = GateLog::open(dir.path()).unwrap();
        assert!(!reopened.fence_effect("s-eff", "post-pr-comment:42").unwrap());
        assert!(reopened.fence_effect("s-eff", "post-pr-comment:43").unwrap());
    }
}
