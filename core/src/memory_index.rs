//! Derived SQLite FTS5 recall index over plain JSONL transcripts and facts.
//!
//! Plain-text JSONL / Markdown files remain the single source of truth; this
//! index is purely derived and can be deleted and rebuilt at any time.

use std::path::Path;

use anyhow::Context;
use rusqlite::{params, Connection};
use serde::{Deserialize, Serialize};

/// One ranked search hit returned from the FTS5 index.
#[derive(Debug, Clone, Deserialize, Serialize, PartialEq, Eq)]
pub struct RecallHit {
    pub source_id: String,
    pub role: String,
    pub snippet: String,
}

/// Thin wrapper around a derived SQLite FTS5 database.
pub struct MemoryIndex {
    conn: Connection,
}

impl MemoryIndex {
    /// Open (or create) a derived FTS5 index at `path`.
    pub fn open(path: &Path) -> anyhow::Result<Self> {
        let conn = Connection::open(path)
            .with_context(|| format!("open memory index {}", path.display()))?;
        Self::init(conn)
    }

    /// Create an in-memory FTS5 index (useful for tests or ephemeral sessions).
    pub fn open_in_memory() -> anyhow::Result<Self> {
        let conn = Connection::open_in_memory().context("open in-memory FTS5 index")?;
        Self::init(conn)
    }

    fn init(conn: Connection) -> anyhow::Result<Self> {
        conn.execute_batch(
            "CREATE VIRTUAL TABLE IF NOT EXISTS recall USING fts5(
                source_id UNINDEXED,
                role UNINDEXED,
                body,
                tokenize = 'porter unicode61'
            );",
        )
        .context("initialize recall FTS5 table")?;
        Ok(Self { conn })
    }

    /// Replace all indexed entries for `source_id` with `entries`.
    pub fn replace_source(&mut self, source_id: &str, entries: &[(&str, &str)]) -> anyhow::Result<()> {
        let tx = self.conn.transaction()?;
        tx.execute("DELETE FROM recall WHERE source_id = ?1", params![source_id])?;
        {
            let mut stmt = tx.prepare(
                "INSERT INTO recall (source_id, role, body) VALUES (?1, ?2, ?3)",
            )?;
            for (role, body) in entries {
                if !body.trim().is_empty() {
                    stmt.execute(params![source_id, role, body])?;
                }
            }
        }
        tx.commit()?;
        Ok(())
    }

    /// Search indexed text using FTS5 BM25 ranking.
    pub fn search(&self, query: &str, limit: usize) -> anyhow::Result<Vec<RecallHit>> {
        if query.trim().is_empty() || limit == 0 {
            return Ok(Vec::new());
        }
        let mut stmt = self.conn.prepare(
            "SELECT source_id, role, snippet(recall, 2, '[', ']', '...', 16)
             FROM recall
             WHERE recall MATCH ?1
             ORDER BY bm25(recall)
             LIMIT ?2",
        )?;
        let rows = stmt.query_map(params![query, limit as i64], |r| {
            Ok(RecallHit {
                source_id: r.get(0)?,
                role: r.get(1)?,
                snippet: r.get(2)?,
            })
        })?;
        let mut hits = Vec::new();
        for row in rows {
            hits.push(row?);
        }
        Ok(hits)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn indexes_replaces_and_searches_with_fts5() {
        let mut idx = MemoryIndex::open_in_memory().unwrap();
        idx.replace_source(
            "session-1",
            &[
                ("user", "Wire fd 3 trace pipe across bubblewrap sandbox"),
                ("assistant", "Relocated trace fd with F_DUPFD_CLOEXEC inside zish"),
            ],
        )
        .unwrap();

        let hits = idx.search("bubblewrap", 5).unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].source_id, "session-1");
        assert!(hits[0].snippet.contains("bubblewrap"));

        idx.replace_source("session-1", &[("assistant", "Replaced with fresh facts")])
            .unwrap();
        assert!(idx.search("bubblewrap", 5).unwrap().is_empty());
    }
}
