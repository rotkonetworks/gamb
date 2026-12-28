//! The index of sessions across workspaces.
//!
//! SQLite at `$GAMB_HOME/sessions.db` (the pre-rebrand `$SAKANA_HOME` is
//! still read), shared by every frontend. The
//! transcript stays the trajectory; a row is what a list needs, and
//! [`SessionStore::backfill`] rebuilds rows from transcripts.
//!
//! A frontend opens the store and hands it to `AgentState::with_session_store`;
//! core never opens one itself. Writes from a session are best-effort. Schema
//! changes append an `M::up` to [`migrations`]; shipped entries are never edited.

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use anyhow::{Context, Result};
use rusqlite::{params, Connection, OptionalExtension};
use rusqlite_migration::{Migrations, M};

use crate::agent::UiKind;
use crate::constants::path::LEGACY_SAKANA_DIR;
use crate::constants::path::SESSION_STORE_DB_FILE as DB_FILE;
use crate::constants::session_store::{BUSY_TIMEOUT, NAME_SIDECAR};
use crate::transcript::{self, Record};

fn migrations() -> Migrations<'static> {
    Migrations::new(vec![M::up(SCHEMA_V1), M::up(SCHEMA_V2)])
}

const SCHEMA_V1: &str = r#"
CREATE TABLE sessions (
  id               TEXT PRIMARY KEY,
  project          TEXT NOT NULL,
  ui_kind          TEXT,
  title            TEXT NOT NULL DEFAULT '',
  name             TEXT,
  model            TEXT NOT NULL DEFAULT '',
  reasoning_effort TEXT NOT NULL DEFAULT '',
  turns            INTEGER NOT NULL DEFAULT 0,
  created_at       INTEGER NOT NULL,
  updated_at       INTEGER NOT NULL
);
CREATE INDEX idx_sessions_project_updated ON sessions(project, updated_at DESC);
"#;

// A NULL name means no title; existing non-NULL names were all chosen manually.
const SCHEMA_V2: &str = r#"
ALTER TABLE sessions ADD COLUMN name_is_manual INTEGER NOT NULL DEFAULT 0;
UPDATE sessions SET name_is_manual = 1 WHERE name IS NOT NULL;
"#;

const SELECT_SESSION: &str = "SELECT id, project, ui_kind, title, name, model, reasoning_effort, \
                              turns, created_at, updated_at, name_is_manual FROM sessions";

/// One session, as the index knows it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SessionRow {
    /// The transcript's file stem.
    pub id: String,
    /// The workspace the transcript lives under.
    pub project: PathBuf,
    /// The frontend that last opened it (`UiKind`'s display form); `None` when
    /// rebuilt from a transcript.
    pub ui_kind: Option<String>,
    /// The first user message, one line; shown when no title has been set.
    pub title: String,
    /// The displayed title when set, whether chosen by a person or generated.
    pub name: Option<String>,
    /// Whether the set name is user-chosen, rather than automatically generated.
    pub name_is_manual: bool,
    pub model: String,
    pub reasoning_effort: String,
    /// User messages so far.
    pub turns: u64,
    /// Unix epoch millis.
    pub created_ms: u64,
    /// Unix epoch millis of the last record appended.
    pub updated_ms: u64,
}

impl SessionRow {
    /// What to call the session on screen: its set title, else the opening prompt.
    pub fn label(&self) -> &str {
        self.name.as_deref().unwrap_or(&self.title)
    }
}

#[derive(Debug)]
pub struct SessionStore {
    conn: Mutex<Connection>,
}

impl SessionStore {
    /// The default location, `$GAMB_HOME/sessions.db` (falling back to the
    /// pre-rebrand `$SAKANA_HOME` / `~/.sakana` when that is what exists);
    /// `None` without a home.
    pub fn default_path() -> Option<PathBuf> {
        Some(crate::project_config::global_config_dir()?.join(DB_FILE))
    }

    /// The session-store location for a new store: always under
    /// `$GAMB_HOME`/`~/.gamb`.
    pub fn default_path_for_write() -> Option<PathBuf> {
        Some(crate::project_config::global_config_dir_for_write()?.join(DB_FILE))
    }

    /// Open (creating) the store at `path` and bring its schema up to date.
    pub fn open(path: &Path) -> Result<Self> {
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir).with_context(|| format!("create {}", dir.display()))?;
        }
        let conn = Connection::open(path)
            .with_context(|| format!("open session store {}", path.display()))?;
        // WAL cannot be set inside a transaction, and each migration runs in one.
        conn.pragma_update(None, "journal_mode", "WAL").ok();
        conn.busy_timeout(BUSY_TIMEOUT)?;
        Self::prepared(conn)
    }

    /// Merge pre-rebrand `~/.sakana/sessions.db` rows when both directories
    /// exist and no env var redirects `GAMB_HOME`/`SAKANA_HOME`.
    pub fn import_legacy_default(&self, opened_path: &Path) {
        let env_redirected = crate::constants::envkey::var_fallback(
            crate::constants::envkey::HOME,
            crate::constants::envkey::LEGACY_HOME,
        )
        .is_some();
        if env_redirected || cfg!(test) {
            return;
        }
        let Some(legacy_path) =
            std::env::home_dir().map(|h| h.join(LEGACY_SAKANA_DIR).join(DB_FILE))
        else {
            return;
        };
        let same = std::fs::canonicalize(&legacy_path).ok()
            == std::fs::canonicalize(opened_path).ok();
        if legacy_path.is_file() && !same {
            if let Err(e) = self.import_legacy_from(&legacy_path) {
                log::warn!(
                    "legacy session import from {} failed ({e:#})",
                    legacy_path.display()
                );
            }
        }
    }

    /// The store at [`Self::default_path`], or an in-memory one when it cannot
    /// be opened, logged once.
    pub fn open_default() -> Self {
        let Some(default_path) = Self::default_path() else {
            log::warn!("session index unavailable (no home folder for $GAMB_HOME); indexing this run only");
            return Self::in_memory();
        };
        let store = Self::open(&default_path).unwrap_or_else(|e| {
            log::warn!("session index unavailable ({e:#}); indexing this run only");
            Self::in_memory()
        });
        store.import_legacy_default(&default_path);
        store
    }

    /// Merge session rows from a pre-rebrand `sessions.db` (read-only) without
    /// clobbering newer names, turn counts, or timestamps in this store.
    pub(crate) fn import_legacy_from(&self, legacy_path: &Path) -> Result<usize> {
        let flags = rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY
            | rusqlite::OpenFlags::SQLITE_OPEN_NO_MUTEX;
        let legacy = Connection::open_with_flags(legacy_path, flags)
            .with_context(|| format!("open legacy session store {}", legacy_path.display()))?;
        legacy.busy_timeout(BUSY_TIMEOUT)?;

        let has_table: bool = legacy
            .query_row(
                "SELECT EXISTS(SELECT 1 FROM sqlite_master WHERE type='table' AND name='sessions')",
                [],
                |row| row.get(0),
            )
            .unwrap_or(false);
        if !has_table {
            return Ok(0);
        }

        let mut has_manual = false;
        let mut info = legacy.prepare("PRAGMA table_info(sessions)")?;
        let cols = info.query_map([], |row| row.get::<_, String>(1))?;
        for col in cols {
            if col? == "name_is_manual" {
                has_manual = true;
            }
        }
        drop(info);

        let select_sql = if has_manual {
            "SELECT id, project, ui_kind, title, name, model, reasoning_effort, turns, created_at, updated_at, name_is_manual FROM sessions"
        } else {
            "SELECT id, project, ui_kind, title, name, model, reasoning_effort, turns, created_at, updated_at, 0 FROM sessions"
        };

        type LegacyRow = (
            String,
            String,
            Option<String>,
            String,
            Option<String>,
            String,
            String,
            i64,
            i64,
            i64,
            i64,
        );
        let mut stmt = legacy.prepare(select_sql)?;
        let rows: Vec<LegacyRow> = stmt
            .query_map([], |r| {
                Ok((
                    r.get(0)?,
                    r.get(1)?,
                    r.get(2)?,
                    r.get(3)?,
                    r.get(4)?,
                    r.get(5)?,
                    r.get(6)?,
                    r.get(7)?,
                    r.get(8)?,
                    r.get(9)?,
                    r.get(10)?,
                ))
            })?
            .collect::<rusqlite::Result<Vec<_>>>()?;

        if rows.is_empty() {
            return Ok(0);
        }

        let count = rows.len();
        self.with_conn(|conn| {
            let tx = conn.unchecked_transaction()?;
            let mut upsert = tx.prepare(
                "INSERT INTO sessions
                   (id, project, ui_kind, title, name, model, reasoning_effort, turns, created_at, updated_at, name_is_manual)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11)
                 ON CONFLICT(id) DO UPDATE SET
                   name = COALESCE(sessions.name, excluded.name),
                   name_is_manual = CASE WHEN sessions.name IS NULL THEN excluded.name_is_manual ELSE sessions.name_is_manual END,
                   turns = MAX(sessions.turns, excluded.turns),
                   updated_at = MAX(sessions.updated_at, excluded.updated_at)",
            )?;
            for row in &rows {
                upsert.execute(params![
                    row.0, row.1, row.2, row.3, row.4, row.5, row.6, row.7, row.8, row.9, row.10
                ])?;
            }
            drop(upsert);
            tx.commit()?;
            Ok(())
        })?;
        Ok(count)
    }

    pub fn in_memory() -> Self {
        Self::prepared(Connection::open_in_memory().expect("an in-memory sqlite"))
            .expect("the schema applies to an empty database")
    }

    fn prepared(mut conn: Connection) -> Result<Self> {
        migrations()
            .to_latest(&mut conn)
            .context("migrate session store")?;
        Ok(Self {
            conn: Mutex::new(conn),
        })
    }

    fn with_conn<T>(&self, f: impl FnOnce(&Connection) -> rusqlite::Result<T>) -> Result<T> {
        let conn = self.conn.lock().expect("session store mutex poisoned");
        Ok(f(&conn)?)
    }

    /// Register a spawn or resume. A new row dates from the id's millis; a
    /// known row only learns its opener, model and effort.
    pub fn opened(
        &self,
        id: &str,
        project: &Path,
        ui_kind: &UiKind,
        model: Option<&str>,
        effort: Option<&str>,
    ) -> Result<()> {
        let created = transcript::id_millis(id).unwrap_or_else(transcript::now_millis);
        let ui_kind = (!matches!(ui_kind, UiKind::Unknown)).then(|| ui_kind.to_string());
        self.with_conn(|conn| {
            conn.execute(
                "INSERT INTO sessions
                   (id, project, ui_kind, model, reasoning_effort, created_at, updated_at)
                 VALUES (?1, ?2, ?3, COALESCE(?4, ''), COALESCE(?5, ''), ?6, ?6)
                 ON CONFLICT(id) DO UPDATE SET
                   project = excluded.project,
                   ui_kind = COALESCE(?3, ui_kind),
                   model = COALESCE(?4, model),
                   reasoning_effort = COALESCE(?5, reasoning_effort)",
                params![id, project_key(project), ui_kind, model, effort, created],
            )?;
            Ok(())
        })
    }

    /// Mirror an appended record: `updated_at`, a turn per user message, the
    /// first one as title. Reads a record as [`transcript::summarize`] does, so
    /// live and backfilled rows agree.
    pub fn touch(&self, id: &str, record: &Record) -> Result<()> {
        let (turn, title) = match record {
            Record::Message { message, .. } if message.is_user_input() => (
                1, // increment turn counter only after a user message.
                // suggest one-line title only from the user message.
                transcript::one_line(message.content.as_deref().unwrap_or_default()),
            ),
            Record::Message { .. }
            | Record::Compaction { .. }
            | Record::Middleware { .. }
            | Record::Queue { .. }
            | Record::Accepted { .. }
            | Record::TurnFailed { .. }
            | Record::TokenUsage { .. } => (0, String::new()),
        };
        self.with_conn(|conn| {
            conn.execute(
                "UPDATE sessions SET
                   updated_at = ?2,
                   turns = turns + ?3,
                   title = CASE WHEN title = '' THEN ?4 ELSE title END
                 WHERE id = ?1",
                params![id, record.ts(), turn, title],
            )?;
            Ok(())
        })
    }

    /// Set a manual title, or clear any title with an empty one.
    pub fn rename(&self, id: &str, name: &str) -> Result<()> {
        let name = name.trim();
        self.with_conn(|conn| {
            conn.execute(
                "UPDATE sessions SET name = ?2,
                   name_is_manual = ?2 IS NOT NULL
                 WHERE id = ?1",
                params![id, (!name.is_empty()).then_some(name)],
            )?;
            Ok(())
        })
    }

    /// Try to store a generated title and report if it changed.
    ///
    /// This function returns `Ok(false)` when `title` does not satisfy the format, or
    /// the previous title is identical to the new one. The database error is propagated
    /// as `anyhow::Error`.
    pub(crate) fn set_generated_title(&self, id: &str, title: &str) -> Result<bool> {
        let title = title.trim();
        if title.is_empty() || title.chars().count() > 120 {
            return Ok(false);
        }
        self.with_conn(|conn| {
            Ok(conn.execute(
                "UPDATE sessions SET name = ?2 WHERE id = ?1 AND name_is_manual = 0
                 AND name IS NOT ?2",
                params![id, title],
            )? > 0)
        })
    }

    pub fn get(&self, id: &str) -> Result<Option<SessionRow>> {
        self.with_conn(|conn| {
            conn.prepare(&format!("{SELECT_SESSION} WHERE id = ?1"))?
                .query_row([id], session_row)
                .optional()
        })
    }

    /// Sessions of `project`, or of every project, newest activity first.
    pub fn list(&self, project: Option<&Path>) -> Result<Vec<SessionRow>> {
        self.with_conn(|conn| {
            conn.prepare(&format!(
                "{SELECT_SESSION} WHERE ?1 IS NULL OR project = ?1
                 ORDER BY updated_at DESC, id DESC"
            ))?
            .query_map([project.map(project_key)], session_row)?
            .collect()
        })
    }

    /// Drop the row. The transcript is the caller's to remove.
    pub fn delete(&self, id: &str) -> Result<()> {
        self.with_conn(|conn| {
            conn.execute("DELETE FROM sessions WHERE id = ?1", [id])?;
            Ok(())
        })
    }

    /// Index every transcript under `project` that has no row there, with its
    /// `.name` sidecar. A `<id>.events.jsonl` log beside a headless transcript
    /// is not a session. A row the id already has follows the transcript to this
    /// project, so a moved folder lists again once it is opened at its new
    /// path. Unreadable files are skipped.
    pub fn backfill(&self, project: &Path) -> Result<()> {
        let key = project_key(project);
        let known: HashSet<String> = self.with_conn(|conn| {
            conn.prepare("SELECT id FROM sessions WHERE project = ?1")?
                .query_map([&key], |r| r.get(0))?
                .collect()
        })?;
        // Sweep both the `.gamb` and the pre-rebrand `.sakana` sessions
        // directories; a session id is indexed once regardless of which one
        // holds its transcript.
        let mut paths: Vec<PathBuf> = Vec::new();
        for dir in transcript::sessions_dirs(project) {
            let Ok(entries) = std::fs::read_dir(dir) else {
                continue;
            };
            paths.extend(entries.flatten().map(|entry| entry.path()));
        }
        if paths.is_empty() {
            return Ok(());
        }
        for path in paths {
            // Headless exec writes `<id>.events.jsonl` beside the transcript.
            // That file is a native event log, not a second session.
            if path
                .file_name()
                .and_then(|name| name.to_str())
                .is_some_and(|name| name.ends_with(".events.jsonl"))
            {
                continue;
            }
            let indexed = path.extension().is_none_or(|ext| ext != "jsonl")
                || path
                    .file_stem()
                    .is_none_or(|stem| known.contains(&*stem.to_string_lossy()));
            if indexed {
                continue;
            }
            let Some(summary) = transcript::summarize(&path) else {
                continue;
            };
            let name = std::fs::read_to_string(path.with_extension(NAME_SIDECAR))
                .ok()
                .map(|name| name.trim().to_owned())
                .filter(|name| !name.is_empty());
            self.with_conn(|conn| {
                conn.execute(
                    "INSERT INTO sessions
                       (id, project, title, name, name_is_manual, turns, created_at, updated_at)
                     VALUES (?1, ?2, ?3, ?4, ?4 IS NOT NULL, ?5, ?6, ?7)
                     ON CONFLICT(id) DO UPDATE SET project = excluded.project",
                    params![
                        summary.id,
                        key,
                        summary.title,
                        name,
                        summary.turns as u64,
                        summary.created_ms,
                        summary.updated_ms,
                    ],
                )?;
                Ok(())
            })?;
        }
        Ok(())
    }
}

/// One spelling per directory, so `-C .`, a symlinked path and the path a GUI
/// project was added with meet on the same rows.
fn project_key(project: &Path) -> String {
    let absolute = std::path::absolute(project).unwrap_or_else(|_| project.to_path_buf());
    absolute
        .canonicalize()
        .unwrap_or(absolute)
        .to_string_lossy()
        .into_owned()
}

fn session_row(r: &rusqlite::Row<'_>) -> rusqlite::Result<SessionRow> {
    Ok(SessionRow {
        id: r.get(0)?,
        project: PathBuf::from(r.get::<_, String>(1)?),
        ui_kind: r.get(2)?,
        title: r.get(3)?,
        name: r.get(4)?,
        name_is_manual: r.get(10)?,
        model: r.get(5)?,
        reasoning_effort: r.get(6)?,
        turns: r.get(7)?,
        created_ms: r.get(8)?,
        updated_ms: r.get(9)?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::client::message::Message;
    use crate::transcript::{session_file_path, Transcript};

    fn store(dir: &Path) -> SessionStore {
        SessionStore::open(&dir.join("sessions.db")).unwrap()
    }

    fn message_at(ts: u64, message: Message) -> Record {
        Record::Message { ts, message }
    }

    /// A row dates from its id; records set `updated_at`, user messages count
    /// as turns and the first becomes the title; reopening is not activity.
    #[test]
    fn opened_and_touch_build_the_row() {
        let dir = tempfile::tempdir().unwrap();
        let store = store(dir.path());
        let project = dir.path().join("proj");
        let id = "0000000005000-abcd0000";

        store
            .opened(id, &project, &UiKind::Cli, Some("fugu"), Some("high"))
            .unwrap();
        let row = store.get(id).unwrap().unwrap();
        assert_eq!((row.created_ms, row.updated_ms, row.turns), (5000, 5000, 0));
        assert_eq!(row.ui_kind.as_deref(), Some("cli"));
        assert_eq!(row.model, "fugu");
        assert_eq!(row.project, project);

        let long = "x".repeat(400);
        store
            .touch(id, &message_at(5001, Message::system("be helpful")))
            .unwrap();
        store
            .touch(
                id,
                &message_at(5002, Message::user("fix the\n flaky  test")),
            )
            .unwrap();
        store
            .touch(id, &message_at(5003, Message::assistant("found it")))
            .unwrap();
        store
            .touch(id, &message_at(5004, Message::user(&long)))
            .unwrap();
        // Attachments alone are a turn too.
        store
            .touch(id, &message_at(5005, Message::user("")))
            .unwrap();
        store
            .touch(
                id,
                &message_at(
                    5006,
                    Message {
                        author: Some("agent-child".to_owned()),
                        ..Message::user("child report")
                    },
                ),
            )
            .unwrap();
        let row = store.get(id).unwrap().unwrap();
        assert_eq!((row.turns, row.updated_ms), (3, 5006));
        assert_eq!(row.title, "fix the flaky test");
        assert!(!row.name_is_manual);

        store
            .opened(id, &project, &UiKind::Gui, Some("fugu-max"), None)
            .unwrap();
        let row = store.get(id).unwrap().unwrap();
        assert_eq!(row.ui_kind.as_deref(), Some("gui"));
        assert_eq!(row.model, "fugu-max");
        assert_eq!(
            row.reasoning_effort, "high",
            "no effort given changes nothing"
        );
        assert_eq!((row.updated_ms, row.turns), (5006, 3));
        assert!(store.get("nope").unwrap().is_none());
    }

    /// The name is the label while set; clearing hands the label back.
    #[test]
    fn name_wins_over_title_until_cleared() {
        let dir = tempfile::tempdir().unwrap();
        let store = store(dir.path());
        let id = "0000000001000-aaaaaaaa";
        store
            .opened(id, dir.path(), &UiKind::Cli, None, None)
            .unwrap();
        store
            .touch(id, &Record::message(Message::user("cat README.md for me")))
            .unwrap();
        assert_eq!(
            store.get(id).unwrap().unwrap().label(),
            "cat README.md for me"
        );

        store.rename(id, "  the readme spelunk ").unwrap();
        let row = store.get(id).unwrap().unwrap();
        assert_eq!(row.name.as_deref(), Some("the readme spelunk"));
        assert!(row.name_is_manual);
        assert_eq!(row.label(), "the readme spelunk");

        store.rename(id, "").unwrap();
        let row = store.get(id).unwrap().unwrap();
        assert_eq!(row.name, None);
        assert!(!row.name_is_manual);
        assert_eq!(row.label(), "cat README.md for me");
    }

    #[test]
    fn generated_titles_persist_without_overwriting_manual_names_or_activity() {
        let dir = tempfile::tempdir().unwrap();
        let store = store(dir.path());
        let id = "0000000001000-aaaaaaaa";
        store
            .opened(id, dir.path(), &UiKind::Gui, None, None)
            .unwrap();
        store
            .touch(id, &Record::message(Message::user("How do I fix this?")))
            .unwrap();
        let updated_ms = store.get(id).unwrap().unwrap().updated_ms;

        assert!(store
            .set_generated_title(id, "  Rust build errors  ")
            .unwrap());
        let row = store.get(id).unwrap().unwrap();
        assert_eq!(row.label(), "Rust build errors");
        assert!(!row.name_is_manual);
        assert_eq!(row.updated_ms, updated_ms);
        assert!(!store.set_generated_title(id, "Rust build errors").unwrap());
        assert!(store
            .set_generated_title(id, "Rust dependency errors")
            .unwrap());

        store.rename(id, "My project").unwrap();
        assert!(!store.set_generated_title(id, "Ignored").unwrap());
        assert_eq!(store.get(id).unwrap().unwrap().label(), "My project");
        store.rename(id, "").unwrap();
        assert_eq!(
            store.get(id).unwrap().unwrap().label(),
            "How do I fix this?"
        );
        assert!(store.set_generated_title(id, "New topic").unwrap());
        assert!(!store.set_generated_title(id, "   ").unwrap());
        assert!(!store.set_generated_title(id, &"x".repeat(121)).unwrap());
        assert!(!store.set_generated_title("missing", "Title").unwrap());
    }

    /// Listing is newest activity first, by project or across all of them.
    #[test]
    fn list_orders_by_activity_and_filters_by_project() {
        let dir = tempfile::tempdir().unwrap();
        let store = store(dir.path());
        let a = dir.path().join("a");
        let b = dir.path().join("b");
        for (id, project) in [
            ("0000000001000-aaaaaaaa", &a),
            ("0000000002000-bbbbbbbb", &a),
            ("0000000003000-cccccccc", &b),
        ] {
            store.opened(id, project, &UiKind::Cli, None, None).unwrap();
        }
        store
            .touch(
                "0000000001000-aaaaaaaa",
                &message_at(9000, Message::user("old but busy")),
            )
            .unwrap();

        let ids = |rows: Vec<SessionRow>| rows.into_iter().map(|r| r.id).collect::<Vec<_>>();
        assert_eq!(
            ids(store.list(Some(&a)).unwrap()),
            ["0000000001000-aaaaaaaa", "0000000002000-bbbbbbbb"]
        );
        assert_eq!(
            ids(store.list(None).unwrap()),
            [
                "0000000001000-aaaaaaaa",
                "0000000003000-cccccccc",
                "0000000002000-bbbbbbbb"
            ]
        );
        store.delete("0000000001000-aaaaaaaa").unwrap();
        assert_eq!(
            ids(store.list(Some(&a)).unwrap()),
            ["0000000002000-bbbbbbbb"]
        );
    }

    /// A transcript with no row is indexed from the log with its name sidecar
    /// and no opener; rows already present are left alone, names included.
    #[test]
    fn backfill_indexes_transcripts_and_imports_names() {
        let dir = tempfile::tempdir().unwrap();
        let store = store(dir.path());
        let project = dir.path().join("proj");
        let old = "0000000004000-dddddddd";
        {
            let tx = Transcript::open(&project, old);
            tx.append(&message_at(4001, Message::system("be helpful")));
            tx.append(&message_at(4500, Message::user("port the picker")));
            tx.append(&message_at(4600, Message::assistant("on it")));
        }
        std::fs::write(
            session_file_path(&project, old).with_extension("name"),
            "the picker port\n",
        )
        .unwrap();
        let live = "0000000005000-eeeeeeee";
        Transcript::open(&project, live).append(&Record::message(Message::user("live")));
        store
            .opened(live, &project, &UiKind::Cli, None, None)
            .unwrap();
        store.rename(live, "chosen here").unwrap();
        std::fs::write(
            session_file_path(&project, live).with_extension("name"),
            "stale sidecar\n",
        )
        .unwrap();

        store.backfill(&project).unwrap();
        let row = store.get(old).unwrap().unwrap();
        assert_eq!(row.title, "port the picker");
        assert_eq!(row.name.as_deref(), Some("the picker port"));
        assert!(row.name_is_manual);
        assert_eq!(row.ui_kind, None);
        assert_eq!((row.turns, row.created_ms, row.updated_ms), (1, 4000, 4600));
        assert_eq!(row.project, project.canonicalize().unwrap());
        assert_eq!(
            store.get(live).unwrap().unwrap().name.as_deref(),
            Some("chosen here")
        );
        store.backfill(&project).unwrap();
        store.backfill(&dir.path().join("empty")).unwrap();
        assert_eq!(store.list(Some(&project)).unwrap().len(), 2);
    }

    /// A folder moved on disk lists again once it is indexed at its new path:
    /// its rows follow the transcripts, name and all.
    #[test]
    fn backfill_follows_a_moved_folder() {
        let dir = tempfile::tempdir().unwrap();
        let store = store(dir.path());
        let before = dir.path().join("before");
        let id = "0000000006000-ffffffff";
        Transcript::open(&before, id).append(&Record::message(Message::user("hi")));
        store.opened(id, &before, &UiKind::Gui, None, None).unwrap();
        store.rename(id, "kept").unwrap();

        let after = dir.path().join("after");
        std::fs::rename(&before, &after).unwrap();
        store.backfill(&after).unwrap();

        let rows = store.list(Some(&after)).unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].project, after.canonicalize().unwrap());
        assert_eq!(rows[0].name.as_deref(), Some("kept"));
        assert!(store.list(Some(&before)).unwrap().is_empty());
    }

    /// Headless runs write `<id>.events.jsonl` beside the transcript; that
    /// file is native events, not a second session.
    #[test]
    fn backfill_does_not_index_event_sidecar_files() {
        let dir = tempfile::tempdir().unwrap();
        let store = store(dir.path());
        let project = dir.path().join("proj");
        let id = "0000000007000-gggggggg";
        Transcript::open(&project, id).append(&Record::message(Message::user("hi")));
        let events = session_file_path(&project, id).with_extension("events.jsonl");
        std::fs::write(&events, r#"{"id":"s","msg":{"type":"turn_started"}}"#).unwrap();

        store.backfill(&project).unwrap();
        assert_eq!(
            store.list(Some(&project)).unwrap().len(),
            1,
            "only the transcript row, not the events sidecar"
        );
    }

    #[test]
    fn import_legacy_merges_without_clobbering_newer_rows() {
        let dir = tempfile::tempdir().unwrap();
        let legacy_path = dir.path().join("legacy.db");
        let legacy = SessionStore::open(&legacy_path).unwrap();
        let project = dir.path().join("proj");
        std::fs::create_dir_all(&project).unwrap();

        let only_legacy = "0000000008000-aaaaaaaa";
        legacy
            .opened(only_legacy, &project, &UiKind::Cli, Some("local"), Some("high"))
            .unwrap();
        legacy.rename(only_legacy, "gamb rebrand cleanup").unwrap();

        let shared = "0000000009000-bbbbbbbb";
        legacy
            .opened(shared, &project, &UiKind::Cli, Some("local"), Some("high"))
            .unwrap();
        legacy.rename(shared, "old name").unwrap();
        legacy.touch(shared, &message_at(9001, Message::user("first"))).unwrap();

        let current = SessionStore::open(&dir.path().join("current.db")).unwrap();
        current
            .opened(shared, &project, &UiKind::Cli, Some("local"), Some("high"))
            .unwrap();
        current.rename(shared, "new name").unwrap();
        current.touch(shared, &message_at(9500, Message::user("one"))).unwrap();
        current.touch(shared, &message_at(9600, Message::user("two"))).unwrap();

        let n = current.import_legacy_from(&legacy_path).unwrap();
        assert_eq!(n, 2);
        assert_eq!(
            current.get(only_legacy).unwrap().unwrap().name.as_deref(),
            Some("gamb rebrand cleanup")
        );
        let merged = current.get(shared).unwrap().unwrap();
        assert_eq!(merged.name.as_deref(), Some("new name"));
        assert_eq!(merged.turns, 2);
        assert_eq!(merged.updated_ms, 9600);

        // Idempotent on repeat import.
        assert_eq!(current.import_legacy_from(&legacy_path).unwrap(), 2);
        assert_eq!(current.list(Some(&project)).unwrap().len(), 2);
    }
}
