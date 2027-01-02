//! Fleet inspection commands (`gamb fleet …`) over `sakanacode_core` primitives.
//!
//! Exposes reusable helpers for `zish ask` escalation queues, `zish bus`
//! channel logs, and SQLite FTS5 recall over local JSONL session transcripts.

use std::collections::HashSet;
use std::path::{Path, PathBuf};

use anyhow::{anyhow, ensure, Context, Result};
use sakanacode_core::ask_queue::{self, AskEntry};
use sakanacode_core::bus_tail::{self, BusMessage};
use sakanacode_core::memory_index::{MemoryIndex, RecallHit};
use sakanacode_core::project_config;
use serde_json::{json, Value};

use crate::cli::FleetCmd;

fn resolve_asks_dir(dir: Option<&Path>) -> Result<PathBuf> {
    match dir {
        Some(path) => Ok(path.to_path_buf()),
        None => ask_queue::default_dir()
            .ok_or_else(|| anyhow!("cannot determine default asks directory (~/.zish/asks)")),
    }
}

fn resolve_bus_dir(dir: Option<&Path>) -> Result<PathBuf> {
    match dir {
        Some(path) => Ok(path.to_path_buf()),
        None => bus_tail::default_root()
            .ok_or_else(|| anyhow!("cannot determine default bus directory (~/.zish/bus)")),
    }
}

/// List pending `zish ask` escalation prompts.
pub fn list_asks(dir: Option<&Path>) -> Result<Vec<AskEntry>> {
    let dir = resolve_asks_dir(dir)?;
    ask_queue::list_pending(&dir).with_context(|| format!("list pending asks in {}", dir.display()))
}

/// Answer a pending `zish ask` prompt atomically.
pub fn answer_ask(dir: Option<&Path>, id: &str, response: &str) -> Result<()> {
    ensure!(!id.trim().is_empty(), "ask id cannot be empty");
    ensure!(!response.trim().is_empty(), "answer response cannot be empty");
    let dir = resolve_asks_dir(dir)?;
    ask_queue::answer(&dir, id, response)
        .with_context(|| format!("write answer for ask {id:?} in {}", dir.display()))
}

/// List available `zish bus` channel names.
pub fn list_bus_channels(dir: Option<&Path>) -> Result<Vec<String>> {
    let dir = resolve_bus_dir(dir)?;
    bus_tail::list_channels(&dir).with_context(|| format!("list bus channels in {}", dir.display()))
}

/// Read messages from a `zish bus` channel strictly after an optional cursor.
pub fn read_bus_messages(
    dir: Option<&Path>,
    channel: &str,
    after: Option<&str>,
    limit: usize,
) -> Result<Vec<BusMessage>> {
    let dir = resolve_bus_dir(dir)?;
    bus_tail::read_channel(&dir, channel, after, limit)
        .with_context(|| format!("read bus channel {channel:?} in {}", dir.display()))
}

/// Search local JSONL session transcripts with an in-memory SQLite FTS5 index.
pub fn recall_sessions(cwd: &Path, query: &str, limit: usize) -> Result<Vec<RecallHit>> {
    let global_dir = project_config::global_config_dir();
    recall_sessions_in(cwd, global_dir.as_deref(), query, limit)
}

fn recall_sessions_in(
    cwd: &Path,
    global_dir: Option<&Path>,
    query: &str,
    limit: usize,
) -> Result<Vec<RecallHit>> {
    if query.trim().is_empty() || limit == 0 {
        return Ok(Vec::new());
    }

    let mut session_dirs = vec![cwd.join(".gamb").join("sessions")];
    if let Some(global_dir) = global_dir {
        let projects_dir = global_dir.join("projects");
        if let Ok(entries) = std::fs::read_dir(&projects_dir) {
            for entry in entries.flatten() {
                if entry.file_type().map(|t| t.is_dir()).unwrap_or(false) {
                    session_dirs.push(entry.path().join("sessions"));
                }
            }
        }
    }

    let mut index = MemoryIndex::open_in_memory()?;
    let mut seen_files = HashSet::new();

    for dir in session_dirs {
        let Ok(entries) = std::fs::read_dir(&dir) else {
            continue;
        };
        let mut paths: Vec<PathBuf> = entries
            .flatten()
            .map(|entry| entry.path())
            .filter(|path| {
                path.is_file() && path.extension().and_then(|ext| ext.to_str()) == Some("jsonl")
            })
            .collect();
        paths.sort();

        for path in paths {
            let dedup_key = std::fs::canonicalize(&path).unwrap_or_else(|_| path.clone());
            if !seen_files.insert(dedup_key) {
                continue;
            }
            let Ok(raw) = std::fs::read_to_string(&path) else {
                continue;
            };
            let entries = extract_jsonl_entries(&raw);
            if entries.is_empty() {
                continue;
            }
            let source_id = path
                .file_stem()
                .and_then(|stem| stem.to_str())
                .unwrap_or("session");
            let entry_refs: Vec<(&str, &str)> = entries
                .iter()
                .map(|(role, text)| (role.as_str(), text.as_str()))
                .collect();
            index.replace_source(source_id, &entry_refs)?;
        }
    }

    index.search(query, limit)
}

fn extract_jsonl_entries(raw: &str) -> Vec<(String, String)> {
    let mut entries = Vec::new();
    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let Ok(val) = serde_json::from_str::<Value>(trimmed) else {
            continue;
        };
        let role = val
            .get("role")
            .or_else(|| val.get("type"))
            .and_then(Value::as_str)
            .unwrap_or("event")
            .to_owned();
        let text = ["content", "text", "message"]
            .into_iter()
            .find_map(|key| val.get(key).and_then(Value::as_str))
            .map(str::trim)
            .filter(|s| !s.is_empty());
        if let Some(text) = text {
            entries.push((role, text.to_owned()));
        }
    }
    entries
}

/// Run a `gamb fleet` CLI subcommand and print human-readable or JSON output.
pub fn run_fleet(cmd: FleetCmd, cwd: &Path, as_json: bool) -> Result<()> {
    match cmd {
        FleetCmd::Asks { dir } => {
            let asks = list_asks(dir.as_deref())?;
            if as_json {
                println!("{}", serde_json::to_string_pretty(&asks)?);
            } else if asks.is_empty() {
                println!("no pending asks");
            } else {
                for ask in asks {
                    if ask.options.is_empty() {
                        println!("{}\t{}", ask.id, ask.question);
                    } else {
                        println!("{}\t{}\t[{}]", ask.id, ask.question, ask.options.join(", "));
                    }
                }
            }
        }
        FleetCmd::Answer { id, response, dir } => {
            let joined = response.join(" ");
            answer_ask(dir.as_deref(), &id, &joined)?;
            if as_json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&json!({
                        "id": id,
                        "response": joined,
                        "status": "answered",
                    }))?
                );
            } else {
                println!("answered {id}");
            }
        }
        FleetCmd::Bus {
            channel,
            after,
            limit,
            dir,
        } => match channel {
            None => {
                let channels = list_bus_channels(dir.as_deref())?;
                if as_json {
                    println!("{}", serde_json::to_string_pretty(&channels)?);
                } else if channels.is_empty() {
                    println!("no bus channels");
                } else {
                    for name in channels {
                        println!("{name}");
                    }
                }
            }
            Some(channel) => {
                let messages =
                    read_bus_messages(dir.as_deref(), &channel, after.as_deref(), limit)?;
                if as_json {
                    println!("{}", serde_json::to_string_pretty(&messages)?);
                } else if messages.is_empty() {
                    println!("no messages in {channel}");
                } else {
                    for msg in messages {
                        println!("{}\t{}\t{}", msg.cursor, msg.from, msg.text);
                    }
                }
            }
        },
        FleetCmd::Recall { query, limit } => {
            let hits = recall_sessions(cwd, &query, limit)?;
            if as_json {
                println!("{}", serde_json::to_string_pretty(&hits)?);
            } else if hits.is_empty() {
                println!("no recall hits for {query:?}");
            } else {
                for hit in hits {
                    println!("{}\t{}\t{}", hit.source_id, hit.role, hit.snippet);
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn asks_list_and_answer_roundtrip() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("ask-001.json"),
            r#"{"question":"Deploy release?","options":["yes","no"],"multi":false}"#,
        )
        .unwrap();

        let pending = list_asks(Some(dir.path())).unwrap();
        assert_eq!(pending.len(), 1);
        assert_eq!(pending[0].id, "ask-001");
        assert_eq!(pending[0].question, "Deploy release?");
        assert_eq!(pending[0].options, vec!["yes", "no"]);

        assert!(answer_ask(Some(dir.path()), "ask-001", "   ").is_err());

        answer_ask(Some(dir.path()), "ask-001", "yes").unwrap();
        assert!(list_asks(Some(dir.path())).unwrap().is_empty());
        assert_eq!(
            std::fs::read_to_string(dir.path().join("ask-001.answer")).unwrap(),
            "yes"
        );
    }

    #[test]
    fn bus_lists_channels_and_reads_messages() {
        let root = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(root.path().join("blobs")).unwrap();
        std::fs::create_dir_all(root.path().join("ops")).unwrap();
        std::fs::create_dir_all(root.path().join("tasks")).unwrap();
        std::fs::write(
            root.path().join("tasks/0000000000000001-000"),
            r#"{"ts":100,"from":"planner","text":"queued build"}"#,
        )
        .unwrap();
        std::fs::write(
            root.path().join("tasks/0000000000000002-000"),
            r#"{"ts":200,"from":"worker","hop":1,"refs":["r1"],"text":"build green"}"#,
        )
        .unwrap();

        let channels = list_bus_channels(Some(root.path())).unwrap();
        assert_eq!(channels, vec!["ops", "tasks"]);

        let all = read_bus_messages(Some(root.path()), "tasks", None, 10).unwrap();
        assert_eq!(all.len(), 2);
        assert_eq!(all[0].from, "planner");
        assert_eq!(all[1].text, "build green");

        let after = read_bus_messages(
            Some(root.path()),
            "tasks",
            Some("0000000000000001-000"),
            10,
        )
        .unwrap();
        assert_eq!(after.len(), 1);
        assert_eq!(after[0].from, "worker");
        assert_eq!(after[0].hop, Some(1));
    }

    #[test]
    fn recall_indexes_workspace_jsonl_and_ranks_hits() {
        let workspace = tempfile::tempdir().unwrap();
        let sessions = workspace.path().join(".gamb").join("sessions");
        std::fs::create_dir_all(&sessions).unwrap();
        std::fs::write(
            sessions.join("sess-alpha.jsonl"),
            concat!(
                "not json at all\n",
                r#"{"role":"user","content":"Investigate bubblewrap seccomp filter"}"#,
                "\n",
                r#"{"type":"note","text":"Secondary mention of bubblewrap"}"#,
                "\n",
            ),
        )
        .unwrap();
        std::fs::write(
            sessions.join("sess-beta.jsonl"),
            r#"{"role":"assistant","message":"Unrelated database migration notes"}"#,
        )
        .unwrap();

        let hits = recall_sessions_in(workspace.path(), None, "bubblewrap", 5).unwrap();
        assert_eq!(hits.len(), 2);
        assert!(hits.iter().all(|h| h.source_id == "sess-alpha"));
        assert!(hits.iter().any(|h| h.role == "user" && h.snippet.contains("bubblewrap")));
        assert!(hits.iter().any(|h| h.role == "note" && h.snippet.contains("bubblewrap")));
    }
}
