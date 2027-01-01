//! `gamb-mcp` — minimal zero-Python stdio MCP server exposing local `gamb`
//! execution (against `glimmer-rdna4` over QUIC) and shared `zish` state
//! (`asks`, `bus`, `memory`) to Antigravity (App, IDE, and `agy` CLI).
//!
//! Strictly newline-delimited JSON-RPC 2.0 on stdout; diagnostics on stderr.

use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use sakanacode_core::{ask_queue, bus_tail};
use serde_json::{json, Value};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::process::Command;

const PROTOCOL_VERSION: &str = "2024-11-05";
const SERVER_VERSION: &str = env!("CARGO_PKG_VERSION");
const MAX_DIFF_BYTES: usize = 4096;
const MAX_TIMEOUT_SECS: u64 = 170;
const DEFAULT_TIMEOUT_SECS: u64 = 150;
/// `gamb delegate` is inherently slow (CDP round-trip + web-UI generation), so
/// its default timeout is the MCP client cap rather than [`DEFAULT_TIMEOUT_SECS`].
const DELEGATE_MAX_TIMEOUT_SECS: u64 = 170;

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let stdin = tokio::io::stdin();
    let mut stdout = tokio::io::stdout();
    let mut lines = BufReader::new(stdin).lines();

    while let Some(line) = lines.next_line().await? {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let req: Value = match serde_json::from_str(trimmed) {
            Ok(v) => v,
            Err(e) => {
                eprintln!("gamb-mcp: invalid JSON-RPC input: {e}");
                let err = json!({
                    "jsonrpc": "2.0",
                    "id": Value::Null,
                    "error": { "code": -32700, "message": format!("parse error: {e}") }
                });
                write_json(&mut stdout, &err).await?;
                continue;
            }
        };

        let id = req.get("id").cloned();
        let method = req.get("method").and_then(Value::as_str).unwrap_or("");
        let params = req.get("params").cloned().unwrap_or(Value::Null);

        // Notifications have no `id` and expect no reply.
        if id.is_none() {
            continue;
        }
        let id = id.unwrap();

        let resp = match method {
            "initialize" => {
                let ver = params
                    .get("protocolVersion")
                    .and_then(Value::as_str)
                    .unwrap_or(PROTOCOL_VERSION);
                json!({
                    "jsonrpc": "2.0",
                    "id": id,
                    "result": {
                        "protocolVersion": ver,
                        "capabilities": { "tools": {} },
                        "serverInfo": {
                            "name": "gamb-mcp",
                            "version": SERVER_VERSION,
                        }
                    }
                })
            }
            "ping" => json!({ "jsonrpc": "2.0", "id": id, "result": {} }),
            "tools/list" => json!({
                "jsonrpc": "2.0",
                "id": id,
                "result": { "tools": tool_definitions() }
            }),
            "tools/call" => {
                let name = params.get("name").and_then(Value::as_str).unwrap_or("");
                let args = params
                    .get("arguments")
                    .cloned()
                    .unwrap_or_else(|| json!({}));
                let (text, is_error) = dispatch_tool(name, &args).await;
                json!({
                    "jsonrpc": "2.0",
                    "id": id,
                    "result": {
                        "content": [{ "type": "text", "text": text }],
                        "isError": is_error,
                    }
                })
            }
            _ => json!({
                "jsonrpc": "2.0",
                "id": id,
                "error": { "code": -32601, "message": format!("method not found: {method}") }
            }),
        };

        write_json(&mut stdout, &resp).await?;
    }

    Ok(())
}

async fn write_json(stdout: &mut tokio::io::Stdout, value: &Value) -> anyhow::Result<()> {
    let mut line = serde_json::to_string(value)?;
    line.push('\n');
    stdout.write_all(line.as_bytes()).await?;
    stdout.flush().await?;
    Ok(())
}

fn tool_definitions() -> Value {
    json!([
        {
            "name": "gamb_run",
            "description": "Delegate a scoped coding or verification task to local gamb (zish + bwrap/Landlock/seccomp sandbox backed by RX 9070 XT glimmer-rdna4 over QUIC) and return output + git diff stat.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "prompt": { "type": "string", "description": "Scoped task instructions for gamb." },
                    "cwd": { "type": "string", "description": "Workspace directory (default: current directory)." },
                    "mode": {
                        "type": "string",
                        "enum": ["read-only", "workspace-write", "full-access"],
                        "description": "Sandbox mode (default: workspace-write)."
                    },
                    "model": { "type": "string", "description": "Optional model override." },
                    "timeout_secs": {
                        "type": "integer",
                        "minimum": 5,
                        "maximum": 170,
                        "description": "Execution timeout in seconds (default: 150, max: 170 to stay under Antigravity's 3-minute MCP limit)."
                    }
                },
                "required": ["prompt"]
            }
        },
        {
            "name": "zish_bus_tail",
            "description": "List channels, tail recent JSON messages, or publish a new message on zish's append-only bus (~/.zish/bus/).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "channel": { "type": "string", "description": "Channel name (omit to list all channels)." },
                    "limit": { "type": "integer", "minimum": 1, "maximum": 200, "description": "Max recent messages to return (default: 20)." },
                    "post_text": { "type": "string", "description": "If set with channel, publish a new message to the channel." },
                    "from": { "type": "string", "description": "Sender label when posting (default: antigravity)." }
                }
            }
        },
        {
            "name": "zish_ask",
            "description": "Manage zish's file-backed ask queue (~/.zish/asks/) for long-running job handoffs and structured questions.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "action": { "type": "string", "enum": ["list", "post", "answer"], "description": "Queue action." },
                    "id": { "type": "string", "description": "Ask ID (optional for post; required for answer)." },
                    "question": { "type": "string", "description": "Question/job text for post." },
                    "options": { "type": "array", "items": { "type": "string" }, "description": "Optional choice list for post." },
                    "multi": { "type": "boolean", "description": "Allow multiple choices for post." },
                    "answer": { "type": "string", "description": "Answer text for answer." }
                },
                "required": ["action"]
            }
        },
        {
            "name": "gamb_delegate",
            "description": "Delegate a scoped task to a remote web agent (e.g. Gemini web UI via CDP sidecar) and apply its verified .patch locally. Use this for non-local reasoning; prefer gamb_run for local execution.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "prompt": { "type": "string", "description": "Task for the remote agent (diff-shaped tasks work best)." },
                    "cwd": { "type": "string", "description": "Workspace directory (default: current directory)." },
                    "mode": {
                        "type": "string",
                        "enum": ["auto", "ask", "save-only"],
                        "description": "Patch policy: auto applies after git apply --check; save-only writes the patch without applying (default: save-only)."
                    },
                    "continue_thread": { "type": "boolean", "description": "Reuse the saved remote conversation URL for this repo (default: false)." },
                    "timeout_secs": {
                        "type": "integer",
                        "minimum": 30,
                        "maximum": 170,
                        "description": "Bridge timeout in seconds (default: 170, max: 170 - MCP clients typically cut off around 3 minutes)."
                    },
                    "state_dir": { "type": "string", "description": "Override the patch/session state dir (default: $GAMB_STATE_DIR or <cwd>/.gamb)." },
                    "verify": {
                        "type": "array",
                        "items": { "type": "string" },
                        "description": "Post-apply verification argv, e.g. [\"cargo\", \"check\"] (default: config verify_argv)."
                    }
                },
                "required": ["prompt"]
            }
        },
        {
            "name": "zish_mem_get",
            "description": "Read bounded single-writer operator USER.md and ensemble MEMORY.md from ~/.zish/memory/.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "ensemble": { "type": "string", "description": "Optional ensemble id; if omitted, lists and reads all available ensemble MEMORY.md files." }
                }
            }
        }
    ])
}

async fn dispatch_tool(name: &str, args: &Value) -> (String, bool) {
    let result = match name {
        "gamb_run" => tool_gamb_run(args).await,
        "gamb_delegate" => tool_gamb_delegate(args).await,
        "zish_bus_tail" => tool_zish_bus_tail(args),
        "zish_ask" => tool_zish_ask(args),
        "zish_mem_get" => tool_zish_mem_get(args),
        _ => Err(format!("unknown tool: {name}")),
    };
    match result {
        Ok(text) => (text, false),
        Err(err) => (err, true),
    }
}

fn resolve_gamb_bin() -> PathBuf {
    if let Some(home) = dirs_home() {
        let local = home.join(".local/bin/gamb");
        if local.is_file() {
            return local;
        }
    }
    PathBuf::from("gamb")
}

fn dirs_home() -> Option<PathBuf> {
    std::env::var_os("HOME").map(PathBuf::from)
}

async fn tool_gamb_run(args: &Value) -> Result<String, String> {
    let prompt = args
        .get("prompt")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| "missing non-empty `prompt`".to_owned())?;
    let cwd = args
        .get("cwd")
        .and_then(Value::as_str)
        .map(PathBuf::from)
        .unwrap_or_else(|| std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")));
    let mode = args
        .get("mode")
        .and_then(Value::as_str)
        .unwrap_or("workspace-write");
    if !matches!(mode, "read-only" | "workspace-write" | "full-access") {
        return Err(format!("invalid mode: {mode}"));
    }
    let timeout_secs = args
        .get("timeout_secs")
        .and_then(Value::as_u64)
        .unwrap_or(DEFAULT_TIMEOUT_SECS)
        .clamp(5, MAX_TIMEOUT_SECS);

    let mut cmd = Command::new(resolve_gamb_bin());
    cmd.arg("-C").arg(&cwd).arg("--permission-mode").arg(mode);
    if let Some(model) = args
        .get("model")
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
    {
        cmd.arg("--model").arg(model);
    }
    cmd.arg("exec")
        .arg(prompt)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);

    let child = cmd
        .spawn()
        .map_err(|e| format!("failed to spawn gamb: {e}"))?;

    let output = match tokio::time::timeout(
        Duration::from_secs(timeout_secs),
        child.wait_with_output(),
    )
    .await
    {
        Ok(Ok(out)) => out,
        Ok(Err(e)) => return Err(format!("gamb wait failed: {e}")),
        Err(_) => {
            return Err(format!(
                "gamb_run timed out after {timeout_secs}s (scope the task smaller or submit to zish_ask)"
            ));
        }
    };

    let mut report = String::new();
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    report.push_str(&format!("exit_code: {:?}\n", output.status.code()));
    if !stdout.trim().is_empty() {
        report.push_str("\n--- stdout ---\n");
        report.push_str(stdout.trim());
        report.push('\n');
    }
    if !stderr.trim().is_empty() {
        report.push_str("\n--- stderr ---\n");
        report.push_str(stderr.trim());
        report.push('\n');
    }

    if let Some(diff) = git_diff_stat(&cwd).await {
        report.push_str("\n--- git diff --stat ---\n");
        report.push_str(&diff);
        report.push('\n');
    }

    if output.status.success() {
        Ok(report)
    } else {
        Err(report)
    }
}

/// Shell out to `gamb delegate` (the CDP web-agent patch consumer) the same
/// way `tool_gamb_run` shells out to `gamb exec`: `gamb-mcp` stays a thin
/// JSON-RPC adapter, and all patch policy stays in `cli/src/remote_patch.rs`.
/// Defaulting to save-only keeps a remote agent from mutating the tree
/// without an explicit opt-in, over the same `GAMB_STATE_DIR` resolution.
async fn tool_gamb_delegate(args: &Value) -> Result<String, String> {
    let prompt = args
        .get("prompt")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| "missing non-empty `prompt`".to_owned())?;
    let cwd = args
        .get("cwd")
        .and_then(Value::as_str)
        .map(PathBuf::from)
        .unwrap_or_else(|| std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")));
    let mode = args
        .get("mode")
        .and_then(Value::as_str)
        .map(str::trim)
        .unwrap_or("save-only");
    if !matches!(mode, "auto" | "ask" | "save-only") {
        return Err(format!("invalid mode: {mode}"));
    }
    let timeout_secs: u64 = args
        .get("timeout_secs")
        .and_then(Value::as_u64)
        .unwrap_or(DELEGATE_MAX_TIMEOUT_SECS)
        .clamp(30, DELEGATE_MAX_TIMEOUT_SECS);

    let mut cmd = Command::new(resolve_gamb_bin());
    cmd.arg("-C").arg(&cwd).arg("delegate").arg(prompt);
    // MCP servers have no TTY — pass stdin from the null device so the
    // `ask` policy degrades to save-only rather than hanging on the prompt.
    cmd.stdin(Stdio::null());
    cmd.stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);
    cmd.arg("--mode").arg(mode);
    if args
        .get("continue_thread")
        .and_then(Value::as_bool)
        .unwrap_or(false)
    {
        cmd.arg("--continue");
    }
    if let Some(state_dir) = args
        .get("state_dir")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        cmd.arg("--state-dir").arg(state_dir);
    }
    if let Some(verify) = args.get("verify").and_then(Value::as_array) {
        for item in verify {
            if let Some(arg) = item.as_str() {
                if !arg.trim().is_empty() {
                    cmd.arg("--verify").arg(arg);
                }
            }
        }
    }
    // Bound the child by the same budget MCP clients use; on timeout the
    // child (and its bridge subprocess) is killed via `kill_on_drop`.
    let mut child = cmd
        .spawn()
        .map_err(|e| format!("failed to spawn gamb: {e}"))?;
    let output =
        match tokio::time::timeout(Duration::from_secs(timeout_secs), child.wait_with_output())
            .await
        {
            Ok(Ok(out)) => out,
            Ok(Err(e)) => return Err(format!("gamb delegate wait failed: {e}")),
            Err(_) => return Err(format!("gamb_delegate timed out after {timeout_secs}s")),
        };
    let mut report = format!("exit_code: {:?}\n", output.status.code());
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    if !stdout.trim().is_empty() {
        report.push_str(&format!("\n--- stdout ---\n{}", stdout.trim()));
    }
    if !stderr.trim().is_empty() {
        report.push_str(&format!("\n--- stderr ---\n{}", stderr.trim()));
    }
    if let Some(diff) = git_diff_stat(&cwd).await {
        report.push_str(&format!("\n--- git diff --stat ---\n{diff}"));
    }
    if output.status.success() {
        Ok(report)
    } else {
        Err(report)
    }
}

async fn git_diff_stat(cwd: &Path) -> Option<String> {
    let out = Command::new("git")
        .args(["diff", "--stat"])
        .current_dir(cwd)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .output()
        .await
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&out.stdout);
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return None;
    }
    if trimmed.len() > MAX_DIFF_BYTES {
        let mut end = MAX_DIFF_BYTES;
        while !trimmed.is_char_boundary(end) {
            end -= 1;
        }
        Some(format!("{}\n...(truncated)", &trimmed[..end]))
    } else {
        Some(trimmed.to_owned())
    }
}

fn validate_segment(name: &str) -> Result<(), String> {
    if name.is_empty()
        || name.contains('/')
        || name.contains('\\')
        || name.contains("..")
        || name.starts_with('.')
    {
        return Err(format!("invalid name: {name}"));
    }
    Ok(())
}

fn tool_zish_bus_tail(args: &Value) -> Result<String, String> {
    let root = bus_tail::default_root().ok_or_else(|| "cannot resolve zish bus root".to_owned())?;
    let Some(channel) = args
        .get("channel")
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
    else {
        let channels = bus_tail::list_channels(&root)
            .map_err(|e| format!("failed to list bus channels: {e}"))?;
        return serde_json::to_string_pretty(&json!({
            "root": root,
            "channels": channels,
        }))
        .map_err(|e| e.to_string());
    };
    validate_segment(channel)?;

    if let Some(post_text) = args.get("post_text").and_then(Value::as_str) {
        let from = args
            .get("from")
            .and_then(Value::as_str)
            .filter(|s| !s.trim().is_empty())
            .unwrap_or("antigravity");
        let now_us = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_micros();
        let dir = root.join(channel);
        std::fs::create_dir_all(&dir).map_err(|e| format!("mkdir {}: {e}", dir.display()))?;
        let cursor = format!("{now_us:016}-0000");
        let tmp = dir.join(format!(".{cursor}.tmp"));
        let dst = dir.join(&cursor);
        let payload = json!({
            "ts": (now_us / 1000) as i64,
            "from": from,
            "hop": 0,
            "refs": [],
            "text": post_text,
        });
        std::fs::write(&tmp, payload.to_string()).map_err(|e| format!("write bus tmp: {e}"))?;
        std::fs::rename(&tmp, &dst).map_err(|e| format!("rename bus msg: {e}"))?;
        return serde_json::to_string_pretty(&json!({
            "posted": true,
            "channel": channel,
            "cursor": cursor,
        }))
        .map_err(|e| e.to_string());
    }

    let limit = args
        .get("limit")
        .and_then(Value::as_u64)
        .unwrap_or(20)
        .clamp(1, 200) as usize;
    let all = bus_tail::read_channel(&root, channel, None, usize::MAX)
        .map_err(|e| format!("failed to read channel {channel}: {e}"))?;
    let start = all.len().saturating_sub(limit);
    let tail = &all[start..];
    serde_json::to_string_pretty(&json!({
        "channel": channel,
        "total": all.len(),
        "messages": tail,
    }))
    .map_err(|e| e.to_string())
}

fn tool_zish_ask(args: &Value) -> Result<String, String> {
    let dir = ask_queue::default_dir().ok_or_else(|| "cannot resolve ~/.zish/asks".to_owned())?;
    let action = args
        .get("action")
        .and_then(Value::as_str)
        .ok_or_else(|| "missing `action`".to_owned())?;

    match action {
        "list" => {
            let pending =
                ask_queue::list_pending(&dir).map_err(|e| format!("failed to list asks: {e}"))?;
            serde_json::to_string_pretty(&json!({
                "dir": dir,
                "pending": pending,
            }))
            .map_err(|e| e.to_string())
        }
        "post" => {
            let question = args
                .get("question")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| "missing non-empty `question`".to_owned())?;
            let id = match args
                .get("id")
                .and_then(Value::as_str)
                .filter(|s| !s.trim().is_empty())
            {
                Some(s) => {
                    validate_segment(s)?;
                    s.to_owned()
                }
                None => {
                    let ns = SystemTime::now()
                        .duration_since(UNIX_EPOCH)
                        .unwrap_or_default()
                        .as_nanos();
                    format!("{}-{}", std::process::id(), ns)
                }
            };
            let options = args
                .get("options")
                .and_then(Value::as_array)
                .cloned()
                .unwrap_or_default();
            let multi = args.get("multi").and_then(Value::as_bool).unwrap_or(false);
            std::fs::create_dir_all(&dir).map_err(|e| format!("mkdir asks: {e}"))?;
            let payload = json!({
                "id": id,
                "q": question,
                "options": options,
                "multi": multi,
            });
            let path = dir.join(format!("{id}.json"));
            std::fs::write(&path, payload.to_string())
                .map_err(|e| format!("write {}: {e}", path.display()))?;
            serde_json::to_string_pretty(&json!({
                "posted": true,
                "id": id,
                "path": path,
            }))
            .map_err(|e| e.to_string())
        }
        "answer" => {
            let id = args
                .get("id")
                .and_then(Value::as_str)
                .ok_or_else(|| "missing `id`".to_owned())?;
            validate_segment(id)?;
            let answer = args
                .get("answer")
                .and_then(Value::as_str)
                .ok_or_else(|| "missing `answer`".to_owned())?;
            std::fs::create_dir_all(&dir).map_err(|e| format!("mkdir asks: {e}"))?;
            let path = dir.join(format!("{id}.answer"));
            std::fs::write(&path, answer).map_err(|e| format!("write {}: {e}", path.display()))?;
            serde_json::to_string_pretty(&json!({
                "answered": true,
                "id": id,
                "path": path,
            }))
            .map_err(|e| e.to_string())
        }
        _ => Err(format!(
            "invalid action: {action} (expected list|post|answer)"
        )),
    }
}

fn read_opt(path: &Path) -> String {
    match std::fs::read_to_string(path) {
        Ok(s) => s,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => "(not present)".to_owned(),
        Err(e) => format!("(error reading {}: {e})", path.display()),
    }
}

fn tool_zish_mem_get(args: &Value) -> Result<String, String> {
    let home = dirs_home().ok_or_else(|| "HOME unset".to_owned())?;
    let mem_root = home.join(".zish/memory");
    let user_md_path = mem_root.join("USER.md");
    let user_md = read_opt(&user_md_path);

    if let Some(ens) = args
        .get("ensemble")
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
    {
        validate_segment(ens)?;
        let mem_path = mem_root.join("ensembles").join(ens).join("MEMORY.md");
        return serde_json::to_string_pretty(&json!({
            "user_md_path": user_md_path,
            "USER.md": user_md,
            "ensemble": ens,
            "memory_md_path": mem_path,
            "MEMORY.md": read_opt(&mem_path),
        }))
        .map_err(|e| e.to_string());
    }

    let ens_dir = mem_root.join("ensembles");
    let mut ensembles = serde_json::Map::new();
    if let Ok(entries) = std::fs::read_dir(&ens_dir) {
        for entry in entries.flatten() {
            if !entry.file_type().map(|t| t.is_dir()).unwrap_or(false) {
                continue;
            }
            if let Ok(name) = entry.file_name().into_string() {
                let path = entry.path().join("MEMORY.md");
                ensembles.insert(name, Value::String(read_opt(&path)));
            }
        }
    }

    serde_json::to_string_pretty(&json!({
        "user_md_path": user_md_path,
        "USER.md": user_md,
        "ensembles": ensembles,
    }))
    .map_err(|e| e.to_string())
}
