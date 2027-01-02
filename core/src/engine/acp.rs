//! Native Agent Client Protocol (ACP) stdio engine.
//!
//! Spawns an unmodified ACP server subprocess (e.g. `agy acp`) and drives it
//! over newline-delimited JSON-RPC 2.0 on stdin/stdout, mapping ACP session
//! updates onto `gamb`'s [`EventMsg`] stream.

use std::collections::BTreeMap;
use std::process::Stdio;
use std::sync::Arc;

use anyhow::{anyhow, Context, Result};
use serde_json::{json, Value};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader, Lines};
use tokio::process::{Child, ChildStdin, ChildStdout, Command};
use tokio::sync::mpsc::UnboundedReceiver;
use tokio_util::sync::CancellationToken;

use crate::client::message::Message;
use crate::error::Coded;
use crate::protocol::{EventMsg, Op, Submission, UserInputPayload};
use crate::session::Session;

struct AcpClient {
    child: Child,
    stdin: ChildStdin,
    stdout: Lines<BufReader<ChildStdout>>,
    session_id: String,
    next_id: u64,
}

/// Build the `mcpServers` payload for `session/new`.
///
/// The ACP child session (e.g. `agy acp`) only inherits tools the client
/// advertises, so gamb advertises its own `gamb-mcp` server — the same
/// stdio JSON-RPC adapter behind the `gamb_run` and `gamb_delegate` tools.
/// Discovery mirrors `gamb-mcp`'s own `resolve_gamb_bin`: prefer
/// `~/.local/bin/gamb-mcp` when present, else fall back to PATH lookup.
fn session_mcp_servers() -> Value {
    let command = std::env::var_os("HOME")
        .map(std::path::PathBuf::from)
        .and_then(|home| {
            let local = home.join(".local/bin/gamb-mcp");
            local.is_file().then_some(local)
        })
        .map_or_else(
            || "gamb-mcp".to_owned(),
            |p| p.to_string_lossy().into_owned(),
        );
    json!([{
        "name": "gamb-mcp",
        "command": command,
        "args": [],
    }])
}

impl AcpClient {
    async fn start(command: &str, args: &[String], cwd: &std::path::Path) -> Result<Self> {
        let mut child = Command::new(command)
            .args(args)
            .current_dir(cwd)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .kill_on_drop(true)
            .spawn()
            .with_context(|| format!("failed to spawn ACP server `{command}`"))?;

        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| anyhow!("ACP subprocess stdin unavailable"))?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| anyhow!("ACP subprocess stdout unavailable"))?;

        let mut client = Self {
            child,
            stdin,
            stdout: BufReader::new(stdout).lines(),
            session_id: String::new(),
            next_id: 1,
        };

        let init_id = client
            .send_request(
                "initialize",
                json!({
                    "protocolVersion": 1,
                    "clientCapabilities": {},
                    "clientInfo": {
                        "name": "gamb",
                        "version": env!("CARGO_PKG_VERSION"),
                    }
                }),
            )
            .await?;
        let _ = client.wait_response(init_id).await?;

        let new_id = client
            .send_request(
                "session/new",
                json!({
                    "cwd": cwd.to_string_lossy(),
                    "mcpServers": session_mcp_servers(),
                }),
            )
            .await?;
        let new_resp = client.wait_response(new_id).await?;
        let sid = new_resp
            .get("sessionId")
            .or_else(|| new_resp.get("session_id"))
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| anyhow!("ACP session/new returned no sessionId: {new_resp}"))?;
        client.session_id = sid.to_owned();
        Ok(client)
    }

    async fn send_json(&mut self, value: &Value) -> Result<()> {
        let mut line = serde_json::to_string(value)?;
        line.push('\n');
        self.stdin.write_all(line.as_bytes()).await?;
        self.stdin.flush().await?;
        Ok(())
    }

    async fn send_request(&mut self, method: &str, params: Value) -> Result<u64> {
        let id = self.next_id;
        self.next_id += 1;
        let msg = json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": method,
            "params": params,
        });
        self.send_json(&msg).await?;
        Ok(id)
    }

    async fn send_notification(&mut self, method: &str, params: Value) -> Result<()> {
        let msg = json!({
            "jsonrpc": "2.0",
            "method": method,
            "params": params,
        });
        self.send_json(&msg).await
    }

    async fn wait_response(&mut self, target_id: u64) -> Result<Value> {
        while let Some(line) = self.stdout.next_line().await? {
            if line.trim().is_empty() {
                continue;
            }
            let Ok(val) = serde_json::from_str::<Value>(&line) else {
                continue;
            };
            if val.get("id").and_then(Value::as_u64) == Some(target_id)
                && val.get("method").is_none()
            {
                if let Some(err) = val.get("error") {
                    return Err(anyhow!("ACP error: {err}"));
                }
                return Ok(val.get("result").cloned().unwrap_or(Value::Null));
            }
        }
        Err(anyhow!(
            "ACP server exited before replying to id={target_id}"
        ))
    }

    async fn handle_server_request(&mut self, req: &Value, read_only: bool) -> Result<()> {
        let Some(req_id) = req.get("id").cloned() else {
            return Ok(());
        };
        let method = req.get("method").and_then(Value::as_str).unwrap_or("");
        if method == "session/request_permission" {
            let options = req
                .pointer("/params/options")
                .and_then(Value::as_array)
                .cloned()
                .unwrap_or_default();
            let pick = pick_permission_option(&options, read_only);
            let resp = if let Some(option_id) = pick {
                json!({
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "outcome": {
                            "outcome": "selected",
                            "optionId": option_id,
                        }
                    }
                })
            } else {
                json!({
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "outcome": { "outcome": "cancelled" }
                    }
                })
            };
            self.send_json(&resp).await?;
        } else {
            let resp = json!({
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {
                    "code": -32601,
                    "message": format!("Method not found: {method}"),
                }
            });
            self.send_json(&resp).await?;
        }
        Ok(())
    }

    async fn shutdown(mut self) {
        drop(self.stdin);
        let _ = tokio::time::timeout(std::time::Duration::from_secs(2), self.child.wait()).await;
        let _ = self.child.kill().await;
    }
}

fn pick_permission_option(options: &[Value], read_only: bool) -> Option<String> {
    let find_kind = |wanted: &[&str]| {
        options.iter().find_map(|opt| {
            let kind = opt.get("kind").and_then(Value::as_str)?;
            if wanted.contains(&kind) {
                opt.get("optionId")
                    .or_else(|| opt.get("option_id"))
                    .or_else(|| opt.get("id"))
                    .and_then(Value::as_str)
                    .map(ToOwned::to_owned)
            } else {
                None
            }
        })
    };
    if read_only {
        if let Some(id) = find_kind(&["reject_once", "reject_always"]) {
            return Some(id);
        }
    }
    find_kind(&["allow_once", "allow_always"]).or_else(|| {
        options.first().and_then(|opt| {
            opt.get("optionId")
                .or_else(|| opt.get("option_id"))
                .or_else(|| opt.get("id"))
                .and_then(Value::as_str)
                .map(ToOwned::to_owned)
        })
    })
}

fn extract_text(content: Option<&Value>) -> String {
    let Some(content) = content else {
        return String::new();
    };
    if let Some(s) = content.as_str() {
        return s.to_owned();
    }
    if let Some(s) = content.get("text").and_then(Value::as_str) {
        return s.to_owned();
    }
    if let Some(arr) = content.as_array() {
        let mut out = String::new();
        for item in arr {
            if let Some(t) = item.get("text").and_then(Value::as_str) {
                out.push_str(t);
            } else if let Some(inner) = item.get("content") {
                out.push_str(&extract_text(Some(inner)));
            }
        }
        return out;
    }
    String::new()
}

fn handle_session_update(
    session: &Session,
    sub_id: &str,
    params: &Value,
    full_text: &mut String,
    started_tools: &mut BTreeMap<String, bool>,
) {
    let update = params.get("update").unwrap_or(params);
    let kind = update
        .get("sessionUpdate")
        .or_else(|| update.get("session_update"))
        .and_then(Value::as_str)
        .unwrap_or("");

    match kind {
        "agent_message_chunk" => {
            let delta = extract_text(update.get("content"));
            if !delta.is_empty() {
                full_text.push_str(&delta);
                session.emit(sub_id, EventMsg::AgentMessageDelta { delta });
            }
        }
        "agent_thought_chunk" => {
            let delta = extract_text(update.get("content"));
            if !delta.is_empty() {
                session.emit(
                    sub_id,
                    EventMsg::ReasoningSummaryDelta {
                        item_id: "acp".to_owned(),
                        summary_index: 0,
                        delta,
                    },
                );
            }
        }
        "tool_call" => {
            let call_id = update
                .get("toolCallId")
                .or_else(|| update.get("tool_call_id"))
                .or_else(|| update.get("id"))
                .and_then(Value::as_str)
                .unwrap_or("acp-tool")
                .to_owned();
            let tool = update
                .get("title")
                .or_else(|| update.get("name"))
                .or_else(|| update.get("kind"))
                .and_then(Value::as_str)
                .unwrap_or("tool")
                .to_owned();
            let args = update
                .get("rawInput")
                .or_else(|| update.get("raw_input"))
                .map(|v| {
                    if let Some(s) = v.as_str() {
                        s.to_owned()
                    } else {
                        v.to_string()
                    }
                })
                .unwrap_or_default();
            started_tools.insert(call_id.clone(), true);
            session.emit(
                sub_id,
                EventMsg::ToolCallBegin {
                    call_id,
                    tool,
                    args,
                },
            );
        }
        "tool_call_update" => {
            let call_id = update
                .get("toolCallId")
                .or_else(|| update.get("tool_call_id"))
                .or_else(|| update.get("id"))
                .and_then(Value::as_str)
                .unwrap_or("acp-tool")
                .to_owned();
            let status = update.get("status").and_then(Value::as_str).unwrap_or("");
            if status == "completed" || status == "failed" {
                let output = update
                    .get("rawOutput")
                    .or_else(|| update.get("raw_output"))
                    .map(|v| {
                        if let Some(s) = v.as_str() {
                            s.to_owned()
                        } else {
                            v.to_string()
                        }
                    })
                    .filter(|s| !s.is_empty())
                    .unwrap_or_else(|| extract_text(update.get("content")));
                let exit_code = if status == "failed" { 1 } else { 0 };
                started_tools.remove(&call_id);
                session.emit(
                    sub_id,
                    EventMsg::ToolCallEnd {
                        call_id,
                        output,
                        exit_code: Some(exit_code),
                        images: Vec::new(),
                    },
                );
            }
        }
        _ => {}
    }
}

async fn run_prompt_turn(
    client: &mut AcpClient,
    session: &Session,
    sub_id: &str,
    input: &UserInputPayload,
    mut rx_sub: Option<&mut UnboundedReceiver<Submission>>,
    cancel: &CancellationToken,
) -> Result<bool> {
    session.begin_turn(sub_id, input.text()).await;
    session.record(Message::user_from_input(input));

    let prompt_id = client
        .send_request(
            "session/prompt",
            json!({
                "sessionId": client.session_id,
                "prompt": [
                    { "type": "text", "text": input.text() }
                ]
            }),
        )
        .await?;

    let read_only = !session.agent_state().policy().check_write(session.cwd());
    let mut full_text = String::new();
    let mut started_tools: BTreeMap<String, bool> = BTreeMap::new();
    let mut end_requested = false;
    let mut aborted = false;

    loop {
        tokio::select! {
            _ = cancel.cancelled(), if !aborted => {
                aborted = true;
                let _ = client.send_notification("session/cancel", json!({ "sessionId": client.session_id })).await;
            }
            sub = async {
                match rx_sub.as_mut() {
                    Some(rx) => rx.recv().await,
                    None => std::future::pending().await,
                }
            } => {
                if let Some(sub) = sub {
                    let Some(sub) = session.intake(sub) else { continue; };
                    match sub.op {
                        Op::Interrupt => {
                            aborted = true;
                            let _ = client.send_notification("session/cancel", json!({ "sessionId": client.session_id })).await;
                        }
                        Op::End => {
                            end_requested = true;
                            aborted = true;
                            let _ = client.send_notification("session/cancel", json!({ "sessionId": client.session_id })).await;
                            break;
                        }
                        _ => {}
                    }
                }
            }
            line_res = client.stdout.next_line() => {
                let Some(line) = line_res? else {
                    return Err(anyhow!("ACP server closed stdout unexpectedly"));
                };
                if line.trim().is_empty() {
                    continue;
                }
                let Ok(val) = serde_json::from_str::<Value>(&line) else {
                    continue;
                };
                if let Some(method) = val.get("method").and_then(Value::as_str) {
                    if val.get("id").is_some() {
                        client.handle_server_request(&val, read_only).await?;
                    } else if method == "session/update" {
                        if let Some(params) = val.get("params") {
                            handle_session_update(session, sub_id, params, &mut full_text, &mut started_tools);
                        }
                    }
                    continue;
                }
                if val.get("id").and_then(Value::as_u64) == Some(prompt_id) {
                    if let Some(err) = val.get("error") {
                        session.emit_turn_failed(
                            sub_id,
                            &Coded::new(anyhow!("ACP prompt failed: {err}"), "engine.acp.prompt"),
                        );
                        return Ok(end_requested);
                    }
                    break;
                }
            }
        }
    }

    if aborted {
        session.finish_turn_aborted(sub_id).await;
    } else {
        if !full_text.is_empty() {
            session.record(Message::assistant(&full_text));
            session.emit(
                sub_id,
                EventMsg::AgentMessage {
                    text: full_text,
                    response_id: None,
                },
            );
        }
        session.finish_turn_completed(sub_id).await;
    }
    Ok(end_requested)
}

pub async fn run_loop(
    session: Arc<Session>,
    rx_sub: &mut UnboundedReceiver<Submission>,
    command: String,
    args: Vec<String>,
) {
    let mut client: Option<AcpClient> = None;

    while let Some(submission) = rx_sub.recv().await {
        let Some(submission) = session.intake(submission) else {
            continue;
        };
        match submission.op {
            Op::End => break,
            Op::UserInput(input) => {
                if client.is_none() {
                    match AcpClient::start(&command, &args, session.cwd()).await {
                        Ok(started) => client = Some(started),
                        Err(error) => {
                            session.emit_turn_failed(
                                &submission.id,
                                &Coded::new(error, "engine.acp.start"),
                            );
                            continue;
                        }
                    }
                }
                let cancel = CancellationToken::new();
                let c = client.as_mut().expect("started just above");
                match run_prompt_turn(
                    c,
                    &session,
                    &submission.id,
                    &input,
                    Some(&mut *rx_sub),
                    &cancel,
                )
                .await
                {
                    Ok(true) => break,
                    Ok(false) => {}
                    Err(error) => {
                        session.emit_turn_failed(
                            &submission.id,
                            &Coded::new(error, "engine.acp.prompt"),
                        );
                        client = None;
                    }
                }
            }
            _ => {}
        }
    }

    if let Some(c) = client {
        c.shutdown().await;
    }
}

pub async fn run_single_turn(
    session: Arc<Session>,
    id: String,
    text: String,
    command: String,
    args: Vec<String>,
    cancel: &CancellationToken,
) -> Result<()> {
    let mut client = AcpClient::start(&command, &args, session.cwd()).await?;
    let res = run_prompt_turn(
        &mut client,
        &session,
        &id,
        &UserInputPayload::new(&text),
        None,
        cancel,
    )
    .await;
    client.shutdown().await;
    res.map(|_| ())
}
