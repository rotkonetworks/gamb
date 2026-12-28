//! `@std/sub-agent` — run, spawn, and wait on sub-agents.
//!
//! Three tools over one capability: `run_sub_agent` (synchronous: run a child
//! turn and return its final message), `spawn_sub_agent` (asynchronous: start
//! a child in the background, its result arrives by mailbox), and
//! `wait_sub_tasks` (poll the mailbox until requested sub-tasks settle). The
//! tools are thin adapters; running and spawning children is engine behavior
//! (`agent::run_sub_agent`, `AgentState::spawn_sub_agent`).

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use std::time::Duration;

use anyhow::Context;

use super::BuiltinModule;
use crate::agent;
use crate::agent::{EventSender, MailType};
use crate::client::message::Message;
use crate::client::protocol::ToolSpec;
use crate::constants::agent::{DEFAULT_SUB_TASK_POLL_INTERVAL, DEFAULT_SUB_TASK_WAIT_TIMEOUT};
use crate::tools::registry::ModuleSpec;
use crate::tools::tooldefs::{ToolArgs, ToolImpl, ToolOutput};
use crate::tools::ToolCapability;

pub(super) struct SubAgentModule;

impl BuiltinModule for SubAgentModule {
    fn spec(&self) -> ModuleSpec {
        ModuleSpec::new(
            "@std/sub-agent",
            "Sub-agents",
            "Run, spawn, and wait on sub-agents with their own system prompts.",
            true,
        )
    }

    fn tools(&self) -> Vec<(ToolSpec, Arc<ToolImpl>, Vec<ToolCapability>)> {
        vec![
            // Orchestration tools: they spawn/await sub-agents, whose own tool calls
            // are gated in the sub-session. The parent call exercises no gated
            // capability itself.
            (
                spawn_sub_agent_spec(),
                ToolImpl::from_async_fn(spawn_sub_agent),
                Vec::new(),
            ),
            (
                wait_sub_tasks_spec(),
                ToolImpl::from_async_fn(wait_sub_tasks),
                Vec::new(),
            ),
            (
                run_sub_agent_spec(),
                ToolImpl::from_async_fn(run_sub_agent),
                Vec::new(),
            ),
        ]
    }
}

/// Structured output contract enforced on sub-agent replies to keep parent
/// context bounded and parseable (inspired by Nanocode's Code Mode contracts).
#[derive(Debug, Clone, Default, serde::Deserialize, serde::Serialize, PartialEq, Eq)]
pub(crate) struct OutputContract {
    #[serde(default)]
    pub required_keys: Vec<String>,
    #[serde(default)]
    pub max_bytes: Option<usize>,
    #[serde(default)]
    pub require_json: bool,
}

fn extract_json_slice(raw: &str) -> &str {
    let trimmed = raw.trim();
    if let Some(after) = trimmed.strip_prefix("```json") {
        if let Some(end) = after.find("```") {
            return after[..end].trim();
        }
    }
    if let Some(after) = trimmed.strip_prefix("```") {
        if let Some(end) = after.find("```") {
            return after[..end].trim();
        }
    }
    trimmed
}

fn contract_prompt_suffix(contract: &OutputContract) -> String {
    let max_b = contract.max_bytes.unwrap_or(4096);
    if contract.required_keys.is_empty() {
        format!(
            "\n\nOUTPUT CONTRACT: Reply with a single compact JSON object (max {max_b} bytes). No prose outside JSON."
        )
    } else {
        format!(
            "\n\nOUTPUT CONTRACT: Reply with a single compact JSON object (max {max_b} bytes) containing non-null keys: {}. No prose outside JSON.",
            contract.required_keys.join(", ")
        )
    }
}

pub(crate) fn validate_output_contract(
    raw: &str,
    contract: &OutputContract,
) -> Result<String, String> {
    let max_bytes = contract.max_bytes.unwrap_or(4096);
    if !contract.require_json && contract.required_keys.is_empty() {
        if raw.len() > max_bytes {
            return Err(format!(
                "output_contract violation: reply length {} exceeds max_bytes {max_bytes}",
                raw.len()
            ));
        }
        return Ok(raw.to_owned());
    }
    let slice = extract_json_slice(raw);
    let value: serde_json::Value = serde_json::from_str(slice)
        .map_err(|e| format!("output_contract violation: invalid JSON ({e})"))?;
    let obj = value
        .as_object()
        .ok_or_else(|| "output_contract violation: top-level JSON must be an object".to_owned())?;
    for key in &contract.required_keys {
        match obj.get(key) {
            Some(v) if !v.is_null() => {}
            _ => {
                return Err(format!(
                    "output_contract violation: missing or null required key `{key}`"
                ));
            }
        }
    }
    let compact = serde_json::to_string(&value)
        .map_err(|e| format!("output_contract violation: serialize failed ({e})"))?;
    if compact.len() > max_bytes {
        return Err(format!(
            "output_contract violation: compact JSON length {} exceeds max_bytes {max_bytes}",
            compact.len()
        ));
    }
    Ok(compact)
}

fn output_contract_schema() -> serde_json::Value {
    serde_json::json!({
        "type": "object",
        "description": "Optional typed JSON output contract to keep parent context bounded.",
        "properties": {
            "required_keys": {
                "type": "array",
                "items": { "type": "string" },
                "description": "Top-level JSON object keys that must be present and non-null."
            },
            "max_bytes": {
                "type": "integer",
                "minimum": 1,
                "description": "Maximum allowed compact output size in bytes (default 4096)."
            },
            "require_json": {
                "type": "boolean",
                "description": "Require the reply to be a valid JSON object."
            }
        }
    })
}

const INHERIT_CONTEXT_MAX_TOKENS: u64 = 16_000;
const NESTED_SUBAGENT_ERROR: &str =
    "nested sub-agents are disabled to preserve GPU KV cache and prevent recursion";

fn format_isolated_user_instruction(
    explicit_sp: Option<&str>,
    instruction: &str,
    output_contract: Option<&OutputContract>,
) -> String {
    let mut out = String::new();
    if let Some(sp) = explicit_sp {
        out.push_str("[Sub-agent Role]\n");
        out.push_str(sp);
        out.push_str("\n\n");
    }
    out.push_str(
        "[Isolated Sub-agent Task — your intermediate tool calls and outputs are discarded on return; reply ONLY with the concise distilled result]\n",
    );
    out.push_str(instruction);
    match output_contract {
        Some(c) => out.push_str(&contract_prompt_suffix(c)),
        None => out.push_str(
            "\n\nKeep your final reply concise (<= 2048 bytes) with exact file paths, line numbers, symbols, and findings.",
        ),
    }
    out
}

/// Build the specification for asynchronously spawning a sub-agent.
fn spawn_sub_agent_spec() -> ToolSpec {
    serde_json::from_value(serde_json::json!({
        "type": "function",
        "name": "spawn_sub_agent",
        "description": "Spawn a sub-agent in the background. Its final response is delivered asynchronously to the parent agent; continue other work or call continue while waiting. Omit `system_prompt` to preserve the parent's system+tools KV-cache prefix and pass role guidance inside `instruction`. Do not spawn sub-agents unless the user or applicable AGENTS.md/skill instructions explicitly ask for sub-agents, delegation, or parallel agent work.",
        "parameters": {
            "type": "object",
            "properties": {
                "name": {
                    "type": "string",
                    "description": "Unique sub-agent name consisting of ASCII letters, digits, or underscores."
                },
                "system_prompt": {
                    "type": "string",
                    "description": "Optional custom system prompt. Omit to preserve the parent's exact KV-cache prefix (recommended on local GPUs). If you are about to monitor the progress with using `wait_sub_tasks` tool, instruct the agent to report progress before each tool-call."
                },
                "instruction": {
                    "type": "string",
                    "description": "First message sent to the sub-agent."
                },
                "timeout_seconds": {
                    "type": "integer",
                    "minimum": 1,
                    "description": "Optional maximum runtime in seconds."
                },
                "output_contract": output_contract_schema()
            },
            "required": ["name", "instruction"]
        }
    }))
    .expect("Builtin JSON must be parsable.")
}

/// Spawn a sub-agent and return without waiting for its response.
async fn spawn_sub_agent(tool_args: ToolArgs) -> anyhow::Result<ToolOutput> {
    #[derive(serde::Deserialize)]
    struct Args {
        name: String,
        #[serde(default)]
        system_prompt: Option<String>,
        instruction: String,
        timeout_seconds: Option<u64>,
        #[serde(default)]
        output_contract: Option<OutputContract>,
    }

    let ToolArgs {
        args: args_value,
        cancel,
        agent_state,
        ..
    } = tool_args;
    if agent_state.parent_agent().is_some() {
        anyhow::bail!("{NESTED_SUBAGENT_ERROR}");
    }
    let args: Args = serde_json::from_value(args_value)?;
    let explicit_sp = args
        .system_prompt
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());

    let (sub_agent_state, child_instruction) = if let Some(sp) = explicit_sp {
        let system_prompt = match &args.output_contract {
            Some(c) => format!("{sp}{}", contract_prompt_suffix(c)),
            None => sp.to_owned(),
        };
        let state = Arc::new(
            agent_state
                .fork_for_subagent(&args.name)?
                .with_system_prompts([Message::system(&system_prompt)])
                .with_event_sender(EventSender::AgentMailbox(Arc::downgrade(&agent_state))),
        );
        (state, args.instruction)
    } else {
        let state = Arc::new(
            agent_state
                .fork_for_subagent_preserving_prefix(&args.name)?
                .with_event_sender(EventSender::AgentMailbox(Arc::downgrade(&agent_state))),
        );
        let msg = format_isolated_user_instruction(
            None,
            &args.instruction,
            args.output_contract.as_ref(),
        );
        (state, msg)
    };
    let sub_agent_id = sub_agent_state.agent_id().to_owned();
    let deadline = args.timeout_seconds.map(Duration::from_secs);

    // Dropping a Tokio join handle detaches the task. AgentState retains its
    // abort handle and child state through the subtask registry.
    drop(agent_state.spawn_sub_agent(&sub_agent_state, &child_instruction, deadline, &cancel)?);

    Ok(ToolOutput::text(format!(
        "spawned sub-agent {} ({sub_agent_id}); its response will arrive asynchronously",
        args.name
    )))
}

/// Build the specification for waiting on asynchronous sub-tasks.
fn wait_sub_tasks_spec() -> ToolSpec {
    serde_json::from_value(serde_json::json!({
        "type": "function",
        "name": "wait_sub_tasks",
        "description": "Wait until every requested asynchronous sub-task completes or aborts. On timeout, return completed, aborted, pending, or gone_or_unregistered for each task. It can be used when you are asked to monitor the progress of sub-agents by setting a smaller `timeout_ms` value (e.g. 10000 for 10 seconds), by doing so you can get back to the user for each 10 seconds.",
        "parameters": {
            "type": "object",
            "properties": {
                "subtask_ids": {
                    "type": "array",
                    "items": { "type": "string" },
                    "minItems": 1,
                    "description": "IDs of asynchronous sub-tasks to wait for."
                },
                "poll_interval_ms": {
                    "type": "integer",
                    "minimum": 1,
                    "default": u64::try_from(DEFAULT_SUB_TASK_POLL_INTERVAL.as_millis()).unwrap(),
                    "description": "Mailbox polling interval in milliseconds."
                },
                "timeout_ms": {
                    "type": "integer",
                    "minimum": 1,
                    "default": u64::try_from(DEFAULT_SUB_TASK_WAIT_TIMEOUT.as_millis()).unwrap(),
                    "description": "Maximum time to wait in milliseconds."
                }
            },
            "required": ["subtask_ids"]
        }
    }))
    .expect("Builtin JSON must be parsable.")
}

/// Poll the mailbox until all requested sub-tasks reach a terminal state.
async fn wait_sub_tasks(tool_args: ToolArgs) -> anyhow::Result<ToolOutput> {
    #[derive(Debug, serde::Deserialize)]
    struct Args {
        subtask_ids: Vec<String>,
        poll_interval_ms: Option<u64>,
        timeout_ms: Option<u64>,
    }

    let ToolArgs {
        args: args_value,
        cancel,
        agent_state,
        ..
    } = tool_args;
    let args: Args = serde_json::from_value(args_value)?;
    log::warn!("wait_sub_tasks Args = {args:?}");
    anyhow::ensure!(
        !args.subtask_ids.is_empty(),
        "subtask_ids must not be empty"
    );
    anyhow::ensure!(
        args.subtask_ids.iter().all(|id| !id.is_empty()),
        "subtask_ids must not contain an empty ID"
    );
    let poll_interval = args
        .poll_interval_ms
        .map_or(DEFAULT_SUB_TASK_POLL_INTERVAL, |millis| {
            Duration::from_millis(millis)
        });
    anyhow::ensure!(
        !poll_interval.is_zero(),
        "poll_interval_ms must be positive"
    );
    let timeout = args
        .timeout_ms
        .map_or(DEFAULT_SUB_TASK_WAIT_TIMEOUT, Duration::from_millis);
    anyhow::ensure!(!timeout.is_zero(), "timeout_ms must be positive");

    let requested = args.subtask_ids.into_iter().collect::<BTreeSet<_>>();
    let mut terminal = BTreeMap::new();
    let wait_timeout = tokio::time::sleep(timeout);
    tokio::pin!(wait_timeout);
    loop {
        for (mail_type, _) in agent_state.peek_mail() {
            let (subtask_id, status) = match mail_type {
                MailType::SubTaskCompleted { subtask_id } => (subtask_id, "completed"),
                MailType::SubTaskAborted { subtask_id } => (subtask_id, "aborted"),
                MailType::Steering { .. } | MailType::SubAgent { .. } => continue,
            };
            if requested.contains(&subtask_id) {
                terminal.insert(subtask_id, status);
            }
        }

        for subtask_id in &requested {
            if !terminal.contains_key(subtask_id) && !agent_state.is_sub_task_running(subtask_id) {
                terminal.insert(subtask_id.clone(), "gone_or_unregistered");
            }
        }

        if requested.iter().all(|id| terminal.contains_key(id)) {
            return Ok(ToolOutput::text(serde_json::to_string(&terminal)?));
        }

        tokio::select! {
            () = cancel.cancelled() => anyhow::bail!("waiting for sub-tasks cancelled"),
            () = &mut wait_timeout => {
                for subtask_id in &requested {
                    terminal.entry(subtask_id.clone()).or_insert("pending");
                }
                return Ok(ToolOutput::text(serde_json::to_string(&terminal)?));
            },
            () = tokio::time::sleep(poll_interval) => {}
        }
    }
}

fn run_sub_agent_spec() -> ToolSpec {
    serde_json::from_value(serde_json::json!({
        "type": "function",
        "name": "run_sub_agent",
        "description": "Run an isolated context-preserving sub-agent synchronously and return only its concise final message; all intermediate tool calls and noisy outputs are discarded on return so the parent context never bloats. Omit `system_prompt` (recommended) to run in `/btw` KV-cache prefix-fork mode, which keeps the parent's exact tools+system prefix and inherits completed parent turns (auto-falling back to a fresh empty scratchpad sharing the static tools+system prefix if history exceeds 16k tokens). Pass `inherit_context: false` for a fresh empty scratchpad on large self-contained subtasks.",
        "parameters": {
            "type": "object",
            "properties": {
                "name": {
                    "type": "string",
                    "description": "sub-agent name consisting of alpha-numeric characters or an underscore."
                },
                "system_prompt": {
                    "type": "string",
                    "description": "Optional role instructions. Omit for `/btw` KV-cache prefix-fork mode (recommended on local GPUs); if provided alongside `inherit_context: true`, it is injected as a user role block instead of replacing the cached system prompt."
                },
                "inherit_context": {
                    "type": "boolean",
                    "description": "When true (default when `system_prompt` is omitted), inherit the completed parent conversation prefix up to 16k tokens so KV cache stays hot. Set false for a fresh empty scratchpad sharing only the static tools+system prefix."
                },
                "instruction": {
                    "type": "string",
                    "description": "The focused task to execute in the isolated sub-agent."
                },
                "output_contract": output_contract_schema()
            },
            "required": ["name", "instruction"]
        }
    })).expect("Builtin JSON must be parsable.")
}

async fn run_sub_agent(tool_args: ToolArgs) -> anyhow::Result<ToolOutput> {
    #[derive(serde::Deserialize)]
    struct Args {
        name: String,
        #[serde(default)]
        system_prompt: Option<String>,
        #[serde(default)]
        inherit_context: Option<bool>,
        instruction: String,
        #[serde(default)]
        output_contract: Option<OutputContract>,
    }

    let ToolArgs {
        args: args_value,
        cancel,
        agent_state,
        parent_messages,
        ..
    } = tool_args;
    if agent_state.parent_agent().is_some() {
        anyhow::bail!("{NESTED_SUBAGENT_ERROR}");
    }
    let args: Args = serde_json::from_value(args_value)?;
    let explicit_sp = args
        .system_prompt
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let preserve_prefix = explicit_sp.is_none() || args.inherit_context == Some(true);

    // Keep the sub-agent's internal stream private. Its final message is returned
    // through ToolOutput and the parent emits that as its ToolCallEnd.
    let (sub_event_tx, _) = tokio::sync::mpsc::unbounded_channel();
    let session = if preserve_prefix {
        let sub_agent_state = Arc::new(
            agent_state
                .fork_for_subagent_preserving_prefix(&args.name)?
                .with_event_sender(sub_event_tx),
        );
        let prefix = if args.inherit_context.unwrap_or(true) {
            parent_messages.and_then(|msgs| {
                let toks = crate::session::approx_history_tokens(&msgs);
                (toks <= INHERIT_CONTEXT_MAX_TOKENS).then(|| msgs.to_vec())
            })
        } else {
            None
        };
        let user_instruction = format_isolated_user_instruction(
            explicit_sp,
            &args.instruction,
            args.output_contract.as_ref(),
        );
        agent::run_sub_agent_with_prefix(&sub_agent_state, prefix, &user_instruction, &cancel)
            .await?
    } else {
        let sp = explicit_sp.unwrap_or_default();
        let system_prompt = match &args.output_contract {
            Some(c) => format!("{sp}{}", contract_prompt_suffix(c)),
            None => sp.to_owned(),
        };
        let sub_agent_state = Arc::new(
            agent_state
                .fork_for_subagent(&args.name)?
                .with_system_prompts(&[Message::system(&system_prompt)])
                .with_event_sender(sub_event_tx),
        );
        agent::run_sub_agent(&sub_agent_state, &args.instruction, &cancel).await?
    };
    if cancel.is_cancelled() {
        anyhow::bail!("sub-agent cancelled");
    }

    let message = session
        .last_agent_message()
        .context("sub-agent completed without an agent message")?;
    let output = match &args.output_contract {
        Some(contract) => validate_output_contract(&message, contract).map_err(|e| anyhow::anyhow!(e))?,
        None => message,
    };
    Ok(ToolOutput::text(output))
}

#[cfg(test)]
mod output_contract_tests {
    use super::*;

    #[test]
    fn validates_raw_and_fenced_json_contracts() {
        let contract = OutputContract {
            required_keys: vec!["status".into(), "summary".into()],
            max_bytes: Some(256),
            require_json: true,
        };
        let ok = validate_output_contract(r#"{"status":"ok","summary":"done"}"#, &contract).unwrap();
        assert_eq!(ok, r#"{"status":"ok","summary":"done"}"#);

        let fenced = "```json\n{\n  \"status\": \"ok\",\n  \"summary\": \"trimmed\"\n}\n```";
        assert_eq!(
            validate_output_contract(fenced, &contract).unwrap(),
            r#"{"status":"ok","summary":"trimmed"}"#
        );
    }

    #[test]
    fn rejects_missing_key_and_oversized_output() {
        let contract = OutputContract {
            required_keys: vec!["status".into(), "summary".into()],
            max_bytes: Some(32),
            require_json: true,
        };
        let missing = validate_output_contract(r#"{"status":"ok"}"#, &contract).unwrap_err();
        assert!(missing.contains("summary"), "{missing}");

        let too_big =
            validate_output_contract(r#"{"status":"ok","summary":"this exceeds thirty two bytes"}"#, &contract)
                .unwrap_err();
        assert!(too_big.contains("max_bytes"), "{too_big}");
    }
}

#[cfg(test)]
mod tests {
    use super::super::testing::{cwd, nocancel, nopolicy, tool_args};
    use super::*;

    use tokio_util::sync::CancellationToken;
    use wiremock::matchers::{method, path};
    use wiremock::{Mock, MockServer, Request, ResponseTemplate};

    use crate::agent::AgentState;
    use crate::client::mock::{
        completion_response, request_has_message, request_has_message_containing, request_has_role,
    };
    use crate::client::LlmClient;
    use crate::engine::EngineImpl;
    use crate::policy::Policy;
    use crate::protocol::{Event, EventMsg, Op};
    use crate::session::client::Submitter;
    use crate::session::Session;

    fn tool_call_response(name: &str, arguments: serde_json::Value) -> ResponseTemplate {
        let item = serde_json::json!({
            "type": "function_call",
            "call_id": "call_1",
            "name": name,
            "arguments": arguments.to_string(),
        });
        let output_item = serde_json::json!({
            "type": "response.output_item.done",
            "output_index": 0,
            "item": item,
        });
        let completed = serde_json::json!({
            "type": "response.completed",
            "response": {
                "usage": {
                    "input_tokens": 1,
                    "output_tokens": 1,
                    "total_tokens": 2,
                },
            },
        });
        let body = format!("data: {output_item}\n\ndata: {completed}\n\n");
        ResponseTemplate::new(200).set_body_raw(body.into_bytes(), "text/event-stream")
    }

    #[tokio::test]
    async fn wait_sub_tasks_reports_every_requested_terminal_mail() {
        let agent_state = AgentState::test_default(LlmClient::new_null());
        agent_state.open_mailbox();
        agent_state
            .try_push_mail(
                MailType::SubAgent {
                    sender_agent_id: "agent-one".to_owned(),
                },
                Message::user("still working"),
            )
            .unwrap();
        agent_state
            .try_push_mail(
                MailType::SubTaskCompleted {
                    subtask_id: "agent-one".to_owned(),
                },
                Message::user("agent one completed"),
            )
            .unwrap();
        agent_state
            .try_push_mail(
                MailType::SubTaskAborted {
                    subtask_id: "agent-two".to_owned(),
                },
                Message::user("agent two aborted"),
            )
            .unwrap();
        let args = r#"{
            "subtask_ids":["agent-two","agent-one"],
            "poll_interval_ms":5
        }"#;

        let output = tokio::time::timeout(
            Duration::from_secs(1),
            wait_sub_tasks(tool_args(
                args,
                &cwd(),
                &nopolicy(),
                &nocancel(),
                Arc::clone(&agent_state),
            )),
        )
        .await
        .expect("wait should finish after both terminal messages")
        .unwrap();
        let statuses: BTreeMap<String, String> = serde_json::from_str(&output.output).unwrap();
        assert_eq!(
            statuses.get("agent-one").map(String::as_str),
            Some("completed")
        );
        assert_eq!(
            statuses.get("agent-two").map(String::as_str),
            Some("aborted")
        );
        assert_eq!(agent_state.peek_mail().len(), 3);
    }

    #[tokio::test]
    async fn wait_sub_tasks_reports_tasks_that_are_not_running() {
        let agent_state = AgentState::test_default(LlmClient::new_null());
        agent_state.open_mailbox();
        agent_state
            .try_push_mail(
                MailType::SubTaskCompleted {
                    subtask_id: "finished-task".to_owned(),
                },
                Message::user("finished"),
            )
            .unwrap();
        let args = r#"{
            "subtask_ids":["missing-task","finished-task"],
            "poll_interval_ms":5,
            "timeout_ms":10000
        }"#;

        let output = tokio::time::timeout(
            Duration::from_secs(1),
            wait_sub_tasks(tool_args(
                args,
                &cwd(),
                &nopolicy(),
                &nocancel(),
                agent_state,
            )),
        )
        .await
        .expect("known terminal and missing tasks should not wait for the configured timeout")
        .unwrap();

        let statuses: BTreeMap<String, String> = serde_json::from_str(&output.output).unwrap();
        assert_eq!(
            statuses.get("finished-task").map(String::as_str),
            Some("completed")
        );
        assert_eq!(
            statuses.get("missing-task").map(String::as_str),
            Some("gone_or_unregistered")
        );
    }

    #[tokio::test]
    #[allow(
        clippy::too_many_lines,
        reason = "the complete asynchronous sub-agent lifecycle is clearest in one test"
    )]
    async fn wait_sub_tasks_observes_spawned_agent_without_consuming_mail() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/responses"))
            .and(|request: &Request| {
                request_has_message_containing(request, "system", "background prompt")
                    && request_has_message(request, "user", "do background work")
            })
            .respond_with(
                completion_response("background result").set_delay(Duration::from_millis(500)),
            )
            .expect(1)
            .mount(&server)
            .await;

        let workspace_guard = tempfile::tempdir().unwrap();
        let workspace = workspace_guard.path().to_path_buf();
        let (agent_state, mut event_rx) = AgentState::test_with_cwd_and_event_rx(
            LlmClient::new_http(server.uri(), "test-key", "test-model"),
            &workspace,
        );
        agent_state.open_mailbox();
        let args = r#"{
            "name":"researcher",
            "system_prompt":"background prompt",
            "instruction":"do background work"
        }"#;

        let output = tokio::time::timeout(
            Duration::from_millis(200),
            spawn_sub_agent(tool_args(
                args,
                &workspace,
                &nopolicy(),
                &nocancel(),
                Arc::clone(&agent_state),
            )),
        )
        .await
        .expect("spawning must not wait for the sub-agent")
        .unwrap();
        assert!(agent_state.take_mail().is_empty());

        let sub_agent_id = output
            .output
            .split_once('(')
            .and_then(|(_, rest)| rest.split_once(')'))
            .map(|(id, _)| id.to_owned())
            .expect("spawn output should contain the sub-agent ID");
        let progress_args = serde_json::json!({
            "subtask_ids": [&sub_agent_id],
            "poll_interval_ms": 5,
            "timeout_ms": 20
        })
        .to_string();
        let progress = wait_sub_tasks(tool_args(
            &progress_args,
            &workspace,
            &nopolicy(),
            &nocancel(),
            Arc::clone(&agent_state),
        ))
        .await
        .unwrap();
        let progress: BTreeMap<String, String> = serde_json::from_str(&progress.output).unwrap();
        assert_eq!(
            progress.get(&sub_agent_id).map(String::as_str),
            Some("pending")
        );

        let wait_args = serde_json::json!({ "subtask_ids": [&sub_agent_id] }).to_string();
        let waited = tokio::time::timeout(
            Duration::from_secs(3),
            wait_sub_tasks(tool_args(
                &wait_args,
                &workspace,
                &nopolicy(),
                &nocancel(),
                Arc::clone(&agent_state),
            )),
        )
        .await
        .expect("wait should observe sub-agent completion")
        .unwrap();
        let statuses: BTreeMap<String, String> = serde_json::from_str(&waited.output).unwrap();
        assert_eq!(
            statuses.get(&sub_agent_id).map(String::as_str),
            Some("completed")
        );

        let mail = agent_state.peek_mail();
        assert!(mail.iter().any(|(mail_type, message)| {
            matches!(
                mail_type,
                MailType::SubAgent { sender_agent_id }
                    if sender_agent_id == &sub_agent_id
            ) && message.content.as_deref() == Some("background result")
        }));
        assert!(mail.iter().any(|(mail_type, _)| matches!(
            mail_type,
            MailType::SubTaskCompleted { subtask_id }
                if subtask_id == &sub_agent_id
        )));
        assert!(
            event_rx.try_recv().is_err(),
            "child events must stay private"
        );
    }

    #[tokio::test]
    async fn run_sub_agent_returns_its_last_message() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/responses"))
            .and(|request: &Request| {
                let body: serde_json::Value = serde_json::from_slice(&request.body).unwrap();
                let messages = body["input"].as_array().unwrap();
                messages.iter().any(|message| {
                    message["role"] == "system"
                        && message["content"]
                            .as_str()
                            .is_some_and(|content| content.contains("sub-agent prompt"))
                }) && messages
                    .iter()
                    .any(|message| message["role"] == "user" && message["content"] == "do the work")
            })
            .respond_with(completion_response("sub-agent answer"))
            .expect(1)
            .mount(&server)
            .await;

        let workspace_guard = tempfile::tempdir().unwrap();
        let workspace = workspace_guard.path().to_path_buf();
        let (agent_state, mut event_rx) = AgentState::test_with_cwd_and_event_rx(
            LlmClient::new_http(server.uri(), "test-key", "test-model"),
            &workspace,
        );
        let args =
            r#"{"name":"child","system_prompt":"sub-agent prompt","instruction":"do the work"}"#;

        let output = tokio::time::timeout(
            Duration::from_secs(3),
            run_sub_agent(tool_args(
                args,
                &workspace,
                &nopolicy(),
                &nocancel(),
                agent_state,
            )),
        )
        .await
        .expect("sub-agent should finish")
        .unwrap();

        assert_eq!(output.output, "sub-agent answer");
        assert!(
            event_rx.try_recv().is_err(),
            "sub-agent events must not be forwarded to the parent stream"
        );
    }

    #[tokio::test]
    async fn parent_stream_resumes_after_sub_agent_tool_result() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/responses"))
            .and(|request: &Request| {
                request_has_message(request, "user", "delegate this")
                    && !request_has_role(request, "tool")
            })
            .respond_with(tool_call_response(
                "run_sub_agent",
                serde_json::json!({
                    "name": "child",
                    "system_prompt": "sub-agent prompt",
                    "instruction": "do the child work",
                }),
            ))
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .and(path("/responses"))
            .and(|request: &Request| {
                request_has_message_containing(request, "system", "sub-agent prompt")
                    && request_has_message(request, "user", "do the child work")
            })
            .respond_with(completion_response("child result"))
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .and(path("/responses"))
            .and(|request: &Request| request_has_message(request, "tool", "child result"))
            .respond_with(completion_response("parent final answer"))
            .expect(1)
            .mount(&server)
            .await;

        let workspace_guard = tempfile::tempdir().unwrap();
        let workspace = workspace_guard.path().to_path_buf();
        let (event_tx, mut event_rx) = tokio::sync::mpsc::unbounded_channel();
        let agent_state = Arc::new(
            AgentState::default_with_client(LlmClient::new_http(
                server.uri(),
                "test-key",
                "test-model",
            ))
            .with_cwd(&workspace)
            .with_policy(Policy::full_access())
            .with_system_prompts([Message::system("parent prompt")])
            .with_event_sender(event_tx),
        );
        let session = Arc::new(Session::new("parent-session".to_owned(), agent_state));

        crate::engine::EngineImpl::Builtin
            .run_single_turn(
                session,
                "parent-turn".to_owned(),
                "delegate this".to_owned(),
                &CancellationToken::new(),
            )
            .await
            .unwrap();

        let mut agent_messages = Vec::new();
        let mut tool_result = None;
        let mut completed = 0;
        while let Ok(event) = event_rx.try_recv() {
            assert_eq!(event.id, "parent-turn", "sub-agent event leaked");

            #[allow(
                clippy::wildcard_enum_match_arm,
                reason = "readability is more important than safety in a test"
            )]
            match event.msg {
                crate::protocol::EventMsg::AgentMessage { text, .. } if !text.is_empty() => {
                    agent_messages.push(text);
                }
                crate::protocol::EventMsg::ToolCallEnd { output, .. } => {
                    tool_result = Some(output);
                }
                crate::protocol::EventMsg::TurnComplete => completed += 1,
                _ => {}
            }
        }

        assert_eq!(tool_result.as_deref(), Some("child result"));
        assert_eq!(agent_messages, vec!["parent final answer"]);
        assert_eq!(completed, 1);
    }

    /// A parent that spawns a child which never answers, then fails its next
    /// model call.
    async fn spawn_then_fail_server() -> MockServer {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/responses"))
            .and(|request: &Request| {
                request_has_message(request, "user", "delegate this")
                    && !request_has_role(request, "tool")
            })
            .respond_with(tool_call_response(
                "spawn_sub_agent",
                serde_json::json!({
                    "name": "child",
                    "system_prompt": "child prompt",
                    "instruction": "child work",
                }),
            ))
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .and(path("/responses"))
            .and(|request: &Request| {
                request_has_message_containing(request, "system", "child prompt")
            })
            .respond_with(completion_response("child result").set_delay(Duration::from_secs(60)))
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .and(path("/responses"))
            .and(|request: &Request| request_has_role(request, "tool"))
            .respond_with(ResponseTemplate::new(500))
            .mount(&server)
            .await;
        server
    }

    fn spawned_a_child(event: &Event) -> bool {
        matches!(
            &event.msg,
            EventMsg::ToolCallEnd { output, .. } if output.starts_with("spawned sub-agent")
        )
    }

    #[tokio::test]
    async fn a_failed_turn_aborts_its_spawned_sub_agents() {
        let server = spawn_then_fail_server().await;
        let workspace = tempfile::tempdir().unwrap();
        let (agent_state, mut event_rx) = AgentState::test_with_cwd_and_event_rx(
            LlmClient::new_http(server.uri(), "test-key", "test-model"),
            workspace.path(),
        );
        let (submission_tx, submission_rx) = tokio::sync::mpsc::unbounded_channel();
        let submitter = Submitter::new(submission_tx);
        let session = Arc::new(
            Session::new("parent", Arc::clone(&agent_state)).with_submitter(submitter.clone()),
        );
        let loop_task = tokio::spawn(EngineImpl::Builtin.main_loop(session, submission_rx));

        let turn_id = submitter.user_input("delegate this");
        let mut spawned = false;
        tokio::time::timeout(Duration::from_secs(3), async {
            loop {
                let event = event_rx.recv().await.unwrap();
                spawned |= spawned_a_child(&event);
                if event.id == turn_id && matches!(event.msg, EventMsg::Error { .. }) {
                    break;
                }
            }
        })
        .await
        .expect("the failed turn must settle");
        assert!(spawned);

        // The turn task aborts sub-tasks as it exits, just after the terminal.
        tokio::time::timeout(Duration::from_secs(1), async {
            while agent_state.sub_task_count() > 1 {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .expect("a failed turn must abort its running sub-agents");

        submitter.submit(Op::End);
        loop_task.await.unwrap();
    }

    /// Sub-agents run their turn through `run_single_turn`, outside the event
    /// loop; their own children must not outlive that turn either.
    #[tokio::test]
    async fn a_failed_single_turn_aborts_its_spawned_sub_agents() {
        let server = spawn_then_fail_server().await;
        let workspace = tempfile::tempdir().unwrap();
        let (agent_state, mut event_rx) = AgentState::test_with_cwd_and_event_rx(
            LlmClient::new_http(server.uri(), "test-key", "test-model"),
            workspace.path(),
        );
        let session = Arc::new(Session::new("parent", Arc::clone(&agent_state)));

        tokio::time::timeout(
            Duration::from_secs(3),
            EngineImpl::Builtin.run_single_turn(
                session,
                "turn".to_owned(),
                "delegate this".to_owned(),
                &CancellationToken::new(),
            ),
        )
        .await
        .expect("the failed turn must settle")
        .unwrap();

        let mut spawned = false;
        while let Ok(event) = event_rx.try_recv() {
            spawned |= spawned_a_child(&event);
        }
        assert!(spawned);
        assert_eq!(agent_state.sub_task_count(), 1);
    }

    #[test]
    fn snapshot_completed_prefix_strips_trailing_unanswered_tool_calls() {
        use crate::client::protocol::{FunctionCall, ToolCall};
        let tc = |id: &str| ToolCall {
            id: id.to_owned(),
            kind: "function".to_owned(),
            function: FunctionCall {
                name: "read_file".to_owned(),
                arguments: "{}".to_owned(),
            },
        };
        let tool_res = |id: &str, text: &str| Message {
            role: "tool".to_owned(),
            content: Some(text.to_owned()),
            tool_call_id: Some(id.to_owned()),
            ..Default::default()
        };

        // Single unanswered trailing tool call -> stripped
        let msgs = vec![
            Message::system("SYS"),
            Message::user("hello"),
            Message::assistant("ok"),
            Message::assistant("").with_tool_calls([tc("c1")]),
        ];
        let snap = crate::session::snapshot_completed_prefix(&msgs).unwrap();
        assert_eq!(snap.len(), 3);
        assert_eq!(snap[2].content.as_deref(), Some("ok"));

        // Parallel partial tool calls -> whole incomplete assistant batch stripped
        let partial = vec![
            Message::system("SYS"),
            Message::user("u1"),
            Message::assistant("").with_tool_calls([tc("c1"), tc("c2")]),
            tool_res("c1", "r1"),
        ];
        let snap2 = crate::session::snapshot_completed_prefix(&partial).unwrap();
        assert_eq!(snap2.len(), 2);
        assert_eq!(snap2[1].content.as_deref(), Some("u1"));

        // Complete parallel batch -> preserved in full
        let complete = vec![
            Message::system("SYS"),
            Message::user("u1"),
            Message::assistant("").with_tool_calls([tc("c1"), tc("c2")]),
            tool_res("c1", "r1"),
            tool_res("c2", "r2"),
        ];
        let snap3 = crate::session::snapshot_completed_prefix(&complete).unwrap();
        assert_eq!(snap3.len(), 5);

        // Only incomplete call -> None
        let only_open = vec![Message::assistant("").with_tool_calls([tc("c1")])];
        assert!(crate::session::snapshot_completed_prefix(&only_open).is_none());
    }

    #[tokio::test]
    async fn run_sub_agent_btw_fork_preserves_prefix_and_isolates_history() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/responses"))
            .and(|request: &Request| {
                let body: serde_json::Value = serde_json::from_slice(&request.body).unwrap();
                let msgs = body["input"].as_array().unwrap();
                let has_parent_sys = msgs.iter().any(|m| {
                    m["role"] == "system"
                        && m["content"]
                            .as_str()
                            .is_some_and(|c| c.contains("PARENT_SYS"))
                });
                let has_prior_user = msgs
                    .iter()
                    .any(|m| m["role"] == "user" && m["content"] == "prior context");
                let has_prior_assistant = msgs
                    .iter()
                    .any(|m| m["role"] == "assistant" && m["content"] == "prior answer");
                let has_task = msgs.iter().any(|m| {
                    m["role"] == "user"
                        && m["content"]
                            .as_str()
                            .is_some_and(|c| c.contains("Isolated Sub-agent Task") && c.contains("inspect foo"))
                });
                let has_unanswered_call = msgs.iter().any(|m| {
                    m.get("type").and_then(|v| v.as_str()) == Some("function_call")
                });
                has_parent_sys
                    && has_prior_user
                    && has_prior_assistant
                    && has_task
                    && !has_unanswered_call
            })
            .respond_with(completion_response("distilled btw result"))
            .expect(1)
            .mount(&server)
            .await;

        let workspace = tempfile::tempdir().unwrap();
        let agent_state = Arc::new(
            AgentState::new(
                LlmClient::new_http(server.uri(), "test-key", "test-model"),
                workspace.path(),
            )
            .with_system_prompts([Message::system("PARENT_SYS")]),
        );

        let parent_msgs = vec![
            Message::system("PARENT_SYS"),
            Message::user("prior context"),
            Message::assistant("prior answer"),
            Message::assistant("").with_tool_calls([crate::client::protocol::ToolCall {
                id: "open_call".to_owned(),
                kind: "function".to_owned(),
                function: crate::client::protocol::FunctionCall {
                    name: "run_sub_agent".to_owned(),
                    arguments: "{}".to_owned(),
                },
            }]),
        ];
        let snap = crate::session::snapshot_completed_prefix(&parent_msgs).unwrap();
        let args = r#"{"name":"btw_child","instruction":"inspect foo"}"#;
        let ta = tool_args(args, workspace.path(), &nopolicy(), &nocancel(), agent_state)
            .with_parent_messages(Arc::from(snap));

        let output = tokio::time::timeout(Duration::from_secs(3), run_sub_agent(ta))
            .await
            .expect("btw sub-agent should finish")
            .unwrap();
        assert_eq!(output.output, "distilled btw result");
    }

    #[tokio::test]
    async fn run_sub_agent_falls_back_to_fresh_scratchpad_over_16k_budget() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/responses"))
            .and(|request: &Request| {
                let body: serde_json::Value = serde_json::from_slice(&request.body).unwrap();
                let msgs = body["input"].as_array().unwrap();
                let has_parent_sys = msgs.iter().any(|m| {
                    m["role"] == "system"
                        && m["content"]
                            .as_str()
                            .is_some_and(|c| c.contains("PARENT_SYS_LARGE"))
                });
                let dropped_huge_turn = !msgs.iter().any(|m| {
                    m["content"]
                        .as_str()
                        .is_some_and(|c| c.contains("HUGE_MARKER"))
                });
                has_parent_sys && dropped_huge_turn
            })
            .respond_with(completion_response("fresh scratchpad answer"))
            .expect(1)
            .mount(&server)
            .await;

        let workspace = tempfile::tempdir().unwrap();
        let agent_state = Arc::new(
            AgentState::new(
                LlmClient::new_http(server.uri(), "test-key", "test-model"),
                workspace.path(),
            )
            .with_system_prompts([Message::system("PARENT_SYS_LARGE")]),
        );

        // > 16k approx tokens (~4 chars/token -> 80k chars ~= 20k tokens)
        let huge = format!("HUGE_MARKER {}", "x".repeat(80_000));
        let parent_msgs = vec![Message::system("PARENT_SYS_LARGE"), Message::user(huge)];
        let args = r#"{"name":"fresh_child","instruction":"do small task"}"#;
        let ta = tool_args(args, workspace.path(), &nopolicy(), &nocancel(), agent_state)
            .with_parent_messages(Arc::from(parent_msgs));

        let output = tokio::time::timeout(Duration::from_secs(3), run_sub_agent(ta))
            .await
            .expect("fresh fallback sub-agent should finish")
            .unwrap();
        assert_eq!(output.output, "fresh scratchpad answer");
    }

    #[tokio::test]
    async fn sub_agent_rejects_nested_call_without_mutating_tools() {
        let workspace = tempfile::tempdir().unwrap();
        let (parent_state, _) =
            AgentState::test_with_cwd_and_event_rx(LlmClient::new_null(), workspace.path());
        let child_state = Arc::new(
            parent_state
                .fork_for_subagent_preserving_prefix("child")
                .unwrap(),
        );
        assert!(
            child_state
                .tool_specs()
                .iter()
                .any(|s| s.name() == "spawn_sub_agent"),
            "tool list must remain byte-identical to parent"
        );

        let err_run = run_sub_agent(tool_args(
            r#"{"name":"grandchild","instruction":"hi"}"#,
            workspace.path(),
            &nopolicy(),
            &nocancel(),
            Arc::clone(&child_state),
        ))
        .await
        .unwrap_err();
        assert!(err_run.to_string().contains("nested sub-agents are disabled"));

        let err_spawn = spawn_sub_agent(tool_args(
            r#"{"name":"grandchild","instruction":"hi"}"#,
            workspace.path(),
            &nopolicy(),
            &nocancel(),
            child_state,
        ))
        .await
        .unwrap_err();
        assert!(err_spawn
            .to_string()
            .contains("nested sub-agents are disabled"));
    }
}
