//! `@std/no-python-guard` — zero-Python UX nudge middleware.
//!
//! Runs on `tool.before_execute` for shell tools (`bash`, `zish`) and returns
//! `tool.decision: deny` with terse `zish`-feat alternatives when a command
//! invokes Python tooling (`python`, `python3`, `pip`, `uv`, `uvx`, `pipx`,
//! `pytest`, or a Python shebang).
//!
//! Note (D2): This check is **UX hygiene/nudging**, not a security boundary.
//! For a hard guarantee, pair it with OS sandbox / `PATH` exclusion of
//! `python*` binaries.

#[allow(warnings)]
mod bindings;

use bindings::sakanacode::middleware::host;
use bindings::Guest;

use serde::Deserialize;
use serde_json::{json, Value};

const PLUGIN_API: &str = "sakanacode.middleware.v0";
const POINT_TOOL_BEFORE_EXECUTE: &str = "tool.before_execute";

#[derive(Deserialize, Default)]
struct Envelope {
    #[serde(default)]
    invocation_id: String,
    #[serde(default)]
    point: String,
    #[serde(default)]
    payload: Payload,
}

#[derive(Deserialize, Default)]
struct Payload {
    #[serde(default)]
    tool_name: String,
    #[serde(default)]
    tool_input: String,
}

#[derive(Deserialize)]
#[serde(default)]
struct Parameters {
    shell_tools: Vec<String>,
    blocked_binaries: Vec<String>,
}

impl Default for Parameters {
    fn default() -> Self {
        Self {
            shell_tools: vec!["bash".to_owned(), "zish".to_owned()],
            blocked_binaries: vec![
                "python".to_owned(),
                "python3".to_owned(),
                "pip".to_owned(),
                "pip3".to_owned(),
                "uv".to_owned(),
                "uvx".to_owned(),
                "pipx".to_owned(),
                "pytest".to_owned(),
            ],
        }
    }
}

struct Component;

impl Guest for Component {
    fn handle(event_json: String) -> String {
        handle_inner(&event_json)
    }

    fn slash_commands(_context_json: String) -> String {
        r#"{"commands":[]}"#.to_owned()
    }
}

fn empty_response(invocation_id: &str) -> String {
    json!({
        "plugin_api": PLUGIN_API,
        "invocation_id": invocation_id,
        "actions": [],
    })
    .to_string()
}

fn deny_response(invocation_id: &str, reason: &str) -> String {
    json!({
        "plugin_api": PLUGIN_API,
        "invocation_id": invocation_id,
        "actions": [{
            "type": "tool.decision",
            "decision": "deny",
            "reason": reason,
        }],
    })
    .to_string()
}

fn handle_inner(event_json: &str) -> String {
    let event: Envelope = match serde_json::from_str(event_json) {
        Ok(e) => e,
        Err(_) => return empty_response(""),
    };
    if event.point != POINT_TOOL_BEFORE_EXECUTE {
        return empty_response(&event.invocation_id);
    }

    let params = serde_json::from_str::<Parameters>(&host::parameters()).unwrap_or_default();
    if !params.shell_tools.iter().any(|t| t == &event.payload.tool_name) {
        return empty_response(&event.invocation_id);
    }

    let command = match serde_json::from_str::<Value>(&event.payload.tool_input)
        .ok()
        .and_then(|v| v.get("command").and_then(Value::as_str).map(str::to_owned))
    {
        Some(c) => c,
        None => return empty_response(&event.invocation_id),
    };

    if let Some(hit) = detect_python(&command, &params.blocked_binaries) {
        let reason = format!(
            "Python ({hit}) is disabled by zero-Python policy. Use zish feats instead:              calc/cnt/frq/rand (math/stats), jget/jls (JSON), pk/snf/rg/fq (slice/search),              para (parallel), web (HTTP), jevx --local (screening)."
        );
        return deny_response(&event.invocation_id, &reason);
    }

    empty_response(&event.invocation_id)
}

/// Inspect shell command segments (split on `;`, `|`, `&&`, `||`, newlines)
/// and Python shebangs without pulling in a regex crate.
fn detect_python<'a>(command: &str, blocked: &'a [String]) -> Option<&'a str> {
    if let Some(first_line) = command.lines().next() {
        let trimmed = first_line.trim_start();
        if trimmed.starts_with("#!") && trimmed.contains("python") {
            return Some("python shebang");
        }
    }

    for segment in split_segments(command) {
        let mut tokens = segment.split_whitespace();
        let Some(mut cmd) = tokens.next() else {
            continue;
        };
        // Skip leading `env` and inline VAR=VAL assignments.
        while cmd.contains('=') && !cmd.starts_with('/') && !cmd.starts_with('.') {
            cmd = match tokens.next() {
                Some(next) => next,
                None => break,
            };
        }
        if cmd == "env" || cmd == "/usr/bin/env" {
            cmd = match tokens.next() {
                Some(next) => next,
                None => continue,
            };
        }
        let base = cmd.rsplit('/').next().unwrap_or(cmd);
        if let Some(found) = blocked.iter().find(|b| b.as_str() == base) {
            return Some(found.as_str());
        }
        // Match versioned binaries such as python3.12.
        if base.starts_with("python3.") && base[8..].chars().all(|c| c.is_ascii_digit()) {
            return Some("python3");
        }
    }
    None
}

fn split_segments(command: &str) -> Vec<&str> {
    command
        .split(|c| matches!(c, ';' | '|' | '\n' | '&'))
        .collect()
}

bindings::export!(Component with_types_in bindings);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_direct_and_piped_python() {
        let blocked = Parameters::default().blocked_binaries;
        assert_eq!(detect_python("python3 -c 'print(1)'", &blocked), Some("python3"));
        assert_eq!(detect_python("echo hi | /usr/bin/python -", &blocked), Some("python"));
        assert_eq!(detect_python("FOO=1 env python3.12 script.py", &blocked), Some("python3"));
        assert_eq!(detect_python("#!/usr/bin/env python3\nprint(1)", &blocked), Some("python shebang"));
        assert_eq!(detect_python("uvx ruff check .", &blocked), Some("uvx"));
        assert_eq!(detect_python("rg python core/src", &blocked), None);
        assert_eq!(detect_python("jget .exit trace.jsonl", &blocked), None);
    }
}
