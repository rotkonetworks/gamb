//! Frozen terse `zish` feat cheat-sheet for single-tool KV-cache prefixes (D2)
//! and native zero-Python command guard.
//!
//! Grounded in `zish/feats/*/feat.toml`. Keep [`FROZEN_FEAT_INDEX`] byte-stable
//! so llama.cpp / vLLM / SGLang prompt caches hit across turns and sessions.

/// Compact one-line-per-feat index appended to the shell tool description when
/// `[runtime.shell] backend = "zish"`.
pub const FROZEN_FEAT_INDEX: &str = r#"zish feats (zero Python — never call python/python3/pip/uv/pytest):
- web: 'web search [-l lang] <query>' (or 'web <query>') for results; 'web fetch <url>' for clean article text (no curl+HTML scraping)
- jget: 'jget [-j|-q] <dot.path> [file]' extract JSON value (supports numeric index & '*' first-key wildcard, e.g. 'jget query.pages.*.extract')
- jls: 'jls [key] [file]' JSONL record count or top-level key extraction
- rg: 'rg <literal> [path]' terse path:line:text search, skipping build dirs
- fq: 'fq [ext|substr]' list project files, skipping .git/target/node_modules
- pk: 'pk [-t] [N|A:B] <file>' peek first/last N or line range
- outline: terse line<TAB>kind<TAB>sig symbol index (zig/rust/ts/js/go/c)
- spill: cap stdin to head+tail bytes, spill full output to temp file, print pk hint
- snf: file sniff (size<TAB>lines<TAB>ext<TAB>magic)
- cnt: count lines/bytes/words (single integer out)
- frq: field/token frequency table (count<TAB>value, top-K)
- calc: float arithmetic
- rand: CSPRNG uniform int / jitter / probability gate
- digest: content-addressed sha256 blob store for bus --ref pointers
- bus: durable append-only agent message log (pub/read with --hop/--max-hop/--ref)
- ask: structured question queue (~/.zish/asks/<id>.json -> .answer)
- budget: token/cost subtree accounting
- para: run a command over inputs in parallel (N at a time)
- verify: run project language checkers (no python checker)
- fuse: deterministic ensemble fusion & conflict gate (norm/topq/conflict/score)
- jevx: typed decisions from Jev model (yes/no, choice, score)
- mcpc: call one MCP tool once and print its result object
- tik: 'tik list|claim|show|fix|comment|status|submit|sync-bus' Rotko ticket queue (bus-compatible)"#;

const BLOCKED_PYTHON_BINS: &[&str] = &[
    "python", "python2", "python3", "pip", "pip3", "uv", "uvx", "pipx", "pytest",
];

/// Metadata for a workspace-local, self-built `zish` feat.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LocalFeat {
    pub name: String,
    pub help: String,
}

/// Append [`FROZEN_FEAT_INDEX`] to a shell tool description for `zish` mode.
#[must_use]
pub fn augment_shell_description(base: &str) -> String {
    format!("{base}\n\n{FROZEN_FEAT_INDEX}")
}

/// Check whether a shell command attempts to invoke Python tooling.
///
/// Returns an actionable redirect message pointing at `zish` feats when a
/// Python shebang or blocked binary is invoked in any command segment.
#[must_use]
pub fn check_no_python(command: &str) -> Option<String> {
    let hit = detect_python_binary(command)?;
    Some(format!(
        "blocked: '{hit}' is disabled in zish zero-Python mode. Use zish feats instead: \
         JSON -> 'jget <dot.path> [file]' (supports '*' wildcard) or 'jq'; \
         web -> 'web search [-l lang] <query>' / 'web fetch <url>'; \
         search -> 'rg <pat>'; files -> 'fq' / 'pk'; math -> 'calc'; checks -> 'verify'."
    ))
}

fn detect_python_binary(command: &str) -> Option<String> {
    if let Some(first_line) = command.lines().next() {
        let trimmed = first_line.trim_start();
        if trimmed.starts_with("#!") && trimmed.contains("python") {
            return Some("python shebang".to_owned());
        }
    }

    for segment in split_shell_segments(command) {
        let tokens = tokenize_segment(&segment);
        if let Some(cmd) = extract_command_binary(&tokens) {
            let base = cmd.rsplit('/').next().unwrap_or(cmd);
            if is_blocked_python_bin(base) {
                return Some(base.to_owned());
            }
        }
    }
    None
}

fn is_blocked_python_bin(base: &str) -> bool {
    if BLOCKED_PYTHON_BINS.contains(&base) {
        return true;
    }
    if let Some(rest) = base
        .strip_prefix("python3.")
        .or_else(|| base.strip_prefix("python2."))
    {
        return !rest.is_empty() && rest.chars().all(|c| c.is_ascii_digit());
    }
    false
}

/// Split a command string on unquoted `;`, `|`, `&`, and newlines.
fn split_shell_segments(command: &str) -> Vec<String> {
    let mut segments = Vec::new();
    let mut cur = String::new();
    let mut in_single = false;
    let mut in_double = false;
    let mut escaped = false;

    for ch in command.chars() {
        if escaped {
            cur.push(ch);
            escaped = false;
            continue;
        }
        if !in_single && ch == '\\' {
            cur.push(ch);
            escaped = true;
            continue;
        }
        if !in_double && ch == '\'' {
            in_single = !in_single;
            cur.push(ch);
            continue;
        }
        if !in_single && ch == '"' {
            in_double = !in_double;
            cur.push(ch);
            continue;
        }
        if !in_single && !in_double && matches!(ch, ';' | '|' | '&' | '\n') {
            let trimmed = cur.trim();
            if !trimmed.is_empty() {
                segments.push(trimmed.to_owned());
            }
            cur.clear();
            continue;
        }
        cur.push(ch);
    }

    let trimmed = cur.trim();
    if !trimmed.is_empty() {
        segments.push(trimmed.to_owned());
    }
    segments
}

/// Split a single command segment into shell words, stripping quotes.
fn tokenize_segment(segment: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    let mut cur = String::new();
    let mut in_token = false;
    let mut in_single = false;
    let mut in_double = false;
    let mut escaped = false;

    for ch in segment.chars() {
        if escaped {
            cur.push(ch);
            in_token = true;
            escaped = false;
            continue;
        }
        if !in_single && ch == '\\' {
            escaped = true;
            in_token = true;
            continue;
        }
        if !in_double && ch == '\'' {
            in_single = !in_single;
            in_token = true;
            continue;
        }
        if !in_single && ch == '"' {
            in_double = !in_double;
            in_token = true;
            continue;
        }
        if !in_single && !in_double && ch.is_ascii_whitespace() {
            if in_token {
                tokens.push(std::mem::take(&mut cur));
                in_token = false;
            }
            continue;
        }
        cur.push(ch);
        in_token = true;
    }

    if in_token {
        tokens.push(cur);
    }
    tokens
}

fn is_env_assignment(tok: &str) -> bool {
    let Some((name, _val)) = tok.split_once('=') else {
        return false;
    };
    !name.is_empty()
        && !name.starts_with('/')
        && !name.starts_with('.')
        && name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '_')
}

/// Unwrap leading env assignments and common wrapper commands to find the
/// executable token for a segment.
fn extract_command_binary(tokens: &[String]) -> Option<&str> {
    let mut i = 0;
    while i < tokens.len() {
        let tok = tokens[i].as_str();
        if is_env_assignment(tok) {
            i += 1;
            continue;
        }
        let base = tok.rsplit('/').next().unwrap_or(tok);
        match base {
            "env" => {
                i += 1;
                while i < tokens.len() {
                    let arg = tokens[i].as_str();
                    if is_env_assignment(arg) {
                        i += 1;
                    } else if matches!(arg, "-u" | "-C" | "-S" | "--unset" | "--chdir" | "--split-string") {
                        i += 2;
                    } else if arg.starts_with('-') && arg != "--" {
                        i += 1;
                    } else if arg == "--" {
                        i += 1;
                        break;
                    } else {
                        break;
                    }
                }
            }
            "command" | "exec" | "nohup" | "time" => {
                i += 1;
                while i < tokens.len() && tokens[i].starts_with('-') && tokens[i] != "--" {
                    i += 1;
                }
                if i < tokens.len() && tokens[i] == "--" {
                    i += 1;
                }
            }
            "sudo" => {
                i += 1;
                while i < tokens.len() {
                    let arg = tokens[i].as_str();
                    if matches!(arg, "-u" | "-g" | "-C" | "-h" | "-p" | "-r" | "-t") {
                        i += 2;
                    } else if arg.starts_with('-') && arg != "--" {
                        i += 1;
                    } else if arg == "--" {
                        i += 1;
                        break;
                    } else {
                        break;
                    }
                }
            }
            "nice" => {
                i += 1;
                while i < tokens.len() {
                    let arg = tokens[i].as_str();
                    if arg == "-n" {
                        i += 2;
                    } else if arg.starts_with('-') && arg != "--" {
                        i += 1;
                    } else if arg == "--" {
                        i += 1;
                        break;
                    } else {
                        break;
                    }
                }
            }
            "timeout" => {
                i += 1;
                while i < tokens.len() {
                    let arg = tokens[i].as_str();
                    if matches!(arg, "-k" | "-s" | "--kill-after" | "--signal") {
                        i += 2;
                    } else if arg.starts_with('-') && arg != "--" {
                        i += 1;
                    } else if arg == "--" {
                        i += 1;
                        break;
                    } else {
                        break;
                    }
                }
                // Skip the duration operand right before the target command.
                if i < tokens.len() {
                    i += 1;
                }
            }
            _ => return Some(tok),
        }
    }
    None
}

/// Discover workspace-local feats under `<workspace_root>/.zish/feats/*/feat.toml`.
///
/// Returned sorted by feat name so callers can emit them in a *tail* section
/// after [`FROZEN_FEAT_INDEX`] without invalidating KV-cached prefixes.
#[must_use]
pub fn discover_local_feats(workspace_root: &std::path::Path) -> Vec<LocalFeat> {
    let dir = workspace_root.join(".zish").join("feats");
    let Ok(entries) = std::fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        if !path.is_dir() {
            continue;
        }
        let manifest = path.join("feat.toml");
        let Ok(raw) = std::fs::read_to_string(&manifest) else {
            continue;
        };
        let mut name = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or_default()
            .to_owned();
        let mut help = String::new();
        for line in raw.lines() {
            let trimmed = line.trim();
            if let Some(v) = trimmed.strip_prefix("name = ") {
                name = v.trim_matches('"').to_owned();
            } else if let Some(v) = trimmed.strip_prefix("help = ") {
                help = v.trim_matches('"').to_owned();
            }
        }
        if !name.is_empty() {
            out.push(LocalFeat { name, help });
        }
    }
    out.sort_by(|a, b| a.name.cmp(&b.name));
    out
}

/// Format workspace-local feats as a compact tail block placed *after* the frozen prefix.
#[must_use]
pub fn format_local_feats_tail(feats: &[LocalFeat]) -> Option<String> {
    if feats.is_empty() {
        return None;
    }
    let mut out = String::from("workspace-local zish feats (.zish/feats):");
    for f in feats {
        if f.help.is_empty() {
            out.push_str(&format!("\n- {}", f.name));
        } else {
            out.push_str(&format!("\n- {}: {}", f.name, f.help));
        }
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frozen_index_stays_compact_and_includes_core_feats() {
        assert!(
            FROZEN_FEAT_INDEX.len() < 2200,
            "keep prefix terse (got {} bytes)",
            FROZEN_FEAT_INDEX.len()
        );
        for feat in [
            "fq", "rg", "outline", "pk", "spill", "digest", "bus", "ask", "verify", "fuse", "web",
            "jget",
        ] {
            assert!(
                FROZEN_FEAT_INDEX.contains(&format!("- {feat}:")),
                "missing feat {feat}"
            );
        }
    }

    #[test]
    fn augments_description_preserving_base_prefix() {
        let out = augment_shell_description("Run a shell command.");
        assert!(out.starts_with("Run a shell command.\n\n"));
        assert!(out.contains("zish feats"));
    }

    #[test]
    fn check_no_python_blocks_invocations_and_allows_safe_commands() {
        assert!(check_no_python("python3 -c 'print(1)'").is_some());
        assert!(check_no_python("curl -s https://example.com | python3 -c 'import json'").is_some());
        assert!(check_no_python("FOO=1 env -u BAR python3.12 script.py").is_some());
        assert!(check_no_python("sudo -u alice timeout 5s python -m http.server").is_some());
        assert!(check_no_python("uvx ruff check .").is_some());
        assert!(check_no_python("pip install requests").is_some());
        assert!(check_no_python("pytest -q").is_some());
        assert!(check_no_python("#!/usr/bin/env python3\nprint(1)").is_some());

        let msg = check_no_python("python3 -c 'pass'").unwrap();
        assert!(msg.contains("jget"));
        assert!(msg.contains("web search"));

        assert!(check_no_python(r#"echo "python3; pip install foo""#).is_none());
        assert!(check_no_python("rg python core/src").is_none());
        assert!(check_no_python("jget query.pages.*.extract /tmp/ryti.json").is_none());
        assert!(check_no_python("web search -l fi 'Risto Ryti'").is_none());
    }

    #[test]
    fn discovers_workspace_local_feats_sorted_for_tail() {
        let dir = tempfile::tempdir().unwrap();
        let a = dir.path().join(".zish/feats/zeta");
        let b = dir.path().join(".zish/feats/alpha");
        std::fs::create_dir_all(&a).unwrap();
        std::fs::create_dir_all(&b).unwrap();
        std::fs::write(a.join("feat.toml"), "name = \"zeta\"\nhelp = \"last\"\n").unwrap();
        std::fs::write(b.join("feat.toml"), "name = \"alpha\"\nhelp = \"first\"\n").unwrap();
        let found = discover_local_feats(dir.path());
        assert_eq!(found.len(), 2);
        assert_eq!(found[0].name, "alpha");
        assert_eq!(found[1].name, "zeta");
        let tail = format_local_feats_tail(&found).unwrap();
        assert!(tail.contains("- alpha: first"));
        assert!(tail.contains("- zeta: last"));
    }
}
