//! Frozen terse `zish` feat cheat-sheet for single-tool KV-cache prefixes (D2).
//!
//! Grounded in `zish/feats/*/feat.toml`. Keep this byte-stable so llama.cpp /
//! vLLM / SGLang prompt caches hit across turns and sessions.

/// Compact one-line-per-feat index appended to the shell tool description when
/// `[runtime.shell] backend = "zish"`.
pub const FROZEN_FEAT_INDEX: &str = r#"zish feats (zero Python — prefer these over python/pip/uv/pytest):
- fq: list files matching optional ext/substring, skipping .git/target/node_modules
- rg: terse literal line search (path:line:text), skipping build dirs
- outline: terse line<TAB>kind<TAB>sig symbol index (zig/rust/ts/js/go/c)
- pk: peek lines (first N, last N with -t, or line range)
- spill: cap stdin to head+tail bytes, spill full output to temp file, print pk hint
- snf: file sniff (size<TAB>lines<TAB>ext<TAB>magic)
- cnt: count lines/bytes/words (single integer out)
- frq: field/token frequency table (count<TAB>value, top-K)
- calc: float arithmetic
- rand: CSPRNG uniform int / jitter / probability gate
- jget: extract one JSON value by dotted path
- jls: JSONL record count or top-level key extraction
- digest: content-addressed sha256 blob store for bus --ref pointers
- bus: durable append-only agent message log (pub/read with --hop/--max-hop/--ref)
- ask: structured question queue (~/.zish/asks/<id>.json -> .answer)
- budget: token/cost subtree accounting
- para: run a command over inputs in parallel (N at a time)
- verify: run project language checkers (no python checker)
- fuse: deterministic ensemble fusion & conflict gate (norm/topq/conflict/score)
- jevx: typed decisions from Jev model (yes/no, choice, score)
- web: web fetch helper
- mcpc: call one MCP tool once and print its result object"#;

/// Append [`FROZEN_FEAT_INDEX`] to a shell tool description for `zish` mode.
/// Metadata for a workspace-local, self-built `zish` feat.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LocalFeat {
    pub name: String,
    pub help: String,
}

/// Append [`FROZEN_FEAT_INDEX`] to a shell tool description for `zish` mode.
pub fn augment_shell_description(base: &str) -> String {
    format!("{base}\n\n{FROZEN_FEAT_INDEX}")
}

/// Discover workspace-local feats under `<workspace_root>/.zish/feats/*/feat.toml`.
///
/// Returned sorted by feat name so callers can emit them in a *tail* section
/// after [`FROZEN_FEAT_INDEX`] without invalidating KV-cached prefixes.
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
        assert!(FROZEN_FEAT_INDEX.len() < 1800, "keep prefix terse");
        for feat in ["fq", "rg", "outline", "pk", "spill", "digest", "bus", "ask", "verify", "fuse"] {
            assert!(
                FROZEN_FEAT_INDEX.contains(&format!("- {feat}:")),
                "missing feat {feat}"
            );
        }
    }

    #[test]
    fn augments_description_preserving_base_prefix() {
        let out = augment_shell_description("Run a shell command.");
        assert!(out.starts_with("Run a shell command.

"));
        assert!(out.contains("zish feats"));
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
