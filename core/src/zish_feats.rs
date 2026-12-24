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
- jevx: typed decisions from Jev model (yes/no, choice, score)
- web: web fetch helper
- mcpc: call one MCP tool once and print its result object"#;

/// Append [`FROZEN_FEAT_INDEX`] to a shell tool description for `zish` mode.
pub fn augment_shell_description(base: &str) -> String {
    format!("{base}

{FROZEN_FEAT_INDEX}")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frozen_index_stays_compact_and_includes_core_feats() {
        assert!(FROZEN_FEAT_INDEX.len() < 1800, "keep prefix terse");
        for feat in ["fq", "rg", "outline", "pk", "spill", "digest", "bus", "ask", "verify"] {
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
}
