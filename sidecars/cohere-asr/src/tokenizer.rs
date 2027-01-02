//! Decode-only tokenizer matching `sonotxt/app/src/lib/asr/tokenizer.ts`.

use std::collections::HashMap;
use std::collections::HashSet;

use anyhow::Context;
use anyhow::Result;
use serde::Deserialize;

#[derive(Deserialize)]
struct TokenizerJson {
    vocab: Vec<String>,
    special: Vec<usize>,
    ids: HashMap<String, i64>,
}

/// Minimal decode-only tokenizer for Cohere Transcribe 2B / Nano.
#[derive(Debug, Clone)]
pub struct Tokenizer {
    vocab: Vec<String>,
    special: HashSet<i64>,
    ids: HashMap<String, i64>,
}

impl Tokenizer {
    /// Load tokenizer data from JSON text.
    pub fn from_json(raw: &str) -> Result<Self> {
        let parsed: TokenizerJson =
            serde_json::from_str(raw).context("parse Cohere ASR tokenizer.json")?;
        Ok(Self {
            vocab: parsed.vocab,
            special: parsed.special.into_iter().map(|i| i as i64).collect(),
            ids: parsed.ids,
        })
    }

    /// Look up a special/vocabulary token ID.
    pub fn id(&self, token: &str) -> Result<i64> {
        self.ids
            .get(token)
            .copied()
            .with_context(|| format!("unknown tokenizer token `{token}`"))
    }

    /// Extract a leading language token `<|xx|>` if present and marked special.
    pub fn extract_language<'a>(&self, out: &'a [i64]) -> (Option<String>, &'a [i64]) {
        let Some(&first) = out.first() else {
            return (None, out);
        };
        if !self.special.contains(&first) {
            return (None, out);
        }
        let Some(tok) = usize::try_from(first).ok().and_then(|i| self.vocab.get(i)) else {
            return (None, out);
        };
        if let Some(inner) = tok.strip_prefix("<|").and_then(|s| s.strip_suffix("|>")) {
            if (2..=3).contains(&inner.len()) && inner.bytes().all(|b| b.is_ascii_lowercase()) {
                return (Some(inner.to_owned()), &out[1..]);
            }
        }
        (None, out)
    }

    /// Decode token IDs into UTF-8 text (skipping special tokens and decoding `<0xXX>` bytes).
    pub fn decode(&self, tokens: &[i64]) -> String {
        let mut bytes = Vec::new();
        for &t in tokens {
            if self.special.contains(&t) {
                continue;
            }
            let Some(piece) = usize::try_from(t).ok().and_then(|i| self.vocab.get(i)) else {
                continue;
            };
            if piece.is_empty() {
                continue;
            }
            if let Some(hex) = piece.strip_prefix("<0x").and_then(|s| s.strip_suffix('>')) {
                if hex.len() == 2 {
                    if let Ok(b) = u8::from_str_radix(hex, 16) {
                        bytes.push(b);
                        continue;
                    }
                }
            }
            bytes.extend_from_slice(piece.replace('▁', " ").as_bytes());
        }
        let text = String::from_utf8_lossy(&bytes);
        text.strip_prefix(' ').unwrap_or(&text).to_owned()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loads_embedded_tokenizer_and_decodes_byte_fallback() {
        let tok = Tokenizer::from_json(include_str!("../assets/tokenizer.json")).unwrap();
        assert!(tok.id("<|startofcontext|>").is_ok());
        assert!(tok.id("<|startoftranscript|>").is_ok());
        assert!(tok.id("<|pnc|>").is_ok());
        assert!(tok.id("<|verbatim|>").is_ok());
        assert!(tok.id("<|clean|>").is_ok());
        assert!(tok.id("<|en|>").is_ok());

        let mini = Tokenizer::from_json(
            r#"{
                "vocab": ["<|en|>", "▁hello", "<0x21>"],
                "special": [0],
                "ids": {"<|en|>": 0}
            }"#,
        )
        .unwrap();
        let (lang, rest) = mini.extract_language(&[0, 1, 2]);
        assert_eq!(lang.as_deref(), Some("en"));
        assert_eq!(mini.decode(rest), "hello!");
    }
}
