//! Pure-Rust BPE tokenizer and text normalizer matching `Soprano-1.1-80M`.

use std::collections::HashMap;
use std::path::Path;

use anyhow::Context;
use anyhow::Result;
use serde::Deserialize;

pub const TOKEN_UNK: i32 = 0;
pub const TOKEN_TEXT: i32 = 1;
pub const TOKEN_START: i32 = 2;
pub const TOKEN_STOP: i32 = 3;

#[derive(Debug, Deserialize)]
struct TokenizerJson {
    model: ModelSection,
    #[serde(default)]
    added_tokens: Vec<AddedToken>,
}

#[derive(Debug, Deserialize)]
struct ModelSection {
    vocab: HashMap<String, i32>,
    #[serde(default)]
    merges: Vec<serde_json::Value>,
}

#[derive(Debug, Deserialize)]
struct AddedToken {
    id: i32,
    content: String,
}

/// Soprano BPE tokenizer with embedded text normalization.
pub struct SopranoTokenizer {
    vocab: HashMap<String, i32>,
    merges: HashMap<(String, String), usize>,
}

impl SopranoTokenizer {
    /// Load `tokenizer.json` from disk.
    pub fn load(path: &Path) -> Result<Self> {
        let raw = std::fs::read_to_string(path).with_context(|| format!("read {}", path.display()))?;
        Self::from_json(&raw)
    }

    /// Parse `tokenizer.json` from an in-memory string.
    pub fn from_json(raw: &str) -> Result<Self> {
        let parsed: TokenizerJson =
            serde_json::from_str(raw).context("parse soprano tokenizer.json")?;
        let mut vocab = parsed.model.vocab;
        for tok in parsed.added_tokens {
            vocab.entry(tok.content).or_insert(tok.id);
        }
        let mut merges = HashMap::with_capacity(parsed.model.merges.len());
        for (rank, entry) in parsed.model.merges.into_iter().enumerate() {
            match entry {
                serde_json::Value::String(s) => {
                    if let Some((a, b)) = s.split_once(' ') {
                        merges.insert((a.to_owned(), b.to_owned()), rank);
                    }
                }
                serde_json::Value::Array(arr) if arr.len() == 2 => {
                    if let (Some(a), Some(b)) = (arr[0].as_str(), arr[1].as_str()) {
                        merges.insert((a.to_owned(), b.to_owned()), rank);
                    }
                }
                _ => {}
            }
        }
        Ok(Self { vocab, merges })
    }

    /// Normalize and encode a single sentence as `[STOP][TEXT]{cleaned}[START]`.
    pub fn encode_prompt(&self, text: &str) -> Vec<i32> {
        let cleaned = clean_text(text);
        let mut ids = Vec::with_capacity(cleaned.len() + 4);
        ids.push(TOKEN_STOP);
        ids.push(TOKEN_TEXT);

        for piece in pre_tokenize(&cleaned) {
            for sym in self.apply_bpe(&piece) {
                let id = self.vocab.get(&sym).copied().unwrap_or(TOKEN_UNK);
                ids.push(id);
            }
        }

        ids.push(TOKEN_START);
        ids
    }

    fn apply_bpe(&self, piece: &str) -> Vec<String> {
        let mut syms: Vec<String> = piece.chars().map(|c| c.to_string()).collect();
        if syms.len() <= 1 || self.merges.is_empty() {
            return syms;
        }
        loop {
            let mut best: Option<(usize, usize)> = None;
            for i in 0..syms.len() - 1 {
                if let Some(&rank) = self.merges.get(&(syms[i].clone(), syms[i + 1].clone())) {
                    if best.is_none_or(|(br, _)| rank < br) {
                        best = Some((rank, i));
                    }
                }
            }
            let Some((_, idx)) = best else { break };
            let merged = format!("{}{}", syms[idx], syms[idx + 1]);
            syms[idx] = merged;
            syms.remove(idx + 1);
            if syms.len() <= 1 {
                break;
            }
        }
        syms
    }
}

/// Split input text into sentence-sized chunks suitable for Soprano streaming.
pub fn split_sentences(text: &str) -> Vec<String> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::new();
    let mut cur = String::new();
    let chars: Vec<char> = trimmed.chars().collect();
    for i in 0..chars.len() {
        let ch = chars[i];
        cur.push(ch);
        let is_end = matches!(ch, '.' | '!' | '?' | '\n');
        let followed_by_space = i + 1 == chars.len() || chars[i + 1].is_whitespace();
        if is_end && followed_by_space {
            let s = cur.trim();
            if !s.is_empty() {
                out.push(s.to_owned());
            }
            cur.clear();
        }
    }
    let tail = cur.trim();
    if !tail.is_empty() {
        out.push(tail.to_owned());
    }
    out
}

/// Normalize text for Soprano: expand common abbreviations/numbers, lowercase, collapse whitespace.
pub fn clean_text(raw: &str) -> String {
    let mut s = String::with_capacity(raw.len());
    // Expand cased abbreviations first.
    let mut words = Vec::new();
    for tok in raw.split_whitespace() {
        let expanded = expand_cased_token(tok);
        words.push(expanded);
    }
    let joined = words.join(" ");
    for ch in joined.chars() {
        let mapped = match ch {
            '\u{2018}' | '\u{2019}' => '\'',
            '\u{201c}' | '\u{201d}' => '"',
            '\u{2013}' | '\u{2014}' => '-',
            '\u{2026}' => '.',
            c if c.is_ascii() => c.to_ascii_lowercase(),
            'é' | 'è' | 'ê' | 'ë' => 'e',
            'á' | 'à' | 'â' | 'ä' => 'a',
            'í' | 'ì' | 'î' | 'ï' => 'i',
            'ó' | 'ò' | 'ô' | 'ö' => 'o',
            'ú' | 'ù' | 'û' | 'ü' => 'u',
            'ñ' => 'n',
            'ç' => 'c',
            _ => ' ',
        };
        s.push(mapped);
    }

    // Expand integer tokens into words for natural speech.
    let mut norm_words = Vec::new();
    for tok in s.split_whitespace() {
        let expanded = expand_lower_abbr(tok);
        if expanded != tok {
            norm_words.push(expanded.to_owned());
            continue;
        }
        let trimmed = tok.trim_end_matches(|c: char| matches!(c, '.' | ',' | '!' | '?' | ';' | ':'));
        let punct = &tok[trimmed.len()..];
        if !trimmed.is_empty() && trimmed.bytes().all(|b| b.is_ascii_digit()) {
            if let Ok(n) = trimmed.parse::<u32>() {
                if n <= 9999 {
                    norm_words.push(format!("{}{punct}", number_to_words(n)));
                    continue;
                }
            }
        }
        norm_words.push(tok.to_owned());
    }

    let mut out = norm_words.join(" ");
    if !out.is_empty()
        && !out.ends_with('.')
        && !out.ends_with('!')
        && !out.ends_with('?')
    {
        out.push('.');
    }
    out
}

fn expand_cased_token(tok: &str) -> String {
    let trimmed = tok.trim_end_matches(|c: char| matches!(c, '.' | ',' | '!' | '?' | ';' | ':'));
    let punct = &tok[trimmed.len()..];
    let rep = match trimmed {
        "API" => "a p i",
        "APIs" => "a p i's",
        "CLI" => "c l i",
        "CLIs" => "c l i's",
        "CPU" => "c p u",
        "CPUs" => "c p u's",
        "GPU" => "g p u",
        "GPUs" => "g p u's",
        "LLM" => "l l m",
        "TTS" => "t t s",
        "ASR" => "a s r",
        "STT" => "s t t",
        "TUI" => "t u i",
        "VRAM" => "v ram",
        "Hz" => "hertz",
        "kHz" => "kilohertz",
        "KB" => "kilobyte",
        "KBs" => "kilobytes",
        "MB" => "megabyte",
        "MBs" => "megabytes",
        "GB" => "gigabyte",
        "GBs" => "gigabytes",
        "TB" => "terabyte",
        "TBs" => "terabytes",
        "ms" => "milliseconds",
        _ => return tok.to_owned(),
    };
    format!("{rep}{punct}")
}

fn expand_lower_abbr(tok: &str) -> &str {
    match tok {
        "mr." => "mister",
        "mrs." => "misess",
        "ms." => "miss",
        "dr." => "doctor",
        "st." => "saint",
        "etc." => "et cetera",
        _ => tok,
    }
}

fn number_to_words(n: u32) -> String {
    const ONES: &[&str] = &[
        "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
        "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen",
        "eighteen", "nineteen",
    ];
    const TENS: &[&str] = &[
        "", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety",
    ];
    if n < 20 {
        return ONES[n as usize].to_owned();
    }
    if n < 100 {
        let t = (n / 10) as usize;
        let o = n % 10;
        if o == 0 {
            return TENS[t].to_owned();
        }
        return format!("{} {}", TENS[t], ONES[o as usize]);
    }
    if n < 1000 {
        let h = n / 100;
        let r = n % 100;
        if r == 0 {
            return format!("{} hundred", ONES[h as usize]);
        }
        return format!("{} hundred {}", ONES[h as usize], number_to_words(r));
    }
    let th = n / 1000;
    let r = n % 1000;
    if r == 0 {
        return format!("{} thousand", ONES[th as usize]);
    }
    format!("{} thousand {}", ONES[th as usize], number_to_words(r))
}

/// Match `Digits(individual_digits=True)` followed by `Split(\s+|\w+|[^\w\s]+, Isolated)`.
fn pre_tokenize(text: &str) -> Vec<String> {
    let mut pieces = Vec::new();
    let chars: Vec<char> = text.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        let ch = chars[i];
        if ch.is_ascii_digit() {
            pieces.push(ch.to_string());
            i += 1;
        } else if ch.is_whitespace() {
            let start = i;
            while i < chars.len() && chars[i].is_whitespace() {
                i += 1;
            }
            pieces.push(chars[start..i].iter().collect());
        } else if ch.is_alphanumeric() || ch == '_' {
            let start = i;
            while i < chars.len() && (chars[i].is_alphabetic() || chars[i] == '_') {
                i += 1;
            }
            pieces.push(chars[start..i].iter().collect());
        } else {
            let start = i;
            while i < chars.len()
                && !chars[i].is_whitespace()
                && !chars[i].is_alphanumeric()
                && chars[i] != '_'
            {
                i += 1;
            }
            pieces.push(chars[start..i].iter().collect());
        }
    }
    pieces
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clean_text_and_prompt_wrapping() {
        assert_eq!(clean_text("GPU runs in 12 ms"), "g p u runs in twelve milliseconds.");
        assert_eq!(clean_text("Hello world!"), "hello world!");
        let tok_json = r#"{
            "model": {
                "vocab": {"h": 10, "e": 11, "l": 12, "o": 13, "he": 20, " ": 21, ".": 22},
                "merges": ["h e"]
            },
            "added_tokens": [
                {"id": 0, "content": "[UNK]"},
                {"id": 1, "content": "[TEXT]"},
                {"id": 2, "content": "[START]"},
                {"id": 3, "content": "[STOP]"}
            ]
        }"#;
        let tok = SopranoTokenizer::from_json(tok_json).unwrap();
        let ids = tok.encode_prompt("Hello");
        assert_eq!(ids, vec![3, 1, 20, 12, 12, 13, 22, 2]);
    }

    #[test]
    fn sentence_splitting_keeps_punctuation() {
        let s = split_sentences("First sentence. Second one! Third?\nFourth");
        assert_eq!(s, vec!["First sentence.", "Second one!", "Third?", "Fourth"]);
    }
}
