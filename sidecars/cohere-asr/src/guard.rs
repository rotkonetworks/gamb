//! Repetition & silence guards matching `sonotxt/app/src/lib/asr/guard.ts`.

use anyhow::Result;

use crate::features::SAMPLE_RATE;

const ENERGY_WIN: usize = 1_600;
const SILENT_PEAK: f32 = 1e-3;
const MIN_HALF_S: usize = 4;
const MAX_SPLITS: usize = 2;

/// Repetition detection thresholds.
#[derive(Debug, Clone, Copy)]
pub struct RepeatBar {
    pub max_block: usize,
    pub copies: usize,
    pub min_tokens: usize,
    pub max_tokens: usize,
    pub min_copies: usize,
}

pub const STOP_BAR: RepeatBar = RepeatBar {
    max_block: 128,
    copies: 8,
    min_tokens: 64,
    max_tokens: 192,
    min_copies: 4,
};

pub const TRIM_BAR: RepeatBar = RepeatBar {
    max_block: 256,
    copies: 3,
    min_tokens: 32,
    max_tokens: 768,
    min_copies: 3,
};

/// Result of transcribing a single audio chunk.
#[derive(Debug, Clone, Default)]
pub struct ChunkResult {
    pub text: String,
    pub language: Option<String>,
    pub capped: bool,
    pub looped: bool,
}

/// Length of the repeating block at the end of `ids`, or `0`.
pub fn repeating_tail(ids: &[i64], bar: RepeatBar) -> usize {
    let n = ids.len();
    for block in 1..=bar.max_block {
        let span0 = (bar.copies * block).max(bar.min_tokens).min(bar.max_tokens);
        let copies = bar.min_copies.max(span0.div_ceil(block));
        let span = block * copies;
        if span > n {
            continue;
        }
        let mut periodic = true;
        for i in ((n - span + block)..n).rev() {
            if ids[i] != ids[i - block] {
                periodic = false;
                break;
            }
        }
        if periodic {
            return block;
        }
    }
    0
}

/// Drop every copy of a repeating tail block except the first. Returns `true` if trimmed.
pub fn trim_tail(ids: &mut Vec<i64>, bar: RepeatBar) -> bool {
    let block = repeating_tail(ids, bar);
    if block == 0 {
        return false;
    }
    let mut n = ids.len();
    while n >= 2 * block {
        let mut same = true;
        for k in 1..=block {
            if ids[n - k] != ids[n - block - k] {
                same = false;
                break;
            }
        }
        if !same {
            break;
        }
        n -= block;
    }
    ids.truncate(n);
    true
}

/// Text-level backstop detecting a 1-4 word phrase repeated 5+ times in a row.
pub fn has_loop(text: &str) -> bool {
    let words: Vec<String> = text
        .to_lowercase()
        .split(|c: char| !c.is_alphanumeric() && c != '\'')
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .collect();
    if words.len() < 10 {
        return false;
    }
    for span in 1..=4 {
        if words.len() < span * 5 {
            continue;
        }
        let mut run = 1usize;
        let mut i = span;
        while i + span <= words.len() {
            if words[i..i + span] == words[i - span..i] {
                run += 1;
                if run >= 5 {
                    return true;
                }
                i += span;
            } else {
                run = 1;
                i += 1;
            }
        }
    }
    false
}

/// Quietest 0.1 s near the middle of `audio` (middle half, within 2 s of center).
pub fn quiet_middle(audio: &[f32]) -> usize {
    let n = audio.len();
    let mid = n / 2;
    let reach = (n / 4).min(2 * SAMPLE_RATE);
    let s = (n / 4).max(mid.saturating_sub(reach));
    let e = (n - n / 4).min(mid + reach);
    let mut best = f64::INFINITY;
    let mut cut = mid;
    let mut i = s;
    while i + ENERGY_WIN <= e {
        let mut en = 0.0f64;
        for &v in &audio[i..i + ENERGY_WIN] {
            en += (v as f64) * (v as f64);
        }
        if en < best {
            best = en;
            cut = i + ENERGY_WIN / 2;
        }
        i += ENERGY_WIN;
    }
    cut
}

/// Transcribe a chunk with silence skipping and loop/cap recursive splitting.
pub fn guarded_chunk<F>(
    transcribe: &mut F,
    audio: &[f32],
    language: Option<&str>,
    depth: usize,
) -> Result<ChunkResult>
where
    F: FnMut(&[f32], Option<&str>) -> Result<ChunkResult>,
{
    let peak = audio
        .iter()
        .fold(0.0f32, |acc, &v| acc.max(v.abs()));
    if peak < SILENT_PEAK {
        return Ok(ChunkResult::default());
    }
    let res = transcribe(audio, language)?;
    if !(res.capped || res.looped || has_loop(&res.text))
        || depth >= MAX_SPLITS
        || audio.len() < 2 * MIN_HALF_S * SAMPLE_RATE
    {
        return Ok(res);
    }

    let cut = quiet_middle(audio);
    let lang = language.or(res.language.as_deref());
    let a = guarded_chunk(transcribe, &audio[..cut], lang, depth + 1)?;
    let b = guarded_chunk(transcribe, &audio[cut..], lang, depth + 1)?;
    let sep = if matches!(lang, Some(l) if l.starts_with("zh") || l.starts_with("ja")) {
        ""
    } else {
        " "
    };
    let text = [a.text.as_str(), b.text.as_str()]
        .into_iter()
        .filter(|s| !s.is_empty())
        .collect::<Vec<_>>()
        .join(sep);
    Ok(ChunkResult {
        text,
        language: res.language.or(a.language).or(b.language),
        capped: false,
        looped: false,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trim_tail_removes_repeated_token_cycles() {
        let mut ids = vec![1i64, 2, 3];
        for _ in 0..40 {
            ids.push(7);
            ids.push(8);
        }
        assert!(trim_tail(&mut ids, STOP_BAR));
        assert_eq!(ids, vec![1, 2, 3, 7, 8]);
    }

    #[test]
    fn has_loop_detects_phrase_repetition() {
        assert!(has_loop("hello world hello world hello world hello world hello world"));
        assert!(!has_loop("this is a normal sentence with distinct words in it"));
    }

    #[test]
    fn guarded_chunk_skips_silence() {
        let silence = vec![0.0f32; SAMPLE_RATE];
        let mut called = false;
        let out = guarded_chunk(
            &mut |_, _| {
                called = true;
                Ok(ChunkResult::default())
            },
            &silence,
            Some("en"),
            0,
        )
        .unwrap();
        assert!(!called);
        assert!(out.text.is_empty());
    }
}
