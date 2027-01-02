//! Pure-Rust RIFF WAV decoder (PCM16 and IEEE float32) with mono downmix
//! and linear resampling to 16 kHz.

use anyhow::{bail, ensure, Context, Result};

/// Target sample rate expected by Cohere Transcribe.
pub const TARGET_SAMPLE_RATE: u32 = 16_000;

/// Load a WAV file from disk as mono `f32` samples at 16 kHz.
pub fn load_wav_16k_mono(path: &std::path::Path) -> Result<Vec<f32>> {
    let bytes = std::fs::read(path).with_context(|| format!("read WAV {}", path.display()))?;
    decode_wav_16k_mono(&bytes)
}

/// Decode RIFF WAV bytes as mono `f32` samples at 16 kHz.
pub fn decode_wav_16k_mono(bytes: &[u8]) -> Result<Vec<f32>> {
    ensure!(bytes.len() >= 12, "WAV file too short");
    ensure!(&bytes[0..4] == b"RIFF", "missing RIFF header");
    ensure!(&bytes[8..12] == b"WAVE", "missing WAVE header");

    let mut pos = 12usize;
    let mut audio_format: Option<u16> = None;
    let mut channels: u16 = 0;
    let mut sample_rate: u32 = 0;
    let mut bits_per_sample: u16 = 0;
    let mut data_slice: Option<&[u8]> = None;

    while pos + 8 <= bytes.len() {
        let chunk_id = &bytes[pos..pos + 4];
        let chunk_size = u32::from_le_bytes([
            bytes[pos + 4],
            bytes[pos + 5],
            bytes[pos + 6],
            bytes[pos + 7],
        ]) as usize;
        pos += 8;
        let end = pos.saturating_add(chunk_size).min(bytes.len());
        let chunk = &bytes[pos..end];

        if chunk_id == b"fmt " {
            ensure!(chunk.len() >= 16, "truncated WAV fmt chunk");
            let mut fmt = u16::from_le_bytes([chunk[0], chunk[1]]);
            channels = u16::from_le_bytes([chunk[2], chunk[3]]);
            sample_rate = u32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
            bits_per_sample = u16::from_le_bytes([chunk[14], chunk[15]]);
            // WAVE_FORMAT_EXTENSIBLE (0xFFFE) embeds the subformat GUID at offset 24.
            if fmt == 0xFFFE && chunk.len() >= 26 {
                fmt = u16::from_le_bytes([chunk[24], chunk[25]]);
            }
            audio_format = Some(fmt);
        } else if chunk_id == b"data" {
            // Live streaming recorders (pw-record, parecord, ffmpeg) write 0,
            // 0x7FFF_FFFF, or 0xFFFF_FFFF as the data chunk size until stopped.
            data_slice = if matches!(chunk_size, 0 | 0x7FFF_FFFF | 0xFFFF_FFFF) {
                Some(&bytes[pos..])
            } else {
                Some(chunk)
            };
            break;
        }

        // Chunks are word-aligned (padded to even byte boundary).
        pos = end + (chunk_size & 1);
    }

    let fmt = audio_format.context("WAV missing fmt chunk")?;
    let data = data_slice.context("WAV missing data chunk")?;
    ensure!(channels > 0, "WAV has 0 channels");
    ensure!(sample_rate > 0, "WAV has 0 sample rate");

    let mono = match (fmt, bits_per_sample) {
        (1, 16) => decode_pcm16_mono(data, channels as usize),
        (3, 32) => decode_f32_mono(data, channels as usize),
        (f, b) => bail!("unsupported WAV format={f} bits_per_sample={b} (expected PCM16 or f32)"),
    };

    if sample_rate == TARGET_SAMPLE_RATE {
        Ok(mono)
    } else {
        Ok(resample_linear(&mono, sample_rate, TARGET_SAMPLE_RATE))
    }
}

fn decode_pcm16_mono(data: &[u8], channels: usize) -> Vec<f32> {
    let frame_bytes = channels * 2;
    let frames = data.len() / frame_bytes;
    let inv_ch = 1.0f32 / (channels as f32);
    let mut out = Vec::with_capacity(frames);
    for f in 0..frames {
        let mut sum = 0.0f32;
        for c in 0..channels {
            let off = f * frame_bytes + c * 2;
            let sample = i16::from_le_bytes([data[off], data[off + 1]]);
            sum += (sample as f32) / 32768.0;
        }
        out.push(sum * inv_ch);
    }
    out
}

fn decode_f32_mono(data: &[u8], channels: usize) -> Vec<f32> {
    let frame_bytes = channels * 4;
    let frames = data.len() / frame_bytes;
    let inv_ch = 1.0f32 / (channels as f32);
    let mut out = Vec::with_capacity(frames);
    for f in 0..frames {
        let mut sum = 0.0f32;
        for c in 0..channels {
            let off = f * frame_bytes + c * 4;
            let sample = f32::from_le_bytes([data[off], data[off + 1], data[off + 2], data[off + 3]]);
            sum += sample;
        }
        out.push(sum * inv_ch);
    }
    out
}

fn resample_linear(samples: &[f32], from_rate: u32, to_rate: u32) -> Vec<f32> {
    if samples.is_empty() || from_rate == to_rate {
        return samples.to_vec();
    }
    let ratio = (from_rate as f64) / (to_rate as f64);
    let out_len = ((samples.len() as f64) / ratio).round() as usize;
    let mut out = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let src = (i as f64) * ratio;
        let idx = src.floor() as usize;
        let frac = (src - idx as f64) as f32;
        let s0 = samples[idx.min(samples.len() - 1)];
        let s1 = samples[(idx + 1).min(samples.len() - 1)];
        out.push(s0 + (s1 - s0) * frac);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_pcm16_wav(sample_rate: u32, channels: u16, samples: &[i16]) -> Vec<u8> {
        let data_bytes = (samples.len() * 2) as u32;
        let byte_rate = sample_rate * (channels as u32) * 2;
        let block_align = channels * 2;
        let mut buf = Vec::with_capacity(44 + samples.len() * 2);
        buf.extend_from_slice(b"RIFF");
        buf.extend_from_slice(&(36 + data_bytes).to_le_bytes());
        buf.extend_from_slice(b"WAVE");
        buf.extend_from_slice(b"fmt ");
        buf.extend_from_slice(&16u32.to_le_bytes());
        buf.extend_from_slice(&1u16.to_le_bytes()); // PCM
        buf.extend_from_slice(&channels.to_le_bytes());
        buf.extend_from_slice(&sample_rate.to_le_bytes());
        buf.extend_from_slice(&byte_rate.to_le_bytes());
        buf.extend_from_slice(&block_align.to_le_bytes());
        buf.extend_from_slice(&16u16.to_le_bytes());
        buf.extend_from_slice(b"data");
        buf.extend_from_slice(&data_bytes.to_le_bytes());
        for s in samples {
            buf.extend_from_slice(&s.to_le_bytes());
        }
        buf
    }

    #[test]
    fn decodes_pcm16_stereo_and_resamples_to_16k() {
        // 48 kHz stereo: 48 frames -> 16 frames at 16 kHz.
        let mut samples = Vec::new();
        for _ in 0..48 {
            samples.push(16384i16);
            samples.push(0i16);
        }
        let wav = make_pcm16_wav(48_000, 2, &samples);
        let decoded = decode_wav_16k_mono(&wav).unwrap();
        assert_eq!(decoded.len(), 16);
        assert!((decoded[0] - 0.25).abs() < 1e-3);
    }

    #[test]
    fn decodes_streaming_wav_with_zero_data_size() {
        let samples = vec![8192i16; 32];
        for sentinel in [0u32, 0x7FFF_FFFF, 0xFFFF_FFFF] {
            let mut wav = make_pcm16_wav(16_000, 1, &samples);
            wav[40..44].copy_from_slice(&sentinel.to_le_bytes());
            // Append one dangling partial byte to confirm trailing partial frames are truncated safely.
            wav.push(0xAA);
            let decoded = decode_wav_16k_mono(&wav).unwrap();
            assert_eq!(decoded.len(), 32, "sentinel={sentinel:#x}");
            assert!((decoded[0] - 0.25).abs() < 1e-3, "sentinel={sentinel:#x}");
        }
    }
}
