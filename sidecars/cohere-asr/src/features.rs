//! Log-mel feature extraction matching `sonotxt/app/src/lib/asr/features.ts`
//! and `transformers`' `CohereAsrFeatureExtractor` (without dither).

use std::f64::consts::PI;

use anyhow::ensure;
use anyhow::Result;

pub const SAMPLE_RATE: usize = 16_000;
const N_FFT: usize = 512;
const WIN: usize = 400;
const HOP: usize = 160;
pub const N_MELS: usize = 128;
const N_BINS: usize = N_FFT / 2 + 1;
const PREEMPH: f32 = 0.97;
const LOG_GUARD: f64 = 5.960_464_477_539_063e-8; // 2^-24
const EPS: f64 = 1e-5;
const WIN_OFF: usize = (N_FFT - WIN) / 2;
const M: usize = N_FFT / 2; // 256
const LOG2M: usize = 8;

const CHUNK_S: usize = 35;
const OVERLAP_S: usize = 5;
const ENERGY_WIN: usize = 1_600;

/// Sparse row of the mel filterbank matrix.
#[derive(Debug, Clone)]
pub struct MelRow {
    lo: usize,
    w: Vec<f64>,
}

/// Precomputed FFT tables and sparse mel filterbank.
#[derive(Debug, Clone)]
pub struct MelExtractor {
    hann: [f64; N_FFT],
    bit_rev: [usize; M],
    cos_m: [f64; M / 2],
    sin_m: [f64; M / 2],
    cos_n: [f64; M + 1],
    sin_n: [f64; M + 1],
    mel: Vec<MelRow>,
}

impl MelExtractor {
    /// Construct an extractor from the raw `mel_filters.bin` bytes (`128 * 257 * 4`).
    pub fn from_bytes(raw: &[u8]) -> Result<Self> {
        let expected = N_MELS * N_BINS * 4;
        ensure!(
            raw.len() == expected,
            "invalid mel_filters.bin length: expected {expected}, got {}",
            raw.len()
        );
        let mut flat = Vec::with_capacity(N_MELS * N_BINS);
        for chunk in raw.chunks_exact(4) {
            flat.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }

        let mut mel = Vec::with_capacity(N_MELS);
        for m in 0..N_MELS {
            let row = &flat[m * N_BINS..(m + 1) * N_BINS];
            let mut lo = 0usize;
            let mut hi = N_BINS;
            while lo < N_BINS && row[lo] == 0.0 {
                lo += 1;
            }
            while hi > lo && row[hi - 1] == 0.0 {
                hi -= 1;
            }
            let w: Vec<f64> = row[lo..hi].iter().map(|&v| v as f64).collect();
            mel.push(MelRow { lo, w });
        }

        let mut hann = [0.0f64; N_FFT];
        for i in 0..WIN {
            hann[WIN_OFF + i] = 0.5 - 0.5 * (2.0 * PI * (i as f64) / ((WIN - 1) as f64)).cos();
        }

        let mut bit_rev = [0usize; M];
        for (i, slot) in bit_rev.iter_mut().enumerate() {
            let mut r = 0usize;
            for b in 0..LOG2M {
                r |= ((i >> b) & 1) << (LOG2M - 1 - b);
            }
            *slot = r;
        }

        let mut cos_m = [0.0f64; M / 2];
        let mut sin_m = [0.0f64; M / 2];
        for i in 0..(M / 2) {
            let angle = 2.0 * PI * (i as f64) / (M as f64);
            cos_m[i] = angle.cos();
            sin_m[i] = -angle.sin();
        }

        let mut cos_n = [0.0f64; M + 1];
        let mut sin_n = [0.0f64; M + 1];
        for k in 0..=M {
            let angle = 2.0 * PI * (k as f64) / (N_FFT as f64);
            cos_n[k] = angle.cos();
            sin_n[k] = -angle.sin();
        }

        Ok(Self {
            hann,
            bit_rev,
            cos_m,
            sin_m,
            cos_n,
            sin_n,
            mel,
        })
    }

    /// Compute normalized log-mel spectrogram `(data, frames)` with shape `[frames, 128]`.
    pub fn log_mel(&self, audio: &[f32]) -> Result<(Vec<f32>, usize)> {
        let t_len = audio.len();
        let frames = t_len / HOP;
        ensure!(frames >= 2, "audio too short ({t_len} samples)");

        let mut x = vec![0.0f32; t_len];
        x[0] = audio[0];
        for i in 1..t_len {
            x[i] = audio[i] - PREEMPH * audio[i - 1];
        }

        let mut out = vec![0.0f32; frames * N_MELS];
        let mut frame = [0.0f64; N_FFT];
        let mut re = [0.0f64; M];
        let mut im = [0.0f64; M];
        let mut power = [0.0f64; N_BINS];

        for f in 0..frames {
            frame.fill(0.0);
            let start = (f * HOP) as isize - (N_FFT as isize) / 2 + (WIN_OFF as isize);
            for k in 0..WIN {
                let idx = start + (k as isize);
                let sample = if idx >= 0 && (idx as usize) < t_len {
                    x[idx as usize] as f64
                } else {
                    0.0
                };
                frame[WIN_OFF + k] = sample * self.hann[WIN_OFF + k];
            }
            self.power_spectrum(&frame, &mut re, &mut im, &mut power);
            let o = f * N_MELS;
            for (m, row) in self.mel.iter().enumerate() {
                let mut s = 0.0f64;
                for (j, &w) in row.w.iter().enumerate() {
                    s += w * power[row.lo + j];
                }
                out[o + m] = (s + LOG_GUARD).ln() as f32;
            }
        }

        // Per-mel-bin normalization over time (unbiased std).
        let mut mean = [0.0f64; N_MELS];
        for f in 0..frames {
            let o = f * N_MELS;
            for m in 0..N_MELS {
                mean[m] += out[o + m] as f64;
            }
        }
        for v in &mut mean {
            *v /= frames as f64;
        }
        let mut sq = [0.0f64; N_MELS];
        for f in 0..frames {
            let o = f * N_MELS;
            for m in 0..N_MELS {
                let d = (out[o + m] as f64) - mean[m];
                sq[m] += d * d;
            }
        }
        let mut inv = [0.0f64; N_MELS];
        let denom = (frames - 1) as f64;
        for m in 0..N_MELS {
            inv[m] = 1.0 / ((sq[m] / denom).sqrt() + EPS);
        }
        for f in 0..frames {
            let o = f * N_MELS;
            for m in 0..N_MELS {
                out[o + m] = (((out[o + m] as f64) - mean[m]) * inv[m]) as f32;
            }
        }

        Ok((out, frames))
    }

    fn fft_m(&self, re: &mut [f64; M], im: &mut [f64; M]) {
        for i in 0..M {
            let j = self.bit_rev[i];
            if j > i {
                re.swap(i, j);
                im.swap(i, j);
            }
        }
        let mut size = 2usize;
        while size <= M {
            let half = size >> 1;
            let step = M / size;
            let mut start = 0usize;
            while start < M {
                let mut t = 0usize;
                for k in 0..half {
                    let c = self.cos_m[t];
                    let s = self.sin_m[t];
                    let a = start + k;
                    let b = a + half;
                    let tr = re[b] * c - im[b] * s;
                    let ti = re[b] * s + im[b] * c;
                    re[b] = re[a] - tr;
                    im[b] = im[a] - ti;
                    re[a] += tr;
                    im[a] += ti;
                    t += step;
                }
                start += size;
            }
            size <<= 1;
        }
    }

    fn power_spectrum(
        &self,
        frame: &[f64; N_FFT],
        re: &mut [f64; M],
        im: &mut [f64; M],
        power: &mut [f64; N_BINS],
    ) {
        for n in 0..M {
            re[n] = frame[2 * n];
            im[n] = frame[2 * n + 1];
        }
        self.fft_m(re, im);
        for k in 0..=M {
            let a = k % M;
            let b = (M - k) % M;
            let ar = re[a];
            let ai = im[a];
            let br = re[b];
            let bi = im[b];
            let er = (ar + br) * 0.5;
            let ei = (ai - bi) * 0.5;
            let or = (ai + bi) * 0.5;
            let oi = (br - ar) * 0.5;
            let c = self.cos_n[k];
            let s = self.sin_n[k];
            let xr = er + c * or - s * oi;
            let xi = ei + c * oi + s * or;
            power[k] = xr * xr + xi * xi;
        }
    }
}

/// Split long 16 kHz audio at the quietest 0.1 s window in the last 5 s of each 35 s chunk.
pub fn split_audio(audio: &[f32]) -> Vec<&[f32]> {
    let size = CHUNK_S * SAMPLE_RATE;
    let ctx = OVERLAP_S * SAMPLE_RATE;
    if audio.len() <= (CHUNK_S - OVERLAP_S) * SAMPLE_RATE {
        return vec![audio];
    }
    let mut chunks = Vec::new();
    let mut idx = 0usize;
    while idx < audio.len() {
        if idx + size >= audio.len() {
            chunks.push(&audio[idx..]);
            break;
        }
        let s = idx.max(idx + size - ctx);
        let e = audio.len().min(idx + size);
        let mut split = (s + e) / 2;
        if e - s > ENERGY_WIN {
            let mut best = f64::INFINITY;
            let mut i = s;
            while i < e - ENERGY_WIN {
                let mut en = 0.0f64;
                for &v in &audio[i..i + ENERGY_WIN] {
                    en += (v as f64) * (v as f64);
                }
                if en < best {
                    best = en;
                    split = i;
                }
                i += ENERGY_WIN;
            }
        }
        split = split.max(idx + 1).min(audio.len());
        chunks.push(&audio[idx..split]);
        idx = split;
    }
    chunks
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn log_mel_produces_expected_shape_and_finite_values() {
        let raw = include_bytes!("../assets/mel_filters.bin");
        let ext = MelExtractor::from_bytes(raw).unwrap();
        let audio: Vec<f32> = (0..16_000)
            .map(|i| ((i as f32) * 440.0 * 2.0 * std::f32::consts::PI / 16_000.0).sin() * 0.2)
            .collect();
        let (data, frames) = ext.log_mel(&audio).unwrap();
        assert_eq!(frames, 100);
        assert_eq!(data.len(), frames * N_MELS);
        assert!(data.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn split_audio_splits_long_recordings_at_quiet_window() {
        let mut audio = vec![0.5f32; 45 * SAMPLE_RATE];
        for s in &mut audio[(32 * SAMPLE_RATE)..(33 * SAMPLE_RATE)] {
            *s = 0.0;
        }
        let chunks = split_audio(&audio);
        assert_eq!(chunks.len(), 2);
        assert!(chunks[0].len() >= 30 * SAMPLE_RATE && chunks[0].len() <= 35 * SAMPLE_RATE);
    }
}
