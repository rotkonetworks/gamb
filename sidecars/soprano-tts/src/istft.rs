//! Exact ISTFT reconstruction matching `soprano/vocos/heads.py` & `spectral_ops.py`.
//!
//! Uses `n_fft = 2048`, `hop_length = 512`, periodic Hann window, `center = true`,
//! DC/Nyquist bin zeroing, and `mag = exp(mag).min(100.0)`.

use std::f64::consts::PI;

pub const N_FFT: usize = 2048;
pub const N_BINS: usize = N_FFT / 2 + 1; // 1025
pub const HOP: usize = 512;
pub const SAMPLE_RATE: u32 = 32_000;

/// Precomputed radix-2 IFFT tables and periodic Hann window.
pub struct Istft {
    bit_rev: [usize; N_FFT],
    tw_re: Vec<Vec<f64>>,
    tw_im: Vec<Vec<f64>>,
    window: [f32; N_FFT],
    window_sq: [f32; N_FFT],
}

impl Istft {
    /// Initialize tables for 2048-point `center=True` ISTFT.
    pub fn new() -> Self {
        let log2n = 11usize;
        let mut bit_rev = [0usize; N_FFT];
        for (i, slot) in bit_rev.iter_mut().enumerate() {
            let mut r = 0usize;
            for b in 0..log2n {
                r |= ((i >> b) & 1) << (log2n - 1 - b);
            }
            *slot = r;
        }

        let mut tw_re = Vec::with_capacity(log2n);
        let mut tw_im = Vec::with_capacity(log2n);
        for s in 1..=log2n {
            let m = 1usize << s;
            let half = m >> 1;
            let mut re = Vec::with_capacity(half);
            let mut im = Vec::with_capacity(half);
            for j in 0..half {
                // Inverse FFT: positive angle +2*pi*j/m
                let angle = 2.0 * PI * (j as f64) / (m as f64);
                re.push(angle.cos());
                im.push(angle.sin());
            }
            tw_re.push(re);
            tw_im.push(im);
        }

        // PyTorch `torch.hann_window(2048)` defaults to periodic=True.
        let mut window = [0.0f32; N_FFT];
        let mut window_sq = [0.0f32; N_FFT];
        for i in 0..N_FFT {
            let w = (0.5 * (1.0 - (2.0 * PI * (i as f64) / (N_FFT as f64)).cos())) as f32;
            window[i] = w;
            window_sq[i] = w * w;
        }

        Self {
            bit_rev,
            tw_re,
            tw_im,
            window,
            window_sq,
        }
    }

    /// Reconstruct time-domain audio from Vocos `head.out` buffer `[frames, 2050]`.
    pub fn synthesize(&self, head_out: &[f32], frames: usize) -> Vec<f32> {
        if frames == 0 {
            return Vec::new();
        }
        debug_assert_eq!(head_out.len(), frames * (N_FFT + 2));

        let full_len = (frames - 1) * HOP + N_FFT;
        let mut y = vec![0.0f32; full_len];
        let mut env = vec![0.0f32; full_len];
        let mut re = vec![0.0f64; N_FFT];
        let mut im = vec![0.0f64; N_FFT];

        for t in 0..frames {
            let row = &head_out[t * (N_FFT + 2)..(t + 1) * (N_FFT + 2)];
            let mag = &row[..N_BINS];
            let phase = &row[N_BINS..];

            // Build Hermitian-symmetric full spectrum, zeroing DC (0) and Nyquist (1024).
            re.fill(0.0);
            im.fill(0.0);
            for k in 1..(N_BINS - 1) {
                let m = (mag[k].exp()).min(100.0) as f64;
                let p = phase[k] as f64;
                let vr = m * p.cos();
                let vi = m * p.sin();
                re[k] = vr;
                im[k] = vi;
                re[N_FFT - k] = vr;
                im[N_FFT - k] = -vi;
            }

            self.ifft_in_place(&mut re, &mut im);

            let base = t * HOP;
            let inv_n = 1.0 / (N_FFT as f64);
            for i in 0..N_FFT {
                let sample = (re[i] * inv_n) as f32;
                y[base + i] += sample * self.window[i];
                env[base + i] += self.window_sq[i];
            }
        }

        let pad = N_FFT / 2; // 1024 (`center=True`)
        let out_len = full_len.saturating_sub(2 * pad);
        let mut out = Vec::with_capacity(out_len);
        for i in pad..(pad + out_len) {
            let e = env[i];
            out.push(if e > 1e-11 { y[i] / e } else { 0.0 });
        }
        out
    }

    fn ifft_in_place(&self, re: &mut [f64], im: &mut [f64]) {
        for i in 0..N_FFT {
            let j = self.bit_rev[i];
            if j > i {
                re.swap(i, j);
                im.swap(i, j);
            }
        }
        for (stage, (twr, twi)) in self.tw_re.iter().zip(self.tw_im.iter()).enumerate() {
            let half = 1usize << stage;
            let step = half << 1;
            let mut k = 0;
            while k < N_FFT {
                for j in 0..half {
                    let tr = twr[j] * re[k + j + half] - twi[j] * im[k + j + half];
                    let ti = twr[j] * im[k + j + half] + twi[j] * re[k + j + half];
                    let ur = re[k + j];
                    let ui = im[k + j];
                    re[k + j] = ur + tr;
                    im[k + j] = ui + ti;
                    re[k + j + half] = ur - tr;
                    im[k + j + half] = ui - ti;
                }
                k += step;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn istft_center_output_length_and_sine_energy() {
        let istft = Istft::new();
        let frames = 9usize; // L = 4*(3-1)+1
        let mut head = vec![0.0f32; frames * (N_FFT + 2)];
        // Put log-mag energy in bin 28 (~437.5 Hz at 32kHz / 2048).
        for t in 0..frames {
            let row = &mut head[t * (N_FFT + 2)..(t + 1) * (N_FFT + 2)];
            for k in 0..N_BINS {
                row[k] = -20.0;
            }
            row[28] = 4.0;
            // Phase advance per hop: 2*pi*k*hop/N_FFT = pi/2 * 28 = 0 mod 2pi.
            row[N_BINS + 28] = 0.0;
        }
        let pcm = istft.synthesize(&head, frames);
        assert_eq!(pcm.len(), (frames - 1) * HOP);
        let rms: f32 = (pcm.iter().map(|v| v * v).sum::<f32>() / pcm.len() as f32).sqrt();
        assert!(rms > 0.01, "expected audible sine energy, got rms={rms}");
    }
}
