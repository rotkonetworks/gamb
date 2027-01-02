//! Local realtime streaming `Soprano-1.1-80M` ROCm/HIP TTS CLI & warm daemon.
//!
//! Zero Python; streams raw 32 kHz mono `s16le` PCM over a `0600` Unix socket.

#[cfg(soprano_rocm)]
mod engine;
mod istft;
mod model;
mod safetensors;
mod tokenizer;

use std::io::BufRead;
use std::io::BufReader;
use std::io::Read;
use std::io::Write;
use std::os::unix::fs::PermissionsExt;
use std::os::unix::net::UnixListener;
use std::os::unix::net::UnixStream;
use std::path::Path;
use std::path::PathBuf;
use std::process::Command;
use std::process::Stdio;
use std::time::Duration;
use std::time::Instant;

use anyhow::bail;
use anyhow::Context;
use anyhow::Result;
use clap::Parser;
use clap::Subcommand;
use serde::Deserialize;
use serde::Serialize;

use crate::istft::SAMPLE_RATE;

const DEFAULT_IDLE_SECS: u64 = 900;
const DEFAULT_LIMIT_RATE: &str = "8M";

#[derive(Debug, Parser)]
#[command(
    name = "soprano-tts",
    version,
    about = "Realtime streaming Soprano-1.1-80M ROCm/HIP TTS sidecar for gamb"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Debug, Subcommand)]
enum Cmd {
    /// Download and verify `Soprano-1.1-80M` weights (throttled single-stream).
    Download {
        #[arg(long, default_value = DEFAULT_LIMIT_RATE)]
        limit_rate: String,
    },
    /// Run the warm streaming Unix-socket daemon holding weights in VRAM.
    Serve {
        #[arg(long, default_value_t = DEFAULT_IDLE_SECS)]
        idle_secs: u64,
        #[arg(long)]
        socket: Option<PathBuf>,
    },
    /// Synthesize speech and play via PipeWire, write WAV, or stream raw s16le PCM.
    Speak {
        /// Text to speak (or pass `--stdin`).
        #[arg(long)]
        text: Option<String>,
        /// Read text from stdin.
        #[arg(long)]
        stdin: bool,
        /// Write a 32 kHz mono PCM16 WAV file instead of playing audio.
        #[arg(long)]
        out: Option<PathBuf>,
        /// Stream raw 32 kHz mono `s16le` PCM to stdout.
        #[arg(long)]
        raw_stdout: bool,
        /// Streaming chunk size in audio tokens (1 = lowest TTFA).
        #[arg(long, default_value_t = 1)]
        chunk_size: usize,
        /// Sampling temperature (`0.0` = greedy).
        #[arg(long, default_value_t = 0.3)]
        temperature: f32,
        /// Run in-process instead of connecting to the warm daemon socket.
        #[arg(long)]
        direct: bool,
        /// Print TTFA and total duration to stderr.
        #[arg(long)]
        profile: bool,
        /// Override Unix domain socket path.
        #[arg(long)]
        socket: Option<PathBuf>,
    },
}

#[derive(Debug, Serialize, Deserialize)]
struct SpeakRequest {
    text: String,
    #[serde(default = "default_chunk_size")]
    chunk_size: usize,
    #[serde(default = "default_temperature")]
    temperature: f32,
}

fn default_chunk_size() -> usize {
    1
}

fn default_temperature() -> f32 {
    0.3
}

fn default_socket_path() -> PathBuf {
    let dir = std::env::var_os("XDG_RUNTIME_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(std::env::temp_dir);
    dir.join("gamb-soprano-tts.sock")
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.cmd {
        Cmd::Download { limit_rate } => {
            let dir = model::download_model(&limit_rate)?;
            println!("{}", dir.display());
            Ok(())
        }
        Cmd::Serve { idle_secs, socket } => {
            let sock = socket.unwrap_or_else(default_socket_path);
            serve(&sock, Duration::from_secs(idle_secs))
        }
        Cmd::Speak {
            text,
            stdin,
            out,
            raw_stdout,
            chunk_size,
            temperature,
            direct,
            profile,
            socket,
        } => {
            let input = if let Some(t) = text {
                t
            } else if stdin {
                let mut buf = String::new();
                std::io::stdin().read_to_string(&mut buf)?;
                buf
            } else {
                bail!("pass --text \"...\" or --stdin");
            };
            let trimmed = input.trim();
            if trimmed.is_empty() {
                return Ok(());
            }

            let t0 = Instant::now();
            let mut first_audio_ms: Option<f64> = None;
            let mut total_samples = 0usize;

            let mut wav_pcm: Vec<i16> = Vec::new();
            let mut player = if out.is_none() && !raw_stdout {
                Some(spawn_player()?)
            } else {
                None
            };
            let mut stdout = raw_stdout.then(std::io::stdout);

            let mut on_pcm_bytes = |bytes: &[u8]| -> Result<bool> {
                if first_audio_ms.is_none() {
                    first_audio_ms = Some(t0.elapsed().as_secs_f64() * 1e3);
                }
                total_samples += bytes.len() / 2;
                if let Some(ref mut out_stream) = stdout {
                    if out_stream.write_all(bytes).is_err() {
                        return Ok(false);
                    }
                    let _ = out_stream.flush();
                } else if let Some(ref mut p) = player {
                    if let Some(ref mut ps) = p.stdin {
                        if ps.write_all(bytes).is_err() {
                            return Ok(false);
                        }
                    }
                } else {
                    for chunk in bytes.chunks_exact(2) {
                        wav_pcm.push(i16::from_le_bytes([chunk[0], chunk[1]]));
                    }
                }
                Ok(true)
            };

            if direct {
                run_direct(trimmed, chunk_size, temperature, &mut on_pcm_bytes)?;
            } else {
                let sock = socket.unwrap_or_else(default_socket_path);
                let _ = model::ensure_present()?;
                let mut stream = match UnixStream::connect(&sock) {
                    Ok(s) => s,
                    Err(_) => {
                        spawn_daemon(&sock)?;
                        wait_for_socket(&sock, Duration::from_secs(60))?
                    }
                };
                stream.set_read_timeout(Some(Duration::from_secs(60)))?;
                stream.set_write_timeout(Some(Duration::from_secs(10)))?;
                let req = SpeakRequest {
                    text: trimmed.to_owned(),
                    chunk_size,
                    temperature,
                };
                let mut line = serde_json::to_string(&req)?;
                line.push('\n');
                stream.write_all(line.as_bytes())?;
                stream.flush()?;

                let mut buf = [0u8; 8192];
                let mut odd_byte: Option<u8> = None;
                loop {
                    let n = stream.read(&mut buf)?;
                    if n == 0 {
                        break;
                    }
                    let mut slice_buf = Vec::new();
                    let bytes: &[u8] = if let Some(prev) = odd_byte.take() {
                        slice_buf.push(prev);
                        slice_buf.extend_from_slice(&buf[..n]);
                        &slice_buf
                    } else {
                        &buf[..n]
                    };
                    let even_len = bytes.len() & !1;
                    if even_len < bytes.len() {
                        odd_byte = Some(bytes[even_len]);
                    }
                    if even_len > 0 && !on_pcm_bytes(&bytes[..even_len])? {
                        break;
                    }
                }
            }

            if let Some(mut p) = player {
                drop(p.stdin.take());
                let _ = p.wait();
            }
            if let Some(ref out_path) = out {
                write_wav_i16(out_path, &wav_pcm, SAMPLE_RATE)?;
            }
            if profile {
                let audio_secs = total_samples as f64 / SAMPLE_RATE as f64;
                eprintln!(
                    "soprano-tts profile: ttfa={:.1}ms total={:.1}ms audio={:.2}s ({:.1}x RT)",
                    first_audio_ms.unwrap_or(0.0),
                    t0.elapsed().as_secs_f64() * 1e3,
                    audio_secs,
                    if t0.elapsed().as_secs_f64() > 0.0 {
                        audio_secs / t0.elapsed().as_secs_f64()
                    } else {
                        0.0
                    }
                );
            }
            Ok(())
        }
    }
}

#[cfg(soprano_rocm)]
fn run_direct(
    text: &str,
    chunk_size: usize,
    temperature: f32,
    on_bytes: &mut impl FnMut(&[u8]) -> Result<bool>,
) -> Result<()> {
    let dir = model::ensure_present()?;
    let mut eng = engine::SopranoEngine::load(&dir)?;
    let params = engine::SynthParams {
        chunk_size,
        temperature,
        ..Default::default()
    };
    eng.synthesize_stream(text, &params, |pcm| {
        let bytes = i16_slice_as_le_bytes(pcm);
        on_bytes(&bytes)
    })
}

#[cfg(not(soprano_rocm))]
fn run_direct(
    _text: &str,
    _chunk_size: usize,
    _temperature: f32,
    _on_bytes: &mut impl FnMut(&[u8]) -> Result<bool>,
) -> Result<()> {
    bail!("soprano-tts was built without ROCm/HIP GPU support")
}

#[cfg(soprano_rocm)]
fn serve(sock: &Path, idle_timeout: Duration) -> Result<()> {
    let dir = model::ensure_present()?;
    let mut eng = engine::SopranoEngine::load(&dir)?;
    eprintln!("soprano-tts: serving Soprano-1.1-80M (rocm) at {}", sock.display());

    if sock.exists() {
        if UnixStream::connect(sock).is_ok() {
            bail!("soprano-tts daemon already running at {}", sock.display());
        }
        let _ = std::fs::remove_file(sock);
    }
    if let Some(parent) = sock.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let listener = UnixListener::bind(sock).with_context(|| format!("bind {}", sock.display()))?;
    std::fs::set_permissions(sock, std::fs::Permissions::from_mode(0o600)).ok();
    listener.set_nonblocking(true)?;

    let mut last_activity = Instant::now();
    loop {
        match listener.accept() {
            Ok((stream, _)) => {
                last_activity = Instant::now();
                let _ = handle_client(&mut eng, stream);
            }
            Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                if !idle_timeout.is_zero() && last_activity.elapsed() >= idle_timeout {
                    let _ = std::fs::remove_file(sock);
                    return Ok(());
                }
                std::thread::sleep(Duration::from_millis(20));
            }
            Err(e) => {
                let _ = std::fs::remove_file(sock);
                return Err(e.into());
            }
        }
    }
}

#[cfg(not(soprano_rocm))]
fn serve(_sock: &Path, _idle_timeout: Duration) -> Result<()> {
    bail!("soprano-tts was built without ROCm/HIP GPU support")
}

#[cfg(soprano_rocm)]
fn handle_client(eng: &mut engine::SopranoEngine, mut stream: UnixStream) -> Result<()> {
    stream.set_nonblocking(false)?;
    stream.set_read_timeout(Some(Duration::from_secs(5)))?;
    stream.set_write_timeout(Some(Duration::from_secs(10)))?;
    let mut line = String::new();
    let mut reader = BufReader::new(stream.try_clone()?);
    reader.read_line(&mut line)?;
    let req: SpeakRequest = serde_json::from_str(line.trim()).context("parse TTS request")?;
    let params = engine::SynthParams {
        chunk_size: req.chunk_size,
        temperature: req.temperature,
        ..Default::default()
    };
    eng.synthesize_stream(&req.text, &params, |pcm| {
        let bytes = i16_slice_as_le_bytes(pcm);
        match stream.write_all(&bytes) {
            Ok(()) => Ok(true),
            // Broken pipe means client barged in / canceled playback — stop GPU immediately.
            Err(_) => Ok(false),
        }
    })?;
    let _ = stream.flush();
    Ok(())
}

#[cfg(soprano_rocm)]
fn i16_slice_as_le_bytes(pcm: &[i16]) -> Vec<u8> {
    let mut out = Vec::with_capacity(pcm.len() * 2);
    for &s in pcm {
        out.extend_from_slice(&s.to_le_bytes());
    }
    out
}

fn spawn_daemon(sock: &Path) -> Result<()> {
    let exe = std::env::current_exe().context("resolve soprano-tts binary path")?;
    Command::new(exe)
        .args(["serve", "--socket"])
        .arg(sock)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .context("spawn soprano-tts background daemon")?;
    Ok(())
}

fn wait_for_socket(sock: &Path, timeout: Duration) -> Result<UnixStream> {
    let deadline = Instant::now() + timeout;
    loop {
        if let Ok(stream) = UnixStream::connect(sock) {
            return Ok(stream);
        }
        if Instant::now() >= deadline {
            bail!("timed out waiting for soprano-tts daemon {}", sock.display());
        }
        std::thread::sleep(Duration::from_millis(80));
    }
}

fn spawn_player() -> Result<std::process::Child> {
    if let Ok(child) = Command::new("pw-play")
        .args(["--raw", "--rate", "32000", "--channels", "1", "--format", "s16", "-"])
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
    {
        return Ok(child);
    }
    Command::new("paplay")
        .args(["--raw", "--rate=32000", "--channels=1", "--format=s16le"])
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .context("neither pw-play nor paplay found for audio playback")
}

fn write_wav_i16(path: &Path, samples: &[i16], sample_rate: u32) -> Result<()> {
    let data_bytes = (samples.len() * 2) as u32;
    let riff_size = 36 + data_bytes;
    let mut f = std::fs::File::create(path)?;
    f.write_all(b"RIFF")?;
    f.write_all(&riff_size.to_le_bytes())?;
    f.write_all(b"WAVE")?;
    f.write_all(b"fmt ")?;
    f.write_all(&16u32.to_le_bytes())?;
    f.write_all(&1u16.to_le_bytes())?; // PCM
    f.write_all(&1u16.to_le_bytes())?; // mono
    f.write_all(&sample_rate.to_le_bytes())?;
    f.write_all(&(sample_rate * 2).to_le_bytes())?; // byte rate
    f.write_all(&2u16.to_le_bytes())?; // block align
    f.write_all(&16u16.to_le_bytes())?; // bits per sample
    f.write_all(b"data")?;
    f.write_all(&data_bytes.to_le_bytes())?;
    for &s in samples {
        f.write_all(&s.to_le_bytes())?;
    }
    Ok(())
}
