//! Local Cohere Transcribe 2B / Nano speech-to-text CLI & warm Unix-socket daemon.
//!
//! Zero Python; matches `sonotxt`'s exact `cohere-transcribe-2-onnx-q4` pipeline.

mod engine;
mod features;
mod guard;
mod model;
mod onnx_loader;
#[cfg(cohere_rocm)]
mod rocm_engine;
mod tokenizer;
mod wav;

use std::io::BufRead;
use std::io::BufReader;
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

use crate::engine::AsrEngine;
use crate::engine::DeviceChoice;
use crate::model::ModelVariant;

const DEFAULT_IDLE_SECS: u64 = 900;
const DEFAULT_LIMIT_RATE: &str = "8M";

#[derive(Debug, Parser)]
#[command(
    name = "cohere-asr",
    version,
    about = "Local Cohere Transcribe 2B / Nano ONNX speech-to-text sidecar"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Option<Cmd>,

    /// WAV file path to transcribe when invoked directly (`cohere-asr <wav_path>`).
    wav: Option<PathBuf>,

    /// Language code (e.g. `en`, `fi`, `ja`, or `auto`).
    #[arg(long, env = "GAMB_ASR_LANG", default_value = "en")]
    lang: String,

    /// Model variant (`full` = 2B Q4, `nano` = 450M Q4).
    #[arg(long, value_enum, env = "GAMB_ASR_MODEL", default_value_t = ModelVariant::Full)]
    model: ModelVariant,

    /// Compute backend (`auto` prefers ROCm GPU, falls back to CPU ORT).
    #[arg(long, value_enum, env = "GAMB_ASR_DEVICE", default_value_t = DeviceChoice::Auto)]
    device: DeviceChoice,

    /// Transcribe in-process instead of connecting to the warm daemon socket.
    #[arg(long)]
    direct: bool,

    /// Print per-stage GPU timing breakdown to stderr (implies `--direct`).
    #[arg(long)]
    profile: bool,

    /// Override Unix domain socket path for the warm daemon.
    #[arg(long)]
    socket: Option<PathBuf>,
}

#[derive(Debug, Subcommand)]
enum Cmd {
    /// Run the warm Unix-socket daemon holding the loaded ONNX model.
    Serve {
        #[arg(long, value_enum, env = "GAMB_ASR_MODEL", default_value_t = ModelVariant::Full)]
        model: ModelVariant,
        #[arg(long, value_enum, env = "GAMB_ASR_DEVICE", default_value_t = DeviceChoice::Auto)]
        device: DeviceChoice,
        #[arg(long, default_value_t = DEFAULT_IDLE_SECS)]
        idle_secs: u64,
        #[arg(long)]
        socket: Option<PathBuf>,
    },
    /// Download and SHA-256 verify the ONNX model files (throttled single-stream).
    Download {
        #[arg(long, value_enum, env = "GAMB_ASR_MODEL", default_value_t = ModelVariant::Full)]
        model: ModelVariant,
        #[arg(long, default_value = DEFAULT_LIMIT_RATE)]
        limit_rate: String,
    },
}

#[derive(Debug, Serialize, Deserialize)]
struct Request {
    wav: String,
    #[serde(default)]
    lang: Option<String>,
}

#[derive(Debug, Serialize, Deserialize)]
struct Response {
    ok: bool,
    #[serde(default)]
    text: String,
    #[serde(default)]
    error: Option<String>,
}

fn default_socket_path(model: ModelVariant, device: DeviceChoice) -> PathBuf {
    let dir = std::env::var_os("XDG_RUNTIME_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(std::env::temp_dir);
    let tag = match model {
        ModelVariant::Full => "full",
        ModelVariant::Nano => "nano",
    };
    match device {
        DeviceChoice::Cpu => dir.join(format!("gamb-cohere-asr-{tag}-cpu.sock")),
        DeviceChoice::Auto | DeviceChoice::Gpu => dir.join(format!("gamb-cohere-asr-{tag}.sock")),
    }
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.cmd {
        Some(Cmd::Download { model, limit_rate }) => {
            let dir = model::download_model(model, &limit_rate)?;
            println!("{}", dir.display());
            Ok(())
        }
        Some(Cmd::Serve {
            model,
            device,
            idle_secs,
            socket,
        }) => {
            let sock = socket.unwrap_or_else(|| default_socket_path(model, device));
            serve(model, device, &sock, Duration::from_secs(idle_secs))
        }
        None => {
            let wav = cli
                .wav
                .context("usage: cohere-asr <wav_path> | serve | download")?;
            let lang = Some(cli.lang.as_str()).filter(|l| !l.trim().is_empty() && *l != "auto");
            if cli.direct || cli.profile {
                let dir = model::ensure_present(cli.model)?;
                let mut eng = AsrEngine::load_with_device(&dir, cli.device)?;
                eng.set_profile(cli.profile);
                let samples = wav::load_wav_16k_mono(&wav)?;
                let text = eng.transcribe(&samples, lang)?;
                println!("{text}");
                return Ok(());
            }
            let sock = cli
                .socket
                .unwrap_or_else(|| default_socket_path(cli.model, cli.device));
            let text = transcribe_via_daemon(cli.model, cli.device, &sock, &wav, lang)?;
            println!("{text}");
            Ok(())
        }
    }
}

fn transcribe_via_daemon(
    model: ModelVariant,
    device: DeviceChoice,
    sock: &Path,
    wav_path: &Path,
    lang: Option<&str>,
) -> Result<String> {
    // Fail fast if model weights haven't been downloaded yet.
    let _ = model::ensure_present(model)?;

    let mut stream = match UnixStream::connect(sock) {
        Ok(s) => s,
        Err(_) => {
            spawn_daemon(model, device, sock)?;
            wait_for_socket(sock, Duration::from_secs(90))?
        }
    };
    stream.set_read_timeout(Some(Duration::from_secs(120)))?;
    stream.set_write_timeout(Some(Duration::from_secs(10)))?;

    let req = Request {
        wav: wav_path.to_string_lossy().into_owned(),
        lang: lang.map(str::to_owned),
    };
    let mut line = serde_json::to_string(&req)?;
    line.push('\n');
    stream.write_all(line.as_bytes())?;
    stream.flush()?;

    let mut reader = BufReader::new(stream);
    let mut resp_line = String::new();
    reader.read_line(&mut resp_line)?;
    let resp: Response =
        serde_json::from_str(resp_line.trim()).context("parse cohere-asr daemon response")?;
    if !resp.ok {
        bail!(
            "{}",
            resp.error.unwrap_or_else(|| "cohere-asr daemon error".to_owned())
        );
    }
    Ok(resp.text)
}

fn spawn_daemon(model: ModelVariant, device: DeviceChoice, sock: &Path) -> Result<()> {
    use std::os::unix::process::CommandExt;

    let exe = std::env::current_exe().context("resolve cohere-asr binary path")?;
    let model_arg = match model {
        ModelVariant::Full => "full",
        ModelVariant::Nano => "nano",
    };
    let mut cmd = Command::new(exe);
    cmd.args([
        "serve",
        "--model",
        model_arg,
        "--device",
        device.as_str(),
        "--socket",
    ])
    .arg(sock)
    .stdin(Stdio::null())
    .stdout(Stdio::null())
    .stderr(Stdio::null());
    // Detach into its own session/process group so callers like gamb's
    // ProcessGroup::drop (killpg SIGKILL) do not kill the warm daemon.
    // SAFETY: `setsid` is async-signal-safe and the closure allocates nothing.
    unsafe {
        cmd.pre_exec(|| {
            libc::setsid();
            Ok(())
        });
    }
    cmd.spawn().context("spawn cohere-asr background daemon")?;
    Ok(())
}

fn wait_for_socket(sock: &Path, timeout: Duration) -> Result<UnixStream> {
    let deadline = Instant::now() + timeout;
    loop {
        if let Ok(stream) = UnixStream::connect(sock) {
            return Ok(stream);
        }
        if Instant::now() >= deadline {
            bail!(
                "timed out waiting for cohere-asr daemon socket {}",
                sock.display()
            );
        }
        std::thread::sleep(Duration::from_millis(150));
    }
}

fn serve(
    model: ModelVariant,
    device: DeviceChoice,
    sock: &Path,
    idle_timeout: Duration,
) -> Result<()> {
    let model_dir = model::ensure_present(model)?;
    let mut eng = AsrEngine::load_with_device(&model_dir, device)?;
    eprintln!(
        "cohere-asr: serving {} on backend={} at {}",
        model.slug(),
        eng.backend_name(),
        sock.display()
    );

    if sock.exists() {
        if UnixStream::connect(sock).is_ok() {
            bail!("cohere-asr daemon already running at {}", sock.display());
        }
        let _ = std::fs::remove_file(sock);
    }
    if let Some(parent) = sock.parent() {
        std::fs::create_dir_all(parent)?;
    }

    let listener =
        UnixListener::bind(sock).with_context(|| format!("bind {}", sock.display()))?;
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
                std::thread::sleep(Duration::from_millis(50));
            }
            Err(e) => {
                let _ = std::fs::remove_file(sock);
                return Err(e.into());
            }
        }
    }
}

fn handle_client(eng: &mut AsrEngine, mut stream: UnixStream) -> Result<()> {
    stream.set_nonblocking(false)?;
    stream.set_read_timeout(Some(Duration::from_secs(10)))?;
    let mut line = String::new();
    let mut reader = BufReader::new(stream.try_clone()?);
    reader.read_line(&mut line)?;

    let resp = match serde_json::from_str::<Request>(line.trim()) {
        Ok(req) => match wav::load_wav_16k_mono(Path::new(&req.wav))
            .and_then(|samples| eng.transcribe(&samples, req.lang.as_deref()))
        {
            Ok(text) => Response {
                ok: true,
                text,
                error: None,
            },
            Err(e) => Response {
                ok: false,
                text: String::new(),
                error: Some(format!("{e:#}")),
            },
        },
        Err(e) => Response {
            ok: false,
            text: String::new(),
            error: Some(format!("invalid request: {e}")),
        },
    };
    let mut out = serde_json::to_string(&resp)?;
    out.push('\n');
    stream.write_all(out.as_bytes())?;
    stream.flush()?;
    Ok(())
}
