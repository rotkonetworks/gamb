//! Voice input: record and transcribe with the commands the user configured
//! in `[runtime.voice]`.
//!
//! The CLI never touches the audio itself. `record` writes it to the file
//! named by `$GAMB_VOICE_FILE` (also exported as `$SAKANA_VOICE_FILE`), and
//! `transcribe` prints the text of that file. When `[runtime.voice]` is unset,
//! `gamb` auto-detects a local recorder (`pw-record`/`parecord`/`ffmpeg`) and
//! the bundled `cohere-asr` sidecar binary.

use std::future::Future;
use std::io::{PipeWriter, Write};
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::process::{ExitStatus, Output, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use sakanacode_core::project_config::load_runtime_section;
use sakanacode_core::transcript::new_session_id;
use serde::Deserialize;
use tokio::io::AsyncReadExt;
use tokio::process::{Child, Command};

use super::ui;

const FILE_VAR: &str = "GAMB_VOICE_FILE";
const LEGACY_FILE_VAR: &str = "SAKANA_VOICE_FILE";

const STOP_GRACE: Duration = Duration::from_secs(3);

const RECORDING_LIMIT: Duration = Duration::from_secs(10 * 60);

const TRANSCRIPT_GRACE: Duration = Duration::from_secs(1);

const PTT_HOLD_THRESHOLD: Duration = Duration::from_millis(280);
const MOUSE4_POLL_INTERVAL: Duration = Duration::from_millis(30);
const PREVIEW_INTERVAL: Duration = Duration::from_millis(650);
#[cfg(all(unix, not(test)))]
const PREVIEW_MIN_NEW_BYTES: u64 = 8_000;
#[cfg(all(unix, not(test)))]
const PREVIEW_TIMEOUT: Duration = Duration::from_secs(10);

const DETAIL_MAX_CHARS: usize = 200;

const DELETE_PASSES: usize = 3;
const DELETE_RETRY: Duration = Duration::from_millis(20);

/// The shell script around a command: `$0` is the command's config key, `$1`
/// the recording's directory, `$2` the command, which the script becomes.
///
/// A line on its stdin interrupts the command. The end of its stdin deletes
/// the recording and kills the process group.
const SUPERVISOR: &str = concat!(
    "exec 3<&0 </dev/null; ",
    "{ trap '' INT TERM; ",
    // Once. A second interrupt would end the clean-up of a recorder that
    // takes its time over the file, a Python `finally` for one.
    "while read -r line; do kill -INT 0; done; ",
    // Only the CLI holds the other end, so stdin ends however the CLI goes,
    // SIGKILL included. The commands are told to end a second before the
    // directory is emptied, so that they add nothing to it meanwhile.
    "kill -TERM 0; sleep 1; rm -rf -- \"$1\"; kill -KILL 0; ",
    "} <&3 3<&- >/dev/null 2>&1 & ",
    // No trap out here: an interrupt that arrives before the command is up
    // must end the script, not be lost with the microphone still on.
    //
    // Fd 9 holds the stderr pipe open until the last process has exited. A
    // shell in between can exit at the interrupt before the recorder has
    // finished the file, and the command may point its own stderr elsewhere.
    "exec 3<&-; exec sh -c \"$2\" \"$0\" 9>&2",
);

/// The `[runtime.voice]` section of the user's config.
#[derive(Clone, Debug, Deserialize)]
struct Commands {
    /// Records the microphone until interrupted.
    record: String,
    /// Prints the text of the recording.
    transcribe: String,
}

impl Commands {
    fn load(path: &Path) -> Result<Self, String> {
        let commands = load_runtime_section::<Self>(path, "voice").map_err(|e| {
            let e = e.to_string();
            let e: Vec<_> = e.lines().map(str::trim).collect();
            let e = e.join(" ");
            format!("· Voice input is off — {}: {}", path.display(), e.trim())
        })?;
        if let Some(c) = commands.filter(|c| !c.record.trim().is_empty() && !c.transcribe.trim().is_empty()) {
            return Ok(c);
        }
        #[cfg(not(test))]
        if let Some(auto) = detect_local_commands() {
            return Ok(auto);
        }
        Err(format!(
            "· Voice input is off — run `cohere-asr download` (and ensure `pw-record`, \
             `parecord`, or `ffmpeg` is installed), or set `record` and `transcribe` under \
             [runtime.voice] in {}",
            path.display()
        ))
    }
}

#[cfg(not(test))]
fn detect_local_commands() -> Option<Commands> {
    let record = find_on_path("pw-record")
        .map(|_| format!("pw-record --rate=16000 --channels=1 --format=s16 \"${FILE_VAR}\""))
        .or_else(|| {
            find_on_path("parecord").map(|_| {
                format!("parecord --rate=16000 --channels=1 --format=s16le --file-format=wav \"${FILE_VAR}\"")
            })
        })
        .or_else(|| {
            find_on_path("ffmpeg").map(|_| {
                format!("ffmpeg -loglevel error -y -f pulse -i default -ac 1 -ar 16000 \"${FILE_VAR}\"")
            })
        })?;
    let asr_bin = find_cohere_asr_bin()?;
    let escaped = asr_bin.to_string_lossy().replace('\'', "'\\''");
    Some(Commands {
        record,
        transcribe: format!("'{escaped}' \"${FILE_VAR}\""),
    })
}

#[cfg(not(test))]
fn find_cohere_asr_bin() -> Option<PathBuf> {
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            let sibling = dir.join("cohere-asr");
            if is_executable(&sibling) {
                return Some(sibling);
            }
        }
    }
    find_on_path("cohere-asr")
}

#[cfg(not(test))]
fn find_on_path(bin: &str) -> Option<PathBuf> {
    let path_var = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path_var) {
        let candidate = dir.join(bin);
        if is_executable(&candidate) {
            return Some(candidate);
        }
    }
    None
}

#[cfg(not(test))]
fn is_executable(path: &Path) -> bool {
    let Ok(meta) = std::fs::metadata(path) else {
        return false;
    };
    if !meta.is_file() {
        return false;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        meta.permissions().mode() & 0o111 != 0
    }
    #[cfg(not(unix))]
    {
        true
    }
}

/// How the voice trigger (Mouse4 / Ctrl+T) behaves.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum VoiceMode {
    /// Tap to toggle recording, or hold Mouse4 (>= 280 ms) for push-to-talk.
    Auto,
    /// Hold Mouse4 to record; releasing finishes and transcribes.
    #[default]
    Ptt,
    /// Press to start, press again to finish.
    Toggle,
}

impl VoiceMode {
    /// Short user-facing identifier for this voice mode.
    pub fn label(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Ptt => "ptt",
            Self::Toggle => "toggle",
        }
    }

    /// Brief behavior description for `/voice` notices.
    pub fn summary(self) -> &'static str {
        match self {
            Self::Auto => "tap=toggle, hold mouse4 >=280ms=PTT",
            Self::Ptt => "hold mouse4 to talk, release to finish",
            Self::Toggle => "press to start, press again to finish",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PttState {
    Toggle,
    AutoUndecided { started_at: Instant },
    HeldFinishOnRelease,
}

#[derive(Clone, Debug)]
pub enum Phase {
    Recording,
    Stopping { kill_at: Instant },
    Transcribing,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Progress {
    /// Preliminary live preview or PTT state changed; repaint the TUI.
    Preview,
    Transcribing,
    /// The dictation is over, with the transcript on one line or a notice
    /// that says what went wrong.
    Ended(Result<String, String>),
}

/// A dictation in progress. Dropping it kills whatever still runs and
/// deletes the recording.
pub struct Dictation {
    phase: Phase,
    ptt_state: PttState,
    #[cfg(all(unix, not(test)))]
    mouse4: Option<x11_mouse4::Mouse4Poller>,
    command_started: Instant,
    discard_at: Instant,
    transcribe: String,
    preview: Option<String>,
    preview_sock: Option<PathBuf>,
    #[cfg(all(unix, not(test)))]
    preview_lang: Option<String>,
    preview_task: Option<tokio::task::JoinHandle<(u64, Option<Option<String>>)>>,
    next_preview_at: Instant,
    #[cfg(all(unix, not(test)))]
    last_preview_bytes: u64,
    // In drop order: nothing writes to the directory once it is removed.
    running: Running,
    recording: Recording,
}

impl Drop for Dictation {
    fn drop(&mut self) {
        self.abort_preview();
    }
}

impl Dictation {
    /// Start recording with the commands in the user-level config at
    /// `user_config`, using [`VoiceMode::Ptt`].
    ///
    /// # Errors
    ///
    /// A notice for the user when voice input is unavailable or not set up,
    /// or the recorder cannot be started.
    #[allow(dead_code)]
    pub fn start(user_config: Option<&Path>) -> Result<Self, String> {
        Self::start_with_mode(user_config, VoiceMode::Ptt)
    }

    /// Start recording with the commands in the user-level config at
    /// `user_config` and the given [`VoiceMode`].
    ///
    /// # Errors
    ///
    /// A notice for the user when voice input is unavailable or not set up,
    /// or the recorder cannot be started.
    pub fn start_with_mode(user_config: Option<&Path>, mode: VoiceMode) -> Result<Self, String> {
        if cfg!(windows) {
            return Err("· Voice input is not available on Windows yet".to_string());
        }
        let path = user_config
            .ok_or("· Voice input is off — it needs $GAMB_HOME set to an absolute path")?;
        Self::record(Commands::load(path)?, mode)
    }

    fn record(commands: Commands, mode: VoiceMode) -> Result<Self, String> {
        let start = || {
            let recording = Recording::new()?;
            // The recorder may still be finishing the file when the shell
            // around it has exited, so its output gets as long as it does.
            let running = Running::spawn("record", &commands.record, &recording, STOP_GRACE)?;
            Ok((recording, running))
        };
        let (recording, running) =
            start().map_err(|e: std::io::Error| failed(format!("could not record: {e}")))?;
        let now = Instant::now();
        #[cfg(all(unix, not(test)))]
        let mouse4 = if mode == VoiceMode::Toggle {
            None
        } else {
            x11_mouse4::Mouse4Poller::open()
        };
        #[cfg(all(unix, not(test)))]
        let mouse4_down = mouse4.as_ref().is_some_and(x11_mouse4::Mouse4Poller::is_down);
        #[cfg(not(all(unix, not(test))))]
        let mouse4_down = false;
        let ptt_state = match mode {
            VoiceMode::Toggle => PttState::Toggle,
            VoiceMode::Auto if mouse4_down => PttState::AutoUndecided { started_at: now },
            VoiceMode::Ptt if mouse4_down => PttState::HeldFinishOnRelease,
            VoiceMode::Auto | VoiceMode::Ptt => PttState::Toggle,
        };
        #[cfg(not(test))]
        let (preview_sock, preview_lang) = {
            let sock = detect_preview_socket(&commands.transcribe);
            #[cfg(unix)]
            if let Some(ref sock_path) = sock {
                ensure_preview_daemon_warming(sock_path, &commands.transcribe);
            }
            let lang = sock.as_ref().and_then(|_| detect_preview_lang());
            (sock, lang)
        };
        #[cfg(test)]
        let preview_sock = None;
        Ok(Self {
            phase: Phase::Recording,
            ptt_state,
            #[cfg(all(unix, not(test)))]
            mouse4,
            command_started: now,
            discard_at: now + RECORDING_LIMIT,
            transcribe: commands.transcribe,
            preview: None,
            preview_sock,
            #[cfg(all(unix, not(test)))]
            preview_lang,
            preview_task: None,
            next_preview_at: now + PREVIEW_INTERVAL,
            #[cfg(all(unix, not(test)))]
            last_preview_bytes: 0,
            running,
            recording,
        })
    }

    /// What the dictation is doing now.
    pub fn phase(&self) -> &Phase {
        &self.phase
    }

    /// Latest preliminary live transcript while recording/transcribing.
    pub fn preview(&self) -> Option<&str> {
        self.preview.as_deref()
    }

    /// Whether dictation is currently active in hold-to-talk mode.
    pub fn is_ptt_held(&self) -> bool {
        matches!(self.ptt_state, PttState::HeldFinishOnRelease)
    }

    /// How long the current command has been running.
    pub fn elapsed(&self) -> Duration {
        self.command_started.elapsed()
    }

    /// Whether the recorder has begun to write the recording. What is said
    /// before that may be lost.
    pub fn has_begun(&self) -> bool {
        self.recording.has_begun()
    }

    /// Ask the recorder to stop, so that its recording is transcribed. Does
    /// nothing outside [`Phase::Recording`].
    pub fn finish(&mut self) {
        if matches!(self.phase, Phase::Recording) {
            self.abort_preview();
            self.running.interrupt();
            self.phase = Phase::Stopping {
                kill_at: Instant::now() + STOP_GRACE,
            };
        }
    }

    fn abort_preview(&mut self) {
        if let Some(handle) = self.preview_task.take() {
            handle.abort();
        }
    }

    fn has_mouse4(&self) -> bool {
        #[cfg(all(unix, not(test)))]
        {
            self.mouse4.is_some()
        }
        #[cfg(not(all(unix, not(test))))]
        {
            false
        }
    }

    fn mouse4_is_down(&self) -> Option<bool> {
        #[cfg(all(unix, not(test)))]
        {
            self.mouse4.as_ref().map(x11_mouse4::Mouse4Poller::is_down)
        }
        #[cfg(not(all(unix, not(test))))]
        {
            None
        }
    }

    fn poll_mouse4(&mut self) -> Option<Progress> {
        let down = self.mouse4_is_down()?;
        match self.ptt_state {
            PttState::Toggle => None,
            PttState::AutoUndecided { started_at } => {
                if !down {
                    if started_at.elapsed() < PTT_HOLD_THRESHOLD {
                        self.ptt_state = PttState::Toggle;
                    } else {
                        self.finish();
                    }
                    Some(Progress::Preview)
                } else if started_at.elapsed() >= PTT_HOLD_THRESHOLD {
                    self.ptt_state = PttState::HeldFinishOnRelease;
                    Some(Progress::Preview)
                } else {
                    None
                }
            }
            PttState::HeldFinishOnRelease => {
                if !down {
                    self.finish();
                    Some(Progress::Preview)
                } else {
                    None
                }
            }
        }
    }

    fn maybe_spawn_preview(&mut self) {
        #[cfg(all(unix, not(test)))]
        {
            let Some(sock) = self.preview_sock.clone() else {
                return;
            };
            if !self.recording.has_begun() {
                return;
            }
            let wav = self.recording.file();
            let Ok(meta) = std::fs::metadata(&wav) else {
                return;
            };
            let len = meta.len();
            if len == 0 || len < self.last_preview_bytes.saturating_add(PREVIEW_MIN_NEW_BYTES) {
                return;
            }
            let lang = self.preview_lang.clone();
            self.preview_task = Some(tokio::task::spawn_blocking(move || {
                (len, query_preview(&sock, &wav, lang.as_deref()))
            }));
        }
    }

    /// Wait for the dictation to move on. Cancel safe: a call dropped before
    /// it returns loses nothing. Not to be called again after
    /// [`Progress::Ended`].
    pub async fn next(&mut self) -> Progress {
        if matches!(self.phase, Phase::Recording) {
            return self.next_recording().await;
        }
        let deadline = match self.phase {
            Phase::Recording => unreachable!(),
            Phase::Stopping { kill_at } => Some(kill_at),
            Phase::Transcribing => None,
        };
        let output = match deadline {
            Some(deadline) => self.running.output_by(deadline).await,
            None => Some((&mut self.running.output).await),
        };
        let Some(output) = output else {
            return Progress::Ended(Err(failed(format!(
                "`record` did not stop within {}s",
                STOP_GRACE.as_secs()
            ))));
        };
        let progress = match self.phase {
            Phase::Transcribing => transcript(output).map(|text| Progress::Ended(Ok(text))),
            Phase::Recording | Phase::Stopping { .. } => self
                .recorded(output)
                .and_then(|()| self.start_transcriber())
                .map(|()| Progress::Transcribing),
        };
        progress.unwrap_or_else(|notice| Progress::Ended(Err(notice)))
    }

    async fn next_recording(&mut self) -> Progress {
        loop {
            let poll_mouse4 = self.ptt_state != PttState::Toggle && self.has_mouse4();
            let poll_due = tokio::time::sleep(MOUSE4_POLL_INTERVAL);
            let can_spawn_preview = self.preview_sock.is_some() && self.preview_task.is_none();
            let preview_due = tokio::time::sleep_until(self.next_preview_at.into());
            let has_preview_task = self.preview_task.is_some();

            tokio::select! {
                output = self.running.output_by(self.discard_at) => {
                    let Some(output) = output else {
                        return Progress::Ended(Err(format!(
                            "· Voice input stopped — a recording is discarded after {} minutes",
                            RECORDING_LIMIT.as_secs() / 60
                        )));
                    };
                    self.abort_preview();
                    let progress = self
                        .recorded(output)
                        .and_then(|()| self.start_transcriber())
                        .map(|()| Progress::Transcribing);
                    return progress.unwrap_or_else(|notice| Progress::Ended(Err(notice)));
                }
                () = poll_due, if poll_mouse4 => {
                    if let Some(progress) = self.poll_mouse4() {
                        return progress;
                    }
                }
                res = async { self.preview_task.as_mut().expect("guarded").await },
                    if has_preview_task =>
                {
                    self.preview_task = None;
                    self.next_preview_at = Instant::now() + PREVIEW_INTERVAL;
                    if let Ok((len, Some(maybe_text))) = res {
                        #[cfg(all(unix, not(test)))]
                        {
                            self.last_preview_bytes = self.last_preview_bytes.max(len);
                        }
                        #[cfg(not(all(unix, not(test))))]
                        let _ = len;
                        if let Some(text) = maybe_text {
                            let line = one_line(&text);
                            if line.chars().any(char::is_alphanumeric)
                                && self.preview.as_deref() != Some(line.as_str())
                            {
                                self.preview = Some(line);
                                return Progress::Preview;
                            }
                        }
                    }
                }
                () = preview_due, if can_spawn_preview => {
                    self.next_preview_at = Instant::now() + PREVIEW_INTERVAL;
                    self.maybe_spawn_preview();
                }
            }
        }
    }

    #[cfg(test)]
    pub(super) fn set_preview_for_test(&mut self, preview: Option<String>) {
        self.preview = preview;
    }

    fn recorded(&self, output: std::io::Result<Output>) -> Result<(), String> {
        let output = output.map_err(|e| failed(format!("`record`: {e}")))?;
        // A recorder stopped on request may still report the interrupt as an
        // error, as ffmpeg and arecord do, or die of it before it was up.
        let asked = matches!(self.phase, Phase::Stopping { .. });
        if !asked && !output.status.success() {
            return Err(command_failed("record", output.status, &output.stderr));
        }
        if !self.recording.has_begun() {
            let what = format!("`record` wrote nothing to ${FILE_VAR}");
            return Err(failed(match error_line("record", &output.stderr) {
                Some(detail) => format!("{what}: {detail}"),
                None => what,
            }));
        }
        Ok(())
    }

    fn start_transcriber(&mut self) -> Result<(), String> {
        let grace = TRANSCRIPT_GRACE;
        self.running = Running::spawn("transcribe", &self.transcribe, &self.recording, grace)
            .map_err(|e| failed(format!("could not transcribe: {e}")))?;
        self.phase = Phase::Transcribing;
        self.command_started = Instant::now();
        Ok(())
    }
}

fn transcript(output: std::io::Result<Output>) -> Result<String, String> {
    let output = output.map_err(|e| failed(format!("`transcribe`: {e}")))?;
    if !output.status.success() {
        return Err(command_failed("transcribe", output.status, &output.stderr));
    }
    let text = one_line(&String::from_utf8_lossy(&output.stdout));
    // A recognizer given room noise can print a lone full stop.
    if !text.chars().any(char::is_alphanumeric) {
        return Err(
            "· No speech recognized — check the microphone, and that this terminal may use it"
                .to_string(),
        );
    }
    Ok(text)
}

fn failed(what: String) -> String {
    format!("· Voice input failed — {what}")
}

fn command_failed(name: &str, status: ExitStatus, stderr: &[u8]) -> String {
    failed(match error_line(name, stderr) {
        Some(detail) => format!("`{name}`: {detail} ({status})"),
        None => format!("`{name}` ended with {status}"),
    })
}

fn error_line(name: &str, stderr: &[u8]) -> Option<String> {
    let stderr = String::from_utf8_lossy(stderr);
    let lines: Vec<_> = stderr
        .lines()
        .map(|line| without_controls(&ui::printable(line)))
        .filter(|line| !line.trim().is_empty())
        .collect();
    // A command that prints its usage after the error, as whisper-cli does
    // for a missing model, said the error just before it.
    let usage = lines.iter().position(|line| {
        let line = line.trim_start().as_bytes();
        line.len() >= 6 && line[..6].eq_ignore_ascii_case(b"usage:")
    });
    let line = match usage {
        Some(at) if at > 0 => &lines[at - 1],
        _ => lines.last()?,
    };
    // The shell's own errors open with its `$0`, which is `name` again.
    let line = line.trim();
    let line = line.strip_prefix(&format!("{name}: ")).unwrap_or(line);
    Some(line.chars().take(DETAIL_MAX_CHARS).collect())
}

/// Whether two words that meet at these characters are written with a space
/// between them.
pub fn spaced(before: char, after: char) -> bool {
    // Japanese and Chinese are written without spaces; Korean, as wide on
    // screen, is not.
    let spaceless = |c: char| {
        let hangul = ('\u{ac00}'..='\u{d7a3}').contains(&c);
        ui::cols(c.encode_utf8(&mut [0; 4])) == 2 && !hangul
    };
    !spaceless(before) && !spaceless(after)
}

fn one_line(text: &str) -> String {
    // A line is the recognizer's segment, not the speaker's.
    let mut out = String::new();
    for line in text.lines() {
        let line = without_controls(&line.replace('\t', " "));
        let line = line.trim();
        if let (Some(before), Some(after)) = (out.chars().last(), line.chars().next()) {
            if spaced(before, after) {
                out.push(' ');
            }
        }
        out.push_str(line);
    }
    out
}

fn without_controls(text: &str) -> String {
    text.chars().filter(|c| !c.is_control()).collect()
}

#[cfg(not(test))]
fn detect_preview_socket(transcribe: &str) -> Option<PathBuf> {
    if !transcribe.contains("cohere-asr")
        || transcribe.contains("--direct")
        || transcribe.contains("--profile")
    {
        return None;
    }
    let dir = std::env::var_os("XDG_RUNTIME_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(std::env::temp_dir);
    let model = std::env::var("GAMB_ASR_MODEL")
        .unwrap_or_else(|_| "full".to_owned())
        .to_ascii_lowercase();
    let tag = match model.as_str() {
        "nano" => "nano",
        _ => "full",
    };
    let cpu = transcribe.contains("--device cpu")
        || transcribe.contains("--device=cpu")
        || std::env::var("GAMB_ASR_DEVICE").is_ok_and(|v| v.eq_ignore_ascii_case("cpu"));
    let suffix = if cpu { "-cpu" } else { "" };
    Some(dir.join(format!("gamb-cohere-asr-{tag}{suffix}.sock")))
}

#[cfg(not(test))]
fn detect_preview_lang() -> Option<String> {
    let lang = std::env::var("GAMB_ASR_LANG").unwrap_or_else(|_| "en".to_owned());
    let trimmed = lang.trim();
    (!trimmed.is_empty() && trimmed != "auto").then(|| trimmed.to_owned())
}

#[cfg(all(unix, not(test)))]
fn ensure_preview_daemon_warming(sock: &Path, transcribe: &str) {
    use std::os::unix::net::UnixStream;
    use std::os::unix::process::CommandExt;

    if UnixStream::connect(sock).is_ok() {
        return;
    }
    let Some(bin) = find_cohere_asr_bin() else {
        return;
    };
    let model = std::env::var("GAMB_ASR_MODEL")
        .unwrap_or_else(|_| "full".to_owned())
        .to_ascii_lowercase();
    let tag = match model.as_str() {
        "nano" => "nano",
        _ => "full",
    };
    let cpu = transcribe.contains("--device cpu")
        || transcribe.contains("--device=cpu")
        || std::env::var("GAMB_ASR_DEVICE").is_ok_and(|v| v.eq_ignore_ascii_case("cpu"));
    let device = if cpu { "cpu" } else { "auto" };

    let mut cmd = std::process::Command::new(bin);
    cmd.args(["serve", "--model", tag, "--device", device, "--socket"])
        .arg(sock)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    // SAFETY: `setsid` is async-signal-safe and the closure allocates nothing.
    unsafe {
        cmd.pre_exec(|| {
            libc::setsid();
            Ok(())
        });
    }
    let _ = cmd.spawn();
}

#[cfg(all(unix, not(test)))]
fn query_preview(sock: &Path, wav: &Path, lang: Option<&str>) -> Option<Option<String>> {
    use std::io::{BufRead, BufReader};
    use std::os::unix::net::UnixStream;

    let mut stream = UnixStream::connect(sock).ok()?;
    stream.set_read_timeout(Some(PREVIEW_TIMEOUT)).ok()?;
    stream.set_write_timeout(Some(PREVIEW_TIMEOUT)).ok()?;
    let req = serde_json::json!({
        "wav": wav.to_string_lossy(),
        "lang": lang,
    });
    let mut line = serde_json::to_string(&req).ok()?;
    line.push('\n');
    stream.write_all(line.as_bytes()).ok()?;
    stream.flush().ok()?;

    let mut reader = BufReader::new(stream);
    let mut resp_line = String::new();
    reader.read_line(&mut resp_line).ok()?;
    #[derive(Deserialize)]
    struct PreviewResponse {
        ok: bool,
        #[serde(default)]
        text: String,
    }
    let resp: PreviewResponse = serde_json::from_str(resp_line.trim()).ok()?;
    Some(resp.ok.then_some(resp.text))
}

#[cfg(all(unix, not(test)))]
mod x11_mouse4 {
    use std::ffi::{c_char, c_int, c_uchar, c_ulong, c_void};
    use std::ptr;

    const XI_BUTTON_CLASS: c_int = 1;
    const XI_ALL_MASTER_DEVICES: c_int = 1;

    #[repr(C)]
    struct XIButtonState {
        mask_len: c_int,
        mask: *mut c_uchar,
    }

    #[repr(C)]
    struct XIAnyClassInfo {
        class_type: c_int,
        sourceid: c_int,
    }

    #[repr(C)]
    struct XIButtonClassInfo {
        class_type: c_int,
        sourceid: c_int,
        num_buttons: c_int,
        labels: *mut c_ulong,
        state: XIButtonState,
    }

    #[repr(C)]
    struct XIDeviceInfo {
        deviceid: c_int,
        name: *mut c_char,
        use_: c_int,
        attachment: c_int,
        enabled: c_int,
        num_classes: c_int,
        classes: *mut *mut XIAnyClassInfo,
    }

    type XOpenDisplayFn = unsafe extern "C" fn(*const c_char) -> *mut c_void;
    type XCloseDisplayFn = unsafe extern "C" fn(*mut c_void) -> c_int;
    type XIQueryDeviceFn =
        unsafe extern "C" fn(*mut c_void, c_int, *mut c_int) -> *mut XIDeviceInfo;
    type XIFreeDeviceInfoFn = unsafe extern "C" fn(*mut XIDeviceInfo);

    /// Read-only XInput2 Mouse4 (button 8) state poller using `dlopen`.
    pub(super) struct Mouse4Poller {
        lib_x11: *mut c_void,
        lib_xi: *mut c_void,
        dpy: *mut c_void,
        x_close_display: XCloseDisplayFn,
        xi_query_device: XIQueryDeviceFn,
        xi_free_device_info: XIFreeDeviceInfoFn,
    }

    // SAFETY: The raw handles belong exclusively to this poller and are only
    // used via `&self` on the owning task/thread and closed in `Drop`.
    unsafe impl Send for Mouse4Poller {}

    impl Mouse4Poller {
        pub(super) fn open() -> Option<Self> {
            // Skip X11 entirely on pure Wayland or headless terminals.
            if std::env::var_os("DISPLAY").is_none() {
                return None;
            }
            let session = std::env::var("XDG_SESSION_TYPE").unwrap_or_default();
            if session.eq_ignore_ascii_case("wayland") {
                return None;
            }
            unsafe {
                let lib_x11 = libc::dlopen(c"libX11.so.6".as_ptr(), libc::RTLD_LAZY);
                if lib_x11.is_null() {
                    return None;
                }
                let lib_xi = libc::dlopen(c"libXi.so.6".as_ptr(), libc::RTLD_LAZY);
                if lib_xi.is_null() {
                    libc::dlclose(lib_x11);
                    return None;
                }
                let open_sym = libc::dlsym(lib_x11, c"XOpenDisplay".as_ptr());
                let close_sym = libc::dlsym(lib_x11, c"XCloseDisplay".as_ptr());
                let query_sym = libc::dlsym(lib_xi, c"XIQueryDevice".as_ptr());
                let free_sym = libc::dlsym(lib_xi, c"XIFreeDeviceInfo".as_ptr());
                if open_sym.is_null()
                    || close_sym.is_null()
                    || query_sym.is_null()
                    || free_sym.is_null()
                {
                    libc::dlclose(lib_xi);
                    libc::dlclose(lib_x11);
                    return None;
                }
                let x_open_display: XOpenDisplayFn = std::mem::transmute(open_sym);
                let x_close_display: XCloseDisplayFn = std::mem::transmute(close_sym);
                let xi_query_device: XIQueryDeviceFn = std::mem::transmute(query_sym);
                let xi_free_device_info: XIFreeDeviceInfoFn = std::mem::transmute(free_sym);

                let dpy = x_open_display(ptr::null());
                if dpy.is_null() {
                    libc::dlclose(lib_xi);
                    libc::dlclose(lib_x11);
                    return None;
                }
                Some(Self {
                    lib_x11,
                    lib_xi,
                    dpy,
                    x_close_display,
                    xi_query_device,
                    xi_free_device_info,
                })
            }
        }

        pub(super) fn is_down(&self) -> bool {
            unsafe {
                let mut n: c_int = 0;
                let info = (self.xi_query_device)(self.dpy, XI_ALL_MASTER_DEVICES, &mut n);
                if info.is_null() {
                    return false;
                }
                let mut down = false;
                for i in 0..n {
                    let dev = &*info.add(i as usize);
                    if dev.classes.is_null() {
                        continue;
                    }
                    for j in 0..dev.num_classes {
                        let cls = *dev.classes.add(j as usize);
                        if cls.is_null() || (*cls).class_type != XI_BUTTON_CLASS {
                            continue;
                        }
                        let btn = &*(cls as *const XIButtonClassInfo);
                        if btn.num_buttons >= 8
                            && btn.state.mask_len >= 2
                            && !btn.state.mask.is_null()
                            && (*btn.state.mask.add(1) & 1) != 0
                        {
                            down = true;
                            break;
                        }
                    }
                    if down {
                        break;
                    }
                }
                (self.xi_free_device_info)(info);
                down
            }
        }
    }

    impl Drop for Mouse4Poller {
        fn drop(&mut self) {
            unsafe {
                (self.x_close_display)(self.dpy);
                libc::dlclose(self.lib_xi);
                libc::dlclose(self.lib_x11);
            }
        }
    }
}

/// The directory of one recording, private to the user and deleted on drop.
#[derive(Debug)]
struct Recording(PathBuf);

impl Recording {
    fn new() -> std::io::Result<Self> {
        let dir = std::env::temp_dir().join(format!("sakana-voice-{}", new_session_id()));
        #[cfg(unix)]
        {
            use std::os::unix::fs::DirBuilderExt;
            std::fs::DirBuilder::new().mode(0o700).create(&dir)?;
        }
        #[cfg(not(unix))]
        std::fs::create_dir(&dir)?;
        Ok(Self(dir))
    }

    fn file(&self) -> PathBuf {
        self.0.join("recording.wav")
    }

    fn has_begun(&self) -> bool {
        self.file().metadata().is_ok_and(|m| m.len() > 0)
    }
}

impl Drop for Recording {
    fn drop(&mut self) {
        // The kill that came first lands asynchronously: a command caught
        // inside a system call can still add a file while a pass empties the
        // directory, so a failed pass is tried again.
        for pass in 0..DELETE_PASSES {
            if pass > 0 {
                std::thread::sleep(DELETE_RETRY);
            }
            match std::fs::remove_dir_all(&self.0) {
                Ok(()) => return,
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => return,
                Err(_) => {}
            }
        }
        log::warn!("cannot delete the recording in {}", self.0.display());
    }
}

/// A configured command under its [`SUPERVISOR`]. Dropping it kills both and
/// everything the command started.
struct Running {
    // In drop order: once the group is dead, nothing is left to take the
    // closing pipe for the end of the CLI and delete the recording.
    _group: ProcessGroup,
    control: PipeWriter,
    /// Resolves when the command has exited AND every process holding its
    /// output has too, or has had the grace given to [`Running::spawn`] to.
    output: Pin<Box<dyn Future<Output = std::io::Result<Output>> + Send>>,
    exited: Arc<AtomicBool>,
}

impl Running {
    fn spawn(
        name: &str,
        command: &str,
        recording: &Recording,
        grace: Duration,
    ) -> std::io::Result<Self> {
        let (stdin, control) = std::io::pipe()?;
        let mut cmd = Command::new("sh");
        cmd.args(["-c", SUPERVISOR, name])
            .arg(&recording.0)
            .arg(command)
            // Not the workspace, where a cloned repository could plant a
            // program or module that the command picks up.
            .current_dir(&recording.0)
            .env(FILE_VAR, recording.file())
            .env(LEGACY_FILE_VAR, recording.file())
            .stdin(stdin)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);
        // A session of its own: a process group to signal, and no controlling
        // terminal for a password prompt to open.
        // SAFETY: `setsid` is async-signal-safe and the closure allocates nothing.
        #[cfg(unix)]
        unsafe {
            cmd.pre_exec(|| {
                if libc::setsid() == -1 {
                    return Err(std::io::Error::last_os_error());
                }
                Ok(())
            });
        }
        let child = cmd.spawn()?;
        let exited = Arc::new(AtomicBool::new(false));
        Ok(Self {
            _group: ProcessGroup(child.id()),
            control,
            output: Box::pin(output_of(child, Arc::clone(&exited), grace)),
            exited,
        })
    }

    /// The command's output, or `None` when the command still runs at
    /// `deadline`.
    async fn output_by(&mut self, deadline: Instant) -> Option<std::io::Result<Output>> {
        match tokio::time::timeout_at(deadline.into(), &mut self.output).await {
            Ok(output) => Some(output),
            // Only its output is still held, and that wait has its own end.
            Err(_) if self.exited.load(Ordering::Relaxed) => Some((&mut self.output).await),
            Err(_) => None,
        }
    }

    fn interrupt(&mut self) {
        // Fails only when the supervisor is gone, and the command with it.
        let _ = self.control.write_all(b"\n");
    }
}

async fn output_of(
    mut child: Child,
    exited: Arc<AtomicBool>,
    grace: Duration,
) -> std::io::Result<Output> {
    let mut pipes = (child.stdout.take(), child.stderr.take());
    let (mut stdout, mut stderr) = (Vec::new(), Vec::new());
    let mut status = None;
    // A helper the command left running, a model server say, can hold the
    // pipes open for good. It must not hold the dictation with them.
    let held = tokio::time::sleep(grace);
    tokio::pin!(held);
    while status.is_none() || pipes.0.is_some() || pipes.1.is_some() {
        tokio::select! {
            ended = child.wait(), if status.is_none() => {
                status = Some(ended?);
                exited.store(true, Ordering::Relaxed);
                held.as_mut().reset(tokio::time::Instant::now() + grace);
            }
            read = async { pipes.0.as_mut().expect("guarded").read_buf(&mut stdout).await },
                if pipes.0.is_some() =>
            {
                if read? == 0 {
                    pipes.0 = None;
                }
            }
            read = async { pipes.1.as_mut().expect("guarded").read_buf(&mut stderr).await },
                if pipes.1.is_some() =>
            {
                if read? == 0 {
                    pipes.1 = None;
                }
            }
            () = &mut held, if status.is_some() => break,
        }
    }
    let status = status.expect("the loop ends after the exit");
    Ok(Output {
        status,
        stdout,
        stderr,
    })
}

/// The process group led by this pid, killed on drop.
#[derive(Debug)]
struct ProcessGroup(Option<u32>);

impl Drop for ProcessGroup {
    fn drop(&mut self) {
        let Some(leader) = self.0 else { return };
        #[cfg(unix)]
        if let Ok(pgid) = libc::pid_t::try_from(leader) {
            // SAFETY: a plain syscall. The supervisor's watcher is in the group
            // until now, so the id cannot have passed to another one.
            unsafe { libc::killpg(pgid, libc::SIGKILL) };
        }
        #[cfg(not(unix))]
        let _ = leader;
    }
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;

    const VICTIM_VAR: &str = "SAKANA_VOICE_TEST_VICTIM";

    const PATIENCE: Duration = Duration::from_secs(30);

    async fn until(what: &str, mut done: impl FnMut() -> bool) {
        let deadline = Instant::now() + PATIENCE;
        while !done() {
            assert!(Instant::now() < deadline, "timed out waiting: {what}");
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    }

    fn script(dir: &Path, on_interrupt: &str) -> PathBuf {
        let script = dir.join("program.sh");
        // Nothing runs in the foreground once the trap is set. bash 3.2, the
        // `sh` of macOS, now and then misses an interrupt that arrives while a
        // script loops over foreground commands.
        //
        // It ends with `dir` too, so a failed test leaves nothing running.
        let body = format!(
            "trap '{on_interrupt}' INT\n\
             echo $$ >'{dir}/pid'\n\
             : >'{dir}/up'\n\
             while [ -e '{dir}/pid' ]; do sleep 0.02 & wait $!; done\n",
            dir = dir.display()
        );
        std::fs::write(&script, body).unwrap();
        script
    }

    fn behind_a_shell(dir: &Path, on_interrupt: &str) -> String {
        let script = script(dir, on_interrupt);
        // Not the last command, so the shell cannot become the program.
        format!("true; sh '{}'; exit $?", script.display())
    }

    async fn pid_in(dir: &Path) -> libc::pid_t {
        until("the program is up", || dir.join("up").exists()).await;
        let pid = std::fs::read_to_string(dir.join("pid")).unwrap();
        pid.trim().parse().unwrap()
    }

    async fn assert_stops(pid: libc::pid_t) {
        // SAFETY: signal 0 only asks whether the process exists.
        until("the program is gone", || unsafe { libc::kill(pid, 0) } != 0).await;
    }

    fn dictation(record: &str, transcribe: &str) -> Dictation {
        Dictation::record(
            Commands {
                record: record.to_string(),
                transcribe: transcribe.to_string(),
            },
            VoiceMode::Auto,
        )
        .unwrap()
    }

    async fn next(dictation: &mut Dictation) -> Progress {
        tokio::time::timeout(PATIENCE, dictation.next())
            .await
            .expect("the dictation moves on")
    }

    async fn result_of(record: &str, transcribe: &str) -> Result<String, String> {
        let mut dictation = dictation(record, transcribe);
        let dir = dictation.recording.0.clone();
        let result = loop {
            if let Progress::Ended(result) = next(&mut dictation).await {
                break result;
            }
        };
        drop(dictation);
        assert!(!dir.exists(), "no recording left by {record:?}");
        result
    }

    const SPEAK: &str = "printf hello >\"$SAKANA_VOICE_FILE\"";
    const REPEAT: &str = "cat \"$SAKANA_VOICE_FILE\"";

    #[tokio::test]
    async fn finishing_transcribes_what_the_recorder_wrote_on_its_way_out() {
        let dir = tempfile::tempdir().unwrap();
        let recorder = behind_a_shell(dir.path(), &format!("sleep 0.2; {SPEAK}; exit 255"));
        let mut dictation = dictation(&recorder, REPEAT);
        let recording = dictation.recording.0.clone();
        let pid = pid_in(dir.path()).await;

        dictation.finish();
        dictation.finish();
        assert_eq!(next(&mut dictation).await, Progress::Transcribing);
        assert_stops(pid).await;
        let end = Progress::Ended(Ok("hello".to_string()));
        assert_eq!(next(&mut dictation).await, end);

        assert!(recording.exists());
        drop(dictation);
        assert!(!recording.exists(), "the recording is deleted");
    }

    #[tokio::test]
    async fn a_stop_right_after_the_start_is_not_lost() {
        let dir = tempfile::tempdir().unwrap();
        // The recorder is the command itself. A shell in between can lose an
        // interrupt that arrives while it starts the recorder.
        let recorder = script(dir.path(), &format!("{SPEAK}; exit 0"));
        let mut dictation = dictation(&format!("sh '{}'", recorder.display()), REPEAT);
        dictation.finish();
        let end = loop {
            if let Progress::Ended(end) = next(&mut dictation).await {
                break end;
            }
        };
        // The stop races the shell bringing the recorder up, so there may or
        // may not be a recording.
        match end {
            Ok(text) => assert_eq!(text, "hello"),
            Err(notice) => assert!(notice.contains("wrote nothing"), "{notice}"),
        }
    }

    /// The shell is gone at the interrupt, and the recorder needs longer for
    /// the file than a transcriber's output gets.
    #[tokio::test]
    async fn a_recorder_that_outlives_its_shell_gets_to_finish_the_file() {
        let dir = tempfile::tempdir().unwrap();
        let script = dir.path().join("recorder.sh");
        let up = dir.path().join("up");
        let body = format!(
            ": >'{}'\nwhile kill -0 $PPID 2>/dev/null; do sleep 0.02; done\nsleep 1.5\n{SPEAK}\n",
            up.display()
        );
        std::fs::write(&script, body).unwrap();
        let record = format!("trap 'exit 0' INT; sh '{}' & wait", script.display());
        let mut dictation = dictation(&record, REPEAT);
        until("the recorder is up", || up.exists()).await;
        dictation.finish();
        assert_eq!(next(&mut dictation).await, Progress::Transcribing);
        let end = Progress::Ended(Ok("hello".to_string()));
        assert_eq!(next(&mut dictation).await, end);
    }

    /// As a Python recorder does that saves the file in a `finally`.
    #[tokio::test]
    async fn a_recorder_whose_clean_up_a_second_interrupt_would_end_gets_only_one() {
        let dir = tempfile::tempdir().unwrap();
        // The write depends on a step that a second interrupt would kill.
        let slowly = format!("sleep 1.5 && {SPEAK}; exit 0");
        let mut dictation = dictation(&behind_a_shell(dir.path(), &slowly), REPEAT);
        pid_in(dir.path()).await;
        dictation.finish();
        assert_eq!(next(&mut dictation).await, Progress::Transcribing);
        let end = Progress::Ended(Ok("hello".to_string()));
        assert_eq!(next(&mut dictation).await, end);
    }

    #[tokio::test]
    async fn a_recording_left_alone_is_discarded_at_the_limit() {
        let dir = tempfile::tempdir().unwrap();
        let recorder = behind_a_shell(dir.path(), &format!("{SPEAK}; exit 0"));
        let mut dictation = dictation(&recorder, "touch transcribed");
        let recording = dictation.recording.0.clone();
        let pid = pid_in(dir.path()).await;
        dictation.discard_at = Instant::now();
        let Progress::Ended(Err(notice)) = next(&mut dictation).await else {
            panic!("no transcript of a recording nobody finished");
        };
        assert!(notice.contains("10 minutes"), "{notice}");
        assert!(!recording.join("transcribed").exists());
        drop(dictation);
        assert!(!recording.exists());
        assert_stops(pid).await;
    }

    #[tokio::test]
    async fn a_helper_left_running_does_not_hold_the_dictation() {
        let helper = "sleep 600 </dev/null >/dev/null 2>&1 &";
        let (record, transcribe) = (format!("{helper} {SPEAK}"), format!("{helper} {REPEAT}"));
        let by_itself = result_of(&record, &transcribe).await;
        assert_eq!(by_itself.as_deref(), Ok("hello"));

        let dir = tempfile::tempdir().unwrap();
        let stopped = behind_a_shell(dir.path(), &format!("{SPEAK}; exit 0"));
        let mut dictation = dictation(&format!("{helper} {stopped}"), REPEAT);
        pid_in(dir.path()).await;
        dictation.finish();
        assert_eq!(next(&mut dictation).await, Progress::Transcribing);
    }

    #[tokio::test]
    async fn a_recorder_that_ends_by_itself_is_transcribed() {
        assert_eq!(result_of(SPEAK, REPEAT).await.as_deref(), Ok("hello"));
    }

    #[tokio::test]
    async fn every_failure_is_one_line_that_says_what_failed() {
        let quiet = "echo '  '; echo";
        for (record, transcribe, says) in [
            ("no-such-recorder -q", REPEAT, vec!["record", "no-such-rec"]),
            (
                "echo starting >&2; printf 'no \\033[1mmicrophone\\n\\n' >&2; exit 2",
                REPEAT,
                vec!["`record`: no [1mmicrophone (exit status: 2)"],
            ),
            (&format!("{SPEAK}; exit 3"), REPEAT, vec!["record", "3"]),
            ("true", REPEAT, vec!["record", "nothing"]),
            (SPEAK, "no-such-model", vec!["transcribe", "no-such-model"]),
            (
                SPEAK,
                "echo partial; echo 'bad model' >&2; exit 1",
                vec!["`transcribe`: bad model"],
            ),
            (
                SPEAK,
                "printf 'error: no model\\n\\nUsage: x [options]\\n  -h  help\\n' >&2; exit 3",
                vec!["`transcribe`: error: no model (exit status: 3)"],
            ),
            (
                SPEAK,
                "printf 'usage: x [-h]\\nx: error: bad flag\\n' >&2; exit 2",
                vec!["`transcribe`: x: error: bad flag (exit status: 2)"],
            ),
            (SPEAK, quiet, vec!["No speech"]),
            (SPEAK, "echo ' . '; echo '。'", vec!["No speech"]),
        ] {
            let notice = result_of(record, transcribe).await.unwrap_err();
            assert!(!notice.contains(char::is_control), "{notice:?}");
            for part in says {
                assert!(notice.contains(part), "{part:?} in {notice:?}");
            }
        }
    }

    #[tokio::test]
    async fn a_recorder_that_ignores_the_stop_is_killed() {
        let dir = tempfile::tempdir().unwrap();
        let mut dictation = dictation(&behind_a_shell(dir.path(), ""), REPEAT);
        let pid = pid_in(dir.path()).await;
        dictation.finish();
        let Progress::Ended(Err(notice)) = next(&mut dictation).await else {
            panic!("no transcript of an unfinished file");
        };
        assert!(notice.contains("did not stop"), "{notice}");
        drop(dictation);
        assert_stops(pid).await;
    }

    #[tokio::test]
    async fn dropping_stops_either_command_and_deletes_the_recording() {
        for transcribing in [false, true] {
            let dir = tempfile::tempdir().unwrap();
            let endless = behind_a_shell(dir.path(), "");
            let mut dictation = if transcribing {
                dictation(SPEAK, &endless)
            } else {
                dictation(&endless, REPEAT)
            };
            if transcribing {
                assert_eq!(next(&mut dictation).await, Progress::Transcribing);
            }
            let recording = dictation.recording.0.clone();
            let pid = pid_in(dir.path()).await;
            assert!(recording.exists());
            // What keeps a command off the CLI's terminal, also where the test
            // run has no terminal to try it with.
            // SAFETY: plain syscalls that only read.
            let (session, ours) = unsafe { (libc::getsid(pid), libc::getsid(0)) };
            assert!(session > 0, "the command runs");
            assert_ne!(session, ours, "the command is in a session of its own");

            drop(dictation);
            assert!(!recording.exists());
            assert_stops(pid).await;
        }
    }

    /// Not a test by itself: the CLI that
    /// [`a_killed_cli_takes_the_recorder_and_the_recording_with_it`] kills.
    #[tokio::test]
    async fn victim() {
        let Some(dir) = std::env::var_os(VICTIM_VAR) else {
            return;
        };
        let dir = PathBuf::from(dir);
        script(&dir, "");
        let keeps_adding_files = format!(
            "sh '{}/program.sh' & i=0; while :; do i=$((i+1)); : >\"$SAKANA_VOICE_FILE.$i\"; done",
            dir.display()
        );
        let dictation = dictation(&keeps_adding_files, REPEAT);
        std::fs::write(
            dir.join("recording"),
            dictation.recording.0.to_str().unwrap(),
        )
        .unwrap();
        pid_in(&dir).await;
        std::fs::write(dir.join("ready"), "").unwrap();
        tokio::time::sleep(PATIENCE * 2).await;
    }

    #[tokio::test]
    async fn a_killed_cli_takes_the_recorder_and_the_recording_with_it() {
        let dir = tempfile::tempdir().unwrap();
        let (_, module) = module_path!().split_once("::").unwrap();
        let mut cli = Command::new(std::env::current_exe().unwrap())
            .args(["--exact", &format!("{module}::victim")])
            .env(VICTIM_VAR, dir.path())
            .stdout(Stdio::null())
            .kill_on_drop(true)
            .spawn()
            .unwrap();
        until("it records", || dir.path().join("ready").exists()).await;
        let recording = std::fs::read_to_string(dir.path().join("recording")).unwrap();
        assert!(Path::new(&recording).exists());

        cli.kill().await.unwrap();
        assert_stops(pid_in(dir.path()).await).await;
        until("the recording is deleted", || {
            !Path::new(&recording).exists()
        })
        .await;
    }

    #[tokio::test]
    async fn the_commands_have_no_terminal_and_run_beside_the_recording() {
        let probe = "cat; if (: </dev/tty) 2>/dev/null; then echo tty; fi; ls";
        let record = format!("{{ {probe}; }} >\"$SAKANA_VOICE_FILE\"");
        assert_eq!(
            result_of(&record, &format!("{REPEAT}; echo then; {probe}")).await,
            Ok("recording.wav then recording.wav".to_string())
        );
    }

    #[test]
    fn segments_join_as_the_language_writes_them() {
        for (printed, text) in [
            (
                "\n Fix the login bug,\n then run the tests.\n",
                "Fix the login bug, then run the tests.",
            ),
            ("認証の処理を\n直して。\n", "認証の処理を直して。"),
            (
                "この\nPolicy module を\nrefactor して",
                "このPolicy module をrefactor して",
            ),
            ("로그인 버그를\n고쳐 줘", "로그인 버그를 고쳐 줘"),
            ("one\r\n\r\ntwo\x07", "one two"),
            ("tab\tbetween", "tab between"),
            (" \n", ""),
        ] {
            assert_eq!(one_line(printed), text);
        }
    }

    #[test]
    fn default_cohere_asr_config_parses_and_uses_file_var() {
        let toml_cfg = concat!(
            "[runtime.voice]\n",
            "record = 'pw-record --rate=16000 --channels=1 --format=s16 \"$GAMB_VOICE_FILE\"'\n",
            "transcribe = 'cohere-asr \"$GAMB_VOICE_FILE\"'\n",
        );
        let home = tempfile::tempdir().unwrap();
        let path = home.path().join("config.toml");
        std::fs::write(&path, toml_cfg).unwrap();
        let commands = Commands::load(&path).unwrap();
        for command in [&commands.record, &commands.transcribe] {
            let parsed = std::process::Command::new("sh")
                .args(["-n", "-c", command])
                .status()
                .unwrap();
            assert!(parsed.success(), "{command}");
            assert!(command.contains(&format!("\"${FILE_VAR}\"")), "{command}");
        }
    }
}
