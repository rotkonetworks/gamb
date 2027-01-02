//! Streaming voice output (`/speak`, `/tts`) powered by local `soprano-tts`.
//!
//! All socket I/O and audio playback run on a dedicated background thread so
//! the TUI loop never blocks. Calling [`Speaker::stop`] bumps the generation
//! counter and kills the active player immediately for instant barge-in.

use std::io::Read;
use std::io::Write;
use std::os::unix::net::UnixStream;
use std::path::Path;
use std::path::PathBuf;
use std::process::Child;
use std::process::Command;
use std::process::Stdio;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering;
use std::sync::mpsc;
use std::sync::Arc;
use std::sync::Mutex;
use std::thread;
use std::time::Duration;
use std::time::Instant;

enum SpeakCmd {
    Say { gen: u64, text: String },
    Shutdown,
}

/// Non-blocking streaming TTS handle backed by a warm `soprano-tts` daemon.
pub struct Speaker {
    tx: mpsc::Sender<SpeakCmd>,
    gen: Arc<AtomicU64>,
    active_player: Arc<Mutex<Option<Child>>>,
}

impl Speaker {
    /// Start the background TTS worker thread, failing cleanly if `soprano-tts` is missing.
    pub fn spawn() -> Result<Self, String> {
        let bin = find_soprano_bin()
            .ok_or_else(|| "· soprano-tts not found on PATH (build sidecars/soprano-tts)".to_owned())?;
        let (tx, rx) = mpsc::channel::<SpeakCmd>();
        let gen = Arc::new(AtomicU64::new(0));
        let active_player: Arc<Mutex<Option<Child>>> = Arc::new(Mutex::new(None));

        let gen_bg = Arc::clone(&gen);
        let player_bg = Arc::clone(&active_player);
        thread::Builder::new()
            .name("gamb-speak".to_owned())
            .spawn(move || worker_loop(bin, rx, gen_bg, player_bg))
            .map_err(|e| format!("· failed to spawn TTS thread: {e}"))?;

        Ok(Self {
            tx,
            gen,
            active_player,
        })
    }

    /// Queue a clause or sentence for immediate streaming playback.
    pub fn say(&self, text: String) {
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return;
        }
        let gen = self.gen.load(Ordering::Relaxed);
        let _ = self.tx.send(SpeakCmd::Say {
            gen,
            text: trimmed.to_owned(),
        });
    }

    /// Cancel all queued and playing audio immediately (barge-in).
    pub fn stop(&self) {
        self.gen.fetch_add(1, Ordering::Relaxed);
        if let Ok(mut guard) = self.active_player.lock() {
            if let Some(mut child) = guard.take() {
                let _ = child.kill();
                let _ = child.wait();
            }
        }
    }
}

impl Drop for Speaker {
    fn drop(&mut self) {
        self.stop();
        let _ = self.tx.send(SpeakCmd::Shutdown);
    }
}

fn find_soprano_bin() -> Option<PathBuf> {
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            let sibling = dir.join("soprano-tts");
            if sibling.is_file() {
                return Some(sibling);
            }
        }
    }
    let path_var = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path_var) {
        let candidate = dir.join("soprano-tts");
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    None
}

fn default_socket_path() -> PathBuf {
    let dir = std::env::var_os("XDG_RUNTIME_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(std::env::temp_dir);
    dir.join("gamb-soprano-tts.sock")
}

fn worker_loop(
    bin: PathBuf,
    rx: mpsc::Receiver<SpeakCmd>,
    gen: Arc<AtomicU64>,
    active_player: Arc<Mutex<Option<Child>>>,
) {
    let sock = default_socket_path();
    while let Ok(cmd) = rx.recv() {
        match cmd {
            SpeakCmd::Shutdown => break,
            SpeakCmd::Say { gen: req_gen, text } => {
                if gen.load(Ordering::Relaxed) != req_gen {
                    continue;
                }
                let _ = stream_one(&bin, &sock, &text, req_gen, &gen, &active_player);
            }
        }
    }
}

fn connect_or_spawn(bin: &Path, sock: &Path) -> Option<UnixStream> {
    if let Ok(s) = UnixStream::connect(sock) {
        return Some(s);
    }
    Command::new(bin)
        .args(["serve", "--socket"])
        .arg(sock)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .ok()?;
    let deadline = Instant::now() + Duration::from_secs(30);
    while Instant::now() < deadline {
        if let Ok(s) = UnixStream::connect(sock) {
            return Some(s);
        }
        thread::sleep(Duration::from_millis(80));
    }
    None
}

fn spawn_player() -> Option<Child> {
    if let Ok(child) = Command::new("pw-play")
        .args(["--raw", "--rate", "32000", "--channels", "1", "--format", "s16", "-"])
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
    {
        return Some(child);
    }
    Command::new("paplay")
        .args(["--raw", "--rate=32000", "--channels=1", "--format=s16le"])
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .ok()
}

fn stream_one(
    bin: &Path,
    sock: &Path,
    text: &str,
    req_gen: u64,
    gen: &Arc<AtomicU64>,
    active_player: &Arc<Mutex<Option<Child>>>,
) -> Option<()> {
    let mut stream = connect_or_spawn(bin, sock)?;
    stream.set_read_timeout(Some(Duration::from_secs(30))).ok();
    stream.set_write_timeout(Some(Duration::from_secs(5))).ok();

    let payload = serde_json::json!({
        "text": text,
        "chunk_size": 1,
        "temperature": 0.3,
    });
    let mut line = payload.to_string();
    line.push('\n');
    stream.write_all(line.as_bytes()).ok()?;
    stream.flush().ok()?;

    let mut child = spawn_player()?;
    let mut stdin = child.stdin.take()?;
    if let Ok(mut guard) = active_player.lock() {
        if gen.load(Ordering::Relaxed) != req_gen {
            let _ = child.kill();
            let _ = child.wait();
            return None;
        }
        *guard = Some(child);
    }

    let mut buf = [0u8; 4096];
    loop {
        if gen.load(Ordering::Relaxed) != req_gen {
            break;
        }
        match stream.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => {
                if stdin.write_all(&buf[..n]).is_err() {
                    break;
                }
            }
            Err(_) => break,
        }
    }
    drop(stdin);
    drop(stream);

    if let Ok(mut guard) = active_player.lock() {
        if let Some(mut c) = guard.take() {
            if gen.load(Ordering::Relaxed) != req_gen {
                let _ = c.kill();
            }
            let _ = c.wait();
        }
    }
    Some(())
}

/// Incremental markdown-aware clause splitter for streaming LLM deltas to TTS.
#[derive(Default)]
pub struct SpeechChunker {
    buf: String,
    in_fence: bool,
    fence_ticks: String,
}

impl SpeechChunker {
    /// Reset buffered state (e.g. on barge-in or turn abort).
    pub fn clear(&mut self) {
        self.buf.clear();
        self.in_fence = false;
        self.fence_ticks.clear();
    }

    /// Push a streaming text delta and return any complete speakable clauses.
    pub fn push(&mut self, delta: &str) -> Vec<String> {
        let mut out = Vec::new();
        for ch in delta.chars() {
            if self.in_fence {
                if ch == '`' {
                    self.fence_ticks.push('`');
                    if self.fence_ticks.len() == 3 {
                        self.in_fence = false;
                        self.fence_ticks.clear();
                    }
                } else {
                    self.fence_ticks.clear();
                }
                continue;
            }
            if ch == '`' {
                self.fence_ticks.push('`');
                if self.fence_ticks.len() == 3 {
                    self.in_fence = true;
                    self.fence_ticks.clear();
                    self.buf.push(' ');
                }
                continue;
            }
            if !self.fence_ticks.is_empty() {
                // Inline single/double backtick: strip formatting but keep inner text.
                self.fence_ticks.clear();
            }
            self.buf.push(ch);

            let should_flush = match ch {
                '\n' => !self.buf.trim().is_empty(),
                ' ' if self.buf.len() >= 2 => {
                    let prev = self.buf[..self.buf.len() - 1].chars().last();
                    matches!(prev, Some('.' | '!' | '?'))
                        || (matches!(prev, Some(',' | ';' | ':')) && self.buf.len() >= 60)
                }
                _ => false,
            };
            if should_flush {
                if let Some(clean) = sanitize_for_speech(&self.buf) {
                    out.push(clean);
                }
                self.buf.clear();
            }
        }
        out
    }

    /// Flush any remaining buffered clause at end of message/turn.
    pub fn finish(&mut self) -> Option<String> {
        let raw = std::mem::take(&mut self.buf);
        self.in_fence = false;
        self.fence_ticks.clear();
        sanitize_for_speech(&raw)
    }
}

/// Strip markdown punctuation, links, headings, and bullet markers for natural speech.
fn sanitize_for_speech(raw: &str) -> Option<String> {
    let mut s = String::with_capacity(raw.len());
    let mut chars = raw.chars().peekable();
    while let Some(ch) = chars.next() {
        match ch {
            // Markdown link `[label](url)` -> `label`
            '[' => {
                let mut label = String::new();
                let mut closed = false;
                for c in chars.by_ref() {
                    if c == ']' {
                        closed = true;
                        break;
                    }
                    label.push(c);
                }
                if closed && chars.peek() == Some(&'(') {
                    chars.next();
                    let mut depth = 1usize;
                    for c in chars.by_ref() {
                        match c {
                            '(' => depth += 1,
                            ')' => {
                                depth -= 1;
                                if depth == 0 {
                                    break;
                                }
                            }
                            _ => {}
                        }
                    }
                    s.push_str(&label);
                } else {
                    s.push_str(&label);
                }
            }
            '*' | '_' | '#' | '>' | '`' => {}
            _ => s.push(ch),
        }
    }
    let collapsed = s.split_whitespace().collect::<Vec<_>>().join(" ");
    let has_alnum = collapsed.chars().any(|c| c.is_alphanumeric());
    has_alnum.then_some(collapsed)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chunker_flushes_sentences_and_strips_code_and_markdown() {
        let mut c = SpeechChunker::default();
        let mut got = c.push("Done **all** tests! ");
        got.extend(c.push("Check [notes.md](file:///tmp/notes.md).\n"));
        got.extend(c.push("```rust\nlet x = 1;\n```\n"));
        got.extend(c.push("All green"));
        if let Some(tail) = c.finish() {
            got.push(tail);
        }
        assert_eq!(got, vec!["Done all tests!", "Check notes.md.", "All green"]);
    }
}
