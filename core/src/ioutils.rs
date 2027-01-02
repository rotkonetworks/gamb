//! I/O helpers shared by file and process-output code.

use std::fs::OpenOptions;
use std::io::{self, BufRead, Write as _};
use std::path::Path;

use anyhow::Context as _;
use tokio::io::{AsyncRead, AsyncReadExt as _};
use tokio_util::sync::CancellationToken;

/// Atomically replace the file at `path` with `contents`.
///
/// Missing parent directories are created. The new contents go to a temporary
/// sibling and are renamed over `path`, so a reader sees either the old file
/// or the new one, never a partial write.
///
/// # Errors
///
/// When the parent directory cannot be created, the temporary file cannot be
/// written, or the rename fails.
pub fn write_atomic(path: &Path, contents: &[u8]) -> io::Result<()> {
    write_atomic_with(path, contents, false)
}

/// Atomically replace `path` with a file only its owner can read on Unix.
///
/// This is [`write_atomic`] with mode `0600` for the replacement. The
/// destination's old permissions are not preserved; a new file replaces it.
///
/// # Errors
///
/// The same cases as [`write_atomic`].
pub fn write_atomic_private(path: &Path, contents: &[u8]) -> io::Result<()> {
    write_atomic_with(path, contents, true)
}

fn write_atomic_with(path: &Path, contents: &[u8], private: bool) -> io::Result<()> {
    let file_name = path
        .file_name()
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "path names no file"))?;
    if let Some(parent) = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
    {
        std::fs::create_dir_all(parent)?;
    }
    // A random nonce keeps concurrent writers apart. `create_new` then refuses
    // a name another process planted instead of writing through it.
    let nonce: u64 = rand::random();
    let temporary =
        path.with_file_name(format!(".{}.{nonce:016x}.tmp", file_name.to_string_lossy()));
    let result = (|| {
        let mut options = OpenOptions::new();
        options.write(true).create_new(true);
        #[cfg(unix)]
        if private {
            use std::os::unix::fs::OpenOptionsExt as _;
            options.mode(0o600);
        }
        #[cfg(not(unix))]
        let _ = private;
        let mut file = options.open(&temporary)?;
        file.write_all(contents)?;
        file.sync_all()?;
        // Windows cannot rename a file that is still open.
        drop(file);
        std::fs::rename(&temporary, path)
    })();
    if result.is_err() {
        let _ = std::fs::remove_file(&temporary);
    }
    result
}

/// Process output captured up to a byte cap, preserving BOTH the head (25%)
/// and the tail (75%) so compiler errors and test summaries at the end of a
/// noisy command are never discarded.
pub struct CappedCapture {
    head: Vec<u8>,
    tail: Vec<u8>,
    total: u64,
}

impl CappedCapture {
    /// Render the captured text with a truncation note when bytes were dropped.
    ///
    /// `name` labels the stream in the note, such as `stdout` or `stderr`.
    pub fn render(&self, name: &str) -> String {
        let kept_len = self.head.len() + self.tail.len();
        let dropped = self.total.saturating_sub(kept_len as u64);
        if dropped == 0 {
            if self.tail.is_empty() {
                return String::from_utf8_lossy(&self.head).into_owned();
            }
            let mut combined = Vec::with_capacity(kept_len);
            combined.extend_from_slice(&self.head);
            combined.extend_from_slice(&self.tail);
            return String::from_utf8_lossy(&combined).into_owned();
        }
        let head_text = String::from_utf8_lossy(&self.head);
        let tail_text = String::from_utf8_lossy(&self.tail);
        format!(
            "{head_text}\n[{name} capture capped: kept first {} + last {} of {} bytes, {dropped} bytes dropped]\n{tail_text}",
            self.head.len(),
            self.tail.len(),
            self.total,
        )
    }
}

/// Receives a process's output as it is read, before the cap. Each stream
/// hands over whole characters only, so two streams can share one sink.
pub type OutputSink<'a> = &'a (dyn Fn(&str) + Send + Sync);

/// Read `stream` to EOF, keeping at most `cap` bytes and showing `sink` all
/// of it.
///
/// The whole stream is consumed so a child cannot block on a full pipe; bytes
/// beyond `cap` are counted but not retained.
///
/// # Errors
///
/// When reading the stream fails.
pub async fn read_capped<R>(
    stream: Option<R>,
    cap: usize,
    sink: OutputSink<'_>,
) -> io::Result<CappedCapture>
where
    R: AsyncRead + Unpin,
{
    let head_cap = if cap == usize::MAX {
        usize::MAX
    } else {
        cap / 4
    };
    let tail_cap = if cap == usize::MAX {
        0
    } else {
        cap.saturating_sub(head_cap)
    };
    let mut capture = CappedCapture {
        head: Vec::new(),
        tail: Vec::new(),
        total: 0,
    };
    let mut capped = false;
    let Some(mut stream) = stream else {
        return Ok(capture);
    };
    let mut chunk = vec![0u8; 8192];
    // The bytes of a character whose end has not been read yet.
    let mut held = Vec::new();
    loop {
        let n = stream.read(&mut chunk).await?;
        if n == 0 {
            break;
        }
        held.extend_from_slice(&chunk[..n]);
        let whole = held.len() - unfinished_tail(&held);
        sink(&String::from_utf8_lossy(&held[..whole]));
        held.drain(..whole);
        capture.total += n as u64;

        let slice = &chunk[..n];
        if head_cap == usize::MAX {
            capture.head.extend_from_slice(slice);
            continue;
        }
        if !capped && capture.head.len() + slice.len() <= head_cap {
            capture.head.extend_from_slice(slice);
            continue;
        }
        let head_room = head_cap.saturating_sub(capture.head.len());
        let overflow = if head_room > 0 && !capped {
            capture.head.extend_from_slice(&slice[..head_room]);
            &slice[head_room..]
        } else {
            slice
        };
        if !overflow.is_empty() {
            if !capped && capture.tail.len() + overflow.len() <= tail_cap {
                capture.tail.extend_from_slice(overflow);
                if capture.head.len() + capture.tail.len() >= cap {
                    capped = true;
                }
            } else {
                capped = true;
                if tail_cap > 0 {
                    if overflow.len() >= tail_cap {
                        capture.tail.clear();
                        capture
                            .tail
                            .extend_from_slice(&overflow[overflow.len() - tail_cap..]);
                    } else {
                        let excess = (capture.tail.len() + overflow.len()).saturating_sub(tail_cap);
                        if excess > 0 {
                            capture.tail.drain(..excess);
                        }
                        capture.tail.extend_from_slice(overflow);
                    }
                }
            }
        }
    }
    if !held.is_empty() {
        sink(&String::from_utf8_lossy(&held));
    }
    Ok(capture)
}

/// How many bytes at the end of `bytes` start a character and do not finish it.
fn unfinished_tail(bytes: &[u8]) -> usize {
    for back in 1..=bytes.len().min(3) {
        let needs = match bytes[bytes.len() - back] {
            0xC0..=0xDF => 2,
            0xE0..=0xEF => 3,
            0xF0..=0xF7 => 4,
            // A continuation byte: its lead is further back.
            0x80..=0xBF => continue,
            _ => return 0,
        };
        return if needs > back { back } else { 0 };
    }
    0
}

/// Read one line, failing if it exceeds `max_bytes`.
///
/// Returns the number of bytes read, including the delimiter. Returns `0` at
/// EOF. The line is appended to `line` by [`BufRead::read_line`].
///
/// # Errors
///
/// When reading fails or the line exceeds `max_bytes`.
pub fn read_bounded_line<R: BufRead>(
    reader: &mut R,
    line: &mut String,
    max_bytes: usize,
) -> Result<usize, String> {
    let mut total = 0usize;
    loop {
        let read = reader
            .read_line(line)
            .map_err(|e| format!("read failed: {e}"))?;
        if read == 0 {
            return Ok(total);
        }
        total += read;
        if total > max_bytes {
            return Err(format!("response line exceeds {max_bytes} bytes"));
        }
        if line.ends_with('\n') {
            return Ok(total);
        }
    }
}

/// Collect both process outputs and the exit code under a deadline.
///
/// Reading continues to EOF for each stream. `cap` bounds each retained
/// capture; `None` keeps every byte. `sink` is shown both streams as they
/// arrive. On cancellation or timeout, the caller must drop the process to
/// stop it.
///
/// # Errors
///
/// When reading or waiting fails, the command is cancelled, or the timeout
/// expires.
#[allow(unused, reason = "currently only the Windows build uses it")]
pub async fn collect_process_outputs<O, E, W>(
    stdout: Option<O>,
    stderr: Option<E>,
    cap: Option<usize>,
    wait: W,
    cancel: &CancellationToken,
    timeout: std::time::Duration,
    sink: OutputSink<'_>,
) -> anyhow::Result<(CappedCapture, CappedCapture, i32)>
where
    O: AsyncRead + Unpin,
    E: AsyncRead + Unpin,
    W: std::future::Future<Output = std::io::Result<i32>>,
{
    let cap = cap.unwrap_or(usize::MAX);
    let run = async {
        let stdout = read_capped(stdout, cap, sink);
        let stderr = read_capped(stderr, cap, sink);
        let (stdout, stderr, code) = tokio::join!(stdout, stderr, wait);
        anyhow::Ok((
            stdout.context("read stdout")?,
            stderr.context("read stderr")?,
            code.context("wait for process")?,
        ))
    };
    tokio::select! {
        _ = cancel.cancelled() => anyhow::bail!("cancelled"),
        res = tokio::time::timeout(timeout, run) => match res {
            Ok(r) => r,
            Err(_) => anyhow::bail!("command timed out after {}s", timeout.as_secs()),
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn write_atomic_creates_parents_and_replaces_the_target() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("nested").join("file.json");
        write_atomic(&path, b"first").unwrap();
        write_atomic(&path, b"second").unwrap();

        assert_eq!(std::fs::read(&path).unwrap(), b"second");
        assert_eq!(
            std::fs::read_dir(path.parent().unwrap()).unwrap().count(),
            1,
            "the temporary file is gone"
        );
    }

    #[cfg(unix)]
    #[test]
    fn write_atomic_private_is_owner_only() {
        use std::os::unix::fs::PermissionsExt as _;

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("secret");
        write_atomic_private(&path, b"secret").unwrap();

        let mode = std::fs::metadata(&path).unwrap().permissions().mode();
        assert_eq!(mode & 0o777, 0o600);
    }

    #[tokio::test]
    async fn read_capped_keeps_the_head_and_tail_and_counts_dropped_bytes() {
        let capture = read_capped(Some(&b"abcdefgh"[..]), 4, &|_| {}).await.unwrap();

        assert_eq!(
            capture.render("stdout"),
            "a\n[stdout capture capped: kept first 1 + last 3 of 8 bytes, 4 bytes dropped]\nfgh"
        );
    }

    /// A character split across two reads reaches the sink whole, and an
    /// invalid byte before it does not cost it.
    #[tokio::test]
    async fn read_capped_shows_the_sink_whole_characters() {
        let (mut tx, rx) = tokio::io::duplex(8);
        let seen = std::sync::Mutex::new(String::new());
        let sink = |text: &str| seen.lock().unwrap().push_str(text);
        let write = async {
            use tokio::io::AsyncWriteExt as _;
            let bytes = b"a\xff\xe6\x97\xa5";
            tx.write_all(&bytes[..3]).await.unwrap();
            tx.flush().await.unwrap();
            tokio::task::yield_now().await;
            tx.write_all(&bytes[3..]).await.unwrap();
            drop(tx);
        };
        let (capture, ()) = tokio::join!(read_capped(Some(rx), 1024, &sink), write);
        assert_eq!(capture.unwrap().total, 5);
        assert_eq!(seen.into_inner().unwrap(), "a\u{fffd}日");
    }

    #[test]
    fn read_bounded_line_enforces_the_limit() {
        let mut line = String::new();
        let mut reader = std::io::Cursor::new(b"abc\n");
        assert_eq!(read_bounded_line(&mut reader, &mut line, 4).unwrap(), 4);
        assert_eq!(line, "abc\n");

        let mut line = String::new();
        let mut reader = std::io::Cursor::new(b"abcdef");
        let error = read_bounded_line(&mut reader, &mut line, 3).unwrap_err();
        assert!(error.contains("exceeds 3 bytes"), "{error}");
    }

    #[tokio::test]
    async fn collect_process_outputs_returns_both_captures_and_the_code() {
        let wait = async { Ok::<i32, std::io::Error>(7) };
        let cancel = CancellationToken::new();

        let (stdout, stderr, code) = collect_process_outputs(
            Some(&b"out"[..]),
            Some(&b"err"[..]),
            None,
            wait,
            &cancel,
            std::time::Duration::from_secs(1),
            &|_| {},
        )
        .await
        .unwrap();

        assert_eq!(stdout.render("stdout"), "out");
        assert_eq!(stderr.render("stderr"), "err");
        assert_eq!(code, 7);
    }

    #[tokio::test]
    async fn collect_process_outputs_applies_the_cap() {
        let wait = async { Ok::<i32, std::io::Error>(0) };
        let cancel = CancellationToken::new();

        let (stdout, stderr, _) = collect_process_outputs(
            Some(&b"out"[..]),
            Some(&b"err"[..]),
            Some(2),
            wait,
            &cancel,
            std::time::Duration::from_secs(1),
            &|_| {},
        )
        .await
        .unwrap();

        assert_eq!(
            stdout.render("stdout"),
            "\n[stdout capture capped: kept first 0 + last 2 of 3 bytes, 1 bytes dropped]\nut"
        );
        assert_eq!(
            stderr.render("stderr"),
            "\n[stderr capture capped: kept first 0 + last 2 of 3 bytes, 1 bytes dropped]\nrr"
        );
    }
}
