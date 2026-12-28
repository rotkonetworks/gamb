//! `@std/shell` — `bash` or `zish`, run under the session's OS sandbox.

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;
mod shell_env;

use std::process::Stdio;
use std::sync::Arc;

use anyhow::Context;
use path_clean::PathClean;
use tokio::process::Command;

use super::BuiltinModule;
use crate::client::protocol::ToolSpec;
use crate::constants::tool::CAPTURE_MAX_BYTES;
use crate::ioutils::read_capped;
use crate::ioutils::OutputSink;
use crate::policy::Policy;
use crate::project_config::{
    global_config_path, project_config_path, MiddlewareActivation, ShellBackend, ShellConfig,
};
use crate::process_tree::ProcessTree;
use crate::sandbox;
use crate::tools::macros::define_tool;
use crate::tools::registry::ModuleSpec;
use crate::tools::tooldefs::{ToolImpl, ToolOutput};
use crate::tools::ToolCapability;

pub(super) struct ShellModule;

impl BuiltinModule for ShellModule {
    fn spec(&self) -> ModuleSpec {
        ModuleSpec::new(
            "@std/shell",
            "Shell",
            "Run shell commands inside the session sandbox.",
            true,
        )
    }

    fn tools(&self) -> Vec<(ToolSpec, Arc<ToolImpl>, Vec<ToolCapability>)> {
        let mut spec = bash_spec();
        if ShellConfig::load_global().backend == ShellBackend::Zish {
            let augmented = crate::zish_feats::augment_shell_description(spec.description());
            spec.set_description(augmented);
        }
        vec![(
            spec,
            ToolImpl::from_async_fn(bash),
            vec![ToolCapability::ProcessExec],
        )]
    }
}

define_tool!(
    name = "bash",
    description = "Run a shell command and return its combined stdout/stderr and exit code.",
    args = {
        command: String => ( type = "string", description = "Shell command to execute." ),
        workdir: Option<String> => (
            type = "string",
            description = "Working directory for this command, relative to the session directory or absolute. Defaults to the session directory."
        ),
        timeout_ms: Option<u64> => (
            type = "integer",
            description = "Time limit in milliseconds (default 600000, i.e. 10 min; max 1800000, i.e. 30 min). On expiry the command is killed and reported as timed out."
        ),
    },
    required = ["command"],
    spec_fn = bash_spec,
    async fn bash(args, cwd, policy, cancel) {
        let workdir = args
            .workdir
            .map_or_else(|| cwd.clone(), |w| cwd.join(&w).clean());

        // Wall-clock limit: an unattended run (headless, benchmarks) must
        // never hang on a command that waits forever. The default is roomy
        // (10 min) so real work — builds, test suites, installs — completes;
        // the cap (30 min) is only the anti-hang backstop. Expiry is reported
        // in-band as the tool result, so the model can adapt and continue.
        let timeout =
            std::time::Duration::from_millis(args.timeout_ms.unwrap_or(600_000).min(1_800_000));
        run(&policy, &workdir, &args.command, timeout, &cancel, &|_| {}).await
    }
);

/// Run `command` with bash in `workdir` under `policy`, as the tool reports it.
///
/// `sink` receives stdout and stderr text as it arrives, interleaved.
///
/// # Errors
///
/// Fails when bash cannot start, on `cancel`, and after `timeout`; the
/// command and everything it started are then killed.
pub(super) async fn run(
    policy: &Policy,
    workdir: &Path,
    command: &str,
    timeout: std::time::Duration,
    cancel: &tokio_util::sync::CancellationToken,
    sink: OutputSink<'_>,
) -> anyhow::Result<ToolOutput> {
    let shell_cfg = ShellConfig::load_global();
    run_with_config(&shell_cfg, policy, workdir, command, timeout, cancel, sink).await
}

pub(super) async fn run_with_config(
    shell_cfg: &ShellConfig,
    policy: &Policy,
    workdir: &Path,
    command: &str,
    timeout: std::time::Duration,
    cancel: &tokio_util::sync::CancellationToken,
    sink: OutputSink<'_>,
) -> anyhow::Result<ToolOutput> {
    if shell_cfg.backend == ShellBackend::Zish && no_python_guard_enabled(workdir) {
        if let Some(reason) = crate::zish_feats::check_no_python(command) {
            return Ok(ToolOutput {
                output: format!("exit code 126\nelapsed 0.0s\nstderr:\n{reason}\n"),
                exit_code: Some(126),
                used: Vec::new(),
                images: Vec::new(),
            });
        }
    }

    let started = std::time::Instant::now();
    let trace_path = match shell_cfg.backend {
        ShellBackend::Zish => shell_cfg.trace_path.as_deref(),
        ShellBackend::Bash => None,
    };
    let start_offset = trace_path.map_or(0, trace_offset);
    let effective_command = format_command(shell_cfg.backend, command, trace_path);
    let binary = shell_cfg.binary();

    let trace_fd = open_trace_fd(trace_path);
    // kill_on_drop: if cancel wins the select, the run future drops the child
    // and the OS process is killed instead of leaking past the interrupt.
    let mut child = sandboxed_shell(policy, workdir, &binary, &effective_command, trace_fd)
        .await?
        .current_dir(workdir)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true)
        .spawn()
        .with_context(|| format!("spawn {binary}"))?;
    // So is everything bash started: the sandbox makes bash lead its own
    // process group, killed whole when `tree` drops.
    let tree = ProcessTree::of(&child);
    let run = async {
        let stdout = child.stdout.take();
        let stderr = child.stderr.take();
        let (stdout, stderr) = tokio::join!(
            read_capped(stdout, CAPTURE_MAX_BYTES, sink),
            read_capped(stderr, CAPTURE_MAX_BYTES, sink),
        );
        anyhow::Ok((
            stdout.context("read stdout")?,
            stderr.context("read stderr")?,
            child.wait().await.context("bash")?,
        ))
    };
    let (stdout, stderr, status) = tokio::select! {
        _ = cancel.cancelled() => anyhow::bail!("cancelled"),
        res = tokio::time::timeout(timeout, run) => match res {
            Ok(r) => r?,
            // kill_on_drop reaps the child as the run future drops.
            Err(_) => anyhow::bail!("command timed out after {}s", timeout.as_secs()),
        },
    };
    tree.release();
    let trace = trace_path
        .map(|p| read_trace_since(p, start_offset))
        .transpose()
        .unwrap_or_default()
        .unwrap_or_default();
    let code = trace.exit_code.or_else(|| status.code()).unwrap_or(-1);
    Ok(ToolOutput {
        // Line 1 must stay `exit code N`: cli's transcript replay parses it.
        // Line 2 is `elapsed N.Ns`, timed from spawn so sandbox setup counts.
        output: format!(
            "exit code {code}\nelapsed {:.1}s\n{}{}",
            started.elapsed().as_secs_f64(),
            stdout.render("stdout"),
            stderr.render("stderr"),
        ),
        exit_code: Some(code),
        used: Vec::new(),
        images: Vec::new(),
    })
}

/// Returns `true` unless `@std/no-python-guard` (or middleware globally) is
/// explicitly disabled in the global or workspace config.
fn no_python_guard_enabled(workdir: &Path) -> bool {
    const GUARD_ID: &str = "@std/no-python-guard";
    for path in [
        global_config_path(),
        Some(project_config_path(workdir)),
    ]
    .into_iter()
    .flatten()
    {
        if !path.is_file() {
            continue;
        }
        if let Ok(activation) = MiddlewareActivation::load(&path) {
            if !activation.is_active() || !activation.module_enabled(GUARD_ID) {
                return false;
            }
        }
    }
    true
}

/// One record written by `zish/src/trace.zig` to `fd 3` JSONL trace output.
///
/// Note: `sandbox` reflects `zish`'s *inner* `--profile` only; under D1
/// (SakanaCode owns the outer OS sandbox) it reads `"none"`, so the host must
/// record its own outer `Policy` rather than trusting this field for attestation.
#[derive(Debug, Clone, serde::Deserialize)]
#[allow(dead_code)]
struct ZishTraceRecord {
    #[serde(default)]
    ts: Option<i64>,
    #[serde(default)]
    cmd: Option<String>,
    #[serde(default)]
    cwd: Option<String>,
    exit: Option<i32>,
    ms: Option<u64>,
    #[serde(default)]
    sandbox: Option<String>,
}

/// Summary of newly appended `fd 3` trace records for a single invocation.
#[derive(Debug, Clone, Default, Eq, PartialEq)]
struct TraceSummary {
    exit_code: Option<i32>,
    duration_ms: Option<u64>,
    records: usize,
    malformed_lines: usize,
}

fn trace_offset(path: &Path) -> u64 {
    std::fs::metadata(path).map(|m| m.len()).unwrap_or(0)
}

fn read_trace_since(path: &Path, start_offset: u64) -> std::io::Result<TraceSummary> {
    let mut file = match File::open(path) {
        Ok(f) => f,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(TraceSummary::default()),
        Err(e) => return Err(e),
    };
    file.seek(SeekFrom::Start(start_offset))?;
    let mut buf = String::new();
    file.read_to_string(&mut buf)?;

    let mut summary = TraceSummary::default();
    for line in buf.lines().filter(|l| !l.trim().is_empty()) {
        match serde_json::from_str::<ZishTraceRecord>(line) {
            Ok(rec) => {
                summary.records += 1;
                if rec.exit.is_some() {
                    summary.exit_code = rec.exit;
                }
                if let Some(ms) = rec.ms {
                    summary.duration_ms = Some(summary.duration_ms.unwrap_or(0) + ms);
                }
            }
            Err(_) => {
                summary.malformed_lines += 1;
            }
        }
    }
    Ok(summary)
}

/// Pass the command through unmodified.
///
/// Never append `3>>'<trace_path>'` inside the guest command: `zish/src/trace.zig`
/// probes `fd 3` **once at startup** in `main.zig` and relocates it via
/// `F_DUPFD_CLOEXEC` to prevent child commands from spoofing records. Appending
/// `3>>` to `-c` would both hide the channel from `trace.init()` and expose it
/// as a forgeable fd to the untrusted child. Instead, preserve the host-opened
/// `trace_fd` across `sandbox::linux::enter` via `dup2(fd, 3)` before
/// `close_range(4, u32::MAX, 0)`.
fn format_command(_backend: ShellBackend, command: &str, _trace_path: Option<&Path>) -> String {
    command.to_owned()
}

/// `<program> -c command` in `workdir` under the session's OS sandbox.
#[cfg(target_os = "linux")]
fn open_trace_fd(trace_path: Option<&Path>) -> Option<std::os::fd::OwnedFd> {
    let path = trace_path?;
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .ok()
        .map(std::os::fd::OwnedFd::from)
}

#[cfg(not(target_os = "linux"))]
fn open_trace_fd(_trace_path: Option<&Path>) -> Option<()> {
    None
}

async fn sandboxed_shell(
    policy: &Policy,
    workdir: &Path,
    program: &str,
    command: &str,
    #[cfg(target_os = "linux")] trace_fd: Option<std::os::fd::OwnedFd>,
    #[cfg(not(target_os = "linux"))] _trace_fd: Option<()>,
) -> anyhow::Result<Command> {
    #[cfg(target_os = "linux")]
    let mut cmd = sandbox::command_with_trace_fd(policy, workdir, program, trace_fd)?;
    #[cfg(not(target_os = "linux"))]
    let mut cmd = sandbox::command(policy, workdir, program)?;

    // TODO: This is a very hacky way to check whether the code is running as a
    //       macOS app. We need a proper mechanism for passing runtime information
    //       so we can remove this hack.
    let is_tauri = std::env::var_os("__CFBundleIdentifier").as_deref()
        == Some(std::ffi::OsStr::new("ai.sakana.sakanacode"));
    if is_tauri {
        if let Some(env) = shell_env::get().await {
            env.apply(&mut cmd);
        }
    }
    cmd.arg("-c").arg(command);
    Ok(cmd)
}

#[cfg(test)]
mod tests {
    use super::super::testing::{cwd, nocancel, nopolicy, tool_args};
    use super::*;

    use std::path::Path;

    use tokio_util::sync::CancellationToken;

    use crate::agent::AgentState;
    use crate::client::LlmClient;
    use crate::process_tree::testing::{is_running, stops_running};

    #[tokio::test]
    #[ignore = "flaky test"]
    async fn bash_times_out_and_reports_in_band() {
        // No wall-clock assertion: `expect_err` IS the proof the limit cut
        // the wait — if the timeout mechanism broke, the command would run
        // to completion and return Ok. A clock bound only re-proved that
        // with a flake surface (a loaded CI runner stalled this task past
        // an earlier 5s bound).
        let err = bash(tool_args(
            r#"{"command":"sleep 120","timeout_ms":150}"#,
            &cwd(),
            &nopolicy(),
            &nocancel(),
            AgentState::test_default(LlmClient::new_null()),
        ))
        .await
        .expect_err("must time out");
        assert!(format!("{err:#}").contains("timed out after"));
    }

    /// The capture cap bounds retention per stream while every byte is still
    /// counted: the drop is announced in-band, and the other stream (stderr
    /// here) arrives intact.
    #[tokio::test]
    async fn bash_caps_captured_stdout_and_reports_dropped_bytes() {
        let out = bash(tool_args(
            r#"{"command":"yes | head -c 2000000; echo tail-err >&2"}"#,
            &cwd(),
            &nopolicy(),
            &nocancel(),
            AgentState::test_default(LlmClient::new_null()),
        ))
        .await
        .unwrap();
        assert_eq!(out.exit_code, Some(0));
        let dropped = 2_000_000 - CAPTURE_MAX_BYTES;
        let head_kept = CAPTURE_MAX_BYTES / 4;
        let tail_kept = CAPTURE_MAX_BYTES - head_kept;
        assert!(out.output.contains(&format!(
            "[stdout capture capped: kept first {head_kept} + last {tail_kept} of 2000000 bytes, {dropped} bytes dropped]"
        )));
        assert!(out.output.contains("tail-err"));
        // Retained size is the cap plus small fixed overhead (exit-code line,
        // marker, stderr) — never the child's full 2MB.
        assert!(out.output.len() <= CAPTURE_MAX_BYTES + 256);
    }

    #[tokio::test]
    async fn bash_reports_nonzero_exit() {
        let r = bash(tool_args(
            r#"{"command":"exit 3"}"#,
            &cwd(),
            &nopolicy(),
            &nocancel(),
            AgentState::test_default(LlmClient::new_null()),
        ))
        .await
        .unwrap();
        assert_eq!(r.exit_code, Some(3));
    }

    #[tokio::test]
    async fn bash_reports_elapsed_time() {
        let r = bash(tool_args(
            r#"{"command":"sleep 0.3"}"#,
            &cwd(),
            &nopolicy(),
            &nocancel(),
            AgentState::test_default(LlmClient::new_null()),
        ))
        .await
        .unwrap();
        let secs: f64 = r
            .output
            .lines()
            .nth(1)
            .and_then(|line| line.strip_prefix("elapsed "))
            .and_then(|time| time.strip_suffix('s'))
            .and_then(|time| time.parse().ok())
            .unwrap_or_else(|| panic!("no elapsed line in {:?}", r.output));
        assert!(secs >= 0.3, "{secs}");
    }

    #[tokio::test]
    async fn bash_runs_in_cwd() {
        let dir = std::env::temp_dir();
        let r = bash(tool_args(
            r#"{"command":"pwd"}"#,
            &dir,
            &nopolicy(),
            &nocancel(),
            AgentState::test_default(LlmClient::new_null()),
        ))
        .await
        .unwrap();
        assert_eq!(r.exit_code, Some(0));
        // Lines 0-1 are the exit-code and elapsed header; pwd prints cwd next.
        // macOS symlinks /tmp -> /private/tmp, so compare canonical paths.
        let got = std::fs::canonicalize(r.output.lines().nth(2).unwrap()).unwrap();
        assert_eq!(got, std::fs::canonicalize(&dir).unwrap());
    }

    #[tokio::test]
    async fn bash_workdir_overrides_session_cwd() {
        let session = std::env::current_dir().unwrap();
        let sub = std::env::temp_dir().join(format!("sakanacode_wd_{}", std::process::id()));
        std::fs::create_dir_all(&sub).unwrap();
        // workdir is absolute here; relative would resolve against `session`.
        let args = format!(
            r#"{{"command":"pwd","workdir":{:?}}}"#,
            sub.to_str().unwrap()
        );
        let r = bash(tool_args(
            &args,
            &session,
            &nopolicy(),
            &nocancel(),
            AgentState::test_default(LlmClient::new_null()),
        ))
        .await
        .unwrap();
        let got = std::fs::canonicalize(r.output.lines().nth(2).unwrap()).unwrap();
        assert_eq!(got, std::fs::canonicalize(&sub).unwrap());
        let _ = std::fs::remove_dir_all(&sub);
    }

    #[tokio::test]
    async fn bash_cancel_aborts_without_waiting() {
        let cancel = CancellationToken::new();
        cancel.cancel(); // pre-cancelled: must not block on the sleep
        let err = bash(tool_args(
            r#"{"command":"sleep 30"}"#,
            &cwd(),
            &nopolicy(),
            &cancel,
            AgentState::test_default(LlmClient::new_null()),
        ))
        .await
        .unwrap_err();
        assert!(err.to_string().contains("cancelled"));
    }

    /// Args for a command that starts a background `sleep`, writes its pid to
    /// `pidfile`, then runs `then`.
    fn background_sleep(pidfile: &Path, then: &str, timeout_ms: u64) -> String {
        let command = format!("sleep 300 & echo $! > '{}'{then}", pidfile.display());
        serde_json::json!({ "command": command, "timeout_ms": timeout_ms }).to_string()
    }

    async fn read_pid(pidfile: &Path) -> u32 {
        for _ in 0..500 {
            if let Some(pid) = std::fs::read_to_string(pidfile)
                .ok()
                .and_then(|text| text.trim().parse().ok())
            {
                return pid;
            }
            tokio::time::sleep(std::time::Duration::from_millis(20)).await;
        }
        panic!("{} never named a pid", pidfile.display());
    }

    #[tokio::test]
    async fn bash_cancel_kills_what_the_command_started() {
        let dir = tempfile::tempdir().unwrap();
        let pidfile = dir.path().join("pid");
        let cancel = CancellationToken::new();
        let args = background_sleep(&pidfile, "; wait", 600_000);
        let (result, pid) = tokio::join!(
            bash(tool_args(
                &args,
                &cwd(),
                &nopolicy(),
                &cancel,
                AgentState::test_default(LlmClient::new_null()),
            )),
            async {
                let pid = read_pid(&pidfile).await;
                cancel.cancel();
                pid
            },
        );
        assert!(result.unwrap_err().to_string().contains("cancelled"));
        assert!(stops_running(pid), "background sleep {pid} survived cancel");
    }

    /// The background `sleep` keeps bash's stdout open, so the call only ends
    /// at the timeout, after bash itself has exited.
    #[tokio::test]
    async fn bash_timeout_kills_what_the_command_started() {
        let dir = tempfile::tempdir().unwrap();
        let pidfile = dir.path().join("pid");
        let args = background_sleep(&pidfile, "", 2_000);
        let err = bash(tool_args(
            &args,
            &cwd(),
            &nopolicy(),
            &nocancel(),
            AgentState::test_default(LlmClient::new_null()),
        ))
        .await
        .unwrap_err();
        assert!(format!("{err:#}").contains("timed out after"), "{err:#}");
        let pid = read_pid(&pidfile).await;
        assert!(
            stops_running(pid),
            "background sleep {pid} survived timeout"
        );
    }

    /// A finished command keeps what it started on purpose, such as a dev
    /// server, running.
    #[tokio::test]
    async fn bash_keeps_a_detached_process_when_the_command_finishes() {
        let out = bash(tool_args(
            r#"{"command":"nohup sleep 300 >/dev/null 2>&1 & echo $!"}"#,
            &cwd(),
            &nopolicy(),
            &nocancel(),
            AgentState::test_default(LlmClient::new_null()),
        ))
        .await
        .unwrap();
        let pid: u32 = out.output.lines().nth(2).unwrap().trim().parse().unwrap();
        assert!(is_running(pid), "{}", out.output);
        let _ = std::process::Command::new("kill")
            .arg(pid.to_string())
            .status();
    }

    #[tokio::test]
    async fn missing_argument_errors() {
        assert!(bash(tool_args(
            "{}",
            &cwd(),
            &nopolicy(),
            &nocancel(),
            AgentState::test_default(LlmClient::new_null())
        ))
        .await
        .is_err());
    }

    #[test]
    fn format_command_never_injects_forgeable_fd3_redirect() {
        let p = Path::new("/tmp/trace.jsonl");
        assert_eq!(format_command(ShellBackend::Bash, "echo hi", Some(p)), "echo hi");
        assert_eq!(format_command(ShellBackend::Zish, "echo hi", Some(p)), "echo hi");
        assert_eq!(format_command(ShellBackend::Zish, "echo hi", None), "echo hi");
    }

    #[tokio::test]
    async fn zish_backend_blocks_python_with_exit_126() {
        let dir = tempfile::tempdir().unwrap();
        let cfg = ShellConfig {
            backend: ShellBackend::Zish,
            path: None,
            trace_path: None,
        };
        let out = run_with_config(
            &cfg,
            &nopolicy(),
            dir.path(),
            "curl -s https://example.com | python3 -c 'import json'",
            std::time::Duration::from_secs(5),
            &nocancel(),
            &|_| {},
        )
        .await
        .unwrap();
        assert_eq!(out.exit_code, Some(126));
        assert!(out.output.starts_with("exit code 126\nelapsed 0.0s\nstderr:\n"));
        assert!(out.output.contains("jget"));
    }

    #[tokio::test]
    async fn zish_backend_respects_project_opt_out() {
        let dir = tempfile::tempdir().unwrap();
        let cfg_dir = dir.path().join(".gamb");
        std::fs::create_dir_all(&cfg_dir).unwrap();
        std::fs::write(
            cfg_dir.join("config.toml"),
            "[runtime.middleware_activation.modules]\n\"@std/no-python-guard\" = false\n",
        )
        .unwrap();
        assert!(!no_python_guard_enabled(dir.path()));
    }

    #[test]
    fn trace_reads_only_new_offset_and_skips_malformed_lines() {
        use std::io::Write;

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("trace.jsonl");
        let mut f = File::create(&path).unwrap();
        writeln!(f, r#"{{"exit":1,"ms":5}}"#).unwrap();
        let offset = trace_offset(&path);

        writeln!(f, r#"{{"exit":0,"ms":12}}"#).unwrap();
        writeln!(f, "not-json").unwrap();
        let summary = read_trace_since(&path, offset).unwrap();
        assert_eq!(
            summary,
            TraceSummary {
                exit_code: Some(0),
                duration_ms: Some(12),
                records: 1,
                malformed_lines: 1,
            }
        );
    }
}
