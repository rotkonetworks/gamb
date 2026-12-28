//! `gamb doctor` — the effective configuration and auth state, as a
//! preflight check.

use std::io::{self, Write};
use std::path::Path;

use anyhow::Result;
use sakanacode_core::project_config::{ShellBackend, ShellConfig};
use sakanacode_core::providers;

use crate::cli::PermissionMode;
use crate::spawn::{self, ClientSettings};

/// Report the EFFECTIVE configuration (after env resolution and the
/// permission flags) and whether a usable API key exists. Prints to stdout and
/// exits non-zero when no key is found — or when a selected `--engine` fails
/// its load probe — so scripts can use it as a preflight check.
pub async fn run(
    cwd: &Path,
    mode: PermissionMode,
    allow_network: bool,
    client: &ClientSettings,
    engine: Option<&str>,
) -> Result<()> {
    let active_provider = client
        .provider
        .as_deref()
        .and_then(providers::by_id)
        .unwrap_or_else(|| providers::active().clone());
    let generic_base = if client.provider.is_none() {
        sakanacode_core::constants::envkey::var_fallback("GAMB_BASE_URL", "SAKANA_BASE_URL")
            .map(|v| v.trim().to_owned())
            .filter(|v| !v.is_empty())
    } else {
        None
    };
    let base = generic_base.unwrap_or_else(|| active_provider.resolved_base_url());
    let ClientSettings {
        model,
        effort,
        web_search,
        ..
    } = client;

    // Mirror `Client::from_env`'s key resolution: env first, then provider
    // vault slot, then legacy system key.
    let generic_env_key = if client.provider.is_none() {
        sakanacode_core::constants::envkey::var_fallback("GAMB_API_KEY", "SAKANA_API_KEY")
            .map(|v| v.trim().to_owned())
            .filter(|v| !v.is_empty())
    } else {
        None
    };
    let has_env_key = active_provider.api_key_from_env().is_some() || generic_env_key.is_some();
    let pool_summary: Vec<(String, bool)> = if !client.pool.is_empty() {
        let prefs = crate::prefs::load();
        client
            .pool
            .iter()
            .map(|spec| match spawn::resolve_pool_entry(spec, &prefs) {
                Ok((p, model, _)) => {
                    let ready = p.is_loopback()
                        || p.api_key_from_env().is_some()
                        || sakanacode_core::credentials::load_provider_api_key(&p.id).is_some();
                    (
                        format!(
                            "{}:{model}[{}]",
                            p.id,
                            if ready { "ready" } else { "no-key" }
                        ),
                        ready,
                    )
                }
                Err(_) => (format!("{spec}[invalid]"), false),
            })
            .collect()
    } else {
        Vec::new()
    };
    let pool_ready = pool_summary.iter().any(|(_, ready)| *ready);
    let has_key = has_env_key
        || pool_ready
        || sakanacode_core::credentials::load_provider_api_key(&active_provider.id).is_some()
        || (client.provider.is_none() && sakanacode_core::credentials::load_api_key().is_some());
    let in_git = cwd.ancestors().any(|p| p.join(".git").exists());

    // Stop writing after the first error, but finish the preflight checks
    // even when a reader like `head` closes the pipe early.
    let mut output = Ok(());
    macro_rules! report {
        ($($arg:tt)*) => {
            if output.is_ok() {
                output = writeln!(io::stdout(), $($arg)*);
            }
        };
    }

    report!("gamb doctor");
    report!("  version    {}", crate::update::VERSION);
    report!("  install    {}", crate::update::describe());
    report!("  cwd        {}", cwd.display());
    report!(
        "  provider   {} ({})",
        active_provider.id,
        active_provider
            .display_name
            .as_deref()
            .unwrap_or(&active_provider.id)
    );
    if !pool_summary.is_empty() {
        let joined = pool_summary
            .iter()
            .map(|(s, _)| s.as_str())
            .collect::<Vec<_>>()
            .join(" → ");
        report!("  pool       {joined}");
    }
    report!("  base url   {base}");
    report!("  model      {model}");
    report!("  effort     {}", effort.as_deref().unwrap_or("none"));
    report!("  web search {}", if *web_search { "on" } else { "off" });
    report!(
        "  api key    {}",
        if has_key {
            if has_env_key {
                "found (env)"
            } else {
                "found (login)"
            }
        } else if active_provider.is_loopback() {
            "not required (local)"
        } else {
            "MISSING — run `gamb login`"
        }
    );
    let remote_statuses: Vec<String> = providers::all()
        .into_iter()
        .filter(|p| !p.is_loopback())
        .map(|p| {
            let state = if p.api_key_from_env().is_some() {
                "env"
            } else if sakanacode_core::credentials::load_provider_api_key(&p.id).is_some() {
                "vault"
            } else {
                "unset"
            };
            format!("{}:{state}", p.id)
        })
        .collect();
    if !remote_statuses.is_empty() {
        report!("  providers  {}", remote_statuses.join(" "));
    }
    // The same resolution a run performs, so doctor gates on it too.
    let engine_check = spawn::resolve_engine(engine, cwd);
    match &engine_check {
        Ok(choice) => report!("  engine     {}", choice.label),
        Err(e) => report!("  engine     BROKEN — {e:#}"),
    }
    report!("  git repo   {}", if in_git { "yes" } else { "no" });

    // What the sandbox will and won't allow, in plain words — the same
    // policy `policy_for` builds for a session with these flags.
    match mode {
        PermissionMode::ReadOnly => {
            report!("  sandbox    read-only — no writes at all;");
            report!("             reads cover the project and home, minus keys and credentials");
        }
        PermissionMode::WorkspaceWrite => {
            report!("  sandbox    workspace-write — writes stay inside the project;");
            report!("             reads cover the project and home, minus keys and credentials");
        }
        PermissionMode::FullAccess => {
            report!("  sandbox    full-access — NO confinement; everything is readable");
            report!("             and writable, including keys and credentials");
        }
    }
    // Confined modes refuse every shell call on a host that cannot confine it:
    // `bash`, or `powershell` on Windows.
    let shell_cfg = ShellConfig::load_global();
    let shell_bin = shell_cfg.binary();
    let shell_found = find_on_path(&shell_bin);
    report!(
        "  shell      {} ({})",
        match shell_cfg.backend {
            ShellBackend::Bash => "bash",
            ShellBackend::Zish => "zish",
        },
        if let Some(p) = &shell_found {
            p.display().to_string()
        } else {
            format!("NOT FOUND: {shell_bin}")
        }
    );
    if shell_cfg.backend == ShellBackend::Zish {
        if let Some(probe) = probe_zish_version_json(&shell_bin) {
            report!(
                "  zish cap   v{} ({}, proto {}) [{}]",
                probe.version,
                probe.build,
                probe.protocol,
                probe.features.join(",")
            );
            if probe.build == "ReleaseFast" {
                report!("             WARN: ReleaseFast disables bounds/overflow checks; prefer ReleaseSafe");
            }
        }
    }
    if let Some(trace) = &shell_cfg.trace_path {
        report!("  trace      {}", trace.display());
    }
    match std::env::var_os("ZISH_FEAT_PATH") {
        Some(val) if !val.is_empty() => {
            report!("  feat path  {}", Path::new(&val).display());
        }
        _ => report!("  feat path  unset (ZISH_FEAT_PATH)"),
    }
    let py_bins: Vec<&str> = ["python", "python3", "uvx", "pipx"]
        .into_iter()
        .filter(|name| find_on_path(name).is_some())
        .collect();
    if py_bins.is_empty() {
        report!("  zero-py    clean (no python/python3/uvx/pipx on PATH)");
    } else {
        report!(
            "  zero-py    present on PATH: {} (blocked only by policy/guard)",
            py_bins.join(", ")
        );
    }
    if mode != PermissionMode::FullAccess {
        let shell = if cfg!(windows) {
            "powershell"
        } else {
            shell_bin.as_str()
        };
        let policy = spawn::policy_for(mode, cwd, allow_network);
        match sakanacode_core::sandbox::backend(&policy, cwd).await {
            Ok(backend) => report!("             enforced by {backend}"),
            Err(e) => report!(
                "             UNAVAILABLE — {e:#}; `{shell}` is refused (--yolo runs it unconfined)"
            ),
        }
    }
    let network = match (mode, allow_network) {
        (PermissionMode::FullAccess, _) => "allowed (full-access is unconfined)",
        (_, true) => "allowed for commands",
        (_, false) => "denied for commands (--deny-network)",
    };
    report!("  network    {network}");
    match crate::logger::path() {
        Some(path) => report!("  log        {}", path.display()),
        None => report!("  log        none — no home folder"),
    }

    match output {
        Err(e) if e.kind() == io::ErrorKind::BrokenPipe => (),
        result => result?,
    }
    anyhow::ensure!(
        has_key || active_provider.is_loopback(),
        "no API key configured (run `gamb login`)"
    );
    engine_check.map(drop)
}

fn find_on_path(program: &str) -> Option<std::path::PathBuf> {
    let candidate = Path::new(program);
    if candidate.is_absolute() || candidate.components().count() > 1 {
        return candidate.is_file().then(|| candidate.to_path_buf());
    }
    let path_var = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path_var) {
        let full = dir.join(program);
        if full.is_file() {
            return Some(full);
        }
    }
    None
}

#[derive(serde::Deserialize)]
struct ZishVersionInfo {
    #[serde(default)]
    version: String,
    #[serde(default)]
    build: String,
    #[serde(default)]
    protocol: u32,
    #[serde(default)]
    features: Vec<String>,
}

fn probe_zish_version_json(bin: &str) -> Option<ZishVersionInfo> {
    let out = std::process::Command::new(bin)
        .args(["--version", "--json"])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    serde_json::from_slice(&out.stdout).ok()
}
