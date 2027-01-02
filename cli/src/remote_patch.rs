//! CLI runner for `gamb delegate` — remote web-agent delegation with local
//! `.patch` verification and config-gated `git apply`.

use std::io::BufRead;
use std::io::IsTerminal;
use std::io::Read;
use std::io::Write;
use std::path::Path;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use anyhow::bail;
use anyhow::Context;
use anyhow::Result;
use sakanacode_core::agent_mode::AgentMode;
use sakanacode_core::remote_patch::acquire_cdp_slot;
use sakanacode_core::remote_patch::apply_patch_file;
use sakanacode_core::remote_patch::build_delegation_prompt;
use sakanacode_core::remote_patch::build_sidecar_spec;
use sakanacode_core::remote_patch::collect_repo_context;
use sakanacode_core::remote_patch::extract_unified_patch;
use sakanacode_core::remote_patch::invoke_cdp_bridge;
use sakanacode_core::remote_patch::load_session;
use sakanacode_core::remote_patch::save_patch_artifact;
use sakanacode_core::remote_patch::save_patch_artifact_named;
use sakanacode_core::remote_patch::save_session;
use sakanacode_core::remote_patch::state_dir_for;
use sakanacode_core::remote_patch::verify_patch_file_repaired;
use sakanacode_core::remote_patch::BridgeRequest;
use sakanacode_core::remote_patch::BridgeTransport;
use sakanacode_core::remote_patch::PatchApplyMode;
use sakanacode_core::remote_patch::RemotePatchConfig;
use tokio::sync::Semaphore;

use crate::cli::DelegateMode;

/// CLI overrides for `gamb delegate`.
#[derive(Debug, Clone)]
pub struct DelegateArgs {
    pub prompt: Option<String>,
    pub continue_thread: bool,
    pub mode: Option<DelegateMode>,
    pub cdp_endpoints: Vec<String>,
    pub new_tab: bool,
    pub reuse_tab: bool,
    pub max_tabs: Option<usize>,
    pub tasks: Vec<String>,
    pub concurrency: usize,
    pub target_url: Option<String>,
    pub remote_name: Option<String>,
    pub sidecar: Option<PathBuf>,
    pub selectors: Option<PathBuf>,
    pub verify: Vec<String>,
    pub quic_peer: Option<String>,
    pub quic_addr: Option<String>,
    pub quic_bin: Option<String>,
    pub remote_script: Option<String>,
    pub no_snapshot: bool,
    pub apply_file: Option<PathBuf>,
    pub state_dir: Option<PathBuf>,
}

/// Run `gamb delegate`.
pub async fn run(cwd: &Path, args: DelegateArgs, read_only: bool) -> Result<()> {
    let mut cfg = RemotePatchConfig::load_effective(cwd);
    if let Some(m) = args.mode {
        cfg.mode = match m {
            DelegateMode::Auto => PatchApplyMode::Auto,
            DelegateMode::Ask => PatchApplyMode::Ask,
            DelegateMode::SaveOnly => PatchApplyMode::SaveOnly,
        };
    }
    if let Some(cdp) = args.cdp_endpoints.first() {
        cfg.cdp_endpoint = cdp.clone();
    }
    if args.new_tab {
        cfg.new_tab = true;
    }
    if args.reuse_tab {
        cfg.new_tab = false;
    }
    if let Some(max_tabs) = args.max_tabs {
        cfg.max_concurrent_tabs = max_tabs.clamp(1, 16);
    }
    if let Some(url) = args.target_url {
        cfg.target_url = url;
    }
    if let Some(remote) = args.remote_name {
        cfg.remote_name = remote;
    }
    if let Some(sidecar) = args.sidecar {
        cfg.sidecar_script = Some(sidecar);
    }
    if let Some(selectors) = args.selectors {
        cfg.selectors_path = Some(selectors);
    }
    if !args.verify.is_empty() {
        cfg.verify_argv = args.verify;
    }
    if let (Some(peer_id), Some(addr)) = (args.quic_peer, args.quic_addr) {
        let remote_script = args
            .remote_script
            .or_else(|| {
                cfg.sidecar_script
                    .as_ref()
                    .map(|p| p.to_string_lossy().into_owned())
            })
            .unwrap_or_else(|| "sidecars/gemini-cdp-bridge/bridge.mjs".to_owned());
        cfg.transport = BridgeTransport::QuicNet {
            peer_id,
            addr,
            quic_bin: args.quic_bin.unwrap_or_else(|| "quicnet".to_owned()),
            remote_program: "node".to_owned(),
            remote_script,
        };
    }
    if args.no_snapshot {
        cfg.snapshot_before = false;
    }
    if let Some(state_dir) = args.state_dir {
        cfg.state_dir = Some(state_dir);
    }

    // Resolve once, after all overrides, so session/patch persistence uses a
    // writable dir even when `<cwd>/.gamb` is read-only.
    let state_dir = state_dir_for(cwd, &cfg);

    let agent_mode = if read_only {
        AgentMode::Plan
    } else {
        AgentMode::Build
    };

    if let Some(patch_path) = args.apply_file {
        return handle_patch_file_with_state(cwd, &patch_path, &cfg, &state_dir, agent_mode).await;
    }

    if !args.tasks.is_empty() {
        let endpoints = if args.cdp_endpoints.is_empty() {
            vec![cfg.cdp_endpoint.clone()]
        } else {
            args.cdp_endpoints.clone()
        };
        return run_swarm(cwd, &cfg, &state_dir, &args.tasks, &endpoints, args.concurrency).await;
    }

    let task = read_task_prompt(args.prompt)?;
    let ctx = collect_repo_context(cwd, &cfg.remote_name, cfg.include_dirty_diff)
        .await
        .map_err(anyhow::Error::msg)
        .context("failed to collect git repository context")?;

    let mut session = load_session(&state_dir);
    let conversation_url = if args.continue_thread {
        session.conversation_url.clone()
    } else {
        None
    };

    let full_prompt = build_delegation_prompt(&task, &ctx, conversation_url.is_some());
    let spec = build_sidecar_spec(&cfg, cwd)
        .map_err(anyhow::Error::msg)
        .context("failed to prepare CDP sidecar")?;

    let req = BridgeRequest {
        cdp_endpoint: cfg.cdp_endpoint.clone(),
        target_url: cfg.target_url.clone(),
        conversation_url,
        prompt: full_prompt,
        timeout_secs: cfg.timeout_secs,
        selectors_path: cfg.selectors_path.clone(),
        auto_allow: cfg.auto_allow,
        new_tab: cfg.new_tab,
    };

    eprintln!(
        "gamb delegate: sending task for {} ({}@{}) via {} ...",
        ctx.remote_url,
        ctx.branch,
        &ctx.head_sha[..ctx.head_sha.len().min(8)],
        cfg.cdp_endpoint
    );

    let _slot = acquire_cdp_slot(
        &req.cdp_endpoint,
        cfg.max_concurrent_tabs,
        Duration::from_secs(cfg.timeout_secs),
    )
    .await
    .map_err(anyhow::Error::msg)
    .context("failed to acquire CDP tab slot")?;
    eprintln!(
        "gamb delegate: acquired CDP slot {} on {} (new_tab={})",
        _slot.slot_index(),
        req.cdp_endpoint,
        req.new_tab
    );

    let resp = invoke_cdp_bridge(&spec, &req)
        .await
        .map_err(anyhow::Error::msg)
        .context("CDP bridge turn failed")?;
    drop(_slot);

    if let Some(ref url) = resp.conversation_url {
        session.conversation_url = Some(url.clone());
    }

    if !resp.text.trim().is_empty() {
        println!("{}", resp.text.trim());
    }

    let patch_text = if !resp.patches.is_empty() {
        Some(resp.patches.join("\n"))
    } else {
        extract_unified_patch(&resp.text)
    };

    let Some(patch_text) = patch_text else {
        let _ = save_session(&state_dir, &session);
        eprintln!("gamb delegate: no unified diff (.patch) found in response.");
        return Ok(());
    };

    let patch_path = save_patch_artifact(&state_dir, &patch_text)
        .map_err(anyhow::Error::msg)
        .context("failed to save .patch artifact")?;
    session.last_patch_path = Some(patch_path.clone());
    let _ = save_session(&state_dir, &session);

    eprintln!("gamb delegate: saved patch to {}", patch_path.display());
    handle_patch_file_with_state(cwd, &patch_path, &cfg, &state_dir, agent_mode).await
}

#[allow(clippy::too_many_arguments)]
async fn handle_patch_file_with_state(
    cwd: &Path,
    patch_path: &Path,
    cfg: &RemotePatchConfig,
    state_dir: &Path,
    agent_mode: AgentMode,
) -> Result<()> {
    let (stat, repaired) = verify_patch_file_repaired(cwd, patch_path, cfg.three_way)
        .await
        .map_err(anyhow::Error::msg)
        .context("patch verification (`git apply --check`) failed")?;

    eprintln!("Patch check passed:\n{stat}");

    if let Some(repaired_text) = repaired {
        // Persist the repaired copy as the canonical artifact before apply.
        let repaired_path = save_patch_artifact(state_dir, &repaired_text)
            .map_err(anyhow::Error::msg)
            .context("failed to save repaired .patch artifact")?;
        eprintln!(
            "gamb delegate: repaired hunk header counts; using {}",
            repaired_path.display()
        );
        return handle_patch_file_inner(cwd, &repaired_path, cfg, agent_mode).await;
    }

    handle_patch_file_inner(cwd, patch_path, cfg, agent_mode).await
}

async fn handle_patch_file_inner(
    cwd: &Path,
    patch_path: &Path,
    cfg: &RemotePatchConfig,
    agent_mode: AgentMode,
) -> Result<()> {
    let effective_mode = if agent_mode == AgentMode::Plan {
        PatchApplyMode::SaveOnly
    } else if cfg.mode == PatchApplyMode::Ask && !std::io::stdin().is_terminal() {
        // Headless: never block on a prompt (EOF would silently skip).
        PatchApplyMode::SaveOnly
    } else {
        cfg.mode
    };

    match effective_mode {
        PatchApplyMode::SaveOnly => {
            eprintln!(
                "Mode is save_only (or read-only sandbox). Apply manually with:\n  git apply --3way {}",
                patch_path.display()
            );
            Ok(())
        }
        PatchApplyMode::Ask => {
            if !prompt_apply_patch(patch_path)? {
                eprintln!("Skipped applying {}.", patch_path.display());
                return Ok(());
            }
            execute_apply(cwd, patch_path, cfg, agent_mode).await
        }
        PatchApplyMode::Auto => execute_apply(cwd, patch_path, cfg, agent_mode).await,
    }
}

async fn execute_apply(
    cwd: &Path,
    patch_path: &Path,
    cfg: &RemotePatchConfig,
    agent_mode: AgentMode,
) -> Result<()> {
    let outcome = apply_patch_file(cwd, patch_path, cfg, agent_mode)
        .await
        .map_err(anyhow::Error::msg)?;

    if let Some(ref commit) = outcome.snapshot_commit {
        eprintln!("Pre-apply snapshot: {commit}");
    }

    if let Some(ref err) = outcome.verify_error {
        if outcome.rolled_back {
            bail!("verify command failed and working tree was restored from snapshot: {err}");
        }
        bail!("verify command failed (rollback unavailable): {err}");
    }

    eprintln!("Applied patch cleanly.");
    Ok(())
}

fn prompt_apply_patch(patch_path: &Path) -> Result<bool> {
    let stdin = std::io::stdin();
    let mut stderr = std::io::stderr();
    let mut line = String::new();

    loop {
        write!(stderr, "Apply patch? [a]pply / [d]iff / [s]kip: ")?;
        stderr.flush()?;
        line.clear();
        if stdin.lock().read_line(&mut line)? == 0 {
            return Ok(false);
        }
        match line.trim().to_ascii_lowercase().as_str() {
            "a" | "apply" | "y" | "yes" => return Ok(true),
            "s" | "skip" | "n" | "no" | "" => return Ok(false),
            "d" | "diff" | "v" | "view" => {
                let raw = std::fs::read_to_string(patch_path)?;
                println!("{raw}");
            }
            _ => {
                writeln!(stderr, "Enter 'a' (apply), 'd' (view diff), or 's' (skip).")?;
            }
        }
    }
}

fn read_task_prompt(arg: Option<String>) -> Result<String> {
    match arg {
        Some(p) if p != "-" => Ok(p),
        _ => {
            if std::io::stdin().is_terminal() {
                bail!("provide a task prompt argument or pipe it on stdin");
            }
            let mut buf = String::new();
            std::io::stdin().read_to_string(&mut buf)?;
            if buf.trim().is_empty() {
                bail!("empty task prompt on stdin");
            }
            Ok(buf)
        }
    }
}

/// Run multiple delegated tasks concurrently in isolated background CDP tabs,
/// saving verified `.patch` artifacts without mutating the working tree.
async fn run_swarm(
    cwd: &Path,
    cfg: &RemotePatchConfig,
    state_dir: &Path,
    tasks: &[String],
    endpoints: &[String],
    concurrency: usize,
) -> Result<()> {
    let ctx = collect_repo_context(cwd, &cfg.remote_name, cfg.include_dirty_diff)
        .await
        .map_err(anyhow::Error::msg)
        .context("failed to collect git repository context")?;
    let spec = build_sidecar_spec(cfg, cwd)
        .map_err(anyhow::Error::msg)
        .context("failed to prepare CDP sidecar")?;

    let max_parallel = concurrency.clamp(1, 8);
    let sem = Arc::new(Semaphore::new(max_parallel));
    eprintln!(
        "gamb delegate swarm: dispatching {} task(s) (concurrency={}, endpoints={}) in save-only mode ...",
        tasks.len(),
        max_parallel,
        endpoints.len()
    );

    let mut handles = Vec::with_capacity(tasks.len());
    for (idx, task) in tasks.iter().enumerate() {
        let sem = Arc::clone(&sem);
        let spec = spec.clone();
        let cfg = cfg.clone();
        let ctx = ctx.clone();
        let cwd = cwd.to_path_buf();
        let state_dir = state_dir.to_path_buf();
        let task = task.clone();
        let endpoint = endpoints[idx % endpoints.len()].clone();

        handles.push(tokio::spawn(async move {
            let _permit = sem
                .acquire_owned()
                .await
                .map_err(|e| format!("semaphore closed: {e}"))?;
            let label = format!("swarm-{}", idx + 1);
            eprintln!("gamb delegate [{label}]: starting on {endpoint} (new background tab)");
            let full_prompt = build_delegation_prompt(&task, &ctx, false);
            let req = BridgeRequest {
                cdp_endpoint: endpoint,
                target_url: cfg.target_url.clone(),
                conversation_url: None,
                prompt: full_prompt,
                timeout_secs: cfg.timeout_secs,
                selectors_path: cfg.selectors_path.clone(),
                auto_allow: cfg.auto_allow,
                new_tab: true,
            };
            let _slot = acquire_cdp_slot(
                &req.cdp_endpoint,
                cfg.max_concurrent_tabs,
                Duration::from_secs(cfg.timeout_secs),
            )
            .await?;
            eprintln!(
                "gamb delegate [{label}]: acquired CDP slot {} on {}",
                _slot.slot_index(),
                req.cdp_endpoint
            );
            let resp = invoke_cdp_bridge(&spec, &req).await?;
            drop(_slot);
            let patch_text = if !resp.patches.is_empty() {
                resp.patches.join("\n")
            } else {
                extract_unified_patch(&resp.text)
                    .ok_or_else(|| "no unified diff (.patch) found in response".to_owned())?
            };
            let raw_path = save_patch_artifact_named(&state_dir, &label, &patch_text)?;
            let (_stat, repaired) =
                verify_patch_file_repaired(&cwd, &raw_path, cfg.three_way).await?;
            let final_path = if let Some(repaired_text) = repaired {
                save_patch_artifact_named(&state_dir, &format!("{label}-repaired"), &repaired_text)?
            } else {
                raw_path
            };
            eprintln!("gamb delegate [{label}]: verified {}", final_path.display());
            Ok::<PathBuf, String>(final_path)
        }));
    }

    let mut ok_count = 0usize;
    let mut results = Vec::with_capacity(handles.len());
    for (idx, handle) in handles.into_iter().enumerate() {
        let label = format!("swarm-{}", idx + 1);
        let outcome = match handle.await {
            Ok(res) => res,
            Err(e) => Err(format!("task panicked: {e}")),
        };
        if outcome.is_ok() {
            ok_count += 1;
        }
        results.push((label, outcome));
    }

    println!("Swarm summary ({ok_count}/{} succeeded):", results.len());
    for (label, outcome) in &results {
        match outcome {
            Ok(path) => {
                println!("  OK   {label}: {}", path.display());
                println!("       git apply --3way {}", path.display());
            }
            Err(err) => println!("  ERR  {label}: {err}"),
        }
    }

    if ok_count == 0 {
        bail!("all {} swarm task(s) failed", results.len());
    }
    Ok(())
}
