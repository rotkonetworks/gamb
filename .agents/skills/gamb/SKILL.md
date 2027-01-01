---
name: gamb
description: Architecture, config layout, OS sandbox, zish feats, model roles/pools, and CLI workflows for rotkonetworks/gamb.
---

# gamb

Local, zero-Python coding and ensemble agent harness pairing OS-level sandboxing (`bwrap` + Landlock + seccomp) with `zish` as the single shell and feat runtime.

## Repo Layout

- `core/` — frontend-agnostic Rust agent library (`sakanacode-core`); owns sandbox, providers, middleware/Wasm runtime, fleet, memory, sidecars, and `remote_patch`.
- `cli/` — `gamb` TUI and headless CLI (`sakanacode` crate); thin surface over `core/` with no agent logic.
- `std_modules/` — embedded Wasm middleware and tool components (`apply_patch`, `edit_file`, `no_python_guard`, `skills_loader`, `output_limit`, etc.).
- `sidecars/` — out-of-process stdio workers spawned via `SidecarSpec` (see the `gamb-sidecars` skill when working on sidecars or `gamb delegate`).
- `docs/` — guides, benchmarks, and design memos.

`core/` and `cli/` are separate Cargo manifests (no root workspace). Always pass `--manifest-path`:

```sh
cargo test --manifest-path core/Cargo.toml
cargo build --manifest-path cli/Cargo.toml
```

## Configuration

Config files use `[runtime.<section>]` tables so subsystems share one document without clobbering siblings:

- Global: `~/.gamb/config.toml` (or `$GAMB_HOME/config.toml`; legacy `~/.sakana/config.toml` is read as fallback).
- Workspace override: `<repo>/.gamb/config.toml` (merges over global settings where supported, e.g. `[runtime.remote_patch]`, `[runtime.middleware_activation]`).

Common sections:
- `[runtime.shell]` — `backend = "zish"`, `path = "zish"`, `trace_path`.
- `[runtime.roles.{main,worker,critic,compact,title}]` — per-role OpenAI-compatible loopback/remote endpoints and reasoning effort.
- `[runtime.pool]` — multi-provider failover order and cooldowns (`--pool local,anthropic,openai,gemini`).
- `[runtime.context]` — `auto_compact_tokens`.
- `[runtime.middleware_activation.modules]` — opt-in/out for embedded Wasm middlewares (e.g. `"@std/no-python-guard" = true`).

## Zero-Python & OS Sandbox Rules

- `@std/no-python-guard` blocks client-side Python invocations; prefer `zish` feats (`fq`, `rg`, `outline`, `pk`, `spill`, `digest`, `bus`, `ask`, `fuse`, `mem`, `verify`) or Rust/Node tools.
- Never interpolate untrusted strings into shell commands; build shell-free argv vectors (`SidecarSpec`, `remote_exec`, `agent_mode`, `remote_patch`).
- `AgentMode::Plan` (`--permission-mode read-only`) blocks mutating tools and forces `gamb delegate` into `save_only`.

## Common CLI Commands

```sh
gamb                         # interactive TUI
gamb resume --last           # reopen latest session in this workspace
gamb exec "fix the tests"    # single headless turn (or pipe stdin with `gamb -p`)
gamb doctor                  # verify auth, providers, and effective config
gamb delegate "task"         # delegate to a remote web assistant via CDP sidecar (see `gamb-sidecars`)
gamb module list             # inspect loaded Wasm middlewares
```
