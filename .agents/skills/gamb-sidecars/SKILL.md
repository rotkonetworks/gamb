---
name: gamb-sidecars
description: Building, configuring, and troubleshooting gamb native sidecars (SidecarKind::CdpBrowser, LSP, DAP, MCP, ZishKernel), gemini-cdp-bridge, and rotkonetworks/quicnet remote transport.
---

# gamb Sidecars & `gamb delegate`

Load this skill only when working with out-of-process sidecars (`core/src/sidecars.rs`), `gamb delegate` (`core/src/remote_patch.rs`), `sidecars/gemini-cdp-bridge/`, or `rotkonetworks/quicnet` remote execution.

## Sidecar Contract (`core/src/sidecars.rs`)

- `SidecarKind`: `Lsp`, `Dap`, `ZishKernel`, `CdpBrowser`, `McpClient`.
- `SidecarSpec` is a fail-closed, shell-free argv specification (`clear_env = true` with explicit allowlisted env keys; rejects NUL bytes and path-traversal IDs).
- Sidecars communicate over piped `stdin`/`stdout` (line-delimited JSON for `CdpBrowser`), with diagnostics on `stderr`.

## `gemini-cdp-bridge` (`SidecarKind::CdpBrowser`)

Located in `sidecars/gemini-cdp-bridge/`:
- `bridge.mjs` — `puppeteer-core` ESM worker (runs under `node` or `bun`). Reads one JSON-line `BridgeRequest` on stdin, attaches to an existing Chromium CDP endpoint, sends the prompt, waits for DOM stabilization, and emits one JSON-line `BridgeResponse` (`{ ok, conversation_url, text, patches, error }`) on stdout.
- `selectors.default.json` — externalized DOM selectors (`composer`, `sendButton`, `stopButton`, `responseBlocks`, `patchCodeBlocks`). Edit this file (or pass `--selectors <path>`) when the web UI changes; no Rust rebuild needed.

### Setup & Chromium Launch

1. Install dependency once:
   ```sh
   cd sidecars/gemini-cdp-bridge && bun install   # or: npm install
   ```
2. Launch a dedicated Chromium profile with CDP enabled so an existing browser does not swallow `--remote-debugging-port=9222`:
   ```sh
   setsid -f chromium --remote-debugging-port=9222 \
     --user-data-dir="$HOME/.config/chromium-gamb" \
     "https://gemini.google.com/u/1/app?pageId=none"
   ```
3. Sign in once (and solve any CAPTCHA if prompted). Afterwards, the same profile can run headless via `--headless=new` until re-auth is needed.
4. Verify CDP is reachable: `curl -sf http://127.0.0.1:9222/json/version`.

## `[runtime.remote_patch]` Configuration

Project `<repo>/.gamb/config.toml` merges over global `~/.gamb/config.toml`:

```toml
[runtime.remote_patch]
mode = "ask"               # "auto" | "ask" | "save_only"
cdp_endpoint = "http://127.0.0.1:9222"
target_url = "https://gemini.google.com/u/1/app?pageId=none"
remote_name = "origin"     # override per repo when remote is e.g. "github"
sidecar_program = "bun"    # or "node"
sidecar_script = "/path/to/gamb/sidecars/gemini-cdp-bridge/bridge.mjs"
snapshot_before = true
three_way = true
verify_argv = ["cargo", "check"]
```

### Remote Control over `rotkonetworks/quicnet`

Run Chromium + `bridge.mjs` on a remote GUI host and invoke it from a headless CLI box over `quicnet`:

```toml
[runtime.remote_patch.transport]
kind = "quic_net"
peer_id = "desktopPeer01"
addr = "100.64.0.2:4433"
quic_bin = "quicnet"
remote_program = "node"
remote_script = "/path/to/gamb/sidecars/gemini-cdp-bridge/bridge.mjs"
```

Or pass `--quic-peer`, `--quic-addr`, `--quic-bin`, and `--remote-script` on the CLI.

## Patch Verification & Rollback

- Returned diffs are saved to `.gamb/patches/remote-<ts>.patch` and thread URLs to `.gamb/sessions/remote_patch.json` (reused by `--continue`).
- Patches are verified with `git apply --check --3way` before touching the working tree.
- In `auto` mode with `verify_argv`, a failing check rolls back cleanly via `git apply --reverse` (and restores pre-apply untracked files) so newly added files do not leak.
- Use `gamb delegate --apply-file <path>` to test/apply a saved `.patch` offline without calling CDP.
