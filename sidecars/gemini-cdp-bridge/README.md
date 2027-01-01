# gemini-cdp-bridge

`SidecarKind::CdpBrowser` worker for `gamb delegate`.

## Setup (Arch Linux)

1. Install sidecar dependency (once):
   ```sh
   cd sidecars/gemini-cdp-bridge && npm install
   ```

2. Launch Chromium with remote debugging on loopback using your logged-in profile:
   ```sh
   chromium --remote-debugging-port=9222 --user-data-dir="$HOME/.config/chromium-gamb" &
   ```
   Sign in to `https://gemini.google.com/u/1/app?pageId=none` once in that profile.

3. Configure `~/.gamb/config.toml` (or `<repo>/.gamb/config.toml`):
   ```toml
   [runtime.remote_patch]
   mode = "ask" # "auto" | "ask" | "save_only"
   cdp_endpoint = "http://127.0.0.1:9222"
   target_url = "https://gemini.google.com/u/1/app?pageId=none"
   sidecar_script = "/path/to/gamb/sidecars/gemini-cdp-bridge/bridge.mjs"
   snapshot_before = true
   three_way = true
   verify_argv = ["cargo", "check"]
   ```

4. Run from any git repo:
   ```sh
   gamb delegate "implement foo and add tests"
   gamb delegate --continue "fix the clippy warning"
   gamb delegate --mode auto "refactor bar"
   gamb delegate --apply-file .gamb/patches/remote-1735700000.patch
   ```

## Remote Control over `rotkonetworks/quicnet`

Run Chromium (`--remote-debugging-port=9222`) + `bridge.mjs` on your desktop/GUI
peer and drive `gamb delegate` from your headless CLI box over `quicnet`:

```toml
[runtime.remote_patch]
mode = "ask"
cdp_endpoint = "http://127.0.0.1:9222"
target_url = "https://gemini.google.com/u/1/app?pageId=none"
snapshot_before = true
three_way = true
verify_argv = ["cargo", "check"]

[runtime.remote_patch.transport]
kind = "quic_net"
peer_id = "desktopPeer01"
addr = "100.64.0.2:4433"
quic_bin = "quicnet"
remote_program = "node"
remote_script = "/home/tomek/gamb/sidecars/gemini-cdp-bridge/bridge.mjs"
```

Or pass flags on the fly:
```sh
gamb delegate --quic-peer desktopPeer01 --quic-addr 100.64.0.2:4433 \
  --remote-script /home/tomek/gamb/sidecars/gemini-cdp-bridge/bridge.mjs \
  "implement feature X"
```
