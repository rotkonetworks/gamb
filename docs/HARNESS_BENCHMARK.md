# `gamb` vs `nanocode` Harness Benchmark & Zcash TEE Proof

All benchmarks ran on `atomman` against the identical local model (`Muse-Glimmer-1.5-30B-EXL3-3.5bpw` via ExLlamaV3 1.7.5 + TabbyAPI on RX 9070 XT over QUIC, `127.0.0.1:8096/v1`), with zero Python execution (`bash`, `awk`, `jq`, `curl`, Rust, Node 26).

Because upstream `nanocode` (`NANOCODE_OPENAI_BASE_URL`) only speaks `/v1/responses` on custom endpoints while TabbyAPI speaks `/v1/chat/completions`, Round 1 (`r1`) and initial `heldout` used a temporary Node 26 loopback shim (`responses-shim.mjs` on `127.0.0.1:8097`). That JS shim has since been **deleted and replaced with a native Rust `/v1/responses` <-> `/v1/chat/completions` translator directly inside `quic-http-proxy`** (`~/rotko/quicnet/examples/http_proxy.rs`, serving `127.0.0.1:8096/v1/responses` with zero Node/JS overhead). `gamb` speaks `/v1/chat/completions`, `/v1/responses`, and `/v1/messages` natively.

## 1. Terminal Bench Head-to-Head (16 Dev Tasks)

Suite: 5 official `nanoeval` pure-sh/Node tasks + 11 engineering tasks (`effort=low`, `timeout=120s`, sequential idle GPU per run).

| Run | Agent | Pass | Total Wall | Median Wall | Reqs | Prompt Tokens | Cached Tokens | KV Hit % | Output Tokens |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| R1 | `nanocode-pi` | 16/16 | 147.6 s | 7.7 s | 68 | 88,474 | 183,040 | 67.4% | 9,813 |
| R1 | `nanocode-codex` | 16/16 | 177.1 s | 9.9 s | 70 | 65,181 | 680,448 | 91.3% | 11,717 |
| R1 | `gamb` (before fixes) | 16/16 | 327.6 s | 22.1 s | 81 | 110,550 | 363,776 | 76.7% | 18,683 |
| R1 | `gamb-pi` (before fixes) | 16/16 | 284.2 s | 11.7 s | 85 | 80,135 | 248,832 | 75.6% | 20,379 |
| **R2** | **`gamb-pi`** | **16/16** | **108.8 s** | **7.3 s** | **57** | **26,817** | 124,160 | **82.2%** | **8,323** |
| **R2** | **`gamb`** | **16/16** | **143.4 s** | **9.4 s** | **69** | **33,962** | 330,240 | **90.7%** | 11,749 |

### Round 2 Delta (`gamb-pi` vs `nanocode-pi` and R1)
- **Wall time:** **`108.8 s` vs `147.6 s`** (**26.3% faster** than `nanocode-pi`, **2.61× faster** than R1 `gamb-pi`). Even full `gamb` (`143.4 s`) beats both `nanocode-pi` (`147.6 s`) and `nanocode-codex` (`177.1 s`).
- **Prompt tokens:** **`26,817` vs `88,474`** (**3.30× fewer** uncached prompt tokens than `nanocode-pi`).
- **KV cache hit rate:** **`82.2%` vs `67.4%`** (**+14.8 pp** vs `nanocode-pi`); full `gamb` hit **`90.7%`**.
- **Output tokens:** **`8,323` vs `9,813`** (**15.2% fewer** than `nanocode-pi`).
- **Model round trips:** **`57` vs `68`** (**16.2% fewer** requests than `nanocode-pi`).

### What Changed Between Round 1 and Round 2 (3 General Fixes)
1. **Per-harness middleware overrides ([harness.rs](../core/src/harness.rs), [agent.rs](../core/src/agent.rs)):** Disabled `@std/base-system-prompt` (which silently overwrote `HarnessProfile`'s prompt with a ~2.5K-token verbose prompt), `@std/session-title` (which mutated the system prompt after turn 1, busting the KV cache prefix), `@std/read-before-write` (which falsely blocked `write_file` after reading via `bash`), and `@std/skills-loader` in lean `pi` mode.
2. **Post-middleware tool allow-list & argument alias normalization ([session.rs](../core/src/session.rs)):** Re-applied `HarnessProfile::allowed_tools()` after `reduce_model_request`, and normalized common cross-lab argument aliases (`file_path`/`filepath`/`file` ↔ `path` for `read_file`/`write_file`/`read_image`/`edit_file`, `cmd` → `command` for `bash`) before dispatch.
3. **Concise `pi` prompt:** Encourages batching read-only inspections, direct edits, single verification pass, and short final replies.

Single-task spotlight — `broken-bash-pipeline`:
- R1 `gamb-pi`: `61.02 s`, `req=10`, `pt=7,141`, `out=3,853`
- R2 `gamb-pi`: **`9.18 s`**, `req=4`, `pt=1,961`, `out=784` (**6.6× faster**)

## 2. Unseen Held-Out Tasks (4 Tasks)

Tasks (`awk-billing-reconcile`, `c-makefile-flags-fix`, `git-merge-conflict-resolve`, `systemd-ini-validator`) were never inspected during Round 2 tuning.

| Agent | Pass | Total Wall | Median Wall | Reqs | Prompt Tokens | Cached Tokens | KV Hit % | Output Tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `nanocode-pi` | 4/4 | 51.9 s | 10.4 s | 25 | 16,108 | 58,624 | 78.4% | 3,869 |
| `nanocode-codex` | 4/4 | 46.4 s | 9.1 s | 17 | 20,742 | 153,856 | 88.1% | 2,700 |
| `gamb-pi` | 3/4* | **44.8 s** | 11.3 s | 18 | **8,466** | 39,424 | 82.3% | 2,792 |
| `gamb` | 3/4* | 81.4 s | 17.1 s | 19 | 15,787 | 76,288 | 82.9% | 2,950 |

*\*Honest held-out finding:* Both `gamb-pi` and `gamb` **solved `git-merge-conflict-resolve` correctly** (`config.env` had all 4 exact keys, zero conflict markers, and a valid 2-parent merge commit), and failed only the verifier's `git status --porcelain` cleanliness check because `gamb` writes its session folder `.gamb/` inside the repo working tree (untracked), whereas `nanocode` stores sessions out-of-tree. Even including that extra retries overhead on `gamb`, `gamb-pi` still had the fastest total wall time (**`44.8 s`** vs `51.9 s` / `46.4 s`) and nearly **2× fewer prompt tokens** (`8,466` vs `16,108` / `20,742`).

Follow-up fix **applied & verified in `heldout2` below**:
- Relocated session writes out-of-tree to `$GAMB_HOME/projects/<sha256-16>/sessions/` in [transcript.rs](../core/src/transcript.rs) (`git status --porcelain` = `0` lines).
- Trimmed duplicate default `gamb` schemas (`apply_patch`, `continue`, `spawn_sub_agent`, `wait_sub_tasks`) and disabled `@std/skills-loader` in default `gamb` ([harness.rs](../core/src/harness.rs)), keeping `bash`, `read_file`, `write_file`, `edit_file`, `read_image`, `run_sub_agent`, `read_skill`.
- Replaced `responses-shim.mjs` with native Rust `/v1/responses` translation in `quic-http-proxy` (`~/rotko/quicnet/examples/http_proxy.rs`) on `127.0.0.1:8096/v1`.

### Held-Out Round 2 (`heldout2` — all 4 harnesses natively on `127.0.0.1:8096/v1`, zero JS shim)

| Agent | Pass | Total Wall | Median Wall | Reqs | Prompt Tokens | Cached Tokens | KV Hit % | Output Tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`gamb-pi`** | **4/4** | **26.5 s** | **6.6 s** | 14 | 7,177 | 27,392 | 79.2% | **1,805** |
| **`gamb` (default)** | **4/4** | **28.7 s** | **6.7 s** | **13** | **4,669** | 32,256 | **87.4%** | **2,047** |
| `nanocode-codex` | 4/4 | 35.7 s | 8.9 s | 13 | 19,379 | 112,896 | 85.3% | 2,302 |
| `nanocode-pi` | 4/4 | 48.3 s | 8.8 s | 21 | 26,257 | 93,952 | 78.2% | 2,754 |

- Default `gamb` jumped from `3/4` / `81.4 s` → **`4/4` / `28.7 s`** (**2.84× faster**, **19.6% faster than `nanocode-codex`**, **40.6% faster than `nanocode-pi`**, **4.15× fewer prompt tokens** than `nanocode-codex`, **highest KV hit rate: `87.4%`**).
- `gamb-pi` jumped from `3/4` / `44.8 s` → **`4/4` / `26.5 s`** (**25.8% faster than `nanocode-codex`**, **45.1% faster than `nanocode-pi`**).
- Native Rust `/v1/responses` in `quic-http-proxy` also sped up `nanocode-codex` (`46.4 s` → `35.7 s`) and `nanocode-pi` (`51.9 s` → `48.3 s`).

## 3. GateLog Durability Benchmark

Measured via `gatelog_durability_bench` (`--release`) in [gatelog.rs](../core/src/gatelog.rs):

| Turns | SQLite Size | Write Latency / Turn | Cold Resume | Rows Replayed |
| ---: | ---: | ---: | ---: | ---: |
| 100 | `32,768 B` | `0.029 ms` | `0.30 ms` | 4 |
| 1,000 | `147,456 B` | `0.036 ms` | `0.46 ms` | 8 |
| **6,400** | **`860,160 B` (`0.86 MB`)** | **`0.028 ms`** | **`0.35 ms`** | **32** |

At 6,400 turns, `gamb`'s `GateLog` is **~3× smaller** than Nanocode's published `2.6 MB` DO SQLite figure with sub-millisecond cold resume.

## 4. Multi-Provider, Native Harnesses & Zcash/ROZO `/topup`

- **Wire protocols:** `/v1/chat/completions`, `/v1/responses`, and `/v1/messages` (`WireApi::AnthropicMessages` with SSE parsing, prompt caching, and thinking budgets in [http.rs](../core/src/client/http.rs) and [sse_handler.rs](../core/src/client/sse_handler.rs)).
- **Bundled providers ([providers.json](../core/providers.json)):** `local` (RX 9070 XT), `sakana`, `venice`, `openrouter` (1-click PKCE browser login + live credits), `anthropic`, `openai`.
- **Native harness profiles ([harness.rs](../core/src/harness.rs)):** `gamb`, `pi`, `codex`, `claude`, `agy` (Antigravity ACP), switchable mid-thread via `/harness` and `/provider`.
- **Zcash/ROZO top-up ([topup.rs](../cli/src/topup.rs)):** `gamb topup [venice|openrouter] [--zec] [--link <url>] [--no-open]` and `/topup` in the TUI (verified live against OpenRouter credits + `https://checkout.rozo.ai/zec`).
- **Unit tests:** `sakanacode-core` **`607 passed; 0 failed`**.

## 5. Autonomous Zcash TEE & Testnet Transaction Proof

Run via `gamb --provider local --harness pi --model Muse-Glimmer-1.5-30B-EXL3-3.5bpw --effort low --yolo --no-web-search exec ...` in `/tmp/gamb-tee-proof` (strictly `--testnet`, zero cloud API tokens, **124.4 s**, `267,776 / 291,840` cached = **`91.8%` KV hit rate**, `6,640` out tokens).

- **Endpoint:** `https://guard.rotko.net` (AMD SEV-SNP Milan, `dm_verity.active: true`, `measured_boot: true`, `debug_allowed: false`)
- **Measurement match vs `rotko-tee/releases/guard-c8eb49fafef2/release.json`:**
  - `dm_verity.roothash`: `c8eb49fafef2e91a85dabec8b972cd02b5ecaca32a665ca31b147edbf3cb3cdb` (**exact match**)
  - `measurement_hex`: `0f4570b8f0400331bcf45441fe8a88a4f8177bcc77311db106f61ae36475484afe0f38be7f8a83293aa215de009f2077` (**exact match**)
  - `tls_cert_sha256`: `9dec5d570d3c4f98dcdd83521545c69a1161ce843bf91aff4b05832d3e0a87f0` (**exact match** to live `openssl s_client`)
- **MCP (`https://guard.rotko.net/v1/mcp`):** 9 tools live (`guard_info`, `ssh_auth_challenge`, `ssh_auth_verify`, `list_vaults`, `sync_vault`, `request_testnet_faucet`, `verify_and_cosign_pczt`, `manage_hold`, `broadcast_tx`). `guard_info` confirmed SEV-SNP Ironwood testnet height `4782163`.
- **SSH challenge-response auth:** Autonomous agent signed the `zafu-guard` nonce with `ssh-keygen -Y sign`, received a verified session token (`zguard_<redacted>`), and queried `list_vaults` (`[]`).
- **Real Zcash testnet shielded send:** Agent discovered `zcli --testnet --json init sync`, confirmed `0.18640000 TAZ` shielded balance (reflecting the earlier faucet drip below), and broadcast `0.005 TAZ` with memo `gamb-rdna4-tee-proof`:
  - **txid:** **`42edfc09f8abcb55be80e42656d5c83fa09dd6f93fc28408928e0e6f51ac96b1`** (`success: true`, `error_code: 0`)

## 6. `zafu.pro/wallet` Zcash Testnet Faucet Root Cause & Fixes

Live `POST https://guard.rotko.net/v1/faucet` worked end-to-end (returned `HTTP 200`, claim id `1d08b082128da4a59d4f8853`, amount `0.1 TAZ`, broadcast real testnet txid **`e11a17321cdc49d8b56912e06709461ad93cca55b1102e88ebff5682681b5358`**, later confirmed in the `0.18640000 TAZ` wallet balance above).

Root causes of perceived failure:
1. `taz.rotko.net` Halo2 Ironwood proving + broadcast took **`188 s` (~3 min)** in `status: "sending"`, while `Wallet.tsx` claimed `~75 s` and omitted claim `id`/tracking link.
2. `taz.rotko.net` lacked CORS headers for `https://zafu.pro`, and `rotko-guardd` lacked a `GET /v1/faucet/:id` status proxy.
3. `zcli-faucet` `pay_queue()` had no timeout around `send_ironwood_excluding()`.

Local fixes applied and compile-verified (not yet deployed to prod):
- `/home/alice/rotko/zafu.pro/src/pages/Wallet.tsx`: `handleFaucet()` now prints claim `id`, accurate `~2–4 min` ETA, and `https://taz.rotko.net` link (`tsc --noEmit` + `npm run build` passed in `3.32 s`).
- `/home/alice/rotko/zcli-faucet/bin/zcli/src/ops/faucet.rs`: added `300 s` `tokio::time::timeout` around `send_ironwood_excluding()` (`cargo check --bin zcli` passed in `17.7 s`).

## 7. Reproduce Commands

```bash
# 1. Core unit tests + release build
cargo test --manifest-path /home/alice/rotko/gamb/core/Cargo.toml --lib
cargo build --manifest-path /home/alice/rotko/gamb/cli/Cargo.toml --release --bins

# 2. GateLog durability benchmark
cargo test --manifest-path /home/alice/rotko/gamb/core/Cargo.toml --release --lib gatelog_durability_bench -- --ignored --nocapture

# 3. Round 2 Terminal Bench (16 dev tasks) + Held-Out (4 tasks)
/home/alice/rotko/gamb/bench/tbench/run-bench.sh r2 gamb-pi tasks 120 low
/home/alice/rotko/gamb/bench/tbench/run-bench.sh r2 gamb tasks 120 low
/home/alice/rotko/gamb/bench/tbench/run-bench.sh heldout gamb-pi heldout 120 low
/home/alice/rotko/gamb/bench/tbench/run-bench.sh heldout gamb heldout 120 low

# All 4 harnesses run directly against 127.0.0.1:8096/v1 (native Rust /v1/responses in quic-http-proxy, zero JS shim)
/home/alice/rotko/gamb/bench/tbench/run-bench.sh heldout2 gamb heldout 120 low
/home/alice/rotko/gamb/bench/tbench/run-bench.sh heldout2 gamb-pi heldout 120 low
/home/alice/rotko/gamb/bench/tbench/run-bench.sh heldout2 nanocode-pi heldout 120 low
/home/alice/rotko/gamb/bench/tbench/run-bench.sh heldout2 nanocode-codex heldout 120 low
```
