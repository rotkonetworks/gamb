# Local OSS Ensemble Architecture: zish-Resident Agents + gamb Human UI & Armor (Zero Python)

Status: Architecture & Roadmap (Decisions Locked)
North Star: **Maximum context, prefill, and token efficiency** for local open-source models, running **agent ensembles that live primarily in `~/rotko/zish`** while **gamb serves as the human interface, observability console, and unbypassable OS armor**—with **zero Python**.

---

## 1. Core Thesis & Non-Negotiable Principles

1. **Agents live in `zish` as a fleet of interconnected ensembles; gamb is the human interface & armor.**
   - Inspired by large-scale interconnected **agent ensemble fleets** (hundreds to ~1,000+ topic-scoped ensembles communicating over a shared message board, with humans connected only via high-signal escalation/steering edges):
     - **Grey edges (ensemble ↔ ensemble):** Out-of-context peer-to-peer traffic over `zish`'s durable append-only **`bus`** (channel logs, cursors, artifact pointers).
     - **Green edges (human ↔ ensemble):** High-signal escalations, `ask` prompts, approvals, steering, and ownership-scoped views inside **gamb**—so a handful of humans can supervise a large fleet without reading internal chatter.
     - **Nodes (each ensemble):** Lightweight, **event-driven, hibernating** `zish`-resident agents/teams with small sharp contexts (4k–32k) and explicit owner (`human:<id>` | `shared` | `external`), capability mask, and `budget` subtree.
   - gamb (`core/` + `cli/` + future GUI) owns **what a human needs and what an agent must never bypass**: OS-level containment, fleet/graph observability, escalation inbox, `ask` approvals/steering, diff inspection, replay/handoff, token/KV-cache accounting, and clean multi-backend local LLM plumbing.
2. **Context / Prefill / Token Efficiency is the #1 engineering metric.**
   - On local OSS models (2–30 tok/s, 4k–32k ctx), **every wasted token is paid twice**: once in KV-cache VRAM/context capacity, and repeatedly in prefill latency.
   - All prompt, tool, middleware, and output decisions are judged against **total tokens per completed task** and **prefix-cache hit rate**.
3. **Zero-Python Policy (honest, enforceable):**
   - Zero Python in the harness, plugins, sidecars, or `zish` feats.
   - Agent-invoked Python is blocked by policy (and unreachable inside hardened profiles where feasible) with terse redirects to `zish` feats.
   - Local stdio MCP launcher defaults to **`allow_python_mcp = false`** (refusing `python`, `python3`, `uvx`, `pipx`). If explicitly enabled by a user, that server runs stripped-env and sandboxed like `zish`'s `extra` tier.
   - Remote HTTP/SSE MCP servers are treated honestly as untrusted RPC endpoints (no fake language-sniffing claims).
   - *External carve-out:* Offline training / HF→GGUF export (`zish/docs/feat-spec.md` §8) sits strictly outside the harness.
4. **Strict Placement Rule:**
   - **Stateless leaf tools & text/data ops** → `zish` feats (pure Zig, static, terse tab/line output, `fork + exec + argv + stdio`).
   - **In-loop policy, output shaping, prompt layout, edit dialects** → gamb Wasm modules (`wit/middleware`, `wit/tool`, `wit/engine`).
   - **Stateful native protocols** (LSP, DAP, persistent `zish`/Wasm kernel, CDP browser, persistent MCP) → Rust/Zig sidecars (`sakanacode:tool/sidecar`).
   - **`sakanacode-core`** → Minimal runtime primitives only (wire protocol, routing, OS sandbox wrapper, ensemble/frame supervisor, FTS5 derived index).

---

## 2. Locked Architectural Decisions

These three invariants are decided up front so design and implementation stay coherent:

### D1. Sandbox Ownership — Single Layer of Real Authority
- **gamb's OS sandbox wraps `zish`.** Do *not* double-layer redundantly, and do *not* downgrade to `zish --profile` alone when gamb is the host.
- **Why (verified in code):** gamb's `core/src/sandbox/linux.rs` enforces three invariants that `zish/src/sandbox.zig` explicitly leaves out:
  1. `bwrap` read-only bind-mounts over trap files inside writable roots (`.git/hooks`, `.git/config`, `.git/commondir`, `.cargo/config.toml`, `.gamb`, `.agents/skills`)—Landlock alone cannot subtract from a grant.
  2. Read confinement (`SECRET_SUBPATHS` blocking `.aws`, `.gnupg`, `.netrc`, `.docker/config.json`, `.kube`, `.gamb/credentials.json`).
  3. Network denial via seccomp + WSL interop hiding + macOS Seatbelt / Windows MXC parity.
- Because gamb applies confinement *before* `exec("zish")`, **`zish`'s parser and expander are already confined**.
- Pass `3>>trace.jsonl` to `zish` for attested out-of-band exit codes and timing without trusting stdout; keep `zish --profile` for **standalone** `zish` execution outside gamb.
- Fail closed everywhere: never silently drop trap-file mounts, secret blocks, or network denial.

### D2. Tool Schema Exposure — Tiny Default, Earned Promotions
- **Default = 1 tiny `zish` tool (`{"cmd": "..."}`, ~40 tokens) + a terse, frozen feat index** in the static system prefix (generated from `zish feat list --json`—no prose, no banners).
- Dump 20+ feat JSON schemas into an 8k–32k prompt? **No.** That burns permanent prefill tokens every turn and degrades small-model tool selection.
- **Promotion bar:** A capability gets its own typed `ToolSpec` **only** when at least one holds:
  1. **Structural correctness beats its permanent schema tax** (e.g., `hashline_edit` cuts failed-edit retries enough to net-save tokens; `lsp_*` returns structured diagnostics/ranges).
  2. **Narrower authority is required** (e.g., read-only mode without shell exec, `ask` human-in-the-loop prompt, `memory_search`).
- Note: `@std/no-python-guard` regex checks are **UX hygiene/nudging**, not a security boundary. For a hard invariant, pair the guard with sandbox/PATH exclusion of `python*` binaries.

### D3. External MCP Policy — Verifiable Local Invariant
- Agent-spawned Python (`python3 -c`, `pip`, `uv`, `pytest`, shebangs): **blocked by default** with terse `zish`-feat alternatives.
- Local stdio MCP launcher: **`allow_python_mcp = false` by default** → gives a true, testable guarantee: *"by default, this harness never spawns a Python process on your machine."* Explicit opt-in runs stripped-env + sandboxed.
- Remote HTTP/SSE MCP servers: governed by network/capability allowlist; no heuristic claims about server implementation language.

---

## 3. Target Architecture

```mermaid
flowchart LR
    Human["Human (TUI / GUI / exec --json)"] <--> UI["gamb: UI + Armor + Supervisor"]

    subgraph Armor["gamb Core (Armor + UI Bridge)"]
        Policy["OS Sandbox: bwrap + Landlock + seccomp / Seatbelt / MXC"]
        Router["Multi-Provider LLM Client (/v1/chat/completions + /responses + Shingi)"]
        Frames["Ensemble Supervisor (frames.md + fd 3 JSONL + bus tail + budget view)"]
        Index["Derived SQLite Index (sessions + FTS5 memory)"]
    end

    UI <--> Armor
    Router <--> Models["Local Models (llama-server / ollama / vllm / sglang / Shingi)"]

    Policy --> E1["zish Agent A (captain, tiny ctx)"]
    Policy --> E2["zish Agent B (worker, tiny ctx)"]
    Policy --> E3["zish Agent C (critic, tiny ctx)"]

    E1 <--> Bus["bus (append-only JSONL) + budget tree + trace.jsonl"]
    E2 <--> Bus
    E3 <--> Bus
    Frames <--> Bus

    E1 --> Feats["Zig Feats (calc cnt frq jget jls pk snf para rand rg fq web mcpc jevx verify[no-py] gf)"]
    E2 --> OptTools["Optional Earned Wasm/Sidecar Tools (hashline_edit, lsp_*, dap_*, cdp)"]
```

### Two Complementary Ways an Ensemble Runs
1. **`zish`-native ensemble mode (primary long-term target):** Agents are `zish` session feats (`docs/frames.md`: 10 minimal JSONL frames—`hello`, `run`, `say`, `stream`, `prompt`, `usage`, `done`, `result`, `event`, `error`) plus `team`/`bus`/`budget`. gamb renders live streams, diffs, token/KV usage, `fd 3` audit trails, and answers `prompt`/`ask` frames.
2. **gamb-driven turn mode (immediate Phase 0–1 path):** `sakanacode-core` drives the turn loop using the `/v1/chat/completions` client and Wasm middleware, executing every shell action through sandboxed `zish -c ... 3>>trace.jsonl`.

Both share the exact same **armor (`Policy`), `zish` feat ecosystem, `bus`/`budget`/`trace.jsonl` files, and zero-Python contract**.

---

## 4. Context, Prefill & Token Economy Spec

These are concrete engineering rules, not aspirations:

| Lever | Rule | Why it matters for local OSS models |
| --- | --- | --- |
| **Frozen KV-cache prefix** | Keep `[system prompt] + [tool schemas] + [feat index]` byte-identical across turns. Move dynamic fields (`current_date`, live `budget`, unread `bus` count, `memory` hits) out of the top prefix into a minimal tail block or delta message. | Currently `base_system_prompt/manifest.toml` injects `current_date` and model metadata at the top and re-renders every call; preserving exact prefix bytes avoids re-prefilling thousands of tokens on llama.cpp / vLLM / SGLang. |
| **Kill hidden prompt tax** | Disable `@std/session-title` pragma HTML comment injection on local profiles (run title generation off-band only when requested or on a tiny model). | Saves prompt tokens every turn and stops small models from leaking broken `<!--pragma ...-->` JSON. |
| **One edit dialect** | Activate **one** editing tool per profile (`hashline_edit` *or* `edit_file` *or* `apply_patch`), never both/all three. | Eliminates duplicate schema tokens and format confusion. |
| **Output spill-to-file** | Shrink default `output_limit` from `40_000` bytes (~10k tok) to **2–8 KB** on local profiles. When output exceeds cap, keep head+tail, write full output to a session temp file, and append one terse hint: `[+18420B -> /tmp/.../out.7; slice: pk 120..180 <path>]`. | Prevents 2–3 noisy builds/greps from blowing a 16k–32k KV cache while preserving lossless inspection. |
| **Terse feat discipline** | Follow `zish/docs/feat-spec.md` §9: no banners, no prose, one record per line, tab-delimited, deterministic bytes. Use `cnt`, `frq`, `jget`, `jls`, `pk`, `snf`, `rg`, `fq` instead of `cat`/`find`/`ls -laR`. | Typical 3–10× token reduction vs. raw CLI output or Python print loops. |
| **Isolated ensemble contexts** | Each sub-agent / `team` member keeps a small private context (e.g. 4k–16k). Cross-agent messages pass **only distilled verdicts/diffs/pointers** over `bus`—never full transcripts or tool logs. | Prevents quadratic context explosion when fanning out parallel work. |
| **Off-context screening (`jevx`)** | Use `jevx --local` (Shingi Unix socket) for typed yes/no/choice/score gates (`gf screen`, test triage, diff risk, routing) *outside* the main coding model's context. | Keeps high-value KV cache strictly for reasoning and edits. |
| **Single-call compound shell** | Because `zish` runs full bash-like pipelines with `para`, encourage short chained inspection pipelines in one tool call rather than 5 serial round-trips. | Cuts total prefill passes by 3–5× on slow local inference. |
| **Server KV-cache hints** | Support `cache_prompt: true` / `slot_id` (llama.cpp), prefix-preserving request layout (vLLM/SGLang), and exact `id_slot` affinity per ensemble member so parallel agents don't evict each other's KV caches. | Massive real-world speedup for multi-agent ensembles sharing one local GPU. |
| **Exact budget & compaction** | Query `/props` (`n_ctx`), Ollama `/api/show`, vLLM `max_model_len`. Scale `COMPACT_USER_MESSAGE_MAX_TOKENS`, `read_file` default lines (e.g. 250–400 instead of 2000), and auto-compact trigger to the real slot window. | Prevents silent HTTP 400 overflows and wasteful over-compaction. |

---

## 5. Exact Baseline Gaps to Close (Verified in Code)

### gamb (`core/` & `std_modules/`)
| Gap | Location | Fix |
| --- | --- | --- |
| Responses API only | `core/src/client/http.rs:194` | Add `wire_api = "chat_completions"` backend |
| Drops Chat Completions SSE | `core/src/client/sse_handler.rs:58` | Add Chat Completions delta + tool_call + usage accumulator |
| Responses-only message shape | `core/src/client/message.rs:175-241` | Add Chat Completions serialization |
| No `reasoning_content` / `<think>` | `core/src/client/sse_handler.rs:76` | Parse both reasoning delta fields and inline `<think>` tags |
| No sampling / cache / template knobs | `core/src/client/http.rs:155-157` | Add `temperature`, `top_p`, `min_p`, `repeat_penalty`, `max_tokens`, `cache_prompt`, `slot_id`, `chat_template_kwargs` |
| `web_search` injected by default | `core/src/client/http.rs:65, 160-162` | Default off for non-Sakana providers; use `zish` `web` feat |
| Sends empty `Authorization: Bearer ` | `core/src/client/http.rs:195` | Omit header when `api_key` is blank (match `providers.rs:211-213`) |
| Single global `Provider` | `core/src/providers.rs:337-346` | Multi-provider registry + per-role routing (`main`/`worker`/`critic`/`compact`/`title`) |
| 272k fallback window & 20k compact keep | `core/src/constants.rs:82-86, 134` | Server discovery + small-ctx profile defaults |
| 40 KB `output_limit` & 2000-line `read_file` | `std_modules/output_limit/manifest.toml:34`, `constants.rs:464-470` | 2–8 KB spill-to-file cap + 250–400 line default |
| Overflow strings missed | `core/src/client/error.rs:229-242` | Match llama.cpp/vLLM/Ollama (`"exceeds the available context size"`, `"n_ctx"`, `"kv cache"`) |
| Hidden `session_title` pragma prompt | `std_modules/session_title/manifest.toml:38-42` | Off by default on local profiles |
| Dynamic top-of-prefix prompt | `std_modules/base_system_prompt/manifest.toml:43-46` | Frozen prefix; dynamic context at tail only |
| Blind `join_all` on mutating tool calls | `core/src/engine/builtin.rs:144-152` | Per-path async write lock |
| Malformed tool args silently `{}` | `core/src/client/message.rs:182-188` | JSON repair + bounded retry feedback (plus optional text/XML fallback parser) |
| 10 retries / 32s backoff | `core/src/constants.rs:66-69` | Fast-fail config for loopback |
| Hardcoded `"bash"` | `core/src/tools/builtins/shell.rs:129` | Configurable `zish` backend + `fd 3` JSONL trace |
| Metadata-only `sessions.db` | `core/src/session/store.rs:28-42` | Derived FTS5 index over transcripts & distilled facts |

### `~/rotko/zish`
- Existing feats ready to use: `calc`, `cnt`, `frq`, `jget`, `jls`, `pk`, `para`, `rand`, `snf`, `budget`, `bus`, `mcpc`, `web`, `agent`, `ask`, `team`, `jevx`, `gf`.
- Needs small additions/hardening:
  - Add `rg` and `fq` seed feats (`docs/feat-spec.md` §10), plus optional `outline`.
  - Exclude/disable `python` checker inside `verify` when run under this harness policy.
  - Port `examples/local-model/bonsai` from bash to pure `zish` with `# zish-deps:`.
  - Optional: surface `fd 3` trace streaming + live `bus`/`budget` read helpers for the gamb UI.

---

## 6. Phased Roadmap

### Phase 0 — Zero-Python `zish` Executor & Prefix Baseline
- [ ] Add `[runtime.shell]` (`backend = "zish" | "bash"`, `path`, `trace_path`) in `core/src/tools/builtins/shell.rs`; wrap `zish` inside gamb's OS sandbox (**D1**), pass `3>>trace.jsonl`, parse exit status/ms from JSONL.
- [ ] Ship `@std/no-python-guard` Wasm middleware (nudge + feat hint) and document optional sandbox PATH exclusion of `python*` for hard enforcement.
- [ ] Exclude `python` from `verify` runs under harness policy.
- [ ] Extend `cli/src/doctor.rs` to verify `zish`, sandbox backend, `$ZISH_FEAT_PATH`, zero-Python status, and installed feats.
- [ ] Port `examples/local-model/bonsai` to pure `zish` (`# zish-deps:`).

### Phase 1 — Local OSS Client, Prefill Efficiency & Budget Controls
- [ ] Add `/v1/chat/completions` client backend + SSE accumulator (`reasoning_content`/`<think>`, empty auth omission, `web_search` off, configurable loopback retries, expanded overflow matching).
- [ ] Add sampling, `chat_template_kwargs` (`enable_thinking`), `cache_prompt`, and `slot_id` controls.
- [ ] Refactor `providers.rs` to multi-provider + per-role routing (`main`/`worker`/`critic`/`compact`/`title`).
- [ ] Add server context-window discovery (`/props`, `/api/show`, `max_model_len`) + local budget presets.
- [ ] Implement **frozen-prefix prompt layout** + disable `@std/session-title` pragma on local profiles.
- [ ] Implement **output spill-to-file** in `@std/output-limit` (2–8 KB cap + `pk` slice hint).
- [ ] Add per-path write lock in `engine/builtin.rs` + lightweight malformed-arg JSON repair / feedback.

### Phase 2 — Terse Feat Index, Accuracy Pack & Model Profiles
- [ ] Generate a compact, **frozen** feat cheat-sheet from `zish feat list --json` for the single `zish` tool (**D2**); validate `# zish-deps:` via `zish feat deps`.
- [ ] Build `rg` and `fq` (and optional `outline`) Zig feats in `~/rotko/zish`.
- [ ] Build `@std/hashline-edit` Wasm tool module (promote only if benchmark proves net token savings over `edit_file`/`apply_patch` on local models).
- [ ] Ship TOML model profiles (`qwen3`, `devstral`, `glm`, `deepseek`, `llama`, `bonsai`) with tuned ctx/output caps, sampling, thinking mode, and single edit dialect.
- [ ] Wire optional `jevx --local` (Shingi) middleware for off-context gating/triage.

### Phase 3 — Fleet Ensemble Formation, Message Board & Human Console
*Target topology: dozens to ~1,000+ interconnected, hibernating `zish`-resident ensembles connected by a shared message board (grey edges), supervised by humans through a small set of high-signal escalation/steering channels (green edges).*

#### 3A. Fleet & Message-Board Substrate (mostly `zish` + thin Rust supervisor)
- [ ] **Typed `bus` envelopes & cursors:** Upgrade/standardize `bus` JSONL records with `{id, ts, from, to/channel, owner, kind, hop, budget_ref, refs[], body}`—payload stays terse; bulk data/logs/diffs are passed as **file paths + content hashes**, never pasted onto the board.
- [ ] **Event-driven wake / hibernate scheduler:** Ensembles sleep at **0 VRAM / 0 live tokens** when idle. On unread `bus` cursor matching a subscription filter, the scheduler acquires a local LLM slot, restores frozen prefix + compact checkpoint + unread delta messages, runs one bounded turn, emits concise `bus` outputs, checkpoints, and releases the slot.
- [ ] **Off-context wake gating (`jevx --local`):** Screen incoming board messages via Shingi Unix socket before waking an expensive coding model—drops noise/duplicates outside the LLM's KV cache.
- [ ] **Storm & runaway breakers:** Enforce max `hop` count, per-edge rate limits, deduplication, and `budget` subtree caps (`zish` `budget`) so two ensembles cannot ping-pong endlessly and saturate the GPU.
- [ ] **Explicit ownership, sharing & escalation policy:**
  - Every ensemble declares `owner` (`human:<id>` | `shared` | `external`) and `escalation` policy (`allow` | `coordinator_only` | `never`, e.g. worker/internal ensembles that route strictly through a coordinator rather than paging humans directly).
  - External/cross-org ensembles sit behind stricter trust boundaries (separate `Policy`, stripped env, narrow `bus` channel allowlist).
- [ ] **Shared-GPU slot scheduler:** Pair hibernating ensembles with llama.cpp `slot_id` / `cache_prompt` (or vLLM/SGLang prefix-caching groups) so frequent collaborators keep warm KV prefixes and unrelated ensembles don't thrash each other.

#### 3B. gamb Human Interface (Fleet Console, Not 1,000 Chat Tabs)
- [ ] **Frame & bus supervisor (`zish/docs/frames.md` + `bus` tail + `fd 3` trace):** Live state per ensemble (sleeping/queued/running/blocked/error, owner, ctx %, KV hit rate, tok/s, budget burned, last command + exit code).
- [ ] **Ranked escalation inbox (green edges only):** Aggregates `ask`/`prompt` frames, policy denials, budget exhaustion, and coordinator summaries—hiding internal grey-edge chatter by default.
- [ ] **Fleet graph / cluster view:** Filterable by owner (`Mine` / `Shared` / `External`), channel, and status; shows node activity/spend, grey board edges vs. green human edges, and one-click drill-down into any ensemble's transcript, `fd 3` trace, artifacts, and diffs.
- [ ] **Fleet controls:** Pause/resume/freeze-budget/kill at the ensemble, team/cluster, or global level; steer a running or sleeping ensemble by injecting a green-edge message onto its inbox cursor.
- [ ] **Clean `/handoff` & checkpoint rollover** + optional read-only web/QR snapshot sharing.

### Phase 4 — OMP & Hermes Parity (Zero Python, Earned-Tax Only)
*Every addition here is opt-in and off by default unless its token ROI justifies it.*

- **OMP-track (native Rust/Zig sidecars):**
  - LSP sidecar (inline post-edit diagnostics; symbol tools promoted on demand).
  - DAP sidecar (`lldb-dap`, `gdb -i dap`, `dlv dap`—no `debugpy`).
  - Persistent `zish` session sidecar (and optional Wasm compute kernel, e.g. QuickJS/Rhai-in-Wasm).
  - Headless browser sidecar (direct CDP in Rust/Zig—no Playwright-Python).
- **Hermes-track (persistent, local-first, autonomous):**
  - Derived SQLite FTS5 memory index over JSONL transcripts & curated facts (source of truth stays plain text/JSONL, matching both repos).
  - Closed-loop writable `SKILL.md` workflow screened by `jevx` rubrics before promotion (never auto-promoting untrusted `extra` feats).
  - Persistent Rust/Zig MCP client sidecar (complementing `zish`'s one-shot `mcpc`), enforcing **D3** (`allow_python_mcp = false` default, lazy schema loading).
  - Remote execution backends (SSH/container running `zish` with `fd 3` tracing).
  - Always-on daemon & messaging gateways (Telegram/Discord/Slack/Matrix + cron) bridging straight into `bus` and gamb `Op`/`Event`.

---

## 7. Zero-Python Replacement Reference

| Typical Python idiom / tool | Replacement in this stack |
| --- | --- |
| `python3 -c` math / stats / RNG | `calc`, `cnt`, `frq`, `rand` (`zish` feats) |
| `json.loads` / `python3 -m json.tool` | `jget`, `jls` (`zish` feats) |
| `open().readlines()` / `os.walk` / `re` | `pk`, `snf`, `fq`, `rg` (`zish` feats) |
| `multiprocessing` / `concurrent.futures` | `para` (`zish` feat) |
| `requests` / `beautifulsoup4` | `web` (`zish` feat) |
| Pydantic / LLM rubric classifiers | `jevx --local` (Shingi Unix socket) |
| Python agent orchestrator | `zish` `team` + `bus` + `budget` + `frames.md` (supervised by gamb) |
| `debugpy` | Rust/Zig DAP sidecar → `lldb-dap` / `gdb` / `dlv` |
| IPython / Jupyter kernel | Persistent `zish` session sidecar (+ optional Wasm script runner) |
| Playwright-Python | Rust/Zig CDP sidecar |
| `pylsp` / Python LSP wrappers | Rust/Zig LSP sidecar |
| Python SQLite / memory | Rust `rusqlite` FTS5 (derived over JSONL/MD) |
| Python MCP SDK | `zish` `mcpc` (one-shot) + Rust/Zig persistent MCP sidecar |
| Python messaging bots | Rust async gateway adapters over `bus` / `Conversation::spawn` |

---

## 8. Acceptance Milestones & Benchmarks

Measure **three numbers** on every milestone: *task pass rate*, *total tokens (prefill + decode)*, and *KV-cache prefix hit rate*.

| Milestone | Verification |
| --- | --- |
| **M0: Armor + Zero-Python `zish`** | `gamb exec` runs shell actions via `zish` inside gamb's OS sandbox (`bwrap`+Landlock+seccomp), reads `fd 3` JSONL, verifies trap-file/secret/network blocks hold, and blocks `python3 -c` with feat hints. |
| **M1: Prefill-efficient local loop** | Loopback `llama-server` / `ollama` (8k–32k ctx) completes coding tasks with `/v1/chat/completions`, reasoning deltas, zero `web_search` errors, frozen KV prefix hits across turns, and spill-to-file output caps. |
| **M2: Token-economy accuracy pack** | Benchmark shows lower retries & lower total tokens/task with `rg`/`fq` + terse feat index + earned `hashline_edit` vs. baseline `bash` + dual edit schemas. |
| **M3: Interconnected `zish` fleet UI** | Dozens of topic-scoped ensembles (owned/shared/`escalation=never`) hibernate at 0 VRAM, wake on `bus` cursor deltas gated by `jevx`, respect `hop`/`budget` storm breakers, pass artifact refs instead of raw blobs, and surface *only* green-edge escalations/summaries in gamb's fleet console with drill-down to `fd 3` traces + diffs. |
| **M4: OMP + Hermes parity** | LSP diagnostics + native DAP + persistent `zish` kernel + FTS5 recall + rubric-gated `SKILL.md` drafting + `allow_python_mcp = false` MCP client + gateway daemon—with zero Python spawned anywhere by default. |

## Attribution

Roadmap first drafted against the Sakana Code fork of this tree, before the
rebrand to **gamb**. Prose above was rewritten to the new name; crate, package,
and WIT namespace identifiers (`sakanacode-core`, `sakanacode`, `sakanacode:*`)
were intentionally left untouched.
