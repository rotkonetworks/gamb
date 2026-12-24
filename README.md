# gamb

Local, zero-Python coding & ensemble agent harness pairing OS-level sandboxing
(`bwrap` + Landlock + seccomp) with [`zish`](https://github.com/rotkonetworks/zish)
as the single shell and feat runtime.

Forked from [`SakanaAI/SakanaCode`](https://github.com/SakanaAI/SakanaCode)
(Apache-2.0). Cloud routing and proprietary Sakana services are not used.

## What's inside

- **OS armor (single authority layer):** `bwrap` + Landlock + seccomp wraps
  `zish` directly; host-opened trace fd (`fd 3`) flows read-only into `zish`.
- **Local OSS inference wire:** OpenAI `/v1/chat/completions` backend,
  loopback-only context discovery (`llama-server`, `ollama`, `vllm`, `sglang`),
  short loopback retries, malformed-arg JSON repair, and client-side
  `[runtime.roles.*]` routing (`main`, `worker`, `critic`, `compact`, `title`).
- **Zero-Python policy:** `@std/no-python-guard` blocks client-side
  `python`/`pip`/`uv`/`pytest` calls and redirects to `zish` feats (`fq`, `rg`,
  `outline`, `pk`, `spill`, `digest`, `bus`, `ask`, `fuse`, `mem`, `verify`).
- **KV-cache hygiene:** Frozen system prompt prefix + byte-stable
  `FROZEN_FEAT_INDEX`, with workspace-local `.zish/feats/` appended only at the tail.
- **File-backed fleet & memory:** Shared `~/.zish/ensembles/*.toml` manifests,
  append-only `bus` tailer with hop-limit storm breaker, `ask_queue` human
  escalation inbox, `fleet_scheduler` with `max_running` slot gating and
  pre-wake budget checks, bounded fail-loud `USER.md`/`MEMORY.md`, and derived
  SQLite FTS5 `memory_index`.
- **Durability & safety primitives:** Durable-before-external `effect_journal`
  (`unknown` on crash recovery), `AgentMode::{Plan, Build}` gate + shell-free
  git snapshot argv helpers, `sidecars`, `skill_gate`, `remote_exec`, and
  `gateway`.

## Build & test

```sh
# Copy WIT bindings for @std/no-python-guard
cp -r std_modules/read_before_write/wit std_modules/no_python_guard/wit
(cd std_modules/no_python_guard && cargo component build --release)

# Run core tests
cargo test --manifest-path core/Cargo.toml
```

## Quick config

See [`examples/local-zish.config.toml`](examples/local-zish.config.toml) and
model profiles in [`examples/profiles/`](examples/profiles/).

## License

First-party code is licensed under the [Apache License, Version 2.0](LICENSE).
Original work Copyright 2026 Sakana AI K.K.; third-party code and assets
(including `core/third_party/wasmtime-wasi-http-46.0.1_wit/LICENSE`) retain
their own licenses.
