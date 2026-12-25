// glimmer-watch.rs — live token stream + prefill + metrics viewer for glimmer-rdna4
//
// Connects to quic-http-proxy's Unix broadcast tap socket (--tap-sock) and
// displays either:
//   - --console / --split: flicker-free 2-pane split view:
//       Left  = SAMPLE (decoded output tokens)
//       Right = PREFILL (incoming prompts, tool outputs, prefill progress)
//     with pinned top metrics bar (SAMPLE t/s, PREFILL t/s, TTFT, KV cache, RX 9070 XT).
//   - default: scrolling colored token stream with 3-line pinned header
//   - --raw: pure uncolored token stream (no header bar)
//
// Flags:
//   --raw                    pure uncolored token stream (no header bar)
//   --console                dmesg-style pure ASCII 2-pane split console (SAMPLE | PREFILL)
//   --split                  2-pane split view in a regular terminal
//   --no-reasoning           skip reasoning_content / reasoning deltas
//   --endpoint URL           tabbyAPI/proxy base URL (default: http://127.0.0.1:8096)
//   --tap-sock PATH          Unix broadcast tap socket (default: /tmp/glimmer-stream.sock)
//   --proxy-metrics URL      client/server proxy metrics URL (default: http://127.0.0.1:9096/metrics)
//   -h, --help               show usage

use anyhow::Result;
use serde_json::Value;
use std::collections::{HashMap, VecDeque};
use std::io::{self, IsTerminal, Write};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use tokio::io::{AsyncBufReadExt, BufReader};
use tokio::net::UnixStream;
use tokio::sync::Mutex;

struct Args {
    raw: bool,
    console: bool,
    split: bool,
    no_reasoning: bool,
    endpoint: String,
    tap_sock: PathBuf,
    proxy_metrics: String,
}

fn parse_args() -> Args {
    let mut raw = false;
    let mut console = false;
    let mut split = false;
    let mut no_reasoning = false;
    let mut endpoint = "http://127.0.0.1:8096".to_string();
    let mut tap_sock = PathBuf::from("/tmp/glimmer-stream.sock");
    let mut proxy_metrics = "http://127.0.0.1:9096/metrics".to_string();

    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--raw" => raw = true,
            "--console" => console = true,
            "--split" => split = true,
            "--no-reasoning" => no_reasoning = true,
            "--endpoint" => {
                if let Some(v) = args.get(i + 1) {
                    endpoint = v.trim_end_matches('/').to_string();
                    i += 1;
                }
            }
            "--tap-sock" => {
                if let Some(v) = args.get(i + 1) {
                    tap_sock = PathBuf::from(v);
                    i += 1;
                }
            }
            "--proxy-metrics" => {
                if let Some(v) = args.get(i + 1) {
                    proxy_metrics = v.clone();
                    i += 1;
                }
            }
            "-h" | "--help" => {
                println!(
                    "Usage: glimmer-watch [--raw] [--console] [--split] [--no-reasoning] [--endpoint URL] [--tap-sock PATH] [--proxy-metrics URL]"
                );
                std::process::exit(0);
            }
            other => {
                eprintln!("glimmer-watch: unknown option: {other}");
                std::process::exit(2);
            }
        }
        i += 1;
    }

    Args {
        raw,
        console,
        split,
        no_reasoning,
        endpoint,
        tap_sock,
        proxy_metrics,
    }
}

fn epoch_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

#[derive(Default, Clone)]
struct MetricsSnapshot {
    // From /v1/status
    completed: u64,
    active_jobs: u64,
    generated_tokens: u64,
    generated_seconds: f64,
    prefilled_tokens: u64,
    server_live_tok_s: Option<f64>,
    kv_cached_tokens: u64,
    kv_max_tokens: u64,
    kv_hit_rate: f64,
    active_prefill_note: Option<String>,
    active_sample_note: Option<String>,
    // Sliding windows
    window_tok_s: Option<f64>,
    gen_samples: VecDeque<(u64, u64)>,
    window_prefill_tok_s: Option<f64>,
    prefill_samples: VecDeque<(u64, u64)>,
    last_ttft_s: Option<f64>,
    // From /_glimmer/metrics or --proxy-metrics
    gpu_busy: Option<f64>,
    vram_used_bytes: Option<f64>,
    vram_total_bytes: Option<f64>,
    ram_used_bytes: Option<f64>,
    ram_total_bytes: Option<f64>,
    temp_edge: Option<f64>,
    temp_junc: Option<f64>,
    temp_mem: Option<f64>,
    power_watts: Option<f64>,
    sclk_mhz: Option<f64>,
    // From proxy metrics (bandwidth & QUIC health)
    net_tx_bytes: u64,
    net_rx_bytes: u64,
    tx_samples: VecDeque<(u64, u64)>,
    rx_samples: VecDeque<(u64, u64)>,
    window_tx_bps: Option<f64>,
    window_rx_bps: Option<f64>,
    quic_connected: Option<bool>,
    quic_rtt_ms: Option<f64>,
    quic_lost: Option<u64>,
}

fn parse_prom_metrics(text: &str) -> HashMap<String, f64> {
    let mut map = HashMap::new();
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if let Some((k, v)) = line.rsplit_once(' ') {
            if let Ok(val) = v.trim().parse::<f64>() {
                map.insert(k.trim().to_string(), val);
            }
        }
    }
    map
}

fn apply_amdgpu_metrics(snap: &mut MetricsSnapshot, m: &HashMap<String, f64>) {
    if let Some(&v) = m.get("amdgpu_gpu_busy_percent") {
        snap.gpu_busy = Some(v);
    }
    if let Some(&v) = m.get("amdgpu_vram_used_bytes") {
        snap.vram_used_bytes = Some(v);
    }
    if let Some(&v) = m.get("amdgpu_vram_total_bytes") {
        snap.vram_total_bytes = Some(v);
    }
    if let Some(&v) = m.get("amdgpu_temp_edge_celsius") {
        snap.temp_edge = Some(v);
    }
    if let Some(&v) = m.get("amdgpu_temp_junction_celsius") {
        snap.temp_junc = Some(v);
    }
    if let Some(&v) = m.get("amdgpu_temp_mem_celsius") {
        snap.temp_mem = Some(v);
    }
    if let Some(&v) = m.get("amdgpu_power_watts") {
        snap.power_watts = Some(v);
    }
    if let Some(&v) = m.get("amdgpu_sclk_mhz") {
        snap.sclk_mhz = Some(v);
    }
    if let Some(&v) = m.get("host_mem_used_bytes") {
        snap.ram_used_bytes = Some(v);
    }
    if let Some(&v) = m.get("host_mem_total_bytes") {
        snap.ram_total_bytes = Some(v);
    }
}

fn fmt_rate(bps: f64) -> String {
    if bps >= 1_048_576.0 {
        format!("{:.1}MB/s", bps / 1_048_576.0)
    } else if bps >= 1024.0 {
        format!("{:.0}KB/s", bps / 1024.0)
    } else {
        format!("{:.0}B/s", bps.max(0.0))
    }
}

fn fmt_bytes(bytes: u64) -> String {
    let b = bytes as f64;
    if b >= 1_073_741_824.0 {
        format!("{:.2}GB", b / 1_073_741_824.0)
    } else if b >= 1_048_576.0 {
        format!("{:.1}MB", b / 1_048_576.0)
    } else {
        format!("{:.0}KB", b / 1024.0)
    }
}

fn update_rate_window(samples: &mut VecDeque<(u64, u64)>, prev: u64, cur: u64, now_ms: u64) -> Option<f64> {
    if cur < prev {
        samples.clear();
    }
    samples.push_back((now_ms, cur));
    while samples.len() > 2 {
        if let Some(&(ts, _)) = samples.front() {
            if now_ms.saturating_sub(ts) > 2500 {
                samples.pop_front();
            } else {
                break;
            }
        }
    }
    if samples.len() > 5 {
        samples.pop_front();
    }
    if let (Some(&(t0, g0)), Some(&(t1, g1))) = (samples.front(), samples.back()) {
        if t1 > t0 && g1 >= g0 {
            return Some((g1 - g0) as f64 / ((t1 - t0) as f64 / 1000.0));
        }
    }
    None
}

async fn fetch_metrics_once(
    client: &reqwest::Client,
    endpoint: &str,
    proxy_metrics_url: &str,
    shared: &Arc<Mutex<MetricsSnapshot>>,
) {
    let status_url = format!("{endpoint}/v1/status");
    let gpu_url = format!("{endpoint}/_glimmer/metrics");

    let (status_res, gpu_res, proxy_res) = tokio::join!(
        client.get(&status_url).send(),
        client.get(&gpu_url).send(),
        client.get(proxy_metrics_url).send()
    );

    let mut snap = shared.lock().await;

    if let Ok(resp) = status_res {
        if let Ok(json) = resp.json::<Value>().await {
            let prev_gen = snap.generated_tokens;
            let prev_pf = snap.prefilled_tokens;
            snap.completed = json.get("completed").and_then(|v| v.as_u64()).unwrap_or(0);
            snap.generated_tokens = json
                .get("generated_tokens")
                .and_then(|v| v.as_u64())
                .unwrap_or(0);
            snap.generated_seconds = json
                .get("generated_seconds")
                .and_then(|v| v.as_f64())
                .unwrap_or(0.0);
            snap.prefilled_tokens = json
                .get("prefilled_tokens")
                .and_then(|v| v.as_u64())
                .unwrap_or(0);

            let now_ms = epoch_ms();
            let cur_gen = snap.generated_tokens;
            let cur_pf = snap.prefilled_tokens;
            snap.window_tok_s = update_rate_window(&mut snap.gen_samples, prev_gen, cur_gen, now_ms);
            snap.window_prefill_tok_s =
                update_rate_window(&mut snap.prefill_samples, prev_pf, cur_pf, now_ms);

            snap.active_prefill_note = None;
            snap.active_sample_note = None;
            if let Some(jobs) = json.get("jobs").and_then(|v| v.as_array()) {
                snap.active_jobs = jobs.len() as u64;
                snap.server_live_tok_s = jobs
                    .iter()
                    .filter_map(|j| j.get("tokens_per_second").and_then(|v| v.as_f64()))
                    .next();

                for j in jobs {
                    let stage = j.get("stage").and_then(|v| v.as_str()).unwrap_or("");
                    let prompt_t = j.get("prompt_tokens").and_then(|v| v.as_u64()).unwrap_or(0);
                    let cached_t = j.get("cached_tokens").and_then(|v| v.as_u64()).unwrap_or(0);
                    let prefill_t = j.get("prefill_tokens").and_then(|v| v.as_u64()).unwrap_or(0);
                    let gen_t = j.get("gen_tokens").and_then(|v| v.as_u64()).unwrap_or(0);
                    if matches!(stage, "prefill" | "queued" | "waiting" | "resuming")
                        && snap.active_prefill_note.is_none()
                    {
                        snap.active_prefill_note = Some(format!(
                            "{stage} {prefill_t}/{prompt_t} tok ({cached_t} cached)"
                        ));
                    } else if stage == "generating" && snap.active_sample_note.is_none() {
                        snap.active_sample_note = Some(format!("gen {gen_t} tok"));
                    }
                }
            } else {
                snap.active_jobs = 0;
                snap.server_live_tok_s = None;
            }

            if let Some(cache) = json.get("cache") {
                snap.kv_cached_tokens = cache
                    .get("cached_tokens")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(0);
                snap.kv_max_tokens = cache
                    .get("max_tokens")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(0);
                snap.kv_hit_rate = cache
                    .get("hit_rate")
                    .and_then(|v| v.as_f64())
                    .unwrap_or(0.0);
            }
        }
    }

    if let Ok(resp) = gpu_res {
        if resp.status().is_success() {
            if let Ok(text) = resp.text().await {
                let m = parse_prom_metrics(&text);
                apply_amdgpu_metrics(&mut snap, &m);
            }
        }
    }

    if let Ok(resp) = proxy_res {
        if resp.status().is_success() {
            if let Ok(text) = resp.text().await {
                let m = parse_prom_metrics(&text);
                apply_amdgpu_metrics(&mut snap, &m);
                let now_ms = epoch_ms();
                if let Some(&v) = m.get("quic_proxy_bytes_tx_total") {
                    let prev_tx = snap.net_tx_bytes;
                    let cur_tx = v.max(0.0) as u64;
                    snap.net_tx_bytes = cur_tx;
                    snap.window_tx_bps =
                        update_rate_window(&mut snap.tx_samples, prev_tx, cur_tx, now_ms);
                }
                if let Some(&v) = m.get("quic_proxy_bytes_rx_total") {
                    let prev_rx = snap.net_rx_bytes;
                    let cur_rx = v.max(0.0) as u64;
                    snap.net_rx_bytes = cur_rx;
                    snap.window_rx_bps =
                        update_rate_window(&mut snap.rx_samples, prev_rx, cur_rx, now_ms);
                }
                snap.quic_connected = m.get("quic_proxy_connected").map(|&v| v >= 0.5);
                snap.quic_rtt_ms = m.get("quic_proxy_rtt_ms").copied();
                snap.quic_lost = m.get("quic_proxy_lost_packets_total").map(|&v| v as u64);
            }
        }
    }
}

fn sanitize_console_str(s: &str, ascii_only: bool) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        if ch == '\r' {
            continue;
        }
        if ch == '\t' {
            out.push_str("  ");
            continue;
        }
        if ch.is_control() && ch != '\n' {
            continue;
        }
        if ascii_only && !ch.is_ascii() {
            match ch {
                '—' | '–' | '─' | '━' => out.push('-'),
                '’' | '‘' => out.push('\''),
                '“' | '”' => out.push('"'),
                '…' => out.push_str("..."),
                '·' | '•' => out.push('.'),
                '→' => out.push_str("->"),
                '←' => out.push_str("<-"),
                '│' | '┃' => out.push('|'),
                '°' => out.push(' '),
                _ => out.push('?'),
            }
        } else {
            out.push(ch);
        }
    }
    out
}

fn pad_or_trunc(s: &str, width: usize) -> String {
    let mut out: String = s.chars().take(width).collect();
    let len = out.chars().count();
    if len < width {
        out.extend(std::iter::repeat_n(' ', width - len));
    }
    out
}

fn truncate_chars(s: &str, max_cols: usize) -> String {
    s.chars().take(max_cols).collect()
}

struct TextPane {
    lines: VecDeque<String>,
    current: String,
    max_lines: usize,
    ascii_only: bool,
}

impl TextPane {
    fn new(max_lines: usize, ascii_only: bool) -> Self {
        Self {
            lines: VecDeque::new(),
            current: String::new(),
            max_lines,
            ascii_only,
        }
    }

    fn push_text(&mut self, raw: &str) {
        let text = sanitize_console_str(raw, self.ascii_only);
        for ch in text.chars() {
            if ch == '\n' {
                let line = std::mem::take(&mut self.current);
                self.lines.push_back(line);
                while self.lines.len() > self.max_lines {
                    self.lines.pop_front();
                }
            } else {
                self.current.push(ch);
            }
        }
    }

    fn visible_rows(&self, width: usize, height: usize) -> Vec<String> {
        if width == 0 || height == 0 {
            return Vec::new();
        }
        // Only wrap enough recent logical lines to easily fill `height`.
        let mut wrapped: Vec<String> = Vec::new();
        let all_lines = self.lines.iter().map(|s| s.as_str()).chain(std::iter::once(self.current.as_str()));
        let total_logical = self.lines.len() + 1;
        let skip = total_logical.saturating_sub(height.saturating_mul(2).max(40));
        for line in all_lines.skip(skip) {
            if line.is_empty() {
                wrapped.push(String::new());
                continue;
            }
            let mut cur = String::with_capacity(width.min(line.len()));
            let mut count = 0usize;
            for ch in line.chars() {
                if count >= width {
                    wrapped.push(std::mem::take(&mut cur));
                    count = 0;
                }
                cur.push(ch);
                count += 1;
            }
            wrapped.push(cur);
        }
        let take_start = wrapped.len().saturating_sub(height);
        let mut out = Vec::with_capacity(height);
        for line in &wrapped[take_start..] {
            out.push(pad_or_trunc(line, width));
        }
        while out.len() < height {
            out.insert(0, " ".repeat(width));
        }
        out
    }
}

fn unescape_json_fragment(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars();
    while let Some(ch) = chars.next() {
        if ch == '\\' {
            match chars.next() {
                Some('n') => out.push('\n'),
                Some('r') => {}
                Some('t') => out.push_str("  "),
                Some('"') => out.push('"'),
                Some('\\') => out.push('\\'),
                Some(other) => {
                    out.push('\\');
                    out.push(other);
                }
                None => break,
            }
        } else {
            out.push(ch);
        }
    }
    out
}

fn clip_message_body(text: &str, max_chars: usize) -> String {
    let total = text.chars().count();
    if total <= max_chars {
        return text.to_string();
    }
    let head: String = text.chars().take(max_chars / 3).collect();
    let tail_skip = total.saturating_sub((max_chars * 2) / 3);
    let tail: String = text.chars().skip(tail_skip).collect();
    format!("{head}\n  ... [{total} chars] ...\n{tail}")
}

fn extract_content_text(content: Option<&Value>) -> String {
    match content {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(arr)) => arr
            .iter()
            .filter_map(|item| item.get("text").and_then(|v| v.as_str()))
            .collect::<Vec<_>>()
            .join("\n"),
        Some(other) => other.to_string(),
        None => String::new(),
    }
}

fn extract_prefill_preview(req_id: u64, mode: &str, total_bytes: u64, payload: &str) -> String {
    let kb = total_bytes as f64 / 1024.0;
    if mode == "FULL" {
        if let Ok(json) = serde_json::from_str::<Value>(payload) {
            if let Some(msgs) = json.get("messages").and_then(|v| v.as_array()) {
                let mut out = format!("[#{req_id} PREFILL {kb:.1}KB | {} msgs]\n", msgs.len());
                let start = msgs.len().saturating_sub(2);
                for msg in &msgs[start..] {
                    let role = msg.get("role").and_then(|v| v.as_str()).unwrap_or("?");
                    let body = extract_content_text(msg.get("content"));
                    let body = clip_message_body(&body, 1400);
                    if !body.is_empty() {
                        out.push_str(&format!("{role}: {body}\n"));
                    } else if let Some(tcs) = msg.get("tool_calls").and_then(|v| v.as_array()) {
                        out.push_str(&format!("{role}: [{} tool_call(s)]\n", tcs.len()));
                    }
                }
                out.push('\n');
                return out;
            }
            if let Some(prompt) = json.get("prompt").and_then(|v| v.as_str()) {
                let body = clip_message_body(prompt, 1400);
                return format!("[#{req_id} PREFILL {kb:.1}KB]\n{body}\n\n");
            }
        }
    }

    let unescaped = unescape_json_fragment(payload);
    let body = clip_message_body(&unescaped, 1600);
    format!("[#{req_id} PREFILL {kb:.1}KB ({mode})]\n{body}\n\n")
}

fn render_split_frame(
    snap: &MetricsSnapshot,
    sample_pane: &TextPane,
    prefill_pane: &TextPane,
    cols: u16,
    rows: u16,
) {
    let w = (cols as usize).max(40);
    let h = (rows as usize).max(8);
    // Avoid writing the very bottom-right cell of Linux fbcon so auto-wrap never scrolls the header.
    let usable_w = w.saturating_sub(1);
    let left_w = usable_w / 2;
    let right_w = usable_w.saturating_sub(left_w + 1);
    let body_h = h.saturating_sub(3);

    let avg_tok_s = if snap.generated_seconds > 0.0 {
        snap.generated_tokens as f64 / snap.generated_seconds
    } else {
        0.0
    };
    let live_tok_s = snap.window_tok_s.or(snap.server_live_tok_s).unwrap_or(0.0);
    let pf_tok_s = snap.window_prefill_tok_s.unwrap_or(0.0);
    let ttft_s = snap.last_ttft_s.unwrap_or(0.0);
    let cached_k = snap.kv_cached_tokens as f64 / 1000.0;
    let max_k = snap.kv_max_tokens as f64 / 1000.0;
    let hit_pct = snap.kv_hit_rate * 100.0;

    let row1 = pad_or_trunc(
        &format!(
            " GLIMMER 30B | SAMPLE {live_tok_s:5.1} t/s (avg {avg_tok_s:4.1}) | PREFILL {pf_tok_s:5.0} t/s | TTFT {ttft_s:4.2}s | KV {cached_k:4.1}k/{max_k:.0}k ({hit_pct:2.0}%) | jobs {}/{} ",
            snap.active_jobs, snap.completed
        ),
        w,
    );

    let busy = snap
        .gpu_busy
        .map(|v| format!("{v:3.0}%"))
        .unwrap_or_else(|| " --%".into());
    let vram = match (snap.vram_used_bytes, snap.vram_total_bytes) {
        (Some(u), Some(t)) => format!("{:.1}/{:.1} GiB", u / 1073741824.0, t / 1073741824.0),
        _ => "--/-- GiB".into(),
    };
    let ram = match (snap.ram_used_bytes, snap.ram_total_bytes) {
        (Some(u), Some(t)) => format!("{:.1}/{:.1} GiB", u / 1073741824.0, t / 1073741824.0),
        _ => "--/-- GiB".into(),
    };
    let tx_r = fmt_rate(snap.window_tx_bps.unwrap_or(0.0));
    let rx_r = fmt_rate(snap.window_rx_bps.unwrap_or(0.0));
    let net_tot = fmt_bytes(snap.net_tx_bytes.saturating_add(snap.net_rx_bytes));
    let temps = match (snap.temp_edge, snap.temp_junc, snap.temp_mem) {
        (Some(e), Some(j), Some(m)) => format!("{e:.0}/{j:.0}/{m:.0}C"),
        (Some(e), _, _) => format!("{e:.0}C"),
        _ => "--C".into(),
    };
    let watts = snap
        .power_watts
        .map(|v| format!("{v:.0}W"))
        .unwrap_or_else(|| "--W".into());
    let sclk = snap
        .sclk_mhz
        .map(|v| format!("{v:.0}MHz"))
        .unwrap_or_else(|| "--MHz".into());
    let in_k = snap.prefilled_tokens as f64 / 1000.0;
    let out_k = snap.generated_tokens as f64 / 1000.0;

    let row2 = pad_or_trunc(
        &format!(
            " RX 9070 XT  | GPU {busy} | VRAM {vram} | RAM {ram} | {temps} {watts} {sclk} | NET tx {tx_r} rx {rx_r} ({net_tot}) | in {in_k:.1}k / out {out_k:.1}k tok "
        ),
        w,
    );

    let left_hdr = match snap.active_sample_note {
        Some(ref note) => format!(" SAMPLE (decode)  [{note}]"),
        None => " SAMPLE (decode)".to_string(),
    };
    let right_hdr = match snap.active_prefill_note {
        Some(ref note) => format!(" PREFILL (input)  [{note}]"),
        None => " PREFILL (input)".to_string(),
    };
    let row3 = format!(
        "{}|{}",
        pad_or_trunc(&left_hdr, left_w),
        pad_or_trunc(&right_hdr, right_w + 1)
    );

    let left_rows = sample_pane.visible_rows(left_w, body_h);
    let right_rows = prefill_pane.visible_rows(right_w, body_h);

    let mut frame = String::with_capacity(w * h + 256);
    frame.push_str("\x1b[1;1H\x1b[7m");
    frame.push_str(&row1);
    frame.push_str("\x1b[0m\x1b[2;1H");
    frame.push_str(&row2);
    frame.push_str("\x1b[3;1H\x1b[7m");
    frame.push_str(&row3);
    frame.push_str("\x1b[0m");

    for r in 0..body_h {
        frame.push_str(&format!("\x1b[{};1H", r + 4));
        frame.push_str(&left_rows[r]);
        frame.push('|');
        frame.push_str(&right_rows[r]);
    }

    let mut out = io::stdout().lock();
    let _ = out.write_all(frame.as_bytes());
    let _ = out.flush();
}

fn render_header(snap: &MetricsSnapshot, cols: u16, rows: u16, last_rows: &mut u16) {
    let w = cols.max(20) as usize;
    let avg_tok_s = if snap.generated_seconds > 0.0 {
        snap.generated_tokens as f64 / snap.generated_seconds
    } else {
        0.0
    };
    let live_tok_s = snap.window_tok_s.or(snap.server_live_tok_s).unwrap_or(0.0);
    let pf_tok_s = snap.window_prefill_tok_s.unwrap_or(0.0);
    let ttft_s = snap.last_ttft_s.unwrap_or(0.0);
    let cached_k = snap.kv_cached_tokens as f64 / 1000.0;
    let max_k = snap.kv_max_tokens as f64 / 1000.0;
    let hit_pct = snap.kv_hit_rate * 100.0;

    let row1 = truncate_chars(
        &format!(
            " GLIMMER │ LIVE {live_tok_s:5.1} t/s (avg {avg_tok_s:4.1}) │ PF {pf_tok_s:5.0} t/s │ TTFT {ttft_s:4.2}s │ KV {cached_k:4.1}k/{max_k:.0}k ({hit_pct:2.0}%) │ jobs {}/{}",
            snap.active_jobs, snap.completed
        ),
        w,
    );

    let busy = snap
        .gpu_busy
        .map(|v| format!("{v:3.0}%"))
        .unwrap_or_else(|| " --%".into());
    let vram = match (snap.vram_used_bytes, snap.vram_total_bytes) {
        (Some(u), Some(t)) => format!("{:.1}/{:.1} GiB", u / 1073741824.0, t / 1073741824.0),
        _ => "--/-- GiB".into(),
    };
    let ram = match (snap.ram_used_bytes, snap.ram_total_bytes) {
        (Some(u), Some(t)) => format!("{:.1}/{:.1} GiB", u / 1073741824.0, t / 1073741824.0),
        _ => "--/-- GiB".into(),
    };
    let tx_r = fmt_rate(snap.window_tx_bps.unwrap_or(0.0));
    let rx_r = fmt_rate(snap.window_rx_bps.unwrap_or(0.0));
    let net_tot = fmt_bytes(snap.net_tx_bytes.saturating_add(snap.net_rx_bytes));
    let temps = match (snap.temp_edge, snap.temp_junc, snap.temp_mem) {
        (Some(e), Some(j), Some(m)) => format!("{e:.0}/{j:.0}/{m:.0}°C"),
        (Some(e), _, _) => format!("{e:.0}°C"),
        _ => "--°C".into(),
    };
    let watts = snap
        .power_watts
        .map(|v| format!("{v:.0}W"))
        .unwrap_or_else(|| "--W".into());
    let quic = match (snap.quic_connected, snap.quic_rtt_ms, snap.quic_lost) {
        (Some(false), _, _) => "DOWN".into(),
        (Some(true), Some(rtt), Some(loss)) => format!("{rtt:.2}ms (loss {loss})"),
        _ => "--".into(),
    };

    let row2 = truncate_chars(
        &format!(" RX 9070 XT │ GPU {busy} │ VRAM {vram} │ RAM {ram} │ {temps} · {watts} │ NET tx {tx_r} rx {rx_r} ({net_tot}) │ QUIC {quic}"),
        w,
    );
    let row3 = "─".repeat(w);

    let mut out = io::stdout().lock();
    if *last_rows != rows && rows >= 5 {
        *last_rows = rows;
        let _ = write!(out, "\x1b[4;{rows}r\x1b[4;1H");
    }
    let _ = write!(
        out,
        "\x1b7\x1b[1;1H\x1b[2K\x1b[1;36m{row1}\x1b[0m\x1b[2;1H\x1b[2K\x1b[2;37m{row2}\x1b[0m\x1b[3;1H\x1b[2K\x1b[2;36m{row3}\x1b[0m\x1b8"
    );
    let _ = out.flush();
}

struct ScreenGuard {
    active: bool,
    split_mode: bool,
}

impl ScreenGuard {
    fn init(active: bool, split_mode: bool) -> Self {
        if active {
            let (_, rows) = crossterm::terminal::size().unwrap_or((120, 40));
            let mut out = io::stdout().lock();
            if split_mode {
                let _ = write!(out, "\x1b[?25l\x1b[2J\x1b[1;1H");
            } else if rows >= 5 {
                let _ = write!(out, "\x1b[2J\x1b[4;{rows}r\x1b[4;1H");
            } else {
                let _ = write!(out, "\x1b[2J\x1b[1;1H");
            }
            let _ = out.flush();
        }
        Self { active, split_mode }
    }

    fn restore(&mut self) {
        if self.active {
            self.active = false;
            let (_, rows) = crossterm::terminal::size().unwrap_or((120, 40));
            let mut out = io::stdout().lock();
            let cursor = if self.split_mode { "\x1b[?25h" } else { "" };
            let _ = write!(out, "{cursor}\x1b[r\x1b[0m\x1b[{rows};1H\n");
            let _ = out.flush();
        }
    }
}

impl Drop for ScreenGuard {
    fn drop(&mut self) {
        self.restore();
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum TextKind {
    None,
    Reasoning,
    Content,
    Tool,
}

struct ReqTracker {
    start_ms: u64,
    first_tok_ms: Option<u64>,
    chunk_count: u64,
    emitted_any: bool,
    active_kind: TextKind,
    prompt_tokens: Option<u64>,
    cached_tokens: Option<u64>,
    completion_tokens: Option<u64>,
}

impl ReqTracker {
    fn new(start_ms: u64) -> Self {
        Self {
            start_ms,
            first_tok_ms: None,
            chunk_count: 0,
            emitted_any: false,
            active_kind: TextKind::None,
            prompt_tokens: None,
            cached_tokens: None,
            completion_tokens: None,
        }
    }
}

fn emit_styled(out: &mut impl Write, kind: TextKind, text: &str, raw: bool, active: &mut TextKind) {
    if text.is_empty() {
        return;
    }
    if !raw && *active != kind {
        let code = match kind {
            TextKind::Reasoning => "\x1b[2;37m",
            TextKind::Content => "\x1b[0m",
            TextKind::Tool => "\x1b[36m",
            TextKind::None => "\x1b[0m",
        };
        let _ = write!(out, "{code}");
        *active = kind;
    }
    let _ = write!(out, "{text}");
    let _ = out.flush();
}

#[allow(clippy::too_many_arguments)]
async fn handle_tap_line(
    line: &str,
    args: &Args,
    split_mode: bool,
    trackers: &mut HashMap<u64, ReqTracker>,
    last_printed_req: &mut Option<u64>,
    sample_pane: &mut TextPane,
    prefill_pane: &mut TextPane,
    dirty: &mut bool,
    shared: &Arc<Mutex<MetricsSnapshot>>,
) {
    let mut parts = line.splitn(4, '\t');
    let Some(kind) = parts.next() else {
        return;
    };
    let Some(id_s) = parts.next() else {
        return;
    };
    let Ok(req_id) = id_s.parse::<u64>() else {
        return;
    };
    let ts_ms = parts.next().and_then(|s| s.parse::<u64>().ok()).unwrap_or_else(epoch_ms);

    match kind {
        "PREFILL" => {
            if !split_mode {
                return;
            }
            let Some(rest) = parts.next() else {
                return;
            };
            let mut rparts = rest.splitn(3, '\t');
            let total_bytes = rparts.next().and_then(|s| s.parse::<u64>().ok()).unwrap_or(0);
            let mode = rparts.next().unwrap_or("TAIL");
            let payload = rparts.next().unwrap_or("");
            let preview = extract_prefill_preview(req_id, mode, total_bytes, payload);
            prefill_pane.push_text(&preview);
            *dirty = true;
        }
        "START" => {
            trackers.insert(req_id, ReqTracker::new(ts_ms));
        }
        "DATA" => {
            let Some(payload) = parts.next() else {
                return;
            };
            let Ok(json) = serde_json::from_str::<Value>(payload) else {
                return;
            };
            trackers
                .entry(req_id)
                .or_insert_with(|| ReqTracker::new(ts_ms));
            let concurrent = trackers.len() > 1;
            let tr = trackers.get_mut(&req_id).unwrap();

            if let Some(usage) = json.get("usage") {
                if let Some(pt) = usage.get("prompt_tokens").and_then(|v| v.as_u64()) {
                    tr.prompt_tokens = Some(pt);
                }
                if let Some(ct) = usage
                    .get("prompt_tokens_details")
                    .and_then(|d| d.get("cached_tokens"))
                    .and_then(|v| v.as_u64())
                {
                    tr.cached_tokens = Some(ct);
                }
                if let Some(cmp) = usage.get("completion_tokens").and_then(|v| v.as_u64()) {
                    tr.completion_tokens = Some(cmp);
                }
            }

            let mut saw_text = false;
            if let Some(delta) = json
                .get("choices")
                .and_then(|c| c.get(0))
                .and_then(|c| c.get("delta"))
            {
                let reasoning = if args.no_reasoning {
                    None
                } else {
                    delta
                        .get("reasoning_content")
                        .or_else(|| delta.get("reasoning"))
                        .and_then(|v| v.as_str())
                        .filter(|s| !s.is_empty())
                };
                let content = delta
                    .get("content")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.is_empty());
                let tool_calls = delta.get("tool_calls").and_then(|v| v.as_array());
                let has_tool = tool_calls.is_some_and(|tcs| {
                    tcs.iter().any(|tc| {
                        tc.get("function").is_some_and(|f| {
                            f.get("name").and_then(|v| v.as_str()).is_some_and(|s| !s.is_empty())
                                || f.get("arguments")
                                    .and_then(|v| v.as_str())
                                    .is_some_and(|s| !s.is_empty())
                        })
                    })
                });

                if reasoning.is_some() || content.is_some() || has_tool {
                    saw_text = true;
                    if split_mode {
                        if concurrent && *last_printed_req != Some(req_id) {
                            sample_pane.push_text(&format!("\n[#{req_id}] "));
                        }
                        *last_printed_req = Some(req_id);
                        if let Some(text) = reasoning {
                            sample_pane.push_text(text);
                        }
                        if let Some(text) = content {
                            sample_pane.push_text(text);
                        }
                        if let Some(tcs) = tool_calls {
                            for tc in tcs {
                                if let Some(func) = tc.get("function") {
                                    if let Some(name) = func.get("name").and_then(|v| v.as_str()) {
                                        if !name.is_empty() {
                                            sample_pane.push_text(&format!("[tool:{name}] "));
                                        }
                                    }
                                    if let Some(arg_s) = func.get("arguments").and_then(|v| v.as_str()) {
                                        if !arg_s.is_empty() {
                                            sample_pane.push_text(arg_s);
                                        }
                                    }
                                }
                            }
                        }
                        *dirty = true;
                    } else {
                        let mut out = io::stdout().lock();
                        if !args.raw && concurrent && *last_printed_req != Some(req_id) {
                            let _ = write!(out, "\n\x1b[2;36m[#{req_id}]\x1b[0m ");
                            let _ = out.flush();
                            tr.active_kind = TextKind::None;
                        }
                        *last_printed_req = Some(req_id);

                        if let Some(text) = reasoning {
                            emit_styled(&mut out, TextKind::Reasoning, text, args.raw, &mut tr.active_kind);
                        }
                        if let Some(text) = content {
                            emit_styled(&mut out, TextKind::Content, text, args.raw, &mut tr.active_kind);
                        }
                        if let Some(tcs) = tool_calls {
                            for tc in tcs {
                                if let Some(func) = tc.get("function") {
                                    if let Some(name) = func.get("name").and_then(|v| v.as_str()) {
                                        if !name.is_empty() {
                                            let chunk = format!("[tool:{name}] ");
                                            emit_styled(&mut out, TextKind::Tool, &chunk, args.raw, &mut tr.active_kind);
                                        }
                                    }
                                    if let Some(arg_s) = func.get("arguments").and_then(|v| v.as_str()) {
                                        if !arg_s.is_empty() {
                                            emit_styled(&mut out, TextKind::Tool, arg_s, args.raw, &mut tr.active_kind);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }

            if saw_text {
                if tr.first_tok_ms.is_none() {
                    tr.first_tok_ms = Some(ts_ms);
                    let ttft_s = ts_ms.saturating_sub(tr.start_ms) as f64 / 1000.0;
                    shared.lock().await.last_ttft_s = Some(ttft_s);
                }
                tr.chunk_count += 1;
                tr.emitted_any = true;
            }
        }
        "END" => {
            if *last_printed_req == Some(req_id) {
                *last_printed_req = None;
            }
            if let Some(tr) = trackers.remove(&req_id) {
                let ttft_s = tr
                    .first_tok_ms
                    .map(|f| f.saturating_sub(tr.start_ms) as f64 / 1000.0)
                    .unwrap_or(0.0);
                let total_s = ts_ms.saturating_sub(tr.start_ms) as f64 / 1000.0;
                let decode_s = tr
                    .first_tok_ms
                    .map(|f| ts_ms.saturating_sub(f) as f64 / 1000.0)
                    .unwrap_or(0.0);
                let toks = tr.completion_tokens.unwrap_or(tr.chunk_count);
                let tok_s = if decode_s > 0.001 {
                    toks as f64 / decode_s
                } else {
                    0.0
                };
                if tr.first_tok_ms.is_some() {
                    shared.lock().await.last_ttft_s = Some(ttft_s);
                }
                if tr.emitted_any {
                    if split_mode {
                        sample_pane.push_text("\n");
                        *dirty = true;
                    } else {
                        let mut out = io::stdout().lock();
                        if args.raw {
                            let _ = write!(out, "\n");
                        } else {
                            let cache_note = match (tr.prompt_tokens, tr.cached_tokens) {
                                (Some(pt), Some(ct)) if pt > 0 => {
                                    format!(" · cache {:.0}%", (ct as f64 / pt as f64) * 100.0)
                                }
                                _ => String::new(),
                            };
                            let _ = write!(
                                out,
                                "\x1b[0m\n\x1b[2;36m─── #{req_id} · {toks} tok @ {tok_s:.1} tok/s · TTFT {ttft_s:.2}s · {total_s:.2}s{cache_note} ───\x1b[0m\n"
                            );
                        }
                        let _ = out.flush();
                    }
                }
            }
        }
        _ => {}
    }
}

#[tokio::main]
async fn main() -> Result<()> {
    let args = parse_args();
    let split_mode = !args.raw && (args.console || (args.split && io::stdout().is_terminal()));
    let use_header = !args.raw && (split_mode || io::stdout().is_terminal());
    let shared = Arc::new(Mutex::new(MetricsSnapshot::default()));
    let mut guard = ScreenGuard::init(use_header, split_mode);

    if use_header {
        let client = reqwest::Client::builder()
            .timeout(Duration::from_millis(900))
            .build()?;
        let endpoint = args.endpoint.clone();
        let proxy_metrics = args.proxy_metrics.clone();
        let mshared = shared.clone();
        let is_split = split_mode;
        tokio::spawn(async move {
            let mut last_rows = crossterm::terminal::size().map(|(_, r)| r).unwrap_or(40);
            loop {
                fetch_metrics_once(&client, &endpoint, &proxy_metrics, &mshared).await;
                if !is_split {
                    let (cols, rows) = crossterm::terminal::size().unwrap_or((120, 40));
                    let snap = mshared.lock().await.clone();
                    render_header(&snap, cols, rows, &mut last_rows);
                }
                tokio::time::sleep(Duration::from_millis(500)).await;
            }
        });
    }

    let mut trackers: HashMap<u64, ReqTracker> = HashMap::new();
    let mut last_printed_req: Option<u64> = None;
    let mut sample_pane = TextPane::new(600, args.console);
    let mut prefill_pane = TextPane::new(600, args.console);
    let mut dirty = true;
    let mut last_draw = Instant::now() - Duration::from_secs(1);
    let mut warned_disconnect = false;

    if split_mode {
        prefill_pane.push_text("waiting for POST /v1/chat/completions ...\n");
    }

    loop {
        if split_mode && (dirty || last_draw.elapsed() >= Duration::from_millis(250)) {
            let (cols, rows) = crossterm::terminal::size().unwrap_or((120, 40));
            let snap = shared.lock().await.clone();
            render_split_frame(&snap, &sample_pane, &prefill_pane, cols, rows);
            dirty = false;
            last_draw = Instant::now();
        }

        let connect_fut = UnixStream::connect(&args.tap_sock);
        let stream = tokio::select! {
            _ = tokio::signal::ctrl_c() => break,
            res = connect_fut => match res {
                Ok(s) => {
                    warned_disconnect = false;
                    s
                }
                Err(e) => {
                    if !warned_disconnect && !args.raw && !split_mode {
                        eprintln!("glimmer-watch: waiting for tap socket {} ({e})", args.tap_sock.display());
                        warned_disconnect = true;
                    }
                    tokio::select! {
                        _ = tokio::signal::ctrl_c() => break,
                        _ = tokio::time::sleep(Duration::from_secs(1)) => continue,
                    }
                }
            }
        };

        let mut lines = BufReader::new(stream).lines();
        let mut draw_tick = tokio::time::interval(Duration::from_millis(50));
        loop {
            tokio::select! {
                _ = tokio::signal::ctrl_c() => {
                    guard.restore();
                    return Ok(());
                }
                _ = draw_tick.tick(), if split_mode => {
                    if dirty || last_draw.elapsed() >= Duration::from_millis(350) {
                        let (cols, rows) = crossterm::terminal::size().unwrap_or((120, 40));
                        let snap = shared.lock().await.clone();
                        render_split_frame(&snap, &sample_pane, &prefill_pane, cols, rows);
                        dirty = false;
                        last_draw = Instant::now();
                    }
                }
                res = lines.next_line() => match res {
                    Ok(Some(line)) => {
                        handle_tap_line(
                            &line,
                            &args,
                            split_mode,
                            &mut trackers,
                            &mut last_printed_req,
                            &mut sample_pane,
                            &mut prefill_pane,
                            &mut dirty,
                            &shared,
                        )
                        .await;
                    }
                    Ok(None) | Err(_) => {
                        tokio::time::sleep(Duration::from_secs(1)).await;
                        break;
                    }
                }
            }
        }
    }

    guard.restore();
    Ok(())
}
