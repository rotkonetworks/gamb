// glimmer-bench.rs — pure-Rust, zero-Python roofline & hill-climb benchmark
//
// Subcommands:
//   glimmer-bench ceiling --model <dir> [--draft <dir>] [--bw-gbs 600]
//   glimmer-bench run [--endpoint http://127.0.0.1:8096]
//                     [--model Muse-Glimmer-1.5-30B-EXL3-3.5bpw]
//                     [--reps 6] [--max-tokens 512] [--concurrency 2]
//                     [--long 65536] [--name LABEL] [--ledger PATH]
//
// All token counts come strictly from server `usage` stats (never SSE chunk count).

use anyhow::{Context, Result};
use serde_json::{json, Value};
use std::collections::{HashMap, HashSet};
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

const FIXED_PROMPTS: &[&str] = &[
    "Write a Python implementation of an LRU cache with O(1) get and put, with docstrings and tests.",
    "Explain, step by step, how TCP congestion control works, including slow start and fast recovery.",
    "Write a short story (about 600 words) about a lighthouse keeper who finds a message in a bottle.",
    "Compare B-trees and LSM-trees for a write-heavy database workload. Use a table and give a recommendation.",
    "Write a bash script that backs up a directory to a timestamped tar.gz and keeps only the last 7 backups.",
    "Summarise the causes and consequences of the 1929 stock market crash in five paragraphs.",
];

const FILLER_WORDS: &[&str] = &[
    "river", "stone", "paper", "cloud", "engine", "garden", "silver", "market", "winter", "orange",
    "signal", "harbor", "violet", "candle", "forest", "mirror", "thunder", "copper", "meadow",
    "lantern",
];

fn now_ns() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0)
}

fn flag_val(args: &[String], flag: &str) -> Option<String> {
    args.iter()
        .position(|a| a == flag)
        .and_then(|i| args.get(i + 1).cloned())
}

fn read_safetensors_sizes(dir: &Path) -> Result<HashMap<String, u64>> {
    let mut sizes = HashMap::new();
    let mut files: Vec<PathBuf> = fs::read_dir(dir)
        .with_context(|| format!("read_dir {}", dir.display()))?
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("safetensors"))
        .collect();
    files.sort();
    for path in files {
        let mut f = File::open(&path).with_context(|| format!("open {}", path.display()))?;
        let mut len_buf = [0u8; 8];
        f.read_exact(&mut len_buf)
            .with_context(|| format!("read header len {}", path.display()))?;
        let hdr_len = u64::from_le_bytes(len_buf) as usize;
        let mut hdr_buf = vec![0u8; hdr_len];
        f.read_exact(&mut hdr_buf)
            .with_context(|| format!("read header json {}", path.display()))?;
        let hdr: Value = serde_json::from_slice(&hdr_buf)
            .with_context(|| format!("parse header json {}", path.display()))?;
        if let Some(obj) = hdr.as_object() {
            for (name, meta) in obj {
                if name == "__metadata__" {
                    continue;
                }
                if let Some(arr) = meta.get("data_offsets").and_then(|v| v.as_array()) {
                    if let (Some(s), Some(e)) = (arr.first().and_then(|v| v.as_u64()), arr.get(1).and_then(|v| v.as_u64())) {
                        sizes.insert(name.clone(), e.saturating_sub(s));
                    }
                }
            }
        }
    }
    Ok(sizes)
}

fn cmd_ceiling(args: &[String]) -> Result<()> {
    let model_dir = PathBuf::from(
        flag_val(args, "--model").ok_or_else(|| anyhow::anyhow!("--model <dir> required"))?,
    );
    let draft_dir = flag_val(args, "--draft").map(PathBuf::from);
    let bw_real: f64 = flag_val(args, "--bw-gbs")
        .and_then(|s| s.parse().ok())
        .unwrap_or(600.0);
    // RX 9070 XT 256-bit GDDR6 at 1385 MHz MCLK -> 1385 * 16 MT/s * 32 B = 709 GB/s theoretical pin peak
    let bw_peak: f64 = 709.0;

    let sizes = read_safetensors_sizes(&model_dir)?;
    let mut dense_b = 0u64;
    let mut experts_b = 0u64;
    let mut lm_head_b = 0u64;
    let mut vision_b = 0u64;
    let mut embed_b = 0u64;
    let mut total_b = 0u64;
    for (name, nb) in &sizes {
        total_b += *nb;
        let low = name.to_ascii_lowercase();
        if low.contains("lm_head") {
            lm_head_b += *nb;
        } else if low.contains("expert") {
            experts_b += *nb;
        } else if low.contains("vision") || low.contains("visual") || low.contains("multi_modal") {
            vision_b += *nb;
        } else if low.contains("embed_tokens") {
            embed_b += *nb;
        } else {
            dense_b += *nb;
        }
    }

    let mut draft_layer_b = 0u64;
    let mut draft_head_b = 0u64;
    let mut draft_total_b = 0u64;
    if let Some(ref ddir) = draft_dir {
        if ddir.is_dir() {
            let dsizes = read_safetensors_sizes(ddir)?;
            for (name, nb) in &dsizes {
                draft_total_b += *nb;
                if name.to_ascii_lowercase().contains("lm_head") {
                    draft_head_b += *nb;
                } else {
                    draft_layer_b += *nb;
                }
            }
        }
    }

    let cfg_path = model_dir.join("config.json");
    let cfg: Value = if cfg_path.exists() {
        serde_json::from_str(&fs::read_to_string(&cfg_path)?).unwrap_or(Value::Null)
    } else {
        Value::Null
    };
    let text_cfg = cfg.get("text_config").unwrap_or(&cfg);

    let num_layers = text_cfg.get("num_hidden_layers").and_then(|v| v.as_u64()).unwrap_or(0);
    let hidden = text_cfg.get("hidden_size").and_then(|v| v.as_u64()).unwrap_or(0);
    let n_heads = text_cfg.get("num_attention_heads").and_then(|v| v.as_u64()).unwrap_or(0);
    let n_kv = text_cfg.get("num_key_value_heads").and_then(|v| v.as_u64()).unwrap_or(0);
    let head_dim = text_cfg
        .get("head_dim")
        .and_then(|v| v.as_u64())
        .unwrap_or_else(|| if n_heads > 0 { hidden / n_heads } else { 0 });
    let vocab = text_cfg.get("vocab_size").and_then(|v| v.as_u64()).unwrap_or(0);
    let n_exp = text_cfg
        .get("num_experts")
        .or_else(|| text_cfg.get("num_local_experts"))
        .and_then(|v| v.as_u64())
        .unwrap_or(0);
    let top_k = text_cfg.get("num_experts_per_tok").and_then(|v| v.as_u64()).unwrap_or(0);

    // Count full-attention layers from layer_types if hybrid, else assume all layers.
    let kv_layers: u64 = text_cfg
        .get("layer_types")
        .and_then(|v| v.as_array())
        .map(|arr| {
            arr.iter()
                .filter(|x| x.as_str().is_some_and(|s| s.contains("full") || s == "attention" || s == "global"))
                .count() as u64
        })
        .filter(|&c| c > 0)
        .unwrap_or(num_layers);

    // Q4 KV cache bytes/token ≈ 0.5 bytes/element × 2 (K+V) × kv_layers × n_kv × head_dim (+ ~10% scale overhead)
    let kv_b_per_tok = kv_layers as f64 * 2.0 * n_kv as f64 * head_dim as f64 * 0.55;

    let dense_gb = dense_b as f64 / 1e9;
    let experts_gb = experts_b as f64 / 1e9;
    let lm_head_gb = lm_head_b as f64 / 1e9;
    let vision_gb = vision_b as f64 / 1e9;
    let embed_gb = embed_b as f64 / 1e9;
    let total_gb = total_b as f64 / 1e9;
    let draft_layer_gb = draft_layer_b as f64 / 1e9;
    let draft_head_gb = draft_head_b as f64 / 1e9;
    let draft_total_gb = draft_total_b as f64 / 1e9;

    println!("## Checkpoint Breakdown (safetensors headers only)");
    println!("| component | bytes | GB (1e9) |");
    println!("| --- | ---: | ---: |");
    println!("| dense (attn/linattn/shared/norms) | {dense_b} | {dense_gb:.4} |");
    println!("| experts (routed MoE) | {experts_b} | {experts_gb:.4} |");
    println!("| lm_head | {lm_head_b} | {lm_head_gb:.4} |");
    println!("| embed_tokens | {embed_b} | {embed_gb:.4} |");
    println!("| vision | {vision_b} | {vision_gb:.4} |");
    println!("| **main total** | **{total_b}** | **{total_gb:.4}** |");
    println!("| draft_layers | {draft_layer_b} | {draft_layer_gb:.4} |");
    println!("| draft_lm_head | {draft_head_b} | {draft_head_gb:.4} |");
    println!("| **draft total** | **{draft_total_b}** | **{draft_total_gb:.4}** |");
    println!();
    println!("## Architecture (config.json)");
    println!(
        "layers={num_layers} (kv_layers={kv_layers}) hidden={hidden} heads={n_heads} kv_heads={n_kv} head_dim={head_dim} vocab={vocab} experts={n_exp} top_k={top_k}"
    );
    println!(
        "estimated Q4 KV: {:.1} B/tok ({:.2} GB @ 128K)",
        kv_b_per_tok,
        kv_b_per_tok * 131072.0 / 1e9
    );

    // Note: Muse-Glimmer may be dense or MoE; handle both cleanly.
    let per_step_active_target_gb = |k_verify: u64| -> f64 {
        let exp_part = if experts_b > 0 && n_exp > 0 && top_k > 0 {
            let p = top_k as f64 / n_exp as f64;
            let union = 1.0 - (1.0 - p).powi(k_verify as i32);
            experts_gb * union
        } else {
            experts_gb
        };
        dense_gb + lm_head_gb + exp_part
    };

    // DFlash2 drafts a parallel block of 15 tokens in 1 forward pass of draft_layers (+1 draft head pass).
    // Verify checks 16 tokens (1 bonus + 15 drafted) in 1 target forward pass.
    // Accepted tokens per step = 1 + 15 * accept_rate.
    let modes: &[(&str, bool, f64)] = &[
        ("No spec (a=1.00)", false, 1.0),
        ("DFlash2 30% (a=5.50)", true, 5.5),
        ("DFlash2 50% (a=8.50)", true, 8.5),
        ("DFlash2 75% (a=12.25)", true, 12.25),
        ("DFlash2 95% (a=15.25)", true, 15.25),
    ];

    println!();
    println!("## Theoretical c1 Decode Ceilings (tok/s)");
    println!("| mode | B/step @4K | {bw_real:.0}GB/s @4K | {bw_peak:.0}GB/s @4K | {bw_real:.0}GB/s @32K | {bw_real:.0}GB/s @128K |");
    println!("| --- | ---: | ---: | ---: | ---: | ---: |");
    for &(label, use_draft, accept) in modes {
        let target_gb = per_step_active_target_gb(if use_draft { 16 } else { 1 });
        let draft_gb = if use_draft { draft_layer_gb + draft_head_gb } else { 0.0 };
        let b4 = target_gb + draft_gb + kv_b_per_tok * 4096.0 / 1e9;
        let b32 = target_gb + draft_gb + kv_b_per_tok * 32768.0 / 1e9;
        let b128 = target_gb + draft_gb + kv_b_per_tok * 131072.0 / 1e9;
        println!(
            "| {label} | {b4:.2} GB | {:.0} | {:.0} | {:.0} | {:.0} |",
            bw_real / (b4 / accept),
            bw_peak / (b4 / accept),
            bw_real / (b32 / accept),
            bw_real / (b128 / accept),
        );
    }

    Ok(())
}

struct ChatResult {
    ttft_s: f64,
    wall_s: f64,
    decode_tok_s: Option<f64>,
    prompt_tokens: u64,
    cached_tokens: u64,
    completion_tokens: u64,
    text: String,
    t0: Instant,
    t_end: Instant,
}

async fn stream_chat(
    client: &reqwest::Client,
    endpoint: &str,
    model: &str,
    prompt: &str,
    max_tokens: u64,
    temperature: f64,
    extra: Option<Value>,
) -> Result<ChatResult> {
    let mut body = json!({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "stream": true,
        "stream_options": {"include_usage": true},
        "temperature": temperature,
    });
    if let Some(Value::Object(map)) = extra {
        if let Some(obj) = body.as_object_mut() {
            for (k, v) in map {
                obj.insert(k, v);
            }
        }
    }

    let url = format!("{}/v1/chat/completions", endpoint.trim_end_matches('/'));
    let t0 = Instant::now();
    let mut resp = client
        .post(&url)
        .json(&body)
        .send()
        .await
        .with_context(|| format!("POST {url}"))?
        .error_for_status()
        .context("HTTP error status")?;

    let mut t_first: Option<Instant> = None;
    let mut buf = Vec::<u8>::new();
    let mut text = String::new();
    let mut prompt_tokens = 0u64;
    let mut cached_tokens = 0u64;
    let mut completion_tokens = 0u64;

    while let Some(chunk) = resp.chunk().await.context("read stream chunk")? {
        buf.extend_from_slice(&chunk);
        while let Some(pos) = buf.iter().position(|&b| b == b'\n') {
            let mut line = buf.drain(..=pos).collect::<Vec<u8>>();
            if line.last() == Some(&b'\n') {
                line.pop();
            }
            if line.last() == Some(&b'\r') {
                line.pop();
            }
            let Some(payload) = line.strip_prefix(b"data:") else {
                continue;
            };
            let data = std::str::from_utf8(payload).unwrap_or("").trim();
            if data.is_empty() || data == "[DONE]" {
                continue;
            }
            let Ok(ev) = serde_json::from_str::<Value>(data) else {
                continue;
            };
            if let Some(usage) = ev.get("usage") {
                if let Some(v) = usage.get("prompt_tokens").and_then(|x| x.as_u64()) {
                    prompt_tokens = v;
                }
                if let Some(v) = usage
                    .get("prompt_tokens_details")
                    .and_then(|d| d.get("cached_tokens"))
                    .and_then(|x| x.as_u64())
                {
                    cached_tokens = v;
                }
                if let Some(v) = usage.get("completion_tokens").and_then(|x| x.as_u64()) {
                    completion_tokens = v;
                }
            }
            if let Some(delta) = ev
                .get("choices")
                .and_then(|c| c.get(0))
                .and_then(|c| c.get("delta"))
            {
                let c = delta.get("content").and_then(|v| v.as_str()).unwrap_or("");
                let r = delta
                    .get("reasoning_content")
                    .or_else(|| delta.get("reasoning"))
                    .and_then(|v| v.as_str())
                    .unwrap_or("");
                if !c.is_empty() || !r.is_empty() {
                    if t_first.is_none() {
                        t_first = Some(Instant::now());
                    }
                    text.push_str(r);
                    text.push_str(c);
                }
            }
        }
    }

    let t_end = Instant::now();
    let tf = t_first.unwrap_or(t_end);
    let ttft_s = tf.duration_since(t0).as_secs_f64();
    let wall_s = t_end.duration_since(t0).as_secs_f64();
    let decode_s = t_end.duration_since(tf).as_secs_f64();
    let decode_tok_s = if completion_tokens > 1 && decode_s > 0.001 {
        Some((completion_tokens - 1) as f64 / decode_s)
    } else {
        None
    };

    Ok(ChatResult {
        ttft_s,
        wall_s,
        decode_tok_s,
        prompt_tokens,
        cached_tokens,
        completion_tokens,
        text,
        t0,
        t_end,
    })
}

fn is_looping(text: &str) -> bool {
    let words: Vec<&str> = text.split_whitespace().collect();
    if words.len() < 60 {
        return false;
    }
    let total = words.len() - 8;
    let mut uniq = HashSet::new();
    for i in 0..total {
        uniq.insert(&words[i..i + 8]);
    }
    1.0 - (uniq.len() as f64 / total as f64) > 0.5
}

fn make_filler_doc(approx_tokens: u64, seed: u64, needles: usize) -> (String, Vec<String>) {
    // Muse-Glimmer tokenizer: ~1.1–1.3 tokens per common English word + spaces.
    // Calibrated so approx_tokens hits close to target; server prompt_tokens is always reported.
    let n_words = (approx_tokens as f64 / 1.15) as usize;
    let mut state = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    let mut next_u64 = || {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        state
    };
    let mut words: Vec<String> = (0..n_words)
        .map(|_| FILLER_WORDS[(next_u64() as usize) % FILLER_WORDS.len()].to_string())
        .collect();
    let alphabet = b"ABCDEFGHJKLMNPQRSTUVWXYZ23456789";
    let mut codes = Vec::new();
    for i in 0..needles {
        let mut code = String::with_capacity(8);
        for _ in 0..8 {
            code.push(alphabet[(next_u64() as usize) % alphabet.len()] as char);
        }
        let pos = (n_words * (i + 1)) / (needles + 1);
        words.insert(pos, format!(". The secret code number {} is {}. ", i + 1, code));
        codes.push(code);
    }
    let head = format!("[doc {seed}-{}] ", now_ns());
    let q = "\n\nList every secret code number and its exact 8-character value that appears in the document above. Answer only with the codes.";
    (format!("{head}{}{q}", words.join(" ")), codes)
}

fn median(mut vals: Vec<f64>) -> f64 {
    vals.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = vals.len();
    if n == 0 {
        0.0
    } else if n % 2 == 1 {
        vals[n / 2]
    } else {
        (vals[n / 2 - 1] + vals[n / 2]) / 2.0
    }
}

async fn cmd_run(args: &[String]) -> Result<()> {
    let endpoint = flag_val(args, "--endpoint").unwrap_or_else(|| "http://127.0.0.1:8096".into());
    let model = flag_val(args, "--model")
        .unwrap_or_else(|| "Muse-Glimmer-1.5-30B-EXL3-3.5bpw".into());
    let reps: usize = flag_val(args, "--reps").and_then(|s| s.parse().ok()).unwrap_or(6);
    let max_tokens: u64 = flag_val(args, "--max-tokens")
        .and_then(|s| s.parse().ok())
        .unwrap_or(512);
    let concurrency: usize = flag_val(args, "--concurrency")
        .and_then(|s| s.parse().ok())
        .unwrap_or(2);
    let long_toks: u64 = flag_val(args, "--long").and_then(|s| s.parse().ok()).unwrap_or(65536);
    let name = flag_val(args, "--name").unwrap_or_else(|| "run".into());
    let ledger = flag_val(args, "--ledger");

    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(300))
        .build()?;

    eprintln!("[bench] warmup...");
    let _ = stream_chat(&client, &endpoint, &model, "Say ok.", 16, 0.0, None).await?;

    eprintln!("[bench] ttft_short...");
    let short = stream_chat(&client, &endpoint, &model, "Reply with the word READY.", 16, 0.0, None).await?;
    let ttft_short_ms = short.ttft_s * 1000.0;

    eprintln!("[bench] c1_decode ({reps} fixed prompts, max_tokens={max_tokens})...");
    let mut c1_vals = Vec::new();
    let mut loops = 0usize;
    for i in 0..reps {
        let p = FIXED_PROMPTS[i % FIXED_PROMPTS.len()];
        let r = stream_chat(&client, &endpoint, &model, p, max_tokens, 0.6, None).await?;
        let d = r.decode_tok_s.unwrap_or(0.0);
        if is_looping(&r.text) {
            loops += 1;
        }
        eprintln!(
            "  c1[{i}]: {d:6.1} tok/s (pt={} ct={} wall={:.2}s ttft={:.3}s)",
            r.prompt_tokens, r.cached_tokens, r.wall_s, r.ttft_s
        );
        if d > 0.0 {
            c1_vals.push(d);
        }
    }
    let c1_med = median(c1_vals.clone());
    let c1_min = c1_vals.iter().copied().fold(f64::INFINITY, f64::min);
    let c1_max = c1_vals.iter().copied().fold(0.0_f64, f64::max);

    eprintln!("[bench] c{concurrency}_aggregate...");
    let mut handles = Vec::new();
    for i in 0..concurrency {
        let c = client.clone();
        let ep = endpoint.clone();
        let m = model.clone();
        let p = FIXED_PROMPTS[i % FIXED_PROMPTS.len()].to_string();
        handles.push(tokio::spawn(async move {
            stream_chat(&c, &ep, &m, &p, max_tokens, 0.6, None).await
        }));
    }
    let mut results = Vec::new();
    for h in handles {
        results.push(h.await??);
    }
    let min_t0 = results.iter().map(|r| r.t0).min().unwrap();
    let max_tend = results.iter().map(|r| r.t_end).max().unwrap();
    let total_ct: u64 = results.iter().map(|r| r.completion_tokens).sum();
    let cn_wall = max_tend.duration_since(min_t0).as_secs_f64();
    let cn_agg = if cn_wall > 0.001 {
        total_ct as f64 / cn_wall
    } else {
        0.0
    };
    eprintln!("  c{concurrency}: {cn_agg:.1} tok/s aggregate ({total_ct} tok in {cn_wall:.2}s)");

    let mut prefills = Vec::new();
    for target_l in [4096u64, 16384u64] {
        eprintln!("[bench] cold prefill ~{target_l}...");
        let (doc, _) = make_filler_doc(target_l, target_l, 0);
        let r = stream_chat(&client, &endpoint, &model, &doc, 16, 0.0, None).await?;
        let pf = if r.ttft_s > 0.001 {
            r.prompt_tokens as f64 / r.ttft_s
        } else {
            0.0
        };
        eprintln!(
            "  prefill ~{target_l}: actual_pt={} cached={} ttft={:.3}s rate={:.0} tok/s",
            r.prompt_tokens, r.cached_tokens, r.ttft_s, pf
        );
        prefills.push(json!({
            "target": target_l,
            "prompt_tokens": r.prompt_tokens,
            "cached_tokens": r.cached_tokens,
            "ttft_s": (r.ttft_s * 1000.0).round() / 1000.0,
            "tok_s": pf.round()
        }));
    }

    let mut needle_summary = Value::Null;
    if long_toks > 0 {
        eprintln!("[bench] long needle retrieval (~{long_toks} tok, 3 needles)...");
        let (doc, codes) = make_filler_doc(long_toks, 1337, 3);
        let r = stream_chat(
            &client,
            &endpoint,
            &model,
            &doc,
            512,
            0.0,
            Some(json!({"reasoning_effort": "low"})),
        )
        .await?;
        let upper = r.text.to_ascii_uppercase();
        let found = codes.iter().filter(|c| upper.contains(c.as_str())).count();
        let pf = if r.ttft_s > 0.001 {
            r.prompt_tokens as f64 / r.ttft_s
        } else {
            0.0
        };
        // Second warm pass at the same ~long context to measure steady long-context decode tok/s
        let r_dec = stream_chat(
            &client,
            &endpoint,
            &model,
            &format!("{doc}\n\nNow write a 200-word summary of the themes in the document above."),
            256,
            0.0,
            Some(json!({"reasoning_effort": "low"})),
        )
        .await?;
        let long_dec = r_dec.decode_tok_s.unwrap_or(0.0);
        eprintln!(
            "  long ~{long_toks}: actual_pt={} cached={} ttft={:.2}s prefill={:.0} tok/s needles={found}/3 long_decode={long_dec:.1} tok/s (cached={})",
            r.prompt_tokens, r.cached_tokens, r.ttft_s, pf, r_dec.cached_tokens
        );
        needle_summary = json!({
            "target": long_toks,
            "prompt_tokens": r.prompt_tokens,
            "cached_tokens": r.cached_tokens,
            "ttft_s": (r.ttft_s * 1000.0).round() / 1000.0,
            "prefill_tok_s": pf.round(),
            "long_decode_tok_s": (long_dec * 10.0).round() / 10.0,
            "long_decode_cached": r_dec.cached_tokens,
            "needles_found": found,
            "needles_total": 3,
        });
    }

    let record = json!({
        "name": name,
        "ts_ns": now_ns().to_string(),
        "endpoint": endpoint,
        "model": model,
        "ttft_short_ms": (ttft_short_ms * 10.0).round() / 10.0,
        "c1_median_tok_s": (c1_med * 10.0).round() / 10.0,
        "c1_min_tok_s": (c1_min * 10.0).round() / 10.0,
        "c1_max_tok_s": (c1_max * 10.0).round() / 10.0,
        "c1_samples": c1_vals.iter().map(|v| (v * 10.0).round() / 10.0).collect::<Vec<_>>(),
        "c1_loops": loops,
        "concurrency": concurrency,
        "cn_aggregate_tok_s": (cn_agg * 10.0).round() / 10.0,
        "cn_wall_s": (cn_wall * 100.0).round() / 100.0,
        "prefills": prefills,
        "long_needle": needle_summary,
    });

    println!("{}", serde_json::to_string_pretty(&record)?);
    if let Some(lpath) = ledger {
        let mut f = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&lpath)
            .with_context(|| format!("open ledger {lpath}"))?;
        writeln!(f, "{}", serde_json::to_string(&record)?)?;
    }

    Ok(())
}

#[tokio::main]
async fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(|s| s.as_str()) {
        Some("ceiling") => cmd_ceiling(&args[1..]),
        Some("run") => cmd_run(&args[1..]).await,
        _ => {
            eprintln!("Usage:");
            eprintln!("  glimmer-bench ceiling --model <dir> [--draft <dir>] [--bw-gbs 600]");
            eprintln!("  glimmer-bench run [--endpoint URL] [--model NAME] [--reps 6] [--max-tokens 512] [--concurrency 2] [--long 65536] [--name LABEL] [--ledger PATH]");
            std::process::exit(1);
        }
    }
}
