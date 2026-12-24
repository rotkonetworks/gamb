//! Best-effort context-window discovery for local OSS inference servers
//! (`llama-server`, `ollama`, `vllm`, `sglang`).

use std::time::Duration;

use serde_json::Value;

const PROBE_TIMEOUT: Duration = Duration::from_secs(2);

/// Strip a trailing `/v1` or `/` to derive the server origin.
fn server_origin(base_url: &str) -> &str {
    let trimmed = base_url.trim_end_matches('/');
    trimmed.strip_suffix("/v1").unwrap_or(trimmed)
}

/// Probe `llama-server` (`/props`), `ollama` (`/api/show`), and OpenAI/vLLM/SGLang
/// (`/v1/models`) for the active model's effective context window.
pub async fn discover_context_window(
    base_url: &str,
    model: &str,
    api_key: &str,
) -> Option<u64> {
    let http = reqwest::Client::builder()
        .timeout(PROBE_TIMEOUT)
        .build()
        .ok()?;
    let origin = server_origin(base_url);

    // 1. llama.cpp `/props`
    let props_url = format!("{origin}/props");
    if let Some(json) = get_json(&http, &props_url, api_key).await {
        if let Some(n) = parse_llamacpp_props(&json) {
            return Some(n);
        }
    }

    // 2. vLLM / SGLang / OpenAI `/v1/models`
    let models_url = format!("{origin}/v1/models");
    if let Some(json) = get_json(&http, &models_url, api_key).await {
        if let Some(n) = parse_vllm_models(&json, model) {
            return Some(n);
        }
    }

    // 3. Ollama `/api/show`
    if !model.trim().is_empty() {
        let show_url = format!("{origin}/api/show");
        let mut req = http.post(show_url).json(&serde_json::json!({ "name": model }));
        if !api_key.trim().is_empty() {
            req = req.bearer_auth(api_key);
        }
        if let Ok(resp) = req.send().await {
            if resp.status().is_success() {
                if let Ok(json) = resp.json::<Value>().await {
                    if let Some(n) = parse_ollama_show(&json) {
                        return Some(n);
                    }
                }
            }
        }
    }

    None
}

async fn get_json(http: &reqwest::Client, url: &str, api_key: &str) -> Option<Value> {
    let mut req = http.get(url);
    if !api_key.trim().is_empty() {
        req = req.bearer_auth(api_key);
    }
    let resp = req.send().await.ok()?;
    if !resp.status().is_success() {
        return None;
    }
    resp.json::<Value>().await.ok()
}

/// Extract `default_generation_settings.n_ctx` from llama.cpp `/props`.
pub(crate) fn parse_llamacpp_props(value: &Value) -> Option<u64> {
    value
        .pointer("/default_generation_settings/n_ctx")
        .or_else(|| value.get("n_ctx"))
        .and_then(Value::as_u64)
        .filter(|&n| n > 0)
}

/// Extract `max_model_len` for `model` (or the sole entry) from `/v1/models`.
pub(crate) fn parse_vllm_models(value: &Value, model: &str) -> Option<u64> {
    let data = value.get("data")?.as_array()?;
    let matched = data
        .iter()
        .find(|entry| entry.get("id").and_then(Value::as_str) == Some(model))
        .or_else(|| if data.len() == 1 { data.first() } else { None })?;
    matched
        .get("max_model_len")
        .or_else(|| matched.get("context_length"))
        .and_then(Value::as_u64)
        .filter(|&n| n > 0)
}

/// Extract context length from Ollama `/api/show` (`model_info` or `parameters`).
pub(crate) fn parse_ollama_show(value: &Value) -> Option<u64> {
    if let Some(info) = value.get("model_info").and_then(Value::as_object) {
        for (k, v) in info {
            if k.ends_with(".context_length") {
                if let Some(n) = v.as_u64().filter(|&n| n > 0) {
                    return Some(n);
                }
            }
        }
    }
    if let Some(params) = value.get("parameters").and_then(Value::as_str) {
        for line in params.lines() {
            let mut parts = line.split_whitespace();
            if parts.next() == Some("num_ctx") {
                if let Some(n) = parts.next().and_then(|s| s.parse::<u64>().ok()).filter(|&n| n > 0)
                {
                    return Some(n);
                }
            }
        }
    }
    None
}


/// Return `true` when `base_url` targets a loopback host (`localhost`, `127.0.0.1`, `[::1]`).
pub fn is_loopback_url(base_url: &str) -> bool {
    let without_scheme = base_url
        .split_once("://")
        .map_or(base_url, |(_, rest)| rest);
    let authority = without_scheme
        .split(['/', '?', '#'])
        .next()
        .unwrap_or_default()
        .rsplit('@')
        .next()
        .unwrap_or_default();
    let host = if let Some(rest) = authority.strip_prefix('[') {
        rest.split(']').next().unwrap_or_default()
    } else {
        authority.split(':').next().unwrap_or_default()
    };
    matches!(
        host.to_ascii_lowercase().as_str(),
        "localhost" | "127.0.0.1" | "::1"
    )
}

/// Resolve the effective context window: explicit `configured` value wins;
/// otherwise probe local loopback inference endpoints only.
pub async fn resolve_context_window(
    base_url: &str,
    model: &str,
    api_key: &str,
    configured: Option<u64>,
) -> Option<u64> {
    if let Some(n) = configured.filter(|&n| n > 0) {
        return Some(n);
    }
    if !is_loopback_url(base_url) {
        return None;
    }
    discover_context_window(base_url, model, api_key).await
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_llamacpp_props() {
        let j = serde_json::json!({ "default_generation_settings": { "n_ctx": 16384 } });
        assert_eq!(parse_llamacpp_props(&j), Some(16384));
    }

    #[test]
    fn parses_vllm_models_matching_id() {
        let j = serde_json::json!({
            "data": [
                { "id": "other", "max_model_len": 8192 },
                { "id": "qwen3-coder", "max_model_len": 32768 }
            ]
        });
        assert_eq!(parse_vllm_models(&j, "qwen3-coder"), Some(32768));
    }

    #[test]
    fn parses_ollama_show_info_and_params() {
        let j1 = serde_json::json!({ "model_info": { "qwen3.context_length": 40960 } });
        assert_eq!(parse_ollama_show(&j1), Some(40960));
        let j2 = serde_json::json!({ "parameters": "temperature 0.2\nnum_ctx 12288\n" });
        assert_eq!(parse_ollama_show(&j2), Some(12288));
    }

    #[test]
    fn detects_loopback_urls_with_exact_host_boundary() {
        assert!(is_loopback_url("http://127.0.0.1:8080/v1"));
        assert!(is_loopback_url("http://localhost:11434/v1"));
        assert!(is_loopback_url("http://[::1]:8000/v1"));
        assert!(!is_loopback_url("http://localhost.evil.com/v1"));
        assert!(!is_loopback_url("https://api.openai.com/v1"));
    }
}
