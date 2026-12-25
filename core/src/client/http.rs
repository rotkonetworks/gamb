use std::borrow::Borrow;
use std::collections::BTreeMap;
use std::future::Future;
use std::time::Duration;

use futures::{StreamExt, TryStreamExt};
use reqwest::header::{HeaderValue, USER_AGENT};
use serde_json::Value;
use tokio_util::codec::{FramedRead, LinesCodec};
use tokio_util::io::StreamReader;
use tokio_util::sync::CancellationToken;

use super::error::LlmError;
use super::message::{Message, Reply};
use super::protocol::ToolSpec;
use super::sse_handler::StreamAccumulator;
use super::{LlmStreamHandler, LlmStreamOutput};
use crate::constants::llm_api::DEFAULT_CLIENT_NAME;
use crate::constants::llm_api::HTTP2_CONNECT_TIMEOUT as CONNECT_TIMEOUT;
use crate::constants::llm_api::HTTP2_KEEPALIVE_INTERVAL;
use crate::constants::llm_api::HTTP2_KEEPALIVE_TIMEOUT;
use crate::constants::llm_api::HTTP2_RESPONSE_HEADERS_TIMEOUT as RESPONSE_HEADERS_TIMEOUT;
use crate::constants::llm_api::STREAM_IDLE_TIMEOUT;
use crate::retry::TimeoutOrCancelled;

/// Wire protocol spoken by [`Client`].
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum WireApi {
    #[default]
    Responses,
    ChatCompletions,
    AnthropicMessages,
}

/// Optional sampling, KV-cache, and template knobs for local OSS servers
/// (`llama-server`, `ollama`, `vllm`, `sglang`).
#[derive(Clone, Debug, Default)]
pub struct RequestOptions {
    pub temperature: Option<f64>,
    pub top_p: Option<f64>,
    pub min_p: Option<f64>,
    pub repeat_penalty: Option<f64>,
    pub max_tokens: Option<u64>,
    pub cache_prompt: Option<bool>,
    pub slot_id: Option<i64>,
    pub chat_template_kwargs: Option<Value>,
}

/// Talks to an OpenAI-compatible `/responses` or `/chat/completions` endpoint.
#[derive(Clone, Debug)]
pub struct Client {
    http: reqwest::Client,
    base_url: String,
    api_key: String,
    model: String,
    /// `reasoning.effort` for every request; `None` omits the field and leaves
    /// the effort to the provider's default.
    reasoning_effort: Option<String>,
    /// Whether the provider's `web_search` tool rides every request.
    enable_web_search: bool,
    metadata: BTreeMap<String, String>,
    /// Stable conversation identity for provider prompt-cache routing.
    session_id: Option<String>,
    /// Value of the `User-Agent` header on every request.
    client_name: HeaderValue,
    wire_api: WireApi,
    options: RequestOptions,
}

impl Client {
    /// Build from explicit settings (e.g. supplied by a desktop app's UI).
    pub fn new<B: Into<String>, A: Into<String>, M: Into<String>>(
        base_url: B,
        api_key: A,
        model: M,
    ) -> Self {
        Self {
            http: reqwest::Client::builder()
                .connect_timeout(CONNECT_TIMEOUT)
                .tcp_keepalive(HTTP2_KEEPALIVE_INTERVAL)
                .http2_keep_alive_interval(HTTP2_KEEPALIVE_INTERVAL)
                .http2_keep_alive_timeout(HTTP2_KEEPALIVE_TIMEOUT)
                .http2_keep_alive_while_idle(true)
                .build()
                .expect("default reqwest client must build"),
            base_url: base_url.into().trim_end_matches('/').to_owned(),
            api_key: api_key.into(),
            model: model.into(),
            reasoning_effort: None,
            enable_web_search: true,
            metadata: BTreeMap::new(),
            session_id: None,
            client_name: HeaderValue::from_static(DEFAULT_CLIENT_NAME),
            wire_api: WireApi::Responses,
            options: RequestOptions::default(),
        }
    }

    /// Select `/responses` (default) or `/chat/completions` wire protocol.
    #[must_use]
    pub const fn with_wire_api(mut self, wire_api: WireApi) -> Self {
        self.wire_api = wire_api;
        self
    }

    /// Attach local sampling, KV-cache (`cache_prompt` / `slot_id`), or
    /// `chat_template_kwargs` overrides.
    #[must_use]
    pub fn with_request_options(mut self, options: RequestOptions) -> Self {
        self.options = options;
        self
    }

    /// Name this frontend in `User-Agent`, e.g. `sakana-code-cli/1.2.3`.
    /// A blank or non-header-safe name keeps the current one.
    #[must_use]
    pub fn with_client_name(mut self, name: &str) -> Self {
        match HeaderValue::from_str(name.trim()) {
            Ok(value) if !value.is_empty() => self.client_name = value,
            _ => {}
        }
        self
    }

    /// Attach (or drop) the provider's `web_search` tool on every request.
    /// Defaults to on.
    #[must_use]
    pub const fn with_web_search(mut self, enabled: bool) -> Self {
        self.enable_web_search = enabled;
        self
    }

    /// Whether the `web_search` tool rides each request.
    pub const fn web_search(&self) -> bool {
        self.enable_web_search
    }

    /// The reasoning effort in force, if any (set via
    /// [`LlmClient::with_reasoning_effort`]).
    pub fn reasoning_effort(&self) -> Option<&str> {
        self.reasoning_effort.as_deref()
    }

    /// Carried in the request body as `reasoning: {effort}`; a blank value
    /// omits the field so the provider's own default applies.
    pub fn with_reasoning_effort(mut self, effort: &str) -> Self {
        self.reasoning_effort = (!effort.trim().is_empty()).then(|| effort.trim().to_owned());
        self
    }

    pub fn model_id(&self) -> Option<&str> {
        Some(&self.model)
    }

    pub fn with_model(mut self, model: &str) -> Self {
        model.clone_into(&mut self.model);
        self
    }

    /// Use the same cache-routing key for every request in a conversation.
    #[must_use]
    pub fn with_session_id(mut self, session_id: &str) -> Self {
        self.session_id = (!session_id.is_empty()).then(|| session_id.to_owned());
        self
    }

    /// Set request metadata from owned or borrowed key-value pairs.
    pub fn with_metadata<I, P, K, V>(mut self, metadata: I) -> Self
    where
        I: IntoIterator<Item = P>,
        P: Borrow<(K, V)>,
        K: AsRef<str>,
        V: AsRef<str>,
    {
        self.metadata = metadata
            .into_iter()
            .map(|pair| {
                let (k, v) = pair.borrow();
                (k.as_ref().to_owned(), v.as_ref().to_owned())
            })
            .collect();
        self
    }

    /// Build request payload JSON for the configured wire API.
    fn build_request_payload(&self, messages: &[Message], tools: &[ToolSpec]) -> Value {
        if self.wire_api == WireApi::ChatCompletions {
            return self.build_chat_completions_payload(messages, tools);
        }
        if self.wire_api == WireApi::AnthropicMessages {
            return self.build_anthropic_messages_payload(messages, tools);
        }
        let input: Vec<Value> = messages
            .iter()
            .flat_map(Message::to_response_items)
            .collect();
        let mut body = serde_json::json!({
            "model": self.model,
            "input": input,
            "stream": true,
        });

        if let Some(effort) = &self.reasoning_effort {
            body["reasoning"] = serde_json::json!({ "effort": effort });
        }

        let mut tools: Vec<Value> = tools.iter().map(ToolSpec::to_json_value).collect();
        if self.enable_web_search {
            tools.push(serde_json::json!({"type": "web_search"}));
        }

        // Omit `tools` when empty: some OpenAI-compatible endpoints reject
        // `"tools": []`. Compaction streams with no tools.
        if !tools.is_empty() {
            body["tools"] = serde_json::json!(tools);
        }

        if !self.metadata.is_empty() {
            body["metadata"] = serde_json::json!(self.metadata);
        }
        body
    }

    fn build_chat_completions_payload(&self, messages: &[Message], tools: &[ToolSpec]) -> Value {
        let msgs: Vec<Value> = messages
            .iter()
            .filter_map(Message::to_chat_completion_message)
            .collect();
        let mut body = serde_json::json!({
            "model": self.model,
            "messages": msgs,
            "stream": true,
            "stream_options": { "include_usage": true },
        });
        if let Some(effort) = &self.reasoning_effort {
            body["reasoning_effort"] = serde_json::json!(effort);
        }
        let chat_tools: Vec<Value> = tools
            .iter()
            .map(|t| {
                let raw = t.to_json_value();
                if raw.get("type").and_then(Value::as_str) == Some("function")
                    && raw.get("function").is_some()
                {
                    raw
                } else {
                    serde_json::json!({
                        "type": "function",
                        "function": {
                            "name": raw.get("name"),
                            "description": raw.get("description"),
                            "parameters": raw.get("parameters"),
                        }
                    })
                }
            })
            .collect();
        if !chat_tools.is_empty() {
            body["tools"] = Value::Array(chat_tools);
        }
        if let Some(v) = self.options.temperature {
            body["temperature"] = serde_json::json!(v);
        }
        if let Some(v) = self.options.top_p {
            body["top_p"] = serde_json::json!(v);
        }
        if let Some(v) = self.options.min_p {
            body["min_p"] = serde_json::json!(v);
        }
        if let Some(v) = self.options.repeat_penalty {
            body["repeat_penalty"] = serde_json::json!(v);
        }
        if let Some(v) = self.options.max_tokens {
            body["max_tokens"] = serde_json::json!(v);
        }
        if let Some(v) = self.options.cache_prompt {
            body["cache_prompt"] = serde_json::json!(v);
        }
        if let Some(v) = self.options.slot_id {
            body["slot_id"] = serde_json::json!(v);
        }
        if let Some(v) = &self.options.chat_template_kwargs {
            body["chat_template_kwargs"] = v.clone();
        }
        body
    }

    /// Build an Anthropic `/v1/messages` streaming request payload.
    fn build_anthropic_messages_payload(
        &self,
        messages: &[Message],
        tools: &[ToolSpec],
    ) -> Value {
        let mut system_blocks: Vec<Value> = Vec::new();
        let mut out_msgs: Vec<Value> = Vec::new();

        for msg in messages {
            match msg.role.as_str() {
                "system" => {
                    if let Some(text) = msg.content.as_deref() {
                        if !text.trim().is_empty() {
                            system_blocks.push(serde_json::json!({
                                "type": "text",
                                "text": text,
                                "cache_control": { "type": "ephemeral" },
                            }));
                        }
                    }
                }
                "tool" => {
                    let block = serde_json::json!({
                        "type": "tool_result",
                        "tool_use_id": msg.tool_call_id.as_deref().unwrap_or_default(),
                        "content": msg.content.as_deref().unwrap_or_default(),
                    });
                    // Coalesce consecutive tool results into one user message.
                    if let Some(last) = out_msgs.last_mut() {
                        if last.get("role").and_then(Value::as_str) == Some("user") {
                            if let Some(arr) = last.get_mut("content").and_then(Value::as_array_mut)
                            {
                                if arr
                                    .iter()
                                    .all(|b| b.get("type").and_then(Value::as_str) == Some("tool_result"))
                                {
                                    arr.push(block);
                                    continue;
                                }
                            }
                        }
                    }
                    out_msgs.push(serde_json::json!({
                        "role": "user",
                        "content": [block],
                    }));
                }
                "assistant" => {
                    let mut blocks: Vec<Value> = Vec::new();
                    if let Some(text) = msg.content.as_deref() {
                        if !text.is_empty() {
                            blocks.push(serde_json::json!({
                                "type": "text",
                                "text": text,
                            }));
                        }
                    }
                    if let Some(calls) = &msg.tool_calls {
                        for call in calls {
                            let repaired =
                                super::message::repair_tool_call_arguments(&call.function.arguments)
                                    .unwrap_or_else(|| "{}".to_owned());
                            let input: Value = serde_json::from_str(&repaired)
                                .unwrap_or_else(|_| serde_json::json!({}));
                            blocks.push(serde_json::json!({
                                "type": "tool_use",
                                "id": call.id,
                                "name": call.function.name,
                                "input": input,
                            }));
                        }
                    }
                    if !blocks.is_empty() {
                        out_msgs.push(serde_json::json!({
                            "role": "assistant",
                            "content": blocks,
                        }));
                    }
                }
                _ => {
                    let mut blocks: Vec<Value> = Vec::new();
                    if let Some(text) = msg.content.as_deref() {
                        if !text.trim().is_empty() {
                            blocks.push(serde_json::json!({
                                "type": "text",
                                "text": text,
                            }));
                        }
                    }
                    let data_urls = msg
                        .attachments
                        .iter()
                        .map(|a| a.data_url.as_str())
                        .chain(
                            msg.tool_output_attachments
                                .iter()
                                .map(|a| a.data_url.as_str()),
                        );
                    for data_url in data_urls {
                        if let Some((media_type, data)) = data_url
                            .strip_prefix("data:")
                            .and_then(|s| s.split_once(";base64,"))
                        {
                            blocks.push(serde_json::json!({
                                "type": "image",
                                "source": {
                                    "type": "base64",
                                    "media_type": media_type,
                                    "data": data,
                                }
                            }));
                        }
                    }
                    if !blocks.is_empty() {
                        out_msgs.push(serde_json::json!({
                            "role": "user",
                            "content": blocks,
                        }));
                    }
                }
            }
        }

        let budget_tokens = self
            .reasoning_effort
            .as_deref()
            .and_then(|effort| match effort.to_ascii_lowercase().as_str() {
                "low" => Some(1024u64),
                "medium" => Some(4096u64),
                "high" => Some(10240u64),
                "xhigh" | "max" => Some(24576u64),
                _ => None,
            });
        let base_max = self.options.max_tokens.unwrap_or(8192);
        let max_tokens = match budget_tokens {
            Some(b) if base_max <= b => b + 4096,
            _ => base_max,
        };

        let mut body = serde_json::json!({
            "model": self.model,
            "messages": out_msgs,
            "max_tokens": max_tokens,
            "stream": true,
        });
        if !system_blocks.is_empty() {
            body["system"] = Value::Array(system_blocks);
        }
        if let Some(budget) = budget_tokens {
            body["thinking"] = serde_json::json!({
                "type": "enabled",
                "budget_tokens": budget,
            });
        }
        let mut ant_tools: Vec<Value> = tools
            .iter()
            .map(|t| {
                let raw = t.to_json_value();
                let (name, desc, schema) = if let Some(func) = raw.get("function") {
                    (
                        func.get("name").cloned().unwrap_or(Value::Null),
                        func.get("description").cloned().unwrap_or(Value::Null),
                        func.get("parameters")
                            .cloned()
                            .unwrap_or_else(|| serde_json::json!({"type": "object"})),
                    )
                } else {
                    (
                        raw.get("name").cloned().unwrap_or(Value::Null),
                        raw.get("description").cloned().unwrap_or(Value::Null),
                        raw.get("parameters")
                            .cloned()
                            .unwrap_or_else(|| serde_json::json!({"type": "object"})),
                    )
                };
                serde_json::json!({
                    "name": name,
                    "description": desc,
                    "input_schema": schema,
                })
            })
            .collect();
        if let Some(last) = ant_tools.last_mut() {
            last["cache_control"] = serde_json::json!({ "type": "ephemeral" });
        }
        if !ant_tools.is_empty() {
            body["tools"] = Value::Array(ant_tools);
        }
        if let Some(v) = self.options.temperature {
            if budget_tokens.is_none() {
                body["temperature"] = serde_json::json!(v);
            }
        }
        if let Some(v) = self.options.top_p {
            if budget_tokens.is_none() {
                body["top_p"] = serde_json::json!(v);
            }
        }
        body
    }

    /// Build and issue a Stream-API request.
    pub fn stream<'a, H>(
        &'a self,
        messages: &[Message],
        tools: &[ToolSpec],
        handler: H,
        cancel: &CancellationToken,
    ) -> LlmStreamOutput<'a, Result<Reply, LlmError>>
    where
        H: LlmStreamHandler + 'a,
    {
        let cancel = cancel.clone();
        let tools = tools.to_vec();
        let messages = messages.to_vec();
        Box::pin(async move {
            let body = self.build_request_payload(&messages, &tools);
            let endpoint = match self.wire_api {
                WireApi::Responses => format!("{}/responses", self.base_url),
                WireApi::ChatCompletions => format!("{}/chat/completions", self.base_url),
                WireApi::AnthropicMessages => format!("{}/messages", self.base_url),
            };
            let mut request = self
                .http
                .post(endpoint)
                .header(USER_AGENT, &self.client_name)
                .json(&body);
            if self.wire_api == WireApi::AnthropicMessages {
                if !self.api_key.trim().is_empty() {
                    request = request.header("x-api-key", &self.api_key);
                }
                request = request
                    .header("anthropic-version", "2023-06-01")
                    .header("anthropic-beta", "prompt-caching-2024-07-31");
            } else if !self.api_key.trim().is_empty() {
                request = request.bearer_auth(&self.api_key);
            }
            if let Some(session_id) = &self.session_id {
                request = request.header("x-session-affinity", session_id);
                request = request.header("x-session-id", session_id);
            }
            let resp = match check_timeout_and_cancel(
                || request.send(),
                &cancel,
                RESPONSE_HEADERS_TIMEOUT,
            )
            .await
            {
                Err(TimeoutOrCancelled::Cancelled) => {
                    return Ok(Reply::cancelled_empty());
                }
                Err(TimeoutOrCancelled::Timeout) => {
                    return Err(LlmError::Timeout {
                        waited_event_id: "headers".to_owned(),
                        waited_time_millis: RESPONSE_HEADERS_TIMEOUT.as_millis(),
                    });
                }
                Ok(Err(e)) => {
                    return Err(LlmError::Transport(e.to_string()));
                }
                Ok(Ok(resp)) => resp,
            };

            let status = resp.status();
            if !status.is_success() {
                let retry_after = parse_retry_after(resp.headers());
                let body = resp.text().await.unwrap_or_default();
                return Err(LlmError::from_http_status(
                    status.as_u16(),
                    body,
                    retry_after,
                ));
            }

            let mut lines = FramedRead::new(
                StreamReader::new(resp.bytes_stream().map_err(std::io::Error::other)),
                LinesCodec::new(),
            );
            // Buffer raw bytes; a multi-byte char can split across chunks, so only
            // decode complete lines (which always end on a byte boundary at `\n`).
            let mut acc = StreamAccumulator::new(handler);

            loop {
                let line =
                    match check_timeout_and_cancel(|| lines.next(), &cancel, STREAM_IDLE_TIMEOUT)
                        .await
                    {
                        Err(TimeoutOrCancelled::Cancelled) => {
                            break;
                        }
                        Err(TimeoutOrCancelled::Timeout) => {
                            return Err(LlmError::Timeout {
                                waited_event_id: "next_token".to_owned(),
                                waited_time_millis: STREAM_IDLE_TIMEOUT.as_millis(),
                            });
                        }
                        Ok(None) => {
                            break;
                        }
                        Ok(Some(line_or_error)) => {
                            line_or_error.map_err(|e| LlmError::Stream(e.to_string()))?
                        }
                    };
                if acc.ingest(&line) {
                    break;
                }
            }

            if let Some(error) = acc.take_error() {
                return Err(error);
            }
            // A connection closed cleanly before the terminal event is a
            // truncated response, not a success — unless we cut it ourselves.
            if !acc.is_complete() && !cancel.is_cancelled() {
                return Err(LlmError::Stream(
                    "stream ended before the response completed".to_owned(),
                ));
            }
            Ok(acc.into_reply())
        })
    }
}

async fn check_timeout_and_cancel<F, FFut, T>(
    f: F,
    cancel: &CancellationToken,
    timeout: Duration,
) -> Result<T, TimeoutOrCancelled>
where
    FFut: Future<Output = T>,
    F: FnOnce() -> FFut,
{
    let output = tokio::select! {
        _ = cancel.cancelled() => Err(TimeoutOrCancelled::Cancelled),
        output_or_timeout = tokio::time::timeout(timeout, f()) => {
            output_or_timeout.map_err(|_| TimeoutOrCancelled::Timeout)
        }
    };
    output
}

/// Delay from a `Retry-After` header; only the seconds form is parsed (the
/// HTTP-date form is ignored).
fn parse_retry_after(headers: &reqwest::header::HeaderMap) -> Option<Duration> {
    headers
        .get(reqwest::header::RETRY_AFTER)?
        .to_str()
        .ok()?
        .trim()
        .parse::<u64>()
        .ok()
        .map(Duration::from_secs)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::client::NullHandler;
    use crate::retry::MaybeRetryable;

    /// A 96x96 solid #DC1414 (unambiguously red) PNG, base64. Used by the live
    /// vision check below.
    const RED_PNG_B64: &str = "iVBORw0KGgoAAAANSUhEUgAAAGAAAABgCAIAAABt+uBvAAAAjklEQVR42u3QMQ0AAAgDsImYf2WIwQEnV5MqaKblEAWCBAkSJEiQIEEIEiRIkCBBggQhSJAgQYIECRKEIEGCBAkSJEiQIAQJEiRIkCBBghAkSJAgQYIECUKQIEGCBAkSJEgQggQJEiRIkCBBCBIkSJAgQYIEIUiQIEGCBAkSJAhBggQJEiRIkCAECRL0ZwGrRZIdZg5OJQAAAABJRU5ErkJggg==";

    /// Live check that the `input_image` path reaches the model — the wire shape
    /// the `computer` tool's screenshots ride on. Hits the real Sakana AI endpoint,
    /// so it is `#[ignore]` and never runs in CI. Run against fugu with:
    ///
    /// ```sh
    /// cargo test -p sakanacode-core input_image_reaches_the_model -- --ignored --nocapture
    /// ```
    ///
    /// Sends a synthetic red PNG and asserts the reply says "red": a pass proves
    /// fugu received and decoded the image.
    #[tokio::test]
    #[ignore = "hits the live Sakana AI API; run with --ignored"]
    async fn input_image_reaches_the_model() {
        let client = crate::client::LlmClient::from_env().expect(
            "need an API key: run `gamb login` or set GAMB_API_KEY (model defaults to fugu)",
        );

        let mut user =
            Message::user("What single color fills this image? Answer with just the color word.");
        user.attachments = vec![crate::protocol::Attachment {
            name: "red.png".to_owned(),
            mime: "image/png".to_owned(),
            size: 0,
            sha256: String::new(),
            path: None,
            data_url: format!("data:image/png;base64,{RED_PNG_B64}"),
        }];
        let messages = vec![
            Message::system("You are a terse assistant. Look at the attached image."),
            user,
        ];

        let reply = client
            .stream(
                &messages,
                &[],
                NullHandler,
                &tokio_util::sync::CancellationToken::new(),
            )
            .await
            .expect("stream call failed");
        let answer = reply.message().content.clone().unwrap_or_default();

        eprintln!("fugu answered: {answer:?}");
        assert!(
            answer.to_lowercase().contains("red"),
            "expected the model to see red; got: {answer:?}"
        );
    }
    use wiremock::matchers::{method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    async fn mount(server: &MockServer, response: ResponseTemplate) {
        Mock::given(method("POST"))
            .and(path("/responses"))
            .respond_with(response)
            .mount(server)
            .await;
    }

    async fn stream_once(server: &MockServer) -> Result<Reply, LlmError> {
        Client::new(server.uri(), "key", "model")
            .stream(
                &[Message::user("hi")],
                &[],
                NullHandler,
                &CancellationToken::new(),
            )
            .await
    }

    #[test]
    fn nullable_parameter_types_reach_request_without_a_strict_setting() {
        let schema = serde_json::json!({
            "type": "function", "name": "lookup", "description": "Look up records",
            "parameters": {
                "type": "object", "required": ["query"],
                "properties": {
                    "query": {"type": "string", "description": "Search text"},
                    "cursor": {"type": ["string", "null"], "description": "Continuation or null"},
                    "limit": {"type": ["integer", "null"], "description": "Limit or default"}
                }
            }
        });
        let tool: ToolSpec = serde_json::from_value(schema.clone()).unwrap();
        let body = Client::new("http://unused", "key", "model")
            .build_request_payload(&[Message::user("hi")], &[tool]);
        assert_eq!(body["tools"][0], schema);
        assert!(body["tools"][0].get("strict").is_none());
    }

    /// Every request names its client; blank or unsafe names are ignored.
    #[tokio::test]
    async fn user_agent_names_the_frontend() {
        for (name, expected) in [
            (None, DEFAULT_CLIENT_NAME),
            (Some("sakana-code-cli/1.2.3"), "sakana-code-cli/1.2.3"),
            (Some("  "), DEFAULT_CLIENT_NAME),
            (Some("bad\nname"), DEFAULT_CLIENT_NAME),
        ] {
            let server = MockServer::start().await;
            mount(&server, ResponseTemplate::new(500)).await;
            let mut client = Client::new(server.uri(), "key", "model");
            if let Some(name) = name {
                client = client.with_client_name(name);
            }
            let _ = client
                .stream(
                    &[Message::user("hi")],
                    &[],
                    NullHandler,
                    &CancellationToken::new(),
                )
                .await;
            let requests = server.received_requests().await.unwrap();
            assert_eq!(requests[0].headers[USER_AGENT], expected);
        }
    }

    /// The request body carries `reasoning.effort` only when one is set; a
    /// blank effort keeps the field absent so the provider default applies.
    #[tokio::test]
    async fn reasoning_effort_rides_the_body_only_when_set() {
        use wiremock::matchers::body_partial_json;

        // The mock matches on the `reasoning` shape, so a missing field fails
        // the request rather than streaming cleanly.
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/responses"))
            .and(body_partial_json(
                serde_json::json!({"reasoning": {"effort": "xhigh"}}),
            ))
            .respond_with(ResponseTemplate::new(200).set_body_raw(
                "data: {\"type\":\"response.completed\"}\n\n",
                "text/event-stream",
            ))
            .mount(&server)
            .await;

        Client::new(server.uri(), "key", "model")
            .with_reasoning_effort("xhigh")
            .stream(
                &[Message::user("hi")],
                &[],
                NullHandler,
                &CancellationToken::new(),
            )
            .await
            .expect("body carried the reasoning effort");

        // Blank effort: this mock only matches bodies with no `reasoning`.
        struct NoReasoningField;
        impl wiremock::Match for NoReasoningField {
            fn matches(&self, request: &wiremock::Request) -> bool {
                serde_json::from_slice::<Value>(&request.body)
                    .is_ok_and(|body| body.get("reasoning").is_none())
            }
        }
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/responses"))
            .and(NoReasoningField)
            .respond_with(ResponseTemplate::new(200).set_body_raw(
                "data: {\"type\":\"response.completed\"}\n\n",
                "text/event-stream",
            ))
            .mount(&server)
            .await;
        Client::new(server.uri(), "key", "model")
            .with_reasoning_effort("  ")
            .stream(
                &[Message::user("hi")],
                &[],
                NullHandler,
                &CancellationToken::new(),
            )
            .await
            .expect("blank effort omits the reasoning field");
    }

    #[tokio::test]
    async fn chat_completions_forwards_reasoning_effort_only_when_set() {
        use wiremock::matchers::body_partial_json;

        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .and(body_partial_json(serde_json::json!({"reasoning_effort": "low"})))
            .respond_with(ResponseTemplate::new(200).set_body_raw(
                "data: [DONE]\n\n",
                "text/event-stream",
            ))
            .mount(&server)
            .await;

        Client::new(server.uri(), "key", "model")
            .with_wire_api(WireApi::ChatCompletions)
            .with_reasoning_effort("low")
            .stream(
                &[Message::user("hi")],
                &[],
                NullHandler,
                &CancellationToken::new(),
            )
            .await
            .expect("chat completions carried reasoning_effort");

        struct NoReasoningEffortField;
        impl wiremock::Match for NoReasoningEffortField {
            fn matches(&self, request: &wiremock::Request) -> bool {
                serde_json::from_slice::<Value>(&request.body)
                    .is_ok_and(|body| body.get("reasoning_effort").is_none())
            }
        }
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .and(NoReasoningEffortField)
            .respond_with(ResponseTemplate::new(200).set_body_raw(
                "data: [DONE]\n\n",
                "text/event-stream",
            ))
            .mount(&server)
            .await;

        Client::new(server.uri(), "key", "model")
            .with_wire_api(WireApi::ChatCompletions)
            .with_reasoning_effort("  ")
            .stream(
                &[Message::user("hi")],
                &[],
                NullHandler,
                &CancellationToken::new(),
            )
            .await
            .expect("blank effort omits reasoning_effort on chat completions");
    }

    /// The `web_search` tool is on the wire by default and gone when the
    /// client is built with it off.
    #[tokio::test]
    async fn web_search_tool_rides_the_body_unless_disabled() {
        struct WebSearchTool(bool);
        impl wiremock::Match for WebSearchTool {
            fn matches(&self, request: &wiremock::Request) -> bool {
                let Ok(body) = serde_json::from_slice::<Value>(&request.body) else {
                    return false;
                };
                let present = body["tools"]
                    .as_array()
                    .is_some_and(|tools| tools.iter().any(|t| t["type"] == "web_search"));
                present == self.0
            }
        }
        for enabled in [true, false] {
            let server = MockServer::start().await;
            Mock::given(method("POST"))
                .and(path("/responses"))
                .and(WebSearchTool(enabled))
                .respond_with(ResponseTemplate::new(200).set_body_raw(
                    "data: {\"type\":\"response.completed\"}\n\n",
                    "text/event-stream",
                ))
                .mount(&server)
                .await;
            Client::new(server.uri(), "key", "model")
                .with_web_search(enabled)
                .stream(
                    &[Message::user("hi")],
                    &[],
                    NullHandler,
                    &CancellationToken::new(),
                )
                .await
                .unwrap_or_else(|e| panic!("web_search={enabled}: {e}"));
        }
    }

    #[tokio::test]
    async fn server_error_maps_to_a_retryable_http_error() {
        let server = MockServer::start().await;
        mount(&server, ResponseTemplate::new(500).set_body_string("boom")).await;

        let err = stream_once(&server).await.unwrap_err();
        assert!(matches!(
            &err,
            LlmError::Http { status: 500, body, .. } if body == "boom"
        ));
        assert!(err.is_retryable());
    }

    #[tokio::test]
    async fn rate_limit_carries_the_retry_after_header() {
        let server = MockServer::start().await;
        mount(
            &server,
            ResponseTemplate::new(429)
                .insert_header("retry-after", "3")
                .set_body_string("slow down"),
        )
        .await;

        let err = stream_once(&server).await.unwrap_err();
        assert!(err.is_retryable());
        assert_eq!(err.retry_after(), Some(Duration::from_secs(3)));
    }

    #[tokio::test]
    async fn bad_request_is_fatal() {
        let server = MockServer::start().await;
        mount(&server, ResponseTemplate::new(400).set_body_string("nope")).await;

        let err = stream_once(&server).await.unwrap_err();
        assert!(matches!(err, LlmError::Http { status: 400, .. }));
        assert!(!err.is_retryable());
    }

    #[tokio::test]
    async fn overflow_body_maps_to_context_window_exceeded() {
        let server = MockServer::start().await;
        mount(
            &server,
            ResponseTemplate::new(400).set_body_string(
                r#"{"error":{"code":"context_length_exceeded","message":"too long"}}"#,
            ),
        )
        .await;

        let err = stream_once(&server).await.unwrap_err();
        assert!(matches!(err, LlmError::ContextWindowExceeded(_)));
    }

    /// No `Retry-After` comes with it, and no retry could wait out the limit.
    #[tokio::test]
    async fn usage_limit_body_maps_to_a_fatal_usage_limit_error() {
        let server = MockServer::start().await;
        mount(
            &server,
            ResponseTemplate::new(429).set_body_string(
                r#"{"error":{"message":"Subscription weekly limit is exhausted. Switch to pay as you go at https://console.sakana.ai/billing?tab=payAsYouGo. Try again after 2026-11-30T00:00:00+00:00","type":"usage_limit_reached","param":null,"code":null,"resets_at":1795996800}}"#,
            ),
        )
        .await;

        let err = stream_once(&server).await.unwrap_err();
        assert!(matches!(
            &err,
            LlmError::UsageLimitReached { message, resets_at: Some(at) }
                if message.starts_with("Subscription weekly limit is exhausted.")
                    && at.as_second() == 1_795_996_800
        ));
        assert!(!err.is_retryable());
    }

    /// A stream that ends without `response.completed`/`[DONE]` was cut off:
    /// it must surface as a retryable error, never as a truncated success.
    #[tokio::test]
    async fn truncated_stream_is_an_error_not_a_success() {
        let server = MockServer::start().await;
        mount(
            &server,
            ResponseTemplate::new(200).set_body_raw(
                "data: {\"type\":\"response.output_text.delta\",\"delta\":\"par\"}\n\n",
                "text/event-stream",
            ),
        )
        .await;

        let err = stream_once(&server).await.unwrap_err();
        assert!(matches!(err, LlmError::Stream(_)));
        assert!(err.is_retryable());
    }

    #[tokio::test]
    async fn in_band_error_event_is_classified_by_code() {
        let server = MockServer::start().await;
        mount(
            &server,
            ResponseTemplate::new(200).set_body_raw(
                "data: {\"type\":\"error\",\"code\":\"insufficient_quota\",\"message\":\"quota exhausted\"}\n\n",
                "text/event-stream",
            ),
        )
        .await;

        let err = stream_once(&server).await.unwrap_err();
        assert!(matches!(
            &err,
            LlmError::Api { code: Some(code), .. } if code == "insufficient_quota"
        ));
        assert!(!err.is_retryable());
    }

    #[test]
    fn anthropic_messages_payload_maps_system_tools_and_thinking() {
        let client = Client::new("https://api.anthropic.com/v1", "sk-ant-test", "claude-sonnet-4")
            .with_wire_api(WireApi::AnthropicMessages)
            .with_reasoning_effort("high");
        let messages = vec![
            Message::system("You are helpful."),
            Message::user("List files."),
            Message::default()
                .with_role("assistant")
                .with_content("Checking.")
                .with_tool_calls(vec![super::super::protocol::ToolCall {
                    id: "toolu_1".into(),
                    kind: "function".into(),
                    function: super::super::protocol::FunctionCall {
                        name: "bash".into(),
                        arguments: r#"{"command":"ls"}"#.into(),
                    },
                }]),
            Message::tool_result("toolu_1", "a.rs\nb.rs"),
        ];
        let tools = vec![ToolSpec::function(
            "bash".to_owned(),
            "Run shell".to_owned(),
            serde_json::json!({"type":"object","properties":{"command":{"type":"string","description":"command to run"}}}),
        )
        .unwrap()];
        let payload = client.build_request_payload(&messages, &tools);
        assert_eq!(payload["model"], "claude-sonnet-4");
        assert_eq!(payload["stream"], true);
        assert_eq!(payload["system"][0]["text"], "You are helpful.");
        assert_eq!(payload["system"][0]["cache_control"]["type"], "ephemeral");
        assert_eq!(payload["thinking"]["type"], "enabled");
        assert_eq!(payload["thinking"]["budget_tokens"], 10240);
        assert!(payload["max_tokens"].as_u64().unwrap() > 10240);
        assert_eq!(payload["messages"].as_array().unwrap().len(), 3);
        assert_eq!(payload["messages"][1]["content"][1]["type"], "tool_use");
        assert_eq!(payload["messages"][1]["content"][1]["id"], "toolu_1");
        assert_eq!(payload["messages"][1]["content"][1]["input"]["command"], "ls");
        assert_eq!(payload["messages"][2]["content"][0]["type"], "tool_result");
        assert_eq!(payload["messages"][2]["content"][0]["tool_use_id"], "toolu_1");
        assert_eq!(payload["tools"][0]["name"], "bash");
        assert!(payload["tools"][0].get("input_schema").is_some());
        assert_eq!(payload["tools"][0]["cache_control"]["type"], "ephemeral");
    }
}
