use anyhow::{Context as _, Result, anyhow, bail};
use serde::{Deserialize, Deserializer, Serialize};
use serde_json::Value;
use std::time::Duration;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    #[serde(default, deserialize_with = "deserialize_content")]
    pub content: Option<String>,
    /// Chain-of-thought returned by DeepSeek thinking models. DeepSeek requires
    /// this to be echoed back on assistant messages when tools are supplied.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ToolCall>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
}

impl ChatMessage {
    pub fn system(content: impl Into<String>) -> Self {
        Self {
            role: "system".into(),
            content: Some(content.into()),
            reasoning_content: None,
            tool_calls: None,
            tool_call_id: None,
        }
    }

    pub fn user(content: impl Into<String>) -> Self {
        Self {
            role: "user".into(),
            content: Some(content.into()),
            reasoning_content: None,
            tool_calls: None,
            tool_call_id: None,
        }
    }

    pub fn assistant(
        content: Option<String>,
        reasoning_content: Option<String>,
        tool_calls: Vec<ToolCall>,
    ) -> Self {
        let tool_calls = if tool_calls.is_empty() {
            None
        } else {
            Some(tool_calls)
        };
        Self {
            role: "assistant".into(),
            content,
            reasoning_content: reasoning_content.filter(|text| !text.is_empty()),
            tool_calls,
            tool_call_id: None,
        }
    }

    pub fn tool(call_id: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            role: "tool".into(),
            content: Some(content.into()),
            reasoning_content: None,
            tool_calls: None,
            tool_call_id: Some(call_id.into()),
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ToolCall {
    #[serde(default)]
    pub id: String,
    #[serde(rename = "type", default = "default_call_type")]
    pub kind: String,
    pub function: FunctionCall,
}

fn default_call_type() -> String {
    "function".into()
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FunctionCall {
    pub name: String,
    #[serde(default, deserialize_with = "deserialize_arguments")]
    pub arguments: String,
}

fn deserialize_arguments<'de, D>(deserializer: D) -> std::result::Result<String, D::Error>
where
    D: Deserializer<'de>,
{
    let value = Value::deserialize(deserializer)?;
    Ok(match value {
        Value::String(s) => s,
        Value::Null => "{}".into(),
        other => other.to_string(),
    })
}

fn deserialize_content<'de, D>(deserializer: D) -> std::result::Result<Option<String>, D::Error>
where
    D: Deserializer<'de>,
{
    let value = Option::<Value>::deserialize(deserializer)?;
    Ok(match value {
        None | Some(Value::Null) => None,
        Some(Value::String(s)) => Some(s),
        Some(Value::Array(parts)) => {
            let mut text = String::new();
            for part in parts {
                match part {
                    Value::String(s) => text.push_str(&s),
                    other => {
                        if let Some(s) = other.get("text").and_then(Value::as_str) {
                            text.push_str(s);
                        }
                    }
                }
            }
            Some(text)
        }
        Some(other) => Some(other.to_string()),
    })
}

#[derive(Clone, Debug, Deserialize, Default)]
pub struct Usage {
    #[serde(default)]
    pub prompt_tokens: u64,
    #[serde(default)]
    pub completion_tokens: u64,
    #[serde(default)]
    pub total_tokens: u64,
}

#[derive(Debug)]
pub struct ChatCompletionResult {
    pub content: Option<String>,
    /// Present for DeepSeek thinking models (and compatible providers).
    pub reasoning_content: Option<String>,
    pub tool_calls: Vec<ToolCall>,
    pub finish_reason: Option<String>,
    pub usage: Option<Usage>,
}

#[derive(Debug, Deserialize)]
struct ChatResponse {
    #[serde(default)]
    choices: Vec<Choice>,
    #[serde(default)]
    usage: Option<Usage>,
}

#[derive(Debug, Deserialize)]
struct Choice {
    message: ResponseMessage,
    #[serde(default)]
    finish_reason: Option<String>,
}

#[derive(Debug, Deserialize)]
struct ResponseMessage {
    #[serde(default, deserialize_with = "deserialize_content")]
    content: Option<String>,
    #[serde(default, deserialize_with = "deserialize_reasoning_content")]
    reasoning_content: Option<String>,
    #[serde(default)]
    tool_calls: Option<Vec<ToolCall>>,
}

#[derive(Clone, Debug, Default)]
pub struct StreamDelta {
    pub content: Option<String>,
    pub reasoning_content: Option<String>,
}

#[derive(Debug, Deserialize)]
struct StreamChunk {
    #[serde(default)]
    choices: Vec<StreamChoice>,
    #[serde(default)]
    usage: Option<Usage>,
}

#[derive(Debug, Deserialize)]
struct StreamChoice {
    #[serde(default)]
    delta: StreamChoiceDelta,
    #[serde(default)]
    finish_reason: Option<String>,
}

#[derive(Debug, Default, Deserialize)]
struct StreamChoiceDelta {
    #[serde(default, deserialize_with = "deserialize_content")]
    content: Option<String>,
    #[serde(default, deserialize_with = "deserialize_reasoning_content")]
    reasoning_content: Option<String>,
    #[serde(default)]
    tool_calls: Option<Vec<ToolCallDelta>>,
}

#[derive(Debug, Default, Deserialize)]
struct ToolCallDelta {
    #[serde(default)]
    index: usize,
    #[serde(default)]
    id: Option<String>,
    #[serde(rename = "type", default)]
    kind: Option<String>,
    #[serde(default)]
    function: Option<FunctionCallDelta>,
}

#[derive(Debug, Default, Deserialize)]
struct FunctionCallDelta {
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    arguments: Option<String>,
}

fn deserialize_reasoning_content<'de, D>(
    deserializer: D,
) -> std::result::Result<Option<String>, D::Error>
where
    D: Deserializer<'de>,
{
    let value = Option::<Value>::deserialize(deserializer)?;
    Ok(match value {
        None | Some(Value::Null) => None,
        Some(Value::String(s)) if s.is_empty() => None,
        Some(Value::String(s)) => Some(s),
        Some(other) => Some(other.to_string()),
    })
}

#[derive(Default)]
struct StreamAccumulator {
    content: String,
    reasoning_content: String,
    tool_calls: std::collections::BTreeMap<usize, ToolCall>,
    finish_reason: Option<String>,
    usage: Option<Usage>,
}

impl StreamAccumulator {
    fn apply_chunk(&mut self, data: &str) -> Result<StreamDelta> {
        let value: Value = serde_json::from_str(data).map_err(|error| {
            anyhow!(
                "Invalid JSON streaming chunk from API: {error}. Chunk: {}",
                truncate_chars(data, 500)
            )
        })?;
        if let Some(error) = value.get("error")
            && !error.is_null()
        {
            bail!("API error: {}", format_api_error(error));
        }
        let chunk: StreamChunk =
            serde_json::from_value(value).context("Unexpected streaming chunk shape from API")?;

        if let Some(usage) = chunk.usage {
            self.usage = Some(usage);
        }

        let mut delta = StreamDelta::default();
        for choice in chunk.choices {
            if let Some(reason) = choice.finish_reason {
                self.finish_reason = Some(reason);
            }
            if let Some(reasoning) = choice.delta.reasoning_content
                && !reasoning.is_empty()
            {
                self.reasoning_content.push_str(&reasoning);
                delta.reasoning_content = Some(reasoning);
            }
            if let Some(content) = choice.delta.content
                && !content.is_empty()
            {
                self.content.push_str(&content);
                delta.content = Some(content);
            }
            for call_delta in choice.delta.tool_calls.unwrap_or_default() {
                let call = self
                    .tool_calls
                    .entry(call_delta.index)
                    .or_insert_with(|| ToolCall {
                        id: String::new(),
                        kind: default_call_type(),
                        function: FunctionCall {
                            name: String::new(),
                            arguments: String::new(),
                        },
                    });
                if let Some(id) = call_delta.id
                    && !id.is_empty()
                    && call.id.is_empty()
                {
                    call.id = id;
                }
                if let Some(kind) = call_delta.kind
                    && !kind.is_empty()
                {
                    call.kind = kind;
                }
                if let Some(function) = call_delta.function {
                    if let Some(name) = function.name
                        && !name.is_empty()
                    {
                        if call.function.name.is_empty() {
                            call.function.name = name;
                        } else if call.function.name != name {
                            call.function.name.push_str(&name);
                        }
                    }
                    if let Some(arguments) = function.arguments {
                        call.function.arguments.push_str(&arguments);
                    }
                }
            }
        }
        Ok(delta)
    }

    fn finish(self) -> ChatCompletionResult {
        let content = if self.content.trim().is_empty() {
            None
        } else {
            Some(self.content)
        };
        let reasoning_content = if self.reasoning_content.is_empty() {
            None
        } else {
            Some(self.reasoning_content)
        };
        let mut tool_calls: Vec<ToolCall> = self.tool_calls.into_values().collect();
        for (index, call) in tool_calls.iter_mut().enumerate() {
            if call.id.trim().is_empty() {
                call.id = format!("call_{}", index + 1);
            }
        }
        ChatCompletionResult {
            content,
            reasoning_content,
            tool_calls,
            finish_reason: self.finish_reason,
            usage: self.usage,
        }
    }
}

#[derive(Clone, Debug)]
pub struct OpenAiClient {
    base_url: String,
    api_key: String,
    http: reqwest::blocking::Client,
}

impl OpenAiClient {
    pub fn new(base_url: impl Into<String>, api_key: impl Into<String>) -> Self {
        let http = reqwest::blocking::Client::builder()
            .connect_timeout(Duration::from_secs(15))
            .timeout(Duration::from_secs(300))
            .build()
            .unwrap_or_else(|_| reqwest::blocking::Client::new());
        Self {
            base_url: base_url.into(),
            api_key: api_key.into(),
            http,
        }
    }

    /// Perform a streaming Chat Completions request using the standard OpenAI
    /// SSE format. Deltas are delivered to `on_delta`; returning `false` from
    /// the callback aborts the stream.
    pub fn chat_completion_stream<F>(
        &self,
        model: &str,
        messages: &[ChatMessage],
        tools: &[Value],
        mut on_delta: F,
    ) -> Result<ChatCompletionResult>
    where
        F: FnMut(StreamDelta) -> bool,
    {
        let endpoint = chat_completions_endpoint(&self.base_url);
        let mut payload = serde_json::json!({
            "model": model,
            "messages": messages,
            "stream": true,
            "stream_options": {"include_usage": true},
        });
        if !tools.is_empty() {
            payload["tools"] = Value::Array(tools.to_vec());
            payload["tool_choice"] = Value::String("auto".into());
        }

        let mut request = self
            .http
            .post(&endpoint)
            .header("Accept", "text/event-stream")
            .header("User-Agent", "forge-coding-agent/0.1")
            .json(&payload);
        if !self.api_key.trim().is_empty() {
            request = request.bearer_auth(self.api_key.trim());
        }

        let response = request
            .send()
            .map_err(|error| anyhow!("Could not connect to {endpoint}: {error}"))?;
        let status = response.status();
        if !status.is_success() {
            let body = response
                .text()
                .context("Failed to read error response body from API")?;
            bail!("API error ({status}): {}", format_error_body(&body, status));
        }

        let content_type = response
            .headers()
            .get(reqwest::header::CONTENT_TYPE)
            .and_then(|value| value.to_str().ok())
            .map(|value| value.to_ascii_lowercase());
        let is_event_stream = content_type
            .as_deref()
            .map(|value| value.contains("text/event-stream"))
            .unwrap_or(false);

        // Some compatible servers ignore `stream: true` and return a normal
        // JSON response. Handle that gracefully instead of failing.
        if !is_event_stream {
            let body = response
                .text()
                .context("Failed to read response body from API")?;
            let completion = parse_completion_body(&body)?;
            let mut delta = StreamDelta::default();
            if let Some(reasoning) = completion.reasoning_content.clone() {
                delta.reasoning_content = Some(reasoning);
            }
            if let Some(content) = completion.content.clone() {
                delta.content = Some(content);
            }
            if (delta.content.is_some() || delta.reasoning_content.is_some()) && !on_delta(delta) {
                bail!("Request canceled");
            }
            return Ok(completion);
        }

        use std::io::{BufRead, BufReader};
        let reader = BufReader::new(response);
        let mut accumulator = StreamAccumulator::default();
        let mut saw_data = false;
        for line in reader.lines() {
            let line = line.context("Failed to read streaming response from API")?;
            let line = line.trim();
            if line.is_empty() || line.starts_with(':') {
                continue;
            }
            let Some(data) = line.strip_prefix("data:") else {
                continue;
            };
            let data = data.trim();
            if data.is_empty() {
                continue;
            }
            if data == "[DONE]" {
                saw_data = true;
                break;
            }
            let delta = accumulator.apply_chunk(data)?;
            saw_data = true;
            if !on_delta(delta) {
                bail!("Request canceled");
            }
        }
        if !saw_data {
            bail!("API returned an empty streaming response");
        }
        Ok(accumulator.finish())
    }
}

fn parse_completion_body(body: &str) -> Result<ChatCompletionResult> {
    let value: Value = serde_json::from_str(body).map_err(|error| {
        anyhow!(
            "Invalid JSON response from API: {error}. Body: {}",
            truncate_chars(body.trim(), 500)
        )
    })?;
    if let Some(error) = value.get("error")
        && !error.is_null()
    {
        bail!("API error: {}", format_api_error(error));
    }
    let parsed: ChatResponse = serde_json::from_value(value)
        .context("Unexpected response shape from /chat/completions")?;
    let choice = parsed
        .choices
        .into_iter()
        .next()
        .context("API returned no choices")?;

    let content = choice.message.content.filter(|s| !s.trim().is_empty());
    let reasoning_content = choice.message.reasoning_content;
    let mut tool_calls = choice.message.tool_calls.unwrap_or_default();
    for (index, call) in tool_calls.iter_mut().enumerate() {
        if call.id.trim().is_empty() {
            call.id = format!("call_{}", index + 1);
        }
    }
    Ok(ChatCompletionResult {
        content,
        reasoning_content,
        tool_calls,
        finish_reason: choice.finish_reason,
        usage: parsed.usage,
    })
}

fn format_error_body(body: &str, status: reqwest::StatusCode) -> String {
    serde_json::from_str::<Value>(body)
        .ok()
        .and_then(|value| value.get("error").map(format_api_error))
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| {
            let trimmed = body.trim();
            if trimmed.is_empty() {
                status.to_string()
            } else {
                truncate_chars(trimmed, 1200)
            }
        })
}

/// Normalize a user-supplied base URL into a `/chat/completions` endpoint.
///
/// Accepted forms:
/// - `https://api.openai.com` -> `https://api.openai.com/v1/chat/completions`
/// - `https://api.openai.com/v1` -> `https://api.openai.com/v1/chat/completions`
/// - `http://localhost:11434/v1/chat/completions` -> unchanged
/// - `https://host/v1beta/openai` -> `https://host/v1beta/openai/chat/completions`
pub fn chat_completions_endpoint(base_url: &str) -> String {
    let trimmed = base_url.trim().trim_end_matches('/');
    if trimmed.ends_with("/chat/completions") {
        return trimmed.to_string();
    }
    let after_scheme = trimmed
        .split_once("://")
        .map(|(_, rest)| rest)
        .unwrap_or(trimmed);
    let path = after_scheme
        .find('/')
        .map(|index| &after_scheme[index..])
        .unwrap_or("");
    if path.is_empty() || path == "/" {
        format!("{trimmed}/v1/chat/completions")
    } else {
        format!("{trimmed}/chat/completions")
    }
}

fn format_api_error(error: &Value) -> String {
    match error {
        Value::String(s) => s.clone(),
        Value::Object(map) => {
            let message = map
                .get("message")
                .and_then(Value::as_str)
                .unwrap_or("Unknown API error");
            let mut detail = message.to_string();
            if let Some(kind) = map.get("type").and_then(Value::as_str)
                && !kind.is_empty()
            {
                detail.push_str(&format!(" [{kind}]"));
            }
            if let Some(code) = map.get("code") {
                if let Some(code) = code.as_str() {
                    if !code.is_empty() {
                        detail.push_str(&format!(" (code: {code})"));
                    }
                } else if !code.is_null() {
                    detail.push_str(&format!(" (code: {code})"));
                }
            }
            detail
        }
        other => other.to_string(),
    }
}

pub fn truncate_chars(text: &str, max_chars: usize) -> String {
    if text.chars().count() <= max_chars {
        return text.to_string();
    }
    let mut out: String = text.chars().take(max_chars).collect();
    out.push('…');
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn endpoint_normalization() {
        assert_eq!(
            chat_completions_endpoint("https://api.openai.com"),
            "https://api.openai.com/v1/chat/completions"
        );
        assert_eq!(
            chat_completions_endpoint("https://api.openai.com/v1/"),
            "https://api.openai.com/v1/chat/completions"
        );
        assert_eq!(
            chat_completions_endpoint("http://localhost:11434"),
            "http://localhost:11434/v1/chat/completions"
        );
        assert_eq!(
            chat_completions_endpoint("https://host/v1beta/openai"),
            "https://host/v1beta/openai/chat/completions"
        );
        assert_eq!(
            chat_completions_endpoint("https://host/v1/chat/completions"),
            "https://host/v1/chat/completions"
        );
    }

    #[test]
    fn deepseek_reasoning_content_round_trips() {
        let raw = serde_json::json!({
            "choices": [{
                "message": {
                    "role": "assistant",
                    "content": "Answer",
                    "reasoning_content": "Let me think",
                    "tool_calls": [{
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "read_file", "arguments": "{\"path\":\"Cargo.toml\"}"}
                    }]
                },
                "finish_reason": "tool_calls"
            }]
        });
        let parsed: ChatResponse = serde_json::from_value(raw).unwrap();
        let message = parsed.choices.into_iter().next().unwrap().message;
        assert_eq!(message.reasoning_content.as_deref(), Some("Let me think"));

        let assistant = ChatMessage::assistant(
            message.content,
            message.reasoning_content,
            message.tool_calls.unwrap(),
        );
        let serialized = serde_json::to_value(&assistant).unwrap();
        assert_eq!(serialized["reasoning_content"], "Let me think");
        assert_eq!(serialized["role"], "assistant");

        let no_thinking =
            serde_json::to_value(ChatMessage::assistant(Some("hi".into()), None, vec![])).unwrap();
        assert!(no_thinking.get("reasoning_content").is_none());
    }

    #[test]
    fn endpoint_normalization_deepseek() {
        assert_eq!(
            chat_completions_endpoint("https://api.deepseek.com"),
            "https://api.deepseek.com/v1/chat/completions"
        );
        assert_eq!(
            chat_completions_endpoint("https://api.deepseek.com/v1"),
            "https://api.deepseek.com/v1/chat/completions"
        );
        assert_eq!(
            chat_completions_endpoint("https://api.deepseek.com/chat/completions"),
            "https://api.deepseek.com/chat/completions"
        );
    }

    #[test]
    fn parses_tool_calls_and_content_parts() {
        let raw = serde_json::json!({
            "choices": [{
                "message": {
                    "role": "assistant",
                    "content": [{"type": "text", "text": "hello"}],
                    "tool_calls": [{
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "read_file", "arguments": {"path": "Cargo.toml"}}
                    }]
                },
                "finish_reason": "tool_calls"
            }],
            "usage": {"prompt_tokens": 3, "completion_tokens": 4, "total_tokens": 7}
        });
        let parsed: ChatResponse = serde_json::from_value(raw).unwrap();
        let choice = parsed.choices.into_iter().next().unwrap();
        assert_eq!(choice.message.content.as_deref(), Some("hello"));
        let call = &choice.message.tool_calls.unwrap()[0];
        assert_eq!(call.function.name, "read_file");
        assert_eq!(call.function.arguments, "{\"path\":\"Cargo.toml\"}");
        assert_eq!(parsed.usage.unwrap().total_tokens, 7);
    }
    #[test]
    fn accumulates_streamed_chunks() {
        let mut accumulator = StreamAccumulator::default();

        let first = accumulator
            .apply_chunk(r#"{"choices":[{"delta":{"reasoning_content":"Think "}}]}"#)
            .unwrap();
        assert_eq!(first.reasoning_content.as_deref(), Some("Think "));

        let second = accumulator
            .apply_chunk(r#"{"choices":[{"delta":{"reasoning_content":"hard"}}]}"#)
            .unwrap();
        assert_eq!(second.reasoning_content.as_deref(), Some("hard"));

        let third = accumulator
            .apply_chunk(r#"{"choices":[{"delta":{"content":"Hel"}}]}"#)
            .unwrap();
        assert_eq!(third.content.as_deref(), Some("Hel"));

        let fourth = accumulator
            .apply_chunk(
                r#"{"choices":[{"delta":{"content":"lo","tool_calls":[{"index":0,"id":"call_9","type":"function","function":{"name":"read_file","arguments":"{\"path\":"}}]}}]}"#,
            )
            .unwrap();
        assert_eq!(fourth.content.as_deref(), Some("lo"));

        accumulator
            .apply_chunk(
                r#"{"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"\"Cargo.toml\"}"}}]},"finish_reason":"tool_calls"}],"usage":{"prompt_tokens":2,"completion_tokens":5,"total_tokens":7}}"#,
            )
            .unwrap();

        let completion = accumulator.finish();
        assert_eq!(completion.reasoning_content.as_deref(), Some("Think hard"));
        assert_eq!(completion.content.as_deref(), Some("Hello"));
        assert_eq!(completion.finish_reason.as_deref(), Some("tool_calls"));
        assert_eq!(completion.usage.as_ref().unwrap().total_tokens, 7);
        assert_eq!(completion.tool_calls.len(), 1);
        assert_eq!(completion.tool_calls[0].id, "call_9");
        assert_eq!(completion.tool_calls[0].function.name, "read_file");
        assert_eq!(
            completion.tool_calls[0].function.arguments,
            r#"{"path":"Cargo.toml"}"#
        );
    }
}
