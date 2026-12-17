use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::collections::HashMap;
use tokenizers::Tokenizer;

const IM_START: u32 = 248045;
const IM_END: u32 = 248046;
const THINK_OPEN_ID: u32 = 248068;
pub const THINK_CLOSE_ID: u32 = 248069;
const TOOL_CALL_OPEN_ID: u32 = 248058;
const TOOL_CALL_CLOSE_ID: u32 = 248059;

#[derive(Clone, Debug)]
pub struct ChatTurn {
    pub role: String,
    pub content: String,
    pub reasoning_content: String,
    pub tool_calls: Vec<ToolCall>,
    pub tool_call_id: Option<String>,
}

pub struct EncodedPrompt {
    pub ids: Vec<u32>,
    pub static_prefix_len: usize,
    pub starts_in_think: bool,
}

pub fn normalize_reasoning_effort(
    enable_thinking: Option<bool>,
    reasoning_effort: Option<&str>,
) -> Result<&'static str, String> {
    if enable_thinking == Some(false) {
        return Ok("off");
    }
    let norm = match reasoning_effort {
        None => match enable_thinking {
            Some(true) => "high",
            Some(false) | None => "off",
        },
        Some(raw) => match raw.trim().to_ascii_lowercase().as_str() {
            "off" | "none" => "off",
            "low" | "minimal" => "low",
            "medium" | "high" => "high",
            "xhigh" => "xhigh",
            other => {
                return Err(format!(
                    "unsupported reasoning_effort {other:?}, expected off, low, medium, high, or xhigh"
                ));
            }
        },
    };
    Ok(norm)
}

pub fn thinking_tokens(effort: &str) -> usize {
    match effort {
        "low" => 1024,
        "high" => 4096,
        _ => 16384,
    }
}

pub fn closing_thought(plain: &Tokenizer) -> Vec<u32> {
    let mut ids = Vec::new();
    extend_plain(
        &mut ids,
        plain,
        "\n\nI have thought long enough. I will take the next step now with what I know.\n",
    );
    ids.push(THINK_CLOSE_ID);
    extend_plain(&mut ids, plain, "\n\n");
    ids
}

pub fn encode_openai_prompt(
    plain: &Tokenizer,
    messages: &[ChatTurn],
    tools: &[ToolDef],
    effort: &str,
) -> Result<EncodedPrompt, String> {
    let reordered = reorder_tool_results(messages);
    let effort_instruction = format!("Reasoning effort is set to {effort}.");
    let mut normalized: Vec<ChatTurn> = Vec::with_capacity(reordered.len() + 1);
    normalized.push(ChatTurn {
        role: "system".to_owned(),
        content: effort_instruction,
        reasoning_content: String::new(),
        tool_calls: Vec::new(),
        tool_call_id: None,
    });
    for msg in reordered {
        let role = match msg.role.as_str() {
            "developer" => "system".to_owned(),
            "system" | "user" | "assistant" | "tool" => msg.role,
            other => {
                return Err(format!(
                    "unsupported role {other:?}, expected system, developer, user, assistant, or tool"
                ));
            }
        };
        normalized.push(ChatTurn { role, ..msg });
    }

    let mut ids = Vec::new();
    let mut static_prefix_len = 0usize;
    let mut seen_non_system = false;
    let thinking_off = effort == "off";

    for (index, msg) in normalized.iter().enumerate() {
        match msg.role.as_str() {
            "system" => {
                ids.push(IM_START);
                extend_plain(&mut ids, plain, "system\n");
                if !msg.content.is_empty() {
                    extend_plain(&mut ids, plain, &msg.content);
                }
                if index == 0 && !tools.is_empty() {
                    if !msg.content.is_empty() {
                        extend_plain(&mut ids, plain, "\n\n");
                    }
                    append_tools_block(&mut ids, plain, tools);
                }
                ids.push(IM_END);
                extend_plain(&mut ids, plain, "\n");
                if !seen_non_system {
                    static_prefix_len = ids.len();
                }
            }
            "user" => {
                seen_non_system = true;
                ids.push(IM_START);
                extend_plain(&mut ids, plain, "user\n");
                if !msg.content.is_empty() {
                    extend_plain(&mut ids, plain, &msg.content);
                }
                ids.push(IM_END);
                extend_plain(&mut ids, plain, "\n");
            }
            "tool" => {
                seen_non_system = true;
                ids.push(IM_START);
                extend_plain(&mut ids, plain, "tool\n");
                if !msg.content.is_empty() {
                    extend_plain(&mut ids, plain, &msg.content);
                }
                extend_plain(&mut ids, plain, "\n");
                ids.push(IM_END);
                extend_plain(&mut ids, plain, "\n");
            }
            "assistant" => {
                seen_non_system = true;
                ids.push(IM_START);
                extend_plain(&mut ids, plain, "assistant\n");
                ids.push(THINK_OPEN_ID);
                let reasoning = msg.reasoning_content.trim();
                if !reasoning.is_empty() {
                    extend_plain(&mut ids, plain, reasoning);
                }
                ids.push(THINK_CLOSE_ID);
                let content = trim_outer_blanks(&msg.content);
                if !content.is_empty() {
                    extend_plain(&mut ids, plain, content);
                }
                for tc in &msg.tool_calls {
                    append_tool_call(&mut ids, plain, tc);
                }
                ids.push(IM_END);
                extend_plain(&mut ids, plain, "\n");
            }
            _ => unreachable!(),
        }
    }

    ids.push(IM_START);
    extend_plain(&mut ids, plain, "assistant\n");
    ids.push(THINK_OPEN_ID);
    if thinking_off {
        ids.push(THINK_CLOSE_ID);
    }

    Ok(EncodedPrompt {
        ids,
        static_prefix_len,
        starts_in_think: !thinking_off,
    })
}

fn extend_plain(ids: &mut Vec<u32>, plain: &Tokenizer, text: &str) {
    if text.is_empty() {
        return;
    }
    let encoding = plain
        .encode(text, false)
        .expect("tokenizer encodes plain text");
    ids.extend_from_slice(encoding.get_ids());
}

fn trim_outer_blanks(text: &str) -> &str {
    text.trim_matches(|ch: char| ch.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&ch))
}

fn append_tools_block(ids: &mut Vec<u32>, plain: &Tokenizer, tools: &[ToolDef]) {
    extend_plain(
        ids,
        plain,
        "# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n",
    );
    for tool in tools {
        let json_str = serde_json::to_string(tool).expect("serialize tool def");
        extend_plain(ids, plain, &json_str);
        extend_plain(ids, plain, "\n");
    }
    extend_plain(
        ids,
        plain,
        "</tools>\n\nIf you choose to call a function, use exactly this format:\n",
    );
    ids.push(TOOL_CALL_OPEN_ID);
    extend_plain(
        ids,
        plain,
        "\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n",
    );
    ids.push(TOOL_CALL_CLOSE_ID);
}

fn append_tool_call(ids: &mut Vec<u32>, plain: &Tokenizer, tc: &ToolCall) {
    let mut body = String::from("<function=");
    body.push_str(&tc.function.name);
    body.push_str(">\n");
    let parsed_args: Value = match serde_json::from_str(&tc.function.arguments) {
        Ok(val) => val,
        Err(_) => Value::String(tc.function.arguments.clone()),
    };
    match parsed_args {
        Value::Object(map) => {
            for (k, v) in map {
                body.push_str("<parameter=");
                body.push_str(&k);
                body.push_str(">\n");
                match v {
                    Value::String(s) => body.push_str(&s),
                    other => body.push_str(&other.to_string()),
                }
                body.push_str("\n</parameter>\n");
            }
        }
        Value::String(s) if s.is_empty() => (),
        other => {
            body.push_str("<parameter=>\n");
            match other {
                Value::String(s) => body.push_str(&s),
                v => body.push_str(&v.to_string()),
            }
            body.push_str("\n</parameter>\n");
        }
    }
    body.push_str("</function>\n");
    ids.push(TOOL_CALL_OPEN_ID);
    extend_plain(ids, plain, "\n");
    extend_plain(ids, plain, &body);
    ids.push(TOOL_CALL_CLOSE_ID);
}

fn reorder_tool_results(messages: &[ChatTurn]) -> Vec<ChatTurn> {
    let mut out = Vec::with_capacity(messages.len());
    let mut id_index: HashMap<String, usize> = HashMap::new();
    let mut i = 0usize;
    let n = messages.len();
    while i < n {
        let role = messages[i].role.as_str();
        if role == "assistant" {
            id_index.clear();
            for (pos, tc) in messages[i].tool_calls.iter().enumerate() {
                if !tc.id.is_empty() && !id_index.contains_key(&tc.id) {
                    id_index.insert(tc.id.clone(), pos);
                }
            }
            out.push(messages[i].clone());
            i += 1;
            continue;
        }
        if role != "tool" {
            out.push(messages[i].clone());
            i += 1;
            continue;
        }
        let mut run: Vec<(Option<usize>, usize, ChatTurn)> = Vec::new();
        let mut off = 0usize;
        let mut unresolved = false;
        while i < n && messages[i].role == "tool" {
            let matched = match &messages[i].tool_call_id {
                Some(cid) => id_index.get(cid).copied(),
                None => None,
            };
            if matched.is_none() {
                unresolved = true;
            }
            run.push((matched, off, messages[i].clone()));
            off += 1;
            i += 1;
        }
        if unresolved {
            for (_, _, turn) in run {
                out.push(turn);
            }
        } else {
            run.sort_by_key(|(pos, idx, _)| (pos.unwrap_or(usize::MAX), *idx));
            for (_, _, turn) in run {
                out.push(turn);
            }
        }
    }
    out
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct FunctionDef {
    pub name: String,
    #[serde(default)]
    pub description: Option<String>,
    #[serde(default)]
    pub parameters: Option<Value>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct ToolDef {
    #[serde(rename = "type", default = "default_function_type")]
    pub kind: String,
    pub function: FunctionDef,
}

fn default_function_type() -> String {
    "function".to_owned()
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct ToolCallFunction {
    pub name: String,
    pub arguments: String,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct ToolCall {
    pub id: String,
    #[serde(rename = "type")]
    pub kind: String,
    pub function: ToolCallFunction,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StreamEvent {
    Content(String),
    Reasoning(String),
    ToolCallStart {
        index: usize,
        id: String,
        name: String,
    },
    ToolCallArgs {
        index: usize,
        arguments: String,
    },
}

const TOOL_OPEN: &str = "<tool_call>";
const TOOL_CLOSE: &str = "</tool_call>";
const THINK_OPEN: &str = "<think>";
const THINK_CLOSE: &str = "</think>";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ParserMode {
    Text,
    Thinking,
    InToolCall,
}

pub struct Qwen4StreamParser {
    mode: ParserMode,
    buffer: String,
    tools: Vec<ToolDef>,
    tool_index: usize,
    call_prefix: String,
    trim_post_think_newline: bool,
}

impl Qwen4StreamParser {
    pub fn new(starts_in_think: bool, tools: Vec<ToolDef>, call_prefix: String) -> Self {
        Self {
            mode: if starts_in_think {
                ParserMode::Thinking
            } else {
                ParserMode::Text
            },
            buffer: String::new(),
            tools,
            tool_index: 0,
            call_prefix,
            trim_post_think_newline: false,
        }
    }

    pub fn push(&mut self, piece: &str) -> Vec<StreamEvent> {
        self.buffer.push_str(piece);
        let mut events = Vec::new();
        self.drain(false, &mut events);
        events
    }

    pub fn finish(&mut self) -> Vec<StreamEvent> {
        let mut events = Vec::new();
        self.drain(true, &mut events);
        if !self.buffer.is_empty() {
            let leftover = std::mem::take(&mut self.buffer);
            match self.mode {
                ParserMode::Thinking => events.push(StreamEvent::Reasoning(leftover)),
                ParserMode::Text => events.push(StreamEvent::Content(leftover)),
                ParserMode::InToolCall => {
                    match decode_partial_or_complete_call(&leftover, &self.tools) {
                        Some((name, args)) => {
                            let idx = self.tool_index;
                            self.tool_index += 1;
                            let id = format!("{}_{}", self.call_prefix, idx);
                            events.push(StreamEvent::ToolCallStart {
                                index: idx,
                                id,
                                name,
                            });
                            events.push(StreamEvent::ToolCallArgs {
                                index: idx,
                                arguments: args,
                            });
                        }
                        None => {
                            events.push(StreamEvent::Content(format!("{TOOL_OPEN}{leftover}")));
                        }
                    }
                }
            }
        }
        events
    }

    fn drain(&mut self, eof: bool, events: &mut Vec<StreamEvent>) {
        loop {
            match self.mode {
                ParserMode::Thinking => match self.buffer.find(THINK_CLOSE) {
                    Some(end) => {
                        let reason: String = self.buffer.drain(..end).collect();
                        if !reason.is_empty() {
                            events.push(StreamEvent::Reasoning(reason));
                        }
                        self.buffer.drain(..THINK_CLOSE.len());
                        self.mode = ParserMode::Text;
                        self.trim_post_think_newline = true;
                        continue;
                    }
                    None => {
                        let flush_len = if eof {
                            self.buffer.len()
                        } else {
                            safe_prefix_len(&self.buffer, &[THINK_CLOSE])
                        };
                        if flush_len == 0 {
                            break;
                        }
                        let out: String = self.buffer.drain(..flush_len).collect();
                        events.push(StreamEvent::Reasoning(out));
                    }
                },
                ParserMode::Text => {
                    if self.trim_post_think_newline {
                        while self.buffer.starts_with('\n') || self.buffer.starts_with('\r') {
                            self.buffer.remove(0);
                        }
                        if !self.buffer.is_empty() {
                            self.trim_post_think_newline = false;
                        }
                    }
                    let next_tool = self.buffer.find(TOOL_OPEN);
                    let next_think = self.buffer.find(THINK_OPEN);
                    let tag = pick_earliest_tag(next_tool, next_think);
                    match tag {
                        Some((pos, true)) => {
                            let text: String = self.buffer.drain(..pos).collect();
                            if !text.is_empty() {
                                events.push(StreamEvent::Content(text));
                            }
                            self.buffer.drain(..TOOL_OPEN.len());
                            self.mode = ParserMode::InToolCall;
                            continue;
                        }
                        Some((pos, false)) => {
                            let text: String = self.buffer.drain(..pos).collect();
                            if !text.is_empty() {
                                events.push(StreamEvent::Content(text));
                            }
                            self.buffer.drain(..THINK_OPEN.len());
                            self.mode = ParserMode::Thinking;
                            continue;
                        }
                        None => {
                            let flush_len = if eof {
                                self.buffer.len()
                            } else {
                                safe_prefix_len(&self.buffer, &[TOOL_OPEN, THINK_OPEN])
                            };
                            if flush_len == 0 {
                                break;
                            }
                            let text: String = self.buffer.drain(..flush_len).collect();
                            if !text.is_empty() {
                                events.push(StreamEvent::Content(text));
                            }
                        }
                    }
                }
                ParserMode::InToolCall => {
                    let end = match self.buffer.find(TOOL_CLOSE) {
                        Some(end) => end,
                        None => break,
                    };
                    let body: String = self.buffer.drain(..end).collect();
                    self.buffer.drain(..TOOL_CLOSE.len());
                    while self.buffer.starts_with('\n') || self.buffer.starts_with('\r') {
                        self.buffer.remove(0);
                    }
                    self.mode = ParserMode::Text;
                    match decode_xml_call(&body, &self.tools) {
                        Some((name, arguments)) => {
                            let idx = self.tool_index;
                            self.tool_index += 1;
                            let id = format!("{}_{}", self.call_prefix, idx);
                            events.push(StreamEvent::ToolCallStart {
                                index: idx,
                                id,
                                name,
                            });
                            events.push(StreamEvent::ToolCallArgs {
                                index: idx,
                                arguments,
                            });
                        }
                        None => {
                            events.push(StreamEvent::Content(format!(
                                "{TOOL_OPEN}{body}{TOOL_CLOSE}"
                            )));
                        }
                    }
                    continue;
                }
            }
            if !eof {
                break;
            }
        }
    }
}

fn pick_earliest_tag(tool: Option<usize>, think: Option<usize>) -> Option<(usize, bool)> {
    match (tool, think) {
        (Some(a), Some(b)) => {
            if a <= b {
                Some((a, true))
            } else {
                Some((b, false))
            }
        }
        (Some(a), None) => Some((a, true)),
        (None, Some(b)) => Some((b, false)),
        (None, None) => None,
    }
}

fn safe_prefix_len(text: &str, tags: &[&str]) -> usize {
    let bytes = text.as_bytes();
    let mut keep_tail = 0usize;
    for tag in tags {
        let tag_bytes = tag.as_bytes();
        let max_check = (tag_bytes.len() - 1).min(bytes.len());
        for len in 1..=max_check {
            if bytes[bytes.len() - len..] == tag_bytes[..len] {
                keep_tail = keep_tail.max(len);
            }
        }
    }
    let mut cut = bytes.len().saturating_sub(keep_tail);
    while cut > 0 && !text.is_char_boundary(cut) {
        cut -= 1;
    }
    cut
}

pub fn decode_xml_call(raw_body: &str, tools: &[ToolDef]) -> Option<(String, String)> {
    let body = raw_body.replace("\r\n", "\n");
    let fn_open = "<function=";
    let fn_close = "</function>";
    let start = body.find(fn_open)?;
    let after_open = &body[start + fn_open.len()..];
    let name_end = after_open.find('>')?;
    let name = after_open[..name_end].trim().to_owned();
    if name.is_empty() {
        return None;
    }
    let rest = &after_open[name_end + 1..];
    let body_end = rest.find(fn_close)?;
    let params_body = &rest[..body_end];
    let schemas = function_properties(&name, tools);
    let args = parse_parameters(params_body, &schemas);
    Some((name, Value::Object(args).to_string()))
}

fn decode_partial_or_complete_call(raw_body: &str, tools: &[ToolDef]) -> Option<(String, String)> {
    if let Some(done) = decode_xml_call(raw_body, tools) {
        return Some(done);
    }
    let body = raw_body.replace("\r\n", "\n");
    let fn_open = "<function=";
    let start = body.find(fn_open)?;
    let after_open = &body[start + fn_open.len()..];
    let name_end = after_open.find('>')?;
    let name = after_open[..name_end].trim().to_owned();
    if name.is_empty() {
        return None;
    }
    let schemas = function_properties(&name, tools);
    let args = parse_parameters(&after_open[name_end + 1..], &schemas);
    Some((name, Value::Object(args).to_string()))
}

fn parse_parameters(body: &str, schemas: &HashMap<String, Value>) -> Map<String, Value> {
    let mut map = Map::new();
    let mut cursor = body;
    let param_open = "<parameter=";
    let param_close = "</parameter>";
    while let Some(start) = cursor.find(param_open) {
        let after = &cursor[start + param_open.len()..];
        let key_end = match after.find('>') {
            Some(pos) => pos,
            None => break,
        };
        let key = after[..key_end].to_owned();
        let mut val_slice = &after[key_end + 1..];
        if val_slice.starts_with('\n') {
            val_slice = &val_slice[1..];
        }
        let val_end = match val_slice.find(param_close) {
            Some(pos) => pos,
            None => break,
        };
        let mut raw_val = &val_slice[..val_end];
        if raw_val.ends_with('\n') {
            raw_val = &raw_val[..raw_val.len() - 1];
        }
        let decoded = decode_value(raw_val, schemas.get(&key));
        map.insert(key, decoded);
        cursor = &val_slice[val_end + param_close.len()..];
    }
    map
}

fn function_properties(name: &str, tools: &[ToolDef]) -> HashMap<String, Value> {
    let mut props = HashMap::new();
    for tool in tools {
        if tool.kind != "function" || tool.function.name != name {
            continue;
        }
        let parameters = match &tool.function.parameters {
            Some(Value::Object(obj)) => obj,
            _ => continue,
        };
        let properties = match parameters.get("properties") {
            Some(Value::Object(obj)) => obj,
            _ => continue,
        };
        for (k, v) in properties {
            props.insert(k.clone(), v.clone());
        }
        break;
    }
    props
}

fn schema_type(schema: Option<&Value>) -> Option<String> {
    let obj = match schema {
        Some(Value::Object(map)) => map,
        _ => return None,
    };
    match obj.get("type") {
        Some(Value::String(kind)) => return Some(kind.to_lowercase()),
        Some(Value::Array(items)) => {
            for item in items {
                match item {
                    Value::String(kind) if kind != "null" => return Some(kind.to_lowercase()),
                    _ => (),
                }
            }
            return Some("null".to_owned());
        }
        _ => (),
    }
    for union_key in ["anyOf", "oneOf"] {
        if let Some(Value::Array(choices)) = obj.get(union_key) {
            for choice in choices {
                match schema_type(Some(choice)) {
                    Some(kind) if kind != "null" => return Some(kind),
                    _ => (),
                }
            }
        }
    }
    if obj.contains_key("properties") {
        return Some("object".to_owned());
    }
    if obj.contains_key("items") {
        return Some("array".to_owned());
    }
    None
}

fn decode_value(raw: &str, schema: Option<&Value>) -> Value {
    let kind = schema_type(schema);
    if kind.as_deref() == Some("string") {
        return Value::String(raw.to_owned());
    }
    let parsed: Value = match serde_json::from_str(raw) {
        Ok(value) => value,
        Err(_) => return Value::String(raw.to_owned()),
    };
    match kind.as_deref() {
        Some("integer") => match &parsed {
            Value::Number(num) => {
                if num.is_i64() || num.is_u64() {
                    parsed
                } else {
                    match num.as_f64() {
                        Some(f) if f.fract() == 0.0 => serde_json::json!(f as i64),
                        _ => Value::String(raw.to_owned()),
                    }
                }
            }
            _ => Value::String(raw.to_owned()),
        },
        Some("number") => match &parsed {
            Value::Number(_) => parsed,
            _ => Value::String(raw.to_owned()),
        },
        Some("boolean") => match &parsed {
            Value::Bool(_) => parsed,
            _ => Value::String(raw.to_owned()),
        },
        Some("object") => match &parsed {
            Value::Object(_) => parsed,
            _ => Value::String(raw.to_owned()),
        },
        Some("array") => match &parsed {
            Value::Array(_) => parsed,
            _ => Value::String(raw.to_owned()),
        },
        Some("null") => match &parsed {
            Value::Null => parsed,
            _ => Value::String(raw.to_owned()),
        },
        _ => parsed,
    }
}

pub fn parse_full_response(
    raw: &str,
    starts_in_think: bool,
    tools: &[ToolDef],
    call_prefix: &str,
) -> (Option<String>, Option<String>, Vec<ToolCall>) {
    let mut parser =
        Qwen4StreamParser::new(starts_in_think, tools.to_vec(), call_prefix.to_owned());
    let mut events = parser.push(raw);
    events.extend(parser.finish());
    let mut content = String::new();
    let mut reasoning = String::new();
    let mut calls: Vec<ToolCall> = Vec::new();
    for event in events {
        match event {
            StreamEvent::Content(text) => content.push_str(&text),
            StreamEvent::Reasoning(text) => reasoning.push_str(&text),
            StreamEvent::ToolCallStart { index, id, name } => {
                while calls.len() <= index {
                    calls.push(ToolCall {
                        id: String::new(),
                        kind: "function".to_owned(),
                        function: ToolCallFunction {
                            name: String::new(),
                            arguments: String::new(),
                        },
                    });
                }
                calls[index].id = id;
                calls[index].function.name = name;
            }
            StreamEvent::ToolCallArgs { index, arguments } => {
                calls[index].function.arguments.push_str(&arguments);
            }
        }
    }
    let content_out = if content.is_empty() && !calls.is_empty() {
        None
    } else {
        Some(content)
    };
    let reasoning_out = if reasoning.is_empty() {
        None
    } else {
        Some(reasoning)
    };
    (content_out, reasoning_out, calls)
}

#[cfg(test)]
mod tests {
    use super::{Qwen4StreamParser, StreamEvent, ToolDef, parse_full_response};
    use serde_json::json;

    fn sample_tools() -> Vec<ToolDef> {
        vec![
            serde_json::from_value(json!({
                "type": "function",
                "function": {
                    "name": "read",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": {"type": "string"},
                            "limit": {"type": "integer"},
                            "strict": {"type": "boolean"}
                        }
                    }
                }
            }))
            .expect("parse tool def"),
        ]
    }

    #[test]
    fn parses_streaming_think_content_and_typed_tool_call() {
        let raw = "checking files</think>\nSure, reading now.\n<tool_call>\n<function=read>\n<parameter=path>\n123\n</parameter>\n<parameter=limit>\n50\n</parameter>\n<parameter=strict>\ntrue\n</parameter>\n</function>\n</tool_call>\n";
        let mut parser = Qwen4StreamParser::new(true, sample_tools(), "call_1".to_owned());
        let mut all = Vec::new();
        for ch in raw.chars() {
            let mut buf = [0u8; 4];
            let s = ch.encode_utf8(&mut buf);
            all.extend(parser.push(s));
        }
        all.extend(parser.finish());
        let (content, reasoning, calls) = parse_full_response(raw, true, &sample_tools(), "call_1");
        assert_eq!(reasoning.as_deref(), Some("checking files"));
        assert_eq!(content.as_deref(), Some("Sure, reading now.\n"));
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].function.name, "read");
        let args: serde_json::Value =
            serde_json::from_str(&calls[0].function.arguments).expect("valid json args");
        assert_eq!(args["path"], json!("123"));
        assert_eq!(args["limit"], json!(50));
        assert_eq!(args["strict"], json!(true));
        assert!(
            all.iter()
                .any(|ev| matches!(ev, StreamEvent::ToolCallStart { .. }))
        );
    }
}
