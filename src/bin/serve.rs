use axum::Json;
use axum::Router;
use axum::extract::{DefaultBodyLimit, State};
use axum::http::{HeaderName, HeaderValue, StatusCode};
use axum::response::sse::{Event as SseEvent, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use local_llm::answer::{
    Answer, Finish, GpuEngine, Progress, SampleOptions, ThinkingLimit, answer_with, command_of,
    open_model,
};
use local_llm::chat::{Tokenizers, load_tokenizers, too_long};
use local_llm::tool_calls::{
    ChatTurn, Qwen4StreamParser, StreamEvent, ToolCall, ToolCallFunction, ToolDef, closing_thought,
    encode_openai_prompt, normalize_reasoning_effort, parse_full_response, thinking_tokens,
};
use serde::Deserialize;
use serde_json::{Number, Value, json};
use std::collections::VecDeque;
use std::convert::Infallible;
use std::net::{SocketAddr, TcpListener};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, mpsc};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use tokenizers::Tokenizer;
use tokio::runtime::Builder;
use tokio::sync::mpsc::{UnboundedReceiver, UnboundedSender};
use tokio_stream::wrappers::UnboundedReceiverStream;

const ADDRESS: [u8; 4] = [127, 0, 0, 1];
const PORT: u16 = 8000;
const MODEL_NAME: &str = "qwen4-35b-a3b-ours";
const USAGE: &str = "usage: serve [--draft N]";
const BODY_LIMIT_BYTES: usize = 64 * 1024 * 1024;
const SAFETY_HEADERS: [(&str, &str); 6] = [
    (
        "content-security-policy",
        "default-src 'none'; frame-ancestors 'none'",
    ),
    ("x-content-type-options", "nosniff"),
    ("referrer-policy", "strict-origin-when-cross-origin"),
    ("cross-origin-opener-policy", "same-origin"),
    ("cross-origin-resource-policy", "same-origin"),
    (
        "permissions-policy",
        "camera=(), microphone=(), geolocation=()",
    ),
];

struct App {
    plain: Tokenizer,
    queue: mpsc::Sender<Job>,
    last_id: AtomicU64,
    queued: Arc<AtomicUsize>,
}

struct Job {
    id: u64,
    ids: Vec<u32>,
    static_prefix_len: Option<usize>,
    max_tokens: Option<usize>,
    sample: SampleOptions,
    queued: Arc<AtomicUsize>,
    paused: AtomicBool,
    events: UnboundedSender<Event>,
}

enum Event {
    Cached(usize),
    Piece(String),
    Done(Answer),
}

#[derive(Clone, Copy)]
struct Reply {
    id: u64,
    created: u64,
}

#[derive(Deserialize)]
struct ChatRequest {
    messages: Vec<RequestMessage>,
    tools: Option<Vec<Value>>,
    tool_choice: Option<Value>,
    reasoning_effort: Option<String>,
    enable_thinking: Option<bool>,
    temperature: Option<f64>,
    top_p: Option<f64>,
    presence_penalty: Option<f64>,
    frequency_penalty: Option<f64>,
    seed: Option<u64>,
    stop: Option<StopParam>,
    stream: Option<bool>,
    stream_options: Option<StreamOptions>,
    max_tokens: Option<Number>,
    max_completion_tokens: Option<Number>,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum StopParam {
    One(String),
    Many(Vec<String>),
}

#[derive(Deserialize)]
struct StreamOptions {
    include_usage: Option<bool>,
}

#[derive(Deserialize)]
struct RequestMessage {
    role: String,
    content: Option<Content>,
    reasoning_content: Option<String>,
    tool_calls: Option<Vec<RequestToolCall>>,
    tool_call_id: Option<String>,
}

#[derive(Deserialize)]
struct RequestToolCall {
    #[serde(default)]
    id: Option<String>,
    function: Option<RequestToolFunction>,
    name: Option<String>,
    arguments: Option<Value>,
}

#[derive(Deserialize)]
struct RequestToolFunction {
    name: String,
    #[serde(default)]
    arguments: Option<Value>,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum Content {
    Text(String),
    Parts(Vec<Part>),
}

#[derive(Deserialize)]
struct Part {
    #[serde(rename = "type")]
    kind: String,
    text: Option<String>,
}

struct Parsed {
    turns: Vec<ChatTurn>,
    tools: Vec<ToolDef>,
    effort: &'static str,
    sample: SampleOptions,
    stream: bool,
    include_usage: bool,
    max_tokens: Option<usize>,
}

fn parse_request(body: Value) -> Result<Parsed, String> {
    match serde_json::from_value::<ChatRequest>(body) {
        Ok(request) => parsed_of(request),
        Err(reason) => Err(reason.to_string()),
    }
}

fn parsed_of(request: ChatRequest) -> Result<Parsed, String> {
    if request.messages.is_empty() {
        return Err("messages is empty".to_string());
    }
    let effort =
        normalize_reasoning_effort(request.enable_thinking, request.reasoning_effort.as_deref())?;
    let tool_none = matches!(&request.tool_choice, Some(Value::String(s)) if s == "none");
    let tools = if tool_none {
        Vec::new()
    } else {
        parse_tools(request.tools)?
    };
    let temperature = match request.temperature {
        Some(t) if !t.is_finite() || t < 0.0 => {
            return Err(format!("temperature must be >= 0, got {t}"));
        }
        Some(t) => t as f32,
        None => env_default("LOCAL_LLM_TEMPERATURE")
            .filter(|t| *t >= 0.0)
            .unwrap_or(1.0),
    };
    let top_p = match request.top_p {
        Some(p) if !p.is_finite() || p <= 0.0 || p > 1.0 => {
            return Err(format!("top_p must be in (0, 1], got {p}"));
        }
        Some(p) => p as f32,
        None => env_default("LOCAL_LLM_TOP_P")
            .filter(|p| *p > 0.0 && *p <= 1.0)
            .unwrap_or(0.95),
    };
    let presence_penalty = penalty_of(
        "presence_penalty",
        request.presence_penalty,
        "LOCAL_LLM_PRESENCE_PENALTY",
    )?;
    let frequency_penalty = penalty_of(
        "frequency_penalty",
        request.frequency_penalty,
        "LOCAL_LLM_FREQUENCY_PENALTY",
    )?;
    let stop = match request.stop {
        Some(StopParam::One(s)) => vec![s],
        Some(StopParam::Many(v)) => v,
        None => Vec::new(),
    };
    let include_usage = match request.stream_options {
        Some(options) => options.include_usage == Some(true),
        None => false,
    };
    let turns = messages_of(request.messages)?;
    let max_tokens = limit_of(request.max_completion_tokens, request.max_tokens)?;
    Ok(Parsed {
        turns,
        tools,
        effort,
        sample: SampleOptions {
            temperature,
            top_p,
            presence_penalty,
            frequency_penalty,
            seed: request.seed,
            stop,
            thinking: None,
        },
        stream: request.stream == Some(true),
        include_usage,
        max_tokens,
    })
}

fn thinking_limit_of(effort: &str) -> usize {
    std::env::var("LOCAL_LLM_THINKING_TOKENS")
        .ok()
        .and_then(|text| text.trim().parse::<usize>().ok())
        .unwrap_or(thinking_tokens(effort))
}

fn env_default(name: &str) -> Option<f32> {
    std::env::var(name)
        .ok()
        .and_then(|text| text.trim().parse::<f32>().ok())
        .filter(|value| value.is_finite())
}

fn penalty_of(name: &str, value: Option<f64>, env: &str) -> Result<f32, String> {
    let raw = match value {
        Some(v) => v,
        None => match std::env::var(env)
            .ok()
            .and_then(|text| text.trim().parse::<f64>().ok())
        {
            Some(v) if v.is_finite() && (-2.0..=2.0).contains(&v) => v,
            _ => 0.0,
        },
    };
    if !raw.is_finite() || !(-2.0..=2.0).contains(&raw) {
        return Err(format!("{name} must be between -2 and 2, got {raw}"));
    }
    Ok(raw as f32)
}

fn parse_tools(raw: Option<Vec<Value>>) -> Result<Vec<ToolDef>, String> {
    let items = match raw {
        Some(items) => items,
        None => return Ok(Vec::new()),
    };
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        let wrapped = match item.get("function") {
            Some(_) => item,
            None => json!({"type": "function", "function": item}),
        };
        match serde_json::from_value::<ToolDef>(wrapped) {
            Ok(tool) => out.push(tool),
            Err(err) => return Err(format!("invalid tool definition: {err}")),
        }
    }
    Ok(out)
}

fn messages_of(requests: Vec<RequestMessage>) -> Result<Vec<ChatTurn>, String> {
    let mut turns = Vec::with_capacity(requests.len());
    for request in requests {
        turns.push(message_of(request)?);
    }
    Ok(turns)
}

fn message_of(message: RequestMessage) -> Result<ChatTurn, String> {
    let role = match message.role.as_str() {
        "system" | "developer" => "system".to_owned(),
        "user" => "user".to_owned(),
        "assistant" => "assistant".to_owned(),
        "tool" => "tool".to_owned(),
        other => return Err(format!("role {other} is not supported")),
    };
    let parts = parts_of(message.content)?;
    let content = parts.concat();
    let reasoning_content = message.reasoning_content.unwrap_or_default();
    let mut tool_calls = Vec::new();
    if let Some(calls) = message.tool_calls {
        for call in calls {
            let id = call.id.unwrap_or_default();
            let (name, args_val) = match call.function {
                Some(fn_obj) => (fn_obj.name, fn_obj.arguments),
                None => (call.name.unwrap_or_default(), call.arguments),
            };
            let arguments = match args_val {
                Some(Value::String(s)) => s,
                Some(other) => other.to_string(),
                None => "{}".to_owned(),
            };
            tool_calls.push(ToolCall {
                id,
                kind: "function".to_owned(),
                function: ToolCallFunction { name, arguments },
            });
        }
    }
    Ok(ChatTurn {
        role,
        content,
        reasoning_content,
        tool_calls,
        tool_call_id: message.tool_call_id,
    })
}

fn parts_of(content: Option<Content>) -> Result<Vec<String>, String> {
    match content {
        None => Ok(Vec::new()),
        Some(Content::Text(text)) => Ok(vec![text]),
        Some(Content::Parts(parts)) => texts_of(parts),
    }
}

fn texts_of(parts: Vec<Part>) -> Result<Vec<String>, String> {
    let mut texts = Vec::new();
    let mut failure = None;
    for part in parts {
        match text_of(part) {
            Ok(text) => texts.push(text),
            Err(reason) => {
                failure = Some(reason);
                break;
            }
        }
    }
    match failure {
        Some(reason) => Err(reason),
        None => Ok(texts),
    }
}

fn text_of(part: Part) -> Result<String, String> {
    if part.kind != "text" {
        return Err(format!("{} is not supported", part.kind));
    }
    match part.text {
        Some(text) => Ok(text),
        None => Err("a text part has no text".to_string()),
    }
}

fn limit_of(
    max_completion_tokens: Option<Number>,
    max_tokens: Option<Number>,
) -> Result<Option<usize>, String> {
    match (max_completion_tokens, max_tokens) {
        (Some(number), _) => whole_limit("max_completion_tokens", number),
        (None, Some(number)) => whole_limit("max_tokens", number),
        (None, None) => Ok(None),
    }
}

fn whole_limit(name: &str, number: Number) -> Result<Option<usize>, String> {
    let refusal = format!("{name} must be a whole number of 1 or more, got {number}");
    let count = match number.as_u64() {
        Some(count) => count,
        None => return Err(refusal),
    };
    match usize::try_from(count) {
        Ok(count) if count >= 1 => Ok(Some(count)),
        _ => Err(refusal),
    }
}

fn router(app: Arc<App>) -> Router {
    Router::new()
        .route("/v1/models", get(models))
        .route("/models", get(models))
        .route("/health", get(health))
        .route("/health/liveliness", get(health))
        .route("/health/readiness", get(health))
        .route(
            "/v1/chat/completions",
            post(completions).layer(DefaultBodyLimit::max(BODY_LIMIT_BYTES)),
        )
        .layer(axum::middleware::map_response(with_safety_headers))
        .with_state(app)
}

async fn health() -> Json<Value> {
    Json(json!({"status": "healthy", "model": MODEL_NAME}))
}

async fn with_safety_headers(mut response: Response) -> Response {
    let headers = response.headers_mut();
    for (name, value) in SAFETY_HEADERS {
        headers.insert(
            HeaderName::from_static(name),
            HeaderValue::from_static(value),
        );
    }
    response
}

async fn models() -> Json<Value> {
    Json(json!({
        "object": "list",
        "data": [{
            "id": MODEL_NAME,
            "object": "model",
            "created": now_seconds(),
            "owned_by": "local"
        }]
    }))
}

async fn completions(State(app): State<Arc<App>>, Json(body): Json<Value>) -> Response {
    let id = app.last_id.fetch_add(1, Ordering::Relaxed) + 1;
    let mut request = match parse_request(body) {
        Ok(request) => request,
        Err(message) => return refuse(id, message),
    };
    let encoded =
        match encode_openai_prompt(&app.plain, &request.turns, &request.tools, request.effort) {
            Ok(encoded) => encoded,
            Err(message) => return refuse(id, message),
        };
    if encoded.starts_in_think {
        request.sample.thinking = Some(ThinkingLimit {
            tokens: thinking_limit_of(request.effort),
            closing_ids: closing_thought(&app.plain),
        });
    }
    match too_long("conversation", encoded.ids.len()) {
        Some(message) => refuse(id, message),
        None => {
            queue_and_answer(
                &app,
                id,
                request,
                encoded.ids,
                encoded.static_prefix_len,
                encoded.starts_in_think,
            )
            .await
        }
    }
}

async fn queue_and_answer(
    app: &App,
    id: u64,
    request: Parsed,
    ids: Vec<u32>,
    static_prefix_len: usize,
    starts_in_think: bool,
) -> Response {
    let prompt_tokens = ids.len();
    let (events, received) = tokio::sync::mpsc::unbounded_channel();
    let job = Job {
        id,
        ids,
        static_prefix_len: if static_prefix_len > 0 {
            Some(static_prefix_len)
        } else {
            None
        },
        max_tokens: request.max_tokens,
        sample: request.sample,
        queued: Arc::clone(&app.queued),
        paused: AtomicBool::new(false),
        events,
    };
    let reply = Reply {
        id,
        created: now_seconds(),
    };
    app.queued.fetch_add(1, Ordering::SeqCst);
    match app.queue.send(job) {
        Err(_) => {
            app.queued.fetch_sub(1, Ordering::SeqCst);
            model_stopped()
        }
        Ok(()) => match request.stream {
            true => streamed_answer(
                reply,
                prompt_tokens,
                request.include_usage,
                starts_in_think,
                request.tools,
                received,
            ),
            false => {
                whole_answer(
                    reply,
                    prompt_tokens,
                    starts_in_think,
                    request.tools,
                    received,
                )
                .await
            }
        },
    }
}

async fn whole_answer(
    reply: Reply,
    prompt_tokens: usize,
    starts_in_think: bool,
    tools: Vec<ToolDef>,
    mut received: UnboundedReceiver<Event>,
) -> Response {
    let mut text = String::new();
    let mut cached_tokens = 0usize;
    loop {
        match received.recv().await {
            Some(Event::Cached(cached)) => cached_tokens = cached,
            Some(Event::Piece(piece)) => text.push_str(&piece),
            Some(Event::Done(answer)) => {
                return Json(completion_json(
                    reply,
                    prompt_tokens,
                    cached_tokens,
                    &text,
                    starts_in_think,
                    &tools,
                    &answer,
                ))
                .into_response();
            }
            None => return model_stopped(),
        }
    }
}

struct SseState {
    parser: Qwen4StreamParser,
    cached_tokens: usize,
    saw_tool_calls: bool,
}

fn streamed_answer(
    reply: Reply,
    prompt_tokens: usize,
    include_usage: bool,
    starts_in_think: bool,
    tools: Vec<ToolDef>,
    mut received: UnboundedReceiver<Event>,
) -> Response {
    let call_prefix = format!("call_{}", reply.id);
    let (tx, rx) = tokio::sync::mpsc::unbounded_channel::<Result<SseEvent, Infallible>>();
    tokio::spawn(async move {
        let mut state = SseState {
            parser: Qwen4StreamParser::new(starts_in_think, tools, call_prefix),
            cached_tokens: 0,
            saw_tool_calls: false,
        };
        if tx
            .send(Ok(sse_data(chunk_json(
                reply,
                json!({"role": "assistant", "content": ""}),
                None,
            ))))
            .is_err()
        {
            return;
        }
        loop {
            let event = tokio::select! {
                _ = tx.closed() => return,
                event = received.recv() => event,
            };
            match event {
                Some(Event::Cached(cached)) => state.cached_tokens = cached,
                Some(Event::Piece(piece)) => {
                    for ev in state.parser.push(&piece) {
                        if matches!(ev, StreamEvent::ToolCallStart { .. }) {
                            state.saw_tool_calls = true;
                        }
                        if tx
                            .send(Ok(sse_data(chunk_json(
                                reply,
                                stream_event_delta(ev),
                                None,
                            ))))
                            .is_err()
                        {
                            return;
                        }
                    }
                }
                Some(Event::Done(answer)) => {
                    for ev in state.parser.finish() {
                        if matches!(ev, StreamEvent::ToolCallStart { .. }) {
                            state.saw_tool_calls = true;
                        }
                        if tx
                            .send(Ok(sse_data(chunk_json(
                                reply,
                                stream_event_delta(ev),
                                None,
                            ))))
                            .is_err()
                        {
                            return;
                        }
                    }
                    let reason = if state.saw_tool_calls && answer.finish == Finish::Stop {
                        "tool_calls"
                    } else {
                        finish_name(&answer.finish)
                    };
                    let mut chunk = chunk_json(reply, json!({}), Some(reason));
                    if include_usage {
                        chunk["usage"] =
                            usage_json(prompt_tokens, answer.new_tokens, state.cached_tokens);
                    }
                    if tx.send(Ok(sse_data(chunk))).is_err() {
                        return;
                    }
                    let _ = tx.send(Ok(SseEvent::default().data("[DONE]")));
                    break;
                }
                None => break,
            }
        }
    });
    Sse::new(UnboundedReceiverStream::new(rx))
        .keep_alive(KeepAlive::new().interval(Duration::from_secs(2)))
        .into_response()
}

fn sse_data(chunk: Value) -> SseEvent {
    SseEvent::default().data(chunk.to_string())
}

fn stream_event_delta(event: StreamEvent) -> Value {
    match event {
        StreamEvent::Content(text) => json!({"content": text}),
        StreamEvent::Reasoning(text) => json!({"reasoning_content": text}),
        StreamEvent::ToolCallStart { index, id, name } => json!({
            "tool_calls": [{
                "index": index,
                "id": id,
                "type": "function",
                "function": {"name": name, "arguments": ""}
            }]
        }),
        StreamEvent::ToolCallArgs { index, arguments } => json!({
            "tool_calls": [{
                "index": index,
                "function": {"arguments": arguments}
            }]
        }),
    }
}

impl Reply {
    fn chat_id(self) -> String {
        format!("chatcmpl-{}", self.id)
    }
}

fn usage_json(prompt_tokens: usize, completion_tokens: usize, cached_tokens: usize) -> Value {
    let mut usage = json!({
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens
    });
    if cached_tokens > 0 {
        usage["prompt_tokens_details"] = json!({"cached_tokens": cached_tokens});
    }
    usage
}

fn completion_json(
    reply: Reply,
    prompt_tokens: usize,
    cached_tokens: usize,
    raw_text: &str,
    starts_in_think: bool,
    tools: &[ToolDef],
    answer: &Answer,
) -> Value {
    let call_prefix = format!("call_{}", reply.id);
    let (content, reasoning, calls) =
        parse_full_response(raw_text, starts_in_think, tools, &call_prefix);
    let mut message = json!({
        "role": "assistant",
        "content": content,
    });
    if let Some(text) = reasoning {
        message["reasoning_content"] = json!(text);
    }
    let has_calls = !calls.is_empty();
    if has_calls {
        message["tool_calls"] = json!(calls);
    }
    let finish_reason = if has_calls && answer.finish == Finish::Stop {
        "tool_calls"
    } else {
        finish_name(&answer.finish)
    };
    json!({
        "id": reply.chat_id(),
        "object": "chat.completion",
        "created": reply.created,
        "model": MODEL_NAME,
        "choices": [{
            "index": 0,
            "message": message,
            "finish_reason": finish_reason
        }],
        "usage": usage_json(prompt_tokens, answer.new_tokens, cached_tokens)
    })
}

fn chunk_json(reply: Reply, delta: Value, finish_reason: Option<&str>) -> Value {
    json!({
        "id": reply.chat_id(),
        "object": "chat.completion.chunk",
        "created": reply.created,
        "model": MODEL_NAME,
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}]
    })
}

fn finish_name(finish: &Finish) -> &'static str {
    match finish {
        Finish::Stop => "stop",
        Finish::Length => "length",
    }
}

fn error_response(status: StatusCode, kind: &str, message: &str) -> Response {
    (
        status,
        Json(json!({"error": {"message": message, "type": kind}})),
    )
        .into_response()
}

fn refuse(id: u64, message: String) -> Response {
    eprintln!("request {id}: refused: {message:?}");
    error_response(StatusCode::BAD_REQUEST, "invalid_request_error", &message)
}

fn model_stopped() -> Response {
    error_response(
        StatusCode::INTERNAL_SERVER_ERROR,
        "server_error",
        "the model stopped",
    )
}

fn now_seconds() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("the clock is after 1970")
        .as_secs()
}

fn on_progress(
    job_id: u64,
    events: &UnboundedSender<Event>,
    queued: &AtomicUsize,
    paused: &AtomicBool,
    progress: Progress,
) -> bool {
    match progress {
        Progress::Read { done, total } => {
            eprintln!("request {job_id}: reading the question: {done} of {total} tokens");
            if events.is_closed() {
                return false;
            }
            if done < total && queued.load(Ordering::SeqCst) > 0 {
                paused.store(true, Ordering::SeqCst);
                return false;
            }
            true
        }
        Progress::Token { .. } => !events.is_closed(),
        Progress::Piece(piece) => events.send(Event::Piece(piece.to_string())).is_ok(),
    }
}

fn run_job(job: Job, respond: impl FnOnce(&Job) -> Option<Answer>) -> Option<Job> {
    let started = Instant::now();
    let answered = match job.events.is_closed() {
        true => None,
        false => {
            job.paused.store(false, Ordering::SeqCst);
            respond(&job)
        }
    };
    match answered {
        Some(answer) => {
            finish_job(job, answer, started);
            None
        }
        None if job.paused.load(Ordering::SeqCst) && !job.events.is_closed() => {
            eprintln!("request {}: paused for a waiting request", job.id);
            Some(job)
        }
        None => {
            eprintln!("request {}: the client left", job.id);
            None
        }
    }
}

fn drafts_to_check(words: &[String]) -> Result<usize, String> {
    match command_of(words) {
        Ok(line) if line.words.is_empty() => Ok(line.drafts),
        Ok(_) => Err(USAGE.to_string()),
        Err(reason) => Err(reason),
    }
}

fn answer_job(full: &Tokenizer, engine: &mut GpuEngine<'_>, job: &Job) -> Option<Answer> {
    let mut show =
        |progress: Progress| on_progress(job.id, &job.events, &job.queued, &job.paused, progress);
    match answer_with(
        full,
        &job.ids,
        job.max_tokens,
        job.static_prefix_len,
        &job.sample,
        engine,
        &mut show,
    ) {
        Some((answer, cached)) => {
            if cached > 0 {
                eprintln!(
                    "request {}: cache hit {} of {} tokens",
                    job.id,
                    cached,
                    job.ids.len()
                );
                let _ = job.events.send(Event::Cached(cached));
            }
            Some(answer)
        }
        None => None,
    }
}

fn finish_job(job: Job, answer: Answer, started: Instant) {
    let summary = format!(
        "request {}: done, {} new tokens, {}/{} drafts, {}, {:.1} s",
        job.id,
        answer.new_tokens,
        answer.accepted,
        answer.drafted,
        finish_name(&answer.finish),
        started.elapsed().as_secs_f64()
    );
    match job.events.send(Event::Done(answer)) {
        Ok(()) => eprintln!("{summary}"),
        Err(_) => eprintln!("request {}: the client left", job.id),
    }
}

fn serve(listener: TcpListener, app: Arc<App>) {
    let runtime = Builder::new_multi_thread()
        .enable_all()
        .build()
        .expect("start the server runtime");
    runtime.block_on(async {
        listener
            .set_nonblocking(true)
            .expect("make the listener non-blocking");
        let listener =
            tokio::net::TcpListener::from_std(listener).expect("hand the listener to tokio");
        axum::serve(listener, router(app))
            .await
            .expect("serve requests");
    });
}

fn prefix_cache_path() -> Option<std::path::PathBuf> {
    if let Some(path) = std::env::var_os("LOCAL_LLM_PREFIX_CACHE") {
        let p = std::path::PathBuf::from(path);
        return (!p.as_os_str().is_empty()).then_some(p);
    }
    std::env::var_os("HOME")
        .map(|h| std::path::PathBuf::from(h).join(".cache/local-llm/static-prefix.ckpt"))
}

fn session_cache_path() -> Option<std::path::PathBuf> {
    if let Some(path) = std::env::var_os("LOCAL_LLM_SESSION_CACHE") {
        let p = std::path::PathBuf::from(path);
        return (!p.as_os_str().is_empty()).then_some(p);
    }
    std::env::var_os("HOME")
        .map(|h| std::path::PathBuf::from(h).join(".cache/local-llm/session-kv.ckpt"))
}

fn load_disk_checkpoint(
    path: &Option<std::path::PathBuf>,
    label: &str,
    tag: &str,
) -> Option<local_llm::gpu::model::PrefixCheckpoint> {
    let p = match path.as_ref() {
        Some(p) if p.exists() => p,
        _ => return None,
    };
    match local_llm::gpu::model::PrefixCheckpoint::load_from_path(p, tag) {
        Ok(ckpt) => {
            eprintln!(
                "loaded {label} cache: {} tokens ({})",
                ckpt.tokens.len(),
                p.display()
            );
            Some(ckpt)
        }
        Err(err) => {
            eprintln!("{label} cache skipped: {err}");
            None
        }
    }
}

struct SaveJob {
    path: std::path::PathBuf,
    label: &'static str,
    tag: String,
    tokens: usize,
    ckpt: local_llm::gpu::model::PrefixCheckpoint,
}

struct DiskWriter {
    state: Arc<(Mutex<VecDeque<SaveJob>>, Condvar)>,
}

impl DiskWriter {
    fn start(stream: Arc<cuda_core::Stream>) -> DiskWriter {
        let state = Arc::new((Mutex::new(VecDeque::<SaveJob>::new()), Condvar::new()));
        let worker = Arc::clone(&state);
        thread::spawn(move || {
            loop {
                let job = {
                    let (lock, cond) = &*worker;
                    let mut queue = lock.lock().expect("lock the save queue");
                    while queue.is_empty() {
                        queue = cond.wait(queue).expect("wait for a save");
                    }
                    queue.pop_front().expect("a queued save")
                };
                let bytes = match job.ckpt.to_bytes(&job.tag, &stream) {
                    Ok(bytes) => bytes,
                    Err(err) => {
                        eprintln!("{} cache encode failed: {err}", job.label);
                        continue;
                    }
                };
                match write_checkpoint_bytes(&job.path, &bytes) {
                    Ok(()) => eprintln!(
                        "saved {} cache: {} tokens ({})",
                        job.label,
                        job.tokens,
                        job.path.display()
                    ),
                    Err(err) => eprintln!("{} cache save failed: {err}", job.label),
                }
            }
        });
        DiskWriter { state }
    }

    fn queue(&self, job: SaveJob) {
        let (lock, cond) = &*self.state;
        let mut queue = lock.lock().expect("lock the save queue");
        if let Some(pending) = queue.iter_mut().find(|pending| pending.path == job.path) {
            *pending = job;
        } else {
            queue.push_back(job);
        }
        cond.notify_one();
    }
}

fn write_checkpoint_bytes(path: &std::path::Path, bytes: &[u8]) -> Result<(), String> {
    use std::io::Write;
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| format!("create cache dir: {e}"))?;
    }
    let tmp = path.with_extension("ckpt.tmp");
    let mut file = std::fs::File::create(&tmp).map_err(|e| format!("create {tmp:?}: {e}"))?;
    file.write_all(bytes)
        .map_err(|e| format!("write {tmp:?}: {e}"))?;
    file.flush().map_err(|e| format!("flush cache: {e}"))?;
    drop(file);
    std::fs::rename(&tmp, path).map_err(|e| format!("rename {tmp:?} -> {path:?}: {e}"))
}

fn sync_disk_checkpoint(
    path: &Option<std::path::PathBuf>,
    label: &'static str,
    tag: &str,
    ckpt: Option<&local_llm::gpu::model::PrefixCheckpoint>,
    saved_ptr: &mut usize,
    saved_len: &mut usize,
    writer: &DiskWriter,
) {
    let (p, c) = match (path.as_ref(), ckpt) {
        (Some(p), Some(c)) => (p, c),
        _ => return,
    };
    let ptr = std::ptr::from_ref(c) as usize;
    let len = c.tokens.len();
    if ptr != *saved_ptr || len != *saved_len {
        *saved_ptr = ptr;
        *saved_len = len;
        writer.queue(SaveJob {
            path: p.clone(),
            label,
            tag: tag.to_string(),
            tokens: len,
            ckpt: c.clone(),
        });
    }
}

fn main() {
    let words: Vec<String> = std::env::args().skip(1).collect();
    let drafts = match drafts_to_check(&words) {
        Ok(drafts) => drafts,
        Err(reason) => {
            eprintln!("{reason}");
            std::process::exit(1);
        }
    };
    let address = SocketAddr::from((ADDRESS, PORT));
    let listener = match TcpListener::bind(address) {
        Ok(listener) => listener,
        Err(reason) => panic!("listen on {address}: {reason}"),
    };
    eprintln!("opening the model");
    let Tokenizers { plain, full } = load_tokenizers();
    let model = open_model().expect("open our model");
    let cache_tag = model.cache_tag();
    let cache_path = prefix_cache_path();
    let session_path = session_cache_path();
    let (queue, jobs) = mpsc::channel();
    let queued = Arc::new(AtomicUsize::new(0));
    let app = Arc::new(App {
        plain,
        queue,
        last_id: AtomicU64::new(0),
        queued: Arc::clone(&queued),
    });
    let mut engine = GpuEngine::with_drafts(&model, drafts);
    if let Some(ckpt) = load_disk_checkpoint(&cache_path, "prefix", &cache_tag) {
        engine.set_static_checkpoint(ckpt);
    }
    if let Some(ckpt) = load_disk_checkpoint(&session_path, "session", &cache_tag) {
        engine.add_session_checkpoint(ckpt);
    }
    eprintln!("ready: http://{address}/v1");
    let server = thread::spawn(move || serve(listener, app));
    let mut saved_ckpt_ptr = engine
        .static_checkpoint()
        .map_or(0usize, |c| std::ptr::from_ref(c) as usize);
    let mut saved_ckpt_len = engine.static_checkpoint().map_or(0, |c| c.tokens.len());
    let mut saved_sess_ptr = engine
        .latest_session_checkpoint()
        .map_or(0usize, |c| std::ptr::from_ref(c) as usize);
    let mut saved_sess_len = engine
        .latest_session_checkpoint()
        .map_or(0, |c| c.tokens.len());
    let save_stream = engine
        .checkpoint_stream()
        .expect("create the checkpoint stream");
    let writer = DiskWriter::start(save_stream);
    let mut fresh: VecDeque<Job> = VecDeque::new();
    let mut waiting: VecDeque<Job> = VecDeque::new();
    loop {
        while let Ok(new_job) = jobs.try_recv() {
            new_job.queued.fetch_sub(1, Ordering::SeqCst);
            fresh.push_back(new_job);
        }
        let job = match fresh.pop_front().or_else(|| waiting.pop_front()) {
            Some(job) => job,
            None => match jobs.recv() {
                Ok(job) => {
                    job.queued.fetch_sub(1, Ordering::SeqCst);
                    job
                }
                Err(_) => break,
            },
        };
        if let Some(paused) = run_job(job, |job| answer_job(&full, &mut engine, job)) {
            engine.save_live_checkpoint();
            waiting.push_back(paused);
        } else if waiting.is_empty() {
            engine.unprotect_kv_checkpoints();
        }
        sync_disk_checkpoint(
            &cache_path,
            "prefix",
            &cache_tag,
            engine.static_checkpoint(),
            &mut saved_ckpt_ptr,
            &mut saved_ckpt_len,
            &writer,
        );
        sync_disk_checkpoint(
            &session_path,
            "session",
            &cache_tag,
            engine.latest_session_checkpoint(),
            &mut saved_sess_ptr,
            &mut saved_sess_len,
            &writer,
        );
    }
    server.join().expect("the server thread stopped");
}

#[cfg(test)]
mod tests {
    use super::{
        App, BODY_LIMIT_BYTES, Event, Job, Reply, drafts_to_check, on_progress, parse_request,
        router, run_job, streamed_answer,
    };
    use axum::Router;
    use axum::body::Body;
    use axum::http::{HeaderMap, Request, StatusCode, header};
    use http_body_util::BodyExt;
    use local_llm::answer::{Answer, Finish, Progress};
    use local_llm::chat::load_tokenizers;
    use serde_json::{Value, json};
    use std::future::Future;
    use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
    use std::sync::{Arc, mpsc};
    use std::thread;
    use std::time::Duration;
    use tower::ServiceExt;

    const FRANCE: &str = r#"{"messages":[{"role":"user","content":"Reply with one word: what is the capital of France?"}],"max_tokens":1}"#;
    const SAFE_HEADERS: [(&str, &str); 6] = [
        (
            "content-security-policy",
            "default-src 'none'; frame-ancestors 'none'",
        ),
        ("x-content-type-options", "nosniff"),
        ("referrer-policy", "strict-origin-when-cross-origin"),
        ("cross-origin-opener-policy", "same-origin"),
        ("cross-origin-resource-policy", "same-origin"),
        (
            "permissions-policy",
            "camera=(), microphone=(), geolocation=()",
        ),
    ];

    fn run<F: Future>(future: F) -> F::Output {
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("build the test runtime")
            .block_on(future)
    }

    fn app(queue: mpsc::Sender<Job>) -> Arc<App> {
        Arc::new(App {
            plain: load_tokenizers().plain,
            queue,
            last_id: AtomicU64::new(0),
            queued: Arc::new(AtomicUsize::new(0)),
        })
    }

    fn job_with(events: tokio::sync::mpsc::UnboundedSender<Event>) -> Job {
        Job {
            id: 1,
            ids: vec![1],
            static_prefix_len: None,
            max_tokens: None,
            sample: local_llm::answer::SampleOptions::default(),
            queued: Arc::new(AtomicUsize::new(0)),
            paused: AtomicBool::new(false),
            events,
        }
    }

    fn chat_request(body: &str) -> Request<Body> {
        Request::post("/v1/chat/completions")
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(body.to_string()))
            .expect("build the request")
    }

    fn get(uri: &str) -> Request<Body> {
        Request::get(uri)
            .body(Body::empty())
            .expect("build the request")
    }

    async fn send(router: Router, request: Request<Body>) -> (StatusCode, HeaderMap, String) {
        let response = router.oneshot(request).await.expect("the router answers");
        let (parts, body) = response.into_parts();
        let bytes = body.collect().await.expect("read the answer").to_bytes();
        let text = String::from_utf8(bytes.to_vec()).expect("the answer is text");
        (parts.status, parts.headers, text)
    }

    fn fake_model(
        jobs: mpsc::Receiver<Job>,
        pieces: &'static [&'static str],
        finish: Finish,
        new_tokens: usize,
    ) {
        thread::spawn(move || {
            let job = jobs.recv().expect("a job arrives");
            for piece in pieces {
                job.events
                    .send(Event::Piece(piece.to_string()))
                    .expect("the reply is open");
            }
            job.events
                .send(Event::Done(Answer {
                    finish,
                    new_tokens,
                    drafted: 0,
                    accepted: 0,
                }))
                .expect("the reply is open");
        });
    }

    fn without_created(value: &mut Value) {
        let created = value.as_object_mut().expect("an object").remove("created");
        assert!(
            matches!(created, Some(Value::Number(_))),
            "created is a number of seconds"
        );
    }

    fn chunk(delta: Value, finish_reason: Value) -> Value {
        json!({
            "id": "chatcmpl-1",
            "object": "chat.completion.chunk",
            "model": "qwen4-35b-a3b-ours",
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}]
        })
    }

    #[test]
    fn a_whole_answer_has_the_openai_shape() {
        let (queue, jobs) = mpsc::channel();
        fake_model(jobs, &["Paris"], Finish::Length, 1);
        let (status, _, text) = run(send(router(app(queue)), chat_request(FRANCE)));
        assert_eq!(status, StatusCode::OK);
        let mut value: Value = serde_json::from_str(&text).expect("the answer is JSON");
        without_created(&mut value);
        assert_eq!(
            value,
            json!({
                "id": "chatcmpl-1",
                "object": "chat.completion",
                "model": "qwen4-35b-a3b-ours",
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": "Paris"},
                    "finish_reason": "length"
                }],
                "usage": {"prompt_tokens": 35, "completion_tokens": 1, "total_tokens": 36}
            })
        );
    }

    #[test]
    fn a_streamed_answer_is_chunks_then_done() {
        let (queue, jobs) = mpsc::channel();
        fake_model(jobs, &["Pa", "ris"], Finish::Stop, 2);
        let body = r#"{"messages":[{"role":"user","content":"Capital of France?"}],"stream":true}"#;
        let (status, _, text) = run(send(router(app(queue)), chat_request(body)));
        assert_eq!(status, StatusCode::OK);
        let lines: Vec<&str> = text
            .lines()
            .filter_map(|line| line.strip_prefix("data: "))
            .collect();
        assert_eq!(lines.last(), Some(&"[DONE]"));
        let mut chunks: Vec<Value> = lines[..lines.len() - 1]
            .iter()
            .map(|line| serde_json::from_str(line).expect("each chunk is JSON"))
            .collect();
        for chunk in &mut chunks {
            without_created(chunk);
        }
        assert_eq!(
            chunks,
            [
                chunk(json!({"role": "assistant", "content": ""}), Value::Null),
                chunk(json!({"content": "Pa"}), Value::Null),
                chunk(json!({"content": "ris"}), Value::Null),
                chunk(json!({}), json!("stop")),
            ]
        );
    }

    #[test]
    fn a_streamed_answer_with_include_usage_reports_usage_on_the_final_chunk() {
        let (queue, jobs) = mpsc::channel();
        fake_model(jobs, &["Pa", "ris"], Finish::Stop, 2);
        let body = r#"{"messages":[{"role":"user","content":"Capital of France?"}],"stream":true,"stream_options":{"include_usage":true}}"#;
        let (status, _, text) = run(send(router(app(queue)), chat_request(body)));
        assert_eq!(status, StatusCode::OK);
        let lines: Vec<&str> = text
            .lines()
            .filter_map(|line| line.strip_prefix("data: "))
            .collect();
        assert_eq!(lines.last(), Some(&"[DONE]"));
        let last_chunk: Value =
            serde_json::from_str(lines[lines.len() - 2]).expect("final chunk is JSON");
        assert_eq!(last_chunk["choices"][0]["finish_reason"], "stop");
        assert_eq!(last_chunk["usage"]["completion_tokens"], 2);
        assert!(
            last_chunk["usage"]["prompt_tokens"]
                .as_u64()
                .expect("prompt_tokens")
                > 0
        );
    }

    #[test]
    fn a_refused_request_gets_the_error_body_and_never_reaches_the_model() {
        let (queue, jobs) = mpsc::channel();
        let server = router(app(queue));
        let limit_text = format!("the limit is {}", local_llm::cpu::model::CONTEXT_LIMIT);
        let rows = [
            (
                json!({"messages": [{"role": "critic", "content": "x"}]}),
                "role critic is not supported".to_string(),
            ),
            (
                json!({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 0}),
                "max_tokens must be a whole number of 1 or more, got 0".to_string(),
            ),
        ];
        let too_long_msg =
            local_llm::chat::too_long("the prompt", local_llm::cpu::model::CONTEXT_LIMIT + 1)
                .expect("over-limit ids are refused");
        assert!(too_long_msg.contains(&limit_text), "{too_long_msg}");
        for (body, want) in rows {
            let (status, _, text) = run(send(server.clone(), chat_request(&body.to_string())));
            assert_eq!(status, StatusCode::BAD_REQUEST);
            let error: Value = serde_json::from_str(&text).expect("the error is JSON");
            assert_eq!(error["error"]["type"], "invalid_request_error");
            let message = error["error"]["message"].as_str().expect("a message");
            assert!(message.contains(&want), "{message}");
            assert!(jobs.try_recv().is_err(), "the model got a job for {body}");
        }
    }

    #[test]
    fn a_body_over_1_mb_is_413_and_a_body_that_is_not_json_is_refused() {
        let (queue, _jobs) = mpsc::channel();
        let big = format!(
            r#"{{"messages":[{{"role":"user","content":"{}"}}]}}"#,
            "a".repeat(BODY_LIMIT_BYTES)
        );
        let server = router(app(queue));
        let (status, _, _) = run(send(server.clone(), chat_request(&big)));
        assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE);
        let (status, _, _) = run(send(server, chat_request("not json")));
        assert_eq!(status, StatusCode::BAD_REQUEST);
    }

    #[test]
    fn a_dropped_stream_releases_the_job_receiver_while_prefilling() {
        run(async {
            let (events, received) = tokio::sync::mpsc::unbounded_channel();
            let reply = Reply { id: 1, created: 0 };
            let response = streamed_answer(reply, 1, false, false, Vec::new(), received);
            drop(response);
            for _ in 0..100 {
                if events.is_closed() {
                    return;
                }
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
            panic!("the job's event receiver stays open after the stream is dropped");
        });
    }

    #[test]
    fn a_dropped_reply_stops_the_run() {
        let (events, mut received) = tokio::sync::mpsc::unbounded_channel();
        let queued = AtomicUsize::new(0);
        let paused = AtomicBool::new(false);
        assert!(on_progress(
            1,
            &events,
            &queued,
            &paused,
            Progress::Piece("Paris")
        ));
        assert!(matches!(received.try_recv(), Ok(Event::Piece(text)) if text == "Paris"));
        assert!(on_progress(
            1,
            &events,
            &queued,
            &paused,
            Progress::Token { count: 1 }
        ));
        drop(received);
        assert!(!on_progress(
            1,
            &events,
            &queued,
            &paused,
            Progress::Read { done: 1, total: 2 }
        ));
        assert!(!on_progress(
            1,
            &events,
            &queued,
            &paused,
            Progress::Token { count: 1 }
        ));
        assert!(!on_progress(
            1,
            &events,
            &queued,
            &paused,
            Progress::Piece("Paris")
        ));
    }

    #[test]
    fn a_prefill_pauses_when_another_job_is_queued_and_keeps_its_job() {
        let (events, _received) = tokio::sync::mpsc::unbounded_channel();
        let queued = AtomicUsize::new(1);
        let paused = AtomicBool::new(false);
        assert!(!on_progress(
            1,
            &events,
            &queued,
            &paused,
            Progress::Read {
                done: 3072,
                total: 9_000
            }
        ));
        assert!(paused.load(Ordering::SeqCst));
        assert!(on_progress(
            1,
            &events,
            &queued,
            &AtomicBool::new(false),
            Progress::Read {
                done: 9000,
                total: 9000
            }
        ));
        let job = job_with(events);
        let kept = run_job(job, |job| {
            job.paused.store(true, Ordering::SeqCst);
            None
        })
        .expect("a paused job returns to the queue");
        assert_eq!(kept.id, 1);
    }

    #[test]
    fn a_job_whose_client_left_is_not_run() {
        let (events, received) = tokio::sync::mpsc::unbounded_channel();
        drop(received);
        let job = job_with(events);
        let mut ran = false;
        let kept = run_job(job, |_| {
            ran = true;
            None
        });
        assert!(!ran);
        assert!(kept.is_none());
    }

    #[test]
    fn every_answer_carries_the_headers_and_no_cors() {
        let (queue, _jobs) = mpsc::channel();
        let server = router(app(queue));
        let rows = [
            get("/v1/models"),
            chat_request(r#"{"messages":[{"role":"critic","content":"x"}]}"#),
            get("/nowhere"),
        ];
        for request in rows {
            let (_, headers, _) = run(send(server.clone(), request));
            for (name, value) in SAFE_HEADERS {
                assert_eq!(headers[name], value, "{name}");
            }
            assert!(headers.get("access-control-allow-origin").is_none());
        }
    }

    #[test]
    fn the_model_list_has_the_one_model() {
        let (queue, _jobs) = mpsc::channel();
        let (status, _, text) = run(send(router(app(queue)), get("/v1/models")));
        assert_eq!(status, StatusCode::OK);
        let mut list: Value = serde_json::from_str(&text).expect("the list is JSON");
        without_created(&mut list["data"][0]);
        assert_eq!(
            list,
            json!({
                "object": "list",
                "data": [{"id": "qwen4-35b-a3b-ours", "object": "model", "owned_by": "local"}]
            })
        );
    }

    #[test]
    fn a_request_is_parsed_or_refused_with_its_reason() {
        let rows: Vec<(Value, Result<Option<usize>, &str>)> = vec![
            (json!([1]), Err("invalid type")),
            (json!({"stream": true}), Err("missing field `messages`")),
            (json!({"messages": "hi"}), Err("invalid type")),
            (json!({"messages": []}), Err("messages is empty")),
            (
                json!({"messages": [{"role": "user", "content": "Hi"}], "stream": "yes"}),
                Err("invalid type"),
            ),
            (
                json!({"messages": [{"role": "user", "content": "Hi"}], "max_tokens": "5"}),
                Err("invalid type"),
            ),
            (
                json!({"messages": [{"role": "tool", "content": "x"}]}),
                Ok(None),
            ),
            (
                json!({"messages": [{"role": "critic", "content": "x"}]}),
                Err("role critic is not supported"),
            ),
            (
                json!({"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "x"}}]}]}),
                Err("image_url is not supported"),
            ),
            (
                json!({"messages": [{"role": "user", "content": [{"type": "text"}]}]}),
                Err("a text part has no text"),
            ),
            (json!({"messages": [{"role": "user"}]}), Ok(None)),
            (
                json!({"messages": [{"role": "user", "content": null}]}),
                Ok(None),
            ),
            (
                json!({"messages": [{"role": "system", "content": "x"}]}),
                Ok(None),
            ),
            (
                json!({"messages": [{"role": "assistant", "content": "x"}]}),
                Ok(None),
            ),
            (
                json!({"messages": [{"role": "developer", "content": "x"}]}),
                Ok(None),
            ),
            (
                json!({"messages": [{"role": "user", "content": "Hi"}], "max_tokens": null}),
                Ok(None),
            ),
            (
                json!({"messages": [{"role": "user", "content": "Hi"}], "max_tokens": 1}),
                Ok(Some(1)),
            ),
            (
                json!({"messages": [{"role": "user", "content": "Hi"}], "max_completion_tokens": 3, "max_tokens": 7}),
                Ok(Some(3)),
            ),
            (
                json!({"messages": [{"role": "user", "content": "Hi"}], "max_completion_tokens": null, "max_tokens": 4}),
                Ok(Some(4)),
            ),
            (
                json!({"messages": [{"role": "user", "content": "Hi"}], "max_completion_tokens": 0}),
                Err("max_completion_tokens must be a whole number of 1 or more, got 0"),
            ),
            (
                json!({"messages": [{"role": "user", "content": "Hi"}], "max_tokens": -1}),
                Err("max_tokens must be a whole number of 1 or more, got -1"),
            ),
            (
                json!({"messages": [{"role": "user", "content": "Hi"}], "max_tokens": 1.5}),
                Err("max_tokens must be a whole number of 1 or more, got 1.5"),
            ),
            (
                json!({"messages": [{"role": "user", "content": [{"type": "text", "text": "Hel"}, {"type": "text", "text": "lo"}]}]}),
                Ok(None),
            ),
        ];
        for (body, want) in rows {
            let got = parse_request(body.clone()).map(|parsed| parsed.max_tokens);
            match want {
                Ok(limit) => assert_eq!(got, Ok(limit), "{body}"),
                Err(reason) => assert!(
                    matches!(&got, Err(text) if text.contains(reason)),
                    "{body} gave {got:?}"
                ),
            }
        }
        let developer = parse_request(json!({"messages": [{"role": "developer", "content": "x"}]}))
            .expect("developer is a turn");
        assert_eq!(developer.turns[0].role, "system");
        let parts = parse_request(json!({"messages": [{"role": "user", "content": [
            {"type": "text", "text": "Hel"}, {"type": "text", "text": "lo"}]}]}))
        .expect("text parts are a turn");
        assert_eq!(parts.turns[0].content, "Hello");
    }

    fn words_of(words: &[&str]) -> Vec<String> {
        words.iter().map(|word| word.to_string()).collect()
    }

    #[test]
    fn serve_takes_the_draft_flag_and_no_other_word() {
        assert_eq!(drafts_to_check(&words_of(&[])), Ok(7));
        assert_eq!(drafts_to_check(&words_of(&["--draft", "3"])), Ok(3));
        assert_eq!(
            drafts_to_check(&words_of(&["--draft", "8"])),
            Err("--draft must be a whole number from 0 to 7, got \"8\"".to_string())
        );
        let usage = "usage: serve [--draft N]";
        let other_words: [&[&str]; 3] = [&["hello"], &["--draft", "3", "hello"], &["--draft=3"]];
        for words in other_words {
            assert_eq!(drafts_to_check(&words_of(words)), Err(usage.to_string()));
        }
    }

    #[test]
    fn openai_tools_thinking_cached_tokens_and_health_work() {
        let (queue, jobs) = mpsc::channel();
        let server = router(app(queue));
        for path in [
            "/health",
            "/health/liveliness",
            "/health/readiness",
            "/models",
        ] {
            let (status, _, _) = run(send(server.clone(), get(path)));
            assert_eq!(status, StatusCode::OK, "path {path}");
        }
        thread::spawn(move || {
            let job = jobs.recv().expect("job");
            assert!(job.static_prefix_len.is_some());
            job.events.send(Event::Cached(42)).expect("cached");
            job.events
                .send(Event::Piece("thinking step</think>\nRunning:\n<tool_call>\n<function=bash>\n<parameter=command>\necho hi\n</parameter>\n</function>\n</tool_call>".to_owned()))
                .expect("piece");
            job.events
                .send(Event::Done(Answer {
                    finish: Finish::Stop,
                    new_tokens: 15,
                    drafted: 0,
                    accepted: 0,
                }))
                .expect("done");
        });
        let req = json!({
            "model": "qwen4-35b-a3b-ours",
            "reasoning_effort": "low",
            "stream": true,
            "stream_options": {"include_usage": true},
            "tools": [{
                "type": "function",
                "function": {
                    "name": "bash",
                    "parameters": {"type": "object", "properties": {"command": {"type": "string"}}}
                }
            }],
            "messages": [
                {"role": "system", "content": "You are helpful."},
                {"role": "user", "content": "Run echo hi"},
                {"role": "assistant", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "bash", "arguments": "{\"command\":\"pwd\"}"}}]},
                {"role": "tool", "tool_call_id": "c1", "content": "/tmp"},
                {"role": "user", "content": "Now echo hi"}
            ]
        });
        let (status, _, text) = run(send(server, chat_request(&req.to_string())));
        assert_eq!(status, StatusCode::OK);
        assert!(text.contains("\"reasoning_content\":\"thinking step\""));
        assert!(text.contains("\"finish_reason\":\"tool_calls\""));
        assert!(text.contains("\"cached_tokens\":42"));
        assert!(text.contains("\"name\":\"bash\""));
    }

    #[test]
    fn penalties_are_validated_and_parsed() {
        let body = json!({
            "messages": [{"role": "user", "content": "Hi"}],
            "presence_penalty": 0.5,
            "frequency_penalty": 0.25
        });
        let parsed = parse_request(body).expect("valid request");
        assert_eq!(parsed.sample.presence_penalty, 0.5);
        assert_eq!(parsed.sample.frequency_penalty, 0.25);
        for bad in [json!(-2.5), json!(2.5), json!("0.5")] {
            let body = json!({
                "messages": [{"role": "user", "content": "Hi"}],
                "presence_penalty": bad
            });
            assert!(parse_request(body).is_err());
        }
    }
}
