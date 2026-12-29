//! Zero-dependency OpenAI-compatible HTTP/1.1 & SSE inference server (`std::net`).
//!
//! Exposes a loaded `TransformerModel` + `Tokenizer` as a drop-in OpenAI provider:
//! - `GET  /health` (`/v1/health`) — liveness, canonical model ID, and active backend
//! - `GET  /v1/models` (`/models`, `/v1/models/{id}`) — OpenAI model discovery
//! - `POST /v1/chat/completions` (`/chat/completions`) — non-streaming JSON and SSE
//!   (`stream: true`, `text/event-stream`, `chat.completion.chunk` + `data: [DONE]`)
//! - `POST /v1/completions` (`/completions`) — non-streaming JSON and SSE raw completions
//!
//! Retains the `ModelKvCache` across requests and rewinds in `O(1)` via
//! `ModelKvCache::truncate` to the longest common token prefix (`min(lcp, prompt_len - 1)`),
//! skipping redundant prompt prefill across multi-turn agent conversations.

use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use cortex_grammar::{
    response_format as grammar_rf, tools as grammar_tools, Guide, Matcher, Node as GrammarNode,
    TokenIndex, ToolChoice, ToolDef, ToolGrammarSession, ToolStepOutcome, LOW_CONFIDENCE_THRESHOLD,
};

use crate::layers::kv_cache::ModelKvCache;
use crate::layers::model::TransformerModel;
use crate::layers::sampler::{Sampler, SamplerConfig};
use crate::tokenizer::{ChatTemplate, Tokenizer};

/// Maximum accepted HTTP request body size (16 MiB).
const MAX_HTTP_BODY_BYTES: usize = 16 * 1024 * 1024;

/// Maximum accepted HTTP header block lines.
const MAX_HTTP_HEADERS: usize = 128;

/// Interval between SSE `: keepalive\n\n` heartbeat comments during multi-second prompt prefills.
const SSE_PREFILL_KEEPALIVE_INTERVAL: Duration = Duration::from_secs(10);

/// Monotonic counter for unique `chatcmpl-*` / `cmpl-*` response IDs.
static REQUEST_SEQ: AtomicU64 = AtomicU64::new(1);

/// Configuration for the OpenAI-compatible HTTP server.
#[derive(Debug, Clone)]
pub struct ServerConfig {
    /// Canonical model ID reported by `/v1/models` (e.g. `"falcon3-7b-instruct-1.58bit"`).
    pub model_id: String,
    /// Maximum context window (`ModelKvCache` capacity).
    pub max_seq_len: usize,
    /// Default `max_tokens` when omitted by the client.
    pub default_max_tokens: usize,
    /// Optional Bearer API key; when `None`, any (or no) `Authorization` header is accepted.
    pub api_key: Option<String>,
    /// Force raw prompt formatting instead of auto-detected `ChatTemplate`.
    pub force_raw_template: bool,
    /// Model name hint from GGUF `general.name` for `ChatTemplate` detection.
    pub model_name_hint: Option<String>,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            model_id: "ternary-rs".to_string(),
            max_seq_len: 4096,
            default_max_tokens: 512,
            api_key: None,
            force_raw_template: false,
            model_name_hint: None,
        }
    }
}

struct EngineSession {
    model: TransformerModel,
    tokenizer: Tokenizer,
    token_index: Result<Arc<TokenIndex>, String>,
    cache: ModelKvCache,
    /// Exact token sequence currently stored in `cache[0..cache.seq_len()]`.
    cached_tokens: Vec<u32>,
    chat_template: ChatTemplate,
    backend_name: &'static str,
}

impl EngineSession {
    fn new(model: TransformerModel, tokenizer: Tokenizer, cfg: &ServerConfig) -> Self {
        let chat_template = if cfg.force_raw_template {
            ChatTemplate::Raw
        } else {
            tokenizer.detect_chat_template(
                cfg.model_name_hint
                    .as_deref()
                    .or(Some(cfg.model_id.as_str())),
            )
        };
        let backend_name = if model.is_gpu_resident() {
            "wgpu"
        } else {
            "cpu-simd"
        };
        let eos_ids = tokenizer.eos_token_ids().to_vec();
        let token_index = TokenIndex::from_vocab_bytes(tokenizer.vocab_size(), &eos_ids, |id| {
            tokenizer.decode_token_bytes(id, false)
        })
        .map(Arc::new)
        .map_err(|e| e.to_string());
        let cache = model.create_kv_cache(cfg.max_seq_len.max(16));
        Self {
            model,
            tokenizer,
            token_index,
            cache,
            cached_tokens: Vec::with_capacity(cfg.max_seq_len),
            chat_template,
            backend_name,
        }
    }

    /// Prefill `prompt_ids` using `O(1)` KV-cache prefix reuse and return `(last_logits, reused_prefix_len)`.
    fn prefill_with_prefix_reuse_and_progress(
        &mut self,
        prompt_ids: &[u32],
        on_progress: Option<&mut dyn FnMut(usize, usize)>,
    ) -> (Vec<f32>, usize) {
        assert!(!prompt_ids.is_empty(), "prompt_ids must not be empty");

        // Ensure cached_tokens matches actual KV cache length.
        if self.cached_tokens.len() != self.cache.seq_len() {
            self.cache.clear();
            self.cached_tokens.clear();
        }

        let common = self
            .cached_tokens
            .iter()
            .zip(prompt_ids.iter())
            .take_while(|(a, b)| a == b)
            .count();

        // Always forward at least the final prompt token so we compute fresh `last_logits`.
        let reuse_len = common.min(prompt_ids.len().saturating_sub(1));
        if reuse_len < self.cache.seq_len() {
            self.cache.truncate(reuse_len);
            self.cached_tokens.truncate(reuse_len);
        }

        let suffix = &prompt_ids[reuse_len..];
        let logits =
            self.model
                .forward_cached_last_with_progress(suffix, &mut self.cache, on_progress);
        self.cached_tokens.extend_from_slice(suffix);
        debug_assert_eq!(self.cached_tokens.len(), self.cache.seq_len());
        (logits, reuse_len)
    }
}

#[derive(Debug, Clone)]
struct ModelFileMetadata {
    trained_context_length: u32,
    weights_file: Option<String>,
    weights_sha256: Option<String>,
}

/// Shared server state across accepted HTTP connections.
pub struct OpenAiServer {
    session: Mutex<EngineSession>,
    chat_template: ChatTemplate,
    config: ServerConfig,
    created_unix: u64,
    started_at: Instant,
    model_meta: Mutex<ModelFileMetadata>,
}

impl OpenAiServer {
    /// Wrap a loaded `TransformerModel` and `Tokenizer` into a thread-safe OpenAI-compatible HTTP server.
    ///
    /// # Arguments
    /// * `model` - loaded transformer model (GPU-resident or CPU SIMD)
    /// * `tokenizer` - BPE tokenizer paired with `model`
    /// * `config` - server model ID, context window, default `max_tokens`, and optional API key
    pub fn new(model: TransformerModel, tokenizer: Tokenizer, config: ServerConfig) -> Arc<Self> {
        let created_unix = unix_timestamp_secs();
        let default_trained_ctx = config.max_seq_len as u32;
        let session = EngineSession::new(model, tokenizer, &config);
        let chat_template = session.chat_template;
        Arc::new(Self {
            session: Mutex::new(session),
            chat_template,
            config,
            created_unix,
            started_at: Instant::now(),
            model_meta: Mutex::new(ModelFileMetadata {
                trained_context_length: default_trained_ctx,
                weights_file: None,
                weights_sha256: None,
            }),
        })
    }

    /// Record GGUF file provenance (`trained_context_length`, `weights_file`, and `weights_sha256`)
    /// advertised on `GET /v1/models` for MultiSlice / `uni-graph` model tracking.
    ///
    /// # Arguments
    /// * `trained_context_length` - model's trained context length from `ModelConfig::context_length`
    /// * `weights_file` - optional GGUF filename or path
    /// * `weights_sha256` - optional lowercase hex SHA-256 digest of the GGUF file
    pub fn set_model_metadata(
        &self,
        trained_context_length: u32,
        weights_file: Option<String>,
        weights_sha256: Option<String>,
    ) {
        let mut meta = self.model_meta.lock().unwrap();
        meta.trained_context_length = trained_context_length;
        meta.weights_file = weights_file;
        meta.weights_sha256 = weights_sha256;
    }

    /// Compute the lowercase hexadecimal SHA-256 digest of a GGUF weights file on disk.
    ///
    /// # Arguments
    /// * `path` - filesystem path to hash
    ///
    /// # Returns
    /// 64-character lowercase hex SHA-256 string.
    ///
    /// # Errors
    /// Returns `std::io::Error` if the file cannot be opened or read.
    pub fn compute_file_sha256(path: &Path) -> io::Result<String> {
        crate::probe::sha256_file(path)
    }

    /// Execute a fast (`<100ms`), header-only hardware and GGUF fit probe (`schema_version: 1`)
    /// returning a single JSON document suitable for `bitnet-serve --probe-json`.
    ///
    /// # Arguments
    /// * `models_dir` - optional directory whose `.gguf` files should be scanned
    /// * `model_files` - optional slice of explicit `.gguf` file paths to scan
    ///
    /// # Returns
    /// Serialized JSON string matching the unified MultiSlice / Cortex `schema_version: 1` contract.
    pub fn probe_json(models_dir: Option<&Path>, model_files: &[PathBuf]) -> String {
        crate::probe::probe_json(models_dir, model_files)
    }

    /// Return the canonical model identifier advertised by `GET /v1/models`.
    pub fn model_id(&self) -> &str {
        &self.config.model_id
    }

    /// Return the active `ChatTemplate` used to format `/v1/chat/completions` conversations.
    pub fn chat_template(&self) -> ChatTemplate {
        self.chat_template
    }

    /// Run a blocking HTTP/1.1 accept loop on `listener` until an unrecoverable socket error occurs.
    ///
    /// # Arguments
    /// * `listener` - bound `TcpListener` accepting client connections
    ///
    /// # Errors
    /// Returns `std::io::Error` if `listener.incoming()` yields an accept failure.
    pub fn serve_blocking(self: &Arc<Self>, listener: TcpListener) -> io::Result<()> {
        for incoming in listener.incoming() {
            match incoming {
                Ok(stream) => {
                    let srv = Arc::clone(self);
                    thread::spawn(move || {
                        let _ = srv.handle_connection(stream);
                    });
                }
                Err(e) => return Err(e),
            }
        }
        Ok(())
    }

    /// Spawn the HTTP/1.1 accept loop on a background thread bound to `listener`, returning a `ServerHandle`.
    ///
    /// # Arguments
    /// * `listener` - bound `TcpListener` (may be bound to port `0` for an ephemeral port)
    ///
    /// # Errors
    /// Returns `std::io::Error` if reading `local_addr()` or configuring non-blocking accept mode fails.
    pub fn spawn(self: &Arc<Self>, listener: TcpListener) -> io::Result<ServerHandle> {
        let addr = listener.local_addr()?;
        listener.set_nonblocking(true)?;
        let stop = Arc::new(AtomicBool::new(false));
        let stop_flag = Arc::clone(&stop);
        let srv = Arc::clone(self);

        let join = thread::spawn(move || {
            while !stop_flag.load(Ordering::Relaxed) {
                match listener.accept() {
                    Ok((stream, _peer)) => {
                        let _ = stream.set_nonblocking(false);
                        let conn_srv = Arc::clone(&srv);
                        thread::spawn(move || {
                            let _ = conn_srv.handle_connection(stream);
                        });
                    }
                    Err(ref e) if e.kind() == io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(5));
                    }
                    Err(_) => break,
                }
            }
        });

        Ok(ServerHandle {
            addr,
            stop,
            join: Some(join),
        })
    }

    fn handle_connection(&self, stream: TcpStream) -> io::Result<()> {
        let _ = stream.set_nodelay(true);
        let _ = stream.set_read_timeout(Some(Duration::from_secs(120)));
        let mut reader = BufReader::new(stream.try_clone()?);
        let mut writer = stream;

        loop {
            let req = match read_http_request(&mut reader, &mut writer) {
                Ok(Some(r)) => r,
                Ok(None) => return Ok(()), // Clean EOF between keep-alive requests
                Err(err_msg) => {
                    let _ = write_json_error(
                        &mut writer,
                        400,
                        "Bad Request",
                        &err_msg,
                        "invalid_request_error",
                        true,
                    );
                    return Ok(());
                }
            };

            let close_after = req.wants_close();

            // CORS preflight
            if req.method.eq_ignore_ascii_case("OPTIONS") {
                write_empty_cors_response(&mut writer, close_after)?;
                if close_after {
                    return Ok(());
                }
                continue;
            }

            // Optional Bearer API key authentication
            if let Some(ref expected_key) = self.config.api_key {
                let authorized = req
                    .header("authorization")
                    .and_then(|v| {
                        v.strip_prefix("Bearer ")
                            .or_else(|| v.strip_prefix("bearer "))
                    })
                    .map(|k| k.trim() == expected_key)
                    .unwrap_or(false);
                if !authorized {
                    write_json_error(
                        &mut writer,
                        401,
                        "Unauthorized",
                        "Invalid or missing Bearer API key.",
                        "authentication_error",
                        close_after,
                    )?;
                    if close_after {
                        return Ok(());
                    }
                    continue;
                }
            }

            let path = req.path_without_query();
            let keep_open = match (req.method.as_str(), path) {
                ("GET", "/health" | "/v1/health") => {
                    self.handle_health(&mut writer, close_after)?;
                    !close_after
                }
                ("GET", "/v1/capabilities" | "/capabilities") => {
                    self.handle_capabilities(&mut writer, close_after)?;
                    !close_after
                }
                ("GET", "/v1/models" | "/models") => {
                    self.handle_list_models(&mut writer, close_after)?;
                    !close_after
                }
                ("GET", p) if p.starts_with("/v1/models/") || p.starts_with("/models/") => {
                    let id = p.rsplit('/').next().unwrap_or("");
                    self.handle_get_model(&mut writer, id, close_after)?;
                    !close_after
                }
                ("POST", "/v1/tokenize" | "/tokenize") => {
                    self.handle_tokenize(&mut writer, &req.body, close_after)?;
                    !close_after
                }
                ("POST", "/v1/chat/completions" | "/chat/completions") => {
                    self.handle_chat_completions(&mut writer, &req.body, close_after)?
                }
                ("POST", "/v1/completions" | "/completions") => {
                    self.handle_completions(&mut writer, &req.body, close_after)?
                }
                _ => {
                    write_json_error(
                        &mut writer,
                        404,
                        "Not Found",
                        &format!("Unknown endpoint: {} {}", req.method, path),
                        "invalid_request_error",
                        close_after,
                    )?;
                    !close_after
                }
            };

            if !keep_open {
                return Ok(());
            }
        }
    }

    fn handle_health(&self, writer: &mut TcpStream, close: bool) -> io::Result<()> {
        let backend = self.session.lock().unwrap().backend_name;
        let uptime_secs = self.started_at.elapsed().as_secs();
        let body = format!(
            "{{\"status\":\"ready\",\"model\":\"{}\",\"uptime_secs\":{},\"backend\":\"{}\",\"max_seq_len\":{}}}",
            json_escape(&self.config.model_id),
            uptime_secs,
            json_escape(backend),
            self.config.max_seq_len
        );
        write_json_response(writer, 200, "OK", &body, close)
    }

    fn handle_capabilities(&self, writer: &mut TcpStream, close: bool) -> io::Result<()> {
        let body = crate::probe::capabilities_json();
        write_json_response(writer, 200, "OK", &body, close)
    }

    fn handle_tokenize(
        &self,
        writer: &mut TcpStream,
        body_bytes: &[u8],
        close: bool,
    ) -> io::Result<()> {
        let json = match parse_json_bytes(body_bytes) {
            Ok(v) => v,
            Err(e) => {
                return write_json_error(
                    writer,
                    400,
                    "Bad Request",
                    &e,
                    "invalid_request_error",
                    close,
                );
            }
        };

        let session = self.session.lock().unwrap();
        let text = if let Some(s) = json
            .get("text")
            .or_else(|| json.get("content"))
            .or_else(|| json.get("prompt"))
            .and_then(|v| v.as_str())
        {
            s.to_string()
        } else if let Some(msgs) = json.get("messages").and_then(|v| v.as_array()) {
            let mut parsed = Vec::with_capacity(msgs.len());
            for m in msgs {
                let role = m
                    .get("role")
                    .and_then(|v| v.as_str())
                    .unwrap_or("user")
                    .to_string();
                let content = extract_message_content(m.get("content"));
                parsed.push((role, content));
            }
            let refs: Vec<(&str, &str)> = parsed
                .iter()
                .map(|(r, c)| (r.as_str(), c.as_str()))
                .collect();
            session
                .tokenizer
                .format_chat_messages(session.chat_template, &refs)
        } else {
            return write_json_error(
                writer,
                400,
                "Bad Request",
                "Expected `text`, `content`, `prompt`, or `messages` field",
                "invalid_request_error",
                close,
            );
        };

        let add_bos = json
            .get("add_bos")
            .or_else(|| json.get("add_special"))
            .and_then(|v| v.as_bool())
            .unwrap_or_else(|| session.tokenizer.should_add_bos());

        let tokens = session.tokenizer.encode(&text, add_bos);
        if tokens.len() > self.config.max_seq_len {
            return write_json_error(
                writer,
                400,
                "Bad Request",
                &format!(
                    "Tokenized input length ({} tokens) exceeds max_seq_len ({})",
                    tokens.len(),
                    self.config.max_seq_len
                ),
                "input_too_long",
                close,
            );
        }
        let tok_strs: Vec<String> = tokens.iter().map(|t| t.to_string()).collect();
        let body = format!(
            "{{\"tokens\":[{}],\"count\":{}}}",
            tok_strs.join(","),
            tokens.len()
        );
        write_json_response(writer, 200, "OK", &body, close)
    }

    fn handle_list_models(&self, writer: &mut TcpStream, close: bool) -> io::Result<()> {
        let body = format!(
            "{{\"object\":\"list\",\"data\":[{}]}}",
            self.model_object_json(&self.config.model_id)
        );
        write_json_response(writer, 200, "OK", &body, close)
    }

    fn handle_get_model(&self, writer: &mut TcpStream, id: &str, close: bool) -> io::Result<()> {
        if id == self.config.model_id || id == "default" {
            let body = self.model_object_json(id);
            write_json_response(writer, 200, "OK", &body, close)
        } else {
            write_json_error(
                writer,
                404,
                "Not Found",
                &format!(
                    "Model '{}' not found (loaded: '{}')",
                    id, self.config.model_id
                ),
                "invalid_request_error",
                close,
            )
        }
    }

    fn model_object_json(&self, id: &str) -> String {
        let meta = self.model_meta.lock().unwrap().clone();
        let weights_file_json = match meta.weights_file {
            Some(ref wf) => format!("\"{}\"", json_escape(wf)),
            None => "null".to_string(),
        };
        let weights_sha_json = match meta.weights_sha256 {
            Some(ref sha) => format!("\"{}\"", json_escape(sha)),
            None => "null".to_string(),
        };
        format!(
            "{{\"id\":\"{}\",\"object\":\"model\",\"created\":{},\"owned_by\":\"ternary-rs\",\"context_length\":{},\"trained_context_length\":{},\"weights_file\":{},\"weights_sha256\":{}}}",
            json_escape(id),
            self.created_unix,
            self.config.max_seq_len,
            meta.trained_context_length,
            weights_file_json,
            weights_sha_json
        )
    }

    fn handle_chat_completions(
        &self,
        writer: &mut TcpStream,
        body_bytes: &[u8],
        close: bool,
    ) -> io::Result<bool> {
        let json = match parse_json_bytes(body_bytes) {
            Ok(v) => v,
            Err(e) => {
                write_json_error(
                    writer,
                    400,
                    "Bad Request",
                    &e,
                    "invalid_request_error",
                    close,
                )?;
                return Ok(!close);
            }
        };

        let messages_val = match json.get("messages").and_then(|v| v.as_array()) {
            Some(arr) if !arr.is_empty() => arr,
            _ => {
                write_json_error(
                    writer,
                    400,
                    "Bad Request",
                    "`messages` must be a non-empty array",
                    "invalid_request_error",
                    close,
                )?;
                return Ok(!close);
            }
        };

        let mut parsed_msgs: Vec<(String, String)> = Vec::with_capacity(messages_val.len());
        for m in messages_val {
            let role = m
                .get("role")
                .and_then(|v| v.as_str())
                .unwrap_or("user")
                .to_string();
            let mut content = extract_message_content(m.get("content"));
            if role.eq_ignore_ascii_case("assistant") {
                if let Some(tc_arr) = m.get("tool_calls").and_then(|v| v.as_array()) {
                    let mut call_pairs: Vec<(String, String)> = Vec::with_capacity(tc_arr.len());
                    for tc in tc_arr {
                        let func = tc.get("function").unwrap_or(tc);
                        let name = func
                            .get("name")
                            .and_then(|v| v.as_str())
                            .unwrap_or("")
                            .to_string();
                        let args = match func.get("arguments") {
                            Some(JsonValue::String(s)) => s.clone(),
                            Some(other) if !matches!(other, JsonValue::Null) => {
                                other.to_json_string()
                            }
                            _ => "{}".to_string(),
                        };
                        if !name.is_empty() {
                            call_pairs.push((name, args));
                        }
                    }
                    if !call_pairs.is_empty() {
                        let refs: Vec<(&str, &str)> = call_pairs
                            .iter()
                            .map(|(n, a)| (n.as_str(), a.as_str()))
                            .collect();
                        let opt_content = (!content.is_empty()).then_some(content.as_str());
                        content = format_assistant_tool_calls_for_template(
                            self.chat_template,
                            opt_content,
                            &refs,
                        );
                    }
                }
            } else if role.eq_ignore_ascii_case("tool") {
                let tool_call_id = m.get("tool_call_id").and_then(|v| v.as_str());
                content = format_tool_result_for_template(
                    self.chat_template,
                    Some(content.as_str()),
                    tool_call_id,
                );
            }
            parsed_msgs.push((role, content));
        }

        let params = match parse_gen_params(&json, &self.config, self.chat_template) {
            Ok(p) => p,
            Err(err) => {
                write_json_error(
                    writer,
                    400,
                    "Bad Request",
                    &err.message,
                    err.error_type,
                    close,
                )?;
                return Ok(!close);
            }
        };

        if let Some(instr) = params
            .response_format_instruction
            .as_deref()
            .or(params.tools_instruction.as_deref())
        {
            if parsed_msgs.first().is_some_and(|(role, _)| {
                role.eq_ignore_ascii_case("system") || role.eq_ignore_ascii_case("developer")
            }) {
                if parsed_msgs[0].1.trim().is_empty() {
                    parsed_msgs[0].1 = instr.to_string();
                } else {
                    parsed_msgs[0].1.push_str("\n\n");
                    parsed_msgs[0].1.push_str(instr);
                }
            } else {
                parsed_msgs.insert(0, ("system".to_string(), instr.to_string()));
            }
        }

        let mut session = self.session.lock().unwrap();
        let msg_refs: Vec<(&str, &str)> = parsed_msgs
            .iter()
            .map(|(r, c)| (r.as_str(), c.as_str()))
            .collect();
        let mut formatted_prompt = session
            .tokenizer
            .format_chat_messages(session.chat_template, &msg_refs);
        if session.chat_template == ChatTemplate::ChatMl
            && session.tokenizer.uses_qwen3_thinking_tags()
            && params.enable_thinking
        {
            if let Some(stripped) = formatted_prompt.strip_suffix("<think>\n\n</think>\n\n") {
                formatted_prompt.truncate(stripped.len());
            }
        }
        let add_bos = session.tokenizer.should_add_bos();
        let mut prompt_ids = session.tokenizer.encode(&formatted_prompt, add_bos);
        if prompt_ids.is_empty() {
            prompt_ids.push(session.tokenizer.bos_token_id());
        }

        let mut stops = params.stop_sequences.clone();
        // When `response_format` grammar guidance is active, `Guide` enforces exact JSON boundary
        // closure and EOS termination; skip heuristic role substrings like `"User: "` so valid JSON
        // string values containing `"User: ..."` are never truncated mid-document.
        if params.response_format_node.is_none() {
            for &default_stop in Tokenizer::default_stop_markers(session.chat_template) {
                if !stops.iter().any(|s| s == default_stop) {
                    stops.push(default_stop.to_string());
                }
            }
        }

        let resp_id = format!("chatcmpl-{}", REQUEST_SEQ.fetch_add(1, Ordering::Relaxed));
        let created = unix_timestamp_secs();

        self.execute_generation(
            &mut session,
            writer,
            &prompt_ids,
            &params,
            &stops,
            &resp_id,
            created,
            EndpointKind::Chat,
            close,
        )
    }

    fn handle_completions(
        &self,
        writer: &mut TcpStream,
        body_bytes: &[u8],
        close: bool,
    ) -> io::Result<bool> {
        let json = match parse_json_bytes(body_bytes) {
            Ok(v) => v,
            Err(e) => {
                write_json_error(
                    writer,
                    400,
                    "Bad Request",
                    &e,
                    "invalid_request_error",
                    close,
                )?;
                return Ok(!close);
            }
        };

        let prompt_str = match json.get("prompt").and_then(|v| v.as_str()) {
            Some(s) => s,
            None => {
                write_json_error(
                    writer,
                    400,
                    "Bad Request",
                    "`prompt` must be a string",
                    "invalid_request_error",
                    close,
                )?;
                return Ok(!close);
            }
        };

        let params = match parse_gen_params(&json, &self.config, ChatTemplate::Raw) {
            Ok(p) => p,
            Err(err) => {
                write_json_error(
                    writer,
                    400,
                    "Bad Request",
                    &err.message,
                    err.error_type,
                    close,
                )?;
                return Ok(!close);
            }
        };

        let mut session = self.session.lock().unwrap();
        let add_bos = session.tokenizer.should_add_bos();
        let mut prompt_ids = session.tokenizer.encode(prompt_str, add_bos);
        if prompt_ids.is_empty() {
            prompt_ids.push(session.tokenizer.bos_token_id());
        }

        let resp_id = format!("cmpl-{}", REQUEST_SEQ.fetch_add(1, Ordering::Relaxed));
        let created = unix_timestamp_secs();

        self.execute_generation(
            &mut session,
            writer,
            &prompt_ids,
            &params,
            &params.stop_sequences,
            &resp_id,
            created,
            EndpointKind::Completion,
            close,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn execute_generation(
        &self,
        session: &mut EngineSession,
        writer: &mut TcpStream,
        prompt_ids: &[u32],
        params: &GenParams,
        stops: &[String],
        resp_id: &str,
        created: u64,
        kind: EndpointKind,
        close: bool,
    ) -> io::Result<bool> {
        let max_ctx = session.cache.max_seq_len();
        // Require room for at least `min(params.max_tokens, 16)` completion tokens (min 1) so a
        // near-full prompt (e.g. 16,383 / 16,384 tokens with default `max_tokens = 512`) fails fast
        // with HTTP 400 `context_length_exceeded` instead of prefilling only to emit 1 truncated token.
        let min_completion_room = params.max_tokens.clamp(1, 16);
        if prompt_ids.len() + min_completion_room > max_ctx {
            let msg = if prompt_ids.len() >= max_ctx {
                format!(
                    "Prompt length ({} tokens) exceeds server context limit ({})",
                    prompt_ids.len(),
                    max_ctx
                )
            } else {
                format!(
                    "Prompt length ({} tokens) leaves only {} token(s) before server context limit ({}); at least {} completion tokens required",
                    prompt_ids.len(),
                    max_ctx - prompt_ids.len(),
                    max_ctx,
                    min_completion_room
                )
            };
            write_json_error(
                writer,
                400,
                "Bad Request",
                &msg,
                "context_length_exceeded",
                close,
            )?;
            return Ok(!close);
        }

        let remaining_ctx = max_ctx - prompt_ids.len();
        let max_gen = params.max_tokens.min(remaining_ctx);

        let mut guide: Option<Guide<Matcher>> =
            if let Some(ref root_node) = params.response_format_node {
                let idx = match session.token_index {
                    Ok(ref idx) => Arc::clone(idx),
                    Err(ref e) => {
                        write_json_error(
                            writer,
                            400,
                            "Bad Request",
                            &format!("response_format: {e}"),
                            grammar_rf::ERROR_TYPE,
                            close,
                        )?;
                        return Ok(!close);
                    }
                };
                match Guide::json(idx, Arc::clone(root_node), max_gen) {
                    Ok(g) => Some(g),
                    Err(e) => {
                        write_json_error(
                            writer,
                            400,
                            "Bad Request",
                            &format!("response_format: {e}"),
                            grammar_rf::ERROR_TYPE,
                            close,
                        )?;
                        return Ok(!close);
                    }
                }
            } else {
                None
            };

        let active_tools = guide.is_none()
            && kind == EndpointKind::Chat
            && !params.tools_defs.is_empty()
            && !matches!(params.tool_choice, ToolChoice::None);

        let mut tool_session: Option<ToolGrammarSession> = if active_tools {
            let idx = match session.token_index {
                Ok(ref idx) => Arc::clone(idx),
                Err(ref e) => {
                    write_json_error(
                        writer,
                        400,
                        "Bad Request",
                        &format!("tools: {e}"),
                        grammar_tools::ERROR_TYPE,
                        close,
                    )?;
                    return Ok(!close);
                }
            };
            match ToolGrammarSession::new(
                idx,
                &params.tools_defs,
                params.tool_choice.clone(),
                max_gen,
            ) {
                Ok(ts) => ts,
                Err(e) => {
                    write_json_error(
                        writer,
                        400,
                        "Bad Request",
                        &format!("tools: {e}"),
                        grammar_tools::ERROR_TYPE,
                        close,
                    )?;
                    return Ok(!close);
                }
            }
        } else {
            None
        };

        if params.stream {
            write_sse_headers(writer)?;
            if kind == EndpointKind::Chat {
                let role_chunk = format!(
                    "data: {{\"id\":\"{}\",\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":\"{}\",\"choices\":[{{\"index\":0,\"delta\":{{\"role\":\"assistant\",\"content\":\"\"}},\"finish_reason\":null}}]}}\n\n",
                    json_escape(resp_id),
                    created,
                    json_escape(&params.model)
                );
                if writer.write_all(role_chunk.as_bytes()).is_err() || writer.flush().is_err() {
                    return Ok(false);
                }
            }
        }

        let prefill_start = Instant::now();
        let mut last_keepalive = prefill_start;
        let mut sse_client_closed = false;
        let (last_logits, cached_prefix_tokens) = if params.stream {
            let mut heartbeat = |_done: usize, _total: usize| {
                if !sse_client_closed && last_keepalive.elapsed() >= SSE_PREFILL_KEEPALIVE_INTERVAL
                {
                    if writer.write_all(b": keepalive\n\n").is_err() || writer.flush().is_err() {
                        sse_client_closed = true;
                    }
                    last_keepalive = Instant::now();
                }
            };
            session.prefill_with_prefix_reuse_and_progress(prompt_ids, Some(&mut heartbeat))
        } else {
            session.prefill_with_prefix_reuse_and_progress(prompt_ids, None)
        };
        if sse_client_closed {
            return Ok(false);
        }
        let prefill_ms = prefill_start.elapsed().as_secs_f64() * 1000.0;

        let mut sampler = Sampler::new(params.sampler_config.clone(), params.seed);

        let decode_start = Instant::now();
        let mut utf8_stream = Utf8StreamBuffer::default();
        let mut full_text = String::new();
        let mut emitted_len = 0usize;
        let mut completion_tokens = 0usize;
        let mut finish_reason = "length";
        let mut cur_logits = last_logits;

        for _step_idx in 0..max_gen {
            let mut was_tool_constraining = false;
            let (tok, guided_done) = if let Some(ref mut g) = guide {
                let step = g.mask_logits(&mut cur_logits);
                let t = sampler.sample(&cur_logits);
                let done = g.accept(t, step).unwrap_or(true);
                (t, Some(done))
            } else if let Some(ref mut ts) = tool_session {
                if let Some(step) = ts.mask_logits(&mut cur_logits) {
                    was_tool_constraining = true;
                    let t = sampler.sample(&cur_logits);
                    let done = matches!(
                        ts.accept_token(t, step),
                        Ok(ToolStepOutcome::StopTurn) | Err(_)
                    );
                    (t, Some(done))
                } else {
                    let t = sampler.sample(&cur_logits);
                    (t, None)
                }
            } else {
                let t = sampler.sample(&cur_logits);
                (t, None)
            };

            let is_eos = match guided_done {
                Some(done) => done,
                None => session.tokenizer.is_eos_token(tok),
            };
            if is_eos {
                // Append EOS token to KV cache if room remains so the next turn can reuse it cleanly.
                if session.tokenizer.is_eos_token(tok) && session.cache.seq_len() < max_ctx {
                    let _ = session
                        .model
                        .forward_cached_last(&[tok], &mut session.cache);
                    session.cached_tokens.push(tok);
                }
                finish_reason = "stop";
                break;
            }

            let raw_bytes = session
                .tokenizer
                .decode_token_bytes(tok, completion_tokens == 0);
            let decoded_piece = utf8_stream.push_bytes(&raw_bytes);
            full_text.push_str(&decoded_piece);
            completion_tokens += 1;

            if !was_tool_constraining {
                if let Some(ref mut ts) = tool_session {
                    let remaining_after = max_gen.saturating_sub(completion_tokens);
                    let raw_piece = ((tok as usize) < session.tokenizer.vocab_size())
                        .then(|| session.tokenizer.token(tok));
                    ts.observe_step(tok, raw_piece, &full_text, remaining_after);
                }
            }

            let in_active_tool_json = tool_session
                .as_ref()
                .is_some_and(|ts| was_tool_constraining || ts.is_constraining());

            // Check if any stop string now appears in `full_text` (skipped while inside a schema-constrained tool JSON block).
            if !in_active_tool_json {
                if let Some(stop_pos) = find_earliest_stop(&full_text, stops) {
                    full_text.truncate(stop_pos);
                    if params.stream && stop_pos > emitted_len {
                        let visible_end = if tool_session.is_some() {
                            grammar_tools::stream_safe_prose_prefix(&full_text).len()
                        } else {
                            stop_pos
                        };
                        if visible_end > emitted_len {
                            let tail = &full_text[emitted_len..visible_end];
                            if !send_sse_delta(writer, resp_id, created, &params.model, tail, kind)
                            {
                                return Ok(false);
                            }
                            emitted_len = visible_end;
                        }
                    }
                    finish_reason = "stop";
                    break;
                }
            }

            // In streaming mode, flush confirmed prose while holding back partial stop markers
            // and any `<tool_call>` / `{` / ``` prefix when `tool_session` is active.
            if params.stream {
                let candidate_text = if tool_session.is_some() {
                    grammar_tools::stream_safe_prose_prefix(&full_text)
                } else {
                    full_text.as_str()
                };
                let holdback = stop_prefix_holdback(candidate_text, stops);
                let safe_end = candidate_text.len().saturating_sub(holdback);
                if safe_end > emitted_len {
                    let delta = &full_text[emitted_len..safe_end];
                    if !send_sse_delta(writer, resp_id, created, &params.model, delta, kind) {
                        return Ok(false);
                    }
                    emitted_len = safe_end;
                }
            }

            if completion_tokens >= max_gen || session.cache.seq_len() >= max_ctx {
                finish_reason = "length";
                // Advance KV cache with the final emitted token so prefix cache stays consistent.
                if session.cache.seq_len() < max_ctx {
                    let _ = session
                        .model
                        .forward_cached_last(&[tok], &mut session.cache);
                    session.cached_tokens.push(tok);
                }
                break;
            }

            cur_logits = session
                .model
                .forward_cached_last(&[tok], &mut session.cache);
            session.cached_tokens.push(tok);
        }

        if let Some(ref g) = guide {
            if g.forced_tokens() > 0 && finish_reason == "stop" {
                finish_reason = "length";
            }
        }

        let trailing = utf8_stream.finish_lossy();
        if !trailing.is_empty() {
            full_text.push_str(&trailing);
            if tool_session.is_none() {
                if let Some(stop_pos) = find_earliest_stop(&full_text, stops) {
                    full_text.truncate(stop_pos);
                    finish_reason = "stop";
                }
            }
        }

        let extracted_tool_calls = if active_tools {
            grammar_tools::parse_tool_calls(&full_text, Some(&params.tools_defs))
        } else {
            None
        };
        if extracted_tool_calls.is_some() {
            finish_reason = "tool_calls";
        }

        let decode_ms = decode_start.elapsed().as_secs_f64() * 1000.0;
        let tok_per_sec = if decode_ms > 0.0 {
            completion_tokens as f64 / (decode_ms / 1000.0)
        } else {
            0.0
        };
        let prompt_tok_count = prompt_ids.len();
        let total_tok_count = prompt_tok_count + completion_tokens;

        if params.stream {
            if let Some((ref leading_prose, ref calls)) = extracted_tool_calls {
                if leading_prose.len() > emitted_len {
                    let rem = &leading_prose[emitted_len..];
                    if !send_sse_delta(writer, resp_id, created, &params.model, rem, kind) {
                        return Ok(false);
                    }
                }
                let delta_tc = grammar_tools::to_openai_stream_delta_json(calls);
                let tc_chunk = format!(
                    "data: {{\"id\":\"{}\",\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":\"{}\",\"choices\":[{{\"index\":0,\"delta\":{{\"tool_calls\":{}}},\"finish_reason\":null}}]}}\n\n",
                    json_escape(resp_id),
                    created,
                    json_escape(&params.model),
                    delta_tc
                );
                if writer.write_all(tc_chunk.as_bytes()).is_err() || writer.flush().is_err() {
                    return Ok(false);
                }
            } else if full_text.len() > emitted_len {
                let rem = &full_text[emitted_len..];
                if !send_sse_delta(writer, resp_id, created, &params.model, rem, kind) {
                    return Ok(false);
                }
            }

            let finish_chunk = match kind {
                EndpointKind::Chat => format!(
                    "data: {{\"id\":\"{}\",\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":\"{}\",\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":\"{}\"}}]}}\n\n",
                    json_escape(resp_id),
                    created,
                    json_escape(&params.model),
                    finish_reason
                ),
                EndpointKind::Completion => format!(
                    "data: {{\"id\":\"{}\",\"object\":\"text_completion\",\"created\":{},\"model\":\"{}\",\"choices\":[{{\"index\":0,\"text\":\"\",\"finish_reason\":\"{}\"}}]}}\n\n",
                    json_escape(resp_id),
                    created,
                    json_escape(&params.model),
                    finish_reason
                ),
            };
            let _ = writer.write_all(finish_chunk.as_bytes());

            let obj = match kind {
                EndpointKind::Chat => "chat.completion.chunk",
                EndpointKind::Completion => "text_completion",
            };
            let usage_chunk = format!(
                "data: {{\"id\":\"{}\",\"object\":\"{}\",\"created\":{},\"model\":\"{}\",\"choices\":[],\"usage\":{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{}}}}}\n\n",
                json_escape(resp_id),
                obj,
                created,
                json_escape(&params.model),
                prompt_tok_count,
                completion_tokens,
                total_tok_count
            );
            let _ = writer.write_all(usage_chunk.as_bytes());

            let _ = writer.write_all(b"data: [DONE]\n\n");
            let _ = writer.flush();
            // Close connection cleanly after unchunked SSE stream so EOF signals stream completion
            // even for clients that read until socket close.
            Ok(false)
        } else {
            let cortex_suffix = match guide {
                Some(ref g) => format!(
                    ",\"cortex\":{}",
                    g.report_json_str(LOW_CONFIDENCE_THRESHOLD)
                ),
                None => String::new(),
            };
            let body = match kind {
                EndpointKind::Chat => {
                    if let Some((ref leading_prose, ref calls)) = extracted_tool_calls {
                        let clean_prose = strip_closed_think_blocks(leading_prose);
                        let content_field = if clean_prose.is_empty() {
                            "null".to_string()
                        } else {
                            format!("\"{}\"", json_escape(&clean_prose))
                        };
                        let tc_json = grammar_tools::to_openai_tool_calls_json(calls);
                        format!(
                            "{{\"id\":\"{}\",\"object\":\"chat.completion\",\"created\":{},\"model\":\"{}\",\"choices\":[{{\"index\":0,\"message\":{{\"role\":\"assistant\",\"content\":{},\"tool_calls\":{}}},\"finish_reason\":\"{}\"}}],\"usage\":{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{}}},\"timings\":{{\"cached_prefix_tokens\":{},\"prefill_ms\":{:.2},\"decode_ms\":{:.2},\"tokens_per_second\":{:.2}}}{}}}",
                            json_escape(resp_id),
                            created,
                            json_escape(&params.model),
                            content_field,
                            tc_json,
                            finish_reason,
                            prompt_tok_count,
                            completion_tokens,
                            total_tok_count,
                            cached_prefix_tokens,
                            prefill_ms,
                            decode_ms,
                            tok_per_sec,
                            cortex_suffix
                        )
                    } else {
                        format!(
                            "{{\"id\":\"{}\",\"object\":\"chat.completion\",\"created\":{},\"model\":\"{}\",\"choices\":[{{\"index\":0,\"message\":{{\"role\":\"assistant\",\"content\":\"{}\"}},\"finish_reason\":\"{}\"}}],\"usage\":{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{}}},\"timings\":{{\"cached_prefix_tokens\":{},\"prefill_ms\":{:.2},\"decode_ms\":{:.2},\"tokens_per_second\":{:.2}}}{}}}",
                            json_escape(resp_id),
                            created,
                            json_escape(&params.model),
                            json_escape(&full_text),
                            finish_reason,
                            prompt_tok_count,
                            completion_tokens,
                            total_tok_count,
                            cached_prefix_tokens,
                            prefill_ms,
                            decode_ms,
                            tok_per_sec,
                            cortex_suffix
                        )
                    }
                }
                EndpointKind::Completion => format!(
                    "{{\"id\":\"{}\",\"object\":\"text_completion\",\"created\":{},\"model\":\"{}\",\"choices\":[{{\"index\":0,\"text\":\"{}\",\"finish_reason\":\"{}\"}}],\"usage\":{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{}}},\"timings\":{{\"cached_prefix_tokens\":{},\"prefill_ms\":{:.2},\"decode_ms\":{:.2},\"tokens_per_second\":{:.2}}}{}}}",
                    json_escape(resp_id),
                    created,
                    json_escape(&params.model),
                    json_escape(&full_text),
                    finish_reason,
                    prompt_tok_count,
                    completion_tokens,
                    total_tok_count,
                    cached_prefix_tokens,
                    prefill_ms,
                    decode_ms,
                    tok_per_sec,
                    cortex_suffix
                ),
            };
            write_json_response(writer, 200, "OK", &body, close)?;
            Ok(!close)
        }
    }
}

/// Handle to a background `OpenAiServer` spawned via `OpenAiServer::spawn`.
pub struct ServerHandle {
    addr: SocketAddr,
    stop: Arc<AtomicBool>,
    join: Option<JoinHandle<()>>,
}

impl ServerHandle {
    /// Bound local socket address (`127.0.0.1:<port>`).
    pub fn local_addr(&self) -> SocketAddr {
        self.addr
    }

    /// Signal the accept loop to stop and wait for the listener thread to exit.
    pub fn shutdown(mut self) {
        self.stop.store(true, Ordering::Relaxed);
        let _ = TcpStream::connect_timeout(&self.addr, Duration::from_millis(20));
        if let Some(j) = self.join.take() {
            let _ = j.join();
        }
    }
}

impl Drop for ServerHandle {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(j) = self.join.take() {
            let _ = j.join();
        }
    }
}

#[derive(Copy, Clone, PartialEq, Eq)]
enum EndpointKind {
    Chat,
    Completion,
}

struct GenParams {
    model: String,
    stream: bool,
    max_tokens: usize,
    sampler_config: SamplerConfig,
    seed: u64,
    stop_sequences: Vec<String>,
    response_format_node: Option<Arc<GrammarNode>>,
    response_format_instruction: Option<String>,
    tools_defs: Vec<ToolDef>,
    tool_choice: ToolChoice,
    tools_instruction: Option<String>,
    enable_thinking: bool,
}

struct ParamError {
    message: String,
    error_type: &'static str,
}

impl ParamError {
    fn invalid_request(msg: impl Into<String>) -> Self {
        Self {
            message: msg.into(),
            error_type: "invalid_request_error",
        }
    }

    fn invalid_response_format(msg: impl Into<String>) -> Self {
        Self {
            message: msg.into(),
            error_type: grammar_rf::ERROR_TYPE,
        }
    }

    fn invalid_tools(msg: impl Into<String>) -> Self {
        Self {
            message: msg.into(),
            error_type: grammar_tools::ERROR_TYPE,
        }
    }
}

fn parse_gen_params(
    json: &JsonValue,
    cfg: &ServerConfig,
    chat_template: ChatTemplate,
) -> Result<GenParams, ParamError> {
    let model = json
        .get("model")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
        .unwrap_or(&cfg.model_id)
        .to_string();

    let stream = json
        .get("stream")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);

    let max_tokens = json
        .get("max_completion_tokens")
        .or_else(|| json.get("max_tokens"))
        .and_then(|v| v.as_f64())
        .map(|n| n.max(0.0) as usize)
        .unwrap_or(cfg.default_max_tokens);

    let temperature = json
        .get("temperature")
        .and_then(|v| v.as_f64())
        .map(|t| t as f32)
        .unwrap_or(0.7);
    if !temperature.is_finite() || temperature < 0.0 {
        return Err(ParamError::invalid_request(
            "`temperature` must be a non-negative finite number",
        ));
    }

    let top_p = json
        .get("top_p")
        .and_then(|v| v.as_f64())
        .map(|p| (p as f32).clamp(1e-6, 1.0))
        .unwrap_or(0.95);

    let top_k = json
        .get("top_k")
        .and_then(|v| v.as_f64())
        .map(|k| k.max(0.0) as usize)
        .unwrap_or(0);

    // Support direct `repetition_penalty` or map OpenAI `frequency_penalty`/`presence_penalty` [-2, 2] -> [1.0, 1.4].
    let repetition_penalty =
        if let Some(rp) = json.get("repetition_penalty").and_then(|v| v.as_f64()) {
            (rp as f32).max(1.0)
        } else {
            let freq = json
                .get("frequency_penalty")
                .and_then(|v| v.as_f64())
                .unwrap_or(0.0) as f32;
            let pres = json
                .get("presence_penalty")
                .and_then(|v| v.as_f64())
                .unwrap_or(0.0) as f32;
            let combined = (freq.max(0.0) + pres.max(0.0)) * 0.1;
            1.0 + combined.clamp(0.0, 0.5)
        };
    let repetition_window = if repetition_penalty > 1.0 { 64 } else { 0 };

    let seed = json
        .get("seed")
        .and_then(|v| v.as_f64())
        .map(|s| s as u64)
        .unwrap_or_else(|| {
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_nanos() as u64)
                .unwrap_or(1)
        });

    let mut stop_sequences = Vec::new();
    if let Some(stop_val) = json.get("stop") {
        if let Some(s) = stop_val.as_str() {
            if !s.is_empty() {
                stop_sequences.push(s.to_string());
            }
        } else if let Some(arr) = stop_val.as_array() {
            for item in arr {
                if let Some(s) = item.as_str() {
                    if !s.is_empty() {
                        stop_sequences.push(s.to_string());
                    }
                }
            }
        }
    }

    let (response_format_node, response_format_instruction) =
        if let Some(rf_val) = json.get("response_format") {
            if matches!(rf_val, JsonValue::Null) {
                (None, None)
            } else {
                let rf_json = rf_val.to_json_string();
                let parsed_node = grammar_rf::parse_str(Some(&rf_json))
                    .map_err(ParamError::invalid_response_format)?;
                let instr = if parsed_node.is_some() {
                    grammar_rf::instruction_str(&rf_json)
                        .map_err(ParamError::invalid_response_format)?
                } else {
                    None
                };
                (parsed_node, instr)
            }
        } else {
            (None, None)
        };

    let tools_defs = if let Some(t_val) = json.get("tools") {
        if matches!(t_val, JsonValue::Null) {
            Vec::new()
        } else {
            let raw = t_val.to_json_string();
            grammar_tools::parse_tools_json_str(Some(&raw)).map_err(ParamError::invalid_tools)?
        }
    } else {
        Vec::new()
    };

    let tool_choice = if let Some(tc_val) = json.get("tool_choice") {
        if matches!(tc_val, JsonValue::Null) {
            ToolChoice::Auto
        } else {
            let raw = tc_val.to_json_string();
            ToolChoice::from_json_str(Some(&raw), &tools_defs).map_err(ParamError::invalid_tools)?
        }
    } else {
        ToolChoice::Auto
    };

    if response_format_node.is_some()
        && matches!(tool_choice, ToolChoice::Required | ToolChoice::Function(_))
    {
        return Err(ParamError::invalid_request(
            "cannot combine forced `tool_choice` with structured `response_format`",
        ));
    }

    let tools_instruction = if response_format_node.is_none()
        && !tools_defs.is_empty()
        && !matches!(tool_choice, ToolChoice::None)
    {
        build_tools_instruction(&tools_defs, &tool_choice, chat_template)
    } else {
        None
    };

    let enable_thinking = json
        .get("enable_thinking")
        .and_then(|v| v.as_bool())
        .or_else(|| {
            json.get("chat_template_kwargs")
                .and_then(|kw| kw.get("enable_thinking"))
                .and_then(|v| v.as_bool())
        })
        .unwrap_or(false);

    Ok(GenParams {
        model,
        stream,
        max_tokens,
        sampler_config: SamplerConfig {
            temperature,
            top_k,
            top_p,
            repetition_penalty,
            repetition_window,
        },
        seed,
        stop_sequences,
        response_format_node,
        response_format_instruction,
        tools_defs,
        tool_choice,
        tools_instruction,
        enable_thinking,
    })
}

fn build_tools_instruction(
    tools: &[ToolDef],
    choice: &ToolChoice,
    chat_template: ChatTemplate,
) -> Option<String> {
    if tools.is_empty() || matches!(choice, ToolChoice::None) {
        return None;
    }
    match chat_template {
        ChatTemplate::Falcon3Role => build_falcon3_tools_instruction(tools, choice),
        ChatTemplate::ChatMl => build_qwen3_tools_instruction(tools, choice),
        _ => {
            let s = grammar_tools::system_instruction_with_choice(tools, choice);
            (!s.is_empty()).then_some(s)
        }
    }
}

/// Build Qwen2.5 / Qwen3's native `# Tools` + `<tools>\n...\n</tools>` + `<tool_call>\n{...}\n</tool_call>`
/// system instruction matching `Qwen3` / `Ternary-Bonsai-8B`'s `tokenizer.chat_template`.
fn build_qwen3_tools_instruction(tools: &[ToolDef], choice: &ToolChoice) -> Option<String> {
    if tools.is_empty() || matches!(choice, ToolChoice::None) {
        return None;
    }
    let mut tool_entries = Vec::with_capacity(tools.len());
    for tool in tools {
        if let ToolChoice::Function(ref target) = choice {
            if &tool.name != target {
                continue;
            }
        }
        tool_entries.push(format!(
            "{{\"type\":\"function\",\"function\":{{\"name\":\"{}\",\"description\":\"{}\",\"parameters\":{}}}}}",
            json_escape(&tool.name),
            json_escape(&tool.description),
            tool.parameters
        ));
    }
    if tool_entries.is_empty() {
        return None;
    }

    let mut out = String::new();
    out.push_str(
        "# Tools\n\n\
         You may call one or more functions to assist with the user query.\n\n\
         You are provided with function signatures within <tools></tools> XML tags:\n\
         <tools>\n",
    );
    out.push_str(&tool_entries.join("\n"));
    out.push_str("\n</tools>\n\n");

    match choice {
        ToolChoice::Required => {
            out.push_str(
                "You MUST call one of the functions above now. Respond directly with a single JSON object and NO other text:\n\
                 {\"name\": \"<function-name>\", \"arguments\": <args-json-object>}",
            );
        }
        ToolChoice::Function(ref name) => {
            out.push_str(&format!(
                "You MUST call the `{name}` function now. Respond directly with a single JSON object and NO other text:\n\
                 {{\"name\": \"{name}\", \"arguments\": <args-json-object>}}"
            ));
        }
        ToolChoice::Auto => {
            out.push_str(
                "For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n\
                 <tool_call>\n\
                 {\"name\": <function-name>, \"arguments\": <args-json-object>}\n\
                 </tool_call>",
            );
        }
        ToolChoice::None => {}
    }
    Some(out)
}

/// Strip closed `<think>...</think>` blocks from leading prose before a tool call.
fn strip_closed_think_blocks(text: &str) -> String {
    let mut rest = text;
    let mut out = String::new();
    while let Some(open_idx) = rest.find("<think>") {
        out.push_str(&rest[..open_idx]);
        let after_open = &rest[open_idx + "<think>".len()..];
        if let Some(close_idx) = after_open.find("</think>") {
            rest = &after_open[close_idx + "</think>".len()..];
        } else {
            out.push_str(&rest[open_idx..]);
            return out.trim().to_string();
        }
    }
    out.push_str(rest);
    out.trim().to_string()
}

/// Build the Falcon-3 native `<tools>[...]</tools>` + `<tool_call>[...]</tool_call>` system prompt
/// aligned with `tiiuae/Falcon3-*-Instruct`'s fine-tuned `tokenizer.chat_template`, while keeping
/// non-tool conversational replies as plain prose so `ToolGrammarSession` (`min: 1` call array)
/// only activates when a tool call is genuinely emitted.
fn build_falcon3_tools_instruction(tools: &[ToolDef], choice: &ToolChoice) -> Option<String> {
    if tools.is_empty() || matches!(choice, ToolChoice::None) {
        return None;
    }
    let mut tool_entries = Vec::with_capacity(tools.len());
    for tool in tools {
        if let ToolChoice::Function(ref target) = choice {
            if &tool.name != target {
                continue;
            }
        }
        tool_entries.push(format!(
            "{{\"type\":\"function\",\"function\":{{\"name\":\"{}\",\"description\":\"{}\",\"parameters\":{}}}}}",
            json_escape(&tool.name),
            json_escape(&tool.description),
            tool.parameters
        ));
    }
    if tool_entries.is_empty() {
        return None;
    }

    let mut out = String::new();
    out.push_str(
        "You are an expert in composing functions. You are given a conversation and a set of possible functions.\n\
         You have access to the following tools:\n<tools>[",
    );
    out.push_str(&tool_entries.join(","));
    out.push_str("]</tools>\n\n");

    match choice {
        ToolChoice::Required => {
            out.push_str(
                "You MUST call one or more of the tools above now. Respond directly with a JSON array of tool calls and NO other text:\n\
                 [{\"name\": \"function_name1\", \"arguments\": {\"argument1\": \"value1\"}}]",
            );
        }
        ToolChoice::Function(ref name) => {
            out.push_str(&format!(
                "You MUST call the `{name}` tool now. Respond directly with a JSON array and NO other text:\n\
                 [{{\"name\": \"{name}\", \"arguments\": {{\"argument1\": \"value1\"}}}}]"
            ));
        }
        ToolChoice::Auto => {
            out.push_str(
                "When one or more function/tool calls are needed to fulfill the latest user message (including requests inside XML tags such as <capsule>), \
                 your output MUST strictly adhere to the following format with NO other text (never echo the user prompt or <capsule> envelope):\n\
                 <tool_call>[\n{\"name\": \"function_name1\", \"arguments\": {\"argument1\": \"value1\", \"argument2\": \"value2\"}}\n]</tool_call>\n\
                 Only call tools whose inputs are already available; if a later step depends on the output of an earlier tool (such as fetching a URL before summarizing or sending its contents), \
                 call ONLY the first tool now and wait for its <tool_response> in the next turn.\n\
                 If no function/tool call is needed right now (for example, an initial greeting or a plain conversational reply), respond directly in plain text without <tool_call>.",
            );
        }
        ToolChoice::None => {}
    }
    Some(out)
}

fn format_assistant_tool_calls_for_template(
    chat_template: ChatTemplate,
    content: Option<&str>,
    calls: &[(&str, &str)],
) -> String {
    if chat_template != ChatTemplate::Falcon3Role {
        return grammar_tools::format_assistant_tool_calls(content, calls);
    }
    let mut items = Vec::with_capacity(calls.len());
    for &(name, args_raw) in calls {
        let trimmed = args_raw.trim();
        let args_json = if trimmed.is_empty() {
            "{}".to_string()
        } else if parse_json_bytes(trimmed.as_bytes())
            .ok()
            .is_some_and(|v| matches!(v, JsonValue::Object(_)))
        {
            trimmed.to_string()
        } else {
            format!("{{\"value\":\"{}\"}}", json_escape(args_raw))
        };
        items.push(format!(
            "{{\"name\":\"{}\",\"arguments\":{}}}",
            json_escape(name),
            args_json
        ));
    }
    let mut out = content.unwrap_or_default().trim().to_string();
    if !out.is_empty() {
        out.push('\n');
    }
    out.push_str("<tool_call>[");
    out.push_str(&items.join(","));
    out.push_str("]</tool_call>");
    out
}

fn format_tool_result_for_template(
    chat_template: ChatTemplate,
    content: Option<&str>,
    tool_call_id: Option<&str>,
) -> String {
    let base = grammar_tools::format_tool_result(content, tool_call_id);
    if chat_template == ChatTemplate::Falcon3Role {
        format!("<tool_response>\n{base}\n</tool_response>")
    } else {
        base
    }
}

fn extract_message_content(val: Option<&JsonValue>) -> String {
    match val {
        None | Some(JsonValue::Null) => String::new(),
        Some(JsonValue::String(s)) => s.clone(),
        Some(JsonValue::Array(parts)) => {
            let mut out = String::new();
            for p in parts {
                if let Some(s) = p.as_str() {
                    out.push_str(s);
                } else if let Some(text) = p.get("text").and_then(|t| t.as_str()) {
                    out.push_str(text);
                }
            }
            out
        }
        Some(other) => format!("{other:?}"),
    }
}

fn find_earliest_stop(text: &str, stops: &[String]) -> Option<usize> {
    let mut earliest: Option<usize> = None;
    for s in stops {
        if s.is_empty() {
            continue;
        }
        if let Some(idx) = text.find(s.as_str()) {
            earliest = Some(earliest.map_or(idx, |cur| cur.min(idx)));
        }
    }
    earliest
}

/// Number of trailing bytes of `text` that match a non-empty proper prefix of any stop sequence.
fn stop_prefix_holdback(text: &str, stops: &[String]) -> usize {
    let mut max_hold = 0usize;
    for s in stops {
        let max_check = (s.len().saturating_sub(1)).min(text.len());
        for k in (1..=max_check).rev() {
            let start = text.len() - k;
            if text.is_char_boundary(start) && s.starts_with(&text[start..]) {
                max_hold = max_hold.max(k);
                break;
            }
        }
    }
    max_hold
}

fn send_sse_delta(
    writer: &mut TcpStream,
    resp_id: &str,
    created: u64,
    model: &str,
    delta_text: &str,
    kind: EndpointKind,
) -> bool {
    if delta_text.is_empty() {
        return true;
    }
    let chunk = match kind {
        EndpointKind::Chat => format!(
            "data: {{\"id\":\"{}\",\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":\"{}\",\"choices\":[{{\"index\":0,\"delta\":{{\"content\":\"{}\"}},\"finish_reason\":null}}]}}\n\n",
            json_escape(resp_id),
            created,
            json_escape(model),
            json_escape(delta_text)
        ),
        EndpointKind::Completion => format!(
            "data: {{\"id\":\"{}\",\"object\":\"text_completion\",\"created\":{},\"model\":\"{}\",\"choices\":[{{\"index\":0,\"text\":\"{}\",\"finish_reason\":null}}]}}\n\n",
            json_escape(resp_id),
            created,
            json_escape(model),
            json_escape(delta_text)
        ),
    };
    writer.write_all(chunk.as_bytes()).is_ok() && writer.flush().is_ok()
}

/// Buffers incomplete trailing UTF-8 byte sequences across token boundaries.
#[derive(Default)]
struct Utf8StreamBuffer {
    pending: Vec<u8>,
}

impl Utf8StreamBuffer {
    fn push_bytes(&mut self, bytes: &[u8]) -> String {
        if bytes.is_empty() {
            return String::new();
        }
        self.pending.extend_from_slice(bytes);
        let mut out = String::new();

        loop {
            match std::str::from_utf8(&self.pending) {
                Ok(valid) => {
                    out.push_str(valid);
                    self.pending.clear();
                    break;
                }
                Err(err) => {
                    let valid_up_to = err.valid_up_to();
                    if valid_up_to > 0 {
                        // SAFETY: `valid_up_to` is guaranteed valid UTF-8 by `from_utf8`.
                        let valid_prefix =
                            unsafe { std::str::from_utf8_unchecked(&self.pending[..valid_up_to]) };
                        out.push_str(valid_prefix);
                        self.pending.drain(..valid_up_to);
                    }
                    match err.error_len() {
                        None => {
                            // Incomplete multi-byte sequence at end of buffer (1..=3 bytes): wait for next token.
                            break;
                        }
                        Some(bad_len) => {
                            out.push('\u{FFFD}');
                            self.pending.drain(..bad_len);
                        }
                    }
                }
            }
        }

        out
    }

    fn finish_lossy(&mut self) -> String {
        if self.pending.is_empty() {
            String::new()
        } else {
            let s = String::from_utf8_lossy(&self.pending).into_owned();
            self.pending.clear();
            s
        }
    }
}

// ---------------------------------------------------------------------------
// Minimal HTTP/1.1 Reader & Response Helpers
// ---------------------------------------------------------------------------

struct HttpRequest {
    method: String,
    path: String,
    headers: Vec<(String, String)>,
    body: Vec<u8>,
}

impl HttpRequest {
    fn header(&self, name_lower: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(name_lower))
            .map(|(_, v)| v.as_str())
    }

    fn path_without_query(&self) -> &str {
        self.path.split('?').next().unwrap_or(self.path.as_str())
    }

    fn wants_close(&self) -> bool {
        self.header("connection")
            .map(|v| v.eq_ignore_ascii_case("close"))
            .unwrap_or(false)
    }
}

fn read_http_request(
    reader: &mut BufReader<TcpStream>,
    writer: &mut TcpStream,
) -> Result<Option<HttpRequest>, String> {
    let mut request_line = String::new();
    loop {
        request_line.clear();
        let n = reader
            .read_line(&mut request_line)
            .map_err(|e| format!("failed to read request line: {e}"))?;
        if n == 0 {
            return Ok(None);
        }
        if !request_line.trim().is_empty() {
            break;
        }
    }

    let parts: Vec<&str> = request_line.split_whitespace().collect();
    if parts.len() < 2 {
        return Err("malformed HTTP request line".into());
    }
    let method = parts[0].to_uppercase();
    let path = parts[1].to_string();

    let mut headers = Vec::new();
    for _ in 0..MAX_HTTP_HEADERS {
        let mut line = String::new();
        let n = reader
            .read_line(&mut line)
            .map_err(|e| format!("failed to read HTTP header: {e}"))?;
        if n == 0 || line == "\r\n" || line == "\n" {
            break;
        }
        if let Some((k, v)) = line.split_once(':') {
            headers.push((k.trim().to_ascii_lowercase(), v.trim().to_string()));
        }
    }

    // Acknowledge `Expect: 100-continue` before reading body
    if headers
        .iter()
        .any(|(k, v)| k == "expect" && v.to_ascii_lowercase().contains("100-continue"))
    {
        let _ = writer.write_all(b"HTTP/1.1 100 Continue\r\n\r\n");
        let _ = writer.flush();
    }

    let is_chunked = headers
        .iter()
        .any(|(k, v)| k == "transfer-encoding" && v.to_ascii_lowercase().contains("chunked"));

    let body = if is_chunked {
        read_chunked_body(reader)?
    } else if let Some((_, cl_str)) = headers.iter().find(|(k, _)| k == "content-length") {
        let len: usize = cl_str
            .parse()
            .map_err(|_| format!("invalid Content-Length: {cl_str}"))?;
        if len > MAX_HTTP_BODY_BYTES {
            return Err(format!("request body ({len} bytes) exceeds 16 MiB limit"));
        }
        let mut buf = vec![0u8; len];
        reader
            .read_exact(&mut buf)
            .map_err(|e| format!("failed to read HTTP body: {e}"))?;
        buf
    } else {
        Vec::new()
    };

    Ok(Some(HttpRequest {
        method,
        path,
        headers,
        body,
    }))
}

fn read_chunked_body(reader: &mut BufReader<TcpStream>) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    loop {
        let mut size_line = String::new();
        let n = reader
            .read_line(&mut size_line)
            .map_err(|e| format!("chunked read error: {e}"))?;
        if n == 0 {
            return Err("unexpected EOF in chunked body".into());
        }
        let hex_part = size_line.trim().split(';').next().unwrap_or("").trim();
        let chunk_size = usize::from_str_radix(hex_part, 16)
            .map_err(|_| format!("invalid chunk size: {hex_part}"))?;
        if chunk_size == 0 {
            // Consume trailing CRLF / trailer lines up to blank line
            loop {
                let mut tr = String::new();
                let tn = reader.read_line(&mut tr).unwrap_or(0);
                if tn == 0 || tr == "\r\n" || tr == "\n" {
                    break;
                }
            }
            break;
        }
        if out.len() + chunk_size > MAX_HTTP_BODY_BYTES {
            return Err("chunked request body exceeds 16 MiB limit".into());
        }
        let cur = out.len();
        out.resize(cur + chunk_size, 0);
        reader
            .read_exact(&mut out[cur..cur + chunk_size])
            .map_err(|e| format!("chunk read error: {e}"))?;
        let mut crlf = String::new();
        let _ = reader.read_line(&mut crlf);
    }
    Ok(out)
}

fn write_json_response(
    writer: &mut TcpStream,
    status: u16,
    reason: &str,
    body: &str,
    close: bool,
) -> io::Result<()> {
    let conn = if close { "close" } else { "keep-alive" };
    let header = format!(
        "HTTP/1.1 {} {}\r\nContent-Type: application/json; charset=utf-8\r\nContent-Length: {}\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Headers: Authorization, Content-Type\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nConnection: {}\r\n\r\n",
        status,
        reason,
        body.len(),
        conn
    );
    writer.write_all(header.as_bytes())?;
    writer.write_all(body.as_bytes())?;
    writer.flush()
}

fn write_json_error(
    writer: &mut TcpStream,
    status: u16,
    reason: &str,
    message: &str,
    err_type: &str,
    close: bool,
) -> io::Result<()> {
    let body = format!(
        "{{\"error\":{{\"message\":\"{}\",\"type\":\"{}\",\"code\":null}}}}",
        json_escape(message),
        json_escape(err_type)
    );
    write_json_response(writer, status, reason, &body, close)
}

fn write_empty_cors_response(writer: &mut TcpStream, close: bool) -> io::Result<()> {
    let conn = if close { "close" } else { "keep-alive" };
    let resp = format!(
        "HTTP/1.1 204 No Content\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Headers: Authorization, Content-Type, OpenAI-Beta\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nContent-Length: 0\r\nConnection: {}\r\n\r\n",
        conn
    );
    writer.write_all(resp.as_bytes())?;
    writer.flush()
}

fn write_sse_headers(writer: &mut TcpStream) -> io::Result<()> {
    let resp = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\nCache-Control: no-cache\r\nX-Accel-Buffering: no\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n";
    writer.write_all(resp.as_bytes())?;
    writer.flush()
}

fn unix_timestamp_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

// ---------------------------------------------------------------------------
// Minimal RFC 8259 JSON Parser & Escaper (zero external dependencies)
// ---------------------------------------------------------------------------

/// Escape a UTF-8 string for embedding inside JSON quotes `"..."`.
pub(crate) fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 4);
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{0008}' => out.push_str("\\b"),
            '\u{000C}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out
}

/// Minimal DOM representation of a parsed JSON document.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum JsonValue {
    Null,
    Bool(bool),
    Number(f64),
    String(String),
    Array(Vec<JsonValue>),
    Object(Vec<(String, JsonValue)>),
}

impl JsonValue {
    pub(crate) fn get(&self, key: &str) -> Option<&JsonValue> {
        match self {
            JsonValue::Object(entries) => {
                entries.iter().rev().find(|(k, _)| k == key).map(|(_, v)| v)
            }
            _ => None,
        }
    }

    pub(crate) fn as_str(&self) -> Option<&str> {
        match self {
            JsonValue::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub(crate) fn as_bool(&self) -> Option<bool> {
        match self {
            JsonValue::Bool(b) => Some(*b),
            _ => None,
        }
    }

    pub(crate) fn as_f64(&self) -> Option<f64> {
        match self {
            JsonValue::Number(n) => Some(*n),
            _ => None,
        }
    }

    pub(crate) fn as_array(&self) -> Option<&[JsonValue]> {
        match self {
            JsonValue::Array(a) => Some(a.as_slice()),
            _ => None,
        }
    }

    #[cfg(test)]
    pub(crate) fn as_object(&self) -> Option<&[(String, JsonValue)]> {
        match self {
            JsonValue::Object(o) => Some(o.as_slice()),
            _ => None,
        }
    }

    /// Serialize `JsonValue` back to compact RFC 8259 JSON text.
    pub(crate) fn to_json_string(&self) -> String {
        let mut out = String::new();
        self.write_json(&mut out);
        out
    }

    fn write_json(&self, out: &mut String) {
        match self {
            JsonValue::Null => out.push_str("null"),
            JsonValue::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            JsonValue::Number(n) => {
                if n.is_finite() {
                    if n.fract() == 0.0 && *n >= (i64::MIN as f64) && *n <= (i64::MAX as f64) {
                        out.push_str(&(*n as i64).to_string());
                    } else {
                        out.push_str(&n.to_string());
                    }
                } else {
                    out.push_str("null");
                }
            }
            JsonValue::String(s) => {
                out.push('"');
                out.push_str(&json_escape(s));
                out.push('"');
            }
            JsonValue::Array(items) => {
                out.push('[');
                for (i, item) in items.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    item.write_json(out);
                }
                out.push(']');
            }
            JsonValue::Object(entries) => {
                out.push('{');
                for (i, (k, v)) in entries.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    out.push('"');
                    out.push_str(&json_escape(k));
                    out.push_str("\":");
                    v.write_json(out);
                }
                out.push('}');
            }
        }
    }
}

/// Parse UTF-8 JSON bytes into a `JsonValue`.
pub(crate) fn parse_json_bytes(bytes: &[u8]) -> Result<JsonValue, String> {
    let text = std::str::from_utf8(bytes).map_err(|e| format!("request body is not UTF-8: {e}"))?;
    let mut parser = JsonParser {
        bytes: text.as_bytes(),
        pos: 0,
    };
    let val = parser.parse_value()?;
    parser.skip_ws();
    if parser.pos != parser.bytes.len() {
        return Err(format!(
            "trailing characters after JSON at byte {}",
            parser.pos
        ));
    }
    Ok(val)
}

struct JsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonParser<'a> {
    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len()
            && matches!(self.bytes[self.pos], b' ' | b'\t' | b'\r' | b'\n')
        {
            self.pos += 1;
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn parse_value(&mut self) -> Result<JsonValue, String> {
        self.skip_ws();
        match self.peek() {
            Some(b'{') => self.parse_object(),
            Some(b'[') => self.parse_array(),
            Some(b'"') => self.parse_string().map(JsonValue::String),
            Some(b't') => self.expect_literal(b"true", JsonValue::Bool(true)),
            Some(b'f') => self.expect_literal(b"false", JsonValue::Bool(false)),
            Some(b'n') => self.expect_literal(b"null", JsonValue::Null),
            Some(b'-' | b'0'..=b'9') => self.parse_number(),
            Some(ch) => Err(format!(
                "unexpected JSON token '{}' at byte {}",
                ch as char, self.pos
            )),
            None => Err("unexpected end of JSON input".into()),
        }
    }

    fn expect_literal(&mut self, lit: &[u8], out: JsonValue) -> Result<JsonValue, String> {
        if self.bytes[self.pos..].starts_with(lit) {
            self.pos += lit.len();
            Ok(out)
        } else {
            Err(format!("invalid JSON literal at byte {}", self.pos))
        }
    }

    fn parse_object(&mut self) -> Result<JsonValue, String> {
        self.pos += 1; // '{'
        self.skip_ws();
        let mut entries = Vec::new();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(JsonValue::Object(entries));
        }
        loop {
            self.skip_ws();
            if self.peek() != Some(b'"') {
                return Err(format!("expected object key string at byte {}", self.pos));
            }
            let key = self.parse_string()?;
            self.skip_ws();
            if self.peek() != Some(b':') {
                return Err(format!("expected ':' after key at byte {}", self.pos));
            }
            self.pos += 1;
            let val = self.parse_value()?;
            entries.push((key, val));
            self.skip_ws();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                }
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(JsonValue::Object(entries));
                }
                _ => {
                    return Err(format!(
                        "expected ',' or '}}' in object at byte {}",
                        self.pos
                    ))
                }
            }
        }
    }

    fn parse_array(&mut self) -> Result<JsonValue, String> {
        self.pos += 1; // '['
        self.skip_ws();
        let mut items = Vec::new();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(JsonValue::Array(items));
        }
        loop {
            let item = self.parse_value()?;
            items.push(item);
            self.skip_ws();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                }
                Some(b']') => {
                    self.pos += 1;
                    return Ok(JsonValue::Array(items));
                }
                _ => return Err(format!("expected ',' or ']' in array at byte {}", self.pos)),
            }
        }
    }

    fn parse_string(&mut self) -> Result<String, String> {
        self.pos += 1; // opening '"'
        let mut out = String::new();
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == b'"' {
                self.pos += 1;
                return Ok(out);
            }
            if b == b'\\' {
                self.pos += 1;
                let esc = *self
                    .bytes
                    .get(self.pos)
                    .ok_or_else(|| "unterminated string escape".to_string())?;
                self.pos += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'b' => out.push('\u{0008}'),
                    b'f' => out.push('\u{000C}'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        let hi = self.read_hex4()?;
                        if (0xD800..=0xDBFF).contains(&hi) {
                            // UTF-16 surrogate pair `\uD8xx\uDCxx`
                            if self.bytes.get(self.pos..self.pos + 2) != Some(b"\\u") {
                                return Err("unpaired UTF-16 high surrogate in JSON string".into());
                            }
                            self.pos += 2;
                            let lo = self.read_hex4()?;
                            if !(0xDC00..=0xDFFF).contains(&lo) {
                                return Err("invalid UTF-16 low surrogate in JSON string".into());
                            }
                            let cp =
                                0x10000 + (((hi as u32 - 0xD800) << 10) | (lo as u32 - 0xDC00));
                            let ch = char::from_u32(cp)
                                .ok_or_else(|| "invalid Unicode scalar".to_string())?;
                            out.push(ch);
                        } else {
                            let ch = char::from_u32(hi as u32)
                                .ok_or_else(|| "invalid \\uXXXX scalar".to_string())?;
                            out.push(ch);
                        }
                    }
                    other => return Err(format!("invalid JSON escape '\\{}'", other as char)),
                }
            } else {
                // Decode valid UTF-8 scalar directly from `self.bytes[self.pos..]`
                let rest = unsafe { std::str::from_utf8_unchecked(&self.bytes[self.pos..]) };
                let ch = rest.chars().next().unwrap();
                if (ch as u32) < 0x20 {
                    return Err("unescaped control character in JSON string".into());
                }
                out.push(ch);
                self.pos += ch.len_utf8();
            }
        }
        Err("unterminated JSON string".into())
    }

    fn read_hex4(&mut self) -> Result<u16, String> {
        let slice = self
            .bytes
            .get(self.pos..self.pos + 4)
            .ok_or_else(|| "truncated \\uXXXX escape".to_string())?;
        let s = std::str::from_utf8(slice).map_err(|_| "invalid hex escape".to_string())?;
        let v = u16::from_str_radix(s, 16).map_err(|_| format!("invalid hex digits: {s}"))?;
        self.pos += 4;
        Ok(v)
    }

    fn parse_number(&mut self) -> Result<JsonValue, String> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        while let Some(b'0'..=b'9') = self.peek() {
            self.pos += 1;
        }
        if self.peek() == Some(b'.') {
            self.pos += 1;
            while let Some(b'0'..=b'9') = self.peek() {
                self.pos += 1;
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            while let Some(b'0'..=b'9') = self.peek() {
                self.pos += 1;
            }
        }
        let s = unsafe { std::str::from_utf8_unchecked(&self.bytes[start..self.pos]) };
        let n: f64 = s.parse().map_err(|_| format!("invalid JSON number: {s}"))?;
        if !n.is_finite() {
            return Err(format!("JSON number out of finite range: {s}"));
        }
        Ok(JsonValue::Number(n))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compute;
    use crate::layers::attention::MultiHeadAttention;
    use crate::layers::bitlinear::BitLinear;
    use crate::layers::model::OutputProjection;
    use crate::layers::rmsnorm::RmsNorm;
    use crate::layers::swiglu::SwiGLU;
    use crate::layers::transformer::TransformerBlock;
    use crate::tensor::{f32_to_f16, EmbeddingTable, Ternary, TernaryTensor};
    use crate::tokenizer::TokenType;

    fn build_tiny_test_server(api_key: Option<&str>) -> (Arc<OpenAiServer>, ServerHandle) {
        // 256 byte-level GPT-2 tokens (`0..256`) + 8 control/word tokens (`256..264`)
        // so `cortex_grammar::TokenIndex::from_vocab` verifies full `0x00..=0xFF` byte coverage.
        let vocab_size = 264usize;
        let embed_dim = 128usize;
        let inter = 128usize;
        let backend = compute::detect();

        let make_w = |rows: usize, cols: usize, salt: usize| -> BitLinear {
            let vals: Vec<Ternary> = (0..rows * cols)
                .map(|i| match (i * 17 + salt) % 3 {
                    0 => Ternary::Neg,
                    1 => Ternary::Zero,
                    _ => Ternary::Pos,
                })
                .collect();
            BitLinear::with_backend(
                TernaryTensor::pack(&vals, rows, cols),
                0.03,
                backend.clone(),
            )
        };

        let attn = MultiHeadAttention::new(
            make_w(embed_dim, embed_dim, 1),
            make_w(embed_dim, embed_dim, 2),
            make_w(embed_dim, embed_dim, 3),
            make_w(embed_dim, embed_dim, 4),
            2,
            2,
            64,
            10_000.0,
        );
        let ffn = SwiGLU::new(
            make_w(inter, embed_dim, 5),
            make_w(inter, embed_dim, 6),
            make_w(embed_dim, inter, 7),
        );
        let block = TransformerBlock::new(
            RmsNorm::new(vec![1.0; embed_dim], 1e-5),
            attn,
            RmsNorm::new(vec![1.0; embed_dim], 1e-5),
            ffn,
        );

        let emb_f16: Vec<u16> = (0..vocab_size * embed_dim)
            .map(|i| f32_to_f16((((i * 13 + 5) % 97) as f32 - 48.0) * 0.01))
            .collect();
        let emb = EmbeddingTable::from_f16(emb_f16, vocab_size, embed_dim);
        let model = TransformerModel::with_embedding_table(
            emb,
            vec![block],
            RmsNorm::new(vec![1.0; embed_dim], 1e-5),
            OutputProjection::TiedEmbedding,
        );

        let mut vocab: Vec<String> = (0..256u16)
            .map(|b| crate::tokenizer::gpt2_byte_to_char(b as u8).to_string())
            .collect();
        let mut types = vec![TokenType::Normal; 256];
        for (tok_str, ttype) in [
            ("<|endoftext|>", TokenType::Control), // 256 (BOS == EOS, Falcon3 style)
            ("<|user|>", TokenType::Control),      // 257
            ("<|assistant|>", TokenType::Control), // 258
            ("<|system|>", TokenType::Control),    // 259
            ("Paris", TokenType::Normal),          // 260
            ("Lyon", TokenType::Normal),           // 261
            ("true", TokenType::Normal),           // 262
            ("false", TokenType::Normal),          // 263
        ] {
            vocab.push(tok_str.to_string());
            types.push(ttype);
        }

        let tok = Tokenizer::from_parts_gpt2(vocab, types, 256, 256, &[]).unwrap();

        let cfg = ServerConfig {
            model_id: "falcon3-7b-instruct-1.58bit".to_string(),
            max_seq_len: 1024,
            default_max_tokens: 8,
            api_key: api_key.map(|s| s.to_string()),
            force_raw_template: false,
            model_name_hint: Some("Falcon3-7B-Instruct-1.58bit".to_string()),
        };

        let server = OpenAiServer::new(model, tok, cfg);
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind ephemeral port");
        let handle = server.spawn(listener).expect("spawn server");
        (server, handle)
    }

    fn send_raw_http(addr: SocketAddr, raw_req: &str) -> String {
        send_raw_http_timeout(addr, raw_req, Duration::from_secs(10))
    }

    fn send_raw_http_timeout(addr: SocketAddr, raw_req: &str, timeout: Duration) -> String {
        let mut stream = TcpStream::connect(addr).expect("connect to test server");
        stream.set_read_timeout(Some(timeout)).unwrap();
        stream.write_all(raw_req.as_bytes()).unwrap();
        stream.flush().unwrap();
        let mut resp = String::new();
        stream.read_to_string(&mut resp).unwrap();
        resp
    }

    #[test]
    fn json_parser_handles_escapes_surrogates_and_nested_objects() {
        let raw = br#"{"model":"test","messages":[{"role":"user","content":"Hi \uD83D\uDE80\n\"quote\""}],"temperature":0.0,"stream":true}"#;
        let val = parse_json_bytes(raw).unwrap();
        assert_eq!(val.get("model").unwrap().as_str(), Some("test"));
        assert_eq!(val.get("stream").unwrap().as_bool(), Some(true));
        let msg0 = &val.get("messages").unwrap().as_array().unwrap()[0];
        assert_eq!(
            msg0.get("content").unwrap().as_str(),
            Some("Hi 🚀\n\"quote\"")
        );
    }

    #[test]
    fn utf8_stream_buffer_reassembles_split_multibyte_characters() {
        let mut buf = Utf8StreamBuffer::default();
        // '🚀' = [0xF0, 0x9F, 0x9A, 0x80] split across 2 tokens
        assert_eq!(buf.push_bytes(&[b'A', 0xF0, 0x9F]), "A");
        assert_eq!(buf.push_bytes(&[0x9A, 0x80, b'!']), "🚀!");
        assert_eq!(buf.finish_lossy(), "");
    }

    #[test]
    fn openai_http_models_chat_prefix_cache_and_sse_streaming_end_to_end() {
        let (_srv, handle) = build_tiny_test_server(None);
        let addr = handle.local_addr();

        // 1. GET /v1/models
        let models_resp = send_raw_http(
            addr,
            "GET /v1/models HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
        );
        assert!(models_resp.starts_with("HTTP/1.1 200 OK"), "{models_resp}");
        let models_body = models_resp.split("\r\n\r\n").nth(1).unwrap();
        let models_json = parse_json_bytes(models_body.as_bytes()).unwrap();
        assert_eq!(models_json.get("object").unwrap().as_str(), Some("list"));
        assert_eq!(
            models_json.get("data").unwrap().as_array().unwrap()[0]
                .get("id")
                .unwrap()
                .as_str(),
            Some("falcon3-7b-instruct-1.58bit")
        );

        // 2. POST /v1/chat/completions (non-streaming, content array parts)
        let body1 = r#"{"model":"custom-alias","messages":[{"role":"system","content":"Hi"},{"role":"user","content":[{"type":"text","text":"Hi"}]}],"temperature":0.0,"max_completion_tokens":4}"#;
        let req1 = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            body1.len(),
            body1
        );
        let resp1 = send_raw_http(addr, &req1);
        assert!(resp1.starts_with("HTTP/1.1 200 OK"), "{resp1}");
        let json1 = parse_json_bytes(resp1.split("\r\n\r\n").nth(1).unwrap().as_bytes()).unwrap();
        assert_eq!(
            json1.get("object").unwrap().as_str(),
            Some("chat.completion")
        );
        assert_eq!(json1.get("model").unwrap().as_str(), Some("custom-alias"));
        let content1 = json1.get("choices").unwrap().as_array().unwrap()[0]
            .get("message")
            .unwrap()
            .get("content")
            .unwrap()
            .as_str()
            .unwrap()
            .to_string();
        assert!(!content1.is_empty());

        // 3. Multi-turn follow-up reusing the Turn 1 KV-cache prefix!
        let body2 = format!(
            "{{\"messages\":[{{\"role\":\"system\",\"content\":\"Hi\"}},{{\"role\":\"user\",\"content\":\"Hi\"}},{{\"role\":\"assistant\",\"content\":\"{}\"}},{{\"role\":\"user\",\"content\":\"Hi\"}}],\"temperature\":0.0,\"max_tokens\":3}}",
            json_escape(&content1)
        );
        let req2 = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            body2.len(),
            body2
        );
        let resp2 = send_raw_http(addr, &req2);
        assert!(resp2.starts_with("HTTP/1.1 200 OK"), "{resp2}");
        let json2 = parse_json_bytes(resp2.split("\r\n\r\n").nth(1).unwrap().as_bytes()).unwrap();
        let reused = json2
            .get("timings")
            .unwrap()
            .get("cached_prefix_tokens")
            .unwrap()
            .as_f64()
            .unwrap();
        assert!(
            reused >= 6.0,
            "expected multi-turn KV prefix reuse > 0, got {reused}"
        );

        // 4. POST /v1/chat/completions with `stream: true` + `stream_options.include_usage: true`
        let body3 = r#"{"messages":[{"role":"user","content":"Hi"}],"temperature":0.0,"max_tokens":3,"stream":true,"stream_options":{"include_usage":true}}"#;
        let req3 = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
            body3.len(),
            body3
        );
        let resp3 = send_raw_http(addr, &req3);
        assert!(resp3.starts_with("HTTP/1.1 200 OK"), "{resp3}");
        assert!(resp3.contains("Content-Type: text/event-stream"));
        assert!(resp3.contains("\"object\":\"chat.completion.chunk\""));
        assert!(resp3.contains("\"usage\":{"));
        assert!(resp3.ends_with("data: [DONE]\n\n"));

        handle.shutdown();
    }

    #[test]
    fn openai_http_api_key_rejects_unauthorized_requests() {
        let (_srv, handle) = build_tiny_test_server(Some("secret-token"));
        let addr = handle.local_addr();

        let unauth = send_raw_http(
            addr,
            "GET /v1/models HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
        );
        assert!(unauth.starts_with("HTTP/1.1 401 Unauthorized"), "{unauth}");

        let unauth_health = send_raw_http(
            addr,
            "GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
        );
        assert!(
            unauth_health.starts_with("HTTP/1.1 401 Unauthorized"),
            "{unauth_health}"
        );

        let ok = send_raw_http(
            addr,
            "GET /v1/models HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer secret-token\r\nConnection: close\r\n\r\n",
        );
        assert!(ok.starts_with("HTTP/1.1 200 OK"), "{ok}");

        let ok_health = send_raw_http(
            addr,
            "GET /health HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer secret-token\r\nConnection: close\r\n\r\n",
        );
        assert!(ok_health.starts_with("HTTP/1.1 200 OK"), "{ok_health}");

        handle.shutdown();
    }

    #[test]
    fn multislice_capabilities_health_models_metadata_tokenize_and_sse_usage_contract() {
        let (srv, handle) = build_tiny_test_server(None);
        srv.set_model_metadata(
            32768,
            Some("ggml-model-i2_s.gguf".to_string()),
            Some("612ab67d4c5fb77d9f810eb521eb4a477dae46df1a85ca501018490e2dac35c6".to_string()),
        );
        let addr = handle.local_addr();

        // 1. GET /v1/capabilities
        let cap_resp = send_raw_http(
            addr,
            "GET /v1/capabilities HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
        );
        assert!(cap_resp.starts_with("HTTP/1.1 200 OK"), "{cap_resp}");
        let cap_json =
            parse_json_bytes(cap_resp.split("\r\n\r\n").nth(1).unwrap().as_bytes()).unwrap();
        assert_eq!(cap_json.get("engine").unwrap().as_str(), Some("ternary-rs"));
        assert_eq!(cap_json.get("version").unwrap().as_str(), Some("1.1.0"));
        let feats = cap_json.get("features").unwrap();
        assert_eq!(feats.get("streaming").unwrap().as_bool(), Some(true));
        assert_eq!(feats.get("tools").unwrap().as_bool(), Some(true));
        assert_eq!(feats.get("response_format").unwrap().as_bool(), Some(true));
        assert_eq!(feats.get("tokenize").unwrap().as_bool(), Some(true));
        assert_eq!(feats.get("prefix_cache").unwrap().as_bool(), Some(true));

        // 2. GET /health
        let health_resp = send_raw_http(
            addr,
            "GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
        );
        let health_json =
            parse_json_bytes(health_resp.split("\r\n\r\n").nth(1).unwrap().as_bytes()).unwrap();
        assert_eq!(health_json.get("status").unwrap().as_str(), Some("ready"));
        assert!(health_json.get("uptime_secs").unwrap().as_f64().is_some());

        // 3. GET /v1/models provenance fields
        let models_resp = send_raw_http(
            addr,
            "GET /v1/models HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
        );
        let models_json =
            parse_json_bytes(models_resp.split("\r\n\r\n").nth(1).unwrap().as_bytes()).unwrap();
        let m0 = &models_json.get("data").unwrap().as_array().unwrap()[0];
        assert_eq!(m0.get("context_length").unwrap().as_f64(), Some(1024.0));
        assert_eq!(
            m0.get("trained_context_length").unwrap().as_f64(),
            Some(32768.0)
        );
        assert_eq!(
            m0.get("weights_file").unwrap().as_str(),
            Some("ggml-model-i2_s.gguf")
        );
        assert_eq!(
            m0.get("weights_sha256").unwrap().as_str(),
            Some("612ab67d4c5fb77d9f810eb521eb4a477dae46df1a85ca501018490e2dac35c6")
        );

        // 4. POST /v1/tokenize (Cortex 1:1 `{"text", "add_bos"}` + `input_too_long` overflow check)
        let tok_no_bos = r#"{"text":"Hi","add_bos":false}"#;
        let tok_no_bos_req = format!(
            "POST /v1/tokenize HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            tok_no_bos.len(),
            tok_no_bos
        );
        let tok_no_bos_resp = send_raw_http(addr, &tok_no_bos_req);
        assert!(
            tok_no_bos_resp.starts_with("HTTP/1.1 200 OK"),
            "{tok_no_bos_resp}"
        );
        let tok_no_bos_json =
            parse_json_bytes(tok_no_bos_resp.split("\r\n\r\n").nth(1).unwrap().as_bytes()).unwrap();
        assert_eq!(tok_no_bos_json.get("count").unwrap().as_f64(), Some(2.0));

        let tok_body = r#"{"text":"Hi","add_bos":true}"#;
        let tok_req = format!(
            "POST /v1/tokenize HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            tok_body.len(),
            tok_body
        );
        let tok_resp = send_raw_http(addr, &tok_req);
        assert!(tok_resp.starts_with("HTTP/1.1 200 OK"), "{tok_resp}");
        let tok_json =
            parse_json_bytes(tok_resp.split("\r\n\r\n").nth(1).unwrap().as_bytes()).unwrap();
        assert_eq!(tok_json.get("count").unwrap().as_f64(), Some(3.0));
        assert_eq!(tok_json.get("tokens").unwrap().as_array().unwrap().len(), 3);

        let too_long_text = "Hi".repeat(1040);
        let too_long_body = format!("{{\"text\":\"{too_long_text}\",\"add_bos\":true}}");
        let too_long_req = format!(
            "POST /v1/tokenize HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            too_long_body.len(),
            too_long_body
        );
        let too_long_resp = send_raw_http(addr, &too_long_req);
        assert!(
            too_long_resp.starts_with("HTTP/1.1 400 Bad Request"),
            "{too_long_resp}"
        );
        assert!(too_long_resp.contains("\"type\":\"input_too_long\""));

        // 5. SSE stream WITHOUT `stream_options` still terminates with `finish_reason`, `usage`, and `data: [DONE]`
        let sse_body = r#"{"messages":[{"role":"user","content":"Hi"}],"temperature":0.0,"max_tokens":2,"stream":true}"#;
        let sse_req = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
            sse_body.len(),
            sse_body
        );
        let sse_resp = send_raw_http(addr, &sse_req);
        assert!(sse_resp.contains("\"finish_reason\":"));
        assert!(sse_resp.contains("\"usage\":{\"prompt_tokens\":"));
        assert!(sse_resp.ends_with("data: [DONE]\n\n"));

        handle.shutdown();
    }

    #[test]
    fn constrained_response_format_json_object_and_json_schema_http_and_sse_contract() {
        let (_srv, handle) = build_tiny_test_server(None);
        let addr = handle.local_addr();

        // 1. Invalid `response_format` type -> HTTP 400 with `type: "invalid_response_format"`
        let bad_rf =
            r#"{"messages":[{"role":"user","content":"Hi"}],"response_format":{"type":"xml"}}"#;
        let bad_req = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            bad_rf.len(),
            bad_rf
        );
        let bad_resp = send_raw_http(addr, &bad_req);
        assert!(
            bad_resp.starts_with("HTTP/1.1 400 Bad Request"),
            "{bad_resp}"
        );
        assert!(
            bad_resp.contains("\"type\":\"invalid_response_format\""),
            "{bad_resp}"
        );

        // 2. Budget too small for required JSON Schema -> HTTP 400 `invalid_response_format`
        let tight_rf = r#"{"messages":[{"role":"user","content":"Hi"}],"max_tokens":1,"response_format":{"type":"json_object"}}"#;
        let tight_req = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            tight_rf.len(),
            tight_rf
        );
        let tight_resp = send_raw_http(addr, &tight_req);
        assert!(
            tight_resp.starts_with("HTTP/1.1 400 Bad Request"),
            "{tight_resp}"
        );
        assert!(
            tight_resp.contains("\"type\":\"invalid_response_format\""),
            "{tight_resp}"
        );

        // 3. Non-streaming `json_object` on random test weights -> mathematically valid JSON object!
        let obj_body = r#"{"messages":[{"role":"user","content":"Return an object"}],"temperature":0.7,"seed":42,"max_tokens":24,"response_format":{"type":"json_object"}}"#;
        let obj_req = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            obj_body.len(),
            obj_body
        );
        let obj_resp = send_raw_http(addr, &obj_req);
        assert!(obj_resp.starts_with("HTTP/1.1 200 OK"), "{obj_resp}");
        let obj_doc =
            parse_json_bytes(obj_resp.split("\r\n\r\n").nth(1).unwrap().as_bytes()).unwrap();
        let obj_content = obj_doc.get("choices").unwrap().as_array().unwrap()[0]
            .get("message")
            .unwrap()
            .get("content")
            .unwrap()
            .as_str()
            .unwrap();
        let parsed_obj = parse_json_bytes(obj_content.as_bytes())
            .unwrap_or_else(|e| panic!("expected valid JSON object, got {obj_content:?}: {e}"));
        assert!(
            parsed_obj.as_object().is_some(),
            "expected JSON object: {parsed_obj:?}"
        );
        assert!(obj_doc
            .get("cortex")
            .unwrap()
            .get("structured")
            .unwrap()
            .as_object()
            .is_some());

        // 4. Non-streaming `json_schema` -> strictly matches enum + boolean + required fields!
        let schema_body = r#"{
            "messages":[{"role":"system","content":"Be concise."},{"role":"user","content":"Capital?"}],
            "temperature":0.0,
            "max_tokens":32,
            "response_format":{
                "type":"json_schema",
                "json_schema":{
                    "name":"capital_answer",
                    "schema":{
                        "type":"object",
                        "properties":{
                            "city":{"type":"string","enum":["Paris","Lyon"]},
                            "ok":{"type":"boolean"}
                        },
                        "required":["city","ok"],
                        "additionalProperties":false
                    }
                }
            }
        }"#;
        let schema_req = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            schema_body.len(),
            schema_body
        );
        let schema_resp = send_raw_http(addr, &schema_req);
        assert!(schema_resp.starts_with("HTTP/1.1 200 OK"), "{schema_resp}");
        let schema_doc =
            parse_json_bytes(schema_resp.split("\r\n\r\n").nth(1).unwrap().as_bytes()).unwrap();
        let schema_content = schema_doc.get("choices").unwrap().as_array().unwrap()[0]
            .get("message")
            .unwrap()
            .get("content")
            .unwrap()
            .as_str()
            .unwrap();
        let parsed_schema = parse_json_bytes(schema_content.as_bytes())
            .unwrap_or_else(|e| panic!("expected valid schema JSON, got {schema_content:?}: {e}"));
        let city = parsed_schema.get("city").unwrap().as_str().unwrap();
        assert!(matches!(city, "Paris" | "Lyon"), "unexpected city: {city}");
        assert!(parsed_schema.get("ok").unwrap().as_bool().is_some());
        assert_eq!(parsed_schema.as_object().unwrap().len(), 2);

        // 5. Streaming SSE `json_schema` (`stream: true`) -> reassembled deltas form valid schema JSON!
        let sse_schema_body = schema_body.replacen(
            "\"max_tokens\":32,",
            "\"max_tokens\":32,\"stream\":true,",
            1,
        );
        let sse_schema_req = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
            sse_schema_body.len(),
            sse_schema_body
        );
        let sse_schema_resp = send_raw_http(addr, &sse_schema_req);
        assert!(
            sse_schema_resp.starts_with("HTTP/1.1 200 OK"),
            "{sse_schema_resp}"
        );
        assert!(sse_schema_resp.ends_with("data: [DONE]\n\n"));
        let sse_payload = sse_schema_resp.split("\r\n\r\n").nth(1).unwrap();
        let mut streamed_text = String::new();
        for line in sse_payload.lines() {
            if let Some(data) = line.strip_prefix("data: ") {
                if data == "[DONE]" {
                    break;
                }
                let chunk = parse_json_bytes(data.as_bytes()).unwrap();
                if let Some(piece) = chunk
                    .get("choices")
                    .and_then(|c| c.as_array())
                    .and_then(|a| a.first())
                    .and_then(|c0| c0.get("delta"))
                    .and_then(|d| d.get("content"))
                    .and_then(|s| s.as_str())
                {
                    streamed_text.push_str(piece);
                }
            }
        }
        let parsed_sse_schema = parse_json_bytes(streamed_text.as_bytes()).unwrap_or_else(|e| {
            panic!("expected valid streamed schema JSON, got {streamed_text:?}: {e}")
        });
        assert!(matches!(
            parsed_sse_schema.get("city").and_then(|v| v.as_str()),
            Some("Paris" | "Lyon")
        ));
        assert!(parsed_sse_schema
            .get("ok")
            .and_then(|v| v.as_bool())
            .is_some());

        handle.shutdown();
    }

    #[test]
    fn cortex_grammar_token_index_builds_cleanly_on_real_bitnet_and_falcon3_vocabularies() {
        for candidate in [
            r"F:\gguf models\ggml-model-i2_s.gguf",
            r"F:\gguf models\falcon3-7b-instruct-i2_s.gguf",
            r"F:\gguf models\Ternary-Bonsai-8B-PQ2_0.gguf",
        ] {
            let p = Path::new(candidate);
            if !p.exists() {
                continue;
            }
            let gguf = crate::gguf::GgufFile::open(p).expect("open real GGUF header");
            let tok = Tokenizer::from_gguf(&gguf).expect("load real GGUF tokenizer");
            let eos_ids = tok.eos_token_ids().to_vec();
            let idx = TokenIndex::from_vocab_bytes(tok.vocab_size(), &eos_ids, |id| {
                tok.decode_token_bytes(id, false)
            })
            .unwrap_or_else(|e| panic!("TokenIndex::from_vocab_bytes failed on {candidate}: {e}"));
            assert_eq!(idx.vocab_size(), tok.vocab_size());
            assert!(
                idx.exact_token(b"\"").is_some(),
                "expected literal ASCII double-quote token in {candidate}"
            );
            for &eos in &eos_ids {
                assert!(idx.is_eos(eos));
                assert!(idx.token_bytes(eos).is_none());
            }
        }
    }

    #[test]
    fn openai_tools_schema_constrained_non_streaming_sse_and_multiturn_history_contract() {
        let (_srv, handle) = build_tiny_test_server(None);
        let addr = handle.local_addr();

        // 1. Unknown `tool_choice` function name -> HTTP 400 `invalid_tools`
        let bad_tools = r#"{
            "messages":[{"role":"user","content":"Weather?"}],
            "tools":[{"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{}}}}],
            "tool_choice":{"type":"function","function":{"name":"missing_fn"}}
        }"#;
        let bad_req = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            bad_tools.len(),
            bad_tools
        );
        let bad_resp = send_raw_http(addr, &bad_req);
        assert!(
            bad_resp.starts_with("HTTP/1.1 400 Bad Request"),
            "{bad_resp}"
        );
        assert!(
            bad_resp.contains("\"type\":\"invalid_tools\""),
            "{bad_resp}"
        );

        // 2. Non-streaming `tool_choice: "required"` -> 100% schema-valid `tool_calls` + `finish_reason: "tool_calls"`
        let req_body = r#"{
            "messages":[{"role":"user","content":"Weather in Paris?"}],
            "temperature":0.6,
            "seed":7,
            "max_tokens":96,
            "tools":[{
                "type":"function",
                "function":{
                    "name":"get_weather",
                    "description":"Get city weather",
                    "parameters":{
                        "type":"object",
                        "properties":{
                            "city":{"type":"string","enum":["Paris","Lyon"]},
                            "metric":{"type":"boolean"}
                        },
                        "required":["city","metric"],
                        "additionalProperties":false
                    }
                }
            }],
            "tool_choice":"required"
        }"#;
        let http_req = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            req_body.len(),
            req_body
        );
        let resp = send_raw_http(addr, &http_req);
        assert!(resp.starts_with("HTTP/1.1 200 OK"), "{resp}");
        let doc = parse_json_bytes(resp.split("\r\n\r\n").nth(1).unwrap().as_bytes()).unwrap();
        let choice0 = &doc.get("choices").unwrap().as_array().unwrap()[0];
        assert_eq!(
            choice0.get("finish_reason").unwrap().as_str(),
            Some("tool_calls")
        );
        let msg = choice0.get("message").unwrap();
        assert_eq!(msg.get("content"), Some(&JsonValue::Null));
        let tcs = msg.get("tool_calls").unwrap().as_array().unwrap();
        assert_eq!(tcs.len(), 1);
        assert_eq!(tcs[0].get("type").unwrap().as_str(), Some("function"));
        let fn_obj = tcs[0].get("function").unwrap();
        assert_eq!(fn_obj.get("name").unwrap().as_str(), Some("get_weather"));
        let args_str = fn_obj.get("arguments").unwrap().as_str().unwrap();
        let args_json = parse_json_bytes(args_str.as_bytes())
            .unwrap_or_else(|e| panic!("expected valid tool arguments JSON {args_str:?}: {e}"));
        assert!(matches!(
            args_json.get("city").and_then(|v| v.as_str()),
            Some("Paris" | "Lyon")
        ));
        assert!(args_json.get("metric").and_then(|v| v.as_bool()).is_some());

        // 3. Streaming SSE (`stream: true`) with explicit function `tool_choice` -> emits `delta.tool_calls`
        let sse_body = req_body.replacen(
            "\"tool_choice\":\"required\"",
            "\"stream\":true,\"tool_choice\":{\"type\":\"function\",\"function\":{\"name\":\"get_weather\"}}",
            1,
        );
        let sse_req = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
            sse_body.len(),
            sse_body
        );
        let sse_resp = send_raw_http(addr, &sse_req);
        assert!(sse_resp.starts_with("HTTP/1.1 200 OK"), "{sse_resp}");
        assert!(sse_resp.contains("\"delta\":{\"tool_calls\":["));
        assert!(sse_resp.contains("\"finish_reason\":\"tool_calls\""));
        assert!(sse_resp.ends_with("data: [DONE]\n\n"));

        // 4. Multi-turn follow-up carrying `assistant.tool_calls` + `role: "tool"` result
        let followup_body = format!(
            r#"{{
                "messages":[
                    {{"role":"user","content":"Weather in Paris?"}},
                    {{"role":"assistant","content":null,"tool_calls":[{{"id":"call_0","type":"function","function":{{"name":"get_weather","arguments":"{}"}}}}]}},
                    {{"role":"tool","tool_call_id":"call_0","content":"{{\"temp_c\":19}}"}}
                ],
                "max_tokens":4,
                "tool_choice":"none"
            }}"#,
            json_escape(args_str)
        );
        let followup_req = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            followup_body.len(),
            followup_body
        );
        let followup_resp = send_raw_http(addr, &followup_req);
        assert!(
            followup_resp.starts_with("HTTP/1.1 200 OK"),
            "{followup_resp}"
        );

        handle.shutdown();
    }

    #[test]
    fn falcon3_native_tools_prompt_and_history_formatting() {
        let tools_raw = r#"[{"type":"function","function":{"name":"WebFetch","description":"Fetch URL","parameters":{"type":"object","properties":{"url":{"type":"string"}},"required":["url"],"additionalProperties":false}}},{"type":"function","function":{"name":"send_capsule","description":"Send capsule","parameters":{"type":"object","properties":{"to":{"type":"string"}},"required":["to"]}}}]"#;
        let defs = grammar_tools::parse_tools_json_str(Some(tools_raw)).unwrap();

        // 1. Falcon3Role Auto uses `<tools>[...]</tools>` + `<tool_call>[...]</tool_call>`
        let f3_auto =
            build_tools_instruction(&defs, &ToolChoice::Auto, ChatTemplate::Falcon3Role).unwrap();
        assert!(
            f3_auto.contains("<tools>[{\"type\":\"function\",\"function\":{\"name\":\"WebFetch\"")
        );
        assert!(f3_auto.contains("]</tools>"));
        assert!(f3_auto.contains("<tool_call>[\n"));
        assert!(f3_auto.contains("]</tool_call>"));
        assert!(!f3_auto.contains("Available tools:\n"));

        // 2. Falcon3Role Function filters `<tools>[...]</tools>` to target tool and requests direct JSON array
        let f3_fn = build_tools_instruction(
            &defs,
            &ToolChoice::Function("WebFetch".to_string()),
            ChatTemplate::Falcon3Role,
        )
        .unwrap();
        assert!(f3_fn.contains("\"name\":\"WebFetch\""));
        assert!(!f3_fn.contains("\"name\":\"send_capsule\""));
        assert!(f3_fn.contains("[{\"name\": \"WebFetch\""));

        // 3. ChatMl uses Qwen3 `# Tools` + `<tools>\n...\n</tools>` + `<tool_call>\n{...}\n</tool_call>`
        let q3_auto =
            build_tools_instruction(&defs, &ToolChoice::Auto, ChatTemplate::ChatMl).unwrap();
        assert!(q3_auto.starts_with("# Tools\n\n"));
        assert!(q3_auto.contains("<tools>\n{\"type\":\"function\""));
        assert!(q3_auto.contains("\n</tools>\n\n"));
        assert!(q3_auto.contains("<tool_call>\n{\"name\": <function-name>"));

        // 3b. Non-Falcon/non-ChatML templates continue using Cortex's generic instruction
        let generic =
            build_tools_instruction(&defs, &ToolChoice::Auto, ChatTemplate::BitNetRoleEot).unwrap();
        assert!(generic.contains("Available tools:\n"));

        // 4. Falcon3Role assistant tool_calls history formats as `<tool_call>[...]</tool_call>` array
        let hist = format_assistant_tool_calls_for_template(
            ChatTemplate::Falcon3Role,
            Some("Fetching feed."),
            &[("WebFetch", "{\"url\":\"https://example.com\"}")],
        );
        assert_eq!(
            hist,
            "Fetching feed.\n<tool_call>[{\"name\":\"WebFetch\",\"arguments\":{\"url\":\"https://example.com\"}}]</tool_call>"
        );

        // 5. Falcon3Role tool results wrap inside `<tool_response>...</tool_response>`
        let tr = format_tool_result_for_template(
            ChatTemplate::Falcon3Role,
            Some("{\"ok\":true}"),
            Some("call_0"),
        );
        assert!(tr.starts_with("<tool_response>\n{\"ok\":true}"));
        assert!(tr.ends_with("</tool_response>"));
    }

    #[test]
    #[ignore]
    fn repro_falcon3_2turn_webfetch() {
        let model_path = r"F:\gguf models\falcon3-7b-instruct-i2_s.gguf";
        if !Path::new(model_path).exists() {
            return;
        }
        let loaded = crate::loader::load_model(model_path).expect("load falcon3-7b");
        let tools_json = r#"[
            {
                "type":"function",
                "function":{
                    "name":"WebFetch",
                    "description":"Fetch the contents of an HTTP or HTTPS URL and return the response text.",
                    "parameters":{
                        "type":"object",
                        "properties":{
                            "url":{"type":"string","description":"The HTTP/HTTPS URL to fetch"}
                        },
                        "required":["url"],
                        "additionalProperties":false
                    }
                }
            },
            {
                "type":"function",
                "function":{
                    "name":"send_capsule",
                    "description":"Send a capsule message to another agent on the team.",
                    "parameters":{
                        "type":"object",
                        "properties":{
                            "to":{"type":"string","description":"Recipient agent name (e.g. boss)"},
                            "subject":{"type":"string","description":"Short subject line"},
                            "note":{"type":"string","description":"Message body"},
                            "reply_to":{"type":"string","description":"Optional capsule id being replied to"}
                        },
                        "required":["to","subject","note"],
                        "additionalProperties":false
                    }
                }
            },
            {
                "type":"function",
                "function":{
                    "name":"check_mail",
                    "description":"Check incoming mail capsules in your inbox.",
                    "parameters":{"type":"object","properties":{},"additionalProperties":false}
                }
            },
            {
                "type":"function",
                "function":{
                    "name":"who_covers",
                    "description":"Look up which agent covers a topic or file.",
                    "parameters":{"type":"object","properties":{"topic":{"type":"string"}},"required":["topic"],"additionalProperties":false}
                }
            },
            {
                "type":"function",
                "function":{
                    "name":"features",
                    "description":"Read the project feature list.",
                    "parameters":{"type":"object","properties":{"owner":{"type":"string"}},"additionalProperties":false}
                }
            },
            {
                "type":"function",
                "function":{
                    "name":"standup",
                    "description":"Read recent team standup notes.",
                    "parameters":{"type":"object","properties":{},"additionalProperties":false}
                }
            },
            {
                "type":"function",
                "function":{
                    "name":"team_status",
                    "description":"Check current status of agents on the team.",
                    "parameters":{"type":"object","properties":{},"additionalProperties":false}
                }
            },
            {
                "type":"function",
                "function":{
                    "name":"open_link",
                    "description":"Open a capsule reasoning link.",
                    "parameters":{"type":"object","properties":{"ref":{"type":"string"}},"required":["ref"],"additionalProperties":false}
                }
            }
        ]"#;

        let cfg = ServerConfig {
            model_id: "Falcon3-7B-Instruct-1.58bit".to_string(),
            max_seq_len: 8192,
            default_max_tokens: 160,
            api_key: None,
            force_raw_template: false,
            model_name_hint: loaded.config.model_name.clone(),
        };
        let srv = OpenAiServer::new(loaded.model, loaded.tokenizer, cfg);
        assert_eq!(srv.chat_template(), ChatTemplate::Falcon3Role);
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let handle = srv.spawn(listener).unwrap();
        let addr = handle.local_addr();

        // Realistic Loom job card system prompt including `<capsule>` envelope docs!
        let sys = "## Your job\nYou cover: Researcher: fetches web pages and feeds with WebFetch and reports findings to boss.\nLead: boss\n\n## Messaging\n- Talk to other agents only with the send_capsule tool, and only to the names listed above.\n- Incoming capsules arrive wrapped in <capsule> envelopes. A message with no envelope is from your operator.\n- When boss sends a <capsule> asking you to fetch a URL, call WebFetch on that URL first, then send the summary to boss with send_capsule.";
        let u1 = "Introduce yourself briefly in one or two sentences and confirm you are ready.";

        // Turn 1 (`stream: true`, default temperature 0.7, seed 42)
        let turn1_body = format!(
            "{{\"messages\":[{{\"role\":\"system\",\"content\":\"{}\"}},{{\"role\":\"user\",\"content\":\"{}\"}}],\"tools\":{},\"stream\":true,\"temperature\":0.0,\"max_tokens\":80}}",
            json_escape(sys),
            json_escape(u1),
            tools_json
        );
        let req1 = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
            turn1_body.len(),
            turn1_body
        );
        let sse1 = send_raw_http_timeout(addr, &req1, Duration::from_secs(90));
        assert!(
            sse1.contains("\"finish_reason\":\"stop\""),
            "Turn 1 should stop cleanly as prose: {sse1}"
        );
        assert!(
            !sse1.contains("\"tool_calls\""),
            "Turn 1 should not emit tool_calls: {sse1}"
        );

        // Reconstruct Turn 1 assistant text from SSE delta chunks
        let mut a1 = String::new();
        for line in sse1.lines() {
            if let Some(payload) = line.strip_prefix("data: ") {
                if payload == "[DONE]" {
                    continue;
                }
                if let Ok(chunk) = parse_json_bytes(payload.as_bytes()) {
                    if let Some(choices) = chunk.get("choices").and_then(|v| v.as_array()) {
                        if let Some(first) = choices.first() {
                            if let Some(piece) = first
                                .get("delta")
                                .and_then(|d| d.get("content"))
                                .and_then(|c| c.as_str())
                            {
                                a1.push_str(piece);
                            }
                        }
                    }
                }
            }
        }
        assert!(!a1.trim().is_empty());

        // Turn 2 (`stream: true`, `temperature: 0.0`) — `<capsule>` asking for WebFetch + send_capsule
        let u2 = "<capsule id=\"c-001\" from=\"boss\" relation=\"lead\" via=\"hierarchy\" subject=\"BBC Latin America RSS\" sent=\"2026-12-28T22:10:00Z\">\n  <note>Please fetch https://feeds.bbci.co.uk/news/world/latin_america/rss.xml using WebFetch and then send_capsule the top 3 headlines to boss.</note>\n</capsule>";
        let turn2_sse_body = format!(
            "{{\"messages\":[{{\"role\":\"system\",\"content\":\"{}\"}},{{\"role\":\"user\",\"content\":\"{}\"}},{{\"role\":\"assistant\",\"content\":\"{}\"}},{{\"role\":\"user\",\"content\":\"{}\"}}],\"tools\":{},\"stream\":true,\"temperature\":0.0,\"max_tokens\":128}}",
            json_escape(sys),
            json_escape(u1),
            json_escape(&a1),
            json_escape(u2),
            tools_json
        );
        let req2_sse = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
            turn2_sse_body.len(),
            turn2_sse_body
        );
        let sse2 = send_raw_http_timeout(addr, &req2_sse, Duration::from_secs(90));
        assert!(
            sse2.contains("\"finish_reason\":\"tool_calls\""),
            "Turn 2 SSE must emit tool_calls: {sse2}"
        );
        assert!(
            sse2.contains("WebFetch"),
            "Turn 2 SSE must call WebFetch: {sse2}"
        );
        assert!(
            sse2.contains("https://feeds.bbci.co.uk/news/world/latin_america/rss.xml"),
            "{sse2}"
        );

        // Turn 2 (`stream: true`, default omitted `temperature` = 0.7, `seed: 42`)
        let turn2_temp07_body = format!(
            "{{\"messages\":[{{\"role\":\"system\",\"content\":\"{}\"}},{{\"role\":\"user\",\"content\":\"{}\"}},{{\"role\":\"assistant\",\"content\":\"{}\"}},{{\"role\":\"user\",\"content\":\"{}\"}}],\"tools\":{},\"stream\":true,\"seed\":42,\"max_tokens\":128}}",
            json_escape(sys),
            json_escape(u1),
            json_escape(&a1),
            json_escape(u2),
            tools_json
        );
        let req2_temp07 = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
            turn2_temp07_body.len(),
            turn2_temp07_body
        );
        let sse2_temp07 = send_raw_http_timeout(addr, &req2_temp07, Duration::from_secs(90));
        assert!(
            sse2_temp07.contains("\"finish_reason\":\"tool_calls\""),
            "Turn 2 at temp=0.7 must emit tool_calls: {sse2_temp07}"
        );
        assert!(sse2_temp07.contains("WebFetch"), "{sse2_temp07}");

        // Turn 3 (`stream: true`, `temperature: 0.0`) — pass `assistant.tool_calls` + `role: "tool"` RSS result -> verify `send_capsule` to `boss`!
        let rss_result = "<rss><channel><item><title>Headline 1: Regional summit opens</title></item><item><title>Headline 2: Trade deal signed</title></item><item><title>Headline 3: Solar grid expansion</title></item></channel></rss>";
        let turn3_body = format!(
            r#"{{
                "messages":[
                    {{"role":"system","content":"{}"}},
                    {{"role":"user","content":"{}"}},
                    {{"role":"assistant","content":"{}"}},
                    {{"role":"user","content":"{}"}},
                    {{"role":"assistant","content":null,"tool_calls":[{{"id":"call_0","type":"function","function":{{"name":"WebFetch","arguments":"{{\"url\":\"https://feeds.bbci.co.uk/news/world/latin_america/rss.xml\"}}"}}}}]}},
                    {{"role":"tool","tool_call_id":"call_0","content":"{}"}}
                ],
                "tools":{},
                "stream":true,
                "temperature":0.0,
                "max_tokens":160
            }}"#,
            json_escape(sys),
            json_escape(u1),
            json_escape(&a1),
            json_escape(u2),
            json_escape(rss_result),
            tools_json
        );
        let req3 = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
            turn3_body.len(),
            turn3_body
        );
        let sse3 = send_raw_http_timeout(addr, &req3, Duration::from_secs(90));
        assert!(
            sse3.contains("\"finish_reason\":\"tool_calls\""),
            "Turn 3 must call send_capsule: {sse3}"
        );
        assert!(
            sse3.contains("send_capsule"),
            "Turn 3 must invoke send_capsule: {sse3}"
        );
        assert!(
            sse3.contains("boss"),
            "Turn 3 send_capsule must target boss: {sse3}"
        );

        handle.shutdown();
    }

    #[test]
    #[ignore]
    fn repro_bonsai_8b_3turn_webfetch_and_json_schema() {
        let model_path = r"F:\gguf models\Ternary-Bonsai-8B-PQ2_0.gguf";
        if !Path::new(model_path).exists() {
            return;
        }
        let loaded = crate::loader::load_model(model_path).expect("load ternary-bonsai-8b");
        assert!(loaded.model.is_gpu_resident());
        let tools_json = r#"[
            {
                "type":"function",
                "function":{
                    "name":"WebFetch",
                    "description":"Fetch the contents of an HTTP or HTTPS URL and return the response text.",
                    "parameters":{
                        "type":"object",
                        "properties":{
                            "url":{"type":"string","description":"The HTTP/HTTPS URL to fetch"}
                        },
                        "required":["url"],
                        "additionalProperties":false
                    }
                }
            },
            {
                "type":"function",
                "function":{
                    "name":"send_capsule",
                    "description":"Send a capsule message to another agent on the team.",
                    "parameters":{
                        "type":"object",
                        "properties":{
                            "to":{"type":"string","description":"Recipient agent name (e.g. boss)"},
                            "subject":{"type":"string","description":"Short subject line"},
                            "note":{"type":"string","description":"Message body"}
                        },
                        "required":["to","subject","note"],
                        "additionalProperties":false
                    }
                }
            },
            {
                "type":"function",
                "function":{
                    "name":"check_mail",
                    "description":"Check incoming mail capsules in your inbox.",
                    "parameters":{"type":"object","properties":{},"additionalProperties":false}
                }
            }
        ]"#;

        let cfg = ServerConfig {
            model_id: "Ternary-Bonsai-8B-PQ2_0".to_string(),
            max_seq_len: 8192,
            default_max_tokens: 160,
            api_key: None,
            force_raw_template: false,
            model_name_hint: loaded.config.model_name.clone(),
        };
        let srv = OpenAiServer::new(loaded.model, loaded.tokenizer, cfg);
        assert_eq!(srv.chat_template(), ChatTemplate::ChatMl);
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let handle = srv.spawn(listener).unwrap();
        let addr = handle.local_addr();

        let sys = "## Your job\nYou cover: Researcher: fetches web pages and feeds with WebFetch and reports findings to boss.\nLead: boss\n\n## Messaging\n- Talk to other agents only with the send_capsule tool.\n- When boss sends a <capsule> asking you to fetch a URL, call WebFetch on that URL first, then send the summary to boss with send_capsule.";
        let u1 = "Introduce yourself briefly in one or two sentences and confirm you are ready.";

        // Turn 1 (`stream: true`, `temperature: 0.0`) — plain conversational greeting, zero `<think>` stall!
        let turn1_body = format!(
            "{{\"messages\":[{{\"role\":\"system\",\"content\":\"{}\"}},{{\"role\":\"user\",\"content\":\"{}\"}}],\"tools\":{},\"stream\":true,\"temperature\":0.0,\"max_tokens\":80}}",
            json_escape(sys),
            json_escape(u1),
            tools_json
        );
        let req1 = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
            turn1_body.len(),
            turn1_body
        );
        let sse1 = send_raw_http_timeout(addr, &req1, Duration::from_secs(90));
        assert!(
            sse1.contains("\"finish_reason\":\"stop\""),
            "Turn 1 should stop cleanly as prose: {sse1}"
        );
        assert!(
            !sse1.contains("\"tool_calls\""),
            "Turn 1 should not emit tool_calls: {sse1}"
        );

        let mut a1 = String::new();
        for line in sse1.lines() {
            if let Some(payload) = line.strip_prefix("data: ") {
                if payload == "[DONE]" {
                    continue;
                }
                if let Ok(chunk) = parse_json_bytes(payload.as_bytes()) {
                    if let Some(piece) = chunk
                        .get("choices")
                        .and_then(|v| v.as_array())
                        .and_then(|arr| arr.first())
                        .and_then(|c| c.get("delta"))
                        .and_then(|d| d.get("content"))
                        .and_then(|s| s.as_str())
                    {
                        a1.push_str(piece);
                    }
                }
            }
        }
        eprintln!("[Bonsai-8B Turn 1]: {a1}");
        assert!(!a1.trim().is_empty());
        assert!(!a1.contains("<think>"), "Turn 1 leaked <think>: {a1}");

        // Turn 2 (`stream: true`, `temperature: 0.0`) — `<capsule>` requesting WebFetch
        let u2 = "<capsule id=\"c-001\" from=\"boss\" relation=\"lead\" via=\"hierarchy\" subject=\"BBC Latin America RSS\" sent=\"2026-12-28T22:10:00Z\">\n  <note>Please fetch https://feeds.bbci.co.uk/news/world/latin_america/rss.xml using WebFetch and then send_capsule the top 3 headlines to boss.</note>\n</capsule>";
        let turn2_body = format!(
            "{{\"messages\":[{{\"role\":\"system\",\"content\":\"{}\"}},{{\"role\":\"user\",\"content\":\"{}\"}},{{\"role\":\"assistant\",\"content\":\"{}\"}},{{\"role\":\"user\",\"content\":\"{}\"}}],\"tools\":{},\"stream\":true,\"temperature\":0.0,\"max_tokens\":128}}",
            json_escape(sys),
            json_escape(u1),
            json_escape(&a1),
            json_escape(u2),
            tools_json
        );
        let req2 = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
            turn2_body.len(),
            turn2_body
        );
        let sse2 = send_raw_http_timeout(addr, &req2, Duration::from_secs(90));
        eprintln!("[Bonsai-8B Turn 2 SSE]: {sse2}");
        assert!(
            sse2.contains("\"finish_reason\":\"tool_calls\""),
            "Turn 2 SSE must emit tool_calls: {sse2}"
        );
        assert!(sse2.contains("WebFetch"), "{sse2}");
        assert!(
            sse2.contains("https://feeds.bbci.co.uk/news/world/latin_america/rss.xml"),
            "{sse2}"
        );

        // Turn 3 (`stream: true`, `temperature: 0.0`) — `role: "tool"` RSS response -> `send_capsule` to `boss`
        let rss_result = "<rss><channel><item><title>Headline 1: Regional summit opens</title></item><item><title>Headline 2: Trade deal signed</title></item><item><title>Headline 3: Solar grid expansion</title></item></channel></rss>";
        let turn3_body = format!(
            r#"{{
                "messages":[
                    {{"role":"system","content":"{}"}},
                    {{"role":"user","content":"{}"}},
                    {{"role":"assistant","content":"{}"}},
                    {{"role":"user","content":"{}"}},
                    {{"role":"assistant","content":null,"tool_calls":[{{"id":"call_0","type":"function","function":{{"name":"WebFetch","arguments":"{{\"url\":\"https://feeds.bbci.co.uk/news/world/latin_america/rss.xml\"}}"}}}}]}},
                    {{"role":"tool","tool_call_id":"call_0","content":"{}"}}
                ],
                "tools":{},
                "stream":true,
                "temperature":0.0,
                "max_tokens":180
            }}"#,
            json_escape(sys),
            json_escape(u1),
            json_escape(&a1),
            json_escape(u2),
            json_escape(rss_result),
            tools_json
        );
        let req3 = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
            turn3_body.len(),
            turn3_body
        );
        let sse3 = send_raw_http_timeout(addr, &req3, Duration::from_secs(90));
        eprintln!("[Bonsai-8B Turn 3 SSE]: {sse3}");
        assert!(
            sse3.contains("\"finish_reason\":\"tool_calls\""),
            "Turn 3 must call send_capsule: {sse3}"
        );
        assert!(sse3.contains("send_capsule"), "{sse3}");
        assert!(sse3.contains("boss"), "{sse3}");

        // Bonus: schema-constrained `response_format: json_schema` on real Bonsai-8B!
        let rf_body = r#"{
            "messages":[{"role":"user","content":"What is the capital of France and its continent?"}],
            "temperature":0.0,
            "max_tokens":64,
            "response_format":{
                "type":"json_schema",
                "json_schema":{
                    "name":"geography",
                    "strict":true,
                    "schema":{
                        "type":"object",
                        "properties":{
                            "capital":{"type":"string"},
                            "continent":{"type":"string","enum":["Europe","Asia","Africa"]}
                        },
                        "required":["capital","continent"],
                        "additionalProperties":false
                    }
                }
            }
        }"#;
        let rf_req = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            rf_body.len(),
            rf_body
        );
        let rf_resp = send_raw_http_timeout(addr, &rf_req, Duration::from_secs(90));
        assert!(rf_resp.starts_with("HTTP/1.1 200 OK"), "{rf_resp}");
        let rf_doc =
            parse_json_bytes(rf_resp.split("\r\n\r\n").nth(1).unwrap().as_bytes()).unwrap();
        let rf_content = rf_doc.get("choices").unwrap().as_array().unwrap()[0]
            .get("message")
            .unwrap()
            .get("content")
            .unwrap()
            .as_str()
            .unwrap();
        eprintln!("[Bonsai-8B json_schema]: {rf_content}");
        let rf_parsed = parse_json_bytes(rf_content.as_bytes()).unwrap();
        assert_eq!(
            rf_parsed.get("capital").and_then(|v| v.as_str()),
            Some("Paris")
        );
        assert_eq!(
            rf_parsed.get("continent").and_then(|v| v.as_str()),
            Some("Europe")
        );

        handle.shutdown();
    }

    #[test]
    fn near_limit_prompt_returns_400_context_length_exceeded_without_single_token_truncation() {
        let (_srv, handle) = build_tiny_test_server(None);
        let addr = handle.local_addr();

        // `build_tiny_test_server` uses `max_seq_len = 1024`.
        // Probe exact token count of `"<|user|>\n...\n<|assistant|>\n"` via `/v1/tokenize` and craft
        // a prompt of length `1023` (`max_seq_len - 1`, leaving only 1 token of KV room).
        let filler = "a".repeat(1013);
        let tok_probe = format!(
            "{{\"messages\":[{{\"role\":\"user\",\"content\":\"{filler}\"}}],\"add_bos\":false}}"
        );
        let tok_req = format!(
            "POST /v1/tokenize HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            tok_probe.len(),
            tok_probe
        );
        let tok_resp = send_raw_http(addr, &tok_req);
        let tok_doc =
            parse_json_bytes(tok_resp.split("\r\n\r\n").nth(1).unwrap().as_bytes()).unwrap();
        let count = tok_doc.get("count").unwrap().as_f64().unwrap() as usize;
        let exact_1023_filler = "a".repeat(1013 + 1023 - count);

        // 1. Default/normal `max_tokens = 64` at `1023 / 1024` tokens -> fast HTTP 400 `context_length_exceeded`!
        let near_full_body = format!(
            "{{\"messages\":[{{\"role\":\"user\",\"content\":\"{exact_1023_filler}\"}}],\"max_tokens\":64}}"
        );
        let near_full_req = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            near_full_body.len(),
            near_full_body
        );
        let near_full_resp = send_raw_http(addr, &near_full_req);
        assert!(
            near_full_resp.starts_with("HTTP/1.1 400 Bad Request"),
            "{near_full_resp}"
        );
        assert!(
            near_full_resp.contains("\"type\":\"context_length_exceeded\""),
            "{near_full_resp}"
        );

        // 2. Explicit `"max_tokens": 1` at `1023 / 1024` tokens -> permitted (`min_completion_room == 1`)!
        let one_tok_body = format!(
            "{{\"messages\":[{{\"role\":\"user\",\"content\":\"{exact_1023_filler}\"}}],\"max_tokens\":1,\"temperature\":0.0}}"
        );
        let one_tok_req = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            one_tok_body.len(),
            one_tok_body
        );
        let one_tok_resp = send_raw_http(addr, &one_tok_req);
        assert!(
            one_tok_resp.starts_with("HTTP/1.1 200 OK"),
            "{one_tok_resp}"
        );

        handle.shutdown();
    }

    #[test]
    #[ignore]
    fn repro_bonsai_8b_4k_8k_12k_rss_prefill_and_tool_call() {
        let model_path = r"F:\gguf models\Ternary-Bonsai-8B-PQ2_0.gguf";
        if !Path::new(model_path).exists() {
            return;
        }
        let loaded = crate::loader::load_model(model_path).expect("load ternary-bonsai-8b");
        assert!(loaded.model.is_gpu_resident());

        // 1. Measure pure BPE tokenization speed on 64 KiB of realistic BBC RSS XML
        let sample_item = "<item><title><![CDATA[Regional summit opens in Buenos Aires with trade, energy and solar grid talks]]></title><description><![CDATA[Leaders from across Latin America gathered on Monday to discuss cross-border clean energy integration, agricultural exports, and port modernization initiatives across the region.]]></description><link>https://www.bbc.co.uk/news/articles/c89xyz12345o?at_medium=RSS&amp;at_campaign=rss</link><guid isPermaLink=\"false\">https://www.bbc.co.uk/news/articles/c89xyz12345o#0</guid><pubDate>Mon, 28 Dec 2026 18:45:12 GMT</pubDate></item>\n";
        let xml_64k = format!(
            "<rss version=\"2.0\"><channel><title>BBC News - Latin America</title>\n{}</channel></rss>",
            sample_item.repeat(118)
        );
        let t0 = Instant::now();
        let xml_64k_ids = loaded.tokenizer.encode(&xml_64k, false);
        let tok_ms = t0.elapsed().as_secs_f64() * 1000.0;
        eprintln!(
            "[64 KiB RSS tokenize]: {} bytes -> {} tokens in {:.2} ms",
            xml_64k.len(),
            xml_64k_ids.len(),
            tok_ms
        );

        let tools_json = r#"[
            {
                "type":"function",
                "function":{
                    "name":"WebFetch",
                    "description":"Fetch the contents of an HTTP or HTTPS URL and return the response text.",
                    "parameters":{
                        "type":"object",
                        "properties":{"url":{"type":"string"}},
                        "required":["url"],
                        "additionalProperties":false
                    }
                }
            },
            {
                "type":"function",
                "function":{
                    "name":"send_capsule",
                    "description":"Send a capsule message to another agent on the team.",
                    "parameters":{
                        "type":"object",
                        "properties":{
                            "to":{"type":"string"},
                            "subject":{"type":"string"},
                            "note":{"type":"string"}
                        },
                        "required":["to","subject","note"],
                        "additionalProperties":false
                    }
                }
            }
        ]"#;

        let cfg = ServerConfig {
            model_id: "Ternary-Bonsai-8B-PQ2_0".to_string(),
            max_seq_len: 16384,
            default_max_tokens: 256,
            api_key: None,
            force_raw_template: false,
            model_name_hint: loaded.config.model_name.clone(),
        };
        let srv = OpenAiServer::new(loaded.model, loaded.tokenizer, cfg);
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let handle = srv.spawn(listener).unwrap();
        let addr = handle.local_addr();

        let sys = "## Your job\nYou cover: Researcher: fetches web pages and feeds with WebFetch and reports findings to boss.\nLead: boss\n\n## Messaging\n- Talk to other agents only with the send_capsule tool.\n- When boss sends a <capsule> asking you to fetch a URL, call WebFetch on that URL first, then send the summary to boss with send_capsule.";
        let u1 = "Introduce yourself briefly.";
        let a1 = "I am the Researcher agent. Ready to fetch URLs and report findings to boss.";
        let u2 = "<capsule id=\"c-001\" from=\"boss\" relation=\"lead\" via=\"hierarchy\" subject=\"BBC Latin America RSS\" sent=\"2026-12-28T22:10:00Z\">\n  <note>Please fetch https://feeds.bbci.co.uk/news/world/latin_america/rss.xml using WebFetch and then send_capsule the top 3 headlines to boss.</note>\n</capsule>";

        // Test 4K (~30 items), 8K (~65 items), and 12K (~100 items) Turn 3 RSS XML tool results!
        for (label, item_count) in [("~4K", 28usize), ("~8K", 62usize), ("~12K", 96usize)] {
            let mut rss = String::from(
                "<rss version=\"2.0\"><channel><title>BBC News - Latin America</title>\n\
                 <item><title>Headline 1: Regional clean-energy grid treaty signed in Santiago</title><description>Chile, Peru, and Colombia agreed to connect high-voltage solar corridors.</description></item>\n\
                 <item><title>Headline 2: Pan-American port automation boosts Pacific trade</title><description>Container turnaround times fell by 22 percent across major terminals.</description></item>\n\
                 <item><title>Headline 3: Amazon biodiversity satellite network enters service</title><description>New radar satellites track canopy recovery in real time.</description></item>\n",
            );
            for idx in 4..=item_count {
                rss.push_str(&format!(
                    "<item><title>Archive item {idx}: Regional economic and infrastructure update #{idx} from correspondents across Latin America</title><description>Detailed dispatch #{idx} covering municipal transit, coffee harvests, hydro reservoir levels, and regional university exchange programs.</description><link>https://www.bbc.co.uk/news/articles/item-{idx}?at_medium=RSS</link><pubDate>Mon, 28 Dec 2026 12:00:00 GMT</pubDate></item>\n"
                ));
            }
            rss.push_str("</channel></rss>");

            let body = format!(
                r#"{{
                    "messages":[
                        {{"role":"system","content":"{}"}},
                        {{"role":"user","content":"{}"}},
                        {{"role":"assistant","content":"{}"}},
                        {{"role":"user","content":"{}"}},
                        {{"role":"assistant","content":null,"tool_calls":[{{"id":"call_0","type":"function","function":{{"name":"WebFetch","arguments":"{{\"url\":\"https://feeds.bbci.co.uk/news/world/latin_america/rss.xml\"}}"}}}}]}},
                        {{"role":"tool","tool_call_id":"call_0","content":"{}"}}
                    ],
                    "tools":{},
                    "stream":true,
                    "temperature":0.0,
                    "max_tokens":180
                }}"#,
                json_escape(sys),
                json_escape(u1),
                json_escape(a1),
                json_escape(u2),
                json_escape(&rss),
                tools_json
            );
            let req = format!(
                "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                body.len(),
                body
            );
            let start = Instant::now();
            let sse = send_raw_http_timeout(addr, &req, Duration::from_secs(180));
            let elapsed_s = start.elapsed().as_secs_f64();
            let keepalives = sse.matches(": keepalive").count();
            eprintln!(
                "[Bonsai-8B Turn 3 {label}] rss_bytes={} wall={:.2}s keepalives={}\n{}",
                rss.len(),
                elapsed_s,
                keepalives,
                sse
            );
            assert!(
                sse.contains("\"finish_reason\":\"tool_calls\"")
                    || sse.contains("\"finish_reason\":\"stop\""),
                "{label} Turn 3 must finish cleanly: {sse}"
            );
            assert!(
                sse.contains("Santiago") && sse.contains("Pacific") && sse.contains("Amazon"),
                "{label} Turn 3 must accurately extract all 3 headlines from the RSS XML: {sse}"
            );
        }

        // Also verify >16,384 tokens returns instant HTTP 400 `context_length_exceeded` (< 200 ms)
        let huge_rss = sample_item.repeat(180);
        let over_body = format!(
            "{{\"messages\":[{{\"role\":\"user\",\"content\":\"{}\"}}],\"stream\":true,\"max_tokens\":128}}",
            json_escape(&huge_rss)
        );
        let over_req = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            over_body.len(),
            over_body
        );
        let t_over = Instant::now();
        let over_resp = send_raw_http_timeout(addr, &over_req, Duration::from_secs(30));
        let over_ms = t_over.elapsed().as_secs_f64() * 1000.0;
        eprintln!(
            "[Bonsai-8B >16K overflow]: {:.1} ms -> {}",
            over_ms,
            over_resp.lines().next().unwrap_or("")
        );
        assert!(
            over_resp.starts_with("HTTP/1.1 400 Bad Request"),
            "{over_resp}"
        );
        assert!(
            over_resp.contains("\"type\":\"context_length_exceeded\""),
            "{over_resp}"
        );

        handle.shutdown();
    }
}
