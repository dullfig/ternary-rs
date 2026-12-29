# Ternary-rs API (v2.0.0)

## Overview
Pure-Rust 1.58-bit ternary LLM inference engine (`BitNet b1.58`, `Falcon-3 1.58-bit`) and OpenAI-compatible HTTP/1.1 & SSE server. The crate root (`src/lib.rs`) is the sole public API surface of `ternary-rs`. All SIMD (`AVX-512`, `AVX2`, `ARM64 NEON`), `wgpu`/WGSL compute shaders, packed tensor storage, and individual neural-network layers are private modules behind these exports.

## Getting started
```rust
use ternary_rs::load_model;

let loaded = load_model("models/falcon3-7b-instruct-1.58bit.gguf")?;
let ids = loaded.tokenizer.encode("Hello", loaded.tokenizer.should_add_bos());
println!("{} tokens, vocab {}", ids.len(), loaded.tokenizer.vocab_size());
```

## Reference

### `load_model`
**Signature:** `pub fn load_model(path: &str) -> Result<LoadedModel, GgufError>`
**Purpose:** Load a GGUF v3 ternary transformer model and its BPE tokenizer from disk onto the fastest detected backend.
**Parameters:** `path` - filesystem path to the `.gguf` model file.
**Returns:** `LoadedModel`, bundling the model, tokenizer and config.
**Errors:** `GgufError` if the file cannot be read, required metadata or tensor names are missing, or tensor types are unsupported.
**Example:**
```rust
let loaded = load_model("model.gguf")?;
```

### `LoadedModel`
**Signature:** `pub struct LoadedModel`
**Purpose:** Bundle of a loaded `TransformerModel`, its `Tokenizer`, and extracted `ModelConfig` ready for inference.
**Parameters:** none
**Returns:** nothing
**Errors:** none
**Example:**
```rust
let loaded = load_model("model.gguf")?;
let layers = loaded.config.n_layers;
```

### `LoadedModel.model`
**Signature:** `pub model: TransformerModel`
**Purpose:** Loaded transformer model wired to the selected GPU-resident or multi-core CPU SIMD backend.
**Parameters:** none
**Returns:** nothing
**Errors:** none
**Example:**
```rust
let vocab = loaded.model.vocab_size();
```

### `LoadedModel.tokenizer`
**Signature:** `pub tokenizer: Tokenizer`
**Purpose:** BPE tokenizer and chat-template formatter loaded from the GGUF header.
**Parameters:** none
**Returns:** nothing
**Errors:** none
**Example:**
```rust
let eos = loaded.tokenizer.eos_token_id();
```

### `LoadedModel.config`
**Signature:** `pub config: ModelConfig`
**Purpose:** Model architecture hyperparameters extracted from the GGUF header.
**Parameters:** none
**Returns:** nothing
**Errors:** none
**Example:**
```rust
let ctx = loaded.config.context_length;
```

### `TransformerModel`
**Signature:** `pub use layers::model::TransformerModel;`
**Purpose:** Complete 1.58-bit transformer language model executing either on the VRAM-resident `wgpu` pipeline or on multi-core SIMD CPU kernels (`AVX-512`, `AVX2`, `NEON`, or scalar fallback). Provides stateless forward passes (`forward`, `forward_last`), KV-cached incremental forward passes (`forward_cached`, `forward_cached_last`), cache allocation (`create_kv_cache`), autoregressive sampling (`generate`), token embedding lookup (`token_embedding`), and one-way GPU-to-CPU fallback (`use_cpu_backend`).
**Parameters:** none
**Returns:** Forward methods return raw `Vec<f32>` vocabulary logits; `generate` returns `Vec<u32>` token IDs.
**Errors:** Forward and lookup methods panic if an input token slice is empty, a token ID exceeds `vocab_size()`, or a cached call exceeds `cache.max_seq_len()`.
**Example:**
```rust
let vocab = loaded.model.vocab_size();
```

### `ModelKvCache`
**Signature:** `pub use layers::kv_cache::ModelKvCache;`
**Purpose:** Multi-layer key/value cache for incremental autoregressive decoding and `O(1)` multi-turn prefix reuse across CPU and GPU-resident execution. Allocated via `TransformerModel::create_kv_cache`; supports `seq_len`, `max_seq_len`, `n_layers`, `memory_bytes`, `truncate(new_len)` for zero-copy prefix rewinding, and `clear`.
**Parameters:** none
**Returns:** Length and capacity accessors return token counts or byte sizes as `usize`.
**Errors:** `truncate(new_len)` panics if `new_len > seq_len()`.
**Example:**
```rust
// cache comes from loaded.model.create_kv_cache()
cache.truncate(prefix_len);
```

### `Sampler`
**Signature:** `pub use layers::sampler::Sampler;`
**Purpose:** Stateful token sampler combining temperature scaling, top-k, top-p (nucleus) filtering, repetition-penalty tracking, and an internal `xorshift64` PRNG. Constructed via `Sampler::new(config, seed)` with a `SamplerConfig` and 64-bit seed, or `Sampler::greedy()` for deterministic argmax selection.
**Parameters:** `config` - a `SamplerConfig`; `seed` - a 64-bit seed.
**Returns:** `sample(&mut self, logits)` returns the selected vocabulary token ID (`u32`); `sample_with_prob` returns `(u32, f32)` with the token's post-temperature probability.
**Errors:** `sample` and `sample_with_prob` panic if the `logits` slice is empty.
**Example:**
```rust
let mut sampler = Sampler::new(SamplerConfig::top_k(40, 0.8), 42);
```

### `SamplerConfig`
**Signature:** `pub use layers::sampler::SamplerConfig;`
**Purpose:** Sampling hyperparameters controlling token selection in `Sampler` and `TransformerModel::generate`. Fields: `temperature` (logit scaling factor; `0.0` selects deterministic greedy argmax), `top_k` (candidate count cap; `0` disables top-k filtering), `top_p` (nucleus cumulative probability threshold in `(0.0, 1.0]`; `1.0` disables), `repetition_penalty` (divisor/multiplier applied to recent token logits; `1.0` disables), and `repetition_window` (number of recent tokens tracked for repetition penalty; `0` disables).
**Parameters:** `top_k(k, temp)` and `top_p(p, temp)` take the cap or threshold and the temperature, as named.
**Returns:** Convenience constructors `SamplerConfig::greedy()`, `top_k(k, temp)`, and `top_p(p, temp)` return a configured `SamplerConfig`.
**Errors:** none; holds plain sampling configuration values.
**Example:**
```rust
let cfg = SamplerConfig::top_p(0.9, 0.7);
```

### `Tokenizer`
**Signature:** `pub struct Tokenizer`
**Purpose:** A BPE tokenizer loaded from GGUF metadata.
**Parameters:** none
**Returns:** nothing
**Errors:** none
**Example:**
```rust
let tok = &loaded.tokenizer;
```

### `Tokenizer.from_gguf`
**Signature:** `pub fn from_gguf(gguf: &GgufFile) -> Result<Self, GgufError>`
**Purpose:** Construct a BPE tokenizer (`SentencePiece` or `GPT-2` / `LLaMA-3` / `Falcon-3`) from parsed GGUF header metadata.
**Parameters:** `gguf` - parsed `GgufFile` containing `tokenizer.ggml.*` metadata keys.
**Returns:** The `Tokenizer`.
**Errors:** `GgufError::MissingMetadata` or `GgufError::MetadataTypeMismatch` if `tokenizer.ggml.tokens` is missing or invalid.
**Example:**
```rust
let gguf = GgufFile::open("model.gguf")?;
let tok = Tokenizer::from_gguf(&gguf)?;
```

### `Tokenizer.vocab_size`
**Signature:** `pub fn vocab_size(&self) -> usize`
**Purpose:** Vocabulary size.
**Parameters:** none
**Returns:** The vocabulary size as `usize`.
**Errors:** none
**Example:**
```rust
let n = tok.vocab_size();
```

### `Tokenizer.bos_token_id`
**Signature:** `pub fn bos_token_id(&self) -> u32`
**Purpose:** Beginning-of-sequence token ID.
**Parameters:** none
**Returns:** The BOS token ID.
**Errors:** none
**Example:**
```rust
let bos = tok.bos_token_id();
```

### `Tokenizer.should_add_bos`
**Signature:** `pub fn should_add_bos(&self) -> bool`
**Purpose:** Whether prompts should automatically prepend `bos_token_id` on initial encoding.
**Parameters:** none
**Returns:** `true` if prompts should get a BOS token by default.
**Errors:** none
**Example:**
```rust
let ids = tok.encode("Hi", tok.should_add_bos());
```

### `Tokenizer.eos_token_id`
**Signature:** `pub fn eos_token_id(&self) -> u32`
**Purpose:** End-of-sequence token ID.
**Parameters:** none
**Returns:** The EOS token ID.
**Errors:** none
**Example:**
```rust
let eos = tok.eos_token_id();
```

### `Tokenizer.eos_token_ids`
**Signature:** `pub fn eos_token_ids(&self) -> &[u32]`
**Purpose:** All recognized end-of-sequence / end-of-turn stop token IDs.
**Parameters:** none
**Returns:** A slice of stop token IDs.
**Errors:** none
**Example:**
```rust
for id in tok.eos_token_ids() { println!("{id}"); }
```

### `Tokenizer.is_eos_token`
**Signature:** `pub fn is_eos_token(&self, id: u32) -> bool`
**Purpose:** Whether `id` is any recognized end-of-sequence or end-of-turn stop token.
**Parameters:** `id` - the token ID to check.
**Returns:** `true` if `id` is a stop token.
**Errors:** none
**Example:**
```rust
if tok.is_eos_token(next) { break; }
```

### `Tokenizer.chat_template_raw`
**Signature:** `pub fn chat_template_raw(&self) -> Option<&str>`
**Purpose:** Raw Jinja `tokenizer.chat_template` string from GGUF metadata, if present.
**Parameters:** none
**Returns:** The template string, or `None` if the metadata is absent.
**Errors:** none
**Example:**
```rust
if let Some(raw) = tok.chat_template_raw() { println!("{raw}"); }
```

### `Tokenizer.detect_chat_template`
**Signature:** `pub fn detect_chat_template(&self, model_name: Option<&str>) -> ChatTemplate`
**Purpose:** Detect the appropriate chat/prompt template from GGUF `tokenizer.chat_template` metadata, vocabulary tokens, and optional model name.
**Parameters:** `model_name` - optional model name hint (e.g., `ModelConfig::model_name`).
**Returns:** The detected `ChatTemplate`.
**Errors:** none
**Example:**
```rust
let tpl = tok.detect_chat_template(loaded.config.model_name.as_deref());
```

### `Tokenizer.format_chat_user_turn`
**Signature:** `pub fn format_chat_user_turn(&self, template: ChatTemplate, user_msg: &str) -> String`
**Purpose:** Format a single user turn according to `template` and append the assistant generation prompt.
**Parameters:** `template` - the `ChatTemplate` style to apply; `user_msg` - the user prompt text.
**Returns:** The formatted prompt as a `String`.
**Errors:** none
**Example:**
```rust
let prompt = tok.format_chat_user_turn(tpl, "What is 2+2?");
```

### `Tokenizer.format_chat_messages`
**Signature:** `pub fn format_chat_messages( &self, template: ChatTemplate, messages: &[(&str, &str)], ) -> String`
**Purpose:** Format a multi-turn conversation (`(role, content)` pairs) according to `template`, appending the assistant generation prompt at the end.
**Parameters:** `template` - the `ChatTemplate` style to apply; `messages` - ordered slice of `(role, content)` tuples (`"system"`, `"developer"`, `"user"`, `"assistant"`, `"tool"`).
**Returns:** The formatted prompt as a `String`.
**Errors:** none
**Example:**
```rust
let prompt = tok.format_chat_messages(
    ChatTemplate::ChatMl,
    &[("system", "Be brief."), ("user", "Hi")],
);
```

### `Tokenizer.default_stop_markers`
**Signature:** `pub fn default_stop_markers(template: ChatTemplate) -> &'static [&'static str]`
**Purpose:** Return the default role-boundary stop strings associated with `template`.
**Parameters:** `template` - the active `ChatTemplate`.
**Returns:** A static slice of stop strings.
**Errors:** none
**Example:**
```rust
let stops = Tokenizer::default_stop_markers(ChatTemplate::ChatMl);
```

### `Tokenizer.token`
**Signature:** `pub fn token(&self, id: u32) -> &str`
**Purpose:** Look up the raw vocabulary token string for `id`.
**Parameters:** `id` - vocabulary token index (`< vocab_size()`).
**Returns:** The raw token string.
**Errors:** Panics if `id as usize >= self.vocab_size()`.
**Example:**
```rust
let s = tok.token(tok.bos_token_id());
```

### `Tokenizer.token_id`
**Signature:** `pub fn token_id(&self, token: &str) -> Option<u32>`
**Purpose:** Look up the token ID for an exact raw vocabulary string.
**Parameters:** `token` - raw vocabulary entry (e.g., `"ĠParis"` or `"<|eot_id|>"`).
**Returns:** The token ID, or `None` if absent.
**Errors:** none
**Example:**
```rust
let eot = tok.token_id("<|eot_id|>");
```

### `Tokenizer.encode`
**Signature:** `pub fn encode(&self, text: &str, add_bos: bool) -> Vec<u32>`
**Purpose:** Encode UTF-8 `text` into BPE token IDs, matching special/control tokens verbatim before pre-tokenization.
**Parameters:** `text` - input text or formatted chat prompt; `add_bos` - whether to prepend `bos_token_id()` if not already present (pass `should_add_bos()` for the model default).
**Returns:** The token IDs as `Vec<u32>`.
**Errors:** none
**Example:**
```rust
let ids = tok.encode(&prompt, tok.should_add_bos());
```

### `Tokenizer.decode`
**Signature:** `pub fn decode(&self, tokens: &[u32]) -> String`
**Purpose:** Decode a slice of token IDs back into a UTF-8 string, skipping BOS, EOS, and control tokens.
**Parameters:** `tokens` - slice of vocabulary token IDs.
**Returns:** The decoded `String`.
**Errors:** none
**Example:**
```rust
let text = tok.decode(&ids);
```

### `Tokenizer.decode_token_bytes`
**Signature:** `pub fn decode_token_bytes(&self, id: u32, is_first_sentencepiece_tok: bool) -> Vec<u8>`
**Purpose:** Decode a single generated token ID into its raw UTF-8 bytes for incremental streaming, allowing multi-byte UTF-8 sequences split across consecutive byte-level BPE tokens to reassemble without `U+FFFD` replacement characters.
**Parameters:** `id` - generated token ID; `is_first_sentencepiece_tok` - strip leading SentencePiece space when `id` is the first completion token.
**Returns:** The raw bytes as `Vec<u8>`.
**Errors:** none
**Example:**
```rust
let bytes = tok.decode_token_bytes(id, first);
```

### `ChatTemplate`
**Signature:** `pub enum ChatTemplate`
**Purpose:** Detected prompt/chat template style for interactive generation and validation.
**Parameters:** none
**Returns:** nothing
**Errors:** none
**Example:**
```rust
let tpl = ChatTemplate::ChatMl;
```

### `ChatTemplate.Raw`
**Signature:** `Raw`
**Purpose:** Raw completion (base model, no role wrapper).
**Parameters:** none
**Returns:** nothing
**Errors:** none
**Example:**
```rust
let tpl = ChatTemplate::Raw;
```

### `ChatTemplate.BitNetRoleEot`
**Signature:** `BitNetRoleEot`
**Purpose:** `microsoft/BitNet-b1.58-2B-4T` style: `User: {msg}<|eot_id|>Assistant: `
**Parameters:** none
**Returns:** nothing
**Errors:** none
**Example:**
```rust
let tpl = ChatTemplate::BitNetRoleEot;
```

### `ChatTemplate.Llama3Header`
**Signature:** `Llama3Header`
**Purpose:** LLaMA-3 Instruct header style: `<|start_header_id|>user<|end_header_id|>\n\n{msg}<|eot_id|>...`
**Parameters:** none
**Returns:** nothing
**Errors:** none
**Example:**
```rust
let tpl = ChatTemplate::Llama3Header;
```

### `ChatTemplate.Falcon3Role`
**Signature:** `Falcon3Role`
**Purpose:** Falcon-3 Instruct style: `<|user|>\n{msg}\n<|assistant|>\n`
**Parameters:** none
**Returns:** nothing
**Errors:** none
**Example:**
```rust
let tpl = ChatTemplate::Falcon3Role;
```

### `ChatTemplate.ChatMl`
**Signature:** `ChatMl`
**Purpose:** ChatML style: `<|im_start|>user\n{msg}<|im_end|>\n<|im_start|>assistant\n`
**Parameters:** none
**Returns:** nothing
**Errors:** none
**Example:**
```rust
let tpl = ChatTemplate::ChatMl;
```

### `OpenAiServer`
**Signature:** `pub struct OpenAiServer`
**Purpose:** Shared server state across accepted HTTP connections.
**Parameters:** none
**Returns:** nothing
**Errors:** none
**Example:**
```rust
let server: Arc<OpenAiServer> = OpenAiServer::new(model, tokenizer, config);
```

### `OpenAiServer.new`
**Signature:** `pub fn new(model: TransformerModel, tokenizer: Tokenizer, config: ServerConfig) -> Arc<Self>`
**Purpose:** Wrap a loaded `TransformerModel` and `Tokenizer` into a thread-safe OpenAI-compatible HTTP server.
**Parameters:** `model` - loaded transformer model (GPU-resident or CPU SIMD); `tokenizer` - BPE tokenizer paired with `model`; `config` - server model ID, context window, default `max_tokens`, and optional API key.
**Returns:** A shared `Arc<OpenAiServer>`.
**Errors:** none
**Example:**
```rust
let server = OpenAiServer::new(loaded.model, loaded.tokenizer, config);
```

### `OpenAiServer.set_model_metadata`
**Signature:** `pub fn set_model_metadata( &self, trained_context_length: u32, weights_file: Option<String>, weights_sha256: Option<String>, )`
**Purpose:** Record GGUF file provenance (`trained_context_length`, `weights_file`, and `weights_sha256`) advertised on `GET /v1/models` for MultiSlice / `uni-graph` model tracking.
**Parameters:** `trained_context_length` - model's trained context length from `ModelConfig::context_length`; `weights_file` - optional GGUF filename or path; `weights_sha256` - optional lowercase hex SHA-256 digest of the GGUF file.
**Returns:** nothing
**Errors:** none
**Example:**
```rust
server.set_model_metadata(
    loaded.config.context_length,
    Some("falcon3-7b-instruct-1.58bit.gguf".into()),
    Some(OpenAiServer::compute_file_sha256(Path::new("falcon3-7b-instruct-1.58bit.gguf"))?),
);
```

### `OpenAiServer.compute_file_sha256`
**Signature:** `pub fn compute_file_sha256(path: &Path) -> io::Result<String>`
**Purpose:** Compute the lowercase hexadecimal SHA-256 digest of a GGUF weights file on disk.
**Parameters:** `path` - filesystem path to hash.
**Returns:** A 64-character lowercase hex SHA-256 string.
**Errors:** `std::io::Error` if the file cannot be opened or read.
**Example:**
```rust
let sha = OpenAiServer::compute_file_sha256(Path::new("model.gguf"))?;
```

### `OpenAiServer.probe_json`
**Signature:** `pub fn probe_json(models_dir: Option<&Path>, model_files: &[PathBuf]) -> String`
**Purpose:** Execute a fast (`<100ms`), header-only hardware and GGUF fit probe (`schema_version: 1`) returning a single JSON document suitable for `bitnet-serve --probe-json`.
**Parameters:** `models_dir` - optional directory whose `.gguf` files should be scanned; `model_files` - optional slice of explicit `.gguf` file paths to scan.
**Returns:** A serialized JSON string matching the unified MultiSlice / Cortex `schema_version: 1` contract.
**Errors:** none
**Example:**
```rust
let json = OpenAiServer::probe_json(Some(Path::new("models")), &[]);
```

### `OpenAiServer.model_id`
**Signature:** `pub fn model_id(&self) -> &str`
**Purpose:** Return the canonical model identifier advertised by `GET /v1/models`.
**Parameters:** none
**Returns:** The model ID as `&str`.
**Errors:** none
**Example:**
```rust
println!("{}", server.model_id());
```

### `OpenAiServer.chat_template`
**Signature:** `pub fn chat_template(&self) -> ChatTemplate`
**Purpose:** Return the active `ChatTemplate` used to format `/v1/chat/completions` conversations.
**Parameters:** none
**Returns:** The active `ChatTemplate`.
**Errors:** none
**Example:**
```rust
let tpl = server.chat_template();
```

### `OpenAiServer.serve_blocking`
**Signature:** `pub fn serve_blocking(self: &Arc<Self>, listener: TcpListener) -> io::Result<()>`
**Purpose:** Run a blocking HTTP/1.1 accept loop on `listener` until an unrecoverable socket error occurs.
**Parameters:** `listener` - bound `TcpListener` accepting client connections.
**Returns:** `Ok(())` as the loop's result type; the loop does not return normally.
**Errors:** Returns `std::io::Error` if `listener.incoming()` yields an accept failure.
**Example:**
```rust
server.serve_blocking(std::net::TcpListener::bind("127.0.0.1:8080")?)?;
```

### `OpenAiServer.spawn`
**Signature:** `pub fn spawn(self: &Arc<Self>, listener: TcpListener) -> io::Result<ServerHandle>`
**Purpose:** Spawn the HTTP/1.1 accept loop on a background thread bound to `listener`, returning a `ServerHandle`.
**Parameters:** `listener` - bound `TcpListener` (may be bound to port `0` for an ephemeral port).
**Returns:** A `ServerHandle` for the background server.
**Errors:** Returns `std::io::Error` if reading `local_addr()` or configuring non-blocking accept mode fails.
**Example:**
```rust
let handle = server.spawn(std::net::TcpListener::bind("127.0.0.1:0")?)?;
```

### `ServerConfig`
**Signature:** `pub struct ServerConfig`
**Purpose:** Configuration for the OpenAI-compatible HTTP server.
**Parameters:** none
**Returns:** nothing
**Errors:** none
**Example:**
```rust
let config = ServerConfig {
    model_id: "falcon3-7b-instruct-1.58bit".into(),
    max_seq_len: 4096,
    default_max_tokens: 256,
    api_key: None,
    force_raw_template: false,
    model_name_hint: None,
};
```

### `ServerConfig.model_id`
**Signature:** `pub model_id: String`
**Purpose:** Canonical model ID reported by `/v1/models` (e.g. `"falcon3-7b-instruct-1.58bit"`).
**Parameters:** none
**Returns:** nothing
**Errors:** none
**Example:**
```rust
let config = ServerConfig { model_id: "falcon3-7b-instruct-1.58bit".into(), /* … */ };
```

### `ServerConfig.max_seq_len`
**Signature:** `pub max_seq_len: usize`
**Purpose:** Maximum context window (`ModelKvCache` capacity).
**Parameters:** none
**Returns:** nothing
**Errors:** none
**Example:**
```rust
let config = ServerConfig { max_seq_len: 4096, /* … */ };
```

### `ServerConfig.default_max_tokens`
**Signature:** `pub default_max_tokens: usize`
**Purpose:** Default `max_tokens` when omitted by the client.
**Parameters:** none
**Returns:** nothing
**Errors:** none
**Example:**
```rust
let config = ServerConfig { default_max_tokens: 256, /* … */ };
```

### `ServerConfig.api_key`
**Signature:** `pub api_key: Option<String>`
**Purpose:** Optional Bearer API key; when `None`, any (or no) `Authorization` header is accepted.
**Parameters:** none
**Returns:** nothing
**Errors:** none
**Example:**
```rust
let config = ServerConfig { api_key: Some("secret".into()), /* … */ };
```

### `ServerConfig.force_raw_template`
**Signature:** `pub force_raw_template: bool`
**Purpose:** Force raw prompt formatting instead of auto-detected `ChatTemplate`.
**Parameters:** none
**Returns:** nothing
**Errors:** none
**Example:**
```rust
let config = ServerConfig { force_raw_template: true, /* … */ };
```

### `ServerConfig.model_name_hint`
**Signature:** `pub model_name_hint: Option<String>`
**Purpose:** Model name hint from GGUF `general.name` for `ChatTemplate` detection.
**Parameters:** none
**Returns:** nothing
**Errors:** none
**Example:**
```rust
let config = ServerConfig { model_name_hint: loaded.config.model_name.clone(), /* … */ };
```

### `ServerHandle`
**Signature:** `pub struct ServerHandle`
**Purpose:** Handle to a background `OpenAiServer` spawned via `OpenAiServer::spawn`.
**Parameters:** none
**Returns:** nothing
**Errors:** none
**Example:**
```rust
let handle = server.spawn(listener)?;
```

### `ServerHandle.local_addr`
**Signature:** `pub fn local_addr(&self) -> SocketAddr`
**Purpose:** Bound local socket address (`127.0.0.1:<port>`).
**Parameters:** none
**Returns:** The bound `SocketAddr`.
**Errors:** none
**Example:**
```rust
println!("listening on {}", handle.local_addr());
```

### `ServerHandle.shutdown`
**Signature:** `pub fn shutdown(mut self)`
**Purpose:** Signal the accept loop to stop and wait for the listener thread to exit.
**Parameters:** none
**Returns:** nothing
**Errors:** none
**Example:**
```rust
handle.shutdown();
```

### `GgufFile`
**Signature:** `pub struct GgufFile`
**Purpose:** A parsed GGUF file handle. Parses the header cheaply; tensor data is loaded on demand via `load_ternary()` / `load_float()`.
**Parameters:** none
**Returns:** nothing
**Errors:** none
**Example:**
```rust
let gguf = GgufFile::open("model.gguf")?;
```

### `GgufFile.open`
**Signature:** `pub fn open<P: AsRef<Path>>(path: P) -> std::result::Result<Self, GgufError>`
**Purpose:** Open and parse a GGUF v3 header from a filesystem path without reading tensor weights.
**Parameters:** `path` - filesystem path to the `.gguf` file.
**Returns:** The parsed `GgufFile`.
**Errors:** `GgufError` if the file cannot be opened or its header/metadata is malformed.
**Example:**
```rust
let gguf = GgufFile::open("model.gguf")?;
```

### `GgufFile.open_reader`
**Signature:** `pub fn open_reader<R: Read + Seek>(reader: R) -> std::result::Result<Self, GgufError>`
**Purpose:** Parse a GGUF v3 header, metadata map, and tensor directory from any `Read + Seek` stream.
**Parameters:** `reader` - seekable byte stream positioned at the start of a GGUF v3 header.
**Returns:** The parsed `GgufFile`.
**Errors:** `GgufError` if magic, version, metadata values, or tensor headers are invalid.
**Example:**
```rust
let gguf = GgufFile::open_reader(std::io::Cursor::new(bytes))?;
```

### `GgufFile.metadata`
**Signature:** `pub fn metadata(&self) -> &HashMap<String, MetadataValue>`
**Purpose:** Borrow the complete map of header metadata key-value pairs.
**Parameters:** none
**Returns:** A reference to the metadata map.
**Errors:** none
**Example:**
```rust
let count = gguf.metadata().len();
```

### `GgufFile.get_metadata`
**Signature:** `pub fn get_metadata(&self, key: &str) -> Option<&MetadataValue>`
**Purpose:** Look up a single header metadata entry by exact key name.
**Parameters:** `key` - GGUF metadata key (e.g., `"general.architecture"`).
**Returns:** The entry, or `None` if absent.
**Errors:** none
**Example:**
```rust
let arch = gguf.get_metadata("general.architecture").and_then(|v| v.as_str());
```

### `GgufFile.model_config`
**Signature:** `pub fn model_config(&self) -> std::result::Result<ModelConfig, GgufError>`
**Purpose:** Extract architecture hyperparameters (`ModelConfig`) from the parsed GGUF header.
**Parameters:** none
**Returns:** The extracted `ModelConfig`.
**Errors:** `GgufError::MissingMetadata` or `GgufError::MetadataTypeMismatch` when required keys are missing or mistyped.
**Example:**
```rust
let cfg = gguf.model_config()?;
```

### `GgufFile.total_tensor_bytes`
**Signature:** `pub fn total_tensor_bytes(&self) -> u64`
**Purpose:** Total raw byte footprint of all tensors declared in the GGUF header.
**Parameters:** none
**Returns:** The byte count as `u64`.
**Errors:** none
**Example:**
```rust
let mb = gguf.total_tensor_bytes() / (1 << 20);
```

### `GgufFile.tensors`
**Signature:** `pub fn tensors(&self) -> &HashMap<String, TensorInfo>`
**Purpose:** Borrow the complete map of tensor header descriptors keyed by tensor name.
**Parameters:** none
**Returns:** A reference to the tensor map.
**Errors:** none
**Example:**
```rust
for (name, info) in gguf.tensors() { println!("{name}: {:?}", info.shape); }
```

### `GgufFile.tensor_info`
**Signature:** `pub fn tensor_info(&self, name: &str) -> Option<&TensorInfo>`
**Purpose:** Look up a tensor header descriptor by tensor name.
**Parameters:** `name` - GGUF tensor name (e.g., `"token_embd.weight"`).
**Returns:** The descriptor, or `None` if absent.
**Errors:** none
**Example:**
```rust
let emb = gguf.tensor_info("token_embd.weight");
```

### `ModelConfig`
**Signature:** `pub struct ModelConfig`
**Purpose:** LLaMA/BitNet/Falcon-3 architecture hyperparameters extracted from a GGUF v3 header.
**Parameters:** none
**Returns:** nothing
**Errors:** none
**Example:**
```rust
let cfg = &loaded.config;
```

### `ModelConfig.vocab_size`
**Signature:** `pub vocab_size: u32`
**Purpose:** Vocabulary size (`{arch}.vocab_size`, or derived from `tokenizer.ggml.tokens` / `token_embd.weight`).
**Parameters:** none
**Returns:** nothing
**Errors:** none
**Example:**
```rust
let v = loaded.config.vocab_size;
```

### `ModelConfig.embedding_dim`
**Signature:** `pub embedding_dim: u32`
**Purpose:** Hidden state / residual stream width (`{arch}.embedding_length`).
**Parameters:** none
**Returns:** nothing
**Errors:** none
**Example:**
```rust
let d = loaded.config.embedding_dim;
```

### `ModelConfig.n_layers`
**Signature:** `pub n_layers: u32`
**Purpose:** Number of stacked decoder blocks (`{arch}.block_count`).
**Parameters:** none
**Returns:** nothing
**Errors:** none
**Example:**
```rust
let layers = loaded.config.n_layers;
```

### `ModelConfig.n_heads`
**Signature:** `pub n_heads: u32`
**Purpose:** Number of query attention heads (`{arch}.attention.head_count`).
**Parameters:** none
**Returns:** nothing
**Errors:** none
**Example:**
```rust
let heads = loaded.config.n_heads;
```

### `ModelConfig.n_kv_heads`
**Signature:** `pub n_kv_heads: u32`
**Purpose:** Number of key/value attention heads for Grouped Query Attention (`{arch}.attention.head_count_kv`).
**Parameters:** none
**Returns:** nothing
**Errors:** none
**Example:**
```rust
let kv = loaded.config.n_kv_heads;
```

### `ModelConfig.head_dim`
**Signature:** `pub head_dim: u32`
**Purpose:** Per-head query/key dimension (`{arch}.attention.key_length`, `blk.0.attn_q.weight` rows / `n_heads`, or `embedding_dim / n_heads`).
**Parameters:** none
**Returns:** nothing
**Errors:** none
**Example:**
```rust
let hd = loaded.config.head_dim;
```

### `ModelConfig.context_length`
**Signature:** `pub context_length: u32`
**Purpose:** Maximum trained sequence context length (`{arch}.context_length`).
**Parameters:** none
**Returns:** nothing
**Errors:** none
**Example:**
```rust
let ctx = loaded.config.context_length;
```

### `ModelConfig.intermediate_size`
**Signature:** `pub intermediate_size: u32`
**Purpose:** Gated feed-forward intermediate hidden dimension (`{arch}.feed_forward_length`).
**Parameters:** none
**Returns:** nothing
**Errors:** none
**Example:**
```rust
let ff = loaded.config.intermediate_size;
```

### `ModelConfig.rope_theta`
**Signature:** `pub rope_theta: f32`
**Purpose:** Rotary Position Embedding base frequency theta (`{arch}.rope.freq_base`).
**Parameters:** none
**Returns:** nothing
**Errors:** none
**Example:**
```rust
let theta = loaded.config.rope_theta;
```

### `ModelConfig.rms_norm_eps`
**Signature:** `pub rms_norm_eps: f32`
**Purpose:** RMSNorm epsilon constant (`{arch}.attention.layer_norm_rms_epsilon`).
**Parameters:** none
**Returns:** nothing
**Errors:** none
**Example:**
```rust
let eps = loaded.config.rms_norm_eps;
```

### `ModelConfig.rope_type`
**Signature:** `pub rope_type: i32`
**Purpose:** RoPE pair layout code (`0` = interleaved NORM, `2` = halved NeoX/HF).
**Parameters:** none
**Returns:** nothing
**Errors:** none
**Example:**
```rust
let halved = loaded.config.rope_type == 2;
```

### `ModelConfig.hidden_act`
**Signature:** `pub hidden_act: String`
**Purpose:** Feed-forward gate activation name (`"silu"`, `"relu2"`, etc.).
**Parameters:** none
**Returns:** nothing
**Errors:** none
**Example:**
```rust
println!("{}", loaded.config.hidden_act);
```

### `ModelConfig.model_name`
**Signature:** `pub model_name: Option<String>`
**Purpose:** Optional human-readable model name from `general.name`.
**Parameters:** none
**Returns:** nothing
**Errors:** none
**Example:**
```rust
let name = loaded.config.model_name.as_deref().unwrap_or("unknown");
```

### `MetadataValue`
**Signature:** `pub enum MetadataValue`
**Purpose:** A typed key-value metadata entry stored in a GGUF v3 header.
**Parameters:** none
**Returns:** nothing
**Errors:** none
**Example:**
```rust
let v: &MetadataValue = gguf.get_metadata("general.name").unwrap();
```

### `MetadataValue.U8`
**Signature:** `U8(u8)`
**Purpose:** Unsigned 8-bit integer.
**Parameters:** none
**Returns:** nothing
**Errors:** none
**Example:**
```rust
if let MetadataValue::U8(n) = v { println!("{n}"); }
```

### `MetadataValue.I8`
**Signature:** `I8(i8)`
**Purpose:** Signed 8-bit integer.
**Parameters:** none
**Returns:** nothing
**Errors:** none
**Example:**
```rust
if let MetadataValue::I8(n) = v { println!("{n}"); }
```

### `MetadataValue.U16`
**Signature:** `U16(u16)`
**Purpose:** Unsigned 16-bit integer.
**Parameters:** none
**Returns:** nothing
**Errors:** none
**Example:**
```rust
if let MetadataValue::U16(n) = v { println!("{n}"); }
```

### `MetadataValue.I16`
**Signature:** `I16(i16)`
**Purpose:** Signed 16-bit integer.
**Parameters:** none
**Returns:** nothing
**Errors:** none
**Example:**
```rust
if let MetadataValue::I16(n) = v { println!("{n}"); }
```

### `MetadataValue.U32`
**Signature:** `U32(u32)`
**Purpose:** Unsigned 32-bit integer.
**Parameters:** none
**Returns:** nothing
**Errors:** none
**Example:**
```rust
if let MetadataValue::U32(n) = v { println!("{n}"); }
```

### `MetadataValue.I32`
**Signature:** `I32(i32)`
**Purpose:** Signed 32-bit integer.
**Parameters:** none
**Returns:** nothing
**Errors:** none
**Example:**
```rust
if let MetadataValue::I32(n) = v { println!("{n}"); }
```

### `MetadataValue.U64`
**Signature:** `U64(u64)`
**Purpose:** Unsigned 64-bit integer.
**Parameters:** none
**Returns:** nothing
**Errors:** none
**Example:**
```rust
if let MetadataValue::U64(n) = v { println!("{n}"); }
```

### `MetadataValue.I64`
**Signature:** `I64(i64)`
**Purpose:** Signed 64-bit integer.
**Parameters:** none
**Returns:** nothing
**Errors:** none
**Example:**
```rust
if let MetadataValue::I64(n) = v { println!("{n}"); }
```

### `MetadataValue.F32`
**Signature:** `F32(f32)`
**Purpose:** 32-bit floating-point number.
**Parameters:** none
**Returns:** nothing
**Errors:** none
**Example:**
```rust
if let MetadataValue::F32(x) = v { println!("{x}"); }
```

### `MetadataValue.F64`
**Signature:** `F64(f64)`
**Purpose:** 64-bit floating-point number.
**Parameters:** none
**Returns:** nothing
**Errors:** none
**Example:**
```rust
if let MetadataValue::F64(x) = v { println!("{x}"); }
```

### `MetadataValue.Bool`
**Signature:** `Bool(bool)`
**Purpose:** Boolean flag.
**Parameters:** none
**Returns:** nothing
**Errors:** none
**Example:**
```rust
if let MetadataValue::Bool(b) = v { println!("{b}"); }
```

### `MetadataValue.String`
**Signature:** `String(String)`
**Purpose:** UTF-8 string value.
**Parameters:** none
**Returns:** nothing
**Errors:** none
**Example:**
```rust
if let MetadataValue::String(s) = v { println!("{s}"); }
```

### `MetadataValue.Array`
**Signature:** `Array(Vec<MetadataValue>)`
**Purpose:** Homogeneous array of nested metadata values.
**Parameters:** none
**Returns:** nothing
**Errors:** none
**Example:**
```rust
if let MetadataValue::Array(items) = v { println!("{}", items.len()); }
```

### `MetadataValue.as_u32`
**Signature:** `pub fn as_u32(&self) -> Option<u32>`
**Purpose:** Return the inner `u32` when this value is `MetadataValue::U32`.
**Parameters:** none
**Returns:** `Some(u32)` for a `U32` value, otherwise `None`.
**Errors:** none
**Example:**
```rust
let n = v.as_u32();
```

### `MetadataValue.as_i32`
**Signature:** `pub fn as_i32(&self) -> Option<i32>`
**Purpose:** Return the inner `i32` when this value is `MetadataValue::I32`.
**Parameters:** none
**Returns:** `Some(i32)` for an `I32` value, otherwise `None`.
**Errors:** none
**Example:**
```rust
let n = v.as_i32();
```

### `MetadataValue.as_u64`
**Signature:** `pub fn as_u64(&self) -> Option<u64>`
**Purpose:** Return the inner `u64` when this value is `MetadataValue::U64`.
**Parameters:** none
**Returns:** `Some(u64)` for a `U64` value, otherwise `None`.
**Errors:** none
**Example:**
```rust
let n = v.as_u64();
```

### `MetadataValue.as_f32`
**Signature:** `pub fn as_f32(&self) -> Option<f32>`
**Purpose:** Return the inner `f32` when this value is `MetadataValue::F32`.
**Parameters:** none
**Returns:** `Some(f32)` for an `F32` value, otherwise `None`.
**Errors:** none
**Example:**
```rust
let x = v.as_f32();
```

### `MetadataValue.as_str`
**Signature:** `pub fn as_str(&self) -> Option<&str>`
**Purpose:** Borrow the inner string slice when this value is `MetadataValue::String`.
**Parameters:** none
**Returns:** `Some(&str)` for a `String` value, otherwise `None`.
**Errors:** none
**Example:**
```rust
let s = v.as_str();
```

### `MetadataValue.as_bool`
**Signature:** `pub fn as_bool(&self) -> Option<bool>`
**Purpose:** Return the inner `bool` when this value is `MetadataValue::Bool`.
**Parameters:** none
**Returns:** `Some(bool)` for a `Bool` value, otherwise `None`.
**Errors:** none
**Example:**
```rust
let b = v.as_bool();
```

### `MetadataValue.as_array`
**Signature:** `pub fn as_array(&self) -> Option<&[MetadataValue]>`
**Purpose:** Borrow the inner slice when this value is `MetadataValue::Array`.
**Parameters:** none
**Returns:** `Some(&[MetadataValue])` for an `Array` value, otherwise `None`.
**Errors:** none
**Example:**
```rust
let items = v.as_array();
```

### `TensorInfo`
**Signature:** `pub struct TensorInfo`
**Purpose:** Header descriptor for one tensor in a GGUF v3 file.
**Parameters:** none
**Returns:** nothing
**Errors:** none
**Example:**
```rust
let info = gguf.tensor_info("token_embd.weight").unwrap();
```

### `TensorInfo.name`
**Signature:** `pub name: String`
**Purpose:** Tensor name (e.g., `"blk.0.attn_q.weight"`).
**Parameters:** none
**Returns:** nothing
**Errors:** none
**Example:**
```rust
println!("{}", info.name);
```

### `TensorInfo.shape`
**Signature:** `pub shape: Vec<usize>`
**Purpose:** Shape dimensions ordered outermost-first (`[rows, cols]`, reversed from GGUF's innermost-first order).
**Parameters:** none
**Returns:** nothing
**Errors:** none
**Example:**
```rust
let rows = info.shape[0];
```

### `TensorInfo.ggml_type`
**Signature:** `pub ggml_type: GgmlType`
**Purpose:** Element storage format in the GGUF data section.
**Parameters:** none
**Returns:** nothing
**Errors:** none
**Example:**
```rust
let t = info.ggml_type;
```

### `TensorInfo.offset`
**Signature:** `pub offset: u64`
**Purpose:** Relative byte offset from the start of the GGUF tensor data section.
**Parameters:** none
**Returns:** nothing
**Errors:** none
**Example:**
```rust
let off = info.offset;
```

### `TensorInfo.n_elements`
**Signature:** `pub n_elements: u64`
**Purpose:** Total element count across all dimensions.
**Parameters:** none
**Returns:** nothing
**Errors:** none
**Example:**
```rust
let n = info.n_elements;
```

### `GgmlType`
**Signature:** `pub enum GgmlType`
**Purpose:** Tensor element storage types supported in GGUF v3 files.
**Parameters:** none
**Returns:** nothing
**Errors:** none
**Example:**
```rust
match info.ggml_type { GgmlType::I2S => {}, _ => {} }
```

### `GgmlType.F32`
**Signature:** `F32 = 0`
**Purpose:** IEEE 754 32-bit single-precision float.
**Parameters:** none
**Returns:** nothing
**Errors:** none
**Example:**
```rust
GgmlType::F32
```

### `GgmlType.F16`
**Signature:** `F16 = 1`
**Purpose:** IEEE 754 16-bit half-precision float.
**Parameters:** none
**Returns:** nothing
**Errors:** none
**Example:**
```rust
GgmlType::F16
```

### `GgmlType.BF16`
**Signature:** `BF16 = 30`
**Purpose:** 16-bit Brain Floating Point (`bf16`).
**Parameters:** none
**Returns:** nothing
**Errors:** none
**Example:**
```rust
GgmlType::BF16
```

### `GgmlType.TQ1_0`
**Signature:** `TQ1_0 = 34`
**Purpose:** `llama.cpp` base-3 packed ternary block (`256` weights + `f16` block scale, `54` bytes).
**Parameters:** none
**Returns:** nothing
**Errors:** none
**Example:**
```rust
GgmlType::TQ1_0
```

### `GgmlType.TQ2_0`
**Signature:** `TQ2_0 = 35`
**Purpose:** `llama.cpp` 2-bit packed ternary block (`256` weights + `f16` block scale, `66` bytes).
**Parameters:** none
**Returns:** nothing
**Errors:** none
**Example:**
```rust
GgmlType::TQ2_0
```

### `GgmlType.I2S`
**Signature:** `I2S = 36`
**Purpose:** `BitNet.cpp` `I2_S` 2-bit interleaved ternary matrix + single per-tensor `f32` scale tail.
**Parameters:** none
**Returns:** nothing
**Errors:** none
**Example:**
```rust
GgmlType::I2S
```

### `GgmlType.Q2_0`
**Signature:** `Q2_0 = 42`
**Purpose:** `llama.cpp` / PrismML `Q2_0` 2-bit block-scaled ternary (`64` weights + `f16` scale = `18` bytes, or legacy `128`-weight `34`-byte block).
**Parameters:** none
**Returns:** nothing
**Errors:** none
**Example:**
```rust
GgmlType::Q2_0
```

### `GgmlType.PQ2_0`
**Signature:** `PQ2_0 = 142`
**Purpose:** PrismML `PQ2_0` 2-bit block-scaled ternary (`128` weights + `f16` scale = `34` bytes, `2.125` bpw).
**Parameters:** none
**Returns:** nothing
**Errors:** none
**Example:**
```rust
GgmlType::PQ2_0
```

### `GgufError`
**Signature:** `pub enum GgufError`
**Purpose:** Errors surfaced while opening, parsing, or extracting configuration from a GGUF v3 file.
**Parameters:** none
**Returns:** nothing
**Errors:** none
**Example:**
```rust
match load_model(path) { Err(e) => eprintln!("{e:?}"), Ok(_) => {} }
```

### `GgufError.BadMagic`
**Signature:** `BadMagic(u32)`
**Purpose:** File header did not start with the little-endian `"GGUF"` magic (`0x46554747`).
**Parameters:** none
**Returns:** nothing
**Errors:** none
**Example:**
```rust
if let Err(GgufError::BadMagic(m)) = GgufFile::open(path) { /* not a GGUF file */ }
```

### `GgufError.UnsupportedVersion`
**Signature:** `UnsupportedVersion(u32)`
**Purpose:** File header declared a GGUF format version other than v3.
**Parameters:** none
**Returns:** nothing
**Errors:** none
**Example:**
```rust
if let Err(GgufError::UnsupportedVersion(v)) = GgufFile::open(path) { /* wrong version */ }
```

### `GgufError.InvalidValueType`
**Signature:** `InvalidValueType(u32)`
**Purpose:** Header metadata entry used an unknown GGUF value type tag.
**Parameters:** none
**Returns:** nothing
**Errors:** none
**Example:**
```rust
if let Err(GgufError::InvalidValueType(t)) = GgufFile::open(path) { /* unknown tag */ }
```

### `GgufError.InvalidString`
**Signature:** `InvalidString(#[from] std::string::FromUtf8Error)`
**Purpose:** A GGUF string in metadata or tensor headers contained invalid UTF-8 bytes.
**Parameters:** none
**Returns:** nothing
**Errors:** none
**Example:**
```rust
if let Err(GgufError::InvalidString(e)) = GgufFile::open(path) { /* bad UTF-8 */ }
```

### `GgufError.UnsupportedTensorType`
**Signature:** `UnsupportedTensorType(u32)`
**Purpose:** A tensor declared a GGML element type code not supported by this engine.
**Parameters:** none
**Returns:** nothing
**Errors:** none
**Example:**
```rust
if let Err(GgufError::UnsupportedTensorType(code)) = load_model(path) { /* unsupported */ }
```

### `GgufError.TensorShapeMismatch`
**Signature:** `TensorShapeMismatch { expected: u64, actual: u64, }`
**Purpose:** Tensor rank or element count did not match the expected dimensions.
**Parameters:** none
**Returns:** nothing
**Errors:** none
**Example:**
```rust
if let Err(GgufError::TensorShapeMismatch { expected, actual }) = load_model(path) { /* mismatch */ }
```

### `GgufError.MissingMetadata`
**Signature:** `MissingMetadata(String)`
**Purpose:** Required metadata key or tensor name was absent from the GGUF header.
**Parameters:** none
**Returns:** nothing
**Errors:** none
**Example:**
```rust
if let Err(GgufError::MissingMetadata(key)) = load_model(path) { eprintln!("missing {key}"); }
```

### `GgufError.MetadataTypeMismatch`
**Signature:** `MetadataTypeMismatch { key: String, expected: &'static str, }`
**Purpose:** Metadata key existed, but its value type did not match what was expected.
**Parameters:** none
**Returns:** nothing
**Errors:** none
**Example:**
```rust
if let Err(GgufError::MetadataTypeMismatch { key, expected }) = load_model(path) { /* wrong type */ }
```

### `GgufError.Io`
**Signature:** `Io(#[from] std::io::Error)`
**Purpose:** Underlying filesystem or stream I/O failure while reading the GGUF source.
**Parameters:** none
**Returns:** nothing
**Errors:** none
**Example:**
```rust
if let Err(GgufError::Io(e)) = load_model(path) { eprintln!("{e}"); }
```

### `BACKEND_ENV`
**Signature:** `pub const BACKEND_ENV: &str = "TERNARY_BACKEND";`
**Purpose:** Environment variable for explicitly selecting a compute backend.
**Parameters:** none
**Returns:** nothing
**Errors:** none
**Example:**
```rust
std::env::set_var(BACKEND_ENV, "cpu");
```

### `ROPE_LAYOUT_ENV`
**Signature:** `pub const ROPE_LAYOUT_ENV: &str = "TERNARY_ROPE_LAYOUT";`
**Purpose:** Environment variable name (`"TERNARY_ROPE_LAYOUT"`) overriding RoPE pair layout (`"interleaved"` or `"halved"`).
**Parameters:** none
**Returns:** nothing
**Errors:** none
**Example:**
```rust
std::env::set_var(ROPE_LAYOUT_ENV, "halved");
```

## Changes since the last version
v2.0.0 (docs only)

- Added: `GgmlType.Q2_0`, `GgmlType.PQ2_0`.
- Changed: Updated documentation for `SamplerConfig`, `ModelConfig.head_dim`, and `ROPE_LAYOUT_ENV`, and refreshed signatures for `GgufError.TensorShapeMismatch` and `GgufError.MetadataTypeMismatch`.
- Removed: none.

## Not part of the API
Everything outside the crate root stays inside the project and is not part of the API: the SIMD backends (`AVX-512`, `AVX2`, `ARM64 NEON`), the `wgpu`/WGSL compute shaders, packed tensor storage, and individual neural-network layers. Callers should use only the items exported from `src/lib.rs` and not reach into these internal modules.
