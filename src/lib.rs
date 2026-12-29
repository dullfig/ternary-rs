//! Pure-Rust 1.58-bit ternary LLM inference engine (`BitNet b1.58`, `Falcon-3 1.58-bit`) and
//! OpenAI-compatible HTTP/1.1 & SSE server.
//!
//! This crate root (`src/lib.rs`) is the sole public API surface of `ternary-rs`. All SIMD
//! (`AVX-512`, `AVX2`, `ARM64 NEON`), `wgpu`/WGSL compute shaders, packed tensor storage, and
//! individual neural-network layers are private modules behind these exports.

#[allow(dead_code)]
mod compute;
mod gguf;
#[allow(dead_code)]
mod layers;
mod loader;
#[allow(dead_code)]
mod ops;
mod probe;
mod server;
#[allow(dead_code)]
mod tensor;
mod tokenizer;

// ---------------------------------------------------------------------------
// Model loading & inference
// ---------------------------------------------------------------------------

/// Load a GGUF v3 ternary transformer model and its BPE tokenizer from disk onto the fastest
/// detected compute backend (VRAM-resident `wgpu` GPU or multi-core SIMD CPU).
///
/// # Arguments
/// * `path` - filesystem path to the `.gguf` model file
///
/// # Returns
/// A [`LoadedModel`] bundling the ready-to-run [`TransformerModel`], [`Tokenizer`], and [`ModelConfig`].
///
/// # Errors
/// Returns [`GgufError`] if the file cannot be read, required header metadata or tensors are
/// missing, or a tensor declares an unsupported GGML storage type.
pub use loader::load_model;

/// Bundle of a loaded [`TransformerModel`], its [`Tokenizer`], and extracted [`ModelConfig`]
/// returned by [`load_model`].
///
/// # Fields
/// * `model` - the loaded [`TransformerModel`] ready for forward passes or generation
/// * `tokenizer` - the [`Tokenizer`] paired with the model vocabulary and chat template
/// * `config` - the [`ModelConfig`] hyperparameters parsed from the GGUF header
///
/// # Errors
/// Construction errors are surfaced by [`load_model`] as [`GgufError`].
pub use loader::LoadedModel;

/// Complete 1.58-bit transformer language model executing either on the VRAM-resident `wgpu`
/// pipeline or on multi-core SIMD CPU kernels (`AVX-512`, `AVX2`, `NEON`, or scalar fallback).
///
/// # Methods
/// Provides stateless forward passes (`forward`, `forward_last`), KV-cached incremental forward
/// passes (`forward_cached`, `forward_cached_last`), cache allocation (`create_kv_cache`),
/// autoregressive sampling (`generate`), token embedding lookup (`token_embedding`), and one-way
/// GPU-to-CPU fallback (`use_cpu_backend`).
///
/// # Returns
/// Forward methods return raw `Vec<f32>` vocabulary logits; `generate` returns `Vec<u32>` token IDs.
///
/// # Panics
/// Forward and lookup methods panic if an input token slice is empty, a token ID exceeds
/// `vocab_size()`, or a cached call exceeds `cache.max_seq_len()`.
pub use layers::model::TransformerModel;

/// Multi-layer key/value cache for incremental autoregressive decoding and `O(1)` multi-turn
/// prefix reuse across CPU and GPU-resident execution.
///
/// # Methods
/// Allocated via [`TransformerModel::create_kv_cache`]; supports `seq_len`, `max_seq_len`,
/// `n_layers`, `memory_bytes`, `truncate(new_len)` for zero-copy prefix rewinding, and `clear`.
///
/// # Returns
/// Length and capacity accessors return token counts or byte sizes as `usize`.
///
/// # Panics
/// `truncate(new_len)` panics if `new_len > seq_len()`.
pub use layers::kv_cache::ModelKvCache;

/// Stateful token sampler combining temperature scaling, top-k, top-p (nucleus) filtering,
/// repetition-penalty tracking, and an internal `xorshift64` PRNG.
///
/// # Arguments
/// Constructed via `Sampler::new(config, seed)` with a [`SamplerConfig`] and 64-bit seed, or
/// `Sampler::greedy()` for deterministic argmax selection.
///
/// # Returns
/// `sample(&mut self, logits)` returns the selected vocabulary token ID (`u32`);
/// `sample_with_prob` returns `(u32, f32)` with the token's post-temperature probability.
///
/// # Panics
/// `sample` and `sample_with_prob` panic if the `logits` slice is empty.
pub use layers::sampler::Sampler;

/// Sampling hyperparameters controlling token selection in [`Sampler`] and
/// [`TransformerModel::generate`].
///
/// # Fields
/// * `temperature` - logit scaling factor (`0.0` selects deterministic greedy argmax)
/// * `top_k` - candidate count cap (`0` disables top-k filtering)
/// * `top_p` - nucleus cumulative probability threshold in `(0.0, 1.0]` (`1.0` disables)
/// * `repetition_penalty` - divisor/multiplier applied to recent token logits (`1.0` disables)
/// * `repetition_window` - number of recent tokens tracked for repetition penalty (`0` disables)
///
/// # Returns
/// Convenience constructors `SamplerConfig::greedy()`, `top_k(k, temp)`, and `top_p(p, temp)`
/// return a configured `SamplerConfig`.
///
/// # Errors
/// None; holds plain sampling configuration values.
pub use layers::sampler::SamplerConfig;

// ---------------------------------------------------------------------------
// Tokenization & chat formatting
// ---------------------------------------------------------------------------

/// BPE tokenizer (`SentencePiece` or `GPT-2` / `LLaMA-3` / `Falcon-3`) and chat-prompt formatter
/// constructed from GGUF header metadata.
///
/// # Arguments
/// Built via `Tokenizer::from_gguf(&gguf)` or loaded automatically by [`load_model`]; `encode`
/// accepts `(text, add_bos)` where `should_add_bos()` supplies the model's default BOS policy.
///
/// # Returns
/// `encode` returns `Vec<u32>` token IDs; `decode` returns a UTF-8 `String`; `decode_token_bytes`
/// returns raw `Vec<u8>` bytes for split-UTF-8 streaming; `format_chat_messages` renders prompts.
///
/// # Errors
/// `Tokenizer::from_gguf` returns [`GgufError`] when `tokenizer.ggml.tokens` metadata is missing
/// or mistyped.
pub use tokenizer::Tokenizer;

/// Chat prompt and stop-marker template style detected from GGUF metadata or model naming.
///
/// # Variants
/// * `Raw` - plain base-model completion with no role markers
/// * `BitNetRoleEot` - `User: {msg}<|eot_id|>Assistant: ` (`BitNet-b1.58-2B-4T`)
/// * `Llama3Header` - `<|start_header_id|>{role}<|end_header_id|>\n\n{msg}<|eot_id|>`
/// * `Falcon3Role` - `<|user|>\n{msg}\n<|assistant|>\n` (`Falcon3-7B-Instruct-1.58bit`)
/// * `ChatMl` - `<|im_start|>{role}\n{msg}<|im_end|>\n`
///
/// # Returns
/// Returned by [`Tokenizer::detect_chat_template`] and [`OpenAiServer::chat_template`].
///
/// # Errors
/// None.
pub use tokenizer::ChatTemplate;

// ---------------------------------------------------------------------------
// OpenAI-compatible HTTP/1.1 & SSE server
// ---------------------------------------------------------------------------

/// Zero-dependency OpenAI-compatible HTTP/1.1 and Server-Sent Events (`text/event-stream`)
/// inference server backed by `std::net::TcpListener`.
///
/// # Arguments
/// Constructed via `OpenAiServer::new(model, tokenizer, config)` and run either synchronously
/// with `serve_blocking(listener)` or in the background with `spawn(listener)`.
///
/// # Returns
/// `new` returns `Arc<OpenAiServer>`; `spawn` returns a [`ServerHandle`] serving `/v1/models`,
/// `/v1/chat/completions`, `/v1/completions`, and `/health` with `O(1)` multi-turn KV prefix reuse.
///
/// # Errors
/// `serve_blocking` and `spawn` return `std::io::Error` on socket accept or configuration failure.
pub use server::OpenAiServer;

/// Runtime configuration for [`OpenAiServer::new`].
///
/// # Fields
/// * `model_id` - canonical model identifier reported by `GET /v1/models`
/// * `max_seq_len` - KV-cache context window capacity in tokens
/// * `default_max_tokens` - fallback `max_tokens` when omitted in client requests
/// * `api_key` - optional Bearer token required in `Authorization` headers (`None` disables auth)
/// * `force_raw_template` - bypass chat-template wrapping when `true`
/// * `model_name_hint` - optional GGUF `general.name` hint for [`ChatTemplate`] auto-detection
///
/// # Returns
/// `ServerConfig::default()` provides sensible local defaults (`4096` context, `512` max tokens).
///
/// # Errors
/// None.
pub use server::ServerConfig;

/// Lifecycle handle for a background [`OpenAiServer`] started via [`OpenAiServer::spawn`].
///
/// # Methods
/// * `local_addr(&self)` - returns the bound `std::net::SocketAddr` (including ephemeral ports)
/// * `shutdown(self)` - signals the accept loop to stop and joins the background listener thread
///
/// # Returns
/// `local_addr` returns `std::net::SocketAddr`; `shutdown` consumes the handle and returns `()`.
///
/// # Errors
/// None; dropping the handle also stops and joins the listener thread cleanly.
pub use server::ServerHandle;

// ---------------------------------------------------------------------------
// GGUF v3 header inspection & error types
// ---------------------------------------------------------------------------

/// Parsed GGUF v3 file handle providing cheap header, hyperparameter, metadata, and tensor-manifest
/// inspection without loading tensor weights into memory.
///
/// # Arguments
/// Opened from disk via `GgufFile::open(path)` or from any seekable stream via
/// `GgufFile::open_reader(reader)`.
///
/// # Returns
/// Exposes `model_config()`, `metadata()`, `get_metadata(key)`, `tensors()`, `tensor_info(name)`,
/// and `total_tensor_bytes()`.
///
/// # Errors
/// `open`, `open_reader`, and `model_config` return [`GgufError`] on I/O, magic/version, or
/// metadata validation failures.
pub use gguf::GgufFile;

/// Model architecture hyperparameters extracted from GGUF v3 header metadata.
///
/// # Fields
/// Carries `vocab_size`, `embedding_dim`, `n_layers`, `n_heads`, `n_kv_heads`, `head_dim`,
/// `context_length`, `intermediate_size`, `rope_theta`, `rms_norm_eps`, `rope_type`, `hidden_act`,
/// and `model_name`.
///
/// # Returns
/// Returned by [`GgufFile::model_config`] and stored on [`LoadedModel::config`].
///
/// # Errors
/// Missing or mistyped GGUF hyperparameter keys surface as [`GgufError`] from `model_config()`.
pub use gguf::ModelConfig;

/// Typed metadata value stored in a GGUF v3 header key-value map.
///
/// # Variants
/// Covers scalar integers (`U8`..`I64`), floats (`F32`, `F64`), `Bool`, UTF-8 `String`, and
/// nested `Array(Vec<MetadataValue>)`, with typed borrowing helpers (`as_u32`, `as_str`, etc.).
///
/// # Returns
/// Returned by [`GgufFile::metadata`] and [`GgufFile::get_metadata`]; typed accessors return
/// `Option<T>`.
///
/// # Errors
/// None; mismatched accessor calls simply return `None`.
pub use gguf::MetadataValue;

/// Header descriptor for a single tensor declared in a GGUF v3 file.
///
/// # Fields
/// * `name` - tensor identifier (e.g., `"blk.0.attn_q.weight"`)
/// * `shape` - dimensions ordered outermost-first (`[rows, cols]`)
/// * `ggml_type` - storage element format ([`GgmlType`])
/// * `offset` - byte offset relative to the GGUF tensor data section
/// * `n_elements` - total element count across all dimensions
///
/// # Returns
/// Returned by [`GgufFile::tensors`] and [`GgufFile::tensor_info`].
///
/// # Errors
/// None.
pub use gguf::TensorInfo;

/// Element storage format code for a tensor in a GGUF v3 file.
///
/// # Variants
/// `F32` (`0`), `F16` (`1`), `BF16` (`30`), `TQ1_0` (`34`, base-3 ternary), `TQ2_0` (`35`, 2-bit
/// ternary), `I2S` (`36`, `BitNet.cpp` 2-bit interleaved ternary with per-tensor `f32` scale),
/// `Q2_0` (`42`, `llama.cpp` / PrismML 2-bit block-scaled ternary with `64`-weight `18`-byte or
/// legacy `128`-weight `34`-byte blocks), and `PQ2_0` (`142`, PrismML 2-bit `128`-weight `34`-byte
/// block-scaled ternary).
///
/// # Returns
/// Stored on [`TensorInfo::ggml_type`] and convertible from raw GGUF type codes via `TryFrom<u32>`.
///
/// # Errors
/// `GgmlType::try_from(code)` returns [`GgufError::UnsupportedTensorType`] for unknown codes.
pub use gguf::GgmlType;

/// Error type returned by GGUF v3 parsing, [`load_model`], and [`Tokenizer::from_gguf`].
///
/// # Variants
/// `BadMagic`, `UnsupportedVersion`, `InvalidValueType`, `InvalidString`, `UnsupportedTensorType`,
/// `TensorShapeMismatch`, `MissingMetadata`, `MetadataTypeMismatch`, and `Io`.
///
/// # Returns
/// Implements `std::error::Error` and `std::fmt::Display`.
///
/// # Errors
/// This enum is the crate's error value itself.
pub use gguf::GgufError;

// ---------------------------------------------------------------------------
// Runtime configuration constants
// ---------------------------------------------------------------------------

/// Environment variable name (`"TERNARY_BACKEND"`) for explicitly selecting a compute backend
/// (`"avx512"`, `"avx2"`, `"neon"`, `"wgpu"`, or `"scalar"`).
///
/// # Arguments
/// Read from `std::env::var(BACKEND_ENV)` during [`load_model`] backend initialization.
///
/// # Returns
/// Static string slice `"TERNARY_BACKEND"`.
///
/// # Errors
/// Unrecognized or unsupported values log a warning and fall back to automatic hardware detection.
pub use compute::BACKEND_ENV;

/// Environment variable name (`"TERNARY_ROPE_LAYOUT"`) for overriding Rotary Position Embedding
/// pair layout (`"interleaved"` or `"halved"`).
///
/// # Arguments
/// Read from `std::env::var(ROPE_LAYOUT_ENV)` during [`load_model`] model construction.
///
/// # Returns
/// Static string slice `"TERNARY_ROPE_LAYOUT"`.
///
/// # Errors
/// Unrecognized values log a warning and fall back to GGUF architecture/metadata rules.
pub use loader::ROPE_LAYOUT_ENV;
