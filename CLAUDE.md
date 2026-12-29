# ternary-rs

Pure-Rust 1.58-bit inference engine. Ternary weights {-1, 0, +1}, zero multiplication.

## Architecture

### Core
- **Tensor** (`tensor.rs`) — 2-bit packed ternary storage (4 weights/byte, 16× vs f32). 8-bit quantized activations with absmax scaling. `FloatTensor` for `f32` norms/activations and `EmbeddingTable` for source-precision (`f16` or `f32`) embedding/output weights.
- **I2S Kernel** (`ops/matmul.rs`) — Ternary matrix-vector product via conditional add/sub/skip. Branch-free inner loop, byte-level unpacking with sub-byte row offset support.
- **LUT Kernel** (`ops/lut.rs`) — TL1 lookup-table kernel: pairs 2 weights → 4-bit index into 9-entry precomputed table. Zero arithmetic in hot loop.
- **Quantize** (`ops/quantize.rs`) — Absmax 8-bit activation quantization. Per-token scaling for batched inference.

### Layers (compose bottom-up, each is a standalone struct with `forward()`)
- **BitLinear** (`layers/bitlinear.rs`) — Ternary linear layer (replaces nn.Linear). Forward: quantize activations → ternary matmul → rescale by γ·scale.
- **RmsNorm** (`layers/rmsnorm.rs`) — Root Mean Square normalization (LLaMA-style, no bias).
- **RoPE** (`layers/rope.rs`) — Rotary Position Embeddings. Precomputed inverse-frequency table, per-head rotation. Supports multi-head and sequence-batch forward.
- **MultiHeadAttention** (`layers/attention.rs`) — Grouped Query Attention (GQA). Ternary Q/K/V/O projections via BitLinear, optional per-head Q/K RMSNorm (Qwen3), RoPE on Q and K, causal mask, softmax, output projection. Supports `n_kv_heads < n_heads`.
- **SwiGLU** (`layers/swiglu.rs`) — Gated FFN: `down(SiLU(gate(x)) ⊙ up(x))`. Three ternary projections.
- **TransformerBlock** (`layers/transformer.rs`) — Pre-norm decoder block: attn_norm → attention → residual → ffn_norm → SwiGLU → residual.
- **TransformerModel** (`layers/model.rs`) — Full LLM: embedding lookup → N transformer blocks → final RMSNorm → output projection (linear or tied embedding) → logits. Accepts token IDs, returns logit vectors.

### Accelerated execution
- **Tensor layout** (`tensor.rs`) — 128-weight interleaved blocks, matching GGUF I2S directly.
- **AVX-512 backend** (`compute/avx512.rs`) — multi-core 4-row 512-bit ZMM (`_mm512_maddubs_epi16`) 256-weight block-pair kernel (`avx512f` + `avx512bw`), fused sibling projections, batched prefill.
- **AVX2 backend** (`compute/avx2.rs`) — multi-core 4-row `vpmaddubsw` kernel, fused sibling projections, batched prefill.
- **ARM64 NEON backend** (`compute/neon.rs`) — multi-core 4-row baseline ARMv8-A 128-bit NEON (`vmull_s8`/`vmlal_s8`) kernel, fused sibling projections, batched prefill.
- **GPU runner** (`compute/gpu_model.rs`) — VRAM-resident weights/KV cache and full WGSL transformer, one submission per decode step.
- **Backend selection** (`compute/mod.rs`) — `TERNARY_BACKEND=avx512|avx2|neon|wgpu|scalar` override; benchmark complete model paths rather than assuming GPU wins.
- **OpenAI HTTP server & MultiSlice probe** (`server.rs`, `probe.rs`, `bin/bitnet-serve.rs`) — `std::net` HTTP/1.1 + SSE (`text/event-stream`) server implementing `/v1/capabilities`, `/v1/models`, `/v1/chat/completions` (including constrained `response_format` `json_object`/`json_schema` and schema-constrained `tools`/`tool_choice` via shared `cortex-grammar`), `/v1/completions`, `/v1/tokenize`, `/health`, `<100ms` header-only `--probe-json` (`schema_version: 1`) hardware/GGUF fit scanner, and `O(1)` multi-turn KV-cache prefix reuse.

### Loader
- **GGUF Parser** (`gguf.rs`) — GGUF v3 format parser. Loads `PQ2_0` (`g128` 34B block), `Q2_0` (`g64` 18B / legacy `g128` 34B block), `I2_S`, `TQ1_0` (base-3 packed), `TQ2_0` (2-bit packed), `F32`, `F16`, `BF16` tensors with exact per-block `f16` scales. Generic reader enables in-memory testing. `GgufFile::open()` parses header cheaply; tensor data loaded on demand via `load_ternary()` / `load_float()` / `load_embedding_table()`. Extracts `ModelConfig` from metadata.

## Key Invariants

- Ternary encoding: 0b00 = -1, 0b01 = 0, 0b10 = +1 (0b11 unused → zero)
- GGUF TQ2_0 encoding differs (0=neg, 1=zero, 2=pos) — remapped on load via `TQ2_REMAP`
- Matmul accumulates in i32 (safe: 127 × 4096 < i32::MAX)
- LUT kernel must produce identical results to I2S kernel (tested exhaustively)
- Row byte access handles sub-byte offsets when rows don't start on 4-value boundaries
- GGUF dimensions reversed on parse (GGUF stores innermost first, we store outermost first)
- Causal attention mask: token at position t can only attend to positions 0..=t
- Residual connections preserve gradient flow (pre-norm architecture)
- F32 activations at layer boundaries; f16 is permitted for weight storage only
- Matmul `i32` accumulators must be safe for full `i8` input range [-128, 127], not only quantized [-127, 127]
- GPU full-model cached forward must be numerically tested against AVX2

## Public API

- `TernaryTensor::pack(values, rows, cols)` — Pack ternary values into 2-bit storage
- `TernaryTensor::from_packed(data, rows, cols)` — From raw bytes (GGUF loading)
- `ActivationTensor::quantize(values, shape)` — Absmax 8-bit quantization
- `ternary_matvec(weights, input)` — I2S kernel, returns i32 accumulators
- `lut_matvec(weights, input)` — LUT kernel, returns i32 accumulators
- `BitLinear::new(weights, weight_scale).forward(input)` — End-to-end ternary linear
- `RmsNorm::new(weight, eps).forward(input)` — Normalization
- `RoPE::new(dim, base).forward(input, pos)` — Rotary position encoding
- `MultiHeadAttention::new(...).forward(input, seq_len, start_pos)` — GQA attention
- `SwiGLU::new(gate, up, down).forward(input)` — Gated FFN
- `TransformerBlock::new(...).forward(input, seq_len, start_pos)` — Single decoder layer
- `TransformerModel::new(...).forward(tokens, start_pos)` — Token IDs → logits
- `TransformerModel::with_embedding_table(...)` — Construct model preserving source `f16`/`f32` embeddings
- `TransformerModel::forward_last(tokens, start_pos)` — Logits for last token only
- `GgufFile::open(path)` / `open_reader(reader)` — Parse GGUF header
- `GgufFile::load_ternary(name)` → `(TernaryTensor, f32)` — Load ternary weights
- `GgufFile::load_float(name)` → `FloatTensor` — Load float weights
- `GgufFile::load_embedding_table(name)` → `EmbeddingTable` — Load 2D float weights preserving source `F16`
- `GgufFile::model_config()` → `ModelConfig` — Extract LLaMA hyperparameters

## Testing

315 active tests (+ 3 ignored real-GGUF multi-turn & 4K/8K/12K long-context tool suites) covering: bit packing roundtrips, I2S correctness, LUT-vs-I2S equivalence (exhaustive 9-combo), sub-byte alignment, quantization fidelity, layer forward passes, compression ratio, f16/bf16 conversion (exhaustive 65,536-pattern F16C/scalar equivalence, normals/subnormals/inf/NaN), GGUF header/metadata/tensor parsing (including Falcon-3 `vocab_size` derivation, `head_dim = 256`, and PrismML `PQ2_0` `g128` / `Q2_0` `g64` & legacy `g128` block-scaled unpacking), source-f16 and compressed 2-bit ternary embedding preservation, end-to-end BitNet `I2_S` + `F16`, Falcon-3 untied-`F16`, `PQ2_0`/`Q2_0` block-scaled `load_model`, Qwen3 per-head QK-Norm, and YaRN + packed-`f16`-KV 1-pass Online-Softmax long-context GPU/CPU equivalence, control-token/chat-template, `TokenType::UserDefined` literal newline & `<think>`/`<tool_call>` decoding, 3-stage `falcon3` and `qwen2`/`qwen3` single-digit BPE pre-tokenization, OpenAI HTTP/SSE endpoints (`/v1/capabilities`, `/v1/models`, `/v1/tokenize`, `/v1/chat/completions` with `cortex-grammar` `json_object` & `json_schema` `response_format`, template-aware Falcon-3 & Qwen3 ChatML `<tools>`/`<tool_call>`/`<tool_response>` `tools`/`tool_choice`, SSE `: keepalive` heartbeats, and near-limit `400 context_length_exceeded` guard, `/health`), FIPS 180-4 SHA-256, MultiSlice `--probe-json` mutual exclusion, and multi-turn KV-cache prefix reuse, TQ1_0 base-3 decode, TQ2_0 remap, RoPE properties (identity at pos 0, magnitude preservation, relative position, frequency hierarchy), softmax stability, GQA head grouping, causal masking, SiLU activation, SwiGLU gating, residual connections, full model forward pass with tied/untied embeddings, AVX-512 and ARM64 NEON lane/overflow simulators, and GPU/CPU cached equivalence.

## Roadmap

- [x] GGUF model loader
- [x] RoPE (rotary positional embeddings)
- [x] Multi-head attention with ternary Q/K/V (GQA)
- [x] SwiGLU feed-forward network
- [x] Full transformer forward pass (TransformerModel)
- [x] KV cache for autoregressive generation
- [x] Token sampler (top-k, top-p, temperature)
- [x] Multi-core AVX2 ternary kernel
- [x] VRAM-resident WGSL full-model GPU inference
- [x] Wire GGUF loader → TransformerModel construction (load_model helper)
- [x] GPU projection fusion and initial prefill optimization (synthetic benchmark)
- [x] Source-f16 embedding and float output storage preservation
- [x] Real-GGUF numerical/quality validation and sustained backend benchmarking (`microsoft/BitNet-b1.58-2B-4T-gguf`)
- [x] AVX-512 (`avx512f` + `avx512bw`) and ARM64 NEON kernels via `std::arch` (compile + lane-simulator verified; native silicon benchmarks open)
- [x] Falcon3-7B-Instruct 1.58-bit GGUF support and validation (`tiiuae/Falcon3-7B-Instruct-1.58bit-GGUF`: 174–183 tok/s prefill, 74.3–81.4 tok/s decode on RTX 2080 SUPER)
- [x] Qwen3 & PrismML `PQ2_0`/`Q2_0` block-scaled ternary support (`prism-ml/Ternary-Bonsai-8B-gguf`: 170.9–171.0 tok/s prefill, 72.7–77.0 tok/s decode in 1,919 MB VRAM on RTX 2080 SUPER)
- [x] Zero-dependency OpenAI-compatible HTTP/1.1 & SSE server (`bitnet-serve`) + MultiSlice `--probe-json` & `/v1/capabilities` contract
- [ ] Engine trait matching SharedEngine interface

## Design Principles

- **Modular**: Each layer is a standalone struct. Swap RoPE for ALiBi, SwiGLU for GeGLU — one file change, other tests keep passing.
- **Plain f32 at boundaries**: No custom tensor framework lock-in. Layers talk via `&[f32]`.
- **Composition over inheritance**: TransformerBlock contains attention + FFN, doesn't subclass.
- **Generic reader**: GGUF parser works with `Cursor<Vec<u8>>` in tests, `BufReader<File>` in prod.
- **Guarded unsafe**: SIMD and byte reinterpretation are confined to small, documented helpers with runtime feature/alignment checks.
- **F32 activations**: f16 weight storage is allowed; f16 intermediate activations are not.
