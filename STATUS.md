# ternary-rs — implementation status

Last verified: 2026-12-29, on Intel i7-9700K (8 cores) + NVIDIA RTX 2080 SUPER (Vulkan) with real `microsoft/BitNet-b1.58-2B-4T-gguf` (`1.19 GB`), real `tiiuae/Falcon3-7B-Instruct-1.58bit-GGUF` (`3.28 GB`), and real `prism-ml/Ternary-Bonsai-8B-gguf` (`Ternary-Bonsai-8B-PQ2_0.gguf`, `2.18 GB`).

## Built

- GGUF v3 loading (`TQ1_0`, `TQ2_0`, `I2_S` 32-byte scale tail, PrismML `PQ2_0`
  34-byte `g128` and `Q2_0` 18-byte `g64` / legacy `g128` block-scaled ternary,
  `F32`, `F16`, `BF16`; exact per-block `f16` scale preservation across `PQ2_0`,
  `Q2_0`, `TQ1_0`, and `TQ2_0`; compressed 2-bit ternary `EmbeddingTable` row
  lookup and tied/untied `<= 128 MiB`-chunked GPU ternary `lm_head`;
  `vocab_size` fallback from `tokenizer.ggml.tokens` / `token_embd.weight` and
  explicit `head_dim` up to `256` for LLaMA/Falcon-3/Qwen3 GGUFs, YaRN RoPE
  frequency interpolation + `mscale` (`{arch}.rope.scaling.type == "yarn"`), and
  optional Qwen3 per-head `attn_q_norm` / `attn_k_norm` before NeoX `Halved`
  RoPE on both CPU and WGSL),
  tokenizer (including verbatim `<|eot_id|>` / `<|begin_of_text|>` /
  `<|endoftext|>` / `<|user|>` / `<|assistant|>` / `<|im_start|>` / `<|im_end|>`
  control-token matching,
  multi-EOS stop IDs, `should_add_bos()` suppression when `bos == eos` and safe
  `bos_token_id` fallback to `eos_token_id` when omitted so Qwen2/Qwen3 token ID
  `1` `"` is preserved,
  3-stage `falcon3` and `qwen2`/`qwen3` individual-digit (`\p{N}`)
  pre-tokenization, raw UTF-8 decoding of
  `TokenType::UserDefined` added tokens such as Falcon-3's literal `"\n"` ID 12
  and Qwen3's `<think>` / `<tool_call>` / `<tool_response>`,
  and `tokenizer.chat_template` detection
  for BitNet `User: ...<|eot_id|>Assistant: `, LLaMA-3, Falcon-3, and Qwen3
  ChatML including `<think>\n\n</think>\n\n` non-thinking default /
  `enable_thinking` toggle),
  sampler, and `load_model()` wiring into the full transformer.
- F32 activations at layer boundaries; i8 is used only for quantized ternary
  projection inputs. F16 is a **weight-storage** format, never an intermediate
  activation format. `EmbeddingTable` and `GgufFile::load_embedding_table()`
  preserve source `F16` GGUF embeddings and float output heads as 16-bit weights
  in host memory (avoiding 1.25 GiB `f32` expansion and 626 MiB duplicate
  `output_f16` / GPU upload buffers on 128K × 2560 tables) while converting
  selected rows to `f32` on lookup.
- KV-cached autoregressive generation, including GPU-side sequence tracking and
  `O(1)` `ModelKvCache::truncate` prefix reuse across multi-turn sessions.
- Zero-dependency OpenAI-compatible HTTP/1.1 & SSE server (`src/server.rs`,
  `src/probe.rs`, and `bitnet-serve` binary over `std::net`):
  `GET /v1/capabilities`, `GET /v1/models` (with `context_length`,
  `trained_context_length`, `weights_file`, and pure-Rust FIPS 180-4
  `weights_sha256`), `POST /v1/chat/completions` (non-streaming JSON and
  streaming `text/event-stream` SSE with trailing `finish_reason`, `usage`, and
  `data: [DONE]`, OpenAI `response_format` `json_object` and `json_schema`
  constrained decoding and schema-constrained OpenAI `tools` / `tool_choice`
  function calling via shared `cortex-grammar` with Falcon-3 native
  `<tools>[...]</tools>` + `<tool_call>[...]</tool_call>` and Qwen3 ChatML
  `# Tools` + `<tools>\n...\n</tools>` + `<|im_start|>user\n<tool_response>`
  prompt/history formatting, `enable_thinking` control, immediate pre-prefill
  SSE header flush, periodic 10s SSE `: keepalive\n\n` prefill heartbeats, and
  fast `< 30 ms` `400 context_length_exceeded` guard when fewer than
  `min(max_tokens, 16)` completion tokens remain, multi-turn `messages`,
  `assistant.tool_calls`, `role: "tool"`, and content-part arrays, incremental
  UTF-8 token byte streaming, stop-sequence holdback, and automatic multi-turn
  KV-cache prefix reuse), `POST /v1/completions`, `POST /v1/tokenize` (`{"text",
  "add_bos"}` → `{"tokens", "count"}` with `400 input_too_long` enforcement),
  `GET /health` (`status: "ready"`, `uptime_secs`), MultiSlice managed CLI flags
  (`--model`, `--bind`, `--port`, `--max-seq-len`, `--api-key`,
  `--api-key-file`), and `<100ms` header-only `--probe-json` (`schema_version: 1`)
  hardware/GGUF fit scanning with mutual exclusion against dense float and
  K-quant GGUFs.
- BitNet b1.58 architecture: tied embeddings, halved RoPE, ReLU² gated FFN,
  and sub-normalization before O/down projections.
- Interleaved-128 ternary weight storage, shared with the GGUF I2S layout.
- Multi-core AVX2 `vpmaddubsw` matvec with four-row tiling and bounded i16
  accumulation; fused QKV and Gate+Up, zero-allocation decode workspaces,
  batched prefill, and F16C/FMA vocabulary projection.
- Multi-core AVX-512 (`avx512f` + `avx512bw`) 256-weight ZMM block-pair matvec
  (15-pair `i16` flush + odd-block YMM tail) and baseline ARMv8-A 128-bit NEON
  (`aarch64`) 4-row-tiled matvec (7-block `i16` flush), including fused sibling
  projections and batched prefill, retaining automatic runtime fallback to AVX2
  or scalar. (Compile-checked and lane/overflow-simulator-verified on this
  AVX2-only i7-9700K host; native hardware timing awaits AVX-512 and ARM64
  silicon.)
- VRAM-resident WGSL transformer: packed weights, RMSNorm/quantization, RoPE,
  causal GQA, KV cache, gated FFN, and vocabulary projection. Fused QKV and
  Gate|Up matrices preserve per-sibling scales while sharing activation reads.
  Dedicated single-token decode matvec (`@workgroup_size(256)`, low register
  pressure) paired with 8-token batch-tiled prefill matmul (`@workgroup_size(128)`,
  4 rows/WG, single weight-unpack reused across 8 tokens, `MAX_GPU_BATCH = 64`),
  packed IEEE `f16` (`pack2x16float` / `unpack2x16float`) VRAM KV cache with
  zero-overlap dynamic resize and unallocated host `ModelKvCache` metadata,
  1-pass coalesced Online-Softmax GQA attention in shared SRAM (zero global
  `scores_buf`, supporting `32K+` context without WDDM PCIe VRAM paging), and
  periodic 256-token WDDM prefill synchronization. Staged weight
  uploads flush and synchronize during `GpuModelRunner::try_new` so model load
  reclaims staging RAM immediately instead of deferring PCIe transfers onto the
  first prompt. One compute pass and submission per batch chunk (single token
  for decode), with only final logits read back.
- GPU adapter probing restricted to primary backends (no Windows OpenGL
  probing). `TERNARY_BACKEND=avx512|avx2|neon|wgpu|scalar` explicitly selects a
  backend.

## Verification

- `cargo test --release --lib -- --test-threads=1`: **315 passed** (+ 3 real-GGUF multi-turn & 4K/8K/12K long-context tool repro tests verified via `--ignored`).
- `cargo test --no-default-features --release --lib`: **301 passed**.
- `cargo clippy --lib --bins -- -D warnings`: clean, with and without GPU.
- `RUSTDOCFLAGS="-D warnings -D missing_docs" cargo doc --no-deps --lib`: clean.
- End-to-end `load_model()` integration tests build both a BitNet-b1.58 GGUF v3
  file (`I2_S` 32-byte scale tail, tied `F16` `token_embd.weight`, sub-norms,
  `<|eot_id|>` chat template) and a Falcon3-7B-style LLaMA GGUF v3 file
  (omitted `llama.vocab_size`, `head_dim = 256`, `SiLU` without sub-norms,
  untied `F16` `token_embd.weight` + `output.weight` chunked at `<= 128 MiB`,
  `falcon3` pre-tokenizer, `bos == eos == 11` `<|endoftext|>`) and verify
  GPU-vs-AVX2 cached prefill/decode equivalence.
- Direct GPU-resident vs AVX2 cached prefill/decode regressions cover both `f32`
  and source-`f16` embeddings, grouped query attention, distinct projection
  scales, sub-norms, RoPE, ReLU², residuals, all-token prefill logits, and
  tied/untied float output heads. Fused packing and sibling-scale preservation
  also have a deterministic regression.
- Real `microsoft/BitNet-b1.58-2B-4T-gguf` (`ggml-model-i2_s.gguf`,
  `1,187,801,280` bytes, SHA256 `4221b252fdd5...2162`) verified end-to-end across
  both resident Vulkan and multi-core AVX2: bit-exact `I2_S` matvec against
  scalar, 100% top-1 and 5/5 top-5 prompt agreement, and coherent factual greedy
  completions (including `"User: What is the capital of France?<|eot_id|>Assistant: "`
  → `"The capital of France is Paris."` + `<|eot_id|>` stop, 7/7 exact token match).
- Real `tiiuae/Falcon3-7B-Instruct-1.58bit-GGUF` (`falcon3-7b-instruct-i2_s.gguf`,
  `3,278,680,768` bytes, SHA256 `612ab67d4c5f...35c6`) verified end-to-end across
  resident Vulkan (`2,355 MB` resident GPU weights, chunked `768 MiB` `f16`
  `output.weight`, `head_dim = 256`, `fit: "green"`, `16,384` recommended context)
  and multi-core AVX2: 100% top-1 and 5/5 top-5 prompt agreement across all 4
  validation prompts, clean multi-line and LaTeX completions (`"\boxed{4}"`), and
  7/7 exact greedy token match on `"<|user|>\nWhat is the capital of France?\n<|assistant|>\n"`
  → `"The capital of France is Paris."` + `<|endoftext|>` stop (`11`).
- Real `prism-ml/Ternary-Bonsai-8B-gguf` (`Ternary-Bonsai-8B-PQ2_0.gguf`,
  `2,182,184,672` bytes, Qwen3-8B 8.19B ternary, 36 layers, `PQ2_0` `g128`
  34-byte block-scaled weights, ternary `token_embd.weight` & chunked ternary
  `output.weight`, per-head `attn_q_norm`/`attn_k_norm`, `1,919 MB` resident GPU
  weights, `fit: "green"`, `16,384` recommended context) verified end-to-end
  across resident Vulkan and multi-core AVX2: `16/16` exact greedy token match
  on all 3 base prompts, `7/7` exact greedy token match on ChatML
  `"<|im_start|>user\nWhat is the capital of France?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"`
  → `"The capital of France is Paris."` + `<|im_end|>` (`151645`), and live
  3-turn SSE `WebFetch` → `send_capsule` tool-calling plus strict `json_schema`
  generation (`{"capital": "Paris", "continent": "Europe"}`).

## Measured performance

### Real `microsoft/BitNet-b1.58-2B-4T-gguf` (`ggml-model-i2_s.gguf`, 954 MB resident weights)

30 layers, 2560 embedding, 6912 intermediate, 20 query / 5 KV heads, 128256
source-`f16` tied vocabulary. Release build, 3-trial sustained medians on
i7-9700K + RTX 2080 SUPER:

| Real-GGUF workload (3 trials, median) | Multi-core AVX2 | Resident wgpu/Vulkan |
|---|---:|---:|
| **32-tok prefill / 64-tok decode** | 218.6 ms (`146.4` tok/s) / 43.4 ms (`23.04` tok/s) | **60.3 ms (`530.8` tok/s)** / **6.7 ms (`149.24` tok/s, best `153.73`)** |
| **128-tok prefill / 64-tok decode** | 784.4 ms (`163.2` tok/s) / 44.5 ms (`22.47` tok/s) | **232.8 ms (`549.9` tok/s)** / **7.3 ms (`136.82` tok/s, best `138.26`)** |

Real-prompt greedy verification (16-token cap, AVX2 vs. Vulkan):
- `"The capital of France is"` → top-1 `" Paris"` (`score = 18.5920`, +5.01 logit margin), `5/5` top-5 overlap, coherent factual continuations on both backends.
- `"In computer science, a binary search algorithm"` → `top1_match = true`, `5/5` top-5 overlap (`"...is used to find an element / the position of a target value within a sorted array..."`).
- `"The sum of 2 and 2 is"` → `top1_match = true`, `5/5` top-5 overlap (`"... 4."`).
- `"User: What is the capital of France?<|eot_id|>Assistant: "` → `top1_match = true`, `5/5` top-5 overlap, `7/7` identical greedy tokens (`"The capital of France is Paris."` followed immediately by `<|eot_id|>` `128009`).

### Real `tiiuae/Falcon3-7B-Instruct-1.58bit-GGUF` (`falcon3-7b-instruct-i2_s.gguf`, 2,355 MB resident GPU weights)

28 layers, 3072 embedding, 23040 intermediate (`SiLU`, no sub-norms), 12 query /
4 KV heads (`head_dim = 256`), 131080 untied `f16` `output.weight` (chunked
across `<= 128 MiB` GPU bindings; `token_embd.weight` stays in host RAM as `f16`),
32768 trained context (`21,353` max 1-slot VRAM context on 8 GB RTX 2080 SUPER).
Release build, 3-trial sustained medians on i7-9700K + RTX 2080 SUPER:

| Real-GGUF workload (3 trials, median) | Multi-core AVX2 | Resident wgpu/Vulkan |
|---|---:|---:|
| **32-tok prefill / 64-tok decode** | 601.1 ms (`53.2` tok/s) / 88.2 ms (`11.34` tok/s) | **183.7 ms (`174.2` tok/s, best `178.3`)** / **12.8 ms (`78.24` tok/s, isolated best `81.39`)** |
| **128-tok prefill / 64-tok decode** | 2831.3 ms (`45.2` tok/s) / 89.0 ms (`11.23` tok/s) | **701.2 ms (`182.5` tok/s, best `183.1`)** / **13.5 ms (`74.30` tok/s, best `74.45`)** |

Real-prompt greedy verification (16-token cap, AVX2 vs. Vulkan):
- `"The capital of France is"` → top-1 `" Paris"` (`score = 14.0720`), `5/5` top-5 overlap, `16/16` exact greedy token match (`"The capital of France is Paris.\n\n\nProblem:Passage: The 1998"`).
- `"In computer science, a binary search algorithm"` → `top1_match = true`, `5/5` top-5 overlap (`"...is a method for finding a specific value / a value of interest within a sorted list of items."`).
- `"The sum of 2 and 2 is"` → `top1_match = true`, `5/5` top-5 overlap (`"The sum of 2 and 2 is 4.\n\nThus, the [final] answer is \boxed{4}."`).
- `"<|user|>\nWhat is the capital of France?\n<|assistant|>\n"` → `top1_match = true`, `5/5` top-5 overlap, `7/7` identical greedy tokens (`"The capital of France is Paris."` followed immediately by `<|endoftext|>` `11`).

### Real `prism-ml/Ternary-Bonsai-8B-gguf` (`Ternary-Bonsai-8B-PQ2_0.gguf`, 1,919 MB resident GPU weights)

36 layers, 4096 embedding, 12288 intermediate (`SiLU`), 32 query / 8 KV heads
(`head_dim = 128`, per-head `attn_q_norm` & `attn_k_norm`, NeoX `Halved` RoPE
`theta = 1,000,000`), 151669 `PQ2_0` `g128` 2-bit ternary `token_embd.weight`
and untied `PQ2_0` `output.weight` (chunked across `<= 128 MiB` GPU bindings),
65536 trained context (`17,866` max 1-slot VRAM context on 8 GB RTX 2080 SUPER).
Release build, 3-trial sustained medians on i7-9700K + RTX 2080 SUPER:

| Real-GGUF workload (3 trials, median) | Multi-core AVX2 | Resident wgpu/Vulkan |
|---|---:|---:|
| **32-tok prefill / 64-tok decode** | 1117.8 ms (`28.6` tok/s) / 91.9 ms (`10.88` tok/s) | **187.1 ms (`171.0` tok/s, best `171.4`)** / **13.1 ms (`76.17` tok/s, best `76.96`)** |
| **128-tok prefill / 64-tok decode** | 4661.2 ms (`27.5` tok/s) / 94.1 ms (`10.63` tok/s) | **749.1 ms (`170.9` tok/s, best `171.1`)** / **13.8 ms (`72.70` tok/s, best `73.63`)** |

Real-prompt greedy & tool verification (AVX2 vs. Vulkan):
- `"The capital of France is"` → top-1 `" Paris"` (`score = 15.0982`, +3.91 logit margin), `16/16` exact greedy token match.
- `"In computer science, a binary search algorithm"` → `top1_match = true`, `5/5` top-5 overlap, `16/16` exact greedy token match (`"...is a method for finding an item in a sorted list of items. It is"`).
- `"The sum of 2 and 2 is"` → `top1_match = true`, `5/5` top-5 overlap, `16/16` exact greedy token match (`"The sum of 2 and 2 is 4. The sum of 3 and 3 is 6. The"`).
- `"<|im_start|>user\nWhat is the capital of France?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"` → `top1_match = true`, `5/5` top-5 overlap, `7/7` identical greedy tokens (`"The capital of France is Paris."` followed immediately by `<|im_end|>` `151645`).
- Live 3-turn SSE `OpenAiServer` agent loop: Turn 1 clean prose greeting (no `<think>` stall), Turn 2 `WebFetch` tool call (`34` tok), Turn 3 `send_capsule` summary to `boss` (`55` tok), plus strict `response_format: json_schema` (`{"capital": "Paris", "continent": "Europe"}`).
- Long-context RSS XML Turn 3 & overflow validation (`max_seq_len = 16384`, `36,726` max 1-slot `f16`-KV VRAM capacity on 8 GB RTX 2080 SUPER; `64 KiB` / `18,433`-token XML BPE tokenization in `15.8 ms`):
  - `3,293` prompt tokens (`~11 KiB` RSS XML): `27.4s` total wall time, `1` `: keepalive` heartbeat, exact 3-headline extraction.
  - `6,965` prompt tokens (`~25 KiB` RSS XML): `47.6s` total wall time, `3` `: keepalive` heartbeats, schema-constrained `send_capsule` to `boss` with all 3 headlines (`151` completion tokens).
  - `10,637` prompt tokens (`~39 KiB` RSS XML): `63.9s` total wall time, `4` `: keepalive` heartbeats, schema-constrained `send_capsule` to `boss` with all 3 headlines (`148` completion tokens).
  - `> 16,384` tokens (and near-limit prompts leaving `< min(max_tokens, 16)` tokens): rejected in `29.6 ms` with HTTP `400 context_length_exceeded`.

### Synthetic 2B attribution history

On the synthetic 2B benchmark (same 30-layer shape):
- 8-tok prefill / 16-tok decode: AVX2 `88.6` / `25.47` tok/s; GPU **`350.9` / `141.39` tok/s**.
- 32-tok prefill / 32-tok decode: AVX2 `132.9` / `24.75` tok/s; GPU **`440.1` / `147.80` tok/s**.
- 128-tok prefill / 32-tok decode: AVX2 `156.4` / `23.01` tok/s; GPU **`478.1` / `139.90` tok/s**.

Use trends, not cross-run microsecond differences, to judge kernel changes.

The old isolated per-projection GPU path is not representative of resident
full-model inference: it synchronizes/readbacks per call and is intentionally
not used as a proxy for model-level backend selection.

## Next, in measured-impact order

1. Integrate `device-probe` for measured GPU capabilities/device selection and
   `vram-heap` for budgeted static weights, KV storage, and reusable workspaces.
   Their wgpu version must match ours; adoption alone is not a speedup claim.
2. Benchmark `Avx512Backend` and `NeonBackend` directly on AVX-512 (`avx512f` +
   `avx512bw`) and ARM64 (`aarch64`) hardware when available.

## Guardrails

- Ternary weights only for the core linear layers; unrelated dense quantized
  model formats belong in sibling projects.
- Keep f32 activations and plain `&[f32]` layer boundaries.
- GPU kernels must remain numerically checked against scalar/AVX2 equivalents.
- `unsafe` SIMD and byte-reinterpretation code requires explicit safety comments
  and runtime feature/alignment guards. No undefined behavior in release-only paths.
- Do not assume a discrete GPU wins merely because it is discrete. Benchmark the
  complete model path, including its vocabulary projection and synchronization.
