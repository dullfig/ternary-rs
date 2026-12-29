# ternary-rs

Pure-Rust 1.58-bit inference engine for ternary LLMs. Zero multiplication — the matmul hot path reduces to conditional addition: add, subtract, or skip.

Built from scratch. No PyTorch, no ONNX, no C++ bindings. Just `std` + `thiserror` + `rayon`.

## What is ternary inference?

Ternary models like [BitNet b1.58](https://arxiv.org/abs/2402.17764) quantize weights to {-1, 0, +1}. This eliminates all floating-point multiplication in matrix-vector products — the dominant cost in transformer inference. Instead of `weight * activation`, you get:

- **+1**: add the activation
- **-1**: subtract the activation
- **0**: skip entirely

The result: 16x weight compression (2 bits vs 32), dramatically reduced memory bandwidth, and arithmetic that maps naturally to integer ALUs.

## Features

- **GGUF model loading** — loads BitNet, Falcon-3, and PrismML Bonsai 1.58-bit models in GGUF format (`I2_S`, `PQ2_0`, `Q2_0`, `TQ1_0`, `TQ2_0`, `F16`, `BF16`, `F32`) with exact per-block `f16` scales
- **Two matmul kernels**: I2S (conditional add/sub/skip) and LUT (TL1 lookup table)
- **Full transformer stack** — embedding (source-`f16` or compressed 2-bit ternary), RoPE, GQA attention (`head_dim` up to 256 + Qwen3 per-head QK-Norm), SwiGLU / ReLU² FFN, RMSNorm
- **Tokenizer** — SentencePiece, LLaMA-3, Falcon-3, and Qwen2/Qwen3 GPT-2 BPE tokenizers + chat templates from GGUF metadata
- **Sampler** — temperature, top-k, top-p, repetition penalty
- **Multi-core SIMD CPU kernels** — AVX-512 (`avx512f` + `avx512bw`), AVX2, and ARM64 NEON kernels over interleaved 128-weight blocks with fused projections and batched prefill
- **VRAM-resident GPU inference** — WGSL transformer layers and KV cache, one submission per decode step
- **OpenAI-compatible HTTP/SSE server (`bitnet-serve`)** — `std::net` HTTP/1.1 + SSE, `/v1/capabilities`, `/v1/models`, `/v1/chat/completions` (JSON + SSE `stream: true` + constrained `response_format` `json_object`/`json_schema` + schema-constrained OpenAI `tools`/`tool_choice` via `cortex-grammar`), `/v1/completions`, `/v1/tokenize`, `/health`, `<100ms` `--probe-json` hardware/GGUF fit scanner, and `O(1)` multi-turn KV-cache prefix reuse
- **KV cache and cached generation** — zero-allocation CPU decode workspace and source-`f16` embedding residency
- **315 tests**, including direct GPU/CPU cached-forward, BitNet, Falcon-3, Qwen3 QK-Norm + YaRN Online-Softmax & `PQ2_0`/`Q2_0` `load_model` GGUF equivalence, OpenAI HTTP/SSE + `response_format` + `tools` + MultiSlice `--probe-json` endpoints, and AVX-512/NEON lane simulators

## Quick start

### Get a model

Download the BitNet b1.58-2B model in GGUF format:

```bash
# From HuggingFace (requires git-lfs)
git clone https://huggingface.co/microsoft/BitNet-b1.58-2B-4T-gguf
# The model file is BitNet-b1.58-2B-4T/ggml-model-i2_s.gguf (~500MB)
```

Or download directly from: https://huggingface.co/microsoft/BitNet-b1.58-2B-4T-gguf

### Chat with the model (CLI or OpenAI-compatible HTTP server)

```bash
cargo run --release --bin bitnet-chat -- path/to/ggml-model-i2_s.gguf
cargo run --release --bin bitnet-serve -- --model path/to/ggml-model-i2_s.gguf --bind 127.0.0.1 --port 8080 --max-seq-len 4096
cargo run --release --bin bitnet-serve -- --probe-json --model path/to/ggml-model-i2_s.gguf
```

### Inspect a GGUF file

```bash
cargo run --release --bin gguf-info -- path/to/model.gguf
```

### Run benchmarks

```bash
cargo run --release --bin bitnet-bench -- --prefill 32 --decode 64 --trials 3
cargo run --release --bin bitnet-bench -- path/to/model.gguf
cargo run --release --bin bitnet-bench -- --cpu-only --prefill 32 --decode 16
```

Set `TERNARY_BACKEND=avx512`, `avx2`, `neon`, `wgpu`, or `scalar` to explicitly select a
backend. Verified on i7-9700K + RTX 2080 SUPER across three real GGUFs:
- **`microsoft/BitNet-b1.58-2B-4T-gguf`** (`1.19 GB`): resident Vulkan sustains **531–550 tok/s prefill** and **137–149 tok/s decode** (best `153.7` tok/s) vs. **146–163 tok/s prefill** and **22.5–23.0 tok/s decode** on AVX2.
- **`tiiuae/Falcon3-7B-Instruct-1.58bit-GGUF`** (`3.28 GB`, `32K` trained context): resident Vulkan sustains **174–183 tok/s prefill** and **74.3–78.2 tok/s decode** (best `81.4` tok/s) vs. **45.2–53.2 tok/s prefill** and **11.2–11.3 tok/s decode** on AVX2.
- **`prism-ml/Ternary-Bonsai-8B-gguf`** (`2.18 GB`, `Qwen3-8B` `PQ2_0` `g128`, `64K` trained context, `1,919 MB` VRAM): resident Vulkan sustains **170.9–171.0 tok/s prefill** and **72.7–76.2 tok/s decode** (best `77.0` tok/s) vs. **27.5–28.6 tok/s prefill** and **10.6–10.9 tok/s decode** on AVX2.

Both models achieve 100% top-1 and 5/5 top-5 prompt agreement across backends; see [STATUS.md](STATUS.md) for full breakdown.

## Architecture

```
Token IDs
    │
    ▼
┌──────────┐
│ Embedding │  (float lookup table)
└──────────┘
    │
    ▼
┌──────────────────────────┐
│ TransformerBlock × N      │
│  ┌─────────────────────┐ │
│  │ RMSNorm → Attention │ │  ← Ternary Q/K/V/O via BitLinear
│  │   (GQA + RoPE)      │ │     + causal mask + softmax
│  │ + residual           │ │
│  ├─────────────────────┤ │
│  │ RMSNorm → SwiGLU    │ │  ← Ternary gate/up/down via BitLinear
│  │ + residual           │ │
│  └─────────────────────┘ │
└──────────────────────────┘
    │
    ▼
┌──────────┐
│ RMSNorm   │
│ → Logits  │  (output projection)
└──────────┘
```

### Kernel strategies

- **I2S**: 2-bit packed weights, scalar add/sub/skip loop. Byte-level unpacking with sub-byte row offset support.
- **LUT (TL1)**: Pairs 2 weights → 4-bit index into 9-entry precomputed table. Zero arithmetic in the hot loop.

Both kernels produce identical results (tested exhaustively).

### GGUF support

| Type | Description |
|------|-------------|
| I2_S | 2-bit interleaved ternary (`BitNet.cpp`, 128-element blocks + `f32` tail scale) |
| PQ2_0 | 2-bit block-scaled ternary (`PrismML`, 128-element 34-byte blocks with `f16` scale) |
| Q2_0 | 2-bit block-scaled ternary (64-element 18-byte or legacy 128-element 34-byte blocks with `f16` scale) |
| TQ2_0 | 2-bit ternary, 256-element 66-byte blocks with `f16` scale |
| TQ1_0 | Base-3 packed ternary, 256-element 54-byte blocks with `f16` scale |
| F32 | 32-bit float |
| F16 | IEEE 754 half-precision |
| BF16 | Brain floating point |

## Using as a library

```toml
[dependencies]
ternary-rs = "1.1"
```

```rust
use ternary_rs::load_model;

// Load model and tokenizer onto the fastest detected GPU or SIMD CPU backend
let loaded = load_model("model.gguf")?;

// Tokenize and run KV-cached inference
let tokens = loaded
    .tokenizer
    .encode("The capital of France is", loaded.tokenizer.should_add_bos());
let mut cache = loaded.model.create_kv_cache(512);
let logits = loaded.model.forward_cached_last(&tokens, &mut cache);
```

## Binaries

| Binary | Description |
|--------|-------------|
| `bitnet-chat` | Interactive chat with a BitNet / Falcon-3 model |
| `bitnet-serve` | OpenAI-compatible HTTP/1.1 & SSE server (`/v1/models`, `/v1/chat/completions`) |
| `bitnet-bench` | Benchmark matmul kernels on real model weights |
| `bitnet-diag` | Diagnostic tool — weight distributions, attention probes |
| `gguf-info` | Inspect GGUF file metadata and tensor info |

## Roadmap

- [x] GGUF model loader (TQ1_0, TQ2_0, F16, BF16, F32)
- [x] Full transformer stack (RoPE, GQA, SwiGLU, RMSNorm)
- [x] BPE tokenizer from GGUF metadata
- [x] Sampler (temperature, top-k, top-p, repetition penalty)
- [x] Hardware detection + boot banner
- [x] KV cache for autoregressive generation
- [x] Multi-core AVX2 ternary kernel
- [x] VRAM-resident wgpu compute shaders for full-model GPU inference
- [x] GPU projection fusion and initial prefill optimization
- [x] Real-GGUF validation and sustained dual-backend benchmarking (`BitNet-b1.58-2B-4T`)
- [x] AVX-512 and ARM64 NEON kernels (lane-simulator verified; native silicon timing pending)
- [ ] Float matmul path (standard GGUF models alongside ternary)
- [ ] Heuristic stop conditions for base models
- [ ] Block Attention Residuals ([MoonshotAI/Attention-Residuals](https://github.com/MoonshotAI/Attention-Residuals)) — learned depth-attention at block boundaries, drop-in quality boost for small models

## License

MIT
