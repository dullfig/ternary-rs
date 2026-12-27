# ternary-rs — implementation status

Last verified: 2026-12-26, on Intel i7-9700K (8 cores) + NVIDIA RTX 2080 SUPER (Vulkan).

## Built

- GGUF v3 loading (TQ1_0, TQ2_0, I2S 32-byte scale tail, F32, F16, BF16),
  tokenizer (including verbatim `<|eot_id|>` / `<|begin_of_text|>` control-token
  matching, multi-EOS stop IDs, and `tokenizer.chat_template` detection for
  BitNet `User: ...<|eot_id|>Assistant: `, LLaMA-3, Falcon-3, and ChatML),
  sampler, and `load_model()` wiring into the full transformer.
- F32 activations at layer boundaries; i8 is used only for quantized ternary
  projection inputs. F16 is a **weight-storage** format, never an intermediate
  activation format. `EmbeddingTable` and `GgufFile::load_embedding_table()`
  preserve source `F16` GGUF embeddings and float output heads as 16-bit weights
  in host memory (avoiding 1.25 GiB `f32` expansion and 626 MiB duplicate
  `output_f16` / GPU upload buffers on 128K × 2560 tables) while converting
  selected rows to `f32` on lookup.
- KV-cached autoregressive generation, including GPU-side sequence tracking.
- BitNet b1.58 architecture: tied embeddings, halved RoPE, ReLU² gated FFN,
  and sub-normalization before O/down projections.
- Interleaved-128 ternary weight storage, shared with the GGUF I2S layout.
- Multi-core AVX2 `vpmaddubsw` matvec with four-row tiling and bounded i16
  accumulation; fused QKV and Gate+Up, zero-allocation decode workspaces,
  batched prefill, and F16C/FMA vocabulary projection.
- VRAM-resident WGSL transformer: packed weights, RMSNorm/quantization, RoPE,
  causal GQA, KV cache, gated FFN, and vocabulary projection. Fused QKV and
  Gate|Up matrices preserve per-sibling scales while sharing activation reads.
  Dedicated single-token decode matvec (`@workgroup_size(256)`, low register
  pressure) paired with 8-token batch-tiled prefill matmul (`@workgroup_size(128)`,
  4 rows/WG, single weight-unpack reused across 8 tokens, `MAX_GPU_BATCH = 64`)
  and coalesced shared-SRAM GQA attention (`<= 256` context). Staged weight
  uploads flush and synchronize during `GpuModelRunner::try_new` so model load
  reclaims staging RAM immediately instead of deferring PCIe transfers onto the
  first prompt. One compute pass and submission per batch chunk (single token
  for decode), with only final logits read back.
- GPU adapter probing restricted to primary backends (no Windows OpenGL
  probing). `TERNARY_BACKEND=avx2|wgpu|scalar` explicitly selects a backend.

## Verification

- `cargo test --release -- --test-threads=1`: **289 passed**.
- `cargo test --no-default-features --release --lib`: **277 passed**.
- `cargo clippy --lib --bins -- -D warnings`: clean, with and without GPU.
- End-to-end `load_model()` integration test builds a BitNet-b1.58 GGUF v3 file
  (`I2_S` 32-byte scale tail, `F16` `token_embd.weight`, sub-norms, `<|eot_id|>`
  chat template) and verifies GPU-vs-AVX2 cached prefill/decode equivalence.
- Direct GPU-resident vs AVX2 cached prefill/decode regressions cover both `f32`
  and source-`f16` embeddings, grouped query attention, distinct projection
  scales, sub-norms, RoPE, ReLU², residuals, all-token prefill logits, and
  tied/untied float output heads. Fused packing and sibling-scale preservation
  also have a deterministic regression.
- Synthetic 2B end-to-end comparison reports CPU/GPU logit max absolute
  difference; it is not a real-model quality or correctness evaluation.

## Measured performance

Synthetic BitNet-b1.58-2B-4T shape: 30 layers, 2560 embedding, 6912
intermediate, 20 query / 5 KV heads, 128256 source-`f16` tied vocabulary
(626.2 MiB). Release build on i7-9700K + RTX 2080 SUPER:

| Workload | Multi-core AVX2 | Resident wgpu/Vulkan | Max abs logit diff |
|---|---:|---:|---:|
| 8-tok prefill / 16-tok decode | 90.3 ms (88.6 tok/s) / 39.3 ms (25.47 tok/s) | **22.8 ms (350.9 tok/s)** / **7.1 ms (141.39 tok/s)** | 0.034948 |
| 32-tok prefill / 32-tok decode | 240.9 ms (132.9 tok/s) / 40.4 ms (24.75 tok/s) | **72.7 ms (440.1 tok/s)** / **6.8 ms (147.80 tok/s)** | 0.010931 |
| 128-tok prefill / 32-tok decode | 818.3 ms (156.4 tok/s) / 43.5 ms (23.01 tok/s) | **267.7 ms (478.1 tok/s)** / **7.1 ms (139.90 tok/s)** | 0.012006 |
| Sustained 3-trial (32 prefill / 64 decode, median) | 256.0 ms (125.0 tok/s) / 45.2 ms (22.10 tok/s) | **62.6 ms (511.3 tok/s)** / **6.9 ms (144.65 tok/s)** | 0.018651 |

Attribution of the GPU prefill gains over the post-fusion baseline (554.5 ms /
57.7 tok/s at 32 tokens; 651.0 ms / 196.6 tok/s at 128 tokens):
1. Flushing and synchronizing ~1.18 GB of staged `wgpu` weight uploads inside
   `GpuModelRunner::try_new` (rather than deferring PCIe staging onto the first
   prompt submission) moved ~480–500 ms of one-time model-load transfer out of
   first-prefill latency (bringing 32-tok prefill to 76.0 ms / 420.9 tok/s and
   128-tok prefill to 372.5 ms / 343.7 tok/s).
2. 8-token batch-tiled `ternary_matmul` (single weight-unpack reused 8×, 4-row
   workgroups, `MAX_GPU_BATCH = 64`) plus coalesced shared-SRAM `gqa_attention`
   cut 128-tok prefill further from 372.5 ms to **267.7 ms (478.1 tok/s)** while
   the dedicated `ternary_matvec_decode` pipeline kept decode at **140–148 tok/s**.

Use trends, not cross-run microsecond differences, to judge kernel changes.
These numbers do not establish real-model throughput or output quality.

The old isolated per-projection GPU path is not representative of resident
full-model inference: it synchronizes/readbacks per call and is intentionally
not used as a proxy for model-level backend selection.

## Next, in measured-impact order

1. Benchmark real GGUF weights and verify generated answers against a trusted
   reference before calling the engine model-compatible or production-ready.
2. Integrate `device-probe` for measured GPU capabilities/device selection and
   `vram-heap` for budgeted static weights, KV storage, and reusable workspaces.
   Their wgpu version must match ours; adoption alone is not a speedup claim.
3. Add ARM NEON and AVX-512 kernels, retaining scalar and AVX2 fallbacks.

## Guardrails

- Ternary weights only for the core linear layers; unrelated dense quantized
  model formats belong in sibling projects.
- Keep f32 activations and plain `&[f32]` layer boundaries.
- GPU kernels must remain numerically checked against scalar/AVX2 equivalents.
- `unsafe` SIMD and byte-reinterpretation code requires explicit safety comments
  and runtime feature/alignment guards. No undefined behavior in release-only paths.
- Do not assume a discrete GPU wins merely because it is discrete. Benchmark the
  complete model path, including its vocabulary projection and synchronization.
