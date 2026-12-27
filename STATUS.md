# ternary-rs — implementation status

Last verified: 2026-12-26, on Intel i7-9700K (8 cores) + NVIDIA RTX 2080 SUPER (Vulkan).

## Built

- GGUF v3 loading (TQ1_0, TQ2_0, I2S, F32, F16, BF16), tokenizer, sampler, and
  `load_model()` wiring into the full transformer.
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
  One compute pass and submission per batch chunk (single token for decode),
  with only final logits read back.
- GPU adapter probing restricted to primary backends (no Windows OpenGL
  probing). `TERNARY_BACKEND=avx2|wgpu|scalar` explicitly selects a backend.

## Verification

- `cargo test --release -- --test-threads=1`: **287 passed**.
- `cargo test --no-default-features --release --lib`: **275 passed**.
- `cargo clippy --lib --bins -- -D warnings`: clean, with and without GPU.
- Direct GPU-resident vs AVX2 cached prefill/decode regressions cover both `f32`
  and source-`f16` embeddings, grouped query attention, distinct projection
  scales, sub-norms, RoPE, ReLU², residuals, all-token prefill logits, and
  tied/untied float output heads. Fused packing and sibling-scale preservation
  also have a deterministic regression.
- Synthetic 2B end-to-end comparison reports CPU/GPU logit max absolute
  difference; it is not a real-model quality or correctness evaluation.

## Measured performance

Synthetic BitNet-b1.58-2B-4T shape: 30 layers, 2560 embedding, 6912
intermediate, 20 query / 5 KV heads, 128256 tied vocabulary. Release build,
32-token prefill/decode on the final fused code:

| Backend | Prefill | Decode |
|---|---:|---:|
| Multi-core AVX2 | 284.4 ms / 112.5 tok/s | 42.1 ms/token / 23.73 tok/s |
| Fused resident wgpu/Vulkan | 554.5 ms / 57.7 tok/s | 7.3 ms/token / **137.65 tok/s** |

A 128-token prefill / 32-token decode run measured AVX2 at 146.1 prefill /
22.90 decode tok/s and GPU at **163.9 prefill / 129.60 decode tok/s**. Before
projection fusion, resident GPU was 8.9 prefill / 15.03 decode tok/s on the
32/16 baseline. Short prefill remains variable; compare full runs rather than
taking a single number as a device ceiling.

CPU/GPU logit max absolute difference was 0.008183 on the 32/32 comparison and
0.019163 on the 128/32 comparison.
Use trends, not cross-run microsecond differences, to judge kernel changes.
These numbers do not establish real-model throughput or output quality.

The old isolated per-projection GPU path is not representative of resident
full-model inference: it synchronizes/readbacks per call and is intentionally
not used as a proxy for model-level backend selection.

## Next, in measured-impact order

1. GPU sibling-projection fusion is implemented and measured; continue tuning
   short-prefill occupancy and the remaining O/down/output dispatches.
2. Integrate `device-probe` for measured GPU capabilities/device selection and
   `vram-heap` for budgeted static weights, KV storage, and reusable workspaces.
   Their wgpu version must match ours; adoption alone is not a speedup claim.
3. Benchmark real GGUF weights and verify generated answers against a trusted
   reference before calling the engine model-compatible or production-ready.
4. Add ARM NEON and AVX-512 kernels, retaining scalar and AVX2 fallbacks.

## Guardrails

- Ternary weights only for the core linear layers; unrelated dense quantized
  model formats belong in sibling projects.
- Keep f32 activations and plain `&[f32]` layer boundaries.
- GPU kernels must remain numerically checked against scalar/AVX2 equivalents.
- `unsafe` SIMD and byte-reinterpretation code requires explicit safety comments
  and runtime feature/alignment guards. No undefined behavior in release-only paths.
- Do not assume a discrete GPU wins merely because it is discrete. Benchmark the
  complete model path, including its vocabulary projection and synchronization.
