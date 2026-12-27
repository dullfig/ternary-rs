# ternary-rs — implementation status

Last verified: 2026-12-26, on Intel i7-9700K (8 cores) + NVIDIA RTX 2080 SUPER (Vulkan).

## Built

- GGUF v3 loading (TQ1_0, TQ2_0, I2S, F32, F16, BF16), tokenizer, sampler, and
  `load_model()` wiring into the full transformer.
- F32 activations at layer boundaries; i8 is used only for quantized ternary
  projection inputs. F16 is a **weight-storage** format, never an intermediate
  activation format.
- KV-cached autoregressive generation, including GPU-side sequence tracking.
- BitNet b1.58 architecture: tied embeddings, halved RoPE, ReLU² gated FFN,
  and sub-normalization before O/down projections.
- Interleaved-128 ternary weight storage, shared with the GGUF I2S layout.
- Multi-core AVX2 `vpmaddubsw` matvec with four-row tiling and bounded i16
  accumulation; fused QKV and Gate+Up, zero-allocation decode workspaces,
  batched prefill, and F16C/FMA vocabulary projection.
- VRAM-resident WGSL transformer: packed weights, RMSNorm/quantization, RoPE,
  causal GQA, KV cache, gated FFN, and vocabulary projection. One compute pass
  and submission per batch chunk (single token for decode), with only final
  logits read back.
- GPU adapter probing restricted to primary backends (no Windows OpenGL
  probing). `TERNARY_BACKEND=avx2|wgpu|scalar` explicitly selects a backend.

## Verification

- `cargo test --release -- --test-threads=1`: **280 passed**.
- `cargo test --no-default-features --release --lib`: **269 passed**.
- `cargo clippy --lib --bins -- -D warnings`: clean, with and without GPU.
- Direct GPU-resident vs AVX2 cached prefill/decode regression covers aligned
  dimensions, sub-norms, RoPE, ReLU², residuals, and a tied output head.
- Synthetic 2B end-to-end comparison reports CPU/GPU logit max absolute
  difference; it is not a real-model quality or correctness evaluation.

## Measured performance

Synthetic BitNet-b1.58-2B-4T shape: 30 layers, 2560 embedding, 6912
intermediate, 20 query / 5 KV heads, 128256 tied vocabulary. Release build,
32-token prefill and 16-token decode on the same run:

| Backend | Prefill | Decode |
|---|---:|---:|
| Multi-core AVX2 | 238.0 ms / **134.5 tok/s** | 51.4 ms/token / **19.45 tok/s** |
| Resident wgpu/Vulkan | 3604.7 ms / 8.9 tok/s | 66.5 ms/token / 15.03 tok/s |

CPU/GPU logit max absolute difference on this synthetic comparison: 0.042059.
Use trends, not cross-run microsecond differences, to judge kernel changes.
These numbers do not establish real-model throughput or output quality.

The old isolated per-projection GPU path is not representative of resident
full-model inference: it synchronizes/readbacks per call and is intentionally
not used as a proxy for model-level backend selection.

## Next, in measured-impact order

1. Fuse GPU sibling projections (QKV, Gate+Up), reduce dispatch overhead, and
   improve batched-prefill occupancy. GPU currently trails AVX2 in both modes.
2. Integrate `device-probe` for measured GPU capabilities/device selection and
   `vram-heap` for budgeted static weights, KV storage, and reusable workspaces.
   Their wgpu version must match ours; adoption alone is not a speedup claim.
3. Preserve f16 source embedding storage instead of eagerly expanding real
   GGUF weights to f32. Do not downcast f32 activations to f16.
4. Benchmark real GGUF weights and verify generated answers against a trusted
   reference before calling the engine model-compatible or production-ready.
5. Add ARM NEON and AVX-512 kernels, retaining scalar and AVX2 fallbacks.

## Guardrails

- Ternary weights only for the core linear layers; unrelated dense quantized
  model formats belong in sibling projects.
- Keep f32 activations and plain `&[f32]` layer boundaries.
- GPU kernels must remain numerically checked against scalar/AVX2 equivalents.
- `unsafe` SIMD and byte-reinterpretation code requires explicit safety comments
  and runtime feature/alignment guards. No undefined behavior in release-only paths.
- Do not assume a discrete GPU wins merely because it is discrete. Benchmark the
  complete model path, including its vocabulary projection and synchronization.
