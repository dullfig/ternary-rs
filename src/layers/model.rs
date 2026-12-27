//! Full transformer model — stacks N decoder blocks into a complete LLM.
//!
//! Includes:
//! - Zero-allocation single-token decode pipeline via `ModelKvCache`'s `DecodeWorkspace`
//! - `forward_cached_last()` so prompt prefill computes output vocabulary projection only once
//! - Hardware AVX2 + F16C + FMA 2-row-tiled `f16` output projection cutting 128K-vocab
//!   DRAM traffic in half (`1.31 GB` → `656 MB`)

use rayon::prelude::*;

use crate::layers::bitlinear::BitLinear;
use crate::layers::kv_cache::ModelKvCache;
use crate::layers::rmsnorm::RmsNorm;
use crate::layers::sampler::{Sampler, SamplerConfig};
use crate::layers::transformer::TransformerBlock;
use crate::tensor::FloatTensor;

/// Vocabulary rows per Rayon chunk for float/f16 output projection.
const VOCAB_CHUNK_SIZE: usize = 1024;

/// Minimum weight count before building an `f16` hardware-accelerated output projection table.
const F16_OUTPUT_MIN_WEIGHTS: usize = 16_384;

/// Scalar / auto-vectorized dot product fallback.
#[inline]
fn dot_product_scalar(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let n = a.len();
    let chunks = n / 4;
    let mut sum0 = 0.0f32;
    let mut sum1 = 0.0f32;
    let mut sum2 = 0.0f32;
    let mut sum3 = 0.0f32;
    for i in 0..chunks {
        let j = i * 4;
        sum0 += a[j] * b[j];
        sum1 += a[j + 1] * b[j + 1];
        sum2 += a[j + 2] * b[j + 2];
        sum3 += a[j + 3] * b[j + 3];
    }
    let mut sum = sum0 + sum1 + sum2 + sum3;
    for i in (chunks * 4)..n {
        sum += a[i] * b[i];
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn dot_product_f32_avx2(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let n = a.len();
    let ap = a.as_ptr();
    let bp = b.as_ptr();
    let mut s0 = _mm256_setzero_ps();
    let mut s1 = _mm256_setzero_ps();
    let mut s2 = _mm256_setzero_ps();
    let mut s3 = _mm256_setzero_ps();
    let mut i = 0usize;

    while i + 32 <= n {
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(ap.add(i)), _mm256_loadu_ps(bp.add(i)), s0);
        s1 = _mm256_fmadd_ps(
            _mm256_loadu_ps(ap.add(i + 8)),
            _mm256_loadu_ps(bp.add(i + 8)),
            s1,
        );
        s2 = _mm256_fmadd_ps(
            _mm256_loadu_ps(ap.add(i + 16)),
            _mm256_loadu_ps(bp.add(i + 16)),
            s2,
        );
        s3 = _mm256_fmadd_ps(
            _mm256_loadu_ps(ap.add(i + 24)),
            _mm256_loadu_ps(bp.add(i + 24)),
            s3,
        );
        i += 32;
    }
    let mut s = _mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3));
    while i + 8 <= n {
        s = _mm256_fmadd_ps(_mm256_loadu_ps(ap.add(i)), _mm256_loadu_ps(bp.add(i)), s);
        i += 8;
    }
    let hi = _mm256_extractf128_ps(s, 1);
    let lo = _mm256_castps256_ps128(s);
    let sum128 = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(sum128);
    let sum64 = _mm_add_ps(sum128, shuf);
    let shuf2 = _mm_movehl_ps(sum64, sum64);
    let mut sum = _mm_cvtss_f32(_mm_add_ss(sum64, shuf2));
    while i < n {
        sum += *ap.add(i) * *bp.add(i);
        i += 1;
    }
    sum
}

/// Pack an `f32` matrix into IEEE `f16` (`u16`) using hardware F16C when available.
/// Returns `None` if F16C/FMA/AVX2 isn't present or if values exceed normal `f16` range.
#[cfg(target_arch = "x86_64")]
fn try_pack_f16_table(weights: &[f32]) -> Option<Vec<u16>> {
    if weights.len() < F16_OUTPUT_MIN_WEIGHTS
        || !std::arch::is_x86_feature_detected!("avx2")
        || !std::arch::is_x86_feature_detected!("fma")
        || !std::arch::is_x86_feature_detected!("f16c")
    {
        return None;
    }

    // Quick range sanity check on a strided sample + parallel pack
    if weights
        .iter()
        .step_by(64)
        .any(|v| !v.is_finite() || v.abs() > 65500.0)
    {
        return None;
    }

    let mut out = vec![0u16; weights.len()];
    out.par_chunks_mut(16_384)
        .zip(weights.par_chunks(16_384))
        .for_each(|(dst, src)| {
            // SAFETY: AVX2 + F16C checked above.
            unsafe { pack_f32_to_f16_slice_f16c(src, dst) };
        });
    Some(out)
}

#[cfg(not(target_arch = "x86_64"))]
fn try_pack_f16_table(_weights: &[f32]) -> Option<Vec<u16>> {
    None
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c")]
unsafe fn pack_f32_to_f16_slice_f16c(src: &[f32], dst: &mut [u16]) {
    use std::arch::x86_64::*;
    let n = src.len();
    let sp = src.as_ptr();
    let dp = dst.as_mut_ptr();
    let mut i = 0usize;
    while i + 8 <= n {
        let v = _mm256_loadu_ps(sp.add(i));
        let h = _mm256_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT);
        _mm_storeu_si128(dp.add(i) as *mut __m128i, h);
        i += 8;
    }
    while i < n {
        let mut tmp = [0.0f32; 8];
        let rem = n - i;
        std::ptr::copy_nonoverlapping(sp.add(i), tmp.as_mut_ptr(), rem);
        let h = _mm256_cvtps_ph(_mm256_loadu_ps(tmp.as_ptr()), _MM_FROUND_TO_NEAREST_INT);
        let mut h_out = [0u16; 8];
        _mm_storeu_si128(h_out.as_mut_ptr() as *mut __m128i, h);
        std::ptr::copy_nonoverlapping(h_out.as_ptr(), dp.add(i), rem);
        i = n;
    }
}

/// Compute 2 vocabulary dot products simultaneously from `f16` weights using AVX2 + F16C + FMA.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn dot_f16_2rows_avx2(h: &[f32], r0: *const u16, r1: *const u16) -> (f32, f32) {
    use std::arch::x86_64::*;
    let n = h.len();
    let hp = h.as_ptr();

    let mut acc0_a = _mm256_setzero_ps();
    let mut acc0_b = _mm256_setzero_ps();
    let mut acc1_a = _mm256_setzero_ps();
    let mut acc1_b = _mm256_setzero_ps();
    let mut i = 0usize;

    while i + 16 <= n {
        let h0 = _mm256_loadu_ps(hp.add(i));
        let h1 = _mm256_loadu_ps(hp.add(i + 8));

        let w0_a = _mm256_cvtph_ps(_mm_loadu_si128(r0.add(i) as *const __m128i));
        let w0_b = _mm256_cvtph_ps(_mm_loadu_si128(r0.add(i + 8) as *const __m128i));
        let w1_a = _mm256_cvtph_ps(_mm_loadu_si128(r1.add(i) as *const __m128i));
        let w1_b = _mm256_cvtph_ps(_mm_loadu_si128(r1.add(i + 8) as *const __m128i));

        acc0_a = _mm256_fmadd_ps(h0, w0_a, acc0_a);
        acc0_b = _mm256_fmadd_ps(h1, w0_b, acc0_b);
        acc1_a = _mm256_fmadd_ps(h0, w1_a, acc1_a);
        acc1_b = _mm256_fmadd_ps(h1, w1_b, acc1_b);
        i += 16;
    }

    let mut acc0 = _mm256_add_ps(acc0_a, acc0_b);
    let mut acc1 = _mm256_add_ps(acc1_a, acc1_b);

    while i + 8 <= n {
        let hv = _mm256_loadu_ps(hp.add(i));
        let w0 = _mm256_cvtph_ps(_mm_loadu_si128(r0.add(i) as *const __m128i));
        let w1 = _mm256_cvtph_ps(_mm_loadu_si128(r1.add(i) as *const __m128i));
        acc0 = _mm256_fmadd_ps(hv, w0, acc0);
        acc1 = _mm256_fmadd_ps(hv, w1, acc1);
        i += 8;
    }

    #[inline(always)]
    unsafe fn hsum_ps(v: __m256) -> f32 {
        let hi = _mm256_extractf128_ps(v, 1);
        let lo = _mm256_castps256_ps128(v);
        let sum128 = _mm_add_ps(lo, hi);
        let shuf = _mm_movehdup_ps(sum128);
        let sum64 = _mm_add_ps(sum128, shuf);
        let shuf2 = _mm_movehl_ps(sum64, sum64);
        _mm_cvtss_f32(_mm_add_ss(sum64, shuf2))
    }

    let mut s0 = hsum_ps(acc0);
    let mut s1 = hsum_ps(acc1);

    if i < n {
        let rem = n - i;
        let mut t0 = [0u16; 8];
        let mut t1 = [0u16; 8];
        std::ptr::copy_nonoverlapping(r0.add(i), t0.as_mut_ptr(), rem);
        std::ptr::copy_nonoverlapping(r1.add(i), t1.as_mut_ptr(), rem);
        let mut f0 = [0.0f32; 8];
        let mut f1 = [0.0f32; 8];
        _mm256_storeu_ps(
            f0.as_mut_ptr(),
            _mm256_cvtph_ps(_mm_loadu_si128(t0.as_ptr() as *const __m128i)),
        );
        _mm256_storeu_ps(
            f1.as_mut_ptr(),
            _mm256_cvtph_ps(_mm_loadu_si128(t1.as_ptr() as *const __m128i)),
        );
        for k in 0..rem {
            let hv = *hp.add(i + k);
            s0 += hv * f0[k];
            s1 += hv * f1[k];
        }
    }

    (s0, s1)
}

/// Rayon-parallel float/f16 output projection: `logits = normed · W^T`.
fn float_output_projection(
    normed: &[f32],
    weight_data: &[f32],
    weight_f16: Option<&[u16]>,
    seq_len: usize,
    vocab_size: usize,
    embed_dim: usize,
) -> Vec<f32> {
    let mut logits = vec![0.0f32; seq_len * vocab_size];

    #[cfg(target_arch = "x86_64")]
    if let Some(w16) = weight_f16 {
        for t in 0..seq_len {
            let h_vec = &normed[t * embed_dim..(t + 1) * embed_dim];
            let token_logits = &mut logits[t * vocab_size..(t + 1) * vocab_size];
            token_logits
                .par_chunks_mut(VOCAB_CHUNK_SIZE)
                .enumerate()
                .for_each(|(chunk_idx, chunk)| {
                    let v_start = chunk_idx * VOCAB_CHUNK_SIZE;
                    let mut i = 0usize;
                    while i + 2 <= chunk.len() {
                        let v0 = v_start + i;
                        let v1 = v0 + 1;
                        // SAFETY: w16 was only constructed when AVX2 + FMA + F16C are present.
                        let (l0, l1) = unsafe {
                            dot_f16_2rows_avx2(
                                h_vec,
                                w16.as_ptr().add(v0 * embed_dim),
                                w16.as_ptr().add(v1 * embed_dim),
                            )
                        };
                        chunk[i] = l0;
                        chunk[i + 1] = l1;
                        i += 2;
                    }
                    if i < chunk.len() {
                        let v = v_start + i;
                        let (l0, _) = unsafe {
                            dot_f16_2rows_avx2(
                                h_vec,
                                w16.as_ptr().add(v * embed_dim),
                                w16.as_ptr().add(v * embed_dim),
                            )
                        };
                        chunk[i] = l0;
                    }
                });
        }
        return logits;
    }

    #[cfg(not(target_arch = "x86_64"))]
    let _ = weight_f16;

    #[cfg(target_arch = "x86_64")]
    let has_avx2_fma =
        std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma");

    for t in 0..seq_len {
        let h_start = t * embed_dim;
        let h_vec = &normed[h_start..h_start + embed_dim];
        let token_logits = &mut logits[t * vocab_size..(t + 1) * vocab_size];

        if vocab_size * embed_dim >= F16_OUTPUT_MIN_WEIGHTS {
            token_logits
                .par_chunks_mut(VOCAB_CHUNK_SIZE)
                .enumerate()
                .for_each(|(chunk_idx, chunk)| {
                    let v_start = chunk_idx * VOCAB_CHUNK_SIZE;
                    for (i, logit) in chunk.iter_mut().enumerate() {
                        let v = v_start + i;
                        let e_start = v * embed_dim;
                        let e_vec = &weight_data[e_start..e_start + embed_dim];
                        #[cfg(target_arch = "x86_64")]
                        if has_avx2_fma {
                            *logit = unsafe { dot_product_f32_avx2(h_vec, e_vec) };
                            continue;
                        }
                        *logit = dot_product_scalar(h_vec, e_vec);
                    }
                });
        } else {
            for (v, logit) in token_logits.iter_mut().enumerate() {
                let e_start = v * embed_dim;
                let e_vec = &weight_data[e_start..e_start + embed_dim];
                *logit = dot_product_scalar(h_vec, e_vec);
            }
        }
    }
    logits
}

/// A complete transformer language model.
pub struct TransformerModel {
    /// Token embedding table (vocab_size × embed_dim).
    embedding: FloatTensor,
    /// Stacked transformer decoder blocks.
    blocks: Vec<TransformerBlock>,
    /// Final normalization before output projection.
    final_norm: RmsNorm,
    /// Output projection (embed_dim → vocab_size).
    output_proj: OutputProjection,
    /// Optional packed `f16` copy of float/tied output projection weights for 2× CPU DRAM bandwidth.
    output_f16: Option<Vec<u16>>,
    /// Optional full GPU-resident pipeline when blocks are wired to `WgpuBackend`.
    #[cfg(feature = "gpu")]
    gpu_runner: Option<crate::compute::gpu_model::GpuModelRunner>,
    /// Vocabulary size.
    vocab_size: usize,
    /// Embedding dimension.
    embed_dim: usize,
}

/// Output projection: either a learned weight matrix or tied to embedding.
pub enum OutputProjection {
    /// Separate learned ternary projection (BitLinear: embed_dim → vocab_size).
    Linear(BitLinear),
    /// Separate learned float projection (embed_dim → vocab_size).
    Float(FloatTensor),
    /// Tied to embedding weights — project by multiplying by E^T.
    TiedEmbedding,
}

impl TransformerModel {
    /// Create a transformer model from its components.
    pub fn new(
        embedding: FloatTensor,
        blocks: Vec<TransformerBlock>,
        final_norm: RmsNorm,
        output_proj: OutputProjection,
    ) -> Self {
        assert_eq!(embedding.shape().len(), 2, "embedding must be 2D");
        let vocab_size = embedding.shape()[0];
        let embed_dim = embedding.shape()[1];
        assert!(
            !blocks.is_empty(),
            "must have at least one transformer block"
        );
        assert_eq!(
            blocks[0].embed_dim(),
            embed_dim,
            "block embed_dim must match embedding dim"
        );

        #[cfg(feature = "gpu")]
        let gpu_runner = crate::compute::gpu_model::GpuModelRunner::try_new(
            embedding.data(),
            &blocks,
            &final_norm,
            &output_proj,
            vocab_size,
            embed_dim,
        );

        let uses_gpu_runner = {
            #[cfg(feature = "gpu")]
            {
                gpu_runner.is_some()
            }
            #[cfg(not(feature = "gpu"))]
            {
                false
            }
        };

        let output_f16 = if uses_gpu_runner {
            // GPU runner already holds its own VRAM f16/ternary output head; save 656 MB host RAM!
            None
        } else {
            match &output_proj {
                OutputProjection::Linear(ref proj) => {
                    assert_eq!(
                        proj.in_features(),
                        embed_dim,
                        "output proj input must be embed_dim"
                    );
                    assert_eq!(
                        proj.out_features(),
                        vocab_size,
                        "output proj output must be vocab_size"
                    );
                    None
                }
                OutputProjection::Float(ref tensor) => {
                    assert_eq!(tensor.shape().len(), 2, "float output proj must be 2D");
                    assert_eq!(
                        tensor.shape()[0],
                        vocab_size,
                        "float output proj rows must be vocab_size"
                    );
                    assert_eq!(
                        tensor.shape()[1],
                        embed_dim,
                        "float output proj cols must be embed_dim"
                    );
                    try_pack_f16_table(tensor.data())
                }
                OutputProjection::TiedEmbedding => try_pack_f16_table(embedding.data()),
            }
        };

        // Always validate output projection dimensions even when uses_gpu_runner is true
        match &output_proj {
            OutputProjection::Linear(ref proj) => {
                assert_eq!(
                    proj.in_features(),
                    embed_dim,
                    "output proj input must be embed_dim"
                );
                assert_eq!(
                    proj.out_features(),
                    vocab_size,
                    "output proj output must be vocab_size"
                );
            }
            OutputProjection::Float(ref tensor) => {
                assert_eq!(tensor.shape().len(), 2, "float output proj must be 2D");
                assert_eq!(
                    tensor.shape()[0],
                    vocab_size,
                    "float output proj rows must be vocab_size"
                );
                assert_eq!(
                    tensor.shape()[1],
                    embed_dim,
                    "float output proj cols must be embed_dim"
                );
            }
            OutputProjection::TiedEmbedding => {}
        }

        Self {
            embedding,
            blocks,
            final_norm,
            output_proj,
            output_f16,
            #[cfg(feature = "gpu")]
            gpu_runner,
            vocab_size,
            embed_dim,
        }
    }

    /// Vocabulary size.
    #[inline]
    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    /// Embedding dimension.
    #[inline]
    pub fn embed_dim(&self) -> usize {
        self.embed_dim
    }

    /// Select CPU execution for this model and release any GPU-resident state.
    ///
    /// Backend changes are deliberately one-way: to enable GPU execution, load
    /// a new model with `TERNARY_BACKEND=wgpu`. This prevents stale GPU weights
    /// or execution state from being reused after a live backend transition.
    #[cfg(feature = "gpu")]
    pub fn set_backend(&mut self, backend: std::sync::Arc<dyn crate::compute::ComputeBackend>) {
        self.gpu_runner = None;
        for block in &mut self.blocks {
            block.set_backend(backend.clone());
        }
        if let OutputProjection::Linear(ref mut proj) = self.output_proj {
            proj.set_backend(backend);
        }
    }

    /// Number of transformer blocks (layers).
    #[inline]
    pub fn n_layers(&self) -> usize {
        self.blocks.len()
    }

    /// Access the raw embedding table data (for diagnostics).
    pub fn embedding_data(&self) -> &[f32] {
        self.embedding.data()
    }

    /// Project normalized hidden state(s) `[n_tokens, embed_dim]` into logits `[n_tokens, vocab_size]`.
    fn project_logits(&self, normed: &[f32], n_tokens: usize) -> Vec<f32> {
        match &self.output_proj {
            OutputProjection::Linear(proj) => {
                if n_tokens == 1 {
                    proj.forward(normed)
                } else {
                    let mut q_buf = vec![0i8; n_tokens * self.embed_dim];
                    let mut s_buf = vec![0.0f32; n_tokens];
                    let mut logits = vec![0.0f32; n_tokens * self.vocab_size];
                    proj.forward_batch_into(normed, n_tokens, &mut q_buf, &mut s_buf, &mut logits);
                    logits
                }
            }
            OutputProjection::Float(ref weight) => float_output_projection(
                normed,
                weight.data(),
                self.output_f16.as_deref(),
                n_tokens,
                self.vocab_size,
                self.embed_dim,
            ),
            OutputProjection::TiedEmbedding => float_output_projection(
                normed,
                self.embedding.data(),
                self.output_f16.as_deref(),
                n_tokens,
                self.vocab_size,
                self.embed_dim,
            ),
        }
    }

    /// Whether this model executes via the full VRAM-resident GPU pipeline.
    pub fn is_gpu_resident(&self) -> bool {
        #[cfg(feature = "gpu")]
        {
            self.gpu_runner.is_some()
        }
        #[cfg(not(feature = "gpu"))]
        {
            false
        }
    }

    /// Forward pass: token IDs → logits `[seq_len, vocab_size]`.
    pub fn forward(&self, tokens: &[u32], start_pos: usize) -> Vec<f32> {
        let seq_len = tokens.len();
        assert!(seq_len > 0, "must have at least one token");

        #[cfg(feature = "gpu")]
        if start_pos == 0 {
            if let Some(ref runner) = self.gpu_runner {
                return runner.forward_stateless(self.embedding.data(), tokens, 0, false);
            }
        }

        let mut hidden = self.lookup_embeddings(tokens);
        for block in &self.blocks {
            hidden = block.forward(&hidden, seq_len, start_pos);
        }

        let mut normed = vec![0.0f32; hidden.len()];
        self.final_norm
            .forward_sequence_into(&hidden, seq_len, &mut normed);

        self.project_logits(&normed, seq_len)
    }

    /// Forward pass returning only the logits for the last token.
    ///
    /// Avoids computing the expensive `embed_dim → vocab_size` output projection
    /// for intermediate prompt tokens.
    pub fn forward_last(&self, tokens: &[u32], start_pos: usize) -> Vec<f32> {
        let seq_len = tokens.len();
        assert!(seq_len > 0, "must have at least one token");

        #[cfg(feature = "gpu")]
        if start_pos == 0 {
            if let Some(ref runner) = self.gpu_runner {
                return runner.forward_stateless(self.embedding.data(), tokens, 0, true);
            }
        }

        let mut hidden = self.lookup_embeddings(tokens);
        for block in &self.blocks {
            hidden = block.forward(&hidden, seq_len, start_pos);
        }

        let last_hidden = &hidden[(seq_len - 1) * self.embed_dim..seq_len * self.embed_dim];
        let normed = self.final_norm.forward(last_hidden);
        self.project_logits(&normed, 1)
    }

    /// Run embeddings + all transformer blocks with KV cache, returning final hidden states.
    ///
    /// For `seq_len == 1` (autoregressive decode), runs completely allocation-free inside
    /// `cache`'s preallocated `DecodeWorkspace`, writing the final normalized hidden vector
    /// into `ws.normed[..embed_dim]`.
    fn run_cached_hidden_last_normed<'a>(
        &self,
        tokens: &[u32],
        cache: &'a mut ModelKvCache,
    ) -> Option<&'a [f32]> {
        if tokens.len() != 1 {
            return None;
        }
        let tok = tokens[0] as usize;
        assert!(
            tok < self.vocab_size,
            "token ID {tok} out of range (vocab_size={})",
            self.vocab_size
        );

        let attn0 = self.blocks[0].attention();
        let q_dim = attn0.n_heads() * attn0.head_dim();
        let kv_dim = attn0.n_kv_heads() * attn0.head_dim();
        let inter = self.blocks[0].ffn_intermediate_size();
        let max_seq_len = cache.layer(0).max_seq_len();

        let (layer_caches, ws) = cache.layers_and_workspace_mut();
        ws.ensure_capacity(self.embed_dim, q_dim, kv_dim, inter, max_seq_len);

        let emb_start = tok * self.embed_dim;
        ws.hidden[..self.embed_dim]
            .copy_from_slice(&self.embedding.data()[emb_start..emb_start + self.embed_dim]);

        let hidden_slice = &mut ws.hidden[..self.embed_dim];
        let scratch = &mut ws.scratch;

        for (layer_idx, block) in self.blocks.iter().enumerate() {
            block.forward_decode_step(hidden_slice, &mut layer_caches[layer_idx], scratch);
        }

        self.final_norm
            .forward_into(hidden_slice, &mut ws.final_normed[..self.embed_dim]);
        Some(&ws.final_normed[..self.embed_dim])
    }

    /// Forward pass with KV cache returning logits for all new tokens `[seq_len, vocab_size]`.
    pub fn forward_cached(&self, tokens: &[u32], cache: &mut ModelKvCache) -> Vec<f32> {
        let seq_len = tokens.len();
        assert!(seq_len > 0, "must have at least one token");

        #[cfg(feature = "gpu")]
        if let Some(ref runner) = self.gpu_runner {
            return runner.forward_cached(self.embedding.data(), tokens, cache, false);
        }

        if seq_len == 1 {
            let normed_ref = self
                .run_cached_hidden_last_normed(tokens, cache)
                .expect("seq_len == 1");
            return self.project_logits(normed_ref, 1);
        }

        let mut hidden = self.lookup_embeddings(tokens);
        for (layer_idx, block) in self.blocks.iter().enumerate() {
            hidden = block.forward_cached(&hidden, seq_len, cache.layer_mut(layer_idx));
        }

        let mut normed = vec![0.0f32; hidden.len()];
        self.final_norm
            .forward_sequence_into(&hidden, seq_len, &mut normed);

        self.project_logits(&normed, seq_len)
    }

    /// Forward pass with KV cache returning logits **only for the last token** `[vocab_size]`.
    ///
    /// Populates the KV cache for every token in `tokens` identically to `forward_cached`,
    /// while skipping `seq_len - 1` discarded 128K-vocab output projections during prefill.
    pub fn forward_cached_last(&self, tokens: &[u32], cache: &mut ModelKvCache) -> Vec<f32> {
        let seq_len = tokens.len();
        assert!(seq_len > 0, "must have at least one token");

        #[cfg(feature = "gpu")]
        if let Some(ref runner) = self.gpu_runner {
            return runner.forward_cached(self.embedding.data(), tokens, cache, true);
        }

        if seq_len == 1 {
            let normed_ref = self
                .run_cached_hidden_last_normed(tokens, cache)
                .expect("seq_len == 1");
            return self.project_logits(normed_ref, 1);
        }

        let mut hidden = self.lookup_embeddings(tokens);
        for (layer_idx, block) in self.blocks.iter().enumerate() {
            hidden = block.forward_cached(&hidden, seq_len, cache.layer_mut(layer_idx));
        }

        let last_hidden = &hidden[(seq_len - 1) * self.embed_dim..seq_len * self.embed_dim];
        let normed = self.final_norm.forward(last_hidden);
        self.project_logits(&normed, 1)
    }

    fn lookup_embeddings(&self, tokens: &[u32]) -> Vec<f32> {
        let mut hidden = Vec::with_capacity(tokens.len() * self.embed_dim);
        let embed_data = self.embedding.data();
        for &tok in tokens {
            assert!(
                (tok as usize) < self.vocab_size,
                "token ID {tok} out of range (vocab_size={})",
                self.vocab_size
            );
            let start = tok as usize * self.embed_dim;
            hidden.extend_from_slice(&embed_data[start..start + self.embed_dim]);
        }
        hidden
    }

    /// Create a KV cache sized for this model.
    pub fn create_kv_cache(&self, max_seq_len: usize) -> ModelKvCache {
        let n_kv_heads = self.blocks[0].attention().n_kv_heads();
        let head_dim = self.blocks[0].attention().head_dim();
        ModelKvCache::new(self.blocks.len(), n_kv_heads, head_dim, max_seq_len)
    }

    /// Generate tokens autoregressively.
    pub fn generate(
        &self,
        prompt: &[u32],
        max_tokens: usize,
        sampler_config: SamplerConfig,
        seed: u64,
        stop_token: Option<u32>,
    ) -> Vec<u32> {
        assert!(!prompt.is_empty(), "prompt must not be empty");
        if max_tokens == 0 {
            return prompt.to_vec();
        }
        let max_seq_len = prompt.len() + max_tokens;
        let mut cache = self.create_kv_cache(max_seq_len);
        let mut sampler = Sampler::new(sampler_config, seed);
        let mut sequence = prompt.to_vec();

        // Prefill: process all prompt tokens via batched GEMM, project only final token logits
        let last_logits = self.forward_cached_last(prompt, &mut cache);
        let mut next_token = sampler.sample(&last_logits);

        if stop_token == Some(next_token) {
            return sequence;
        }
        sequence.push(next_token);

        // Decode: one token at a time (zero-alloc hidden loop)
        for _ in 1..max_tokens {
            let logits = self.forward_cached_last(&[next_token], &mut cache);
            next_token = sampler.sample(&logits);

            if stop_token == Some(next_token) {
                break;
            }
            sequence.push(next_token);
        }

        sequence
    }
}

impl std::fmt::Debug for TransformerModel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "TransformerModel(vocab={}, embed={}, layers={}, proj={})",
            self.vocab_size,
            self.embed_dim,
            self.blocks.len(),
            match &self.output_proj {
                OutputProjection::Linear(_) => "linear",
                OutputProjection::Float(_) => "float",
                OutputProjection::TiedEmbedding => "tied",
            },
        )
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layers::attention::MultiHeadAttention;
    use crate::layers::swiglu::SwiGLU;
    use crate::tensor::{Ternary, TernaryTensor};

    fn make_bitlinear(weights: &[i8], rows: usize, cols: usize, scale: f32) -> BitLinear {
        let ternary: Vec<Ternary> = weights
            .iter()
            .map(|&v| match v {
                -1 => Ternary::Neg,
                0 => Ternary::Zero,
                1 => Ternary::Pos,
                _ => panic!("not ternary"),
            })
            .collect();
        BitLinear::new(TernaryTensor::pack(&ternary, rows, cols), scale)
    }

    fn make_identity_proj(out_dim: usize, in_dim: usize) -> BitLinear {
        let mut weights = vec![0i8; out_dim * in_dim];
        for i in 0..out_dim.min(in_dim) {
            weights[i * in_dim + i] = 1;
        }
        make_bitlinear(&weights, out_dim, in_dim, 1.0)
    }

    fn make_test_block(
        embed_dim: usize,
        n_heads: usize,
        n_kv_heads: usize,
        intermediate: usize,
    ) -> TransformerBlock {
        let head_dim = embed_dim / n_heads;
        let kv_dim = n_kv_heads * head_dim;

        let q_proj = make_identity_proj(embed_dim, embed_dim);
        let k_weights = {
            let mut w = vec![0i8; kv_dim * embed_dim];
            for i in 0..kv_dim.min(embed_dim) {
                w[i * embed_dim + i] = 1;
            }
            w
        };
        let k_proj = make_bitlinear(&k_weights, kv_dim, embed_dim, 1.0);
        let v_proj = make_bitlinear(&k_weights, kv_dim, embed_dim, 1.0);
        let o_proj = make_identity_proj(embed_dim, embed_dim);

        let attention = MultiHeadAttention::new(
            q_proj, k_proj, v_proj, o_proj, n_heads, n_kv_heads, head_dim, 10000.0,
        );

        let gate = make_identity_proj(intermediate, embed_dim);
        let up = make_identity_proj(intermediate, embed_dim);
        let down = make_identity_proj(embed_dim, intermediate);
        let ffn = SwiGLU::new(gate, up, down);

        let attn_norm = RmsNorm::new(vec![1.0; embed_dim], 1e-5);
        let ffn_norm = RmsNorm::new(vec![1.0; embed_dim], 1e-5);

        TransformerBlock::new(attn_norm, attention, ffn_norm, ffn)
    }

    fn make_test_model(n_layers: usize, tied: bool) -> TransformerModel {
        let vocab_size = 8;
        let embed_dim = 8;
        let n_heads = 2;
        let n_kv_heads = 2;
        let intermediate = 16;

        let mut embed_data = vec![0.0f32; vocab_size * embed_dim];
        for v in 0..vocab_size {
            for d in 0..embed_dim {
                embed_data[v * embed_dim + d] = ((v * embed_dim + d) as f32 + 1.0) * 0.01;
            }
        }
        let embedding = FloatTensor::new(embed_data, vec![vocab_size, embed_dim]);

        let blocks: Vec<TransformerBlock> = (0..n_layers)
            .map(|_| make_test_block(embed_dim, n_heads, n_kv_heads, intermediate))
            .collect();

        let final_norm = RmsNorm::new(vec![1.0; embed_dim], 1e-5);

        let output_proj = if tied {
            OutputProjection::TiedEmbedding
        } else {
            OutputProjection::Linear(make_identity_proj(vocab_size, embed_dim))
        };

        TransformerModel::new(embedding, blocks, final_norm, output_proj)
    }

    #[test]
    fn construction() {
        let model = make_test_model(2, false);
        assert_eq!(model.vocab_size(), 8);
        assert_eq!(model.embed_dim(), 8);
        assert_eq!(model.n_layers(), 2);
    }

    #[test]
    fn construction_tied() {
        let model = make_test_model(1, true);
        assert_eq!(model.vocab_size(), 8);
    }

    #[test]
    fn forward_single_token_shape() {
        let model = make_test_model(1, false);
        let logits = model.forward(&[0], 0);
        assert_eq!(logits.len(), 8);
    }

    #[test]
    fn forward_sequence_shape() {
        let model = make_test_model(1, false);
        let logits = model.forward(&[0, 1, 2], 0);
        assert_eq!(logits.len(), 3 * 8);
    }

    #[test]
    fn forward_finite() {
        let model = make_test_model(1, false);
        let logits = model.forward(&[0, 3, 7], 0);
        for (i, &v) in logits.iter().enumerate() {
            assert!(v.is_finite(), "logit[{i}] not finite: {v}");
        }
    }

    #[test]
    fn forward_tied_embedding() {
        let model = make_test_model(1, true);
        let logits = model.forward(&[0, 1], 0);
        assert_eq!(logits.len(), 2 * 8);
        for (i, &v) in logits.iter().enumerate() {
            assert!(v.is_finite(), "tied logit[{i}] not finite: {v}");
        }
    }

    #[test]
    fn forward_multi_layer() {
        let model = make_test_model(3, false);
        let logits = model.forward(&[0, 1], 0);
        assert_eq!(logits.len(), 2 * 8);
        for (i, &v) in logits.iter().enumerate() {
            assert!(v.is_finite(), "3-layer logit[{i}] not finite: {v}");
        }
    }

    #[test]
    fn forward_last_shape() {
        let model = make_test_model(1, false);
        let logits = model.forward_last(&[0, 1, 2], 0);
        assert_eq!(logits.len(), 8);
    }

    #[test]
    fn forward_last_matches_full() {
        let model = make_test_model(1, false);
        let tokens = &[0u32, 3, 5];
        let full = model.forward(tokens, 0);
        let last = model.forward_last(tokens, 0);

        let last_start = 2 * 8;
        for (a, b) in full[last_start..].iter().zip(last.iter()) {
            assert!((a - b).abs() < 1e-6, "forward_last mismatch: {a} vs {b}");
        }
    }

    #[test]
    fn forward_cached_last_matches_forward_cached() {
        let model = make_test_model(2, true);
        let prompt = &[0u32, 3, 5];
        let mut cache_a = model.create_kv_cache(16);
        let mut cache_b = model.create_kv_cache(16);

        let all_logits = model.forward_cached(prompt, &mut cache_a);
        let last_logits = model.forward_cached_last(prompt, &mut cache_b);
        assert_eq!(cache_a.seq_len(), cache_b.seq_len());

        for (a, b) in all_logits[16..24].iter().zip(last_logits.iter()) {
            assert!((a - b).abs() < 1e-6, "prefill last mismatch: {a} vs {b}");
        }

        // Next decode step must also agree
        let next_a = model.forward_cached(&[2], &mut cache_a);
        let next_b = model.forward_cached_last(&[2], &mut cache_b);
        for (a, b) in next_a.iter().zip(next_b.iter()) {
            assert!((a - b).abs() < 1e-6, "decode step mismatch: {a} vs {b}");
        }
    }

    #[test]
    #[cfg(all(feature = "gpu", target_arch = "x86_64"))]
    fn gpu_resident_matches_avx2_cached_decode() {
        use crate::compute::avx2::Avx2Backend;
        use crate::compute::wgpu_backend::WgpuBackend;
        use std::sync::Arc;

        if !std::arch::is_x86_feature_detected!("avx2") {
            return;
        }
        let Some(gpu) = WgpuBackend::try_new_discrete() else {
            return;
        };

        let vocab_size = 128;
        let embed_dim = 256;
        let n_heads = 2;
        let n_kv_heads = 1;
        let head_dim = embed_dim / n_heads;
        let kv_dim = n_kv_heads * head_dim;
        let intermediate = 256;
        let embedding = FloatTensor::new(
            (0..vocab_size * embed_dim)
                .map(|i| ((i % 31) as f32 - 15.0) * 0.003)
                .collect(),
            vec![vocab_size, embed_dim],
        );

        let build_proj = |rows: usize, cols: usize, salt: usize| {
            let values: Vec<i8> = (0..rows * cols)
                .map(|i| ((i * 17 + salt * 13) % 3) as i8 - 1)
                .collect();
            make_bitlinear(&values, rows, cols, 0.01 + salt as f32 * 0.003)
        };
        let build_blocks = || {
            let mut blocks = Vec::new();
            for layer in 0..2 {
                let attention = MultiHeadAttention::with_rope_layout(
                    build_proj(embed_dim, embed_dim, layer * 7 + 1),
                    build_proj(kv_dim, embed_dim, layer * 7 + 2),
                    build_proj(kv_dim, embed_dim, layer * 7 + 3),
                    build_proj(embed_dim, embed_dim, layer * 7 + 4),
                    n_heads,
                    n_kv_heads,
                    head_dim,
                    10_000.0,
                    crate::layers::rope::RoPELayout::Halved,
                );
                let ffn = SwiGLU::with_sub_norm_and_activation(
                    build_proj(intermediate, embed_dim, layer * 7 + 5),
                    build_proj(intermediate, embed_dim, layer * 7 + 6),
                    build_proj(embed_dim, intermediate, layer * 7 + 7),
                    RmsNorm::new(vec![1.0; intermediate], 1e-5),
                    crate::layers::swiglu::GateActivation::ReLU2,
                );
                blocks.push(TransformerBlock::with_sub_norms(
                    RmsNorm::new(vec![1.0; embed_dim], 1e-5),
                    attention,
                    Some(RmsNorm::new(vec![1.0; embed_dim], 1e-5)),
                    RmsNorm::new(vec![1.0; embed_dim], 1e-5),
                    ffn,
                ));
            }
            blocks
        };
        let final_norm = RmsNorm::new(vec![1.0; embed_dim], 1e-5);
        let mut cpu_model = TransformerModel::new(
            embedding.clone(),
            build_blocks(),
            final_norm,
            OutputProjection::TiedEmbedding,
        );
        cpu_model.set_backend(Arc::new(Avx2Backend));
        let mut gpu_model = TransformerModel::new(
            embedding,
            build_blocks(),
            RmsNorm::new(vec![1.0; embed_dim], 1e-5),
            OutputProjection::TiedEmbedding,
        );
        gpu_model.set_backend(Arc::new(gpu));
        let gpu_runner = crate::compute::gpu_model::GpuModelRunner::try_new(
            gpu_model.embedding.data(),
            &gpu_model.blocks,
            &gpu_model.final_norm,
            &gpu_model.output_proj,
            vocab_size,
            embed_dim,
        )
        .expect("aligned test model should support GPU residency");

        let prompt = [1u32, 7, 23, 61];
        let mut cpu_all_cache = cpu_model.create_kv_cache(16);
        let mut gpu_all_cache = gpu_model.create_kv_cache(16);
        let expected_all = cpu_model.forward_cached(&prompt, &mut cpu_all_cache);
        let actual_all = gpu_runner.forward_cached(
            gpu_model.embedding.data(),
            &prompt,
            &mut gpu_all_cache,
            false,
        );
        let max_diff = expected_all
            .iter()
            .zip(actual_all.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff < 2e-3,
            "GPU/CPU all-token prefill max difference: {max_diff}"
        );

        let mut cpu_cache = cpu_model.create_kv_cache(16);
        let mut gpu_cache = gpu_model.create_kv_cache(16);
        let expected = cpu_model.forward_cached_last(&prompt, &mut cpu_cache);
        let actual =
            gpu_runner.forward_cached(gpu_model.embedding.data(), &prompt, &mut gpu_cache, true);
        assert_eq!(gpu_cache.seq_len(), prompt.len());
        let max_diff = expected
            .iter()
            .zip(actual.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff < 2e-3,
            "GPU/CPU prefill max difference: {max_diff}"
        );

        let expected = cpu_model.forward_cached_last(&[93], &mut cpu_cache);
        let actual =
            gpu_runner.forward_cached(gpu_model.embedding.data(), &[93], &mut gpu_cache, true);
        let max_diff = expected
            .iter()
            .zip(actual.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_diff < 2e-3, "GPU/CPU decode max difference: {max_diff}");
    }

    #[test]
    fn f16_output_projection_matches_f32_large() {
        let vocab_size = 260;
        let embed_dim = 128; // 260 * 128 = 33,280 >= F16_OUTPUT_MIN_WEIGHTS
        let weights: Vec<f32> = (0..vocab_size * embed_dim)
            .map(|i| (((i * 19 + 5) % 251) as f32 - 125.0) * 0.002)
            .collect();
        let normed: Vec<f32> = (0..embed_dim).map(|i| ((i as f32) * 0.13).sin()).collect();

        let packed_f16 = try_pack_f16_table(&weights);
        let logits_fast = float_output_projection(
            &normed,
            &weights,
            packed_f16.as_deref(),
            1,
            vocab_size,
            embed_dim,
        );
        let logits_ref = float_output_projection(&normed, &weights, None, 1, vocab_size, embed_dim);

        for (i, (a, b)) in logits_fast.iter().zip(logits_ref.iter()).enumerate() {
            assert!(
                (a - b).abs() < 1e-2,
                "vocab[{i}] mismatch: fast={a}, ref={b}"
            );
        }
    }

    #[test]
    fn different_tokens_different_logits() {
        let model = make_test_model(1, false);
        let logits_a = model.forward(&[0], 0);
        let logits_b = model.forward(&[7], 0);

        assert!(
            logits_a
                .iter()
                .zip(logits_b.iter())
                .any(|(a, b)| (a - b).abs() > 1e-4),
            "different tokens should produce different logits"
        );
    }

    #[test]
    #[should_panic(expected = "out of range")]
    fn token_out_of_range_panics() {
        let model = make_test_model(1, false);
        model.forward(&[99], 0);
    }

    #[test]
    fn start_pos_offset() {
        let model = make_test_model(1, false);
        let _logits_pos0 = model.forward(&[0, 1], 0);
        let logits_pos100 = model.forward(&[0, 1], 100);

        for (i, &v) in logits_pos100.iter().enumerate() {
            assert!(v.is_finite(), "logit[{i}] at pos 100 not finite: {v}");
        }
    }

    #[test]
    fn debug_format() {
        let model = make_test_model(2, false);
        let debug = format!("{:?}", model);
        assert!(debug.contains("TransformerModel"));
        assert!(debug.contains("vocab=8"));
        assert!(debug.contains("layers=2"));
        assert!(debug.contains("proj=linear"));
    }

    #[test]
    fn debug_format_tied() {
        let model = make_test_model(1, true);
        let debug = format!("{:?}", model);
        assert!(debug.contains("proj=tied"));
    }

    #[test]
    fn forward_cached_single_token_shape() {
        let model = make_test_model(1, false);
        let mut cache = model.create_kv_cache(64);
        let logits = model.forward_cached(&[0], &mut cache);
        assert_eq!(logits.len(), 8);
        assert_eq!(cache.seq_len(), 1);
    }

    #[test]
    fn forward_cached_prefill_shape() {
        let model = make_test_model(1, false);
        let mut cache = model.create_kv_cache(64);
        let logits = model.forward_cached(&[0, 1, 2], &mut cache);
        assert_eq!(logits.len(), 3 * 8);
        assert_eq!(cache.seq_len(), 3);
    }

    #[test]
    fn forward_cached_incremental() {
        let model = make_test_model(1, false);
        let mut cache = model.create_kv_cache(64);

        let _ = model.forward_cached(&[0, 1], &mut cache);
        assert_eq!(cache.seq_len(), 2);

        let logits = model.forward_cached(&[2], &mut cache);
        assert_eq!(logits.len(), 8);
        assert_eq!(cache.seq_len(), 3);

        let logits2 = model.forward_cached(&[3], &mut cache);
        assert_eq!(logits2.len(), 8);
        assert_eq!(cache.seq_len(), 4);
    }

    #[test]
    fn forward_cached_finite() {
        let model = make_test_model(2, false);
        let mut cache = model.create_kv_cache(64);

        let logits = model.forward_cached(&[0, 3, 7], &mut cache);
        for (i, &v) in logits.iter().enumerate() {
            assert!(v.is_finite(), "cached logit[{i}] not finite: {v}");
        }

        let logits2 = model.forward_cached(&[1], &mut cache);
        for (i, &v) in logits2.iter().enumerate() {
            assert!(v.is_finite(), "cached decode logit[{i}] not finite: {v}");
        }
    }

    #[test]
    fn create_kv_cache_correct_size() {
        let model = make_test_model(3, false);
        let cache = model.create_kv_cache(512);
        assert_eq!(cache.n_layers(), 3);
        assert_eq!(cache.seq_len(), 0);
    }

    #[test]
    fn generate_returns_prompt_plus_tokens() {
        let model = make_test_model(1, false);
        let prompt = &[0u32, 1, 2];
        let output = model.generate(prompt, 5, SamplerConfig::greedy(), 42, None);

        assert_eq!(&output[..3], prompt);
        assert!(output.len() <= 8);
        assert!(output.len() > 3);

        for &tok in &output {
            assert!((tok as usize) < model.vocab_size());
        }
    }

    #[test]
    fn generate_greedy_deterministic() {
        let model = make_test_model(1, false);
        let prompt = &[0u32, 1];

        let out1 = model.generate(prompt, 10, SamplerConfig::greedy(), 42, None);
        let out2 = model.generate(prompt, 10, SamplerConfig::greedy(), 99, None);
        assert_eq!(
            out1, out2,
            "greedy should be deterministic regardless of seed"
        );
    }

    #[test]
    fn generate_stop_token() {
        let model = make_test_model(1, false);
        let prompt = &[0u32];

        let out = model.generate(prompt, 100, SamplerConfig::greedy(), 42, Some(7));
        assert!(
            !out[1..].contains(&7),
            "stop token should not appear in generated output"
        );
    }

    #[test]
    fn generate_same_seed_same_output() {
        let model = make_test_model(1, false);
        let prompt = &[0u32, 3];
        let config = SamplerConfig::top_k(4, 0.8);

        let out1 = model.generate(prompt, 10, config, 42, None);
        let out2 = model.generate(prompt, 10, SamplerConfig::top_k(4, 0.8), 42, None);
        assert_eq!(out1, out2, "same seed should produce same output");
    }

    #[test]
    fn generate_multi_layer_finite() {
        let model = make_test_model(3, false);
        let prompt = &[0u32, 1, 2];
        let output = model.generate(prompt, 5, SamplerConfig::greedy(), 1, None);
        assert!(output.len() > 3);
        for &tok in &output {
            assert!((tok as usize) < model.vocab_size());
        }
    }

    #[test]
    fn generate_tied_embedding() {
        let model = make_test_model(1, true);
        let prompt = &[0u32, 1];
        let output = model.generate(prompt, 5, SamplerConfig::greedy(), 1, None);
        assert!(output.len() > 2);
        for &tok in &output {
            assert!((tok as usize) < model.vocab_size());
        }
    }
}
