//! Multi-Head Attention with ternary Q/K/V/O projections.
//!
//! Implements Grouped Query Attention (GQA) with:
//! - Fused zero-allocation single-token `Q+K+V` decode (`forward_decode_into`)
//! - Shared-table zero-allocation in-place RoPE on Q and K
//! - AVX2+FMA attention score dot products and value weighted accumulation
//! - L1-tiled batched GEMM prefill for multi-token sequences

use rayon::prelude::*;

use crate::layers::bitlinear::BitLinear;
use crate::layers::kv_cache::KvCache;
use crate::layers::rmsnorm::RmsNorm;
use crate::layers::rope::{RoPE, RoPELayout};
use crate::ops::quantize::quantize_per_token_into;

/// Multi-head attention with ternary weight projections.
pub struct MultiHeadAttention {
    /// Query projection (embed_dim → n_heads * head_dim).
    q_proj: BitLinear,
    /// Key projection (embed_dim → n_kv_heads * head_dim).
    k_proj: BitLinear,
    /// Value projection (embed_dim → n_kv_heads * head_dim).
    v_proj: BitLinear,
    /// Output projection (n_heads * head_dim → embed_dim).
    o_proj: BitLinear,
    /// Rotary position embeddings for Q and K.
    rope: RoPE,
    /// Optional per-head RMSNorm applied to each query head `[head_dim]` before RoPE (Qwen3).
    q_norm: Option<RmsNorm>,
    /// Optional per-head RMSNorm applied to each key head `[head_dim]` before RoPE (Qwen3).
    k_norm: Option<RmsNorm>,
    /// Optional sub-normalization applied to concatenated heads before O projection.
    o_sub_norm: Option<RmsNorm>,
    /// Total number of query heads.
    n_heads: usize,
    /// Number of key/value heads (GQA: n_kv_heads ≤ n_heads).
    n_kv_heads: usize,
    /// Dimension per head.
    head_dim: usize,
}

impl MultiHeadAttention {
    /// Create a multi-head attention layer with interleaved RoPE (default).
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        q_proj: BitLinear,
        k_proj: BitLinear,
        v_proj: BitLinear,
        o_proj: BitLinear,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        rope_base: f32,
    ) -> Self {
        Self::with_rope_layout(
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            n_heads,
            n_kv_heads,
            head_dim,
            rope_base,
            RoPELayout::Interleaved,
        )
    }

    /// Create a multi-head attention layer with explicit RoPE layout.
    #[allow(clippy::too_many_arguments)]
    pub fn with_rope_layout(
        q_proj: BitLinear,
        k_proj: BitLinear,
        v_proj: BitLinear,
        o_proj: BitLinear,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        rope_base: f32,
        rope_layout: RoPELayout,
    ) -> Self {
        assert!(
            n_heads > 0 && n_kv_heads > 0,
            "head counts must be positive"
        );
        assert!(
            n_heads.is_multiple_of(n_kv_heads),
            "n_heads ({n_heads}) must be divisible by n_kv_heads ({n_kv_heads})"
        );

        let q_dim = n_heads * head_dim;
        let kv_dim = n_kv_heads * head_dim;
        assert_eq!(
            q_proj.out_features(),
            q_dim,
            "q_proj output must be n_heads * head_dim"
        );
        assert_eq!(
            k_proj.out_features(),
            kv_dim,
            "k_proj output must be n_kv_heads * head_dim"
        );
        assert_eq!(
            v_proj.out_features(),
            kv_dim,
            "v_proj output must be n_kv_heads * head_dim"
        );
        assert_eq!(
            o_proj.in_features(),
            q_dim,
            "o_proj input must be n_heads * head_dim"
        );
        assert_eq!(
            q_proj.in_features(),
            o_proj.out_features(),
            "q_proj input and o_proj output must both be embed_dim"
        );

        let rope = RoPE::with_layout(head_dim, rope_base, rope_layout);

        Self {
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            rope,
            q_norm: None,
            k_norm: None,
            o_sub_norm: None,
            n_heads,
            n_kv_heads,
            head_dim,
        }
    }

    /// Set the compute backend for all four ternary projections.
    pub fn set_backend(&mut self, backend: std::sync::Arc<dyn crate::compute::ComputeBackend>) {
        self.q_proj.set_backend(backend.clone());
        self.k_proj.set_backend(backend.clone());
        self.v_proj.set_backend(backend.clone());
        self.o_proj.set_backend(backend);
    }

    /// Borrow the active compute backend configured on `q_proj`, if any.
    pub(crate) fn configured_backend(
        &self,
    ) -> Option<std::sync::Arc<dyn crate::compute::ComputeBackend>> {
        self.q_proj.configured_backend()
    }

    /// Set the sub-normalization applied before the O projection (BitNet b1.58).
    pub fn set_o_sub_norm(&mut self, norm: RmsNorm) {
        self.o_sub_norm = Some(norm);
    }

    /// Override the rotary position embedding table (e.g. with YaRN frequency interpolation and `mscale`).
    pub fn set_rope(&mut self, rope: RoPE) {
        assert_eq!(
            rope.dim(),
            self.head_dim,
            "RoPE dim ({}) must match head_dim ({})",
            rope.dim(),
            self.head_dim
        );
        self.rope = rope;
    }

    /// Set optional per-head query/key RMSNorm layers applied after Q/K projection and before RoPE (Qwen3).
    pub fn set_qk_norms(&mut self, q_norm: Option<RmsNorm>, k_norm: Option<RmsNorm>) {
        if let Some(ref qn) = q_norm {
            assert_eq!(
                qn.dim(),
                self.head_dim,
                "q_norm dim ({}) must match head_dim ({})",
                qn.dim(),
                self.head_dim
            );
        }
        if let Some(ref kn) = k_norm {
            assert_eq!(
                kn.dim(),
                self.head_dim,
                "k_norm dim ({}) must match head_dim ({})",
                kn.dim(),
                self.head_dim
            );
        }
        self.q_norm = q_norm;
        self.k_norm = k_norm;
    }

    /// Embedding dimension (input/output size).
    #[inline]
    pub fn embed_dim(&self) -> usize {
        self.q_proj.in_features()
    }

    /// Number of query heads.
    #[inline]
    pub fn n_heads(&self) -> usize {
        self.n_heads
    }

    /// Number of KV heads.
    #[inline]
    pub fn n_kv_heads(&self) -> usize {
        self.n_kv_heads
    }

    /// Dimension per head.
    #[inline]
    pub fn head_dim(&self) -> usize {
        self.head_dim
    }

    #[cfg(feature = "gpu")]
    pub(crate) fn projections(&self) -> (&BitLinear, &BitLinear, &BitLinear, &BitLinear) {
        (&self.q_proj, &self.k_proj, &self.v_proj, &self.o_proj)
    }

    #[cfg(feature = "gpu")]
    pub(crate) fn o_sub_norm(&self) -> Option<&RmsNorm> {
        self.o_sub_norm.as_ref()
    }

    #[cfg(feature = "gpu")]
    pub(crate) fn qk_norms(&self) -> (Option<&RmsNorm>, Option<&RmsNorm>) {
        (self.q_norm.as_ref(), self.k_norm.as_ref())
    }

    #[cfg(feature = "gpu")]
    pub(crate) fn rope(&self) -> &RoPE {
        &self.rope
    }

    /// Apply optional per-head Q and K RMSNorm in-place across all `[head_dim]` slices.
    #[inline]
    fn apply_qk_norms(&self, q_slice: &mut [f32], k_slice: &mut [f32]) {
        if let Some(ref qn) = self.q_norm {
            for head_vec in q_slice.chunks_exact_mut(self.head_dim) {
                qn.forward_in_place(head_vec);
            }
        }
        if let Some(ref kn) = self.k_norm {
            for head_vec in k_slice.chunks_exact_mut(self.head_dim) {
                kn.forward_in_place(head_vec);
            }
        }
    }

    /// Number of Q heads per KV head group.
    #[inline]
    fn heads_per_group(&self) -> usize {
        self.n_heads / self.n_kv_heads
    }

    /// Zero-allocation single-token decode pass (`seq_len == 1`) with KV cache.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_decode_into(
        &self,
        input: &[f32],
        cache: &mut KvCache,
        q_i8: &mut [i8],
        qkv_buf: &mut [f32],
        attn_heads: &mut [f32],
        scores_buf: &mut [f32],
        output: &mut [f32],
    ) {
        let embed_dim = self.embed_dim();
        let q_dim = self.n_heads * self.head_dim;
        let kv_dim = self.n_kv_heads * self.head_dim;
        let pos = cache.len();

        debug_assert_eq!(input.len(), embed_dim);
        debug_assert_eq!(output.len(), embed_dim);

        // 1. Fused Q + K + V projection (single input quantization + single Rayon dispatch)
        let qkv_total = q_dim + 2 * kv_dim;
        let qkv = &mut qkv_buf[..qkv_total];
        BitLinear::forward_fused3_into(&self.q_proj, &self.k_proj, &self.v_proj, input, q_i8, qkv);

        let (q_slice, kv_slice) = qkv.split_at_mut(q_dim);
        let (k_slice, v_slice) = kv_slice.split_at_mut(kv_dim);

        // 2. Optional per-head QK-Norm (Qwen3), then RoPE on Q and K in-place
        self.apply_qk_norms(q_slice, k_slice);
        self.rope
            .apply_qk_in_place(q_slice, self.n_heads, k_slice, self.n_kv_heads, pos);

        // 3. Append RoPE'd K and V to cache
        cache.append(k_slice, v_slice);

        // 4. Causal GQA attention over cached sequence 0..total_seq
        let total_seq = cache.len();
        let heads_out = &mut attn_heads[..q_dim];
        let scale = 1.0 / (self.head_dim as f32).sqrt();
        let hpg = self.heads_per_group();

        if total_seq == 1 {
            // Only 1 position in cache → softmax weight is 1.0, output is V[0] directly
            for qh in 0..self.n_heads {
                let kv_h = qh / hpg;
                let v_vec = cache.value_at(0, kv_h);
                let dst = &mut heads_out[qh * self.head_dim..(qh + 1) * self.head_dim];
                dst.copy_from_slice(v_vec);
            }
        } else {
            let scores = &mut scores_buf[..total_seq];
            heads_out.fill(0.0);

            for qh in 0..self.n_heads {
                let kv_h = qh / hpg;
                let q_vec = &q_slice[qh * self.head_dim..(qh + 1) * self.head_dim];

                for (s, score_dst) in scores.iter_mut().enumerate() {
                    let k_vec = cache.key_at(s, kv_h);
                    *score_dst = dot_f32(q_vec, k_vec) * scale;
                }

                softmax_inplace(scores);

                let dst = &mut heads_out[qh * self.head_dim..(qh + 1) * self.head_dim];
                for (s, &weight) in scores.iter().enumerate() {
                    if weight > 0.0 {
                        let v_vec = cache.value_at(s, kv_h);
                        axpy_f32(weight, v_vec, dst);
                    }
                }
            }
        }

        // 5. Optional sub-norm in-place + output projection
        if let Some(ref norm) = self.o_sub_norm {
            norm.forward_in_place(heads_out);
        }
        self.o_proj.forward_into(heads_out, q_i8, output);
    }

    /// Forward pass over a sequence (non-cached).
    pub fn forward(&self, input: &[f32], seq_len: usize, start_pos: usize) -> Vec<f32> {
        let embed_dim = self.embed_dim();
        assert_eq!(input.len(), seq_len * embed_dim, "input shape mismatch");

        let q_dim = self.n_heads * self.head_dim;
        let kv_dim = self.n_kv_heads * self.head_dim;

        // 1. Quantize all tokens once, then run batched GEMM for Q, K, V
        let mut q_in = vec![0i8; seq_len * embed_dim];
        let mut in_scales = vec![0.0f32; seq_len];
        quantize_per_token_into(input, embed_dim, &mut q_in, &mut in_scales);

        let mut q_all = vec![0.0f32; seq_len * q_dim];
        let mut k_all = vec![0.0f32; seq_len * kv_dim];
        let mut v_all = vec![0.0f32; seq_len * kv_dim];

        self.q_proj
            .forward_prequantized_batch_into(&q_in, &in_scales, seq_len, &mut q_all);
        self.k_proj
            .forward_prequantized_batch_into(&q_in, &in_scales, seq_len, &mut k_all);
        self.v_proj
            .forward_prequantized_batch_into(&q_in, &in_scales, seq_len, &mut v_all);

        // 2. Optional per-head QK-Norm (Qwen3) + RoPE in-place per position
        for t in 0..seq_len {
            let pos = start_pos + t;
            let q_tok = &mut q_all[t * q_dim..(t + 1) * q_dim];
            let k_tok = &mut k_all[t * kv_dim..(t + 1) * kv_dim];
            self.apply_qk_norms(q_tok, k_tok);
            self.rope
                .apply_qk_in_place(q_tok, self.n_heads, k_tok, self.n_kv_heads, pos);
        }

        // 3. Causal attention across tokens
        let mut attn_concat = vec![0.0f32; seq_len * q_dim];
        let scale = 1.0 / (self.head_dim as f32).sqrt();
        let hpg = self.heads_per_group();
        let head_dim = self.head_dim;
        let n_heads = self.n_heads;

        let compute_token_attn = |t: usize, tok_out: &mut [f32]| {
            let attend_len = t + 1;
            let mut scores = vec![0.0f32; attend_len];
            let q_tok = &q_all[t * q_dim..(t + 1) * q_dim];

            for qh in 0..n_heads {
                let kv_h = qh / hpg;
                let q_vec = &q_tok[qh * head_dim..(qh + 1) * head_dim];
                let dst = &mut tok_out[qh * head_dim..(qh + 1) * head_dim];

                if attend_len == 1 {
                    let v_off = kv_h * head_dim;
                    dst.copy_from_slice(&v_all[v_off..v_off + head_dim]);
                    continue;
                }

                for (s, score_dst) in scores.iter_mut().enumerate() {
                    let k_off = s * kv_dim + kv_h * head_dim;
                    *score_dst = dot_f32(q_vec, &k_all[k_off..k_off + head_dim]) * scale;
                }
                softmax_inplace(&mut scores);

                for (s, &w) in scores.iter().enumerate() {
                    if w > 0.0 {
                        let v_off = s * kv_dim + kv_h * head_dim;
                        axpy_f32(w, &v_all[v_off..v_off + head_dim], dst);
                    }
                }
            }
        };

        if seq_len >= 4 {
            attn_concat
                .par_chunks_mut(q_dim)
                .enumerate()
                .for_each(|(t, tok_out)| compute_token_attn(t, tok_out));
        } else {
            for t in 0..seq_len {
                compute_token_attn(t, &mut attn_concat[t * q_dim..(t + 1) * q_dim]);
            }
        }

        // 4. Optional sub-norm in-place + batched O projection
        if let Some(ref norm) = self.o_sub_norm {
            for t in 0..seq_len {
                norm.forward_in_place(&mut attn_concat[t * q_dim..(t + 1) * q_dim]);
            }
        }

        let mut q_o = vec![0i8; seq_len * q_dim];
        let mut o_scales = vec![0.0f32; seq_len];
        let mut final_output = vec![0.0f32; seq_len * embed_dim];
        self.o_proj.forward_batch_into(
            &attn_concat,
            seq_len,
            &mut q_o,
            &mut o_scales,
            &mut final_output,
        );

        final_output
    }

    /// Forward pass with KV cache for incremental generation and batched prompt prefill.
    pub fn forward_cached(&self, input: &[f32], seq_len: usize, cache: &mut KvCache) -> Vec<f32> {
        let embed_dim = self.embed_dim();
        assert_eq!(input.len(), seq_len * embed_dim, "input shape mismatch");

        let q_dim = self.n_heads * self.head_dim;
        let kv_dim = self.n_kv_heads * self.head_dim;

        if seq_len == 1 {
            let mut q_i8 = vec![0i8; embed_dim.max(q_dim)];
            let mut qkv_buf = vec![0.0f32; q_dim + 2 * kv_dim];
            let mut attn_heads = vec![0.0f32; q_dim];
            let mut scores = vec![0.0f32; cache.len() + 1];
            let mut out = vec![0.0f32; embed_dim];
            self.forward_decode_into(
                input,
                cache,
                &mut q_i8,
                &mut qkv_buf,
                &mut attn_heads,
                &mut scores,
                &mut out,
            );
            return out;
        }

        let start_pos = cache.len();

        // 1. Batched prefill: quantize input once, stream Q, K, V weights once each via GEMM
        let mut q_in = vec![0i8; seq_len * embed_dim];
        let mut in_scales = vec![0.0f32; seq_len];
        quantize_per_token_into(input, embed_dim, &mut q_in, &mut in_scales);

        let mut q_all = vec![0.0f32; seq_len * q_dim];
        let mut k_new = vec![0.0f32; seq_len * kv_dim];
        let mut v_new = vec![0.0f32; seq_len * kv_dim];

        self.q_proj
            .forward_prequantized_batch_into(&q_in, &in_scales, seq_len, &mut q_all);
        self.k_proj
            .forward_prequantized_batch_into(&q_in, &in_scales, seq_len, &mut k_new);
        self.v_proj
            .forward_prequantized_batch_into(&q_in, &in_scales, seq_len, &mut v_new);

        // 2. Optional per-head QK-Norm (Qwen3) + RoPE on Q and new K in-place
        for t in 0..seq_len {
            let pos = start_pos + t;
            let q_tok = &mut q_all[t * q_dim..(t + 1) * q_dim];
            let k_tok = &mut k_new[t * kv_dim..(t + 1) * kv_dim];
            self.apply_qk_norms(q_tok, k_tok);
            self.rope
                .apply_qk_in_place(q_tok, self.n_heads, k_tok, self.n_kv_heads, pos);
        }

        // 3. Append new K/V to cache
        cache.append(&k_new, &v_new);

        // 4. Causal GQA attention over full cached K/V
        let total_seq = cache.len();
        let mut attn_concat = vec![0.0f32; seq_len * q_dim];
        let scale = 1.0 / (self.head_dim as f32).sqrt();
        let hpg = self.heads_per_group();
        let head_dim = self.head_dim;
        let n_heads = self.n_heads;

        let compute_cached_token = |t: usize, tok_out: &mut [f32]| {
            let abs_pos = start_pos + t;
            let attend_len = (abs_pos + 1).min(total_seq);
            let mut scores = vec![0.0f32; attend_len];
            let q_tok = &q_all[t * q_dim..(t + 1) * q_dim];

            for qh in 0..n_heads {
                let kv_h = qh / hpg;
                let q_vec = &q_tok[qh * head_dim..(qh + 1) * head_dim];
                let dst = &mut tok_out[qh * head_dim..(qh + 1) * head_dim];

                if attend_len == 1 {
                    dst.copy_from_slice(cache.value_at(0, kv_h));
                    continue;
                }

                for (s, score_dst) in scores.iter_mut().enumerate() {
                    *score_dst = dot_f32(q_vec, cache.key_at(s, kv_h)) * scale;
                }
                softmax_inplace(&mut scores);

                for (s, &w) in scores.iter().enumerate() {
                    if w > 0.0 {
                        axpy_f32(w, cache.value_at(s, kv_h), dst);
                    }
                }
            }
        };

        if seq_len >= 4 {
            attn_concat
                .par_chunks_mut(q_dim)
                .enumerate()
                .for_each(|(t, tok_out)| compute_cached_token(t, tok_out));
        } else {
            for t in 0..seq_len {
                compute_cached_token(t, &mut attn_concat[t * q_dim..(t + 1) * q_dim]);
            }
        }

        // 5. Optional sub-norm in-place + batched O projection
        if let Some(ref norm) = self.o_sub_norm {
            for t in 0..seq_len {
                norm.forward_in_place(&mut attn_concat[t * q_dim..(t + 1) * q_dim]);
            }
        }

        let mut q_o = vec![0i8; seq_len * q_dim];
        let mut o_scales = vec![0.0f32; seq_len];
        let mut final_output = vec![0.0f32; seq_len * embed_dim];
        self.o_proj.forward_batch_into(
            &attn_concat,
            seq_len,
            &mut q_o,
            &mut o_scales,
            &mut final_output,
        );

        final_output
    }
}

impl std::fmt::Debug for MultiHeadAttention {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "MultiHeadAttention(embed={}, heads={}, kv_heads={}, head_dim={})",
            self.embed_dim(),
            self.n_heads,
            self.n_kv_heads,
            self.head_dim,
        )
    }
}

// ---------------------------------------------------------------------------
// SIMD float helpers (Q·K dot product, V weighted sum, Softmax)
// ---------------------------------------------------------------------------

#[inline]
fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    #[cfg(target_arch = "x86_64")]
    if a.len() >= 16
        && std::arch::is_x86_feature_detected!("avx2")
        && std::arch::is_x86_feature_detected!("fma")
    {
        // SAFETY: AVX2+FMA checked above; lengths match.
        return unsafe { dot_f32_avx2(a, b) };
    }
    a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn dot_f32_avx2(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let n = a.len();
    let ap = a.as_ptr();
    let bp = b.as_ptr();
    let mut s0 = _mm256_setzero_ps();
    let mut s1 = _mm256_setzero_ps();
    let mut i = 0usize;

    while i + 16 <= n {
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(ap.add(i)), _mm256_loadu_ps(bp.add(i)), s0);
        s1 = _mm256_fmadd_ps(
            _mm256_loadu_ps(ap.add(i + 8)),
            _mm256_loadu_ps(bp.add(i + 8)),
            s1,
        );
        i += 16;
    }
    let mut s = _mm256_add_ps(s0, s1);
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
    let mut total = _mm_cvtss_f32(_mm_add_ss(sum64, shuf2));
    while i < n {
        total += *ap.add(i) * *bp.add(i);
        i += 1;
    }
    total
}

#[inline]
fn axpy_f32(alpha: f32, x: &[f32], y: &mut [f32]) {
    debug_assert_eq!(x.len(), y.len());
    #[cfg(target_arch = "x86_64")]
    if x.len() >= 16
        && std::arch::is_x86_feature_detected!("avx2")
        && std::arch::is_x86_feature_detected!("fma")
    {
        // SAFETY: AVX2+FMA checked above; lengths match.
        unsafe { axpy_f32_avx2(alpha, x, y) };
        return;
    }
    for (dst, &src) in y.iter_mut().zip(x.iter()) {
        *dst += alpha * src;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn axpy_f32_avx2(alpha: f32, x: &[f32], y: &mut [f32]) {
    use std::arch::x86_64::*;
    let av = _mm256_set1_ps(alpha);
    let n = x.len();
    let xp = x.as_ptr();
    let yp = y.as_mut_ptr();
    let mut i = 0usize;
    while i + 16 <= n {
        let y0 = _mm256_loadu_ps(yp.add(i));
        let y1 = _mm256_loadu_ps(yp.add(i + 8));
        _mm256_storeu_ps(
            yp.add(i),
            _mm256_fmadd_ps(av, _mm256_loadu_ps(xp.add(i)), y0),
        );
        _mm256_storeu_ps(
            yp.add(i + 8),
            _mm256_fmadd_ps(av, _mm256_loadu_ps(xp.add(i + 8)), y1),
        );
        i += 16;
    }
    while i + 8 <= n {
        let y0 = _mm256_loadu_ps(yp.add(i));
        _mm256_storeu_ps(
            yp.add(i),
            _mm256_fmadd_ps(av, _mm256_loadu_ps(xp.add(i)), y0),
        );
        i += 8;
    }
    while i < n {
        *yp.add(i) += alpha * *xp.add(i);
        i += 1;
    }
}

/// In-place softmax with numerical stability (subtract max first).
fn softmax_inplace(values: &mut [f32]) {
    if values.is_empty() {
        return;
    }
    if values.len() == 1 {
        values[0] = 1.0;
        return;
    }

    let max_val = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0f32;
    for v in values.iter_mut() {
        *v = (*v - max_val).exp();
        sum += *v;
    }
    let inv_sum = 1.0 / sum;
    for v in values.iter_mut() {
        *v *= inv_sum;
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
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

    fn make_identity_proj(dim: usize) -> BitLinear {
        let mut weights = vec![0i8; dim * dim];
        for i in 0..dim {
            weights[i * dim + i] = 1;
        }
        make_bitlinear(&weights, dim, dim, 1.0)
    }

    fn make_test_mha(n_heads: usize, n_kv_heads: usize, head_dim: usize) -> MultiHeadAttention {
        let q_dim = n_heads * head_dim;
        let kv_dim = n_kv_heads * head_dim;
        let embed_dim = q_dim;

        let q_proj = make_identity_proj(embed_dim);
        let k_weights = {
            let mut w = vec![0i8; kv_dim * embed_dim];
            for i in 0..kv_dim.min(embed_dim) {
                w[i * embed_dim + i] = 1;
            }
            w
        };
        let k_proj = make_bitlinear(&k_weights, kv_dim, embed_dim, 1.0);
        let v_proj = make_bitlinear(&k_weights, kv_dim, embed_dim, 1.0);
        let o_proj = make_identity_proj(embed_dim);

        MultiHeadAttention::new(
            q_proj, k_proj, v_proj, o_proj, n_heads, n_kv_heads, head_dim, 10000.0,
        )
    }

    #[test]
    fn softmax_basic() {
        let mut v = vec![1.0, 2.0, 3.0];
        softmax_inplace(&mut v);
        let sum: f32 = v.iter().sum();
        assert!((sum - 1.0).abs() < 1e-6);
        assert!(v[0] < v[1]);
        assert!(v[1] < v[2]);
    }

    #[test]
    fn softmax_single() {
        let mut v = vec![42.0];
        softmax_inplace(&mut v);
        assert!((v[0] - 1.0).abs() < 1e-6);
    }

    #[test]
    fn softmax_empty() {
        let mut v: Vec<f32> = vec![];
        softmax_inplace(&mut v);
        assert!(v.is_empty());
    }

    #[test]
    fn softmax_equal_inputs() {
        let mut v = vec![1.0; 4];
        softmax_inplace(&mut v);
        for &val in &v {
            assert!((val - 0.25).abs() < 1e-6);
        }
    }

    #[test]
    fn softmax_numerical_stability() {
        let mut v = vec![1000.0, 1001.0, 1002.0];
        softmax_inplace(&mut v);
        let sum: f32 = v.iter().sum();
        assert!((sum - 1.0).abs() < 1e-5);
        assert!(v[2] > v[1]);
        assert!(v[1] > v[0]);
    }

    #[test]
    fn construction_mha() {
        let mha = make_test_mha(4, 4, 8);
        assert_eq!(mha.embed_dim(), 32);
        assert_eq!(mha.n_heads(), 4);
        assert_eq!(mha.n_kv_heads(), 4);
        assert_eq!(mha.head_dim(), 8);
    }

    #[test]
    fn construction_gqa() {
        let mha = make_test_mha(4, 2, 8);
        assert_eq!(mha.n_heads(), 4);
        assert_eq!(mha.n_kv_heads(), 2);
        assert_eq!(mha.heads_per_group(), 2);
    }

    #[test]
    #[should_panic(expected = "divisible")]
    fn gqa_indivisible_panics() {
        make_test_mha(5, 3, 8);
    }

    #[test]
    fn forward_output_shape() {
        let mha = make_test_mha(2, 2, 4);
        let embed_dim = mha.embed_dim();
        let input = vec![1.0f32; embed_dim];
        let output = mha.forward(&input, 1, 0);
        assert_eq!(output.len(), embed_dim);
    }

    #[test]
    fn forward_sequence_shape() {
        let mha = make_test_mha(2, 2, 4);
        let embed_dim = mha.embed_dim();
        let seq_len = 3;
        let input = vec![0.5f32; seq_len * embed_dim];
        let output = mha.forward(&input, seq_len, 0);
        assert_eq!(output.len(), seq_len * embed_dim);
    }

    #[test]
    fn forward_single_token_finite() {
        let mha = make_test_mha(2, 2, 4);
        let embed_dim = mha.embed_dim();
        let input = vec![1.0f32; embed_dim];
        let output = mha.forward(&input, 1, 0);
        for (i, &v) in output.iter().enumerate() {
            assert!(v.is_finite(), "output[{i}] is not finite: {v}");
        }
    }

    #[test]
    fn forward_gqa_output_shape() {
        let mha = make_test_mha(4, 2, 4);
        let embed_dim = mha.embed_dim();
        let input = vec![0.3f32; embed_dim];
        let output = mha.forward(&input, 1, 0);
        assert_eq!(output.len(), embed_dim);
        for (i, &v) in output.iter().enumerate() {
            assert!(v.is_finite(), "gqa output[{i}] not finite: {v}");
        }
    }

    #[test]
    fn causal_mask_first_token() {
        let mha = make_test_mha(2, 2, 4);
        let embed_dim = mha.embed_dim();
        let seq_len = 3;
        let mut input = vec![0.0f32; seq_len * embed_dim];
        for i in 0..embed_dim {
            input[i] = (i as f32 + 1.0) * 0.1;
        }
        let output = mha.forward(&input, seq_len, 0);
        let first_tok: &[f32] = &output[0..embed_dim];
        assert!(
            first_tok.iter().any(|&v| v.abs() > 1e-6),
            "first token output should be non-zero"
        );
    }

    #[test]
    fn different_inputs_different_output() {
        let mha = make_test_mha(2, 2, 4);
        let embed_dim = mha.embed_dim();

        let input_a: Vec<f32> = (0..embed_dim).map(|i| (i as f32 + 1.0) * 0.1).collect();
        let input_b: Vec<f32> = (0..embed_dim).map(|i| (i as f32 + 1.0) * -0.2).collect();

        let out_a = mha.forward(&input_a, 1, 0);
        let out_b = mha.forward(&input_b, 1, 0);

        assert!(
            out_a
                .iter()
                .zip(out_b.iter())
                .any(|(a, b)| (a - b).abs() > 1e-4),
            "different inputs should produce different outputs"
        );
    }

    #[test]
    fn debug_format() {
        let mha = make_test_mha(4, 2, 8);
        let debug = format!("{:?}", mha);
        assert!(debug.contains("MultiHeadAttention"));
        assert!(debug.contains("heads=4"));
        assert!(debug.contains("kv_heads=2"));
        assert!(debug.contains("head_dim=8"));
    }

    #[test]
    fn qk_norm_stateless_prefill_matches_cached_decode() {
        let mut mha = make_test_mha(4, 2, 8);
        let qn = RmsNorm::new((0..8).map(|i| 0.7 + 0.1 * i as f32).collect(), 1e-6);
        let kn = RmsNorm::new((0..8).map(|i| 1.3 - 0.08 * i as f32).collect(), 1e-6);
        mha.set_qk_norms(Some(qn), Some(kn));

        let embed_dim = mha.embed_dim();
        let seq: Vec<f32> = (0..3 * embed_dim)
            .map(|i| (((i * 23 + 7) % 101) as f32 - 50.0) * 0.05)
            .collect();

        let full = mha.forward(&seq, 3, 0);

        let mut cache = KvCache::new(2, 8, 16);
        let pre = mha.forward_cached(&seq[..2 * embed_dim], 2, &mut cache);
        let dec = mha.forward_cached(&seq[2 * embed_dim..], 1, &mut cache);

        for i in 0..2 * embed_dim {
            assert!(
                (full[i] - pre[i]).abs() < 1e-5,
                "prefill mismatch at {i}: {} vs {}",
                full[i],
                pre[i]
            );
        }
        for i in 0..embed_dim {
            assert!(
                (full[2 * embed_dim + i] - dec[i]).abs() < 1e-5,
                "decode mismatch at {i}: {} vs {}",
                full[2 * embed_dim + i],
                dec[i]
            );
        }
    }
}
