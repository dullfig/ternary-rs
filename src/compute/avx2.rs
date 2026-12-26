//! Multi-core AVX2 compute backend — 128-weight SIMD block kernel + 4-row tiling + Rayon.
//!
//! ## Fast-Path Algorithm (`Interleaved128`, all standard LLM matrices where `cols % 128 == 0`)
//!
//! Weights are stored in 32-byte blocks encoding 128 ternary values as unsigned 2-bit codes
//! `u ∈ {0, 1, 2}` where `w = u - 1 ∈ {-1, 0, +1}`:
//!   `(u - 1) · x = u · x - Σ x`
//!
//! 1. Precompute `input_sum = Σ_j x[j]` once for the activation vector `x` (~20 ns in AVX2).
//! 2. Tile 4 output rows simultaneously so each 128-byte activation chunk (`x0..x3`) is
//!    loaded into 4 YMM registers once and reused across 4 weight rows.
//! 3. For each row's 32-byte interleaved block (`1` YMM load = 128 weights):
//!    - Extract `u0..u3` via 16-bit right shifts (`6, 4, 2, 0`) + `& 0x03` (no `pshufb`,
//!      no `unpack`, no 128-bit lane crossings).
//!    - Multiply-accumulate `u * x` via `_mm256_maddubs_epi16` (safe across the entire
//!      `i8` range `[-128, 127]`, unlike `_mm256_sign_epi8`).
//!    - Accumulate in `i16` across up to 15 blocks (`1,920` columns) before widening to
//!      `i32` with a single `_mm256_madd_epi16`.
//! 4. Subtract `input_sum` and optionally convert directly to scaled `f32` in-register,
//!    parallelized across all CPU cores via Rayon.

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

use rayon::prelude::*;

use super::ComputeBackend;
use crate::ops::matmul::ternary_dot_i2s;
use crate::tensor::{TernaryTensor, INTERLEAVE_BYTES, INTERLEAVE_WIDTH};

/// Minimum packed weight size (16 KB) before engaging the Rayon thread pool.
const PARALLEL_THRESHOLD_BYTES: usize = 16 * 1024;

/// Maximum 128-column blocks accumulated in `i16` before flushing to `i32`.
/// Worst-case per block per `i16` lane: `4 * (2 * -128 + 2 * -128) = -2048`.
/// `15 * 2048 = 30,720 <= 32,767`, so `i16` never overflows.
const I16_FLUSH_BLOCKS: usize = 15;

/// Multi-core AVX2 SIMD backend.
#[derive(Debug, Clone, Copy)]
pub struct Avx2Backend;

impl ComputeBackend for Avx2Backend {
    fn name(&self) -> &str {
        "avx2"
    }

    fn ternary_matvec(&self, weights: &TernaryTensor, input: &[i8]) -> Vec<i32> {
        assert_eq!(weights.cols(), input.len(), "dimension mismatch");
        let mut output = vec![0i32; weights.rows()];
        // SAFETY: Avx2Backend is only constructed after verifying AVX2 support.
        unsafe { avx2_ternary_matvec_i32_into(weights, input, &mut output) };
        output
    }

    fn ternary_matvec_scaled_into(
        &self,
        weights: &TernaryTensor,
        input: &[i8],
        combined_scale: f32,
        output: &mut [f32],
    ) {
        assert_eq!(weights.cols(), input.len(), "input dimension mismatch");
        assert_eq!(weights.rows(), output.len(), "output dimension mismatch");
        // SAFETY: Avx2Backend is only constructed after verifying AVX2 support.
        unsafe { avx2_ternary_matvec_scaled_into(weights, input, combined_scale, output) };
    }

    fn ternary_matvec_fused_scaled(
        &self,
        input: &[i8],
        act_scale: f32,
        specs: &[(&TernaryTensor, f32)],
        output_concat: &mut [f32],
    ) {
        if specs.is_empty() {
            assert!(output_concat.is_empty());
            return;
        }
        // SAFETY: Avx2Backend is only constructed after verifying AVX2 support.
        unsafe {
            avx2_ternary_matvec_fused_scaled(input, act_scale, specs, output_concat);
        }
    }

    fn ternary_matmul_batch_scaled_into(
        &self,
        weights: &TernaryTensor,
        inputs_q: &[i8],
        act_scales: &[f32],
        weight_scale: f32,
        batch_size: usize,
        output: &mut [f32],
    ) {
        // SAFETY: Avx2Backend is only constructed after verifying AVX2 support.
        unsafe {
            avx2_ternary_matmul_batch_scaled_into(
                weights,
                inputs_q,
                act_scales,
                weight_scale,
                batch_size,
                output,
            );
        }
    }
}

/// Choose a 4-row-aligned Rayon chunk size that maximizes sequential prefetcher streams per core.
#[inline]
fn choose_row_chunk_size(total_rows: usize) -> usize {
    let threads = rayon::current_num_threads().max(1);
    let target_chunks = threads * 2;
    let raw = total_rows.div_ceil(target_chunks).max(16);
    raw.div_ceil(4) * 4
}

/// Fast AVX2 sum of signed `i8` slice into `i32`.
#[target_feature(enable = "avx2")]
#[inline]
pub(crate) unsafe fn sum_i8_avx2(input: &[i8]) -> i32 {
    let ones_u8 = _mm256_set1_epi8(1);
    let ones_16 = _mm256_set1_epi16(1);
    let mut acc32 = _mm256_setzero_si256();
    let n = input.len();
    let ptr = input.as_ptr();
    let mut i = 0usize;

    while i + 32 <= n {
        let v = _mm256_loadu_si256(ptr.add(i) as *const __m256i);
        let s16 = _mm256_maddubs_epi16(ones_u8, v);
        let s32 = _mm256_madd_epi16(s16, ones_16);
        acc32 = _mm256_add_epi32(acc32, s32);
        i += 32;
    }

    let mut total = hsum_epi32(acc32);
    while i < n {
        total += *ptr.add(i) as i32;
        i += 1;
    }
    total
}

/// Compute 4 output rows simultaneously on 128-weight SIMD-interleaved blocks.
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn dot_interleaved_4rows(
    r0_ptr: *const u8,
    r1_ptr: *const u8,
    r2_ptr: *const u8,
    r3_ptr: *const u8,
    x_ptr: *const i8,
    n_blocks: usize,
    input_sum: i32,
) -> [i32; 4] {
    let mask_03 = _mm256_set1_epi8(0x03);
    let ones_16 = _mm256_set1_epi16(1);

    let mut acc32_0 = _mm256_setzero_si256();
    let mut acc32_1 = _mm256_setzero_si256();
    let mut acc32_2 = _mm256_setzero_si256();
    let mut acc32_3 = _mm256_setzero_si256();

    let mut block = 0usize;
    while block < n_blocks {
        let chunk_end = (block + I16_FLUSH_BLOCKS).min(n_blocks);
        let mut acc16_0 = _mm256_setzero_si256();
        let mut acc16_1 = _mm256_setzero_si256();
        let mut acc16_2 = _mm256_setzero_si256();
        let mut acc16_3 = _mm256_setzero_si256();

        while block < chunk_end {
            let x_off = block * INTERLEAVE_WIDTH;
            let w_off = block * INTERLEAVE_BYTES;

            let x0 = _mm256_loadu_si256(x_ptr.add(x_off) as *const __m256i);
            let x1 = _mm256_loadu_si256(x_ptr.add(x_off + 32) as *const __m256i);
            let x2 = _mm256_loadu_si256(x_ptr.add(x_off + 64) as *const __m256i);
            let x3 = _mm256_loadu_si256(x_ptr.add(x_off + 96) as *const __m256i);

            macro_rules! accum_row {
                ($r_ptr:expr, $acc16:ident) => {{
                    let wb = _mm256_loadu_si256($r_ptr.add(w_off) as *const __m256i);
                    let u0 = _mm256_and_si256(_mm256_srli_epi16(wb, 6), mask_03);
                    let u1 = _mm256_and_si256(_mm256_srli_epi16(wb, 4), mask_03);
                    let u2 = _mm256_and_si256(_mm256_srli_epi16(wb, 2), mask_03);
                    let u3 = _mm256_and_si256(wb, mask_03);

                    let p0 = _mm256_maddubs_epi16(u0, x0);
                    let p1 = _mm256_maddubs_epi16(u1, x1);
                    let p2 = _mm256_maddubs_epi16(u2, x2);
                    let p3 = _mm256_maddubs_epi16(u3, x3);

                    let s01 = _mm256_add_epi16(p0, p1);
                    let s23 = _mm256_add_epi16(p2, p3);
                    $acc16 = _mm256_add_epi16($acc16, _mm256_add_epi16(s01, s23));
                }};
            }

            accum_row!(r0_ptr, acc16_0);
            accum_row!(r1_ptr, acc16_1);
            accum_row!(r2_ptr, acc16_2);
            accum_row!(r3_ptr, acc16_3);

            block += 1;
        }

        acc32_0 = _mm256_add_epi32(acc32_0, _mm256_madd_epi16(acc16_0, ones_16));
        acc32_1 = _mm256_add_epi32(acc32_1, _mm256_madd_epi16(acc16_1, ones_16));
        acc32_2 = _mm256_add_epi32(acc32_2, _mm256_madd_epi16(acc16_2, ones_16));
        acc32_3 = _mm256_add_epi32(acc32_3, _mm256_madd_epi16(acc16_3, ones_16));
    }

    [
        hsum_epi32(acc32_0) - input_sum,
        hsum_epi32(acc32_1) - input_sum,
        hsum_epi32(acc32_2) - input_sum,
        hsum_epi32(acc32_3) - input_sum,
    ]
}

/// Compute 1 output row on 128-weight SIMD-interleaved blocks.
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn dot_interleaved_1row(
    r_ptr: *const u8,
    x_ptr: *const i8,
    n_blocks: usize,
    input_sum: i32,
) -> i32 {
    let mask_03 = _mm256_set1_epi8(0x03);
    let ones_16 = _mm256_set1_epi16(1);
    let mut acc32 = _mm256_setzero_si256();
    let mut block = 0usize;

    while block < n_blocks {
        let chunk_end = (block + I16_FLUSH_BLOCKS).min(n_blocks);
        let mut acc16 = _mm256_setzero_si256();

        while block < chunk_end {
            let x_off = block * INTERLEAVE_WIDTH;
            let w_off = block * INTERLEAVE_BYTES;

            let x0 = _mm256_loadu_si256(x_ptr.add(x_off) as *const __m256i);
            let x1 = _mm256_loadu_si256(x_ptr.add(x_off + 32) as *const __m256i);
            let x2 = _mm256_loadu_si256(x_ptr.add(x_off + 64) as *const __m256i);
            let x3 = _mm256_loadu_si256(x_ptr.add(x_off + 96) as *const __m256i);

            let wb = _mm256_loadu_si256(r_ptr.add(w_off) as *const __m256i);
            let u0 = _mm256_and_si256(_mm256_srli_epi16(wb, 6), mask_03);
            let u1 = _mm256_and_si256(_mm256_srli_epi16(wb, 4), mask_03);
            let u2 = _mm256_and_si256(_mm256_srli_epi16(wb, 2), mask_03);
            let u3 = _mm256_and_si256(wb, mask_03);

            let p0 = _mm256_maddubs_epi16(u0, x0);
            let p1 = _mm256_maddubs_epi16(u1, x1);
            let p2 = _mm256_maddubs_epi16(u2, x2);
            let p3 = _mm256_maddubs_epi16(u3, x3);

            let s01 = _mm256_add_epi16(p0, p1);
            let s23 = _mm256_add_epi16(p2, p3);
            acc16 = _mm256_add_epi16(acc16, _mm256_add_epi16(s01, s23));

            block += 1;
        }

        acc32 = _mm256_add_epi32(acc32, _mm256_madd_epi16(acc16, ones_16));
    }

    hsum_epi32(acc32) - input_sum
}

/// Process a contiguous range of `row_count` interleaved rows into `i32` output.
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn compute_interleaved_rows_i32(
    packed_base: *const u8,
    start_row: usize,
    row_count: usize,
    n_blocks: usize,
    x_ptr: *const i8,
    input_sum: i32,
    out: &mut [i32],
) {
    let row_bytes = n_blocks * INTERLEAVE_BYTES;
    let mut r = 0usize;
    while r + 4 <= row_count {
        let base_r = start_row + r;
        let d = dot_interleaved_4rows(
            packed_base.add(base_r * row_bytes),
            packed_base.add((base_r + 1) * row_bytes),
            packed_base.add((base_r + 2) * row_bytes),
            packed_base.add((base_r + 3) * row_bytes),
            x_ptr,
            n_blocks,
            input_sum,
        );
        out[r] = d[0];
        out[r + 1] = d[1];
        out[r + 2] = d[2];
        out[r + 3] = d[3];
        r += 4;
    }
    while r < row_count {
        let base_r = start_row + r;
        out[r] = dot_interleaved_1row(
            packed_base.add(base_r * row_bytes),
            x_ptr,
            n_blocks,
            input_sum,
        );
        r += 1;
    }
}

/// Process a contiguous range of `row_count` interleaved rows directly into scaled `f32` output.
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn compute_interleaved_rows_scaled(
    packed_base: *const u8,
    start_row: usize,
    row_count: usize,
    n_blocks: usize,
    x_ptr: *const i8,
    input_sum: i32,
    combined_scale: f32,
    out: &mut [f32],
) {
    let row_bytes = n_blocks * INTERLEAVE_BYTES;
    let scale_v = _mm_set1_ps(combined_scale);
    let mut r = 0usize;
    while r + 4 <= row_count {
        let base_r = start_row + r;
        let d = dot_interleaved_4rows(
            packed_base.add(base_r * row_bytes),
            packed_base.add((base_r + 1) * row_bytes),
            packed_base.add((base_r + 2) * row_bytes),
            packed_base.add((base_r + 3) * row_bytes),
            x_ptr,
            n_blocks,
            input_sum,
        );
        let d_v = _mm_setr_epi32(d[0], d[1], d[2], d[3]);
        let f_v = _mm_mul_ps(_mm_cvtepi32_ps(d_v), scale_v);
        _mm_storeu_ps(out.as_mut_ptr().add(r), f_v);
        r += 4;
    }
    while r < row_count {
        let base_r = start_row + r;
        let d = dot_interleaved_1row(
            packed_base.add(base_r * row_bytes),
            x_ptr,
            n_blocks,
            input_sum,
        );
        out[r] = d as f32 * combined_scale;
        r += 1;
    }
}

/// SIMD unpack for non-128-aligned sequential tensors (`cols % 4 == 0`):
/// 8 packed bytes → 32 sign bytes via nibble lookup.
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn unpack_32_ternary_simd(packed_ptr: *const u8) -> __m256i {
    let lut_lo = _mm_setr_epi8(-1, 0, 1, 0, -1, 0, 1, 0, -1, 0, 1, 0, -1, 0, 1, 0);
    let lut_hi = _mm_setr_epi8(-1, -1, -1, -1, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0);

    let raw = _mm_loadl_epi64(packed_ptr as *const __m128i);
    let mask_0f = _mm_set1_epi8(0x0F);
    let lo_nib = _mm_and_si128(raw, mask_0f);
    let hi_nib = _mm_and_si128(_mm_srli_epi16(raw, 4), mask_0f);

    let w0 = _mm_shuffle_epi8(lut_lo, lo_nib);
    let w1 = _mm_shuffle_epi8(lut_hi, lo_nib);
    let w2 = _mm_shuffle_epi8(lut_lo, hi_nib);
    let w3 = _mm_shuffle_epi8(lut_hi, hi_nib);

    let pair01 = _mm_unpacklo_epi8(w0, w1);
    let pair23 = _mm_unpacklo_epi8(w2, w3);
    let quad_lo = _mm_unpacklo_epi16(pair01, pair23);
    let quad_hi = _mm_unpackhi_epi16(pair01, pair23);

    _mm256_set_m128i(quad_hi, quad_lo)
}

/// Sequential-layout row dot product (for `cols < 128 || cols % 128 != 0`).
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn dot_sequential_row(weights: &TernaryTensor, row: usize, input: &[i8]) -> i32 {
    let cols = weights.cols();
    if !cols.is_multiple_of(4) {
        // Sub-byte row alignment fallback
        return ternary_dot_i2s(weights, row, input, cols);
    }

    let bytes_per_row = cols / 4;
    let packed = weights.packed_data();
    let row_data = &packed[row * bytes_per_row..(row + 1) * bytes_per_row];

    let ones_u8 = _mm256_set1_epi8(1);
    let ones_16 = _mm256_set1_epi16(1);
    let one_i8 = _mm256_set1_epi8(1);

    let mut acc = _mm256_setzero_si256();
    let mut col = 0usize;
    let mut prefix_sum = 0i32;

    while col + 32 <= cols {
        // Map {-1, 0, +1} signs to unsigned {0, 1, 2} so maddubs handles input == -128 safely
        let signs_v = unpack_32_ternary_simd(row_data[col / 4..].as_ptr());
        let u_v = _mm256_add_epi8(signs_v, one_i8);
        let acts_v = _mm256_loadu_si256(input[col..].as_ptr() as *const __m256i);

        let sum_pairs = _mm256_maddubs_epi16(u_v, acts_v);
        let sum_quads = _mm256_madd_epi16(sum_pairs, ones_16);
        acc = _mm256_add_epi32(acc, sum_quads);

        let act_pairs = _mm256_maddubs_epi16(ones_u8, acts_v);
        let act_quads = _mm256_madd_epi16(act_pairs, ones_16);
        prefix_sum += hsum_epi32(act_quads);
        col += 32;
    }

    let mut row_acc = hsum_epi32(acc) - prefix_sum;

    while col < cols {
        let bits = (row_data[col / 4] >> ((col % 4) * 2)) & 0b11;
        let w: i32 = match bits {
            0b00 => -1,
            0b10 => 1,
            _ => 0,
        };
        row_acc += w * (input[col] as i32);
        col += 1;
    }

    row_acc
}

/// Multi-core AVX2 ternary matvec writing `i32` accumulators.
#[target_feature(enable = "avx2")]
unsafe fn avx2_ternary_matvec_i32_into(weights: &TernaryTensor, input: &[i8], output: &mut [i32]) {
    let rows = weights.rows();
    let cols = weights.cols();
    if rows == 0 || cols == 0 {
        output.fill(0);
        return;
    }

    if weights.is_interleaved_128() {
        let n_blocks = cols / INTERLEAVE_WIDTH;
        let input_sum = sum_i8_avx2(input);
        let packed = weights.packed_data();

        if weights.packed_len() >= PARALLEL_THRESHOLD_BYTES {
            let chunk_rows = choose_row_chunk_size(rows);
            output
                .par_chunks_mut(chunk_rows)
                .enumerate()
                .for_each(|(chunk_idx, out_chunk)| {
                    let start_row = chunk_idx * chunk_rows;
                    // SAFETY: AVX2 verified by caller.
                    unsafe {
                        compute_interleaved_rows_i32(
                            packed.as_ptr(),
                            start_row,
                            out_chunk.len(),
                            n_blocks,
                            input.as_ptr(),
                            input_sum,
                            out_chunk,
                        );
                    }
                });
        } else {
            compute_interleaved_rows_i32(
                packed.as_ptr(),
                0,
                rows,
                n_blocks,
                input.as_ptr(),
                input_sum,
                output,
            );
        }
    } else {
        for (row, dst) in output.iter_mut().enumerate() {
            *dst = dot_sequential_row(weights, row, input);
        }
    }
}

/// Multi-core AVX2 ternary matvec writing directly to scaled `f32` output (zero alloc).
#[target_feature(enable = "avx2")]
unsafe fn avx2_ternary_matvec_scaled_into(
    weights: &TernaryTensor,
    input: &[i8],
    combined_scale: f32,
    output: &mut [f32],
) {
    let rows = weights.rows();
    let cols = weights.cols();
    if rows == 0 || cols == 0 {
        output.fill(0.0);
        return;
    }

    if weights.is_interleaved_128() {
        let n_blocks = cols / INTERLEAVE_WIDTH;
        let input_sum = sum_i8_avx2(input);
        let packed = weights.packed_data();

        if weights.packed_len() >= PARALLEL_THRESHOLD_BYTES {
            let chunk_rows = choose_row_chunk_size(rows);
            output
                .par_chunks_mut(chunk_rows)
                .enumerate()
                .for_each(|(chunk_idx, out_chunk)| {
                    let start_row = chunk_idx * chunk_rows;
                    // SAFETY: AVX2 verified by caller.
                    unsafe {
                        compute_interleaved_rows_scaled(
                            packed.as_ptr(),
                            start_row,
                            out_chunk.len(),
                            n_blocks,
                            input.as_ptr(),
                            input_sum,
                            combined_scale,
                            out_chunk,
                        );
                    }
                });
        } else {
            compute_interleaved_rows_scaled(
                packed.as_ptr(),
                0,
                rows,
                n_blocks,
                input.as_ptr(),
                input_sum,
                combined_scale,
                output,
            );
        }
    } else {
        for (row, dst) in output.iter_mut().enumerate() {
            *dst = dot_sequential_row(weights, row, input) as f32 * combined_scale;
        }
    }
}

/// Single-dispatch fused multi-projection AVX2 kernel (for `Q+K+V` and `Gate+Up`).
#[target_feature(enable = "avx2")]
unsafe fn avx2_ternary_matvec_fused_scaled(
    input: &[i8],
    act_scale: f32,
    specs: &[(&TernaryTensor, f32)],
    output_concat: &mut [f32],
) {
    let cols = input.len();
    let mut total_rows = 0usize;
    let mut total_bytes = 0usize;
    let mut all_interleaved = true;

    for &(w, _) in specs {
        assert_eq!(w.cols(), cols, "fused projection input dimension mismatch");
        total_rows += w.rows();
        total_bytes += w.packed_len();
        all_interleaved &= w.is_interleaved_128();
    }
    assert_eq!(
        output_concat.len(),
        total_rows,
        "fused output dimension mismatch"
    );

    if total_rows == 0 || cols == 0 {
        output_concat.fill(0.0);
        return;
    }

    if !all_interleaved {
        let mut off = 0;
        for &(w, ws) in specs {
            let r = w.rows();
            avx2_ternary_matvec_scaled_into(
                w,
                input,
                act_scale * ws,
                &mut output_concat[off..off + r],
            );
            off += r;
        }
        return;
    }

    let n_blocks = cols / INTERLEAVE_WIDTH;
    let input_sum = sum_i8_avx2(input);

    if total_bytes >= PARALLEL_THRESHOLD_BYTES {
        let chunk_rows = choose_row_chunk_size(total_rows);
        output_concat
            .par_chunks_mut(chunk_rows)
            .enumerate()
            .for_each(|(chunk_idx, chunk)| {
                let global_start = chunk_idx * chunk_rows;
                let mut local_idx = 0usize;
                let mut global_r = global_start;
                let mut spec_idx = 0usize;
                let mut spec_row_base = 0usize;

                while spec_idx + 1 < specs.len()
                    && global_r >= spec_row_base + specs[spec_idx].0.rows()
                {
                    spec_row_base += specs[spec_idx].0.rows();
                    spec_idx += 1;
                }

                while local_idx < chunk.len() {
                    let (w, w_scale) = specs[spec_idx];
                    let w_rows = w.rows();
                    let row_in_w = global_r - spec_row_base;
                    let run = (w_rows - row_in_w).min(chunk.len() - local_idx);

                    // SAFETY: AVX2 verified by caller.
                    unsafe {
                        compute_interleaved_rows_scaled(
                            w.packed_data().as_ptr(),
                            row_in_w,
                            run,
                            n_blocks,
                            input.as_ptr(),
                            input_sum,
                            act_scale * w_scale,
                            &mut chunk[local_idx..local_idx + run],
                        );
                    }

                    local_idx += run;
                    global_r += run;
                    if row_in_w + run == w_rows {
                        spec_row_base += w_rows;
                        spec_idx += 1;
                    }
                }
            });
    } else {
        let mut off = 0;
        for &(w, ws) in specs {
            let r = w.rows();
            compute_interleaved_rows_scaled(
                w.packed_data().as_ptr(),
                0,
                r,
                n_blocks,
                input.as_ptr(),
                input_sum,
                act_scale * ws,
                &mut output_concat[off..off + r],
            );
            off += r;
        }
    }
}

/// L1-cache-tiled multi-core batched GEMM for prompt prefill: streams weights from DRAM once.
#[target_feature(enable = "avx2")]
unsafe fn avx2_ternary_matmul_batch_scaled_into(
    weights: &TernaryTensor,
    inputs_q: &[i8],
    act_scales: &[f32],
    weight_scale: f32,
    batch_size: usize,
    output: &mut [f32],
) {
    let rows = weights.rows();
    let cols = weights.cols();
    assert_eq!(inputs_q.len(), batch_size * cols);
    assert_eq!(act_scales.len(), batch_size);
    assert_eq!(output.len(), batch_size * rows);

    if batch_size == 0 || rows == 0 || cols == 0 {
        output.fill(0.0);
        return;
    }
    if batch_size == 1 {
        avx2_ternary_matvec_scaled_into(weights, inputs_q, act_scales[0] * weight_scale, output);
        return;
    }
    if !weights.is_interleaved_128() {
        for b in 0..batch_size {
            avx2_ternary_matvec_scaled_into(
                weights,
                &inputs_q[b * cols..(b + 1) * cols],
                act_scales[b] * weight_scale,
                &mut output[b * rows..(b + 1) * rows],
            );
        }
        return;
    }

    let n_blocks = cols / INTERLEAVE_WIDTH;
    let row_bytes = n_blocks * INTERLEAVE_BYTES;
    let packed = weights.packed_data();

    let mut input_sums = Vec::with_capacity(batch_size);
    let mut combined_scales = Vec::with_capacity(batch_size);
    for b in 0..batch_size {
        input_sums.push(sum_i8_avx2(&inputs_q[b * cols..(b + 1) * cols]));
        combined_scales.push(act_scales[b] * weight_scale);
    }

    // Compute in [rows, batch_size] order so each thread keeps its 4-row weight tile
    // (2.5–6.9 KB) resident in L1D cache across all tokens in the prompt batch.
    let mut row_major = vec![0.0f32; rows * batch_size];
    let chunk_rows = choose_row_chunk_size(rows);

    let run_tile = |start_row: usize, tile_rows: usize, dst: &mut [f32]| {
        let mut r = 0usize;
        while r + 4 <= tile_rows {
            let br = start_row + r;
            let r0 = unsafe { packed.as_ptr().add(br * row_bytes) };
            let r1 = unsafe { packed.as_ptr().add((br + 1) * row_bytes) };
            let r2 = unsafe { packed.as_ptr().add((br + 2) * row_bytes) };
            let r3 = unsafe { packed.as_ptr().add((br + 3) * row_bytes) };

            for b in 0..batch_size {
                let x_ptr = unsafe { inputs_q.as_ptr().add(b * cols) };
                let d = unsafe {
                    dot_interleaved_4rows(r0, r1, r2, r3, x_ptr, n_blocks, input_sums[b])
                };
                let s = combined_scales[b];
                dst[r * batch_size + b] = d[0] as f32 * s;
                dst[(r + 1) * batch_size + b] = d[1] as f32 * s;
                dst[(r + 2) * batch_size + b] = d[2] as f32 * s;
                dst[(r + 3) * batch_size + b] = d[3] as f32 * s;
            }
            r += 4;
        }
        while r < tile_rows {
            let br = start_row + r;
            let r_ptr = unsafe { packed.as_ptr().add(br * row_bytes) };
            for b in 0..batch_size {
                let x_ptr = unsafe { inputs_q.as_ptr().add(b * cols) };
                let d = unsafe { dot_interleaved_1row(r_ptr, x_ptr, n_blocks, input_sums[b]) };
                dst[r * batch_size + b] = d as f32 * combined_scales[b];
            }
            r += 1;
        }
    };

    if weights.packed_len() >= PARALLEL_THRESHOLD_BYTES {
        row_major
            .par_chunks_mut(chunk_rows * batch_size)
            .enumerate()
            .for_each(|(chunk_idx, dst_chunk)| {
                let start_row = chunk_idx * chunk_rows;
                let tile_rows = dst_chunk.len() / batch_size;
                run_tile(start_row, tile_rows, dst_chunk);
            });
    } else {
        run_tile(0, rows, &mut row_major);
    }

    // Transpose [rows, batch_size] -> [batch_size, rows]
    for b in 0..batch_size {
        let out_tok = &mut output[b * rows..(b + 1) * rows];
        for r in 0..rows {
            out_tok[r] = row_major[r * batch_size + b];
        }
    }
}

/// Horizontal sum of 8 packed i32 values in a `__m256i`.
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn hsum_epi32(v: __m256i) -> i32 {
    let hi = _mm256_extracti128_si256(v, 1);
    let lo = _mm256_castsi256_si128(v);
    let sum128 = _mm_add_epi32(lo, hi);
    let shuf = _mm_shuffle_epi32(sum128, 0b_01_00_11_10);
    let sum64 = _mm_add_epi32(sum128, shuf);
    let shuf2 = _mm_shuffle_epi32(sum64, 0b_00_01_00_01);
    let sum32 = _mm_add_epi32(sum64, shuf2);
    _mm_cvtsi128_si32(sum32)
}

/// Scalar fallback unpack for testing/verification.
#[cfg(test)]
fn unpack_32_ternary_scalar(packed: &[u8]) -> [i8; 32] {
    let mut signs = [0i8; 32];
    for (byte_i, &byte) in packed.iter().enumerate().take(8) {
        for slot in 0..4 {
            let bits = (byte >> (slot * 2)) & 0b11;
            signs[byte_i * 4 + slot] = match bits {
                0b00 => -1,
                0b10 => 1,
                _ => 0,
            };
        }
    }
    signs
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tensor::{Ternary, TernaryTensor};

    fn weights_from_i8(values: &[i8], rows: usize, cols: usize) -> TernaryTensor {
        let ternary: Vec<Ternary> = values
            .iter()
            .map(|&v| match v {
                -1 => Ternary::Neg,
                0 => Ternary::Zero,
                1 => Ternary::Pos,
                _ => panic!("not ternary"),
            })
            .collect();
        TernaryTensor::pack(&ternary, rows, cols)
    }

    #[test]
    fn unpack_scalar_roundtrip() {
        let mut packed = [0u8; 8];
        packed[0] = 0b01_10_01_00;
        let signs = unpack_32_ternary_scalar(&packed);
        assert_eq!(signs[0], -1);
        assert_eq!(signs[1], 0);
        assert_eq!(signs[2], 1);
        assert_eq!(signs[3], 0);
        for (i, &s) in signs.iter().enumerate().skip(4) {
            assert_eq!(s, -1, "slot {i} should be -1 for 0b00 encoding");
        }
    }

    #[test]
    fn unpack_simd_matches_scalar() {
        if !std::arch::is_x86_feature_detected!("avx2") {
            return;
        }
        for test_byte in 0..=255u8 {
            let mut packed = [0u8; 8];
            packed[0] = test_byte;
            let scalar = unpack_32_ternary_scalar(&packed);
            let simd = unsafe {
                let v = unpack_32_ternary_simd(packed.as_ptr());
                let mut out = [0i8; 32];
                _mm256_storeu_si256(out.as_mut_ptr() as *mut __m256i, v);
                out
            };
            assert_eq!(&scalar[..4], &simd[..4]);
        }
        for pattern in [0x00u8, 0x55, 0xAA, 0xFF, 0x24, 0x93, 0xDB, 0x6E] {
            let packed = [pattern; 8];
            let scalar = unpack_32_ternary_scalar(&packed);
            let simd = unsafe {
                let v = unpack_32_ternary_simd(packed.as_ptr());
                let mut out = [0i8; 32];
                _mm256_storeu_si256(out.as_mut_ptr() as *mut __m256i, v);
                out
            };
            assert_eq!(scalar, simd, "mismatch for pattern {pattern:#04x}");
        }
    }

    #[test]
    fn avx2_matches_scalar() {
        if !std::arch::is_x86_feature_detected!("avx2") {
            return;
        }

        let backend_avx2 = Avx2Backend;
        let backend_scalar = super::super::scalar::ScalarBackend;

        // Tests sub-byte cols (33, 35), sequential SIMD cols (32, 64, 100),
        // interleaved cols (128, 256, 2560), and parallel multi-row sizes, including -128!
        for (rows, cols) in [
            (4, 32),
            (5, 33),
            (7, 35),
            (4, 64),
            (4, 100),
            (7, 128),
            (9, 256),
            (131, 2560),
        ] {
            let n = rows * cols;
            let values: Vec<i8> = (0..n)
                .map(|i| match (i * 11 + 3) % 3 {
                    0 => -1,
                    1 => 0,
                    _ => 1,
                })
                .collect();
            let w = weights_from_i8(&values, rows, cols);

            let input: Vec<i8> = (0..cols)
                .map(|i| ((i * 17) % 256) as i32 - 128)
                .map(|v| v as i8)
                .collect();

            let y_scalar = backend_scalar.ternary_matvec(&w, &input);
            let y_avx2 = backend_avx2.ternary_matvec(&w, &input);

            assert_eq!(y_scalar, y_avx2, "mismatch at ({rows}×{cols})");
        }
    }

    #[test]
    fn avx2_fused_and_batched_match_scalar() {
        if !std::arch::is_x86_feature_detected!("avx2") {
            return;
        }
        let cols = 256;
        let w0_vals: Vec<i8> = (0..130 * cols).map(|i| (i % 3) as i8 - 1).collect();
        let w1_vals: Vec<i8> = (0..66 * cols).map(|i| ((i + 1) % 3) as i8 - 1).collect();
        let w0 = weights_from_i8(&w0_vals, 130, cols);
        let w1 = weights_from_i8(&w1_vals, 66, cols);

        let batch = 5;
        let inputs_q: Vec<i8> = (0..batch * cols)
            .map(|i| ((i * 13 + 7) % 254) as i32 - 127)
            .map(|v| v as i8)
            .collect();
        let scales = vec![0.01f32, 0.02, 0.03, 0.04, 0.05];

        // Fused check
        let mut fused_out = vec![0.0f32; 130 + 66];
        let mut ref_fused = vec![0.0f32; 130 + 66];
        Avx2Backend.ternary_matvec_fused_scaled(
            &inputs_q[..cols],
            scales[0],
            &[(&w0, 0.5), (&w1, 0.25)],
            &mut fused_out,
        );
        super::super::scalar::ScalarBackend.ternary_matvec_fused_scaled(
            &inputs_q[..cols],
            scales[0],
            &[(&w0, 0.5), (&w1, 0.25)],
            &mut ref_fused,
        );
        for (a, b) in fused_out.iter().zip(ref_fused.iter()) {
            assert!((a - b).abs() < 1e-5, "fused mismatch: {a} vs {b}");
        }

        // Batched check
        let mut batch_out = vec![0.0f32; batch * 130];
        let mut ref_batch = vec![0.0f32; batch * 130];
        Avx2Backend.ternary_matmul_batch_scaled_into(
            &w0,
            &inputs_q,
            &scales,
            0.5,
            batch,
            &mut batch_out,
        );
        super::super::scalar::ScalarBackend.ternary_matmul_batch_scaled_into(
            &w0,
            &inputs_q,
            &scales,
            0.5,
            batch,
            &mut ref_batch,
        );
        for (a, b) in batch_out.iter().zip(ref_batch.iter()) {
            assert!((a - b).abs() < 1e-5, "batch mismatch: {a} vs {b}");
        }
    }

    #[test]
    fn avx2_identity_2x2() {
        if !std::arch::is_x86_feature_detected!("avx2") {
            return;
        }
        let mut values = vec![0i8; 2 * 32];
        values[0] = 1;
        values[33] = 1;
        let w = weights_from_i8(&values, 2, 32);

        let mut input = vec![0i8; 32];
        input[0] = 42;
        input[1] = -17;

        let y = Avx2Backend.ternary_matvec(&w, &input);
        assert_eq!(y[0], 42);
        assert_eq!(y[1], -17);
    }

    #[test]
    fn avx2_all_negative_weights() {
        if !std::arch::is_x86_feature_detected!("avx2") {
            return;
        }
        let cols = 64;
        let values = vec![-1i8; cols];
        let w = weights_from_i8(&values, 1, cols);
        let input: Vec<i8> = (0..cols).map(|i| (i + 1) as i8).collect();

        let y = Avx2Backend.ternary_matvec(&w, &input);
        let expected: i32 = -(1..=cols as i32).sum::<i32>();
        assert_eq!(y[0], expected);
    }

    #[test]
    fn avx2_real_model_dims() {
        if !std::arch::is_x86_feature_detected!("avx2") {
            return;
        }
        let cols = 2560;
        let rows = 8;
        let n = rows * cols;
        let values: Vec<i8> = (0..n)
            .map(|i| match i % 7 {
                0 | 1 | 2 => 1,
                3 | 4 => -1,
                _ => 0,
            })
            .collect();
        let w = weights_from_i8(&values, rows, cols);
        let input: Vec<i8> = (0..cols)
            .map(|i| (((i * 7 + 3) % 254) as i32 - 127).clamp(-127, 127) as i8)
            .collect();

        let y_scalar = super::super::scalar::ScalarBackend.ternary_matvec(&w, &input);
        let y_avx2 = Avx2Backend.ternary_matvec(&w, &input);
        assert_eq!(y_scalar, y_avx2);
    }
}
