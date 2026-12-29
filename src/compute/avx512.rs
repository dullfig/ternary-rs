//! Multi-core AVX-512 compute backend (`avx512f` + `avx512bw`) — 256-weight ZMM pair kernel + 4-row tiling + Rayon.
//!
//! ## Fast-Path Algorithm (`Interleaved128`, all standard LLM matrices where `cols % 128 == 0`)
//!
//! Processes **two consecutive 128-weight interleaved blocks (`256` weights = `64` packed bytes)**
//! per ZMM load across **4 output rows simultaneously**:
//!
//! 1. Precompute `input_sum = Σ_j x[j]` once for the activation vector `x`.
//! 2. Load 256 bytes of activations (`2` blocks × `128` `i8`s) into four 512-bit ZMM registers
//!    (`x_g0..x_g3`, pairing group `g` of block `b` in the low 256 bits with group `g` of block
//!    `b + 1` in the high 256 bits) once per 4 weight rows.
//! 3. For each of the 4 rows, a single 64-byte `_mm512_loadu_si512` loads 256 packed 2-bit codes
//!    `u ∈ {0, 1, 2}` (`w = u - 1 ∈ {-1, 0, +1}`), extracts `u0..u3` via 16-bit logical shifts
//!    (`6, 4, 2, 0`) + `& 0x03`, and accumulates `u * x` via `_mm512_maddubs_epi16` (64 MACs per
//!    instruction, safe across the full `[-128, 127]` `i8` input range).
//! 4. Accumulates up to `I16_FLUSH_PAIR_STEPS = 15` block-pairs (`30` blocks = `3,840` columns;
//!    worst-case per `i16` lane `15 * 2048 = 30,720 <= 32,767`) in `i16` before widening to `i32`
//!    with `_mm512_madd_epi16`, handling any odd trailing 128-weight block via 256-bit YMM.

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

use rayon::prelude::*;

use super::avx2::Avx2Backend;
use super::ComputeBackend;
use crate::tensor::{TernaryTensor, INTERLEAVE_BYTES, INTERLEAVE_WIDTH};

/// Minimum packed weight size (16 KB) before engaging the Rayon thread pool.
const PARALLEL_THRESHOLD_BYTES: usize = 16 * 1024;

/// Maximum 2-block (256-column) steps accumulated in `i16` before flushing to `i32`.
/// Each ZMM `i16` lane sums `4 groups * 2 lanes = 8` products per 2-block step.
/// Worst-case per `i16` lane per step (`u = 2, x = -128`): `8 * -256 = -2048`.
/// `15 * 2048 = 30,720 <= 32,767`, so `i16` never overflows across `[-128, 127]`.
const I16_FLUSH_PAIR_STEPS: usize = 15;

/// Multi-core AVX-512 (`avx512f` + `avx512bw`) SIMD backend.
#[derive(Debug, Clone, Copy)]
pub struct Avx512Backend;

impl Avx512Backend {
    /// Whether the current x86_64 CPU supports both `avx512f` and `avx512bw` at runtime.
    #[inline]
    pub fn is_supported() -> bool {
        #[cfg(target_arch = "x86_64")]
        {
            std::arch::is_x86_feature_detected!("avx512f")
                && std::arch::is_x86_feature_detected!("avx512bw")
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            false
        }
    }
}

impl ComputeBackend for Avx512Backend {
    fn name(&self) -> &str {
        "avx512"
    }

    fn ternary_matvec(&self, weights: &TernaryTensor, input: &[i8]) -> Vec<i32> {
        assert_eq!(weights.cols(), input.len(), "dimension mismatch");
        assert!(
            Self::is_supported(),
            "Avx512Backend invoked on CPU without avx512f+avx512bw"
        );
        if !weights.is_interleaved_128() {
            return Avx2Backend.ternary_matvec(weights, input);
        }
        let mut output = vec![0i32; weights.rows()];
        // SAFETY: `Self::is_supported()` verified `avx512f` and `avx512bw` above.
        unsafe { avx512_ternary_matvec_i32_into(weights, input, &mut output) };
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
        assert!(
            Self::is_supported(),
            "Avx512Backend invoked on CPU without avx512f+avx512bw"
        );
        if !weights.is_interleaved_128() || weights.has_block_scales() {
            Avx2Backend.ternary_matvec_scaled_into(weights, input, combined_scale, output);
            return;
        }
        // SAFETY: `Self::is_supported()` verified `avx512f` and `avx512bw` above.
        unsafe { avx512_ternary_matvec_scaled_into(weights, input, combined_scale, output) };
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
        assert!(
            Self::is_supported(),
            "Avx512Backend invoked on CPU without avx512f+avx512bw"
        );
        // SAFETY: `Self::is_supported()` verified `avx512f` and `avx512bw` above.
        unsafe {
            avx512_ternary_matvec_fused_scaled(input, act_scale, specs, output_concat);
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
        assert!(
            Self::is_supported(),
            "Avx512Backend invoked on CPU without avx512f+avx512bw"
        );
        if !weights.is_interleaved_128() || weights.has_block_scales() {
            Avx2Backend.ternary_matmul_batch_scaled_into(
                weights,
                inputs_q,
                act_scales,
                weight_scale,
                batch_size,
                output,
            );
            return;
        }
        // SAFETY: `Self::is_supported()` verified `avx512f` and `avx512bw` above.
        unsafe {
            avx512_ternary_matmul_batch_scaled_into(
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

#[inline]
fn choose_row_chunk_size(total_rows: usize) -> usize {
    let threads = rayon::current_num_threads().max(1);
    let target_chunks = threads * 2;
    let raw = total_rows.div_ceil(target_chunks).max(16);
    raw.div_ceil(4) * 4
}

/// Fast AVX-512 sum of signed `i8` slice into `i32`.
#[target_feature(enable = "avx512f,avx512bw")]
#[inline]
unsafe fn sum_i8_avx512(input: &[i8]) -> i32 {
    let ones_u8 = _mm512_set1_epi8(1);
    let ones_16 = _mm512_set1_epi16(1);
    let mut acc32 = _mm512_setzero_si512();
    let n = input.len();
    let ptr = input.as_ptr();
    let mut i = 0usize;

    while i + 64 <= n {
        let v = _mm512_loadu_si512(ptr.add(i) as *const _);
        let s16 = _mm512_maddubs_epi16(ones_u8, v);
        let s32 = _mm512_madd_epi16(s16, ones_16);
        acc32 = _mm512_add_epi32(acc32, s32);
        i += 64;
    }

    let mut total = _mm512_reduce_add_epi32(acc32);
    while i < n {
        total += *ptr.add(i) as i32;
        i += 1;
    }
    total
}

/// Combine two 256-bit YMM vectors into one 512-bit ZMM vector `[lo | hi]`.
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn combine_m256i(lo: __m256i, hi: __m256i) -> __m512i {
    _mm512_inserti64x4::<1>(_mm512_castsi256_si512(lo), hi)
}

/// Single 128-weight block helper (used when `n_blocks` is odd).
#[target_feature(enable = "avx512f,avx512bw")]
#[inline]
unsafe fn dot_single_block_256(w_ptr: *const u8, x_ptr: *const i8) -> i32 {
    let mask_03 = _mm256_set1_epi8(0x03);
    let ones_16 = _mm256_set1_epi16(1);

    let x0 = _mm256_loadu_si256(x_ptr as *const __m256i);
    let x1 = _mm256_loadu_si256(x_ptr.add(32) as *const __m256i);
    let x2 = _mm256_loadu_si256(x_ptr.add(64) as *const __m256i);
    let x3 = _mm256_loadu_si256(x_ptr.add(96) as *const __m256i);

    let wb = _mm256_loadu_si256(w_ptr as *const __m256i);
    let u0 = _mm256_and_si256(_mm256_srli_epi16(wb, 6), mask_03);
    let u1 = _mm256_and_si256(_mm256_srli_epi16(wb, 4), mask_03);
    let u2 = _mm256_and_si256(_mm256_srli_epi16(wb, 2), mask_03);
    let u3 = _mm256_and_si256(wb, mask_03);

    let p0 = _mm256_maddubs_epi16(u0, x0);
    let p1 = _mm256_maddubs_epi16(u1, x1);
    let p2 = _mm256_maddubs_epi16(u2, x2);
    let p3 = _mm256_maddubs_epi16(u3, x3);

    let sum16 = _mm256_add_epi16(_mm256_add_epi16(p0, p1), _mm256_add_epi16(p2, p3));
    let sum32 = _mm256_madd_epi16(sum16, ones_16);
    let z = combine_m256i(sum32, _mm256_setzero_si256());
    _mm512_reduce_add_epi32(z)
}

/// Compute 4 output rows simultaneously using 512-bit ZMM 2-block (256-weight) steps.
#[target_feature(enable = "avx512f,avx512bw")]
#[inline]
unsafe fn dot_interleaved_4rows_avx512(
    r0_ptr: *const u8,
    r1_ptr: *const u8,
    r2_ptr: *const u8,
    r3_ptr: *const u8,
    x_ptr: *const i8,
    n_blocks: usize,
    input_sum: i32,
) -> [i32; 4] {
    let mask_03 = _mm512_set1_epi8(0x03);
    let ones_16 = _mm512_set1_epi16(1);

    let mut acc32_0 = _mm512_setzero_si512();
    let mut acc32_1 = _mm512_setzero_si512();
    let mut acc32_2 = _mm512_setzero_si512();
    let mut acc32_3 = _mm512_setzero_si512();

    let n_pairs = n_blocks / 2;
    let mut pair = 0usize;

    while pair < n_pairs {
        let chunk_end = (pair + I16_FLUSH_PAIR_STEPS).min(n_pairs);
        let mut acc16_0 = _mm512_setzero_si512();
        let mut acc16_1 = _mm512_setzero_si512();
        let mut acc16_2 = _mm512_setzero_si512();
        let mut acc16_3 = _mm512_setzero_si512();

        while pair < chunk_end {
            let block = pair * 2;
            let x_a = x_ptr.add(block * INTERLEAVE_WIDTH);
            let x_b = x_a.add(INTERLEAVE_WIDTH);
            let w_off = block * INTERLEAVE_BYTES;

            let xg0 = combine_m256i(
                _mm256_loadu_si256(x_a as *const __m256i),
                _mm256_loadu_si256(x_b as *const __m256i),
            );
            let xg1 = combine_m256i(
                _mm256_loadu_si256(x_a.add(32) as *const __m256i),
                _mm256_loadu_si256(x_b.add(32) as *const __m256i),
            );
            let xg2 = combine_m256i(
                _mm256_loadu_si256(x_a.add(64) as *const __m256i),
                _mm256_loadu_si256(x_b.add(64) as *const __m256i),
            );
            let xg3 = combine_m256i(
                _mm256_loadu_si256(x_a.add(96) as *const __m256i),
                _mm256_loadu_si256(x_b.add(96) as *const __m256i),
            );

            macro_rules! accum_row512 {
                ($r_ptr:expr, $acc16:ident) => {{
                    let wb = _mm512_loadu_si512($r_ptr.add(w_off) as *const _);
                    let u0 = _mm512_and_si512(_mm512_srli_epi16::<6>(wb), mask_03);
                    let u1 = _mm512_and_si512(_mm512_srli_epi16::<4>(wb), mask_03);
                    let u2 = _mm512_and_si512(_mm512_srli_epi16::<2>(wb), mask_03);
                    let u3 = _mm512_and_si512(wb, mask_03);

                    let p0 = _mm512_maddubs_epi16(u0, xg0);
                    let p1 = _mm512_maddubs_epi16(u1, xg1);
                    let p2 = _mm512_maddubs_epi16(u2, xg2);
                    let p3 = _mm512_maddubs_epi16(u3, xg3);

                    let s01 = _mm512_add_epi16(p0, p1);
                    let s23 = _mm512_add_epi16(p2, p3);
                    $acc16 = _mm512_add_epi16($acc16, _mm512_add_epi16(s01, s23));
                }};
            }

            accum_row512!(r0_ptr, acc16_0);
            accum_row512!(r1_ptr, acc16_1);
            accum_row512!(r2_ptr, acc16_2);
            accum_row512!(r3_ptr, acc16_3);

            pair += 1;
        }

        acc32_0 = _mm512_add_epi32(acc32_0, _mm512_madd_epi16(acc16_0, ones_16));
        acc32_1 = _mm512_add_epi32(acc32_1, _mm512_madd_epi16(acc16_1, ones_16));
        acc32_2 = _mm512_add_epi32(acc32_2, _mm512_madd_epi16(acc16_2, ones_16));
        acc32_3 = _mm512_add_epi32(acc32_3, _mm512_madd_epi16(acc16_3, ones_16));
    }

    let mut s0 = _mm512_reduce_add_epi32(acc32_0);
    let mut s1 = _mm512_reduce_add_epi32(acc32_1);
    let mut s2 = _mm512_reduce_add_epi32(acc32_2);
    let mut s3 = _mm512_reduce_add_epi32(acc32_3);

    if !n_blocks.is_multiple_of(2) {
        let last = n_blocks - 1;
        let x_last = x_ptr.add(last * INTERLEAVE_WIDTH);
        let w_off = last * INTERLEAVE_BYTES;
        s0 += dot_single_block_256(r0_ptr.add(w_off), x_last);
        s1 += dot_single_block_256(r1_ptr.add(w_off), x_last);
        s2 += dot_single_block_256(r2_ptr.add(w_off), x_last);
        s3 += dot_single_block_256(r3_ptr.add(w_off), x_last);
    }

    [
        s0 - input_sum,
        s1 - input_sum,
        s2 - input_sum,
        s3 - input_sum,
    ]
}

/// Compute 1 output row using 512-bit ZMM 2-block steps.
#[target_feature(enable = "avx512f,avx512bw")]
#[inline]
unsafe fn dot_interleaved_1row_avx512(
    r_ptr: *const u8,
    x_ptr: *const i8,
    n_blocks: usize,
    input_sum: i32,
) -> i32 {
    let mask_03 = _mm512_set1_epi8(0x03);
    let ones_16 = _mm512_set1_epi16(1);
    let mut acc32 = _mm512_setzero_si512();
    let n_pairs = n_blocks / 2;
    let mut pair = 0usize;

    while pair < n_pairs {
        let chunk_end = (pair + I16_FLUSH_PAIR_STEPS).min(n_pairs);
        let mut acc16 = _mm512_setzero_si512();

        while pair < chunk_end {
            let block = pair * 2;
            let x_a = x_ptr.add(block * INTERLEAVE_WIDTH);
            let x_b = x_a.add(INTERLEAVE_WIDTH);
            let w_off = block * INTERLEAVE_BYTES;

            let xg0 = combine_m256i(
                _mm256_loadu_si256(x_a as *const __m256i),
                _mm256_loadu_si256(x_b as *const __m256i),
            );
            let xg1 = combine_m256i(
                _mm256_loadu_si256(x_a.add(32) as *const __m256i),
                _mm256_loadu_si256(x_b.add(32) as *const __m256i),
            );
            let xg2 = combine_m256i(
                _mm256_loadu_si256(x_a.add(64) as *const __m256i),
                _mm256_loadu_si256(x_b.add(64) as *const __m256i),
            );
            let xg3 = combine_m256i(
                _mm256_loadu_si256(x_a.add(96) as *const __m256i),
                _mm256_loadu_si256(x_b.add(96) as *const __m256i),
            );

            let wb = _mm512_loadu_si512(r_ptr.add(w_off) as *const _);
            let u0 = _mm512_and_si512(_mm512_srli_epi16::<6>(wb), mask_03);
            let u1 = _mm512_and_si512(_mm512_srli_epi16::<4>(wb), mask_03);
            let u2 = _mm512_and_si512(_mm512_srli_epi16::<2>(wb), mask_03);
            let u3 = _mm512_and_si512(wb, mask_03);

            let p0 = _mm512_maddubs_epi16(u0, xg0);
            let p1 = _mm512_maddubs_epi16(u1, xg1);
            let p2 = _mm512_maddubs_epi16(u2, xg2);
            let p3 = _mm512_maddubs_epi16(u3, xg3);

            let s01 = _mm512_add_epi16(p0, p1);
            let s23 = _mm512_add_epi16(p2, p3);
            acc16 = _mm512_add_epi16(acc16, _mm512_add_epi16(s01, s23));

            pair += 1;
        }

        acc32 = _mm512_add_epi32(acc32, _mm512_madd_epi16(acc16, ones_16));
    }

    let mut total = _mm512_reduce_add_epi32(acc32);
    if !n_blocks.is_multiple_of(2) {
        let last = n_blocks - 1;
        total += dot_single_block_256(
            r_ptr.add(last * INTERLEAVE_BYTES),
            x_ptr.add(last * INTERLEAVE_WIDTH),
        );
    }
    total - input_sum
}

#[target_feature(enable = "avx512f,avx512bw")]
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
        let br = start_row + r;
        let d = dot_interleaved_4rows_avx512(
            packed_base.add(br * row_bytes),
            packed_base.add((br + 1) * row_bytes),
            packed_base.add((br + 2) * row_bytes),
            packed_base.add((br + 3) * row_bytes),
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
        let br = start_row + r;
        out[r] = dot_interleaved_1row_avx512(
            packed_base.add(br * row_bytes),
            x_ptr,
            n_blocks,
            input_sum,
        );
        r += 1;
    }
}

#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx512f,avx512bw")]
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
        let br = start_row + r;
        let d = dot_interleaved_4rows_avx512(
            packed_base.add(br * row_bytes),
            packed_base.add((br + 1) * row_bytes),
            packed_base.add((br + 2) * row_bytes),
            packed_base.add((br + 3) * row_bytes),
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
        let br = start_row + r;
        let d = dot_interleaved_1row_avx512(
            packed_base.add(br * row_bytes),
            x_ptr,
            n_blocks,
            input_sum,
        );
        out[r] = d as f32 * combined_scale;
        r += 1;
    }
}

#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn avx512_ternary_matvec_i32_into(
    weights: &TernaryTensor,
    input: &[i8],
    output: &mut [i32],
) {
    let rows = weights.rows();
    let cols = weights.cols();
    if rows == 0 || cols == 0 {
        output.fill(0);
        return;
    }

    let n_blocks = cols / INTERLEAVE_WIDTH;
    let input_sum = sum_i8_avx512(input);
    let packed = weights.packed_data();

    if weights.packed_len() >= PARALLEL_THRESHOLD_BYTES {
        let chunk_rows = choose_row_chunk_size(rows);
        output
            .par_chunks_mut(chunk_rows)
            .enumerate()
            .for_each(|(chunk_idx, out_chunk)| {
                let start_row = chunk_idx * chunk_rows;
                // SAFETY: `avx512f` and `avx512bw` verified by caller.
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
}

#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn avx512_ternary_matvec_scaled_into(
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

    let n_blocks = cols / INTERLEAVE_WIDTH;
    let input_sum = sum_i8_avx512(input);
    let packed = weights.packed_data();

    if weights.packed_len() >= PARALLEL_THRESHOLD_BYTES {
        let chunk_rows = choose_row_chunk_size(rows);
        output
            .par_chunks_mut(chunk_rows)
            .enumerate()
            .for_each(|(chunk_idx, out_chunk)| {
                let start_row = chunk_idx * chunk_rows;
                // SAFETY: `avx512f` and `avx512bw` verified by caller.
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
}

#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn avx512_ternary_matvec_fused_scaled(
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

    if !all_interleaved || specs.iter().any(|(w, _)| w.has_block_scales()) {
        Avx2Backend.ternary_matvec_fused_scaled(input, act_scale, specs, output_concat);
        return;
    }

    let n_blocks = cols / INTERLEAVE_WIDTH;
    let input_sum = sum_i8_avx512(input);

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

                    // SAFETY: `avx512f` and `avx512bw` verified by caller.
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

#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn avx512_ternary_matmul_batch_scaled_into(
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
        avx512_ternary_matvec_scaled_into(weights, inputs_q, act_scales[0] * weight_scale, output);
        return;
    }

    let n_blocks = cols / INTERLEAVE_WIDTH;
    let row_bytes = n_blocks * INTERLEAVE_BYTES;
    let packed = weights.packed_data();

    let mut input_sums = Vec::with_capacity(batch_size);
    let mut combined_scales = Vec::with_capacity(batch_size);
    for b in 0..batch_size {
        input_sums.push(sum_i8_avx512(&inputs_q[b * cols..(b + 1) * cols]));
        combined_scales.push(act_scales[b] * weight_scale);
    }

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
                    dot_interleaved_4rows_avx512(r0, r1, r2, r3, x_ptr, n_blocks, input_sums[b])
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
                let d =
                    unsafe { dot_interleaved_1row_avx512(r_ptr, x_ptr, n_blocks, input_sums[b]) };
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

    for b in 0..batch_size {
        let out_tok = &mut output[b * rows..(b + 1) * rows];
        for r in 0..rows {
            out_tok[r] = row_major[r * batch_size + b];
        }
    }
}

/// Portable lane-exact reference simulator of the 512-bit ZMM 2-block `maddubs` + `i16` flush
/// accumulation path so its block pairing and `[-128, 127]` `i16` bounds are verified on all hosts.
#[cfg(test)]
fn simulate_avx512_row(packed_row: &[u8], input: &[i8]) -> i32 {
    let n_blocks = input.len() / INTERLEAVE_WIDTH;
    let input_sum: i32 = input.iter().map(|&v| v as i32).sum();
    let n_pairs = n_blocks / 2;
    let mut acc32 = [0i32; 16];
    let mut pair = 0usize;

    while pair < n_pairs {
        let chunk_end = (pair + I16_FLUSH_PAIR_STEPS).min(n_pairs);
        let mut acc16 = [0i16; 32];

        while pair < chunk_end {
            let b0 = pair * 2;
            let b1 = b0 + 1;
            let mut wb = [0u8; 64];
            wb[..32].copy_from_slice(&packed_row[b0 * 32..(b0 + 1) * 32]);
            wb[32..].copy_from_slice(&packed_row[b1 * 32..(b1 + 1) * 32]);

            for (g, shift) in [6u8, 4, 2, 0].into_iter().enumerate() {
                let mut xg = [0i8; 64];
                xg[..32].copy_from_slice(&input[b0 * 128 + g * 32..b0 * 128 + (g + 1) * 32]);
                xg[32..].copy_from_slice(&input[b1 * 128 + g * 32..b1 * 128 + (g + 1) * 32]);

                for lane16 in 0..32 {
                    let u_even = ((wb[lane16 * 2] >> shift) & 0x03) as i16;
                    let u_odd = ((wb[lane16 * 2 + 1] >> shift) & 0x03) as i16;
                    let prod =
                        u_even * (xg[lane16 * 2] as i16) + u_odd * (xg[lane16 * 2 + 1] as i16);
                    acc16[lane16] = acc16[lane16]
                        .checked_add(prod)
                        .expect("AVX-512 i16 accumulator overflow");
                }
            }
            pair += 1;
        }

        for lane32 in 0..16 {
            acc32[lane32] += (acc16[lane32 * 2] as i32) + (acc16[lane32 * 2 + 1] as i32);
        }
    }

    let mut sum: i32 = acc32.iter().sum();
    if !n_blocks.is_multiple_of(2) {
        let last = n_blocks - 1;
        let wb = &packed_row[last * 32..(last + 1) * 32];
        for (g, shift) in [6u8, 4, 2, 0].into_iter().enumerate() {
            let xg = &input[last * 128 + g * 32..last * 128 + (g + 1) * 32];
            for p in 0..32 {
                let u = ((wb[p] >> shift) & 0x03) as i32;
                sum += u * (xg[p] as i32);
            }
        }
    }

    sum - input_sum
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compute::scalar::ScalarBackend;
    use crate::tensor::Ternary;

    #[test]
    fn avx512_lane_simulator_matches_scalar_including_odd_blocks_and_min_i8_extremes() {
        // 53 blocks = 6,784 cols: spans 26 pairs (> I16_FLUSH_PAIR_STEPS=15, forcing flush) + 1 odd tail block!
        let rows = 5;
        let cols = 53 * INTERLEAVE_WIDTH;
        let values: Vec<Ternary> = (0..rows * cols)
            .map(|i| {
                if i < cols {
                    Ternary::Pos // row 0: all +1 (u = 2) to stress worst-case i16 accumulation with x = -128
                } else {
                    match (i * 13 + 5) % 3 {
                        0 => Ternary::Neg,
                        1 => Ternary::Zero,
                        _ => Ternary::Pos,
                    }
                }
            })
            .collect();
        let w = TernaryTensor::pack(&values, rows, cols);
        let x_extreme = vec![-128i8; cols];
        let ref_extreme = ScalarBackend.ternary_matvec(&w, &x_extreme);
        let row_bytes = cols / 4;
        for (r, &expected) in ref_extreme.iter().enumerate() {
            let sim = simulate_avx512_row(
                &w.packed_data()[r * row_bytes..(r + 1) * row_bytes],
                &x_extreme,
            );
            assert_eq!(sim, expected, "row {r} extreme -128 mismatch");
        }

        let x_mixed: Vec<i8> = (0..cols).map(|i| ((i * 17) % 255) as i32 as i8).collect();
        let ref_mixed = ScalarBackend.ternary_matvec(&w, &x_mixed);
        for (r, &expected) in ref_mixed.iter().enumerate() {
            let sim = simulate_avx512_row(
                &w.packed_data()[r * row_bytes..(r + 1) * row_bytes],
                &x_mixed,
            );
            assert_eq!(sim, expected, "row {r} mixed mismatch");
        }

        if Avx512Backend::is_supported() {
            assert_eq!(Avx512Backend.ternary_matvec(&w, &x_extreme), ref_extreme);
            assert_eq!(Avx512Backend.ternary_matvec(&w, &x_mixed), ref_mixed);
        }
    }
}
