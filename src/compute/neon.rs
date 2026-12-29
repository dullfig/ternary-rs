//! Multi-core ARM64 NEON compute backend — 128-weight SIMD block kernel + 4-row tiling + Rayon.
//!
//! ## Fast-Path Algorithm (`Interleaved128`, baseline ARMv8.0-A NEON on `aarch64`)
//!
//! Uses only mandatory baseline ARMv8-A 128-bit NEON instructions (`vmull_s8` / `vmlal_s8` /
//! `vpadalq_s16` / `vaddvq_s32`) so it runs on every `aarch64` processor (Apple M-series,
//! AWS Graviton, Snapdragon X, Ampere, Raspberry Pi 4/5) with zero optional ISA extensions:
//!
//! 1. Precompute `input_sum = Σ_j x[j]` once for the activation vector `x`.
//! 2. Tile 4 output rows simultaneously, loading the 128-byte activation block into eight
//!    `int8x16_t` registers once and reusing them across all 4 weight rows.
//! 3. Split each row's 32-byte interleaved weight block into `wb_lo` and `wb_hi` (`uint8x16_t`),
//!    extract unsigned codes `u ∈ {0, 1, 2}` (`w = u - 1 ∈ {-1, 0, +1}`) via `vshrq_n_u8` +
//!    `vandq_u8(0x03)`, and multiply-accumulate `u * x` into `int16x8_t` via `vmull_s8` / `vmlal_s8`.
//! 4. Flush `int16x8_t` into `int32x4_t` (`vpadalq_s16`) every `I16_FLUSH_BLOCKS_NEON = 7` blocks
//!    (each `i16` lane sums 16 products per block; worst-case `7 * 16 * (-256) = -28,672`, safely
//!    within `i16` range across the full `[-128, 127]` `i8` domain).

#[cfg(target_arch = "aarch64")]
use std::arch::aarch64::*;

#[cfg(target_arch = "aarch64")]
use rayon::prelude::*;

#[cfg(target_arch = "aarch64")]
use super::ComputeBackend;
#[cfg(target_arch = "aarch64")]
use crate::ops::matmul::{ternary_dot_i2s, ternary_matvec_block_scaled_scalar};
#[cfg(any(target_arch = "aarch64", test))]
use crate::tensor::INTERLEAVE_WIDTH;
#[cfg(target_arch = "aarch64")]
use crate::tensor::{f16_to_f32, TernaryTensor, INTERLEAVE_BYTES};

/// Minimum packed weight size (16 KB) before engaging the Rayon thread pool.
#[cfg(target_arch = "aarch64")]
const PARALLEL_THRESHOLD_BYTES: usize = 16 * 1024;

/// Maximum 128-column blocks accumulated in `int16x8_t` before flushing to `int32x4_t`.
/// Each of the 8 `i16` lanes accumulates `4 groups * 2 halves * 2 lanes = 16` products per block.
/// Worst-case per `i16` lane per block (`u = 2, x = -128`): `16 * (-256) = -4,096`.
/// `7 * 4,096 = 28,672 <= 32,767`, preventing `i16` overflow across `[-128, 127]`.
#[cfg(any(target_arch = "aarch64", test))]
const I16_FLUSH_BLOCKS_NEON: usize = 7;

/// Multi-core ARM64 NEON SIMD backend.
#[cfg(target_arch = "aarch64")]
#[derive(Debug, Clone, Copy)]
pub struct NeonBackend;

#[cfg(target_arch = "aarch64")]
impl ComputeBackend for NeonBackend {
    fn name(&self) -> &str {
        "neon"
    }

    fn ternary_matvec(&self, weights: &TernaryTensor, input: &[i8]) -> Vec<i32> {
        assert_eq!(weights.cols(), input.len(), "dimension mismatch");
        let mut output = vec![0i32; weights.rows()];
        // SAFETY: NEON is mandatory on all `aarch64` targets.
        unsafe { neon_ternary_matvec_i32_into(weights, input, &mut output) };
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
        // SAFETY: NEON is mandatory on all `aarch64` targets.
        unsafe { neon_ternary_matvec_scaled_into(weights, input, combined_scale, output) };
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
        // SAFETY: NEON is mandatory on all `aarch64` targets.
        unsafe { neon_ternary_matvec_fused_scaled(input, act_scale, specs, output_concat) };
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
        // SAFETY: NEON is mandatory on all `aarch64` targets.
        unsafe {
            neon_ternary_matmul_batch_scaled_into(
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

#[cfg(target_arch = "aarch64")]
#[inline]
fn choose_row_chunk_size(total_rows: usize) -> usize {
    let threads = rayon::current_num_threads().max(1);
    let target_chunks = threads * 2;
    let raw = total_rows.div_ceil(target_chunks).max(16);
    raw.div_ceil(4) * 4
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[inline]
unsafe fn sum_i8_neon(input: &[i8]) -> i32 {
    let mut acc32 = vdupq_n_s32(0);
    let n = input.len();
    let ptr = input.as_ptr();
    let mut i = 0usize;

    while i + 16 <= n {
        let v = vld1q_s8(ptr.add(i));
        let s16 = vpaddlq_s8(v);
        acc32 = vpadalq_s16(acc32, s16);
        i += 16;
    }

    let mut total = vaddvq_s32(acc32);
    while i < n {
        total += *ptr.add(i) as i32;
        i += 1;
    }
    total
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[inline]
unsafe fn accum_half_block_neon(
    wb: uint8x16_t,
    mask_03: uint8x16_t,
    x0: int8x16_t,
    x1: int8x16_t,
    x2: int8x16_t,
    x3: int8x16_t,
) -> int16x8_t {
    let u0 = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8::<6>(wb), mask_03));
    let u1 = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8::<4>(wb), mask_03));
    let u2 = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8::<2>(wb), mask_03));
    let u3 = vreinterpretq_s8_u8(vandq_u8(wb, mask_03));

    let mut s16 = vmull_s8(vget_low_s8(u0), vget_low_s8(x0));
    s16 = vmlal_s8(s16, vget_high_s8(u0), vget_high_s8(x0));
    s16 = vmlal_s8(s16, vget_low_s8(u1), vget_low_s8(x1));
    s16 = vmlal_s8(s16, vget_high_s8(u1), vget_high_s8(x1));
    s16 = vmlal_s8(s16, vget_low_s8(u2), vget_low_s8(x2));
    s16 = vmlal_s8(s16, vget_high_s8(u2), vget_high_s8(x2));
    s16 = vmlal_s8(s16, vget_low_s8(u3), vget_low_s8(x3));
    s16 = vmlal_s8(s16, vget_high_s8(u3), vget_high_s8(x3));
    s16
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[inline]
unsafe fn dot_interleaved_4rows_neon(
    r0_ptr: *const u8,
    r1_ptr: *const u8,
    r2_ptr: *const u8,
    r3_ptr: *const u8,
    x_ptr: *const i8,
    n_blocks: usize,
    input_sum: i32,
) -> [i32; 4] {
    let mask_03 = vdupq_n_u8(0x03);
    let mut acc32_0 = vdupq_n_s32(0);
    let mut acc32_1 = vdupq_n_s32(0);
    let mut acc32_2 = vdupq_n_s32(0);
    let mut acc32_3 = vdupq_n_s32(0);

    let mut block = 0usize;
    while block < n_blocks {
        let chunk_end = (block + I16_FLUSH_BLOCKS_NEON).min(n_blocks);
        let mut acc16_0 = vdupq_n_s16(0);
        let mut acc16_1 = vdupq_n_s16(0);
        let mut acc16_2 = vdupq_n_s16(0);
        let mut acc16_3 = vdupq_n_s16(0);

        while block < chunk_end {
            let x_off = block * INTERLEAVE_WIDTH;
            let w_off = block * INTERLEAVE_BYTES;

            let x0_lo = vld1q_s8(x_ptr.add(x_off));
            let x0_hi = vld1q_s8(x_ptr.add(x_off + 16));
            let x1_lo = vld1q_s8(x_ptr.add(x_off + 32));
            let x1_hi = vld1q_s8(x_ptr.add(x_off + 48));
            let x2_lo = vld1q_s8(x_ptr.add(x_off + 64));
            let x2_hi = vld1q_s8(x_ptr.add(x_off + 80));
            let x3_lo = vld1q_s8(x_ptr.add(x_off + 96));
            let x3_hi = vld1q_s8(x_ptr.add(x_off + 112));

            macro_rules! accum_row_neon {
                ($r_ptr:expr, $acc16:ident) => {{
                    let wb_lo = vld1q_u8($r_ptr.add(w_off));
                    let wb_hi = vld1q_u8($r_ptr.add(w_off + 16));
                    let s_lo = accum_half_block_neon(wb_lo, mask_03, x0_lo, x1_lo, x2_lo, x3_lo);
                    let s_hi = accum_half_block_neon(wb_hi, mask_03, x0_hi, x1_hi, x2_hi, x3_hi);
                    $acc16 = vaddq_s16($acc16, vaddq_s16(s_lo, s_hi));
                }};
            }

            accum_row_neon!(r0_ptr, acc16_0);
            accum_row_neon!(r1_ptr, acc16_1);
            accum_row_neon!(r2_ptr, acc16_2);
            accum_row_neon!(r3_ptr, acc16_3);

            block += 1;
        }

        acc32_0 = vpadalq_s16(acc32_0, acc16_0);
        acc32_1 = vpadalq_s16(acc32_1, acc16_1);
        acc32_2 = vpadalq_s16(acc32_2, acc16_2);
        acc32_3 = vpadalq_s16(acc32_3, acc16_3);
    }

    [
        vaddvq_s32(acc32_0) - input_sum,
        vaddvq_s32(acc32_1) - input_sum,
        vaddvq_s32(acc32_2) - input_sum,
        vaddvq_s32(acc32_3) - input_sum,
    ]
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[inline]
unsafe fn dot_interleaved_1row_neon(
    r_ptr: *const u8,
    x_ptr: *const i8,
    n_blocks: usize,
    input_sum: i32,
) -> i32 {
    let mask_03 = vdupq_n_u8(0x03);
    let mut acc32 = vdupq_n_s32(0);
    let mut block = 0usize;

    while block < n_blocks {
        let chunk_end = (block + I16_FLUSH_BLOCKS_NEON).min(n_blocks);
        let mut acc16 = vdupq_n_s16(0);

        while block < chunk_end {
            let x_off = block * INTERLEAVE_WIDTH;
            let w_off = block * INTERLEAVE_BYTES;

            let s_lo = accum_half_block_neon(
                vld1q_u8(r_ptr.add(w_off)),
                mask_03,
                vld1q_s8(x_ptr.add(x_off)),
                vld1q_s8(x_ptr.add(x_off + 32)),
                vld1q_s8(x_ptr.add(x_off + 64)),
                vld1q_s8(x_ptr.add(x_off + 96)),
            );
            let s_hi = accum_half_block_neon(
                vld1q_u8(r_ptr.add(w_off + 16)),
                mask_03,
                vld1q_s8(x_ptr.add(x_off + 16)),
                vld1q_s8(x_ptr.add(x_off + 48)),
                vld1q_s8(x_ptr.add(x_off + 80)),
                vld1q_s8(x_ptr.add(x_off + 112)),
            );
            acc16 = vaddq_s16(acc16, vaddq_s16(s_lo, s_hi));
            block += 1;
        }

        acc32 = vpadalq_s16(acc32, acc16);
    }

    vaddvq_s32(acc32) - input_sum
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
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
        let d = dot_interleaved_4rows_neon(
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
        out[r] =
            dot_interleaved_1row_neon(packed_base.add(br * row_bytes), x_ptr, n_blocks, input_sum);
        r += 1;
    }
}

#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "neon")]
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
    let scale_v = vdupq_n_f32(combined_scale);
    let mut r = 0usize;
    while r + 4 <= row_count {
        let br = start_row + r;
        let d = dot_interleaved_4rows_neon(
            packed_base.add(br * row_bytes),
            packed_base.add((br + 1) * row_bytes),
            packed_base.add((br + 2) * row_bytes),
            packed_base.add((br + 3) * row_bytes),
            x_ptr,
            n_blocks,
            input_sum,
        );
        let d_v = vld1q_s32(d.as_ptr());
        let f_v = vmulq_f32(vcvtq_f32_s32(d_v), scale_v);
        vst1q_f32(out.as_mut_ptr().add(r), f_v);
        r += 4;
    }
    while r < row_count {
        let br = start_row + r;
        let d =
            dot_interleaved_1row_neon(packed_base.add(br * row_bytes), x_ptr, n_blocks, input_sum);
        out[r] = d as f32 * combined_scale;
        r += 1;
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn neon_ternary_matvec_i32_into(weights: &TernaryTensor, input: &[i8], output: &mut [i32]) {
    let rows = weights.rows();
    let cols = weights.cols();
    if rows == 0 || cols == 0 {
        output.fill(0);
        return;
    }

    if weights.is_interleaved_128() {
        let n_blocks = cols / INTERLEAVE_WIDTH;
        let input_sum = sum_i8_neon(input);
        let packed = weights.packed_data();

        if weights.packed_len() >= PARALLEL_THRESHOLD_BYTES {
            let chunk_rows = choose_row_chunk_size(rows);
            output
                .par_chunks_mut(chunk_rows)
                .enumerate()
                .for_each(|(chunk_idx, out_chunk)| {
                    let start_row = chunk_idx * chunk_rows;
                    // SAFETY: NEON is mandatory on `aarch64`.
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
            *dst = ternary_dot_i2s(weights, row, input, cols);
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn dot_interleaved_1row_block_scaled_neon(
    r_ptr: *const u8,
    s_ptr: *const u16,
    x_ptr: *const i8,
    sub_sums: &[f32],
    n_blocks: usize,
) -> f32 {
    let mask_03 = vdupq_n_u8(0x03);
    let mut acc_f = 0.0f32;

    for block in 0..n_blocks {
        let x_off = block * INTERLEAVE_WIDTH;
        let w_off = block * INTERLEAVE_BYTES;
        let s_off = block * 2;

        let x0_lo = vld1q_s8(x_ptr.add(x_off));
        let x0_hi = vld1q_s8(x_ptr.add(x_off + 16));
        let x1_lo = vld1q_s8(x_ptr.add(x_off + 32));
        let x1_hi = vld1q_s8(x_ptr.add(x_off + 48));
        let x2_lo = vld1q_s8(x_ptr.add(x_off + 64));
        let x2_hi = vld1q_s8(x_ptr.add(x_off + 80));
        let x3_lo = vld1q_s8(x_ptr.add(x_off + 96));
        let x3_hi = vld1q_s8(x_ptr.add(x_off + 112));

        let wb_lo = vld1q_u8(r_ptr.add(w_off));
        let wb_hi = vld1q_u8(r_ptr.add(w_off + 16));

        let u0_lo = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8::<6>(wb_lo), mask_03));
        let u0_hi = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8::<6>(wb_hi), mask_03));
        let u1_lo = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8::<4>(wb_lo), mask_03));
        let u1_hi = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8::<4>(wb_hi), mask_03));
        let u2_lo = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8::<2>(wb_lo), mask_03));
        let u2_hi = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8::<2>(wb_hi), mask_03));
        let u3_lo = vreinterpretq_s8_u8(vandq_u8(wb_lo, mask_03));
        let u3_hi = vreinterpretq_s8_u8(vandq_u8(wb_hi, mask_03));

        let mut lo16 = vmull_s8(vget_low_s8(u0_lo), vget_low_s8(x0_lo));
        lo16 = vmlal_s8(lo16, vget_high_s8(u0_lo), vget_high_s8(x0_lo));
        lo16 = vmlal_s8(lo16, vget_low_s8(u0_hi), vget_low_s8(x0_hi));
        lo16 = vmlal_s8(lo16, vget_high_s8(u0_hi), vget_high_s8(x0_hi));
        lo16 = vmlal_s8(lo16, vget_low_s8(u1_lo), vget_low_s8(x1_lo));
        lo16 = vmlal_s8(lo16, vget_high_s8(u1_lo), vget_high_s8(x1_lo));
        lo16 = vmlal_s8(lo16, vget_low_s8(u1_hi), vget_low_s8(x1_hi));
        lo16 = vmlal_s8(lo16, vget_high_s8(u1_hi), vget_high_s8(x1_hi));

        let mut hi16 = vmull_s8(vget_low_s8(u2_lo), vget_low_s8(x2_lo));
        hi16 = vmlal_s8(hi16, vget_high_s8(u2_lo), vget_high_s8(x2_lo));
        hi16 = vmlal_s8(hi16, vget_low_s8(u2_hi), vget_low_s8(x2_hi));
        hi16 = vmlal_s8(hi16, vget_high_s8(u2_hi), vget_high_s8(x2_hi));
        hi16 = vmlal_s8(hi16, vget_low_s8(u3_lo), vget_low_s8(x3_lo));
        hi16 = vmlal_s8(hi16, vget_high_s8(u3_lo), vget_high_s8(x3_lo));
        hi16 = vmlal_s8(hi16, vget_low_s8(u3_hi), vget_low_s8(x3_hi));
        hi16 = vmlal_s8(hi16, vget_high_s8(u3_hi), vget_high_s8(x3_hi));

        let dot_lo = (vaddvq_s32(vpaddlq_s16(lo16)) as f32) - sub_sums[s_off];
        let dot_hi = (vaddvq_s32(vpaddlq_s16(hi16)) as f32) - sub_sums[s_off + 1];
        acc_f +=
            dot_lo * f16_to_f32(*s_ptr.add(s_off)) + dot_hi * f16_to_f32(*s_ptr.add(s_off + 1));
    }

    acc_f
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn neon_ternary_matvec_scaled_into(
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

    if let Some(sub_scales) = weights.subblock64_scales_f16() {
        let n_blocks = cols / INTERLEAVE_WIDTH;
        let row_bytes = n_blocks * INTERLEAVE_BYTES;
        let sb_per_row = n_blocks * 2;
        let mut sub_sums = vec![0.0f32; sb_per_row];
        for b in 0..n_blocks {
            sub_sums[b * 2] = sum_i8_neon(&input[b * 128..b * 128 + 64]) as f32;
            sub_sums[b * 2 + 1] = sum_i8_neon(&input[b * 128 + 64..(b + 1) * 128]) as f32;
        }
        let packed = weights.packed_data();
        if weights.packed_len() >= PARALLEL_THRESHOLD_BYTES {
            let chunk_rows = choose_row_chunk_size(rows);
            output
                .par_chunks_mut(chunk_rows)
                .enumerate()
                .for_each(|(chunk_idx, out_chunk)| {
                    let start_row = chunk_idx * chunk_rows;
                    for (i, dst) in out_chunk.iter_mut().enumerate() {
                        let r = start_row + i;
                        // SAFETY: NEON is mandatory on `aarch64`.
                        let d = unsafe {
                            dot_interleaved_1row_block_scaled_neon(
                                packed.as_ptr().add(r * row_bytes),
                                sub_scales.as_ptr().add(r * sb_per_row),
                                input.as_ptr(),
                                &sub_sums,
                                n_blocks,
                            )
                        };
                        *dst = d * combined_scale;
                    }
                });
        } else {
            for (r, dst) in output.iter_mut().enumerate() {
                let d = dot_interleaved_1row_block_scaled_neon(
                    packed.as_ptr().add(r * row_bytes),
                    sub_scales.as_ptr().add(r * sb_per_row),
                    input.as_ptr(),
                    &sub_sums,
                    n_blocks,
                );
                *dst = d * combined_scale;
            }
        }
        return;
    }

    if weights.has_block_scales() {
        ternary_matvec_block_scaled_scalar(weights, input, combined_scale, output);
        return;
    }

    if weights.is_interleaved_128() {
        let n_blocks = cols / INTERLEAVE_WIDTH;
        let input_sum = sum_i8_neon(input);
        let packed = weights.packed_data();

        if weights.packed_len() >= PARALLEL_THRESHOLD_BYTES {
            let chunk_rows = choose_row_chunk_size(rows);
            output
                .par_chunks_mut(chunk_rows)
                .enumerate()
                .for_each(|(chunk_idx, out_chunk)| {
                    let start_row = chunk_idx * chunk_rows;
                    // SAFETY: NEON is mandatory on `aarch64`.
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
            *dst = ternary_dot_i2s(weights, row, input, cols) as f32 * combined_scale;
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn neon_ternary_matvec_fused_scaled(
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
        let mut off = 0;
        for &(w, ws) in specs {
            let r = w.rows();
            neon_ternary_matvec_scaled_into(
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
    let input_sum = sum_i8_neon(input);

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

                    // SAFETY: NEON is mandatory on `aarch64`.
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

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn neon_ternary_matmul_batch_scaled_into(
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
        neon_ternary_matvec_scaled_into(weights, inputs_q, act_scales[0] * weight_scale, output);
        return;
    }
    if !weights.is_interleaved_128() || weights.has_block_scales() {
        for b in 0..batch_size {
            neon_ternary_matvec_scaled_into(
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
        input_sums.push(sum_i8_neon(&inputs_q[b * cols..(b + 1) * cols]));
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
                    dot_interleaved_4rows_neon(r0, r1, r2, r3, x_ptr, n_blocks, input_sums[b])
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
                let d = unsafe { dot_interleaved_1row_neon(r_ptr, x_ptr, n_blocks, input_sums[b]) };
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

/// Portable lane-exact simulator of the 128-bit NEON `vmull_s8`/`vmlal_s8` + 7-block `int16x8_t`
/// flush path so its lane layout and `[-128, 127]` `i16` overflow bounds run in tests on every host.
#[cfg(test)]
fn simulate_neon_row(packed_row: &[u8], input: &[i8]) -> i32 {
    let n_blocks = input.len() / INTERLEAVE_WIDTH;
    let input_sum: i32 = input.iter().map(|&v| v as i32).sum();
    let mut acc32 = [0i32; 4];
    let mut block = 0usize;

    while block < n_blocks {
        let chunk_end = (block + I16_FLUSH_BLOCKS_NEON).min(n_blocks);
        let mut acc16 = [0i16; 8];

        while block < chunk_end {
            let wb = &packed_row[block * 32..(block + 1) * 32];
            let xb = &input[block * 128..(block + 1) * 128];

            for half in 0..2 {
                let wb_h = &wb[half * 16..(half + 1) * 16];
                let mut s16 = [0i16; 8];
                for (g, shift) in [6u8, 4, 2, 0].into_iter().enumerate() {
                    let x_h = &xb[g * 32 + half * 16..g * 32 + (half + 1) * 16];
                    for lane in 0..8 {
                        let u_lo = ((wb_h[lane] >> shift) & 0x03) as i16;
                        let u_hi = ((wb_h[lane + 8] >> shift) & 0x03) as i16;
                        let p = u_lo * (x_h[lane] as i16) + u_hi * (x_h[lane + 8] as i16);
                        s16[lane] = s16[lane]
                            .checked_add(p)
                            .expect("NEON s16 half-block overflow");
                    }
                }
                for lane in 0..8 {
                    acc16[lane] = acc16[lane]
                        .checked_add(s16[lane])
                        .expect("NEON acc16 7-block chunk overflow");
                }
            }
            block += 1;
        }

        for lane32 in 0..4 {
            acc32[lane32] += (acc16[lane32 * 2] as i32) + (acc16[lane32 * 2 + 1] as i32);
        }
    }

    acc32.iter().sum::<i32>() - input_sum
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compute::scalar::ScalarBackend;
    use crate::compute::ComputeBackend;
    use crate::tensor::{Ternary, TernaryTensor};

    #[test]
    fn neon_lane_simulator_matches_scalar_on_real_dims_and_min_i8_extremes() {
        // 54 blocks = 6,912 cols (exact BitNet 2B FFN Down width, spanning 8 chunks of 7 blocks).
        let rows = 5;
        let cols = 54 * INTERLEAVE_WIDTH;
        let values: Vec<Ternary> = (0..rows * cols)
            .map(|i| {
                if i < cols {
                    Ternary::Pos // row 0: all +1 (u = 2) to stress worst-case i16 accumulation with x = -128
                } else {
                    match (i * 19 + 3) % 3 {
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
            let sim = simulate_neon_row(
                &w.packed_data()[r * row_bytes..(r + 1) * row_bytes],
                &x_extreme,
            );
            assert_eq!(sim, expected, "NEON row {r} extreme -128 mismatch");
        }

        let x_mixed: Vec<i8> = (0..cols).map(|i| ((i * 29) % 255) as i32 as i8).collect();
        let ref_mixed = ScalarBackend.ternary_matvec(&w, &x_mixed);
        for (r, &expected) in ref_mixed.iter().enumerate() {
            let sim = simulate_neon_row(
                &w.packed_data()[r * row_bytes..(r + 1) * row_bytes],
                &x_mixed,
            );
            assert_eq!(sim, expected, "NEON row {r} mixed mismatch");
        }

        #[cfg(target_arch = "aarch64")]
        {
            assert_eq!(NeonBackend.ternary_matvec(&w, &x_extreme), ref_extreme);
            assert_eq!(NeonBackend.ternary_matvec(&w, &x_mixed), ref_mixed);
        }
    }
}
