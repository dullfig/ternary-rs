//! Activation quantization — absmax scaling to 8-bit with AVX2 acceleration.
//!
//! BitNet b1.58 quantizes activations per-token to 8-bit using absmax:
//!
//!   scale = max(|x|) / 127
//!   x_quant = round(clamp(x / scale, -127, 127))
//!
//! Provides zero-allocation in-place buffers as well as allocating helpers.

/// Compute the absmax scale factor for a float slice.
///
/// Returns `max(|x|) / 127.0`. If all values are zero, returns 1.0.
#[inline]
pub fn absmax_scale(values: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if values.len() >= 32 && std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 support checked above.
        return unsafe { absmax_scale_avx2(values) };
    }
    absmax_scale_scalar(values)
}

#[inline]
fn absmax_scale_scalar(values: &[f32]) -> f32 {
    let absmax = values.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
    if absmax < f32::EPSILON {
        1.0
    } else {
        absmax / 127.0
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn absmax_scale_avx2(values: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let sign_mask = _mm256_set1_ps(-0.0f32);
    let mut m0 = _mm256_setzero_ps();
    let mut m1 = _mm256_setzero_ps();
    let mut m2 = _mm256_setzero_ps();
    let mut m3 = _mm256_setzero_ps();

    let n = values.len();
    let ptr = values.as_ptr();
    let mut i = 0usize;

    while i + 32 <= n {
        let v0 = _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(ptr.add(i)));
        let v1 = _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(ptr.add(i + 8)));
        let v2 = _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(ptr.add(i + 16)));
        let v3 = _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(ptr.add(i + 24)));
        m0 = _mm256_max_ps(m0, v0);
        m1 = _mm256_max_ps(m1, v1);
        m2 = _mm256_max_ps(m2, v2);
        m3 = _mm256_max_ps(m3, v3);
        i += 32;
    }

    let m01 = _mm256_max_ps(m0, m1);
    let m23 = _mm256_max_ps(m2, m3);
    let mut m = _mm256_max_ps(m01, m23);

    while i + 8 <= n {
        let v = _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(ptr.add(i)));
        m = _mm256_max_ps(m, v);
        i += 8;
    }

    // Horizontal max across 8 lanes
    let hi = _mm256_extractf128_ps(m, 1);
    let lo = _mm256_castps256_ps128(m);
    let m128 = _mm_max_ps(lo, hi);
    let shuf = _mm_movehl_ps(m128, m128);
    let m64 = _mm_max_ps(m128, shuf);
    let shuf2 = _mm_shuffle_ps(m64, m64, 1);
    let mut absmax = _mm_cvtss_f32(_mm_max_ss(m64, shuf2));

    while i < n {
        absmax = absmax.max((*ptr.add(i)).abs());
        i += 1;
    }

    if absmax < f32::EPSILON {
        1.0
    } else {
        absmax / 127.0
    }
}

/// Quantize a float slice to i8 using the given scale.
///
/// `quantized[i] = round(clamp(values[i] / scale, -127, 127))`
pub fn quantize_with_scale(values: &[f32], scale: f32, out: &mut [i8]) {
    assert_eq!(values.len(), out.len());
    #[cfg(target_arch = "x86_64")]
    if values.len() >= 32 && std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 checked above; slices have equal length.
        unsafe { quantize_with_scale_avx2(values, scale, out) };
        return;
    }
    quantize_with_scale_scalar(values, scale, out);
}

#[inline]
fn quantize_with_scale_scalar(values: &[f32], scale: f32, out: &mut [i8]) {
    let inv_scale = 1.0 / scale;
    for (v, q) in values.iter().zip(out.iter_mut()) {
        *q = (*v * inv_scale).round().clamp(-127.0, 127.0) as i8;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn quantize_with_scale_avx2(values: &[f32], scale: f32, out: &mut [i8]) {
    use std::arch::x86_64::*;
    let inv_v = _mm256_set1_ps(1.0 / scale);
    let min_v = _mm256_set1_ps(-127.0);
    let max_v = _mm256_set1_ps(127.0);

    let n = values.len();
    let src = values.as_ptr();
    let dst = out.as_mut_ptr();
    let mut i = 0usize;

    while i + 32 <= n {
        let f0 = _mm256_min_ps(
            _mm256_max_ps(_mm256_mul_ps(_mm256_loadu_ps(src.add(i)), inv_v), min_v),
            max_v,
        );
        let f1 = _mm256_min_ps(
            _mm256_max_ps(_mm256_mul_ps(_mm256_loadu_ps(src.add(i + 8)), inv_v), min_v),
            max_v,
        );
        let f2 = _mm256_min_ps(
            _mm256_max_ps(
                _mm256_mul_ps(_mm256_loadu_ps(src.add(i + 16)), inv_v),
                min_v,
            ),
            max_v,
        );
        let f3 = _mm256_min_ps(
            _mm256_max_ps(
                _mm256_mul_ps(_mm256_loadu_ps(src.add(i + 24)), inv_v),
                min_v,
            ),
            max_v,
        );

        let i0 = _mm256_cvtps_epi32(f0);
        let i1 = _mm256_cvtps_epi32(f1);
        let i2 = _mm256_cvtps_epi32(f2);
        let i3 = _mm256_cvtps_epi32(f3);

        // Pack 32×i32 → 32×i8 while fixing AVX2 128-bit lane interleaving via 0xD8 permute
        let p16_01 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i0, i1), 0xD8);
        let p16_23 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i2, i3), 0xD8);
        let p8 = _mm256_permute4x64_epi64(_mm256_packs_epi16(p16_01, p16_23), 0xD8);

        _mm256_storeu_si256(dst.add(i) as *mut __m256i, p8);
        i += 32;
    }

    if i < n {
        quantize_with_scale_scalar(&values[i..], scale, &mut out[i..]);
    }
}

/// Zero-allocation absmax quantization into a preallocated `i8` slice.
///
/// Returns the computed scale factor (`max(|x|) / 127.0`).
#[inline]
pub fn quantize_absmax_into(values: &[f32], out: &mut [i8]) -> f32 {
    assert_eq!(values.len(), out.len());
    let scale = absmax_scale(values);
    quantize_with_scale(values, scale, out);
    scale
}

/// Quantize a float slice, computing scale automatically.
///
/// Returns `(quantized_data, scale)`.
pub fn quantize_absmax(values: &[f32]) -> (Vec<i8>, f32) {
    let mut out = vec![0i8; values.len()];
    let scale = quantize_absmax_into(values, &mut out);
    (out, scale)
}

/// Dequantize i8 values back to f32 using the given scale.
pub fn dequantize(quantized: &[i8], scale: f32, out: &mut [f32]) {
    assert_eq!(quantized.len(), out.len());
    for (q, v) in quantized.iter().zip(out.iter_mut()) {
        *v = *q as f32 * scale;
    }
}

/// Dequantize to a new Vec<f32>.
pub fn dequantize_alloc(quantized: &[i8], scale: f32) -> Vec<f32> {
    quantized.iter().map(|&q| q as f32 * scale).collect()
}

/// Zero-allocation per-token quantization for a batch of vectors.
pub fn quantize_per_token_into(
    values: &[f32],
    cols: usize,
    out_quant: &mut [i8],
    out_scales: &mut [f32],
) {
    assert_eq!(
        values.len() % cols,
        0,
        "values length must be a multiple of cols"
    );
    let rows = values.len() / cols;
    assert_eq!(out_quant.len(), values.len());
    assert_eq!(out_scales.len(), rows);

    for (row, scale_out) in out_scales.iter_mut().enumerate() {
        let start = row * cols;
        let end = start + cols;
        *scale_out = quantize_absmax_into(&values[start..end], &mut out_quant[start..end]);
    }
}

/// Per-token quantization for a batch of vectors.
pub fn quantize_per_token(values: &[f32], cols: usize) -> (Vec<i8>, Vec<f32>) {
    assert_eq!(
        values.len() % cols,
        0,
        "values length must be a multiple of cols"
    );
    let rows = values.len() / cols;
    let mut quantized = vec![0i8; values.len()];
    let mut scales = vec![0.0f32; rows];
    quantize_per_token_into(values, cols, &mut quantized, &mut scales);
    (quantized, scales)
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn absmax_basic() {
        let vals = vec![1.0f32, -3.0, 2.5, 0.0];
        let scale = absmax_scale(&vals);
        assert!((scale - 3.0 / 127.0).abs() < f32::EPSILON);
    }

    #[test]
    fn absmax_all_zero() {
        let vals = vec![0.0f32; 8];
        let scale = absmax_scale(&vals);
        assert_eq!(scale, 1.0);
    }

    #[test]
    fn quantize_roundtrip() {
        let vals = vec![1.0f32, -0.5, 0.0, 0.75, -1.0];
        let (quant, scale) = quantize_absmax(&vals);
        let restored = dequantize_alloc(&quant, scale);

        for (orig, rest) in vals.iter().zip(restored.iter()) {
            assert!((orig - rest).abs() < 0.02, "expected ~{orig}, got {rest}");
        }
    }

    #[test]
    fn avx2_quantize_matches_scalar_large() {
        let vals: Vec<f32> = (0..307)
            .map(|i| ((i as f32 * 1.37) - 210.0).sin() * 42.3)
            .collect();
        let s_scalar = absmax_scale_scalar(&vals);
        let s_fast = absmax_scale(&vals);
        assert!((s_scalar - s_fast).abs() < 1e-6);

        let mut q_scalar = vec![0i8; vals.len()];
        let mut q_fast = vec![0i8; vals.len()];
        quantize_with_scale_scalar(&vals, s_scalar, &mut q_scalar);
        quantize_with_scale(&vals, s_fast, &mut q_fast);

        for (idx, (&a, &b)) in q_scalar.iter().zip(q_fast.iter()).enumerate() {
            assert!(
                (a as i32 - b as i32).abs() <= 1,
                "idx {idx}: scalar={a}, fast={b}"
            );
        }
    }

    #[test]
    fn quantize_boundary_values() {
        let vals = vec![127.0f32, -127.0];
        let (quant, scale) = quantize_absmax(&vals);
        assert!((scale - 1.0).abs() < f32::EPSILON);
        assert_eq!(quant, vec![127i8, -127i8]);
    }

    #[test]
    fn quantize_clamping() {
        let vals = vec![200.0f32, -200.0];
        let (quant, _) = quantize_absmax(&vals);
        assert_eq!(quant[0], 127);
        assert_eq!(quant[1], -127);
    }

    #[test]
    fn per_token_independence() {
        let vals = vec![1.0, 0.5, 100.0, -50.0];
        let (quant, scales) = quantize_per_token(&vals, 2);
        assert_eq!(quant.len(), 4);
        assert_eq!(scales.len(), 2);

        assert!((scales[0] - 1.0 / 127.0).abs() < 1e-6);
        assert!((scales[1] - 100.0 / 127.0).abs() < 1e-4);

        assert_eq!(quant[0], 127);
        assert_eq!(quant[2], 127);
    }

    #[test]
    fn dequantize_in_place() {
        let quant = vec![127i8, -64, 0, 32];
        let scale = 0.01;
        let mut out = vec![0.0f32; 4];
        dequantize(&quant, scale, &mut out);
        assert!((out[0] - 1.27).abs() < 1e-5);
        assert!((out[1] - -0.64).abs() < 1e-5);
        assert_eq!(out[2], 0.0);
        assert!((out[3] - 0.32).abs() < 1e-5);
    }
}
