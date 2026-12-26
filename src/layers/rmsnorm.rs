//! RMSNorm — Root Mean Square Layer Normalization with AVX2+FMA acceleration.
//!
//!   RMSNorm(x) = (x / √(mean(x²) + ε)) * γ

/// RMSNorm layer with learnable scale weights.
#[derive(Clone)]
pub struct RmsNorm {
    /// Per-feature scale weights γ.
    weight: Vec<f32>,
    /// Small epsilon for numerical stability.
    eps: f32,
}

impl RmsNorm {
    /// Create an RMSNorm layer with the given weights and epsilon.
    pub fn new(weight: Vec<f32>, eps: f32) -> Self {
        Self { weight, eps }
    }

    /// Hidden dimension.
    pub fn dim(&self) -> usize {
        self.weight.len()
    }

    /// Forward pass: normalize and scale.
    pub fn forward(&self, input: &[f32]) -> Vec<f32> {
        let mut output = vec![0.0f32; self.weight.len()];
        self.forward_into(input, &mut output);
        output
    }

    /// Forward pass, writing into an existing output buffer (zero alloc).
    pub fn forward_into(&self, input: &[f32], output: &mut [f32]) {
        assert_eq!(input.len(), self.weight.len(), "dimension mismatch");
        assert_eq!(output.len(), self.weight.len(), "output dimension mismatch");

        #[cfg(target_arch = "x86_64")]
        if input.len() >= 32
            && std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: AVX2+FMA checked above; lengths verified equal.
            unsafe { self.forward_into_avx2(input, output) };
            return;
        }

        let n = input.len() as f32;
        let mean_sq = input.iter().map(|x| x * x).sum::<f32>() / n;
        let inv_rms = 1.0 / (mean_sq + self.eps).sqrt();

        for ((&x, &w), o) in input.iter().zip(self.weight.iter()).zip(output.iter_mut()) {
            *o = x * inv_rms * w;
        }
    }

    /// In-place RMSNorm on a mutable buffer (zero alloc, avoids extra buffer copy).
    pub fn forward_in_place(&self, buf: &mut [f32]) {
        assert_eq!(buf.len(), self.weight.len(), "dimension mismatch");

        #[cfg(target_arch = "x86_64")]
        if buf.len() >= 32
            && std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: AVX2+FMA checked above; lengths verified equal.
            unsafe { self.forward_in_place_avx2(buf) };
            return;
        }

        let n = buf.len() as f32;
        let mean_sq = buf.iter().map(|x| x * x).sum::<f32>() / n;
        let inv_rms = 1.0 / (mean_sq + self.eps).sqrt();

        for (x, &w) in buf.iter_mut().zip(self.weight.iter()) {
            *x = *x * inv_rms * w;
        }
    }

    /// Normalize a batch/sequence of vectors `[seq_len, dim]` into `output`.
    pub fn forward_sequence_into(&self, input: &[f32], seq_len: usize, output: &mut [f32]) {
        let dim = self.weight.len();
        assert_eq!(input.len(), seq_len * dim);
        assert_eq!(output.len(), seq_len * dim);
        for t in 0..seq_len {
            let s = t * dim;
            self.forward_into(&input[s..s + dim], &mut output[s..s + dim]);
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    #[inline]
    unsafe fn compute_inv_rms_avx2(&self, input: &[f32]) -> f32 {
        use std::arch::x86_64::*;
        let n = input.len();
        let ptr = input.as_ptr();
        let mut s0 = _mm256_setzero_ps();
        let mut s1 = _mm256_setzero_ps();
        let mut s2 = _mm256_setzero_ps();
        let mut s3 = _mm256_setzero_ps();
        let mut i = 0usize;

        while i + 32 <= n {
            let v0 = _mm256_loadu_ps(ptr.add(i));
            let v1 = _mm256_loadu_ps(ptr.add(i + 8));
            let v2 = _mm256_loadu_ps(ptr.add(i + 16));
            let v3 = _mm256_loadu_ps(ptr.add(i + 24));
            s0 = _mm256_fmadd_ps(v0, v0, s0);
            s1 = _mm256_fmadd_ps(v1, v1, s1);
            s2 = _mm256_fmadd_ps(v2, v2, s2);
            s3 = _mm256_fmadd_ps(v3, v3, s3);
            i += 32;
        }

        let mut s = _mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3));
        while i + 8 <= n {
            let v = _mm256_loadu_ps(ptr.add(i));
            s = _mm256_fmadd_ps(v, v, s);
            i += 8;
        }

        let hi = _mm256_extractf128_ps(s, 1);
        let lo = _mm256_castps256_ps128(s);
        let sum128 = _mm_add_ps(lo, hi);
        let shuf = _mm_movehdup_ps(sum128);
        let sum64 = _mm_add_ps(sum128, shuf);
        let shuf2 = _mm_movehl_ps(sum64, sum64);
        let mut sum_sq = _mm_cvtss_f32(_mm_add_ss(sum64, shuf2));

        while i < n {
            let x = *ptr.add(i);
            sum_sq += x * x;
            i += 1;
        }

        1.0 / (sum_sq / n as f32 + self.eps).sqrt()
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    #[inline]
    unsafe fn forward_into_avx2(&self, input: &[f32], output: &mut [f32]) {
        use std::arch::x86_64::*;
        let inv_rms = self.compute_inv_rms_avx2(input);
        let scale_v = _mm256_set1_ps(inv_rms);
        let n = input.len();
        let x_ptr = input.as_ptr();
        let w_ptr = self.weight.as_ptr();
        let o_ptr = output.as_mut_ptr();
        let mut i = 0usize;

        while i + 8 <= n {
            let xv = _mm256_loadu_ps(x_ptr.add(i));
            let wv = _mm256_loadu_ps(w_ptr.add(i));
            _mm256_storeu_ps(o_ptr.add(i), _mm256_mul_ps(_mm256_mul_ps(xv, scale_v), wv));
            i += 8;
        }
        while i < n {
            *o_ptr.add(i) = *x_ptr.add(i) * inv_rms * *w_ptr.add(i);
            i += 1;
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    #[inline]
    unsafe fn forward_in_place_avx2(&self, buf: &mut [f32]) {
        use std::arch::x86_64::*;
        let inv_rms = self.compute_inv_rms_avx2(buf);
        let scale_v = _mm256_set1_ps(inv_rms);
        let n = buf.len();
        let b_ptr = buf.as_mut_ptr();
        let w_ptr = self.weight.as_ptr();
        let mut i = 0usize;

        while i + 8 <= n {
            let xv = _mm256_loadu_ps(b_ptr.add(i));
            let wv = _mm256_loadu_ps(w_ptr.add(i));
            _mm256_storeu_ps(b_ptr.add(i), _mm256_mul_ps(_mm256_mul_ps(xv, scale_v), wv));
            i += 8;
        }
        while i < n {
            *b_ptr.add(i) = *b_ptr.add(i) * inv_rms * *w_ptr.add(i);
            i += 1;
        }
    }

    /// Access the weight vector.
    pub fn weight(&self) -> &[f32] {
        &self.weight
    }

    /// Epsilon constant for numerical stability.
    pub fn eps(&self) -> f32 {
        self.eps
    }
}

impl std::fmt::Debug for RmsNorm {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "RmsNorm(dim={}, eps={})", self.weight.len(), self.eps)
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unit_weights_normalize() {
        let norm = RmsNorm::new(vec![1.0; 4], 1e-6);
        let input = vec![2.0, 2.0, 2.0, 2.0];
        let output = norm.forward(&input);

        for &v in &output {
            assert!((v - 1.0).abs() < 1e-5, "expected 1.0, got {v}");
        }
    }

    #[test]
    fn scale_weights_applied() {
        let norm = RmsNorm::new(vec![2.0; 4], 1e-6);
        let input = vec![2.0, 2.0, 2.0, 2.0];
        let output = norm.forward(&input);

        for &v in &output {
            assert!((v - 2.0).abs() < 1e-5, "expected 2.0, got {v}");
        }
    }

    #[test]
    fn mixed_input() {
        let norm = RmsNorm::new(vec![1.0, 1.0], 1e-6);
        let input = vec![3.0, 4.0];
        let output = norm.forward(&input);

        let rms = 12.5f32.sqrt();
        assert!((output[0] - 3.0 / rms).abs() < 1e-5);
        assert!((output[1] - 4.0 / rms).abs() < 1e-5);
    }

    #[test]
    fn zero_input_with_eps() {
        let norm = RmsNorm::new(vec![1.0; 4], 1e-6);
        let input = vec![0.0; 4];
        let output = norm.forward(&input);

        for &v in &output {
            assert!(v.abs() < 1e-3, "expected ~0, got {v}");
        }
    }

    #[test]
    fn forward_into_and_in_place_large_avx2() {
        let dim = 259;
        let weights: Vec<f32> = (0..dim).map(|i| 0.5 + (i as f32) * 0.01).collect();
        let input: Vec<f32> = (0..dim).map(|i| ((i as f32) * 0.37).cos() * 3.0).collect();
        let norm = RmsNorm::new(weights.clone(), 1e-5);

        let n = dim as f32;
        let mean_sq = input.iter().map(|x| x * x).sum::<f32>() / n;
        let inv_rms = 1.0 / (mean_sq + 1e-5).sqrt();
        let expected: Vec<f32> = input
            .iter()
            .zip(&weights)
            .map(|(&x, &w)| x * inv_rms * w)
            .collect();

        let out = norm.forward(&input);
        let mut inplace = input.clone();
        norm.forward_in_place(&mut inplace);

        for i in 0..dim {
            assert!((out[i] - expected[i]).abs() < 1e-5);
            assert!((inplace[i] - expected[i]).abs() < 1e-5);
        }
    }

    #[test]
    fn forward_into_matches_forward() {
        let norm = RmsNorm::new(vec![0.5, 1.5, 2.0], 1e-6);
        let input = vec![1.0, -2.0, 3.0];

        let expected = norm.forward(&input);
        let mut actual = vec![0.0f32; 3];
        norm.forward_into(&input, &mut actual);

        for (e, a) in expected.iter().zip(actual.iter()) {
            assert!((e - a).abs() < 1e-6);
        }
    }
}
