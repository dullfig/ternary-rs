//! BitLinear — the ternary linear layer.
//!
//! Replaces `nn.Linear` in a standard transformer. Weights are ternary
//! {-1, 0, +1} packed as 2 bits each. No bias term.
//!
//! Supports zero-allocation single-vector decode (`forward_into`), fused
//! multi-projection decode (`forward_fused_into` for QKV and Gate+Up), and
//! L1-tiled batched GEMM prefill (`forward_batch_into`).

use std::sync::Arc;

use crate::compute::scalar::ScalarBackend;
use crate::compute::ComputeBackend;
use crate::ops::quantize::{quantize_absmax_into, quantize_per_token_into};
use crate::tensor::{FloatTensor, TernaryTensor};

/// A ternary linear layer: y = W · x (no bias).
pub struct BitLinear {
    /// Packed ternary weights (out_features × in_features).
    weights: TernaryTensor,
    /// Absmean scale factor γ from the original float weights.
    weight_scale: f32,
    /// Optional compute backend for accelerated matmul.
    backend: Option<Arc<dyn ComputeBackend>>,
}

static SCALAR_FALLBACK: ScalarBackend = ScalarBackend;

impl BitLinear {
    /// Create a BitLinear layer from packed weights and scale.
    ///
    /// Uses the scalar kernel by default. Call `with_backend` to use SIMD.
    pub fn new(weights: TernaryTensor, weight_scale: f32) -> Self {
        Self {
            weights,
            weight_scale,
            backend: None,
        }
    }

    /// Create a BitLinear layer with a specific compute backend.
    pub fn with_backend(
        weights: TernaryTensor,
        weight_scale: f32,
        backend: Arc<dyn ComputeBackend>,
    ) -> Self {
        Self {
            weights,
            weight_scale,
            backend: Some(backend),
        }
    }

    /// Set the compute backend (for post-construction wiring).
    pub fn set_backend(&mut self, backend: Arc<dyn ComputeBackend>) {
        self.backend = Some(backend);
    }

    /// Clone the explicitly configured compute backend `Arc`, if present.
    #[inline]
    pub(crate) fn configured_backend(&self) -> Option<Arc<dyn ComputeBackend>> {
        self.backend.clone()
    }

    /// Active compute backend (falls back to `ScalarBackend` if none configured).
    #[inline]
    pub fn effective_backend(&self) -> &dyn ComputeBackend {
        match &self.backend {
            Some(b) => b.as_ref(),
            None => &SCALAR_FALLBACK,
        }
    }

    /// Output features (rows).
    #[inline]
    pub fn out_features(&self) -> usize {
        self.weights.rows()
    }

    /// Input features (columns).
    #[inline]
    pub fn in_features(&self) -> usize {
        self.weights.cols()
    }

    /// Forward pass for a single vector.
    pub fn forward(&self, input: &[f32]) -> Vec<f32> {
        assert_eq!(input.len(), self.in_features(), "input dimension mismatch");
        let mut q_buf = vec![0i8; input.len()];
        let mut out = vec![0.0f32; self.out_features()];
        self.forward_into(input, &mut q_buf, &mut out);
        out
    }

    /// Zero-allocation forward pass for a single vector using caller-provided scratch & output slices.
    #[inline]
    pub fn forward_into(&self, input: &[f32], q_scratch: &mut [i8], output: &mut [f32]) {
        assert_eq!(input.len(), self.in_features(), "input dimension mismatch");
        assert_eq!(
            output.len(),
            self.out_features(),
            "output dimension mismatch"
        );
        let q_slice = &mut q_scratch[..input.len()];
        let act_scale = quantize_absmax_into(input, q_slice);
        self.effective_backend().ternary_matvec_scaled_into(
            &self.weights,
            q_slice,
            act_scale * self.weight_scale,
            output,
        );
    }

    /// Zero-allocation fused forward pass for 2 sibling projections sharing `input` (`Gate + Up`).
    #[inline]
    pub fn forward_fused2_into(
        p0: &BitLinear,
        p1: &BitLinear,
        input: &[f32],
        q_scratch: &mut [i8],
        output_concat: &mut [f32],
    ) {
        let cols = p0.in_features();
        assert_eq!(input.len(), cols);
        assert_eq!(p1.in_features(), cols);
        let q_slice = &mut q_scratch[..cols];
        let act_scale = quantize_absmax_into(input, q_slice);
        let specs = [
            (&p0.weights, p0.weight_scale),
            (&p1.weights, p1.weight_scale),
        ];
        p0.effective_backend().ternary_matvec_fused_scaled(
            q_slice,
            act_scale,
            &specs,
            output_concat,
        );
    }

    /// Zero-allocation fused forward pass for 3 sibling projections sharing `input` (`Q + K + V`).
    #[inline]
    pub fn forward_fused3_into(
        p0: &BitLinear,
        p1: &BitLinear,
        p2: &BitLinear,
        input: &[f32],
        q_scratch: &mut [i8],
        output_concat: &mut [f32],
    ) {
        let cols = p0.in_features();
        assert_eq!(input.len(), cols);
        assert_eq!(p1.in_features(), cols);
        assert_eq!(p2.in_features(), cols);
        let q_slice = &mut q_scratch[..cols];
        let act_scale = quantize_absmax_into(input, q_slice);
        let specs = [
            (&p0.weights, p0.weight_scale),
            (&p1.weights, p1.weight_scale),
            (&p2.weights, p2.weight_scale),
        ];
        p0.effective_backend().ternary_matvec_fused_scaled(
            q_slice,
            act_scale,
            &specs,
            output_concat,
        );
    }

    /// Batched GEMM forward pass using pre-quantized batch activations `[batch_size, in_features]`.
    #[inline]
    pub fn forward_prequantized_batch_into(
        &self,
        inputs_q: &[i8],
        act_scales: &[f32],
        batch_size: usize,
        output: &mut [f32],
    ) {
        self.effective_backend().ternary_matmul_batch_scaled_into(
            &self.weights,
            inputs_q,
            act_scales,
            self.weight_scale,
            batch_size,
            output,
        );
    }

    /// Batched GEMM forward pass into a preallocated output slice `[batch_size, out_features]`.
    pub fn forward_batch_into(
        &self,
        inputs: &[f32],
        batch_size: usize,
        q_scratch: &mut [i8],
        scale_scratch: &mut [f32],
        output: &mut [f32],
    ) {
        let cols = self.in_features();
        assert_eq!(inputs.len(), batch_size * cols);
        let q_slice = &mut q_scratch[..inputs.len()];
        let s_slice = &mut scale_scratch[..batch_size];
        quantize_per_token_into(inputs, cols, q_slice, s_slice);
        self.forward_prequantized_batch_into(q_slice, s_slice, batch_size, output);
    }

    /// Forward pass returning a FloatTensor.
    pub fn forward_tensor(&self, input: &FloatTensor) -> FloatTensor {
        assert_eq!(input.shape().len(), 1, "expected 1D input");
        let out = self.forward(input.data());
        FloatTensor::new(out, vec![self.out_features()])
    }

    /// Batch forward pass for multiple vectors.
    pub fn forward_batch(&self, inputs: &[f32], batch_size: usize) -> Vec<Vec<f32>> {
        let in_features = self.in_features();
        let out_features = self.out_features();
        assert_eq!(inputs.len(), batch_size * in_features);
        if batch_size == 0 {
            return Vec::new();
        }
        let mut q_buf = vec![0i8; batch_size * in_features];
        let mut s_buf = vec![0.0f32; batch_size];
        let mut flat_out = vec![0.0f32; batch_size * out_features];
        self.forward_batch_into(inputs, batch_size, &mut q_buf, &mut s_buf, &mut flat_out);
        flat_out
            .chunks_exact(out_features)
            .map(|c| c.to_vec())
            .collect()
    }

    /// Access the underlying weights (for inspection/testing).
    pub fn weights(&self) -> &TernaryTensor {
        &self.weights
    }

    /// The weight scale factor γ.
    pub fn weight_scale(&self) -> f32 {
        self.weight_scale
    }
}

impl std::fmt::Debug for BitLinear {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "BitLinear({}→{}, γ={:.6})",
            self.in_features(),
            self.out_features(),
            self.weight_scale,
        )
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tensor::Ternary;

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

    #[test]
    fn identity_forward() {
        let layer = make_bitlinear(&[1, 0, 0, 1], 2, 2, 1.0);
        let input = vec![1.0f32, 0.5];
        let output = layer.forward(&input);

        assert!((output[0] - 1.0).abs() < 0.02);
        assert!((output[1] - 0.5).abs() < 0.02);
    }

    #[test]
    fn negation_forward() {
        let layer = make_bitlinear(&[-1, 0, 0, -1], 2, 2, 1.0);
        let input = vec![1.0f32, 0.5];
        let output = layer.forward(&input);

        assert!((output[0] - -1.0).abs() < 0.02);
        assert!((output[1] - -0.5).abs() < 0.02);
    }

    #[test]
    fn scale_factor_applied() {
        let layer = make_bitlinear(&[1, 1, 1, 1], 1, 4, 0.1);
        let input = vec![1.0f32; 4];
        let output = layer.forward(&input);
        assert!((output[0] - 0.4).abs() < 0.05, "got {}", output[0]);
    }

    #[test]
    fn batch_forward() {
        let layer = make_bitlinear(&[1, -1], 1, 2, 1.0);
        let inputs = vec![1.0f32, 0.5, 0.0, 1.0];
        let outputs = layer.forward_batch(&inputs, 2);
        assert_eq!(outputs.len(), 2);
        assert!((outputs[0][0] - 0.5).abs() < 0.05);
        assert!((outputs[1][0] - -1.0).abs() < 0.05);
    }

    #[test]
    fn debug_format() {
        let layer = make_bitlinear(&[1, 0, 0, 1], 2, 2, 0.5);
        let debug = format!("{:?}", layer);
        assert!(debug.contains("BitLinear"));
        assert!(debug.contains("2→2"));
    }
}
