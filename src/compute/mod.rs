//! Compute backend abstraction for ternary inference.
//!
//! Provides a `ComputeBackend` trait that abstracts over hardware-specific
//! implementations (scalar, multi-core AVX-512, AVX2, ARM64 NEON, wgpu). The `detect()` function
//! auto-selects the fastest backend for the current hardware.

#[cfg(target_arch = "x86_64")]
pub mod avx2;
#[cfg(target_arch = "x86_64")]
pub mod avx512;
pub mod device;
#[cfg(feature = "gpu")]
pub mod gpu_model;
pub mod neon;
pub mod scalar;
#[cfg(feature = "gpu")]
pub mod wgpu_backend;

use crate::tensor::TernaryTensor;

/// Hardware-independent compute interface for ternary inference kernels.
///
/// Backends implement `ternary_matvec` and can optionally override the
/// zero-allocation scaled, fused-group, and batched GEMM methods to avoid
/// intermediate buffer allocations and redundant thread-pool barriers.
pub trait ComputeBackend: Send + Sync + std::fmt::Debug {
    /// Human-readable name for logging (e.g., "scalar", "avx2", "wgpu").
    fn name(&self) -> &str;

    /// Ternary matrix-vector product: y = W · x.
    ///
    /// `weights`: packed ternary (out_features × in_features).
    /// `input`: quantized 8-bit activations (in_features).
    /// Returns: i32 accumulator per output feature.
    fn ternary_matvec(&self, weights: &TernaryTensor, input: &[i8]) -> Vec<i32>;

    /// Zero-allocation scaled ternary matvec: `output[i] = (W · x)[i] as f32 * combined_scale`
    /// (applying per-block `f16` scales when `weights.has_block_scales()` is `true`).
    fn ternary_matvec_scaled_into(
        &self,
        weights: &TernaryTensor,
        input: &[i8],
        combined_scale: f32,
        output: &mut [f32],
    ) {
        assert_eq!(output.len(), weights.rows(), "output dimension mismatch");
        if weights.has_block_scales() {
            crate::ops::matmul::ternary_matvec_block_scaled_scalar(
                weights,
                input,
                combined_scale,
                output,
            );
            return;
        }
        let y_int = self.ternary_matvec(weights, input);
        for (dst, &acc) in output.iter_mut().zip(y_int.iter()) {
            *dst = acc as f32 * combined_scale;
        }
    }

    /// Fused multi-projection scaled matvec sharing the same quantized `input`
    /// (e.g. `Q + K + V` or `Gate + Up`).
    ///
    /// `specs` lists `(weights, weight_scale)` for each sibling projection; results
    /// are written contiguously into `output_concat`.
    fn ternary_matvec_fused_scaled(
        &self,
        input: &[i8],
        act_scale: f32,
        specs: &[(&TernaryTensor, f32)],
        output_concat: &mut [f32],
    ) {
        let mut offset = 0;
        for &(weights, weight_scale) in specs {
            let rows = weights.rows();
            self.ternary_matvec_scaled_into(
                weights,
                input,
                act_scale * weight_scale,
                &mut output_concat[offset..offset + rows],
            );
            offset += rows;
        }
        assert_eq!(offset, output_concat.len(), "fused output length mismatch");
    }

    /// Batched scaled ternary matmul (GEMM) for prompt prefill:
    /// `inputs_q` has shape `[batch_size, in_features]`, `act_scales` has length `batch_size`,
    /// and `output` has shape `[batch_size, out_features]`.
    fn ternary_matmul_batch_scaled_into(
        &self,
        weights: &TernaryTensor,
        inputs_q: &[i8],
        act_scales: &[f32],
        weight_scale: f32,
        batch_size: usize,
        output: &mut [f32],
    ) {
        let cols = weights.cols();
        let rows = weights.rows();
        assert_eq!(inputs_q.len(), batch_size * cols);
        assert_eq!(act_scales.len(), batch_size);
        assert_eq!(output.len(), batch_size * rows);

        for b in 0..batch_size {
            let x = &inputs_q[b * cols..(b + 1) * cols];
            let out = &mut output[b * rows..(b + 1) * rows];
            self.ternary_matvec_scaled_into(weights, x, act_scales[b] * weight_scale, out);
        }
    }

    /// RMS normalization: x_i * (w_i / rms), where rms = sqrt(mean(x²) + eps).
    fn rmsnorm(&self, input: &[f32], weight: &[f32], eps: f32) -> Vec<f32> {
        let n = input.len();
        let sum_sq: f32 = input.iter().map(|x| x * x).sum();
        let rms = (sum_sq / n as f32 + eps).sqrt();
        let inv_rms = 1.0 / rms;
        input
            .iter()
            .zip(weight)
            .map(|(&x, &w)| x * inv_rms * w)
            .collect()
    }

    /// Softmax over a slice.
    fn softmax(&self, input: &[f32]) -> Vec<f32> {
        let max = input.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let exps: Vec<f32> = input.iter().map(|&x| (x - max).exp()).collect();
        let sum: f32 = exps.iter().sum();
        exps.iter().map(|&e| e / sum).collect()
    }

    /// Element-wise multiply: out[i] = a[i] * b[i].
    fn elementwise_mul(&self, a: &[f32], b: &[f32]) -> Vec<f32> {
        a.iter().zip(b).map(|(&x, &y)| x * y).collect()
    }
}

/// Capability flags detected at runtime.
#[derive(Debug, Clone, Copy)]
pub struct CpuFeatures {
    pub avx2: bool,
    pub avx512f: bool,
    pub avx512bw: bool,
    pub fma: bool,
    pub f16c: bool,
    pub neon: bool,
}

impl CpuFeatures {
    /// Whether both `avx512f` and `avx512bw` (required for 512-bit byte/word ternary kernels) are available.
    #[inline]
    pub fn has_avx512(&self) -> bool {
        self.avx512f && self.avx512bw
    }

    /// Detect CPU features using `std::arch::is_x86_feature_detected` (x86)
    /// or compile-time target detection (ARM).
    pub fn detect() -> Self {
        #[cfg(target_arch = "x86_64")]
        {
            Self {
                avx2: std::arch::is_x86_feature_detected!("avx2"),
                avx512f: std::arch::is_x86_feature_detected!("avx512f"),
                avx512bw: std::arch::is_x86_feature_detected!("avx512bw"),
                fma: std::arch::is_x86_feature_detected!("fma"),
                f16c: std::arch::is_x86_feature_detected!("f16c"),
                neon: false,
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            Self {
                avx2: false,
                avx512f: false,
                avx512bw: false,
                fma: false,
                f16c: false,
                neon: true,
            }
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        {
            Self {
                avx2: false,
                avx512f: false,
                avx512bw: false,
                fma: false,
                f16c: false,
                neon: false,
            }
        }
    }
}

/// Environment variable for explicitly selecting a compute backend.
pub const BACKEND_ENV: &str = "TERNARY_BACKEND";

/// Construct a backend by name (`scalar`, `avx2`, `avx512`, `neon`, or `wgpu`/`gpu`).
///
/// Returns `None` when the name is unknown or the required hardware/feature
/// is unavailable. Backend choice is independent of model-level GPU residency.
pub fn backend_by_name(name: &str) -> Option<std::sync::Arc<dyn ComputeBackend>> {
    match name.trim().to_ascii_lowercase().as_str() {
        "scalar" => Some(std::sync::Arc::new(scalar::ScalarBackend)),
        #[cfg(target_arch = "x86_64")]
        "avx2" if std::arch::is_x86_feature_detected!("avx2") => {
            Some(std::sync::Arc::new(avx2::Avx2Backend))
        }
        #[cfg(target_arch = "x86_64")]
        "avx512" | "avx-512" if avx512::Avx512Backend::is_supported() => {
            Some(std::sync::Arc::new(avx512::Avx512Backend))
        }
        #[cfg(target_arch = "aarch64")]
        "neon" => Some(std::sync::Arc::new(neon::NeonBackend)),
        #[cfg(feature = "gpu")]
        "wgpu" | "gpu" => wgpu_backend::WgpuBackend::try_new()
            .map(|gpu| std::sync::Arc::new(gpu) as std::sync::Arc<dyn ComputeBackend>),
        _ => None,
    }
}

/// Auto-detect the fastest available compute backend.
///
/// Priority:
/// 1. Discrete GPU (`WgpuBackend` + full VRAM-resident `GpuModelRunner`) when available.
/// 2. Multi-core CPU SIMD (`Avx512Backend` / `Avx2Backend` / `NeonBackend`) — preferred over
///    integrated GPUs that share system RAM bandwidth with the CPU.
/// 3. Integrated GPU (`WgpuBackend`) when no fast CPU SIMD is available.
/// 4. Portable scalar CPU fallback.
pub fn detect() -> std::sync::Arc<dyn ComputeBackend> {
    let features = CpuFeatures::detect();
    tracing::info!(?features, "detecting compute backend");

    if let Ok(name) = std::env::var(BACKEND_ENV) {
        match backend_by_name(&name) {
            Some(backend) => {
                tracing::info!(backend = backend.name(), "backend pinned via {BACKEND_ENV}");
                return backend;
            }
            None => tracing::warn!(
                backend = name,
                "requested backend unavailable; using auto-detect"
            ),
        }
    }

    #[cfg(feature = "gpu")]
    if let Some(gpu) = wgpu_backend::WgpuBackend::try_new_discrete() {
        tracing::info!("using discrete GPU wgpu compute backend (VRAM-resident)");
        return std::sync::Arc::new(gpu);
    }

    #[cfg(target_arch = "x86_64")]
    if features.has_avx512() {
        tracing::info!("using multi-core AVX-512 compute backend");
        return std::sync::Arc::new(avx512::Avx512Backend);
    }

    #[cfg(target_arch = "x86_64")]
    if features.avx2 {
        tracing::info!("using multi-core AVX2 compute backend");
        return std::sync::Arc::new(avx2::Avx2Backend);
    }

    #[cfg(target_arch = "aarch64")]
    if features.neon {
        tracing::info!("using multi-core ARM64 NEON compute backend");
        return std::sync::Arc::new(neon::NeonBackend);
    }

    #[cfg(feature = "gpu")]
    if let Some(gpu) = wgpu_backend::WgpuBackend::try_new() {
        tracing::info!("no fast CPU SIMD detected, falling back to wgpu backend");
        return std::sync::Arc::new(gpu);
    }

    tracing::info!("using scalar compute backend");
    std::sync::Arc::new(scalar::ScalarBackend)
}

/// Auto-detect the fastest CPU-only backend (skip GPU).
pub fn detect_cpu_only() -> std::sync::Arc<dyn ComputeBackend> {
    let features = CpuFeatures::detect();

    #[cfg(target_arch = "x86_64")]
    if features.has_avx512() {
        return std::sync::Arc::new(avx512::Avx512Backend);
    }

    #[cfg(target_arch = "x86_64")]
    if features.avx2 {
        return std::sync::Arc::new(avx2::Avx2Backend);
    }

    #[cfg(target_arch = "aarch64")]
    if features.neon {
        return std::sync::Arc::new(neon::NeonBackend);
    }

    std::sync::Arc::new(scalar::ScalarBackend)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detect_returns_backend() {
        let backend = detect();
        let name = backend.name();
        assert!(!name.is_empty());
        eprintln!("detected backend: {name}");
    }

    #[test]
    fn backend_by_name_validates_and_ignores_case() {
        assert_eq!(backend_by_name(" ScAlAr ").unwrap().name(), "scalar");
        assert!(backend_by_name("not-a-backend").is_none());
        let f = CpuFeatures::detect();
        assert_eq!(backend_by_name("avx512").is_some(), f.has_avx512());
        assert_eq!(backend_by_name("avx-512").is_some(), f.has_avx512());
        assert_eq!(backend_by_name("neon").is_some(), f.neon);
    }

    #[test]
    fn cpu_features_detect() {
        let f = CpuFeatures::detect();
        eprintln!(
            "CPU features: avx2={}, avx512f={}, fma={}, f16c={}, neon={}",
            f.avx2, f.avx512f, f.fma, f.f16c, f.neon
        );
    }

    #[test]
    fn default_rmsnorm() {
        let backend = scalar::ScalarBackend;
        let input = vec![1.0, 2.0, 3.0, 4.0];
        let weight = vec![1.0; 4];
        let result = backend.rmsnorm(&input, &weight, 1e-6);
        let rms = (7.5f32 + 1e-6).sqrt();
        for (i, &v) in result.iter().enumerate() {
            let expected = input[i] / rms;
            assert!(
                (v - expected).abs() < 1e-5,
                "rmsnorm[{i}]: expected {expected}, got {v}"
            );
        }
    }

    #[test]
    fn default_softmax() {
        let backend = scalar::ScalarBackend;
        let result = backend.softmax(&[1.0, 2.0, 3.0]);
        let sum: f32 = result.iter().sum();
        assert!((sum - 1.0).abs() < 1e-5);
        assert!(result[2] > result[1]);
        assert!(result[1] > result[0]);
    }
}
