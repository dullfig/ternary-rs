//! MultiSlice / `uni-graph` engine capability report, FIPS 180-4 SHA-256, and `<100ms`
//! header-only `--probe-json` (`schema_version: 1`) GGUF fit scanner.

use std::collections::BTreeSet;
use std::fs::File;
use std::io::{self, Read};
use std::path::{Path, PathBuf};

use crate::compute::device::{
    compute_usable_vram_bytes, GpuDeviceType, HardwareInfo, DEFAULT_FALLBACK_VRAM_BYTES,
};
use crate::compute::BACKEND_ENV;
use crate::gguf::{GgmlType, GgufError, GgufFile};
use crate::server::json_escape;

/// Maximum tokens per GPU dispatch batch (`src/compute/gpu_model.rs`).
const MAX_GPU_BATCH: u64 = 64;

/// Context tiers evaluated in descending order for `recommended_context`.
const CONTEXT_TIERS: [u64; 5] = [32768, 16384, 8192, 4096, 2048];

/// Engine version advertised by `GET /v1/capabilities` and `--probe-json`.
pub(crate) const ENGINE_VERSION: &str = env!("CARGO_PKG_VERSION");

/// Render the shared `"features"` JSON object used in both `GET /v1/capabilities` and `--probe-json`.
pub(crate) fn features_json_object() -> &'static str {
    "{\"streaming\":true,\"tools\":true,\"response_format\":true,\"tokenize\":true,\"prefix_cache\":true,\"ram_parking\":false,\"time_slice\":false}"
}

/// Render the complete `GET /v1/capabilities` JSON payload matching Cortex PR #36.
pub(crate) fn capabilities_json() -> String {
    format!(
        "{{\"engine\":\"ternary-rs\",\"version\":\"{}\",\"formats\":[\"gguf\"],\"architectures\":[\"bitnet\",\"llama\",\"falcon3\",\"qwen3\"],\"quantizations\":[\"I2_S\",\"TQ1_0\",\"TQ2_0\",\"Q2_0\",\"PQ2_0\"],\"features\":{}}}",
        json_escape(ENGINE_VERSION),
        features_json_object()
    )
}

/// Execute a fast (`<100ms`), header-only hardware and GGUF model fit scan matching
/// Cortex PR #36 / MultiSlice `schema_version: 1`.
pub(crate) fn probe_json(models_dir: Option<&Path>, model_files: &[PathBuf]) -> String {
    let hw = HardwareInfo::detect_fast();
    let os = match std::env::consts::OS {
        "windows" => "windows",
        "macos" => "macos",
        _ => "linux",
    };

    // Filter out CPU/software fallback adapters (e.g. Microsoft Basic Render Driver / llvmpipe).
    let hw_gpus: Vec<_> = hw
        .gpus
        .iter()
        .filter(|g| g.device_type != GpuDeviceType::Software && !g.is_software_fallback)
        .collect();

    let forced_backend = std::env::var(BACKEND_ENV)
        .ok()
        .map(|s| s.trim().to_ascii_lowercase());

    let has_fast_cpu_simd =
        hw.cpu_features.has_avx512() || hw.cpu_features.avx2 || hw.cpu_features.neon;

    // Mirror `compute::detect()` selection priority between discrete GPU, CPU SIMD, and integrated GPU.
    let selected_gpu_index: Option<usize> = match forced_backend.as_deref() {
        Some("scalar" | "avx2" | "avx512" | "avx-512" | "neon") => None,
        Some("wgpu" | "gpu") => (!hw_gpus.is_empty()).then_some(0),
        _ => {
            if let Some(disc_idx) = hw_gpus
                .iter()
                .position(|g| g.device_type == GpuDeviceType::Discrete)
            {
                Some(disc_idx)
            } else if has_fast_cpu_simd || hw_gpus.is_empty() {
                None
            } else {
                Some(0)
            }
        }
    };

    let compute_device = if selected_gpu_index.is_some() {
        "gpu"
    } else {
        "cpu"
    };

    let mut os_vram_reserve_mb: u64 = if selected_gpu_index.is_some() {
        if os == "windows" {
            1024
        } else {
            512
        }
    } else {
        0
    };

    let mut gpus_json = Vec::with_capacity(hw_gpus.len());
    let mut selected_usable_bytes: u64 = 12 * 1024 * 1024 * 1024; // 12 GiB fallback host RAM budget on CPU-only

    for (idx, g) in hw_gpus.iter().enumerate() {
        let vram_total_mb = g.vram_bytes / (1024 * 1024);
        let usable_bytes = compute_usable_vram_bytes(
            (g.vram_bytes > 0).then_some(g.vram_bytes),
            g.vram_available_bytes,
            DEFAULT_FALLBACK_VRAM_BYTES,
        );
        let vram_usable_mb = usable_bytes / (1024 * 1024);
        let is_discrete = g.device_type == GpuDeviceType::Discrete;
        let is_software_fallback =
            g.is_software_fallback || g.device_type == GpuDeviceType::Software;
        if selected_gpu_index == Some(idx) {
            selected_usable_bytes = usable_bytes;
            if vram_total_mb >= vram_usable_mb && vram_total_mb > 0 {
                os_vram_reserve_mb = vram_total_mb - vram_usable_mb;
            }
        }
        gpus_json.push(format!(
            "{{\"index\":{},\"name\":\"{}\",\"backend\":\"{}\",\"device_type\":\"{}\",\"vram_total_mb\":{},\"vram_usable_mb\":{},\"is_discrete\":{},\"is_software_fallback\":{}}}",
            idx,
            json_escape(&g.name),
            json_escape(&g.backend.to_ascii_lowercase()),
            g.device_type,
            vram_total_mb,
            vram_usable_mb,
            is_discrete,
            is_software_fallback
        ));
    }

    // Collect candidate `.gguf` paths deterministically without duplicates.
    let mut candidate_paths: Vec<PathBuf> = Vec::new();
    let mut seen: BTreeSet<PathBuf> = BTreeSet::new();

    if let Some(dir) = models_dir {
        let mut dir_files = Vec::new();
        collect_gguf_files_in_dir(dir, &mut dir_files);
        dir_files.sort();
        for p in dir_files {
            let key = std::fs::canonicalize(&p).unwrap_or_else(|_| p.clone());
            if seen.insert(key) {
                candidate_paths.push(p);
            }
        }
    }

    for p in model_files {
        let key = std::fs::canonicalize(p).unwrap_or_else(|_| p.clone());
        if seen.insert(key) {
            candidate_paths.push(p.clone());
        }
    }

    let models_json: Vec<String> = candidate_paths
        .iter()
        .map(|p| probe_single_gguf(p, selected_gpu_index.is_some(), selected_usable_bytes))
        .collect();

    let sel_gpu_str = match selected_gpu_index {
        Some(idx) => idx.to_string(),
        None => "null".to_string(),
    };

    format!(
        "{{\"schema_version\":1,\"engine\":\"ternary-rs\",\"version\":\"{}\",\"os\":\"{}\",\"compute_device\":\"{}\",\"features\":{},\"os_vram_reserve_mb\":{},\"selected_gpu_index\":{},\"gpus\":[{}],\"models\":[{}]}}",
        json_escape(ENGINE_VERSION),
        os,
        compute_device,
        features_json_object(),
        os_vram_reserve_mb,
        sel_gpu_str,
        gpus_json.join(","),
        models_json.join(",")
    )
}

fn collect_gguf_files_in_dir(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_file() {
            let is_gguf = path
                .extension()
                .and_then(|e| e.to_str())
                .map(|e| e.eq_ignore_ascii_case("gguf"))
                .unwrap_or(false);
            if is_gguf {
                out.push(path);
            }
        }
    }
}

fn probe_single_gguf(path: &Path, on_gpu: bool, usable_budget_bytes: u64) -> String {
    let file_name = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_string();
    let path_str = path.to_string_lossy().to_string();
    let file_size_bytes = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
    let file_size_mb = file_size_bytes / (1024 * 1024);

    let gguf = match GgufFile::open(path) {
        Ok(g) => g,
        Err(err) => {
            let reason = match err {
                GgufError::UnsupportedTensorType(code) => format!(
                    "non-ternary quantization (GGML type code {code}); handled by dense GGUF engine"
                ),
                other => other.to_string(),
            };
            return unsupported_model_json(
                &file_name,
                &path_str,
                file_size_bytes,
                file_size_mb,
                &reason,
            );
        }
    };

    // Mutual exclusion with Cortex: require ternary linear projection weights (`I2_S`, `TQ1_0`, or `TQ2_0`).
    let ternary_q_type = gguf
        .tensor_info("blk.0.attn_q.weight")
        .map(|t| t.ggml_type)
        .or_else(|| {
            gguf.tensors()
                .values()
                .find(|t| t.name.starts_with("blk.") && t.shape.len() == 2)
                .map(|t| t.ggml_type)
        });

    let quantization = match ternary_q_type {
        Some(GgmlType::I2S) => "I2_S",
        Some(GgmlType::TQ1_0) => "TQ1_0",
        Some(GgmlType::TQ2_0) => "TQ2_0",
        Some(GgmlType::Q2_0) => "Q2_0",
        Some(GgmlType::PQ2_0) => "PQ2_0",
        Some(other) => {
            let reason = format!(
                "dense float GGUF ({other:?} linear weights); handled by dense GGUF engine"
            );
            return unsupported_model_json(
                &file_name,
                &path_str,
                file_size_bytes,
                file_size_mb,
                &reason,
            );
        }
        None => {
            return unsupported_model_json(
                &file_name,
                &path_str,
                file_size_bytes,
                file_size_mb,
                "missing transformer block weight tensors (blk.*.weight)",
            );
        }
    };

    let config = match gguf.model_config() {
        Ok(c) => c,
        Err(e) => {
            return unsupported_model_json(
                &file_name,
                &path_str,
                file_size_bytes,
                file_size_mb,
                &format!("missing or invalid model hyperparameters: {e}"),
            );
        }
    };

    let raw_arch = gguf
        .get_metadata("general.architecture")
        .and_then(|v| v.as_str())
        .unwrap_or("llama");
    let pre_tok = gguf
        .get_metadata("tokenizer.ggml.pre")
        .and_then(|v| v.as_str())
        .unwrap_or("");
    let has_sub_norms = gguf.tensor_info("blk.0.attn_sub_norm.weight").is_some()
        || gguf.tensor_info("blk.0.ffn_sub_norm.weight").is_some();
    let model_name = config.model_name.clone().unwrap_or_else(|| {
        path.file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("ternary-model")
            .to_string()
    });

    let architecture = if raw_arch.contains("bitnet") || has_sub_norms {
        "bitnet"
    } else if raw_arch.starts_with("qwen") || pre_tok.starts_with("qwen") {
        "qwen3"
    } else if pre_tok.contains("falcon") || model_name.to_ascii_lowercase().contains("falcon") {
        "falcon3"
    } else {
        "llama"
    };

    let embed_dim = config.embedding_dim as u64;
    let n_layers = config.n_layers as u64;
    let n_heads = config.n_heads as u64;
    let n_kv_heads = config.n_kv_heads as u64;
    let head_dim = config.head_dim as u64;
    let q_dim = n_heads * head_dim;
    let kv_dim = n_kv_heads * head_dim;
    let inter = config.intermediate_size as u64;
    let vocab = config.vocab_size as u64;

    // Resident GPU weight footprint: all block weights + output_norm + output head (`f16` or ternary).
    // When `output.weight` is untied (e.g. Falcon3-7B), `token_embd.weight` stays in host RAM!
    let has_untied_output = gguf.tensor_info("output.weight").is_some();
    let mut gpu_weight_bytes: u64 = 0;
    for info in gguf.tensors().values() {
        if info.name == "token_embd.weight" && has_untied_output && on_gpu {
            continue;
        }
        let is_vocab_head = info.name == "output.weight"
            || (info.name == "token_embd.weight" && !has_untied_output);
        let bytes = match info.ggml_type {
            // `GpuModelRunner` packs float output heads as IEEE `f16` (2 bytes/elem) in VRAM.
            GgmlType::F32 | GgmlType::F16 | GgmlType::BF16 if is_vocab_head && on_gpu => {
                info.n_elements * 2
            }
            GgmlType::F32 => info.n_elements * 4,
            GgmlType::F16 | GgmlType::BF16 => info.n_elements * 2,
            GgmlType::I2S => info.n_elements.div_ceil(4) + 4,
            GgmlType::TQ1_0 => info.n_elements.div_ceil(256) * 54,
            GgmlType::TQ2_0 => info.n_elements.div_ceil(256) * 66,
            GgmlType::Q2_0 | GgmlType::PQ2_0 => {
                gguf.resolved_tensor_layout(info, Some(file_size_bytes)).0 as u64
            }
        };
        gpu_weight_bytes += bytes;
    }
    let weights_heap_mb = gpu_weight_bytes.div_ceil(1024 * 1024);

    // Shared GPU/CPU batch scratch buffers (`MAX_GPU_BATCH = 64` in `GpuModelRunner`).
    let max_dim = embed_dim.max(q_dim).max(inter);
    let scratch_bytes: u64 = if on_gpu {
        MAX_GPU_BATCH * embed_dim * 4 // hidden_buf
            + MAX_GPU_BATCH * embed_dim * 4 // final_normed_buf
            + MAX_GPU_BATCH * max_dim // act_q_buf
            + MAX_GPU_BATCH * (q_dim + 2 * kv_dim) * 4 // qkv_buf
            + MAX_GPU_BATCH * q_dim * 4 // attn_out_buf
            + MAX_GPU_BATCH * 2 * inter * 4 // gate_up_buf
            + MAX_GPU_BATCH * vocab * 4 * 2 // logits_buf + staging_logits_buf
    } else {
        (embed_dim * 4 + max_dim + (q_dim + 2 * kv_dim + 2 * inter + vocab) * 4) * 4
    };
    let scratch_mb = scratch_bytes.div_ceil(1024 * 1024);

    // KV cache bytes per token: packed IEEE `f16` (`2` B/elem) in VRAM on GPU, `f32` (`4` B/elem) on CPU.
    let kv_elem_bytes: u64 = if on_gpu { 2 } else { 4 };
    let kv_bytes_per_token = n_layers * 2 * kv_dim * kv_elem_bytes;
    let kv_mb_at_4096 = (kv_bytes_per_token * 4096).div_ceil(1024 * 1024);
    let kv_mb_at_8192 = (kv_bytes_per_token * 8192).div_ceil(1024 * 1024);

    // 1-pass coalesced Online-Softmax WGSL attention uses shared SRAM only (`0` VRAM `scores_buf`).
    let scores_bytes_per_pos = if on_gpu { 0 } else { 4 * n_heads };
    let per_pos_total_bytes = (kv_bytes_per_token + scores_bytes_per_pos).max(1);

    let fixed_bytes = gpu_weight_bytes.saturating_add(scratch_bytes);
    let max_context_1_slot = if usable_budget_bytes > fixed_bytes {
        (usable_budget_bytes - fixed_bytes) / per_pos_total_bytes
    } else {
        0
    };
    let max_context_4_slots = max_context_1_slot / 4;

    let recommended_context = CONTEXT_TIERS
        .iter()
        .copied()
        .find(|&tier| tier <= max_context_1_slot)
        .unwrap_or(0);

    let fit = if max_context_1_slot >= 16384 {
        "green"
    } else if max_context_1_slot >= 2048 {
        "amber"
    } else {
        "red"
    };

    let budget_mb = usable_budget_bytes / (1024 * 1024);
    let mem_kind = if on_gpu {
        "usable VRAM"
    } else {
        "host RAM budget"
    };
    let fit_reason = if max_context_1_slot >= 2048 {
        format!(
            "Fits in {budget_mb} MB {mem_kind} ({weights_heap_mb} MB weights + {scratch_mb} MB scratch, up to {max_context_1_slot} ctx)"
        )
    } else {
        format!(
            "Insufficient {mem_kind} ({budget_mb} MB available vs {weights_heap_mb} MB weights + {scratch_mb} MB scratch)"
        )
    };

    format!(
        "{{\"file_name\":\"{}\",\"path\":\"{}\",\"file_size_bytes\":{},\"file_size_mb\":{},\"supported\":true,\"architecture\":\"{}\",\"quantization\":\"{}\",\"model_name\":\"{}\",\"n_layers\":{},\"n_heads\":{},\"n_kv_heads\":{},\"head_dim\":{},\"trained_context_length\":{},\"gpu_weight_bytes\":{},\"weights_heap_mb\":{},\"scratch_mb\":{},\"kv_bytes_per_token\":{},\"kv_mb_at_4096\":{},\"kv_mb_at_8192\":{},\"max_context_1_slot\":{},\"max_context_4_slots\":{},\"recommended_context\":{},\"fit\":\"{}\",\"fit_reason\":\"{}\"}}",
        json_escape(&file_name),
        json_escape(&path_str),
        file_size_bytes,
        file_size_mb,
        json_escape(architecture),
        json_escape(quantization),
        json_escape(&model_name),
        config.n_layers,
        config.n_heads,
        config.n_kv_heads,
        config.head_dim,
        config.context_length,
        gpu_weight_bytes,
        weights_heap_mb,
        scratch_mb,
        kv_bytes_per_token,
        kv_mb_at_4096,
        kv_mb_at_8192,
        max_context_1_slot,
        max_context_4_slots,
        recommended_context,
        fit,
        json_escape(&fit_reason)
    )
}

fn unsupported_model_json(
    file_name: &str,
    path_str: &str,
    file_size_bytes: u64,
    file_size_mb: u64,
    reason: &str,
) -> String {
    format!(
        "{{\"file_name\":\"{}\",\"path\":\"{}\",\"file_size_bytes\":{},\"file_size_mb\":{},\"supported\":false,\"unsupported_reason\":\"{}\",\"gpu_weight_bytes\":0,\"weights_heap_mb\":0,\"scratch_mb\":0,\"kv_bytes_per_token\":0,\"kv_mb_at_4096\":0,\"kv_mb_at_8192\":0,\"max_context_1_slot\":0,\"max_context_4_slots\":0,\"recommended_context\":0,\"fit\":\"red\",\"fit_reason\":\"{}\"}}",
        json_escape(file_name),
        json_escape(path_str),
        file_size_bytes,
        file_size_mb,
        json_escape(reason),
        json_escape(reason)
    )
}

// ---------------------------------------------------------------------------
// Zero-dependency FIPS 180-4 SHA-256 (for `/v1/models` `weights_sha256`)
// ---------------------------------------------------------------------------

const SHA256_K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

struct Sha256 {
    state: [u32; 8],
    buf: [u8; 64],
    buf_len: usize,
    total_bytes: u64,
}

impl Sha256 {
    fn new() -> Self {
        Self {
            state: [
                0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
                0x5be0cd19,
            ],
            buf: [0u8; 64],
            buf_len: 0,
            total_bytes: 0,
        }
    }

    fn update(&mut self, mut data: &[u8]) {
        self.total_bytes += data.len() as u64;
        if self.buf_len > 0 {
            let need = 64 - self.buf_len;
            if data.len() < need {
                self.buf[self.buf_len..self.buf_len + data.len()].copy_from_slice(data);
                self.buf_len += data.len();
                return;
            }
            self.buf[self.buf_len..64].copy_from_slice(&data[..need]);
            let block = self.buf;
            self.compress(&block);
            self.buf_len = 0;
            data = &data[need..];
        }

        let mut chunks = data.chunks_exact(64);
        for block in &mut chunks {
            self.compress(block.try_into().unwrap());
        }
        let rem = chunks.remainder();
        if !rem.is_empty() {
            self.buf[..rem.len()].copy_from_slice(rem);
            self.buf_len = rem.len();
        }
    }

    fn compress(&mut self, block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for (i, chunk) in block.chunks_exact(4).enumerate() {
            w[i] = u32::from_be_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }

        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = self.state;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(SHA256_K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }

        self.state[0] = self.state[0].wrapping_add(a);
        self.state[1] = self.state[1].wrapping_add(b);
        self.state[2] = self.state[2].wrapping_add(c);
        self.state[3] = self.state[3].wrapping_add(d);
        self.state[4] = self.state[4].wrapping_add(e);
        self.state[5] = self.state[5].wrapping_add(f);
        self.state[6] = self.state[6].wrapping_add(g);
        self.state[7] = self.state[7].wrapping_add(h);
    }

    fn finalize_hex(mut self) -> String {
        let bit_len = self.total_bytes.wrapping_mul(8);
        self.buf[self.buf_len] = 0x80;
        self.buf_len += 1;

        if self.buf_len > 56 {
            self.buf[self.buf_len..64].fill(0);
            let block = self.buf;
            self.compress(&block);
            self.buf_len = 0;
        }
        self.buf[self.buf_len..56].fill(0);
        self.buf[56..64].copy_from_slice(&bit_len.to_be_bytes());
        let block = self.buf;
        self.compress(&block);

        let mut out = String::with_capacity(64);
        for word in self.state {
            out.push_str(&format!("{word:08x}"));
        }
        out
    }
}

/// Compute the lowercase hex SHA-256 digest of an in-memory byte slice.
#[cfg(test)]
pub(crate) fn sha256_bytes(data: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(data);
    hasher.finalize_hex()
}

/// Stream a file from disk in 1 MiB chunks and return its lowercase hex SHA-256 digest.
pub(crate) fn sha256_file(path: &Path) -> io::Result<String> {
    let mut file = File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 1024 * 1024];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hasher.finalize_hex())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::server::parse_json_bytes;
    use std::io::Write;

    #[test]
    fn sha256_matches_nist_fips_180_4_vectors() {
        assert_eq!(
            sha256_bytes(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_bytes(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            sha256_bytes(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
    }

    #[test]
    fn probe_json_accepts_ternary_gguf_and_rejects_dense_float_and_kquant_ggufs() {
        let dir = tempfile::tempdir().expect("temp probe dir");

        // 1. Supported ternary I2_S GGUF (`supported: true`)
        let ternary_path = dir.path().join("mini-bitnet-i2s.gguf");
        {
            let mut f = File::create(&ternary_path).unwrap();
            f.write_all(&build_header_only_gguf("bitnet", 36)).unwrap(); // 36 = I2_S
        }

        // 2. Dense F16 GGUF (`supported: false` -> Cortex claims it)
        let dense_f16_path = dir.path().join("dense-f16.gguf");
        {
            let mut f = File::create(&dense_f16_path).unwrap();
            f.write_all(&build_header_only_gguf("llama", 1)).unwrap(); // 1 = F16
        }

        // 3. K-quant Q4_K GGUF (`supported: false` -> Cortex claims it)
        let q4k_path = dir.path().join("llama-q4_k.gguf");
        {
            let mut f = File::create(&q4k_path).unwrap();
            f.write_all(&build_header_only_gguf("llama", 12)).unwrap(); // 12 = Q4_K
        }

        // 4. Qwen3 + PrismML PQ2_0 GGUF (`supported: true`, `architecture: "qwen3"`, `quantization: "PQ2_0"`)
        let bonsai_path = dir.path().join("ternary-bonsai-8b-pq2_0.gguf");
        {
            let mut f = File::create(&bonsai_path).unwrap();
            f.write_all(&build_header_only_gguf("qwen3", 142)).unwrap(); // 142 = PQ2_0
        }

        let raw_json = probe_json(Some(dir.path()), &[]);
        let parsed = parse_json_bytes(raw_json.as_bytes()).expect("valid probe JSON");
        assert_eq!(parsed.get("schema_version").unwrap().as_f64(), Some(1.0));
        assert_eq!(parsed.get("engine").unwrap().as_str(), Some("ternary-rs"));
        assert!(parsed.get("features").is_some());
        assert!(matches!(
            parsed.get("compute_device").unwrap().as_str(),
            Some("gpu" | "cpu")
        ));
        let gpus = parsed.get("gpus").unwrap().as_array().unwrap();
        for gpu in gpus {
            assert!(gpu.get("vram_total_mb").unwrap().as_f64().is_some());
            assert!(gpu.get("vram_usable_mb").unwrap().as_f64().is_some());
            assert!(gpu.get("is_discrete").unwrap().as_bool().is_some());
            assert_eq!(
                gpu.get("is_software_fallback").unwrap().as_bool(),
                Some(false)
            );
        }

        let models = parsed.get("models").unwrap().as_array().unwrap();
        assert_eq!(models.len(), 4);

        // Sorted alphabetically: `dense-f16.gguf`, `llama-q4_k.gguf`, `mini-bitnet-i2s.gguf`, `ternary-bonsai-8b-pq2_0.gguf`
        assert_eq!(
            models[0].get("file_name").unwrap().as_str(),
            Some("dense-f16.gguf")
        );
        assert_eq!(models[0].get("supported").unwrap().as_bool(), Some(false));
        assert_eq!(models[0].get("fit").unwrap().as_str(), Some("red"));

        assert_eq!(
            models[1].get("file_name").unwrap().as_str(),
            Some("llama-q4_k.gguf")
        );
        assert_eq!(models[1].get("supported").unwrap().as_bool(), Some(false));
        assert_eq!(models[1].get("fit").unwrap().as_str(), Some("red"));

        assert_eq!(
            models[2].get("file_name").unwrap().as_str(),
            Some("mini-bitnet-i2s.gguf")
        );
        assert_eq!(models[2].get("supported").unwrap().as_bool(), Some(true));
        assert_eq!(
            models[2].get("quantization").unwrap().as_str(),
            Some("I2_S")
        );
        assert_eq!(
            models[2].get("architecture").unwrap().as_str(),
            Some("bitnet")
        );
        assert_eq!(
            models[2].get("trained_context_length").unwrap().as_f64(),
            Some(4096.0)
        );

        assert_eq!(
            models[3].get("file_name").unwrap().as_str(),
            Some("ternary-bonsai-8b-pq2_0.gguf")
        );
        assert_eq!(models[3].get("supported").unwrap().as_bool(), Some(true));
        assert_eq!(
            models[3].get("quantization").unwrap().as_str(),
            Some("PQ2_0")
        );
        assert_eq!(
            models[3].get("architecture").unwrap().as_str(),
            Some("qwen3")
        );
    }

    fn build_header_only_gguf(arch: &str, linear_type_code: u32) -> Vec<u8> {
        let mut meta: Vec<(String, u32, Vec<u8>)> = Vec::new();
        let push_str = |m: &mut Vec<(String, u32, Vec<u8>)>, k: &str, v: &str| {
            let mut b = Vec::new();
            b.extend_from_slice(&(v.len() as u64).to_le_bytes());
            b.extend_from_slice(v.as_bytes());
            m.push((k.to_string(), 8, b));
        };
        let push_u32 = |m: &mut Vec<(String, u32, Vec<u8>)>, k: &str, v: u32| {
            m.push((k.to_string(), 4, v.to_le_bytes().to_vec()));
        };
        let push_f32 = |m: &mut Vec<(String, u32, Vec<u8>)>, k: &str, v: f32| {
            m.push((k.to_string(), 6, v.to_le_bytes().to_vec()));
        };

        push_str(&mut meta, "general.architecture", arch);
        push_u32(&mut meta, &format!("{arch}.vocab_size"), 128);
        push_u32(&mut meta, &format!("{arch}.embedding_length"), 128);
        push_u32(&mut meta, &format!("{arch}.block_count"), 2);
        push_u32(&mut meta, &format!("{arch}.attention.head_count"), 2);
        push_u32(&mut meta, &format!("{arch}.attention.head_count_kv"), 2);
        push_u32(&mut meta, &format!("{arch}.context_length"), 4096);
        push_u32(&mut meta, &format!("{arch}.feed_forward_length"), 256);
        push_f32(&mut meta, &format!("{arch}.rope.freq_base"), 10000.0);
        push_f32(
            &mut meta,
            &format!("{arch}.attention.layer_norm_rms_epsilon"),
            1e-5,
        );

        let tensors = [
            ("token_embd.weight", [128u64, 128u64], 1u32),
            ("blk.0.attn_q.weight", [128u64, 128u64], linear_type_code),
        ];

        let mut out = Vec::new();
        out.extend_from_slice(&0x46554747u32.to_le_bytes());
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        out.extend_from_slice(&(meta.len() as u64).to_le_bytes());
        for (k, ty, bytes) in &meta {
            out.extend_from_slice(&(k.len() as u64).to_le_bytes());
            out.extend_from_slice(k.as_bytes());
            out.extend_from_slice(&ty.to_le_bytes());
            out.extend_from_slice(bytes);
        }
        for (name, shape, ty) in &tensors {
            out.extend_from_slice(&(name.len() as u64).to_le_bytes());
            out.extend_from_slice(name.as_bytes());
            out.extend_from_slice(&2u32.to_le_bytes());
            out.extend_from_slice(&shape[1].to_le_bytes());
            out.extend_from_slice(&shape[0].to_le_bytes());
            out.extend_from_slice(&ty.to_le_bytes());
            out.extend_from_slice(&0u64.to_le_bytes());
        }
        out.resize(out.len().div_ceil(32) * 32, 0);
        out
    }
}
