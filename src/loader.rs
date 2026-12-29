//! Model loader — wires GGUF tensor data into a live TransformerModel.
//!
//! LLaMA/BitNet GGUF tensor naming convention:
//!
//! - `token_embd.weight` — embedding table (float)
//! - `blk.{i}.attn_q.weight` — Q projection (ternary)
//! - `blk.{i}.attn_k.weight` — K projection (ternary)
//! - `blk.{i}.attn_v.weight` — V projection (ternary)
//! - `blk.{i}.attn_output.weight` — O projection (ternary)
//! - `blk.{i}.ffn_gate.weight` — SwiGLU gate (ternary)
//! - `blk.{i}.ffn_up.weight` — SwiGLU up (ternary)
//! - `blk.{i}.ffn_down.weight` — SwiGLU down (ternary)
//! - `blk.{i}.attn_norm.weight` — attention RMSNorm (float)
//! - `blk.{i}.ffn_norm.weight` — FFN RMSNorm (float)
//! - `blk.{i}.attn_sub_norm.weight` — post-attention sub-norm (BitNet b1.58)
//! - `blk.{i}.ffn_sub_norm.weight` — pre-down-projection sub-norm (BitNet b1.58)
//! - `output_norm.weight` — final RMSNorm (float)
//! - `output.weight` — output projection (ternary, or absent if tied)

use tracing::info;

use crate::compute;
use crate::gguf::{GgufError, GgufFile, ModelConfig};
use crate::layers::attention::MultiHeadAttention;
use crate::layers::bitlinear::BitLinear;
use crate::layers::model::{OutputProjection, TransformerModel};
use crate::layers::rmsnorm::RmsNorm;
use crate::layers::rope::{RoPE, RoPELayout};
use crate::layers::swiglu::{GateActivation, SwiGLU};
use crate::layers::transformer::TransformerBlock;
use crate::tokenizer::Tokenizer;

/// Environment variable name (`"TERNARY_ROPE_LAYOUT"`) overriding RoPE pair layout (`"interleaved"` or `"halved"`).
pub const ROPE_LAYOUT_ENV: &str = "TERNARY_ROPE_LAYOUT";

/// Bundle of a loaded `TransformerModel`, its `Tokenizer`, and extracted `ModelConfig` ready for inference.
pub struct LoadedModel {
    /// Loaded transformer model wired to the selected GPU-resident or multi-core CPU SIMD backend.
    pub model: TransformerModel,
    /// BPE tokenizer and chat-template formatter loaded from the GGUF header.
    pub tokenizer: Tokenizer,
    /// Model architecture hyperparameters extracted from the GGUF header.
    pub config: ModelConfig,
}

/// Load a GGUF v3 ternary transformer model and its BPE tokenizer from disk onto the fastest detected backend.
///
/// # Arguments
/// * `path` - filesystem path to the `.gguf` model file
///
/// # Errors
/// Returns `GgufError` if the file cannot be read, required metadata or tensor names are missing, or tensor types are unsupported.
pub fn load_model(path: &str) -> Result<LoadedModel, GgufError> {
    // Hardware detection and boot banner
    let hw = crate::compute::device::HardwareInfo::detect();
    hw.print_boot_banner();

    let gguf = GgufFile::open(path)?;
    let config = gguf.model_config()?;
    let tokenizer = Tokenizer::from_gguf(&gguf)?;

    let total_weight_mb = gguf.total_tensor_bytes() as f64 / (1024.0 * 1024.0);

    eprintln!(
        "  [boot] Model: {} layers, {} embed (head_dim={}), {} vocab, {:.0}MB weights",
        config.n_layers, config.embedding_dim, config.head_dim, config.vocab_size, total_weight_mb,
    );

    info!(
        vocab_size = config.vocab_size,
        embed_dim = config.embedding_dim,
        n_layers = config.n_layers,
        n_heads = config.n_heads,
        n_kv_heads = config.n_kv_heads,
        head_dim = config.head_dim,
        intermediate = config.intermediate_size,
        rope_theta = config.rope_theta,
        "loading model"
    );

    let n_heads = config.n_heads as usize;
    let n_kv_heads = config.n_kv_heads as usize;
    let head_dim = config.head_dim as usize;

    // Detect architecture string (used for RoPE and activation inference)
    let arch = gguf
        .get_metadata("general.architecture")
        .and_then(|v| v.as_str())
        .unwrap_or("llama");

    // Determine RoPE layout (with optional `TERNARY_ROPE_LAYOUT=interleaved|halved` override).
    // BitNet and Qwen2/Qwen3 models use halved (NeoX) RoPE convention, whereas LLaMA-family
    // converters (including Falcon3-7B-Instruct-1.58bit) use `general.architecture = "llama"`
    // with Q/K weight permutation (interleaved NORM RoPE).
    let default_halved_rope =
        config.rope_type == 2 || arch.contains("bitnet") || arch.starts_with("qwen");
    let rope_layout = if let Ok(raw) = std::env::var(ROPE_LAYOUT_ENV) {
        match raw.trim().to_ascii_lowercase().as_str() {
            "halved" | "neox" => {
                info!(override_env = %raw, "using halved (NeoX) RoPE layout from env override");
                RoPELayout::Halved
            }
            "interleaved" | "norm" => {
                info!(override_env = %raw, "using interleaved (NORM) RoPE layout from env override");
                RoPELayout::Interleaved
            }
            _ => {
                tracing::warn!(
                    override_env = %raw,
                    "unrecognized {} value (expected interleaved|halved), falling back to metadata",
                    ROPE_LAYOUT_ENV
                );
                if default_halved_rope {
                    RoPELayout::Halved
                } else {
                    RoPELayout::Interleaved
                }
            }
        }
    } else if default_halved_rope {
        info!(
            arch,
            rope_type = config.rope_type,
            "using halved (NeoX/HF) RoPE layout"
        );
        RoPELayout::Halved
    } else {
        info!(arch, "using interleaved (llama.cpp) RoPE layout");
        RoPELayout::Interleaved
    };

    // Optional YaRN RoPE scaling (`{arch}.rope.scaling.type == "yarn"`, e.g. Qwen3 / Ternary-Bonsai-8B)
    let rope_scaling_type = gguf
        .get_metadata(&format!("{arch}.rope.scaling.type"))
        .and_then(|v| v.as_str())
        .unwrap_or("");
    let rope_scaling_factor = gguf
        .get_metadata(&format!("{arch}.rope.scaling.factor"))
        .and_then(|v| v.as_f32())
        .unwrap_or(1.0);
    let rope_orig_ctx = gguf
        .get_metadata(&format!("{arch}.rope.scaling.original_context_length"))
        .and_then(|v| v.as_u32())
        .unwrap_or(config.context_length) as usize;
    let rope_attn_factor = gguf
        .get_metadata(&format!("{arch}.rope.scaling.attn_factor"))
        .and_then(|v| v.as_f32())
        .unwrap_or(1.0);
    let yarn_rope = if rope_scaling_type.eq_ignore_ascii_case("yarn") && rope_scaling_factor > 1.0 {
        let r = RoPE::with_yarn(
            head_dim,
            config.rope_theta,
            rope_layout,
            rope_scaling_factor,
            rope_orig_ctx,
            32.0,
            1.0,
            rope_attn_factor,
        );
        info!(
            factor = rope_scaling_factor,
            orig_ctx = rope_orig_ctx,
            mscale = r.mscale(),
            "enabled YaRN RoPE scaling"
        );
        Some(r)
    } else {
        None
    };

    let has_bitnet_sub_norms = gguf.tensor_info("blk.0.attn_sub_norm.weight").is_some()
        || gguf.tensor_info("blk.0.ffn_sub_norm.weight").is_some();

    let activation = match config.hidden_act.as_str() {
        "relu2" | "relu_squared" | "squared_relu" => {
            info!("using squared ReLU (relu²) activation (from metadata)");
            GateActivation::ReLU2
        }
        "silu" if arch == "bitnet-b1.58" || (arch.contains("bitnet") && has_bitnet_sub_norms) => {
            // Metadata defaulted to "silu" on BitNet-b1.58 (with sub-norms) → use relu²
            info!("detected bitnet-b1.58 architecture, using squared ReLU (relu²) activation");
            GateActivation::ReLU2
        }
        other => {
            info!(act = %other, arch, "using SiLU activation");
            GateActivation::SiLU
        }
    };

    // Auto-detect compute backend (scalar / AVX2 / AVX-512 / NEON / wgpu)
    let backend = compute::detect();
    eprintln!(
        "  [boot] Compute: {} ternary kernel (override: {}=avx512|avx2|neon|wgpu|scalar)",
        backend.name(),
        compute::BACKEND_ENV
    );
    info!(backend = backend.name(), "compute backend selected");

    // Embedding table (preserves source f16 or 2-bit ternary without eager f32 expansion)
    let embedding = gguf.load_embedding_table("token_embd.weight")?;
    info!(
        shape = ?embedding.shape(),
        dtype = if embedding.is_ternary() {
            "ternary"
        } else if embedding.is_f16() {
            "f16"
        } else {
            "f32"
        },
        bytes_mb = embedding.byte_len() / (1024 * 1024),
        "loaded embedding"
    );

    // Transformer blocks
    let mut blocks = Vec::with_capacity(config.n_layers as usize);

    for i in 0..config.n_layers as usize {
        // Attention projections (ternary) — plain BitLinear, no sub-norms inside
        let (q_w, q_s) = gguf.load_ternary(&format!("blk.{i}.attn_q.weight"))?;
        let (k_w, k_s) = gguf.load_ternary(&format!("blk.{i}.attn_k.weight"))?;
        let (v_w, v_s) = gguf.load_ternary(&format!("blk.{i}.attn_v.weight"))?;
        let (o_w, o_s) = gguf.load_ternary(&format!("blk.{i}.attn_output.weight"))?;

        let q_proj = BitLinear::with_backend(q_w, q_s, backend.clone());
        let k_proj = BitLinear::with_backend(k_w, k_s, backend.clone());
        let v_proj = BitLinear::with_backend(v_w, v_s, backend.clone());
        let o_proj = BitLinear::with_backend(o_w, o_s, backend.clone());

        let mut attention = MultiHeadAttention::with_rope_layout(
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            n_heads,
            n_kv_heads,
            head_dim,
            config.rope_theta,
            rope_layout,
        );
        if let Some(ref yr) = yarn_rope {
            attention.set_rope(RoPE::with_yarn(
                head_dim,
                config.rope_theta,
                rope_layout,
                rope_scaling_factor,
                rope_orig_ctx,
                32.0,
                1.0,
                rope_attn_factor,
            ));
            let _ = yr;
        }

        // Optional per-head QK-Norm [head_dim] (Qwen3): applied to Q and K heads before RoPE
        let q_norm = if gguf
            .tensor_info(&format!("blk.{i}.attn_q_norm.weight"))
            .is_some()
        {
            let w = gguf.load_float(&format!("blk.{i}.attn_q_norm.weight"))?;
            Some(RmsNorm::new(w.data().to_vec(), config.rms_norm_eps))
        } else {
            None
        };
        let k_norm = if gguf
            .tensor_info(&format!("blk.{i}.attn_k_norm.weight"))
            .is_some()
        {
            let w = gguf.load_float(&format!("blk.{i}.attn_k_norm.weight"))?;
            Some(RmsNorm::new(w.data().to_vec(), config.rms_norm_eps))
        } else {
            None
        };
        if q_norm.is_some() || k_norm.is_some() {
            attention.set_qk_norms(q_norm, k_norm);
        }

        // FFN projections (ternary)
        let (gate_w, gate_s) = gguf.load_ternary(&format!("blk.{i}.ffn_gate.weight"))?;
        let (up_w, up_s) = gguf.load_ternary(&format!("blk.{i}.ffn_up.weight"))?;
        let (down_w, down_s) = gguf.load_ternary(&format!("blk.{i}.ffn_down.weight"))?;

        let gate_proj = BitLinear::with_backend(gate_w, gate_s, backend.clone());
        let up_proj = BitLinear::with_backend(up_w, up_s, backend.clone());
        let down_proj = BitLinear::with_backend(down_w, down_s, backend.clone());

        // Optional ffn_sub_norm [intermediate_dim]: applied between activation(gate)⊙up and down
        let ffn = if gguf
            .tensor_info(&format!("blk.{i}.ffn_sub_norm.weight"))
            .is_some()
        {
            let w = gguf.load_float(&format!("blk.{i}.ffn_sub_norm.weight"))?;
            let sub_norm = RmsNorm::new(w.data().to_vec(), config.rms_norm_eps);
            SwiGLU::with_sub_norm_and_activation(
                gate_proj, up_proj, down_proj, sub_norm, activation,
            )
        } else {
            SwiGLU::with_activation(gate_proj, up_proj, down_proj, activation)
        };

        // Norms (float)
        let attn_norm_w = gguf.load_float(&format!("blk.{i}.attn_norm.weight"))?;
        let ffn_norm_w = gguf.load_float(&format!("blk.{i}.ffn_norm.weight"))?;

        let attn_norm = RmsNorm::new(attn_norm_w.data().to_vec(), config.rms_norm_eps);
        let ffn_norm = RmsNorm::new(ffn_norm_w.data().to_vec(), config.rms_norm_eps);

        // Optional attn_sub_norm [embed_dim]: applied to attention output before residual
        let attn_sub_norm = if gguf
            .tensor_info(&format!("blk.{i}.attn_sub_norm.weight"))
            .is_some()
        {
            let w = gguf.load_float(&format!("blk.{i}.attn_sub_norm.weight"))?;
            Some(RmsNorm::new(w.data().to_vec(), config.rms_norm_eps))
        } else {
            None
        };

        let block =
            TransformerBlock::with_sub_norms(attn_norm, attention, attn_sub_norm, ffn_norm, ffn);
        blocks.push(block);

        info!(
            layer = i,
            "loaded transformer block {}/{}",
            i + 1,
            config.n_layers
        );
    }

    // Final norm
    let final_norm_w = gguf.load_float("output_norm.weight")?;
    let final_norm = RmsNorm::new(final_norm_w.data().to_vec(), config.rms_norm_eps);

    // Output projection: check if "output.weight" exists and its type
    let output_proj = if let Some(out_info) = gguf.tensor_info("output.weight") {
        use crate::gguf::GgmlType;
        match out_info.ggml_type {
            GgmlType::F32 | GgmlType::F16 | GgmlType::BF16 => {
                let out_table = gguf.load_embedding_table("output.weight")?;
                info!(
                    shape = ?out_table.shape(),
                    dtype = ?out_info.ggml_type,
                    "loaded output projection (float table)"
                );
                OutputProjection::FloatTable(out_table)
            }
            _ => {
                // Ternary (I2S, TQ1, TQ2)
                let (out_w, out_s) = gguf.load_ternary("output.weight")?;
                info!(
                    rows = out_w.rows(),
                    cols = out_w.cols(),
                    "loaded output projection (ternary)"
                );
                OutputProjection::Linear(BitLinear::with_backend(out_w, out_s, backend.clone()))
            }
        }
    } else {
        info!("using tied embedding for output projection");
        OutputProjection::TiedEmbedding
    };

    let model = TransformerModel::with_embedding_table(embedding, blocks, final_norm, output_proj);
    info!(
        vocab = model.vocab_size(),
        embed = model.embed_dim(),
        layers = model.n_layers(),
        "model loaded successfully"
    );

    // Sanity check
    assert_eq!(
        model.vocab_size(),
        tokenizer.vocab_size(),
        "model vocab size ({}) != tokenizer vocab size ({})",
        model.vocab_size(),
        tokenizer.vocab_size()
    );

    Ok(LoadedModel {
        model,
        tokenizer,
        config,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::GgmlType;
    use crate::tensor::f32_to_f16;
    use crate::tokenizer::ChatTemplate;
    use std::io::Write;

    /// Build a minimal valid GGUF v3 binary matching Microsoft's BitNet-b1.58 GGUF conventions:
    /// - `general.architecture = "bitnet"` (halved RoPE + ReLU² + sub-norms)
    /// - `token_embd.weight` stored in IEEE 754 `F16` (tied output head)
    /// - All 7 block projections stored in `I2_S` (`n/4` packed bytes + 32-byte tail with
    ///   `fp32` scale in bytes `0..4` and 28 zero tail bytes; codes `0=-1, 1=0, 2=+1`)
    /// - GPT-2 / LLaMA-3 BPE tokenizer with `<|begin_of_text|>`, `<|end_of_text|>`, `<|eot_id|>`
    ///   control tokens and `User: ...<|eot_id|>Assistant: ` `tokenizer.chat_template`.
    fn build_mini_bitnet_i2s_gguf_bytes() -> Vec<u8> {
        let vocab_size = 128usize;
        let embed_dim = 128usize;
        let intermediate = 128usize;
        let n_layers = 2usize;
        let n_heads = 2usize;
        let n_kv_heads = 1usize;
        let kv_dim = n_kv_heads * (embed_dim / n_heads); // 64 — note: use 2 kv heads -> 128 for GPU 128-col alignment!
        let _ = kv_dim;
        let n_kv_heads = 2usize; // kv_dim = 128 (multiple of 128 so GpuModelRunner::try_new also engages!)
        let kv_dim = n_kv_heads * (embed_dim / n_heads);
        let alignment = 32usize;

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

        push_str(&mut meta, "general.architecture", "bitnet");
        push_str(&mut meta, "general.name", "mini-bitnet-b1.58");
        push_u32(&mut meta, "bitnet.vocab_size", vocab_size as u32);
        push_u32(&mut meta, "bitnet.embedding_length", embed_dim as u32);
        push_u32(&mut meta, "bitnet.block_count", n_layers as u32);
        push_u32(&mut meta, "bitnet.attention.head_count", n_heads as u32);
        push_u32(
            &mut meta,
            "bitnet.attention.head_count_kv",
            n_kv_heads as u32,
        );
        push_u32(&mut meta, "bitnet.context_length", 512);
        push_u32(&mut meta, "bitnet.feed_forward_length", intermediate as u32);
        push_f32(&mut meta, "bitnet.rope.freq_base", 500_000.0);
        push_f32(&mut meta, "bitnet.attention.layer_norm_rms_epsilon", 1e-5);
        push_str(&mut meta, "bitnet.hidden_act", "relu2");

        // Tokenizer metadata: 125 single-char/word tokens + 3 special control tokens (125..128)
        push_str(&mut meta, "tokenizer.ggml.model", "gpt2");
        push_str(&mut meta, "tokenizer.ggml.pre", "llama-bpe");
        push_u32(&mut meta, "tokenizer.ggml.bos_token_id", 125);
        push_u32(&mut meta, "tokenizer.ggml.eos_token_id", 126);
        push_str(
            &mut meta,
            "tokenizer.chat_template",
            "{% set loop_messages = messages %}{% for message in loop_messages %}{{ message['role'] | capitalize + ': ' + message['content'] | trim + '<|eot_id|>' }}{% endfor %}{% if add_generation_prompt %}{{ 'Assistant: ' }}{% endif %}",
        );

        let mut tok_strings: Vec<String> = (0..125)
            .map(|i| {
                let ch = (33u8 + (i as u8 % 90)) as char;
                if i < 90 {
                    ch.to_string()
                } else {
                    format!("w{i}")
                }
            })
            .collect();
        // Ensure space (' ' -> 'Ġ' U+0120 in GPT-2 byte mapping) and ':' exist for encoding "User: Hi"
        tok_strings[0] = "\u{0120}".to_string();
        tok_strings.push("<|begin_of_text|>".to_string()); // 125
        tok_strings.push("<|end_of_text|>".to_string()); // 126
        tok_strings.push("<|eot_id|>".to_string()); // 127

        let mut tok_arr = Vec::new();
        tok_arr.extend_from_slice(&8u32.to_le_bytes()); // string array
        tok_arr.extend_from_slice(&(tok_strings.len() as u64).to_le_bytes());
        for s in &tok_strings {
            tok_arr.extend_from_slice(&(s.len() as u64).to_le_bytes());
            tok_arr.extend_from_slice(s.as_bytes());
        }
        meta.push(("tokenizer.ggml.tokens".to_string(), 9, tok_arr));

        let mut type_arr = Vec::new();
        type_arr.extend_from_slice(&5u32.to_le_bytes()); // i32 array
        type_arr.extend_from_slice(&(tok_strings.len() as u64).to_le_bytes());
        for idx in 0..tok_strings.len() {
            let t: i32 = if idx >= 125 { 3 } else { 1 }; // 3 = Control, 1 = Normal
            type_arr.extend_from_slice(&t.to_le_bytes());
        }
        meta.push(("tokenizer.ggml.token_type".to_string(), 9, type_arr));

        // Tensors: (name, outermost_shape, ggml_type, raw_bytes)
        let mut tensors: Vec<(String, Vec<u64>, GgmlType, Vec<u8>)> = Vec::new();

        // 1. Source-F16 token_embd.weight [vocab_size, embed_dim]
        let mut emb_bytes = Vec::with_capacity(vocab_size * embed_dim * 2);
        for i in 0..(vocab_size * embed_dim) {
            let val = (((i * 19 + 7) % 127) as f32 - 63.0) * 0.004;
            emb_bytes.extend_from_slice(&f32_to_f16(val).to_le_bytes());
        }
        tensors.push((
            "token_embd.weight".to_string(),
            vec![vocab_size as u64, embed_dim as u64],
            GgmlType::F16,
            emb_bytes,
        ));

        // Helper: pack I2_S tensor with BitNet.cpp's exact 32-byte tail (scale in bytes 0..4, 28 zero bytes)
        let make_i2s = |rows: usize, cols: usize, salt: usize, scale: f32| -> Vec<u8> {
            let n = rows * cols;
            let packed_bytes = n / 4;
            let mut buf = vec![0u8; packed_bytes + 32];
            for b_idx in 0..(n / 128) {
                for p in 0..32 {
                    let c0 = ((b_idx * 128 + p + salt) % 3) as u8;
                    let c1 = ((b_idx * 128 + p + 32 + salt * 3) % 3) as u8;
                    let c2 = ((b_idx * 128 + p + 64 + salt * 5) % 3) as u8;
                    let c3 = ((b_idx * 128 + p + 96 + salt * 7) % 3) as u8;
                    buf[b_idx * 32 + p] = (c0 << 6) | (c1 << 4) | (c2 << 2) | c3;
                }
            }
            buf[packed_bytes..packed_bytes + 4].copy_from_slice(&scale.to_le_bytes());
            // Remaining 28 bytes of the 32-byte I2_S tail stay zeroed.
            buf
        };

        let make_f32_ones = |len: usize| -> Vec<u8> {
            std::iter::repeat_n(1.0f32, len)
                .flat_map(|v| v.to_le_bytes())
                .collect()
        };

        for l in 0..n_layers {
            tensors.push((
                format!("blk.{l}.attn_q.weight"),
                vec![embed_dim as u64, embed_dim as u64],
                GgmlType::I2S,
                make_i2s(embed_dim, embed_dim, l * 11 + 1, 0.02),
            ));
            tensors.push((
                format!("blk.{l}.attn_k.weight"),
                vec![kv_dim as u64, embed_dim as u64],
                GgmlType::I2S,
                make_i2s(kv_dim, embed_dim, l * 11 + 2, 0.025),
            ));
            tensors.push((
                format!("blk.{l}.attn_v.weight"),
                vec![kv_dim as u64, embed_dim as u64],
                GgmlType::I2S,
                make_i2s(kv_dim, embed_dim, l * 11 + 3, 0.03),
            ));
            tensors.push((
                format!("blk.{l}.attn_output.weight"),
                vec![embed_dim as u64, embed_dim as u64],
                GgmlType::I2S,
                make_i2s(embed_dim, embed_dim, l * 11 + 4, 0.02),
            ));
            tensors.push((
                format!("blk.{l}.ffn_gate.weight"),
                vec![intermediate as u64, embed_dim as u64],
                GgmlType::I2S,
                make_i2s(intermediate, embed_dim, l * 11 + 5, 0.015),
            ));
            tensors.push((
                format!("blk.{l}.ffn_up.weight"),
                vec![intermediate as u64, embed_dim as u64],
                GgmlType::I2S,
                make_i2s(intermediate, embed_dim, l * 11 + 6, 0.018),
            ));
            tensors.push((
                format!("blk.{l}.ffn_down.weight"),
                vec![embed_dim as u64, intermediate as u64],
                GgmlType::I2S,
                make_i2s(embed_dim, intermediate, l * 11 + 7, 0.02),
            ));
            for norm_name in [
                format!("blk.{l}.attn_norm.weight"),
                format!("blk.{l}.ffn_norm.weight"),
                format!("blk.{l}.attn_sub_norm.weight"),
                format!("blk.{l}.ffn_sub_norm.weight"),
            ] {
                tensors.push((
                    norm_name,
                    vec![embed_dim as u64],
                    GgmlType::F32,
                    make_f32_ones(embed_dim),
                ));
            }
        }
        tensors.push((
            "output_norm.weight".to_string(),
            vec![embed_dim as u64],
            GgmlType::F32,
            make_f32_ones(embed_dim),
        ));

        // Serialize GGUF v3 binary
        let align_up = |off: usize| -> usize { off.div_ceil(alignment) * alignment };
        let mut out = Vec::new();
        out.extend_from_slice(&0x46554747u32.to_le_bytes()); // "GGUF"
        out.extend_from_slice(&3u32.to_le_bytes()); // v3
        out.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        out.extend_from_slice(&(meta.len() as u64).to_le_bytes());

        for (k, ty, bytes) in &meta {
            out.extend_from_slice(&(k.len() as u64).to_le_bytes());
            out.extend_from_slice(k.as_bytes());
            out.extend_from_slice(&ty.to_le_bytes());
            out.extend_from_slice(bytes);
        }

        let mut rel_offset = 0usize;
        for (name, shape, ggml_type, data) in &tensors {
            out.extend_from_slice(&(name.len() as u64).to_le_bytes());
            out.extend_from_slice(name.as_bytes());
            out.extend_from_slice(&(shape.len() as u32).to_le_bytes());
            // GGUF stores innermost dimension first
            for &dim in shape.iter().rev() {
                out.extend_from_slice(&dim.to_le_bytes());
            }
            out.extend_from_slice(&(*ggml_type as u32).to_le_bytes());
            out.extend_from_slice(&(rel_offset as u64).to_le_bytes());
            rel_offset = align_up(rel_offset + data.len());
        }

        let data_start = align_up(out.len());
        out.resize(data_start, 0);
        for (_, _, _, data) in &tensors {
            out.extend_from_slice(data);
            let cur = out.len() - data_start;
            out.resize(data_start + align_up(cur), 0);
        }
        out
    }

    #[test]
    fn load_model_bitnet_i2s_32byte_tail_and_f16_emb_end_to_end() {
        let gguf_bytes = build_mini_bitnet_i2s_gguf_bytes();
        let mut tmp = tempfile::NamedTempFile::new().expect("temp gguf");
        tmp.write_all(&gguf_bytes).expect("write temp gguf");
        tmp.flush().expect("flush temp gguf");

        let path_str = tmp.path().to_str().expect("utf-8 temp path");
        let mut loaded =
            load_model(path_str).expect("load_model should succeed on BitNet I2_S GGUF");

        assert!(loaded.model.embedding_table().is_f16());
        assert_eq!(
            loaded
                .tokenizer
                .detect_chat_template(loaded.config.model_name.as_deref()),
            ChatTemplate::BitNetRoleEot
        );
        assert!(loaded.tokenizer.is_eos_token(126));
        assert!(loaded.tokenizer.is_eos_token(127));

        let chat_prompt = loaded
            .tokenizer
            .format_chat_user_turn(ChatTemplate::BitNetRoleEot, "Hi!");
        let prompt_ids = loaded.tokenizer.encode(&chat_prompt, true);
        assert_eq!(prompt_ids[0], 125); // <|begin_of_text|>
        assert!(prompt_ids.contains(&127)); // <|eot_id|> encoded as single control token

        let mut first_cache = loaded.model.create_kv_cache(64);
        let first_prefill = loaded
            .model
            .forward_cached_last(&prompt_ids, &mut first_cache);
        assert_eq!(first_prefill.len(), 128);
        assert!(first_prefill.iter().all(|v| v.is_finite()));
        let first_decode = loaded.model.forward_cached_last(&[7], &mut first_cache);
        assert!(first_decode.iter().all(|v| v.is_finite()));

        #[cfg(feature = "gpu")]
        if loaded.model.is_gpu_resident() {
            let cpu_backend = crate::compute::detect_cpu_only();
            loaded.model.set_backend(cpu_backend);
            assert!(!loaded.model.is_gpu_resident());

            let mut cpu_cache = loaded.model.create_kv_cache(64);
            let cpu_prefill = loaded
                .model
                .forward_cached_last(&prompt_ids, &mut cpu_cache);
            let prefill_diff = first_prefill
                .iter()
                .zip(cpu_prefill.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                prefill_diff < 2e-3,
                "load_model I2_S+F16 GPU/CPU prefill max diff: {prefill_diff}"
            );

            let cpu_decode = loaded.model.forward_cached_last(&[7], &mut cpu_cache);
            let decode_diff = first_decode
                .iter()
                .zip(cpu_decode.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                decode_diff < 2e-3,
                "load_model I2_S+F16 GPU/CPU decode max diff: {decode_diff}"
            );
        }

        #[cfg(not(feature = "gpu"))]
        let _ = &mut loaded;
    }

    /// Build a minimal valid GGUF v3 binary matching TII's `Falcon3-7B-Instruct-1.58bit-GGUF`:
    /// - `general.architecture = "llama"` (`LlamaModel` converter path, interleaved RoPE, `SiLU`)
    /// - `llama.vocab_size` omitted (derived from `tokenizer.ggml.tokens` / `token_embd.weight`)
    /// - `head_dim = 256` (`n_heads = 2`, `n_kv_heads = 1`, `embed_dim = 512`, `intermediate = 1536`)
    /// - `rope_theta = 1_000_042.0`, `rms_norm_eps = 1e-6`, no `attn_sub_norm` / `ffn_sub_norm`
    /// - Untied `F16` `token_embd.weight` AND distinct `F16` `output.weight`
    /// - `tokenizer.ggml.pre = "falcon3"`, `bos_token_id == eos_token_id == 11` (`<|endoftext|>`),
    ///   `<|user|>`, `<|assistant|>`, and Falcon-3 `chat_template`.
    fn build_mini_falcon3_i2s_gguf_bytes() -> Vec<u8> {
        let vocab_size = 128usize;
        let embed_dim = 512usize;
        let intermediate = 1536usize;
        let n_layers = 2usize;
        let n_heads = 2usize; // head_dim = 512 / 2 = 256
        let n_kv_heads = 1usize; // kv_dim = 256 (multiple of 128 for GPU Interleaved128)
        let kv_dim = n_kv_heads * (embed_dim / n_heads);
        let alignment = 32usize;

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

        push_str(&mut meta, "general.architecture", "llama");
        push_str(&mut meta, "general.name", "Falcon3-7B-Instruct-1.58bit");
        // Intentionally omit `llama.vocab_size` to exercise token/tensor derivation
        push_u32(&mut meta, "llama.embedding_length", embed_dim as u32);
        push_u32(&mut meta, "llama.block_count", n_layers as u32);
        push_u32(&mut meta, "llama.attention.head_count", n_heads as u32);
        push_u32(
            &mut meta,
            "llama.attention.head_count_kv",
            n_kv_heads as u32,
        );
        push_u32(&mut meta, "llama.context_length", 32768);
        push_u32(&mut meta, "llama.feed_forward_length", intermediate as u32);
        push_f32(&mut meta, "llama.rope.freq_base", 1_000_042.0);
        push_f32(&mut meta, "llama.attention.layer_norm_rms_epsilon", 1e-6);

        push_str(&mut meta, "tokenizer.ggml.model", "gpt2");
        push_str(&mut meta, "tokenizer.ggml.pre", "falcon3");
        push_u32(&mut meta, "tokenizer.ggml.bos_token_id", 11);
        push_u32(&mut meta, "tokenizer.ggml.eos_token_id", 11);
        push_str(
            &mut meta,
            "tokenizer.chat_template",
            "{% for message in messages %}{% if message['role'] == 'user' %}{{ '<|user|>\\n' + message['content'] + '\\n' }}{% elif message['role'] == 'assistant' %}{{ '<|assistant|>\\n' + message['content'] + '<|endoftext|>' }}{% endif %}{% endfor %}{% if add_generation_prompt %}{{ '<|assistant|>\\n' }}{% endif %}",
        );

        let mut tok_strings: Vec<String> = (0..vocab_size).map(|i| format!("tok_{i}")).collect();
        tok_strings[0] = "\u{0120}".to_string(); // GPT-2 space 'Ġ'
        tok_strings[1] = "\u{010A}".to_string(); // GPT-2 newline 'Ċ' (byte 0x0A -> U+010A)
        tok_strings[2] = "2".to_string();
        tok_strings[3] = "4".to_string();
        tok_strings[4] = "?".to_string();
        tok_strings[10] = "<|startoftext|>".to_string();
        tok_strings[11] = "<|endoftext|>".to_string();
        tok_strings[12] = "<|user|>".to_string();
        tok_strings[13] = "<|assistant|>".to_string();
        tok_strings[14] = "<|pad|>".to_string();

        let mut tok_arr = Vec::new();
        tok_arr.extend_from_slice(&8u32.to_le_bytes());
        tok_arr.extend_from_slice(&(tok_strings.len() as u64).to_le_bytes());
        for s in &tok_strings {
            tok_arr.extend_from_slice(&(s.len() as u64).to_le_bytes());
            tok_arr.extend_from_slice(s.as_bytes());
        }
        meta.push(("tokenizer.ggml.tokens".to_string(), 9, tok_arr));

        let mut type_arr = Vec::new();
        type_arr.extend_from_slice(&5u32.to_le_bytes());
        type_arr.extend_from_slice(&(tok_strings.len() as u64).to_le_bytes());
        for idx in 0..tok_strings.len() {
            let t: i32 = if (10..=14).contains(&idx) { 3 } else { 1 };
            type_arr.extend_from_slice(&t.to_le_bytes());
        }
        meta.push(("tokenizer.ggml.token_type".to_string(), 9, type_arr));

        let mut tensors: Vec<(String, Vec<u64>, GgmlType, Vec<u8>)> = Vec::new();

        // Untied F16 `token_embd.weight` and distinct F16 `output.weight`
        let make_f16_matrix = |rows: usize, cols: usize, prime: usize| -> Vec<u8> {
            let mut bytes = Vec::with_capacity(rows * cols * 2);
            for i in 0..(rows * cols) {
                let val = (((i * prime + 11) % 127) as f32 - 63.0) * 0.003;
                bytes.extend_from_slice(&f32_to_f16(val).to_le_bytes());
            }
            bytes
        };

        tensors.push((
            "token_embd.weight".to_string(),
            vec![vocab_size as u64, embed_dim as u64],
            GgmlType::F16,
            make_f16_matrix(vocab_size, embed_dim, 17),
        ));
        tensors.push((
            "output.weight".to_string(),
            vec![vocab_size as u64, embed_dim as u64],
            GgmlType::F16,
            make_f16_matrix(vocab_size, embed_dim, 29),
        ));

        let make_i2s = |rows: usize, cols: usize, salt: usize, scale: f32| -> Vec<u8> {
            let n = rows * cols;
            let packed_bytes = n / 4;
            let mut buf = vec![0u8; packed_bytes + 32];
            for b_idx in 0..(n / 128) {
                for p in 0..32 {
                    let c0 = ((b_idx * 128 + p + salt) % 3) as u8;
                    let c1 = ((b_idx * 128 + p + 32 + salt * 3) % 3) as u8;
                    let c2 = ((b_idx * 128 + p + 64 + salt * 5) % 3) as u8;
                    let c3 = ((b_idx * 128 + p + 96 + salt * 7) % 3) as u8;
                    buf[b_idx * 32 + p] = (c0 << 6) | (c1 << 4) | (c2 << 2) | c3;
                }
            }
            buf[packed_bytes..packed_bytes + 4].copy_from_slice(&scale.to_le_bytes());
            buf
        };

        let make_f32_ones = |len: usize| -> Vec<u8> {
            std::iter::repeat_n(1.0f32, len)
                .flat_map(|v| v.to_le_bytes())
                .collect()
        };

        for l in 0..n_layers {
            tensors.push((
                format!("blk.{l}.attn_q.weight"),
                vec![embed_dim as u64, embed_dim as u64],
                GgmlType::I2S,
                make_i2s(embed_dim, embed_dim, l * 13 + 1, 0.015),
            ));
            tensors.push((
                format!("blk.{l}.attn_k.weight"),
                vec![kv_dim as u64, embed_dim as u64],
                GgmlType::I2S,
                make_i2s(kv_dim, embed_dim, l * 13 + 2, 0.018),
            ));
            tensors.push((
                format!("blk.{l}.attn_v.weight"),
                vec![kv_dim as u64, embed_dim as u64],
                GgmlType::I2S,
                make_i2s(kv_dim, embed_dim, l * 13 + 3, 0.02),
            ));
            tensors.push((
                format!("blk.{l}.attn_output.weight"),
                vec![embed_dim as u64, embed_dim as u64],
                GgmlType::I2S,
                make_i2s(embed_dim, embed_dim, l * 13 + 4, 0.015),
            ));
            tensors.push((
                format!("blk.{l}.ffn_gate.weight"),
                vec![intermediate as u64, embed_dim as u64],
                GgmlType::I2S,
                make_i2s(intermediate, embed_dim, l * 13 + 5, 0.012),
            ));
            tensors.push((
                format!("blk.{l}.ffn_up.weight"),
                vec![intermediate as u64, embed_dim as u64],
                GgmlType::I2S,
                make_i2s(intermediate, embed_dim, l * 13 + 6, 0.014),
            ));
            tensors.push((
                format!("blk.{l}.ffn_down.weight"),
                vec![embed_dim as u64, intermediate as u64],
                GgmlType::I2S,
                make_i2s(embed_dim, intermediate, l * 13 + 7, 0.012),
            ));
            // Standard LLaMA norms only — no `attn_sub_norm` or `ffn_sub_norm` on Falcon3
            for norm_name in [
                format!("blk.{l}.attn_norm.weight"),
                format!("blk.{l}.ffn_norm.weight"),
            ] {
                tensors.push((
                    norm_name,
                    vec![embed_dim as u64],
                    GgmlType::F32,
                    make_f32_ones(embed_dim),
                ));
            }
        }
        tensors.push((
            "output_norm.weight".to_string(),
            vec![embed_dim as u64],
            GgmlType::F32,
            make_f32_ones(embed_dim),
        ));

        let align_up = |off: usize| -> usize { off.div_ceil(alignment) * alignment };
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

        let mut rel_offset = 0usize;
        for (name, shape, ggml_type, data) in &tensors {
            out.extend_from_slice(&(name.len() as u64).to_le_bytes());
            out.extend_from_slice(name.as_bytes());
            out.extend_from_slice(&(shape.len() as u32).to_le_bytes());
            for &dim in shape.iter().rev() {
                out.extend_from_slice(&dim.to_le_bytes());
            }
            out.extend_from_slice(&(*ggml_type as u32).to_le_bytes());
            out.extend_from_slice(&(rel_offset as u64).to_le_bytes());
            rel_offset = align_up(rel_offset + data.len());
        }

        let data_start = align_up(out.len());
        out.resize(data_start, 0);
        for (_, _, _, data) in &tensors {
            out.extend_from_slice(data);
            let cur = out.len() - data_start;
            out.resize(data_start + align_up(cur), 0);
        }
        out
    }

    #[test]
    fn load_model_falcon3_arch_head_dim_256_untied_f16_and_gpu_cpu_equivalence() {
        let gguf_bytes = build_mini_falcon3_i2s_gguf_bytes();
        let mut tmp = tempfile::NamedTempFile::new().expect("temp falcon3 gguf");
        tmp.write_all(&gguf_bytes).expect("write temp falcon3 gguf");
        tmp.flush().expect("flush temp falcon3 gguf");

        let path_str = tmp.path().to_str().expect("utf-8 temp path");
        let mut loaded =
            load_model(path_str).expect("load_model should succeed on Falcon3-style I2_S GGUF");

        assert_eq!(loaded.config.vocab_size, 128);
        assert_eq!(loaded.config.head_dim, 256);
        assert!(loaded.model.embedding_table().is_f16());
        assert!(!loaded.tokenizer.should_add_bos());
        assert!(loaded.tokenizer.is_eos_token(11));
        assert_eq!(
            loaded
                .tokenizer
                .detect_chat_template(loaded.config.model_name.as_deref()),
            ChatTemplate::Falcon3Role
        );

        let chat_prompt = loaded
            .tokenizer
            .format_chat_user_turn(ChatTemplate::Falcon3Role, "24?");
        assert_eq!(chat_prompt, "<|user|>\n24?\n<|assistant|>\n");
        let prompt_ids = loaded
            .tokenizer
            .encode(&chat_prompt, loaded.tokenizer.should_add_bos());
        // Starts directly with `<|user|>` (12), never prepending `<|endoftext|>` (11),
        // and splits `24` into individual digits `2` (2) and `4` (3) plus `?` (4).
        assert_eq!(prompt_ids[0], 12);
        assert!(!prompt_ids.contains(&11));
        assert!(prompt_ids.windows(3).any(|w| w == [2, 3, 4]));
        assert!(prompt_ids.contains(&13));

        let mut first_cache = loaded.model.create_kv_cache(64);
        let first_prefill = loaded
            .model
            .forward_cached_last(&prompt_ids, &mut first_cache);
        assert_eq!(first_prefill.len(), 128);
        assert!(first_prefill.iter().all(|v| v.is_finite()));
        let first_decode = loaded.model.forward_cached_last(&[2], &mut first_cache);
        assert!(first_decode.iter().all(|v| v.is_finite()));

        #[cfg(feature = "gpu")]
        if loaded.model.is_gpu_resident() {
            let cpu_backend = crate::compute::detect_cpu_only();
            loaded.model.set_backend(cpu_backend);
            assert!(!loaded.model.is_gpu_resident());

            let mut cpu_cache = loaded.model.create_kv_cache(64);
            let cpu_prefill = loaded
                .model
                .forward_cached_last(&prompt_ids, &mut cpu_cache);
            let prefill_diff = first_prefill
                .iter()
                .zip(cpu_prefill.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                prefill_diff < 5e-3,
                "Falcon3 head_dim=256 untied-F16 GPU/CPU prefill max diff: {prefill_diff}"
            );

            let cpu_decode = loaded.model.forward_cached_last(&[2], &mut cpu_cache);
            let decode_diff = first_decode
                .iter()
                .zip(cpu_decode.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                decode_diff < 5e-3,
                "Falcon3 head_dim=256 untied-F16 GPU/CPU decode max diff: {decode_diff}"
            );
        }

        #[cfg(not(feature = "gpu"))]
        let _ = &mut loaded;
    }

    fn build_mini_pq2_0_q2_0_gguf_bytes(untied_q2_0_head: bool) -> Vec<u8> {
        let vocab_size = 128usize;
        let embed_dim = 256usize;
        let intermediate = 512usize;
        let n_layers = 2usize;
        let n_heads = 2usize; // head_dim = 128
        let n_kv_heads = 1usize; // kv_dim = 128 (Interleaved128 aligned)
        let kv_dim = 128usize;
        let alignment = 32usize;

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

        push_str(&mut meta, "general.architecture", "llama");
        push_str(&mut meta, "general.name", "Ternary-Bonsai-Mini-PQ2_0");
        push_u32(&mut meta, "llama.vocab_size", vocab_size as u32);
        push_u32(&mut meta, "llama.embedding_length", embed_dim as u32);
        push_u32(&mut meta, "llama.block_count", n_layers as u32);
        push_u32(&mut meta, "llama.attention.head_count", n_heads as u32);
        push_u32(
            &mut meta,
            "llama.attention.head_count_kv",
            n_kv_heads as u32,
        );
        push_u32(&mut meta, "llama.context_length", 4096);
        push_u32(&mut meta, "llama.feed_forward_length", intermediate as u32);
        push_f32(&mut meta, "llama.rope.freq_base", 1_000_000.0);
        push_f32(&mut meta, "llama.attention.layer_norm_rms_epsilon", 1e-6);

        push_str(&mut meta, "tokenizer.ggml.model", "gpt2");
        push_u32(&mut meta, "tokenizer.ggml.bos_token_id", 1);
        push_u32(&mut meta, "tokenizer.ggml.eos_token_id", 2);

        let tok_strings: Vec<String> = (0..vocab_size).map(|i| format!("t{i}")).collect();
        let mut tok_arr = Vec::new();
        tok_arr.extend_from_slice(&8u32.to_le_bytes());
        tok_arr.extend_from_slice(&(tok_strings.len() as u64).to_le_bytes());
        for s in &tok_strings {
            tok_arr.extend_from_slice(&(s.len() as u64).to_le_bytes());
            tok_arr.extend_from_slice(s.as_bytes());
        }
        meta.push(("tokenizer.ggml.tokens".to_string(), 9, tok_arr));

        let make_pq2_0 = |rows: usize, cols: usize, salt: usize| -> Vec<u8> {
            let n_blocks = (rows * cols) / 128;
            let mut bytes = Vec::with_capacity(n_blocks * 34);
            for b in 0..n_blocks {
                // Distinct per-128-block f16 scales!
                let d = 0.04f32 + ((b * 7 + salt) % 13) as f32 * 0.015;
                bytes.extend_from_slice(&f32_to_f16(d).to_le_bytes());
                for jb in 0..32usize {
                    let mut p = 0u8;
                    for slot in 0..4usize {
                        let elem = b * 128 + jb * 4 + slot;
                        let code = ((elem * 11 + salt * 3) % 3) as u8;
                        p |= code << (slot * 2);
                    }
                    bytes.push(p);
                }
            }
            bytes
        };

        let make_q2_0_g64 = |rows: usize, cols: usize, salt: usize| -> Vec<u8> {
            let n_blocks = (rows * cols) / 64;
            let mut bytes = Vec::with_capacity(n_blocks * 18);
            for b in 0..n_blocks {
                let d = 0.03f32 + ((b * 5 + salt) % 17) as f32 * 0.012;
                bytes.extend_from_slice(&f32_to_f16(d).to_le_bytes());
                for jb in 0..16usize {
                    let mut p = 0u8;
                    for slot in 0..4usize {
                        let elem = b * 64 + jb * 4 + slot;
                        let code = ((elem * 13 + salt * 7) % 3) as u8;
                        p |= code << (slot * 2);
                    }
                    bytes.push(p);
                }
            }
            bytes
        };

        let make_f32_norm = |len: usize, salt: usize| -> Vec<u8> {
            (0..len)
                .flat_map(|i| (0.85f32 + ((i + salt) % 9) as f32 * 0.03).to_le_bytes())
                .collect()
        };

        let mut tensors: Vec<(String, Vec<u64>, GgmlType, Vec<u8>)> = Vec::new();
        tensors.push((
            "token_embd.weight".to_string(),
            vec![vocab_size as u64, embed_dim as u64],
            GgmlType::PQ2_0,
            make_pq2_0(vocab_size, embed_dim, 1),
        ));
        if untied_q2_0_head {
            tensors.push((
                "output.weight".to_string(),
                vec![vocab_size as u64, embed_dim as u64],
                GgmlType::Q2_0,
                make_q2_0_g64(vocab_size, embed_dim, 99),
            ));
        }

        for i in 0..n_layers {
            // Mix PQ2_0 (`g128`) and Q2_0 (`g64`) across fused sibling projections!
            tensors.push((
                format!("blk.{i}.attn_q.weight"),
                vec![embed_dim as u64, embed_dim as u64],
                GgmlType::PQ2_0,
                make_pq2_0(embed_dim, embed_dim, 10 + i),
            ));
            tensors.push((
                format!("blk.{i}.attn_k.weight"),
                vec![kv_dim as u64, embed_dim as u64],
                GgmlType::Q2_0,
                make_q2_0_g64(kv_dim, embed_dim, 20 + i),
            ));
            tensors.push((
                format!("blk.{i}.attn_v.weight"),
                vec![kv_dim as u64, embed_dim as u64],
                GgmlType::PQ2_0,
                make_pq2_0(kv_dim, embed_dim, 30 + i),
            ));
            tensors.push((
                format!("blk.{i}.attn_output.weight"),
                vec![embed_dim as u64, embed_dim as u64],
                GgmlType::Q2_0,
                make_q2_0_g64(embed_dim, embed_dim, 40 + i),
            ));
            tensors.push((
                format!("blk.{i}.ffn_gate.weight"),
                vec![intermediate as u64, embed_dim as u64],
                GgmlType::PQ2_0,
                make_pq2_0(intermediate, embed_dim, 50 + i),
            ));
            tensors.push((
                format!("blk.{i}.ffn_up.weight"),
                vec![intermediate as u64, embed_dim as u64],
                GgmlType::Q2_0,
                make_q2_0_g64(intermediate, embed_dim, 60 + i),
            ));
            tensors.push((
                format!("blk.{i}.ffn_down.weight"),
                vec![embed_dim as u64, intermediate as u64],
                GgmlType::PQ2_0,
                make_pq2_0(embed_dim, intermediate, 70 + i),
            ));
            tensors.push((
                format!("blk.{i}.attn_norm.weight"),
                vec![embed_dim as u64],
                GgmlType::F32,
                make_f32_norm(embed_dim, i),
            ));
            tensors.push((
                format!("blk.{i}.ffn_norm.weight"),
                vec![embed_dim as u64],
                GgmlType::F32,
                make_f32_norm(embed_dim, 10 + i),
            ));
        }
        tensors.push((
            "output_norm.weight".to_string(),
            vec![embed_dim as u64],
            GgmlType::F32,
            make_f32_norm(embed_dim, 42),
        ));

        let align_up = |off: usize| -> usize { off.div_ceil(alignment) * alignment };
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

        let mut rel_offset = 0usize;
        for (name, shape, ggml_type, data) in &tensors {
            out.extend_from_slice(&(name.len() as u64).to_le_bytes());
            out.extend_from_slice(name.as_bytes());
            out.extend_from_slice(&(shape.len() as u32).to_le_bytes());
            for &dim in shape.iter().rev() {
                out.extend_from_slice(&dim.to_le_bytes());
            }
            out.extend_from_slice(&(*ggml_type as u32).to_le_bytes());
            out.extend_from_slice(&(rel_offset as u64).to_le_bytes());
            rel_offset = align_up(rel_offset + data.len());
        }

        let data_start = align_up(out.len());
        out.resize(data_start, 0);
        for (_, _, _, data) in &tensors {
            out.extend_from_slice(data);
            let cur = out.len() - data_start;
            out.resize(data_start + align_up(cur), 0);
        }
        out
    }

    #[test]
    fn load_model_pq2_0_and_q2_0_ternary_embeddings_and_heads_gpu_cpu_equivalence() {
        for untied_head in [false, true] {
            let gguf_bytes = build_mini_pq2_0_q2_0_gguf_bytes(untied_head);
            let mut tmp = tempfile::NamedTempFile::new().expect("temp pq2_0 gguf");
            tmp.write_all(&gguf_bytes).expect("write temp pq2_0 gguf");
            tmp.flush().expect("flush temp pq2_0 gguf");

            let path_str = tmp.path().to_str().expect("utf-8 temp path");
            let mut loaded = load_model(path_str)
                .expect("load_model should succeed on PQ2_0 + Q2_0 block-scaled GGUF");

            assert!(loaded.model.embedding_table().is_ternary());
            let prompt_ids = [3u32, 17, 42, 91, 105];

            let mut first_cache = loaded.model.create_kv_cache(64);
            let first_prefill = loaded
                .model
                .forward_cached_last(&prompt_ids, &mut first_cache);
            assert_eq!(first_prefill.len(), 128);
            assert!(first_prefill.iter().all(|v| v.is_finite()));
            let first_decode = loaded.model.forward_cached_last(&[29], &mut first_cache);
            assert!(first_decode.iter().all(|v| v.is_finite()));

            #[cfg(feature = "gpu")]
            if loaded.model.is_gpu_resident() {
                let cpu_backend = crate::compute::detect_cpu_only();
                loaded.model.set_backend(cpu_backend);
                assert!(!loaded.model.is_gpu_resident());

                let mut cpu_cache = loaded.model.create_kv_cache(64);
                let cpu_prefill = loaded
                    .model
                    .forward_cached_last(&prompt_ids, &mut cpu_cache);
                let prefill_diff = first_prefill
                    .iter()
                    .zip(cpu_prefill.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    prefill_diff < 5e-3,
                    "PQ2_0/Q2_0 (untied={untied_head}) GPU/CPU prefill max diff: {prefill_diff}"
                );

                let cpu_decode = loaded.model.forward_cached_last(&[29], &mut cpu_cache);
                let decode_diff = first_decode
                    .iter()
                    .zip(cpu_decode.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    decode_diff < 5e-3,
                    "PQ2_0/Q2_0 (untied={untied_head}) GPU/CPU decode max diff: {decode_diff}"
                );
            }

            #[cfg(not(feature = "gpu"))]
            let _ = &mut loaded;
        }
    }
}
