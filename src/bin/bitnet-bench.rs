//! Benchmark: scalar vs AVX2 vs wgpu ternary matvec and full end-to-end 2B model tok/s.
//!
//! Usage:
//!   cargo run --release --bin bitnet-bench                  # synthetic BitNet-b1.58-2B-4T (30 layers)
//!   cargo run --release --bin bitnet-bench -- <model.gguf>  # real GGUF weights + full model
//!   cargo run --release --bin bitnet-bench -- --layers 8    # faster synthetic layer-count override

use std::sync::Arc;
use std::time::Instant;

use ternary_rs::compute::scalar::ScalarBackend;
use ternary_rs::compute::ComputeBackend;
use ternary_rs::gguf::GgufFile;
use ternary_rs::layers::attention::MultiHeadAttention;
use ternary_rs::layers::bitlinear::BitLinear;
use ternary_rs::layers::model::{OutputProjection, TransformerModel};
use ternary_rs::layers::rmsnorm::RmsNorm;
use ternary_rs::layers::rope::RoPELayout;
use ternary_rs::layers::swiglu::{GateActivation, SwiGLU};
use ternary_rs::layers::transformer::TransformerBlock;
use ternary_rs::ops::quantize::quantize_absmax;
use ternary_rs::tensor::{f32_to_f16, EmbeddingTable, TernaryTensor};

/// Benchmark a single backend on a weight matrix.
/// Returns average microseconds per call.
fn bench_matvec(
    backend: &dyn ComputeBackend,
    weights: &TernaryTensor,
    input: &[i8],
    warmup: usize,
    iterations: usize,
) -> f64 {
    for _ in 0..warmup {
        let _ = std::hint::black_box(backend.ternary_matvec(weights, input));
    }
    let start = Instant::now();
    for _ in 0..iterations {
        let _ = std::hint::black_box(backend.ternary_matvec(weights, input));
    }
    start.elapsed().as_secs_f64() * 1_000_000.0 / iterations as f64
}

/// Build a 256-entry table of valid 2-bit packed ternary bytes (no 0b11 slots).
fn build_valid_byte_lut() -> [u8; 256] {
    let mut lut = [0u8; 256];
    for (i, slot) in lut.iter_mut().enumerate() {
        let c0 = (i % 3) as u8;
        let c1 = ((i / 3) % 3) as u8;
        let c2 = ((i / 9) % 3) as u8;
        let c3 = ((i / 27) % 3) as u8;
        *slot = c0 | (c1 << 2) | (c2 << 4) | (c3 << 6);
    }
    lut
}

/// Deterministically generate a packed ternary weight matrix in milliseconds.
fn make_synthetic_ternary(rows: usize, cols: usize, seed: u64, lut: &[u8; 256]) -> TernaryTensor {
    let n_bytes = (rows * cols).div_ceil(4);
    let mut data = vec![0u8; n_bytes];
    let mut state = seed ^ 0x9E37_79B9_7F4A_7C15;
    for chunk in data.chunks_mut(8) {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        let bytes = state.to_le_bytes();
        for (dst, &b) in chunk.iter_mut().zip(bytes.iter()) {
            *dst = lut[b as usize];
        }
    }
    TernaryTensor::from_packed(data, rows, cols)
}

/// Build a synthetic BitNet-b1.58-2B-4T-shaped TransformerModel wired to a specific backend.
#[allow(clippy::too_many_arguments)]
fn build_synthetic_model(
    n_layers: usize,
    embed_dim: usize,
    intermediate: usize,
    n_heads: usize,
    n_kv_heads: usize,
    vocab_size: usize,
    embedding: EmbeddingTable,
    backend: Arc<dyn ComputeBackend>,
) -> TransformerModel {
    let lut = build_valid_byte_lut();
    let head_dim = embed_dim / n_heads;
    let kv_dim = n_kv_heads * head_dim;
    let scale = 0.02f32;

    let mut blocks = Vec::with_capacity(n_layers);
    for layer in 0..n_layers {
        let base_seed = (layer as u64 + 1) * 100;
        let q_w = make_synthetic_ternary(embed_dim, embed_dim, base_seed + 1, &lut);
        let k_w = make_synthetic_ternary(kv_dim, embed_dim, base_seed + 2, &lut);
        let v_w = make_synthetic_ternary(kv_dim, embed_dim, base_seed + 3, &lut);
        let o_w = make_synthetic_ternary(embed_dim, embed_dim, base_seed + 4, &lut);

        let q_proj = BitLinear::with_backend(q_w, scale, backend.clone());
        let k_proj = BitLinear::with_backend(k_w, scale, backend.clone());
        let v_proj = BitLinear::with_backend(v_w, scale, backend.clone());
        let o_proj = BitLinear::with_backend(o_w, scale, backend.clone());

        let attention = MultiHeadAttention::with_rope_layout(
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            n_heads,
            n_kv_heads,
            head_dim,
            500_000.0,
            RoPELayout::Halved,
        );

        let gate_w = make_synthetic_ternary(intermediate, embed_dim, base_seed + 5, &lut);
        let up_w = make_synthetic_ternary(intermediate, embed_dim, base_seed + 6, &lut);
        let down_w = make_synthetic_ternary(embed_dim, intermediate, base_seed + 7, &lut);

        let gate_proj = BitLinear::with_backend(gate_w, scale, backend.clone());
        let up_proj = BitLinear::with_backend(up_w, scale, backend.clone());
        let down_proj = BitLinear::with_backend(down_w, scale, backend.clone());
        let ffn_sub_norm = RmsNorm::new(vec![1.0; intermediate], 1e-5);

        let ffn = SwiGLU::with_sub_norm_and_activation(
            gate_proj,
            up_proj,
            down_proj,
            ffn_sub_norm,
            GateActivation::ReLU2,
        );

        let attn_norm = RmsNorm::new(vec![1.0; embed_dim], 1e-5);
        let attn_sub_norm = RmsNorm::new(vec![1.0; embed_dim], 1e-5);
        let ffn_norm = RmsNorm::new(vec![1.0; embed_dim], 1e-5);

        blocks.push(TransformerBlock::with_sub_norms(
            attn_norm,
            attention,
            Some(attn_sub_norm),
            ffn_norm,
            ffn,
        ));
    }

    let final_norm = RmsNorm::new(vec![1.0; embed_dim], 1e-5);
    let _ = vocab_size;
    TransformerModel::with_embedding_table(
        embedding,
        blocks,
        final_norm,
        OutputProjection::TiedEmbedding,
    )
}

fn bench_end_to_end(
    label: &str,
    model: &TransformerModel,
    prefill_len: usize,
    decode_tokens: usize,
) -> Vec<f32> {
    let prompt: Vec<u32> = (0..prefill_len)
        .map(|i| ((i * 31 + 7) % model.vocab_size()) as u32)
        .collect();
    let mut cache = model.create_kv_cache(prefill_len + decode_tokens + 16);

    // Prefill (compute KV cache for prompt + logits for last prompt token)
    let prefill_start = Instant::now();
    let mut last_logits = model.forward_cached_last(&prompt, &mut cache);
    let prefill_sec = prefill_start.elapsed().as_secs_f64();
    let prefill_tps = prefill_len as f64 / prefill_sec;

    let vocab = model.vocab_size();

    // Autoregressive decode
    let mut next_tok = 42u32 % vocab as u32;
    let decode_start = Instant::now();
    for step in 0..decode_tokens {
        last_logits = model.forward_cached_last(&[next_tok], &mut cache);
        next_tok = ((next_tok as usize + step + 13) % vocab) as u32;
    }
    let decode_sec = decode_start.elapsed().as_secs_f64();
    let decode_ms_per_tok = (decode_sec * 1000.0) / decode_tokens as f64;
    let decode_tps = decode_tokens as f64 / decode_sec;

    println!(
        "  {:12} | prefill ({:2} tok): {:7.1} ms ({:6.1} tok/s) | decode ({:2} tok): {:7.1} ms/tok ({:6.2} tok/s)",
        label,
        prefill_len,
        prefill_sec * 1000.0,
        prefill_tps,
        decode_tokens,
        decode_ms_per_tok,
        decode_tps,
    );

    last_logits
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut model_path: Option<String> = None;
    let mut n_layers_override: Option<usize> = None;
    let mut prefill_len = 16usize;
    let mut decode_tokens = 8usize;
    let mut cpu_only = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--layers" => {
                n_layers_override = Some(args[i + 1].parse().expect("invalid --layers"));
                i += 2;
            }
            "--prefill" => {
                prefill_len = args[i + 1].parse().expect("invalid --prefill");
                i += 2;
            }
            "--decode" => {
                decode_tokens = args[i + 1].parse().expect("invalid --decode");
                i += 2;
            }
            "--cpu-only" => {
                cpu_only = true;
                i += 1;
            }
            "--synthetic" => {
                i += 1;
            }
            other if !other.starts_with("--") => {
                model_path = Some(other.to_string());
                i += 1;
            }
            other => {
                eprintln!("Unknown option: {other}");
                std::process::exit(1);
            }
        }
    }

    println!("=== Ternary Compute Backend & End-to-End Benchmark ===\n");
    let hw = ternary_rs::compute::device::HardwareInfo::detect();
    hw.print_boot_banner();

    // Collect available backends
    let mut backends: Vec<Arc<dyn ComputeBackend>> = Vec::new();
    backends.push(Arc::new(ScalarBackend));

    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        backends.push(Arc::new(ternary_rs::compute::avx2::Avx2Backend));
    }

    #[cfg(feature = "gpu")]
    if !cpu_only {
        if let Some(gpu) = ternary_rs::compute::wgpu_backend::WgpuBackend::try_new() {
            backends.push(Arc::new(gpu));
        }
    }

    let default_backend = if cpu_only {
        ternary_rs::compute::detect_cpu_only()
    } else {
        ternary_rs::compute::detect()
    };
    println!(
        "Available backends: {} (auto-selected default: {})\n",
        backends
            .iter()
            .map(|b| b.name())
            .collect::<Vec<_>>()
            .join(", "),
        default_backend.name()
    );

    if let Some(ref path) = model_path {
        run_gguf_bench(path, &backends, prefill_len, decode_tokens);
    } else {
        let n_layers = n_layers_override.unwrap_or(30);
        run_synthetic_2b_bench(&backends, n_layers, prefill_len, decode_tokens);
    }
}

fn run_synthetic_2b_bench(
    backends: &[Arc<dyn ComputeBackend>],
    n_layers: usize,
    prefill_len: usize,
    decode_tokens: usize,
) {
    // Exact microsoft/BitNet-b1.58-2B-4T hyperparameters
    let embed_dim = 2560usize;
    let intermediate = 6912usize;
    let n_heads = 20usize;
    let n_kv_heads = 5usize;
    let kv_dim = n_kv_heads * (embed_dim / n_heads); // 640
    let vocab_size = 128_256usize;

    println!(
        "Mode: Synthetic BitNet-b1.58-2B-4T ({} layers, embed={}, intermediate={}, heads={}/{}, vocab={})\n",
        n_layers, embed_dim, intermediate, n_heads, n_kv_heads, vocab_size
    );

    let lut = build_valid_byte_lut();
    let q_weights = make_synthetic_ternary(embed_dim, embed_dim, 1, &lut);
    let k_weights = make_synthetic_ternary(kv_dim, embed_dim, 2, &lut);
    let gate_weights = make_synthetic_ternary(intermediate, embed_dim, 3, &lut);
    let down_weights = make_synthetic_ternary(embed_dim, intermediate, 4, &lut);

    let fake_embed: Vec<f32> = (0..embed_dim)
        .map(|i| ((i * 17 + 5) % 1000) as f32 / 500.0 - 1.0)
        .collect();
    let fake_inter: Vec<f32> = (0..intermediate)
        .map(|i| ((i * 13 + 11) % 1000) as f32 / 500.0 - 1.0)
        .collect();
    let (input_embed_q, _) = quantize_absmax(&fake_embed);
    let (input_inter_q, _) = quantize_absmax(&fake_inter);

    let shapes: [(&str, &TernaryTensor, &[i8], f64); 4] = [
        ("Q/O (2560×2560)", &q_weights, &input_embed_q, 2.0),
        ("K/V (640×2560)", &k_weights, &input_embed_q, 2.0),
        ("Gate/Up (6912×2560)", &gate_weights, &input_embed_q, 2.0),
        ("Down (2560×6912)", &down_weights, &input_inter_q, 1.0),
    ];

    let warmup = 3;
    let iterations = 15;

    let mut per_layer_us = vec![0.0f64; backends.len()];

    for (label, weights, input, count_per_layer) in shapes {
        println!(
            "--- {label} ({} KB packed) ---",
            weights.packed_len() / 1024
        );
        let ref_out = ScalarBackend.ternary_matvec(weights, input);
        for (bi, backend) in backends.iter().enumerate() {
            let us = bench_matvec(backend.as_ref(), weights, input, warmup, iterations);
            let out = backend.ternary_matvec(weights, input);
            let ok = out == ref_out;
            let gb_s = (weights.packed_len() as f64 / (us * 1e-6)) / 1e9;
            println!(
                "  {:8}: {:8.1} µs  ({:5.2} GB/s packed)  {}",
                backend.name(),
                us,
                gb_s,
                if ok { "VERIFIED" } else { "MISMATCH!" }
            );
            assert!(ok, "kernel output mismatch on {}", backend.name());
            per_layer_us[bi] += count_per_layer * us;
        }
    }

    println!(
        "\n--- Matmul-Only Estimate ({n_layers} layers: 2×Q/O + 2×K/V + 2×Gate/Up + 1×Down) ---"
    );
    let scalar_ms = per_layer_us[0] * n_layers as f64 / 1000.0;
    for (bi, backend) in backends.iter().enumerate() {
        let total_ms = per_layer_us[bi] * n_layers as f64 / 1000.0;
        let tps = 1000.0 / total_ms;
        println!(
            "  {:8}: {:7.1} ms/tok  {:6.2} tok/s  ({:.1}× vs scalar)",
            backend.name(),
            total_ms,
            tps,
            scalar_ms / total_ms
        );
    }

    // End-to-end full TransformerModel benchmark (includes norms, RoPE, KV cache, attention, tied 128K f16 vocab head)
    println!("\n--- End-to-End Full TransformerModel ({n_layers} layers, 128K source-f16 tied vocab) ---");
    let emb_build_start = Instant::now();
    let mut emb_data = vec![0u16; vocab_size * embed_dim];
    for (idx, val) in emb_data.iter_mut().enumerate() {
        *val = f32_to_f16((((idx * 7 + 3) % 251) as f32 - 125.0) * 0.001);
    }
    let embedding = EmbeddingTable::from_f16(emb_data, vocab_size, embed_dim);
    println!(
        "  (Built {:.1} MB source-f16 synthetic embedding in {:.2}s)",
        embedding.byte_len() as f64 / (1024.0 * 1024.0),
        emb_build_start.elapsed().as_secs_f64()
    );

    let mut ref_logits: Option<Vec<f32>> = None;
    for backend in backends.iter().filter(|b| b.name() != "scalar") {
        let model = build_synthetic_model(
            n_layers,
            embed_dim,
            intermediate,
            n_heads,
            n_kv_heads,
            vocab_size,
            embedding.clone(),
            backend.clone(),
        );
        let logits = bench_end_to_end(backend.name(), &model, prefill_len, decode_tokens);
        if let Some(ref expected) = ref_logits {
            let max_diff = expected
                .iter()
                .zip(logits.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            println!("  [equivalence vs first backend: max_abs_diff = {max_diff:.6}]");
        } else {
            ref_logits = Some(logits);
        }
    }
}

fn run_gguf_bench(
    model_path: &str,
    backends: &[Arc<dyn ComputeBackend>],
    prefill_len: usize,
    decode_tokens: usize,
) {
    let gguf = GgufFile::open(model_path).expect("failed to open GGUF");
    let config = gguf.model_config().expect("failed to read config");

    println!(
        "Model ({model_path}): {} layers, embed_dim={}, intermediate={}, vocab={}\n",
        config.n_layers, config.embedding_dim, config.intermediate_size, config.vocab_size
    );

    let (q_weights, _) = gguf
        .load_ternary("blk.0.attn_q.weight")
        .expect("failed to load Q weights");
    let (gate_weights, _) = gguf
        .load_ternary("blk.0.ffn_gate.weight")
        .expect("failed to load gate weights");

    let embed_dim = config.embedding_dim as usize;
    let fake_input: Vec<f32> = (0..embed_dim)
        .map(|i| ((i * 17 + 5) % 1000) as f32 / 500.0 - 1.0)
        .collect();
    let (input_q, _) = quantize_absmax(&fake_input);

    let warmup = 5;
    let iterations = 30;
    let ref_q = ScalarBackend.ternary_matvec(&q_weights, &input_q);
    let ref_gate = ScalarBackend.ternary_matvec(&gate_weights, &input_q);

    println!(
        "--- Q projection ({}×{}) ---",
        q_weights.rows(),
        q_weights.cols()
    );
    for backend in backends {
        let us = bench_matvec(backend.as_ref(), &q_weights, &input_q, warmup, iterations);
        let ok = backend.ternary_matvec(&q_weights, &input_q) == ref_q;
        println!(
            "  {:8}: {:7.0} µs  {}",
            backend.name(),
            us,
            if ok { "VERIFIED" } else { "MISMATCH!" }
        );
    }

    println!(
        "\n--- FFN gate ({}×{}) ---",
        gate_weights.rows(),
        gate_weights.cols()
    );
    for backend in backends {
        let us = bench_matvec(
            backend.as_ref(),
            &gate_weights,
            &input_q,
            warmup,
            iterations,
        );
        let ok = backend.ternary_matvec(&gate_weights, &input_q) == ref_gate;
        println!(
            "  {:8}: {:7.0} µs  {}",
            backend.name(),
            us,
            if ok { "VERIFIED" } else { "MISMATCH!" }
        );
    }

    println!("\n--- End-to-End Loaded Model ---");
    let loaded = ternary_rs::loader::load_model(model_path).expect("failed to load model");
    let _ = bench_end_to_end("loaded", &loaded.model, prefill_len, decode_tokens);
}
