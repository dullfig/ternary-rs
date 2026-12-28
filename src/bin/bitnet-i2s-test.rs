//! Verify `I2_S` GGUF model loading and GPU-vs-CPU logit equivalence through the public API.

use ternary_rs::{load_model, GgufFile};

fn main() {
    let path = std::env::args().nth(1).unwrap_or_else(|| {
        eprintln!("Usage: bitnet-i2s-test <model.gguf>");
        std::process::exit(1);
    });

    let gguf = GgufFile::open(&path).expect("failed to open GGUF");
    let config = gguf.model_config().expect("failed to read config");
    println!(
        "Loaded GGUF header: {} layers, embed={}, intermediate={}, vocab={}",
        config.n_layers, config.embedding_dim, config.intermediate_size, config.vocab_size
    );

    if let Some(q_info) = gguf.tensor_info("blk.0.attn_q.weight") {
        println!(
            "blk.0.attn_q.weight: {:?} {:?} ({} elements)",
            q_info.ggml_type, q_info.shape, q_info.n_elements
        );
    }

    let mut loaded = load_model(&path).expect("failed to load model");
    let tokens = loaded.tokenizer.encode(
        "The capital of France is",
        loaded.tokenizer.should_add_bos(),
    );
    let mut cache = loaded.model.create_kv_cache(128);
    let primary_logits = loaded.model.forward_cached_last(&tokens, &mut cache);
    let top1_primary = primary_logits
        .iter()
        .copied()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(&b.1).unwrap())
        .unwrap();
    println!(
        "Primary top-1 next token: {} ({:?}, logit={:.4})",
        top1_primary.0,
        loaded.tokenizer.token(top1_primary.0 as u32),
        top1_primary.1
    );

    if loaded.model.is_gpu_resident() {
        loaded.model.use_cpu_backend();
        let mut cpu_cache = loaded.model.create_kv_cache(128);
        let cpu_logits = loaded.model.forward_cached_last(&tokens, &mut cpu_cache);
        let max_diff = primary_logits
            .iter()
            .zip(cpu_logits.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        println!("GPU vs CPU max_abs_diff = {max_diff:.6}");
    }
}
