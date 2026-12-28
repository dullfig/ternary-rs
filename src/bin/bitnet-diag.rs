//! Diagnostic tool — sanity-check GGUF model headers, tokenization, embeddings, and forward passes.

use ternary_rs::{load_model, GgufFile};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        eprintln!("Usage: bitnet-diag <model.gguf> [--quick]");
        std::process::exit(1);
    }

    let path = &args[1];
    let quick = args.iter().any(|a| a == "--quick");

    // === 0. GGUF Metadata Dump ===
    println!("=== GGUF Metadata ===");
    let gguf = GgufFile::open(path).expect("failed to open GGUF");
    for (key, val) in gguf.metadata() {
        if key.contains("rope") || key.contains("general.") || key.contains("arch") {
            println!("  {key} = {val:?}");
        }
    }
    let config = gguf.model_config().expect("failed to read config");
    println!(
        "  [config] rope_theta={}, n_heads={}, n_kv_heads={}, embed_dim={}, head_dim={}, total_bytes={}MB",
        config.rope_theta,
        config.n_heads,
        config.n_kv_heads,
        config.embedding_dim,
        config.head_dim,
        gguf.total_tensor_bytes() / (1024 * 1024)
    );

    // === 1. Tensor Manifest Sample ===
    println!("\n=== Key Tensor Headers ===");
    let mid_layer = config.n_layers / 2;
    let mid_q_name = format!("blk.{mid_layer}.attn_q.weight");
    for name in [
        "token_embd.weight",
        "blk.0.attn_q.weight",
        "blk.0.ffn_gate.weight",
        mid_q_name.as_str(),
        "output.weight",
    ] {
        if let Some(info) = gguf.tensor_info(name) {
            println!(
                "  {}: {:?} {:?} ({} elements)",
                info.name, info.ggml_type, info.shape, info.n_elements
            );
        }
    }

    // === 2. Tokenizer Check ===
    println!("\n=== Tokenizer ===");
    let model_type = gguf
        .get_metadata("tokenizer.ggml.model")
        .and_then(|v| v.as_str())
        .unwrap_or("unknown");
    println!("tokenizer model: {model_type}");

    let mut loaded = load_model(path).expect("failed to load model");
    let tok = &loaded.tokenizer;

    for text in [
        "hello",
        "Hello, what is your name?",
        "The capital of France is",
    ] {
        let tokens = tok.encode(text, tok.should_add_bos());
        let decoded = tok.decode(&tokens);
        println!("  \"{text}\"");
        println!("    tokens: {tokens:?}");
        println!("    decoded: \"{decoded}\"");
        for &t in &tokens {
            println!("      {t} → {:?}", tok.token(t));
        }
    }

    let bos = tok.bos_token_id();
    let emb0 = loaded.model.token_embedding(bos);
    let emb_norm: f32 = emb0.iter().map(|x| x * x).sum::<f32>().sqrt();
    println!(
        "\n  token_embedding({bos}) len={}, L2 norm={emb_norm:.4}",
        emb0.len()
    );

    if quick {
        println!("\n[--quick mode: skipping full model forward passes]");
        return;
    }

    // === 3. Non-cached vs Cached Forward Comparison ===
    println!("\n=== Prompt Forward (non-cached vs cached) ===");
    let prompt = "The capital of France is";
    let prompt_tokens = tok.encode(prompt, tok.should_add_bos());
    println!("  prompt tokens: {prompt_tokens:?}");

    let last_logits = loaded.model.forward_last(&prompt_tokens, 0);
    let vocab_size = loaded.model.vocab_size();
    let has_nan = last_logits.iter().any(|v| v.is_nan());
    let has_inf = last_logits.iter().any(|v| v.is_infinite());
    println!("  logits len={vocab_size}, has_nan={has_nan}, has_inf={has_inf}");

    let mut indexed: Vec<(usize, f32)> = last_logits.iter().copied().enumerate().collect();
    indexed.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
    println!("  non-cached top-5 next token:");
    for (id, score) in indexed.iter().take(5) {
        println!("    {id} ({score:.4}): {:?}", tok.token(*id as u32));
    }

    let mut cache = loaded.model.create_kv_cache(512);
    let cached_logits = loaded.model.forward_cached_last(&prompt_tokens, &mut cache);
    let mut indexed_c: Vec<(usize, f32)> = cached_logits.iter().copied().enumerate().collect();
    indexed_c.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
    println!(
        "  top-1 match (non-cached vs cached): {} ({} vs {})",
        indexed[0].0 == indexed_c[0].0,
        indexed[0].0,
        indexed_c[0].0
    );

    // Greedy decode 5 tokens using KV cache
    println!("\n=== Greedy Decode (cached, 5 tokens) ===");
    print!("  \"{prompt}\"");
    let mut next = indexed_c[0].0 as u32;
    for step in 0..5 {
        if tok.is_eos_token(next) {
            break;
        }
        print!("{}", tok.decode(&[next]));
        if step + 1 < 5 {
            let step_l = loaded.model.forward_cached_last(&[next], &mut cache);
            next = step_l
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
                .unwrap()
                .0 as u32;
        }
    }
    println!();

    // If GPU-resident, also cross-check against CPU SIMD backend
    if loaded.model.is_gpu_resident() {
        loaded.model.use_cpu_backend();
        let mut cpu_cache = loaded.model.create_kv_cache(512);
        let cpu_logits = loaded
            .model
            .forward_cached_last(&prompt_tokens, &mut cpu_cache);
        let max_diff = cached_logits
            .iter()
            .zip(cpu_logits.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        println!("  [GPU vs CPU cached prefill max_abs_diff = {max_diff:.6}]");
    }
}
