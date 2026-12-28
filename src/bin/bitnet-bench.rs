//! End-to-end sustained inference benchmark and dual-backend equivalence harness.
//!
//! Usage:
//!   cargo run --release --bin bitnet-bench                          # synthetic BitNet-b1.58-2B-4T (30 layers)
//!   cargo run --release --bin bitnet-bench -- --trials 3            # sustained multi-trial benchmark
//!   cargo run --release --bin bitnet-bench -- <model.gguf>          # real GGUF: GPU vs CPU equivalence, answers & sustained tok/s
//!   cargo run --release --bin bitnet-bench -- --layers 8            # faster synthetic layer-count override

use std::io::Write;
use std::time::Instant;

use ternary_rs::{load_model, ChatTemplate, GgufFile, Tokenizer, TransformerModel, BACKEND_ENV};

struct TrialMetrics {
    prefill_ms: f64,
    prefill_tps: f64,
    decode_ms_per_tok: f64,
    decode_tps: f64,
}

fn bench_single_trial(
    model: &TransformerModel,
    prefill_len: usize,
    decode_tokens: usize,
) -> (TrialMetrics, Vec<f32>) {
    let prompt: Vec<u32> = (0..prefill_len)
        .map(|i| ((i * 31 + 7) % model.vocab_size()) as u32)
        .collect();
    let mut cache = model.create_kv_cache(prefill_len + decode_tokens + 16);

    let prefill_start = Instant::now();
    let mut last_logits = model.forward_cached_last(&prompt, &mut cache);
    let prefill_sec = prefill_start.elapsed().as_secs_f64();
    let prefill_tps = prefill_len as f64 / prefill_sec;

    let vocab = model.vocab_size();
    let mut next_tok = 42u32 % vocab as u32;
    let decode_start = Instant::now();
    for step in 0..decode_tokens {
        last_logits = model.forward_cached_last(&[next_tok], &mut cache);
        next_tok = ((next_tok as usize + step + 13) % vocab) as u32;
    }
    let decode_sec = decode_start.elapsed().as_secs_f64();
    let decode_ms_per_tok = (decode_sec * 1000.0) / decode_tokens as f64;
    let decode_tps = decode_tokens as f64 / decode_sec;

    (
        TrialMetrics {
            prefill_ms: prefill_sec * 1000.0,
            prefill_tps,
            decode_ms_per_tok,
            decode_tps,
        },
        last_logits,
    )
}

fn median_f64(mut vals: Vec<f64>) -> f64 {
    vals.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let mid = vals.len() / 2;
    if vals.len().is_multiple_of(2) {
        0.5 * (vals[mid - 1] + vals[mid])
    } else {
        vals[mid]
    }
}

fn bench_sustained(
    label: &str,
    model: &TransformerModel,
    prefill_len: usize,
    decode_tokens: usize,
    trials: usize,
) -> Vec<f32> {
    let trials = trials.max(1);
    let mut metrics = Vec::with_capacity(trials);
    let mut final_logits = Vec::new();

    for t in 0..trials {
        let (m, logits) = bench_single_trial(model, prefill_len, decode_tokens);
        let run_label = if trials == 1 {
            label.to_string()
        } else {
            format!("{label}#{t}")
        };
        println!(
            "  {:12} | prefill ({:2} tok): {:7.1} ms ({:6.1} tok/s) | decode ({:2} tok): {:7.1} ms/tok ({:6.2} tok/s)",
            run_label,
            prefill_len,
            m.prefill_ms,
            m.prefill_tps,
            decode_tokens,
            m.decode_ms_per_tok,
            m.decode_tps,
        );
        metrics.push(m);
        final_logits = logits;
    }

    if trials > 1 {
        let med_prefill_tps = median_f64(metrics.iter().map(|m| m.prefill_tps).collect());
        let best_prefill_tps = metrics.iter().map(|m| m.prefill_tps).fold(0.0f64, f64::max);
        let med_decode_tps = median_f64(metrics.iter().map(|m| m.decode_tps).collect());
        let best_decode_tps = metrics.iter().map(|m| m.decode_tps).fold(0.0f64, f64::max);
        let mean_decode_tps =
            metrics.iter().map(|m| m.decode_tps).sum::<f64>() / metrics.len() as f64;
        println!(
            "  [{label} sustained ({trials} trials): prefill median={med_prefill_tps:.1} / best={best_prefill_tps:.1} tok/s | decode median={med_decode_tps:.2} / mean={mean_decode_tps:.2} / best={best_decode_tps:.2} tok/s]"
        );
    }

    final_logits
}

struct PromptTrace {
    prompt: String,
    prefill_logits: Vec<f32>,
    generated_ids: Vec<u32>,
    generated_text: String,
}

fn argmax_token(logits: &[f32]) -> u32 {
    logits
        .iter()
        .copied()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal))
        .map(|(idx, _)| idx as u32)
        .unwrap_or(0)
}

fn top_k_ids(logits: &[f32], k: usize) -> Vec<u32> {
    let mut indexed: Vec<(u32, f32)> = logits
        .iter()
        .copied()
        .enumerate()
        .map(|(i, v)| (i as u32, v))
        .collect();
    indexed.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    indexed.into_iter().take(k).map(|(id, _)| id).collect()
}

fn run_prompt_suite(
    model: &TransformerModel,
    tokenizer: &Tokenizer,
    model_name: Option<&str>,
    gen_len: usize,
) -> Vec<PromptTrace> {
    let detected_tpl = tokenizer.detect_chat_template(model_name);
    let chat_tpl = if detected_tpl != ChatTemplate::Raw {
        detected_tpl
    } else if tokenizer.token_id("<|user|>").is_some() {
        ChatTemplate::Falcon3Role
    } else {
        ChatTemplate::BitNetRoleEot
    };
    let prompts: [String; 4] = [
        "The capital of France is".to_string(),
        "In computer science, a binary search algorithm".to_string(),
        "The sum of 2 and 2 is".to_string(),
        tokenizer.format_chat_user_turn(chat_tpl, "What is the capital of France?"),
    ];

    let add_bos = tokenizer.should_add_bos();
    let mut traces = Vec::with_capacity(prompts.len());
    for prompt in prompts {
        let prompt_ids = tokenizer.encode(&prompt, add_bos);
        let mut cache = model.create_kv_cache(prompt_ids.len() + gen_len + 8);
        let prefill_logits = model.forward_cached_last(&prompt_ids, &mut cache);
        assert!(
            prefill_logits.iter().all(|v| v.is_finite()),
            "non-finite prefill logits on prompt {prompt:?}"
        );

        let mut next_tok = argmax_token(&prefill_logits);
        let mut generated_ids = Vec::with_capacity(gen_len);
        for _ in 0..gen_len {
            if tokenizer.is_eos_token(next_tok) {
                break;
            }
            generated_ids.push(next_tok);
            let step_logits = model.forward_cached_last(&[next_tok], &mut cache);
            next_tok = argmax_token(&step_logits);
        }

        let generated_text = tokenizer.decode(&generated_ids);
        traces.push(PromptTrace {
            prompt,
            prefill_logits,
            generated_ids,
            generated_text,
        });
    }
    traces
}

fn main() {
    let args: Vec<String> = std::env::args().collect();

    let mut model_path: Option<String> = None;
    let mut n_layers_override: Option<usize> = None;
    let mut prefill_len = 32usize;
    let mut decode_tokens = 32usize;
    let mut trials_override: Option<usize> = None;
    let mut cpu_only = false;

    let mut i = 1;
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
            "--trials" => {
                trials_override = Some(args[i + 1].parse().expect("invalid --trials"));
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

    println!("=== Ternary End-to-End Inference Benchmark (override: {BACKEND_ENV}) ===\n");

    if let Some(ref path) = model_path {
        let trials = trials_override.unwrap_or(3);
        run_gguf_bench(path, prefill_len, decode_tokens, trials, cpu_only, true);
    } else {
        let n_layers = n_layers_override.unwrap_or(30);
        let trials = trials_override.unwrap_or(1);
        run_synthetic_2b_gguf_bench(n_layers, prefill_len, decode_tokens, trials, cpu_only);
    }
}

fn f32_to_f16_bits(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32 - 127 + 15;
    let mant = ((bits >> 13) & 0x03FF) as u16;
    if exp <= 0 {
        sign
    } else if exp >= 31 {
        sign | 0x7C00
    } else {
        sign | ((exp as u16) << 10) | mant
    }
}

fn run_synthetic_2b_gguf_bench(
    n_layers: usize,
    prefill_len: usize,
    decode_tokens: usize,
    trials: usize,
    cpu_only: bool,
) {
    let embed_dim = 2560usize;
    let intermediate = 6912usize;
    let n_heads = 20usize;
    let n_kv_heads = 5usize;
    let kv_dim = n_kv_heads * (embed_dim / n_heads);
    let vocab_size = 128_256usize;
    let alignment = 32usize;

    println!(
        "Building synthetic BitNet-b1.58-2B-4T GGUF ({n_layers} layers, embed={embed_dim}, intermediate={intermediate}, heads={n_heads}/{n_kv_heads}, vocab={vocab_size})..."
    );
    let build_start = Instant::now();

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
    push_str(&mut meta, "general.name", "synthetic-bitnet-2b-4t");
    push_u32(&mut meta, "bitnet.vocab_size", vocab_size as u32);
    push_u32(&mut meta, "bitnet.embedding_length", embed_dim as u32);
    push_u32(&mut meta, "bitnet.block_count", n_layers as u32);
    push_u32(&mut meta, "bitnet.attention.head_count", n_heads as u32);
    push_u32(
        &mut meta,
        "bitnet.attention.head_count_kv",
        n_kv_heads as u32,
    );
    push_u32(&mut meta, "bitnet.context_length", 4096);
    push_u32(&mut meta, "bitnet.feed_forward_length", intermediate as u32);
    push_f32(&mut meta, "bitnet.rope.freq_base", 500_000.0);
    push_f32(&mut meta, "bitnet.attention.layer_norm_rms_epsilon", 1e-5);
    push_str(&mut meta, "bitnet.hidden_act", "relu2");

    push_str(&mut meta, "tokenizer.ggml.model", "gpt2");
    push_u32(&mut meta, "tokenizer.ggml.bos_token_id", 128_000);
    push_u32(&mut meta, "tokenizer.ggml.eos_token_id", 128_001);

    let mut tok_arr = Vec::with_capacity(vocab_size * 14);
    tok_arr.extend_from_slice(&8u32.to_le_bytes());
    tok_arr.extend_from_slice(&(vocab_size as u64).to_le_bytes());
    for idx in 0..vocab_size {
        let s = format!("t{idx}");
        tok_arr.extend_from_slice(&(s.len() as u64).to_le_bytes());
        tok_arr.extend_from_slice(s.as_bytes());
    }
    meta.push(("tokenizer.ggml.tokens".to_string(), 9, tok_arr));

    // Deterministic valid I2_S byte LUT (codes 0, 1, 2 only)
    let mut lut = [0u8; 256];
    for (idx, slot) in lut.iter_mut().enumerate() {
        let c0 = (idx % 3) as u8;
        let c1 = ((idx / 3) % 3) as u8;
        let c2 = ((idx / 9) % 3) as u8;
        let c3 = ((idx / 27) % 3) as u8;
        *slot = (c0 << 6) | (c1 << 4) | (c2 << 2) | c3;
    }

    let make_i2s = |rows: usize, cols: usize, seed: u64, scale: f32| -> Vec<u8> {
        let packed = (rows * cols) / 4;
        let mut buf = vec![0u8; packed + 32];
        let mut s = seed ^ 0x9E37_79B9_7F4A_7C15;
        for b in &mut buf[..packed] {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            *b = lut[(s & 0xFF) as usize];
        }
        buf[packed..packed + 4].copy_from_slice(&scale.to_le_bytes());
        buf
    };

    let make_f32_ones = |len: usize| -> Vec<u8> {
        std::iter::repeat_n(1.0f32, len)
            .flat_map(|v| v.to_le_bytes())
            .collect()
    };

    let mut tensors: Vec<(String, Vec<u64>, u32, Vec<u8>)> = Vec::new();
    let mut emb_bytes = vec![0u8; vocab_size * embed_dim * 2];
    for (idx, chunk) in emb_bytes.chunks_exact_mut(2).enumerate() {
        let h = f32_to_f16_bits((((idx * 7 + 3) % 251) as f32 - 125.0) * 0.001);
        chunk.copy_from_slice(&h.to_le_bytes());
    }
    tensors.push((
        "token_embd.weight".to_string(),
        vec![vocab_size as u64, embed_dim as u64],
        1, // F16
        emb_bytes,
    ));

    let q_template = make_i2s(embed_dim, embed_dim, 1, 0.02);
    let k_template = make_i2s(kv_dim, embed_dim, 2, 0.025);
    let gate_template = make_i2s(intermediate, embed_dim, 3, 0.015);
    let down_template = make_i2s(embed_dim, intermediate, 4, 0.02);
    let norm_embed = make_f32_ones(embed_dim);
    let norm_inter = make_f32_ones(intermediate);

    for l in 0..n_layers {
        tensors.push((
            format!("blk.{l}.attn_q.weight"),
            vec![embed_dim as u64, embed_dim as u64],
            36,
            q_template.clone(),
        ));
        tensors.push((
            format!("blk.{l}.attn_k.weight"),
            vec![kv_dim as u64, embed_dim as u64],
            36,
            k_template.clone(),
        ));
        tensors.push((
            format!("blk.{l}.attn_v.weight"),
            vec![kv_dim as u64, embed_dim as u64],
            36,
            k_template.clone(),
        ));
        tensors.push((
            format!("blk.{l}.attn_output.weight"),
            vec![embed_dim as u64, embed_dim as u64],
            36,
            q_template.clone(),
        ));
        tensors.push((
            format!("blk.{l}.ffn_gate.weight"),
            vec![intermediate as u64, embed_dim as u64],
            36,
            gate_template.clone(),
        ));
        tensors.push((
            format!("blk.{l}.ffn_up.weight"),
            vec![intermediate as u64, embed_dim as u64],
            36,
            gate_template.clone(),
        ));
        tensors.push((
            format!("blk.{l}.ffn_down.weight"),
            vec![embed_dim as u64, intermediate as u64],
            36,
            down_template.clone(),
        ));
        for name in [
            format!("blk.{l}.attn_norm.weight"),
            format!("blk.{l}.ffn_norm.weight"),
            format!("blk.{l}.attn_sub_norm.weight"),
        ] {
            tensors.push((name, vec![embed_dim as u64], 0, norm_embed.clone()));
        }
        tensors.push((
            format!("blk.{l}.ffn_sub_norm.weight"),
            vec![intermediate as u64],
            0,
            norm_inter.clone(),
        ));
    }
    tensors.push((
        "output_norm.weight".to_string(),
        vec![embed_dim as u64],
        0,
        norm_embed,
    ));

    let align_up = |off: usize| -> usize { off.div_ceil(alignment) * alignment };
    let temp_path = std::env::temp_dir().join(format!(
        "ternary-rs-synth-bench-{}.gguf",
        std::process::id()
    ));
    {
        let file = std::fs::File::create(&temp_path).expect("create temp synthetic gguf");
        let mut out = std::io::BufWriter::new(file);
        let mut header = Vec::new();
        header.extend_from_slice(&0x46554747u32.to_le_bytes());
        header.extend_from_slice(&3u32.to_le_bytes());
        header.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        header.extend_from_slice(&(meta.len() as u64).to_le_bytes());
        for (k, ty, bytes) in &meta {
            header.extend_from_slice(&(k.len() as u64).to_le_bytes());
            header.extend_from_slice(k.as_bytes());
            header.extend_from_slice(&ty.to_le_bytes());
            header.extend_from_slice(bytes);
        }
        let mut rel_offset = 0usize;
        for (name, shape, ggml_type, data) in &tensors {
            header.extend_from_slice(&(name.len() as u64).to_le_bytes());
            header.extend_from_slice(name.as_bytes());
            header.extend_from_slice(&(shape.len() as u32).to_le_bytes());
            for &dim in shape.iter().rev() {
                header.extend_from_slice(&dim.to_le_bytes());
            }
            header.extend_from_slice(&ggml_type.to_le_bytes());
            header.extend_from_slice(&(rel_offset as u64).to_le_bytes());
            rel_offset = align_up(rel_offset + data.len());
        }
        let data_start = align_up(header.len());
        header.resize(data_start, 0);
        out.write_all(&header).unwrap();

        let mut written_data = 0usize;
        for (_, _, _, data) in &tensors {
            out.write_all(data).unwrap();
            written_data += data.len();
            let pad = align_up(written_data) - written_data;
            if pad > 0 {
                out.write_all(&vec![0u8; pad]).unwrap();
                written_data += pad;
            }
        }
        out.flush().unwrap();
    }
    println!(
        "  (Wrote synthetic GGUF in {:.2}s)\n",
        build_start.elapsed().as_secs_f64()
    );

    let path_str = temp_path.to_str().expect("utf-8 temp path");
    run_gguf_bench(
        path_str,
        prefill_len,
        decode_tokens,
        trials,
        cpu_only,
        false,
    );
    let _ = std::fs::remove_file(&temp_path);
}

fn run_gguf_bench(
    model_path: &str,
    prefill_len: usize,
    decode_tokens: usize,
    trials: usize,
    cpu_only: bool,
    run_prompts: bool,
) {
    let gguf = GgufFile::open(model_path).expect("failed to open GGUF");
    let config = gguf.model_config().expect("failed to read config");

    println!(
        "Model ({model_path}): {} layers, embed_dim={} (head_dim={}), intermediate={}, vocab={} ({:.0} MB)\n",
        config.n_layers,
        config.embedding_dim,
        config.head_dim,
        config.intermediate_size,
        config.vocab_size,
        gguf.total_tensor_bytes() as f64 / (1024.0 * 1024.0),
    );

    println!("--- End-to-End Loaded Model (Sustained Throughput & Validation) ---");
    let mut loaded = load_model(model_path).expect("failed to load model");

    if !cpu_only && loaded.model.is_gpu_resident() {
        let model_name = loaded.config.model_name.clone();
        let gpu_logits = bench_sustained("wgpu", &loaded.model, prefill_len, decode_tokens, trials);
        let gpu_prompts = if run_prompts {
            Some(run_prompt_suite(
                &loaded.model,
                &loaded.tokenizer,
                model_name.as_deref(),
                16,
            ))
        } else {
            None
        };

        loaded.model.use_cpu_backend();
        let cpu_logits = bench_sustained("cpu", &loaded.model, prefill_len, decode_tokens, trials);
        let cpu_prompts = if run_prompts {
            Some(run_prompt_suite(
                &loaded.model,
                &loaded.tokenizer,
                model_name.as_deref(),
                16,
            ))
        } else {
            None
        };

        let max_diff = cpu_logits
            .iter()
            .zip(gpu_logits.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let mean_diff = cpu_logits
            .iter()
            .zip(gpu_logits.iter())
            .map(|(a, b)| (a - b).abs())
            .sum::<f32>()
            / cpu_logits.len().max(1) as f32;
        println!(
            "  [benchmark logit equivalence (cpu vs wgpu): max_abs_diff = {max_diff:.6}, mean_abs_diff = {mean_diff:.6}]"
        );

        if let (Some(cp_list), Some(gp_list)) = (cpu_prompts, gpu_prompts) {
            println!("\n--- Real-Prompt Greedy Generation & Backend Equivalence (16 tokens) ---");
            for (cp, gp) in cp_list.iter().zip(gp_list.iter()) {
                let p_max_diff = cp
                    .prefill_logits
                    .iter()
                    .zip(gp.prefill_logits.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                let cpu_top5 = top_k_ids(&cp.prefill_logits, 5);
                let gpu_top5 = top_k_ids(&gp.prefill_logits, 5);
                let top1_match = cpu_top5.first() == gpu_top5.first();
                let top5_overlap = cpu_top5.iter().filter(|id| gpu_top5.contains(id)).count();
                let tok_matches = cp
                    .generated_ids
                    .iter()
                    .zip(gp.generated_ids.iter())
                    .take_while(|(a, b)| a == b)
                    .count();
                let cmp_len = cp.generated_ids.len().max(gp.generated_ids.len());

                println!("  Prompt: {:?}", cp.prompt);
                println!(
                    "    prefill max_abs_diff={p_max_diff:.6}, top1_match={top1_match}, top5_overlap={top5_overlap}/5, greedy_prefix_match={tok_matches}/{cmp_len}"
                );
                println!("    cpu   : \"{}{}\"", cp.prompt, cp.generated_text);
                println!("    wgpu  : \"{}{}\"", gp.prompt, gp.generated_text);
            }
        }
        return;
    }

    if cpu_only && loaded.model.is_gpu_resident() {
        loaded.model.use_cpu_backend();
    }

    let _ = bench_sustained("cpu", &loaded.model, prefill_len, decode_tokens, trials);
    if run_prompts {
        let cpu_prompts = run_prompt_suite(
            &loaded.model,
            &loaded.tokenizer,
            loaded.config.model_name.as_deref(),
            16,
        );
        println!("\n--- Real-Prompt Greedy Generation (16 tokens) ---");
        for cp in &cpu_prompts {
            let top5 = top_k_ids(&cp.prefill_logits, 5);
            println!(
                "  cpu (top5={top5:?}, {} tok) | \"{}{}\"",
                cp.generated_ids.len(),
                cp.prompt,
                cp.generated_text
            );
        }
    }
}
