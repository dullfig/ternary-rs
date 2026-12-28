//! OpenAI-compatible HTTP/1.1 & SSE inference server binary for BitNet / Falcon-3 GGUF models.
//!
//! Usage:
//!   cargo run --release --bin bitnet-serve -- <model.gguf> [options]
//!
//! Options:
//!   --host <addr>        Bind address (default: 127.0.0.1)
//!   --port <port>        Bind port (default: 8080)
//!   --model-id <id>      Model ID reported by /v1/models (default: GGUF general.name or filename stem)
//!   --ctx-size <tokens>  KV cache context capacity (default: min(model.context_length, 4096))
//!   --max-tokens <n>     Default max completion tokens when omitted in request (default: 512)
//!   --api-key <key>      Optional Bearer API key required in Authorization header
//!   --raw                Disable chat-template wrapping on /v1/chat/completions

use std::net::TcpListener;
use std::path::Path;
use std::time::Instant;

use ternary_rs::loader::load_model;
use ternary_rs::server::{OpenAiServer, ServerConfig};

fn print_usage_and_exit() -> ! {
    eprintln!("Usage: bitnet-serve <model.gguf> [options]");
    eprintln!("Options:");
    eprintln!("  --host <addr>        Bind address (default: 127.0.0.1)");
    eprintln!("  --port <port>        Bind port (default: 8080)");
    eprintln!("  --model-id <id>      Model ID reported by /v1/models");
    eprintln!("  --ctx-size <tokens>  KV cache context window (default: min(model_ctx, 4096))");
    eprintln!("  --max-tokens <n>     Default max_tokens when omitted (default: 512)");
    eprintln!("  --api-key <token>    Require `Authorization: Bearer <token>`");
    eprintln!("  --raw                Disable chat template formatting");
    std::process::exit(1);
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 || args.iter().any(|a| a == "--help" || a == "-h") {
        print_usage_and_exit();
    }

    let model_path = &args[1];
    let mut host = "127.0.0.1".to_string();
    let mut port: u16 = 8080;
    let mut model_id_override: Option<String> = None;
    let mut ctx_override: Option<usize> = None;
    let mut default_max_tokens: usize = 512;
    let mut api_key: Option<String> = None;
    let mut force_raw = false;

    let mut i = 2;
    while i < args.len() {
        match args[i].as_str() {
            "--host" => {
                i += 1;
                host = args
                    .get(i)
                    .cloned()
                    .unwrap_or_else(|| print_usage_and_exit());
            }
            "--port" | "-p" => {
                i += 1;
                port = args
                    .get(i)
                    .and_then(|s| s.parse().ok())
                    .unwrap_or_else(|| print_usage_and_exit());
            }
            "--model-id" | "--alias" => {
                i += 1;
                model_id_override = Some(
                    args.get(i)
                        .cloned()
                        .unwrap_or_else(|| print_usage_and_exit()),
                );
            }
            "--ctx-size" | "-c" => {
                i += 1;
                ctx_override = Some(
                    args.get(i)
                        .and_then(|s| s.parse().ok())
                        .unwrap_or_else(|| print_usage_and_exit()),
                );
            }
            "--max-tokens" => {
                i += 1;
                default_max_tokens = args
                    .get(i)
                    .and_then(|s| s.parse().ok())
                    .unwrap_or_else(|| print_usage_and_exit());
            }
            "--api-key" => {
                i += 1;
                api_key = Some(
                    args.get(i)
                        .cloned()
                        .unwrap_or_else(|| print_usage_and_exit()),
                );
            }
            "--raw" => {
                force_raw = true;
            }
            other => {
                eprintln!("Unknown option: {other}");
                print_usage_and_exit();
            }
        }
        i += 1;
    }

    eprintln!("Loading model from: {model_path}");
    let load_start = Instant::now();
    let loaded = match load_model(model_path) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("Failed to load model: {e}");
            std::process::exit(1);
        }
    };

    let derived_id = model_id_override
        .or_else(|| loaded.config.model_name.clone())
        .unwrap_or_else(|| {
            Path::new(model_path)
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("ternary-rs")
                .to_string()
        });

    let max_seq_len = ctx_override
        .unwrap_or_else(|| (loaded.config.context_length as usize).clamp(512, 4096))
        .max(64);

    let cfg = ServerConfig {
        model_id: derived_id,
        max_seq_len,
        default_max_tokens,
        api_key,
        force_raw_template: force_raw,
        model_name_hint: loaded.config.model_name.clone(),
    };

    let bind_addr = format!("{host}:{port}");
    let listener = match TcpListener::bind(&bind_addr) {
        Ok(l) => l,
        Err(e) => {
            eprintln!("Failed to bind {bind_addr}: {e}");
            std::process::exit(1);
        }
    };
    let local_addr = listener.local_addr().expect("bound socket address");

    let server = OpenAiServer::new(loaded.model, loaded.tokenizer, cfg);
    eprintln!(
        "Model loaded in {:.1}s — id=\"{}\", template={:?}, ctx={}",
        load_start.elapsed().as_secs_f64(),
        server.model_id(),
        server.chat_template(),
        max_seq_len,
    );
    eprintln!("OpenAI-compatible endpoint listening on http://{local_addr}/v1");
    eprintln!("  Models:           GET  http://{local_addr}/v1/models");
    eprintln!("  Chat completions: POST http://{local_addr}/v1/chat/completions");
    eprintln!("  Completions:      POST http://{local_addr}/v1/completions");
    eprintln!("  Health:           GET  http://{local_addr}/health");

    if let Err(e) = server.serve_blocking(listener) {
        eprintln!("Server exited with error: {e}");
        std::process::exit(1);
    }
}
