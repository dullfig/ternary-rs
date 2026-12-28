//! OpenAI-compatible HTTP/1.1 & SSE inference server and MultiSlice `--probe-json` scanner.
//!
//! Usage:
//!   bitnet-serve --model <path.gguf> --bind 127.0.0.1 --port 8080 --max-seq-len 4096 [--api-key-file <path>]
//!   bitnet-serve --probe-json [--probe-models-dir <DIR>] [--model <FILE>]

use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::time::Instant;

use ternary_rs::{load_model, OpenAiServer, ServerConfig};

fn print_usage_and_exit() -> ! {
    eprintln!("Usage:");
    eprintln!("  bitnet-serve --model <model.gguf> [options]");
    eprintln!("  bitnet-serve --probe-json [--probe-models-dir <dir>] [--model <file>]");
    eprintln!();
    eprintln!("Options:");
    eprintln!(
        "  --model, -m <path>         GGUF model file path (positional <model.gguf> also accepted)"
    );
    eprintln!("  --bind, --host <addr>      Bind address (default: 127.0.0.1)");
    eprintln!("  --port, -p <port>          Bind port (default: 8080)");
    eprintln!("  --max-seq-len, --ctx-size, -c <tokens>  KV cache context window (default: min(model_ctx, 16384))");
    eprintln!("  --max-tokens <n>           Default max_tokens when omitted (default: 512)");
    eprintln!("  --model-id, --alias <id>   Model ID reported by /v1/models");
    eprintln!(
        "  --api-key <token>          Require `Authorization: Bearer <token>` on all endpoints"
    );
    eprintln!("  --api-key-file <path>      Read Bearer API key from file (trimmed)");
    eprintln!("  --raw                      Disable chat template formatting");
    eprintln!("  --probe-json               Print header-only hardware & GGUF fit JSON to stdout and exit 0");
    eprintln!("  --probe-models-dir <dir>   Directory of .gguf files to scan with --probe-json");
    std::process::exit(1);
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 || args.iter().any(|a| a == "--help" || a == "-h") {
        print_usage_and_exit();
    }

    let mut probe_mode = false;
    let mut probe_dir: Option<PathBuf> = None;
    let mut model_paths: Vec<PathBuf> = Vec::new();
    let mut host = "127.0.0.1".to_string();
    let mut port: u16 = 8080;
    let mut model_id_override: Option<String> = None;
    let mut ctx_override: Option<usize> = None;
    let mut default_max_tokens: usize = 512;
    let mut api_key: Option<String> = None;
    let mut api_key_file: Option<PathBuf> = None;
    let mut force_raw = false;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--probe-json" => {
                probe_mode = true;
            }
            "--probe-models-dir" => {
                i += 1;
                let dir = args.get(i).unwrap_or_else(|| print_usage_and_exit());
                probe_dir = Some(PathBuf::from(dir));
            }
            "--model" | "-m" => {
                i += 1;
                let p = args.get(i).unwrap_or_else(|| print_usage_and_exit());
                model_paths.push(PathBuf::from(p));
            }
            "--bind" | "--host" => {
                i += 1;
                let val = args.get(i).unwrap_or_else(|| print_usage_and_exit());
                if let Some((h, p_str)) = val.rsplit_once(':') {
                    if !h.is_empty() && !h.contains(':') {
                        if let Ok(parsed_port) = p_str.parse::<u16>() {
                            host = h.to_string();
                            port = parsed_port;
                            i += 1;
                            continue;
                        }
                    }
                }
                host = val.clone();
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
            "--max-seq-len" | "--ctx-size" | "-c" => {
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
            "--api-key-file" => {
                i += 1;
                let p = args.get(i).unwrap_or_else(|| print_usage_and_exit());
                api_key_file = Some(PathBuf::from(p));
            }
            "--raw" => {
                force_raw = true;
            }
            other if !other.starts_with('-') => {
                model_paths.push(PathBuf::from(other));
            }
            other => {
                eprintln!("Unknown option: {other}");
                print_usage_and_exit();
            }
        }
        i += 1;
    }

    // Fast header-only probe mode: print single JSON document to stdout and exit 0.
    if probe_mode {
        let json = OpenAiServer::probe_json(probe_dir.as_deref(), &model_paths);
        println!("{json}");
        return;
    }

    let Some(model_path_buf) = model_paths.first().cloned() else {
        eprintln!("Missing model path (pass --model <path.gguf> or positional <path.gguf>)");
        print_usage_and_exit();
    };

    if let Some(key_path) = api_key_file {
        let raw_key = match std::fs::read_to_string(&key_path) {
            Ok(s) => s,
            Err(e) => {
                eprintln!("Failed to read --api-key-file {}: {e}", key_path.display());
                std::process::exit(1);
            }
        };
        let trimmed = raw_key.trim().to_string();
        if trimmed.is_empty() {
            eprintln!(
                "Error: --api-key-file {} is empty after trimming whitespace",
                key_path.display()
            );
            std::process::exit(1);
        }
        api_key = Some(trimmed);
    }

    let model_path_str = model_path_buf.to_string_lossy().to_string();
    let sha_path = model_path_buf.clone();
    let sha_handle = std::thread::spawn(move || OpenAiServer::compute_file_sha256(&sha_path).ok());

    eprintln!("Loading model from: {model_path_str}");
    let load_start = Instant::now();
    let loaded = match load_model(&model_path_str) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("Failed to load model: {e}");
            std::process::exit(1);
        }
    };
    let weights_sha256 = sha_handle.join().ok().flatten();

    let weights_file_name = Path::new(&model_path_buf)
        .file_name()
        .and_then(|s| s.to_str())
        .map(|s| s.to_string());

    let derived_id = model_id_override
        .or_else(|| loaded.config.model_name.clone())
        .unwrap_or_else(|| {
            Path::new(&model_path_buf)
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("ternary-rs")
                .to_string()
        });

    let max_seq_len = ctx_override
        .unwrap_or_else(|| (loaded.config.context_length as usize).clamp(512, 16384))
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

    let trained_ctx = loaded.config.context_length;
    let server = OpenAiServer::new(loaded.model, loaded.tokenizer, cfg);
    server.set_model_metadata(trained_ctx, weights_file_name, weights_sha256);

    eprintln!(
        "Model loaded in {:.1}s — id=\"{}\", template={:?}, ctx={}/{}",
        load_start.elapsed().as_secs_f64(),
        server.model_id(),
        server.chat_template(),
        max_seq_len,
        trained_ctx,
    );
    eprintln!("OpenAI-compatible endpoint listening on http://{local_addr}/v1");
    eprintln!("  Capabilities:     GET  http://{local_addr}/v1/capabilities");
    eprintln!("  Models:           GET  http://{local_addr}/v1/models");
    eprintln!("  Chat completions: POST http://{local_addr}/v1/chat/completions");
    eprintln!("  Completions:      POST http://{local_addr}/v1/completions");
    eprintln!("  Tokenize:         POST http://{local_addr}/v1/tokenize");
    eprintln!("  Health:           GET  http://{local_addr}/health");

    if let Err(e) = server.serve_blocking(listener) {
        eprintln!("Server exited with error: {e}");
        std::process::exit(1);
    }
}
