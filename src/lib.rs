//! # ternary-rs
//!
//! Pure-Rust 1.58-bit inference engine for ternary LLMs.
//!
//! Ternary weights ∈ {-1, 0, +1} eliminate floating-point multiplication entirely.
//! The matmul hot path reduces to conditional addition: add, subtract, or skip.
//!
//! ## Kernel strategies
//!
//! - **I2S**: 2-bit packed weights, scalar add/sub/skip loop with SIMD.
//! - **LUT (TL1)**: Group 2 weights → 4-bit index into 9-entry precomputed table.
//!   Replaces arithmetic with table lookup.
//!
//! ## Design constraints
//!
//! - Guarded `unsafe` only for documented SIMD and byte-reinterpretation helpers
//! - F32 activations; f16 is permitted for weight storage, not intermediate activations
//! - No external ML framework dependencies
//! - GGUF model loading (same format as BitNet.cpp / llama.cpp)

pub mod compute;
pub mod gguf;
pub mod layers;
pub mod loader;
pub mod ops;
pub mod server;
pub mod tensor;
pub mod tokenizer;

pub use gguf::{GgmlType, GgufError, GgufFile, MetadataValue, ModelConfig, TensorInfo};
pub use loader::{load_model, LoadedModel};
pub use tensor::{ActivationTensor, EmbeddingTable, FloatTensor, Ternary, TernaryTensor};
pub use tokenizer::Tokenizer;
