//! BPE tokenizer — loads vocabulary from GGUF metadata.
//!
//! Supports two BPE variants:
//! - **SentencePiece** (LLaMA): score-based merges, `▁` for spaces, `<0xHH>` byte fallback
//! - **GPT-2** (BitNet b1.58): merge-list based, byte-level Unicode mapping, regex pre-tokenization
//!
//! The variant is auto-detected from `tokenizer.ggml.model` metadata.

use std::collections::HashMap;

use crate::gguf::{GgufError, GgufFile};

/// Token type flags from GGUF metadata.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum TokenType {
    Normal = 1,
    Unknown = 2,
    Control = 3,
    UserDefined = 4,
    Unused = 5,
    Byte = 6,
}

impl TokenType {
    fn from_i32(v: i32) -> Self {
        match v {
            1 => TokenType::Normal,
            2 => TokenType::Unknown,
            3 => TokenType::Control,
            4 => TokenType::UserDefined,
            5 => TokenType::Unused,
            6 => TokenType::Byte,
            _ => TokenType::Normal,
        }
    }
}

/// Which BPE variant this tokenizer uses.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BpeMode {
    /// SentencePiece BPE: score-based merges, `▁` for spaces.
    SentencePiece,
    /// GPT-2 BPE: merge-list based, byte-level Unicode mapping.
    Gpt2,
}

/// Pre-tokenizer type — controls how text is split before BPE.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PreTokenizerType {
    /// Standard GPT-2 regex: `'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ...`
    Gpt2,
    /// LLaMA3 regex: case-insensitive contractions, 3-digit numbers.
    Llama3,
    /// Qwen2 / Qwen3 regex: case-insensitive contractions, individual single digits (`\p{N}`).
    Qwen2,
    /// Falcon3 sequence (`Punctuation(Contiguous)` → `ByteLevel` regex → `Digits(individual)`).
    Falcon3,
}

/// Detected prompt/chat template style for interactive generation and validation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChatTemplate {
    /// Raw completion (base model, no role wrapper).
    Raw,
    /// `microsoft/BitNet-b1.58-2B-4T` style: `User: {msg}<|eot_id|>Assistant: `
    BitNetRoleEot,
    /// LLaMA-3 Instruct header style: `<|start_header_id|>user<|end_header_id|>\n\n{msg}<|eot_id|>...`
    Llama3Header,
    /// Falcon-3 Instruct style: `<|user|>\n{msg}\n<|assistant|>\n`
    Falcon3Role,
    /// ChatML style: `<|im_start|>user\n{msg}<|im_end|>\n<|im_start|>assistant\n`
    ChatMl,
}

/// A BPE tokenizer loaded from GGUF metadata.
pub struct Tokenizer {
    /// Token ID → token string.
    vocab: Vec<String>,
    /// Token ID → merge score (SentencePiece) or 0.0 (GPT-2).
    scores: Vec<f32>,
    /// Token ID → token type.
    token_types: Vec<TokenType>,
    /// Token string → token ID (for encoding).
    token_to_id: HashMap<String, u32>,
    /// Byte fallback tokens: byte value → token ID.
    byte_to_token: [u32; 256],
    /// Beginning of sequence token ID.
    bos_token_id: u32,
    /// Primary end of sequence token ID.
    eos_token_id: u32,
    /// Whether prompts should automatically prepend `bos_token_id` by default.
    add_bos_token: bool,
    /// All recognized end-of-sequence / end-of-turn stop token IDs (e.g. `128001` and `128009` `<|eot_id|>`).
    eos_token_ids: Vec<u32>,
    /// Control / user-defined special tokens matched verbatim before BPE pre-tokenization (longest-first).
    special_tokens: Vec<(String, u32)>,
    /// Fast first-byte filter for `special_tokens` so `encode()` skips prefix scans on ordinary characters.
    special_first_bytes: [bool; 256],
    /// Raw Jinja `tokenizer.chat_template` string from GGUF metadata, if present.
    chat_template_raw: Option<String>,
    /// BPE variant.
    mode: BpeMode,
    /// Pre-tokenizer type (how text is split before BPE).
    pre_type: PreTokenizerType,
    /// GPT-2 merge list: `"left\0right"` → rank (lower = merge first; `'\0'` never appears in GPT-2 vocab tokens).
    merge_ranks: HashMap<String, u32>,
}

impl Tokenizer {
    /// Construct a BPE tokenizer (`SentencePiece` or `GPT-2` / `LLaMA-3` / `Falcon-3`) from parsed GGUF header metadata.
    ///
    /// # Arguments
    /// * `gguf` - parsed `GgufFile` containing `tokenizer.ggml.*` metadata keys
    ///
    /// # Errors
    /// Returns `GgufError::MissingMetadata` or `GgufError::MetadataTypeMismatch` if `tokenizer.ggml.tokens` is missing or invalid.
    pub fn from_gguf(gguf: &GgufFile) -> Result<Self, GgufError> {
        // Detect tokenizer model type
        let model_type = gguf
            .get_metadata("tokenizer.ggml.model")
            .and_then(|v| v.as_str())
            .unwrap_or("llama")
            .to_string();

        let mode = if model_type == "gpt2" {
            BpeMode::Gpt2
        } else {
            BpeMode::SentencePiece
        };

        // Detect pre-tokenizer type from tokenizer.ggml.pre metadata
        let pre_str = gguf
            .get_metadata("tokenizer.ggml.pre")
            .and_then(|v| v.as_str())
            .unwrap_or("default");

        // Extract token strings
        let tokens_meta = gguf
            .get_metadata("tokenizer.ggml.tokens")
            .ok_or_else(|| GgufError::MissingMetadata("tokenizer.ggml.tokens".into()))?;
        let tokens_arr = tokens_meta
            .as_array()
            .ok_or_else(|| GgufError::MetadataTypeMismatch {
                key: "tokenizer.ggml.tokens".into(),
                expected: "array",
            })?;

        let vocab: Vec<String> = tokens_arr
            .iter()
            .map(|v| v.as_str().unwrap_or("").to_string())
            .collect();
        let vocab_size = vocab.len();

        let pre_type = match pre_str {
            "falcon3" | "falcon" | "falcon_e" | "falcon-e" => PreTokenizerType::Falcon3,
            "qwen2" | "qwen3" | "qwen" => PreTokenizerType::Qwen2,
            "llama3" | "llama-v3" | "llama-bpe" | "smaug-bpe" => PreTokenizerType::Llama3,
            "default"
                if mode == BpeMode::Gpt2
                    && vocab.iter().any(|t| t == "<|im_start|>")
                    && vocab.iter().any(|t| t == "<|im_end|>") =>
            {
                PreTokenizerType::Qwen2
            }
            "default"
                if mode == BpeMode::Gpt2
                    && vocab.iter().any(|t| t == "<|user|>")
                    && vocab.iter().any(|t| t == "<|assistant|>")
                    && !vocab.iter().any(|t| t == "<|begin_of_text|>") =>
            {
                PreTokenizerType::Falcon3
            }
            "default"
                if mode == BpeMode::Gpt2 && vocab.iter().any(|t| t == "<|begin_of_text|>") =>
            {
                PreTokenizerType::Llama3
            }
            _ => PreTokenizerType::Gpt2,
        };

        // Extract scores (may be absent for GPT-2)
        let scores: Vec<f32> = if let Some(scores_meta) = gguf.get_metadata("tokenizer.ggml.scores")
        {
            if let Some(arr) = scores_meta.as_array() {
                arr.iter().map(|v| v.as_f32().unwrap_or(0.0)).collect()
            } else {
                vec![0.0; vocab_size]
            }
        } else {
            vec![0.0; vocab_size]
        };

        // Extract token types (optional)
        let token_types: Vec<TokenType> =
            if let Some(types_meta) = gguf.get_metadata("tokenizer.ggml.token_type") {
                if let Some(arr) = types_meta.as_array() {
                    arr.iter()
                        .map(|v| TokenType::from_i32(v.as_i32().unwrap_or(1)))
                        .collect()
                } else {
                    vec![TokenType::Normal; vocab_size]
                }
            } else {
                vec![TokenType::Normal; vocab_size]
            };

        // Extract merge list for GPT-2
        let merges: Vec<String> = if mode == BpeMode::Gpt2 {
            if let Some(merges_meta) = gguf.get_metadata("tokenizer.ggml.merges") {
                if let Some(arr) = merges_meta.as_array() {
                    arr.iter()
                        .map(|v| v.as_str().unwrap_or("").to_string())
                        .collect()
                } else {
                    Vec::new()
                }
            } else {
                Vec::new()
            }
        } else {
            Vec::new()
        };

        // Special tokens: parse `eos_token_id` first so GGUFs that omit `bos_token_id`
        // (such as Qwen2/Qwen3, where token ID 1 is ASCII `"` `0x22`) default `bos_token_id`
        // to `eos_token_id` rather than aliasing onto printable token ID 1.
        let eos_token_id = gguf
            .get_metadata("tokenizer.ggml.eos_token_id")
            .and_then(|v| v.as_u32())
            .unwrap_or(2);

        let bos_token_id = gguf
            .get_metadata("tokenizer.ggml.bos_token_id")
            .and_then(|v| v.as_u32())
            .unwrap_or(eos_token_id);

        // Honor explicit `tokenizer.ggml.add_bos_token` when present; otherwise only prepend
        // BOS automatically when `bos_token_id != eos_token_id` (Falcon-3 sets both to 11
        // `<|endoftext|>` and does not prepend BOS by default).
        let add_bos_token = gguf
            .get_metadata("tokenizer.ggml.add_bos_token")
            .and_then(|v| v.as_bool())
            .unwrap_or(bos_token_id != eos_token_id);

        let chat_template_raw = gguf
            .get_metadata("tokenizer.chat_template")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string());

        let mut tok = Self::from_parts_with_mode(
            vocab,
            scores,
            token_types,
            bos_token_id,
            eos_token_id,
            mode,
            pre_type,
            &merges,
        )?;
        tok.add_bos_token = add_bos_token;
        tok.chat_template_raw = chat_template_raw;
        Ok(tok)
    }

    /// Build tokenizer from raw parts (SentencePiece mode, for testing).
    #[cfg(test)]
    pub(crate) fn from_parts(
        vocab: Vec<String>,
        scores: Vec<f32>,
        token_types: Vec<TokenType>,
        bos_token_id: u32,
        eos_token_id: u32,
    ) -> Result<Self, GgufError> {
        Self::from_parts_with_mode(
            vocab,
            scores,
            token_types,
            bos_token_id,
            eos_token_id,
            BpeMode::SentencePiece,
            PreTokenizerType::Gpt2,
            &[],
        )
    }

    /// Build tokenizer from raw parts (GPT-2 mode, for testing).
    #[cfg(test)]
    pub(crate) fn from_parts_gpt2(
        vocab: Vec<String>,
        token_types: Vec<TokenType>,
        bos_token_id: u32,
        eos_token_id: u32,
        merges: &[String],
    ) -> Result<Self, GgufError> {
        let scores = vec![0.0; vocab.len()];
        Self::from_parts_with_mode(
            vocab,
            scores,
            token_types,
            bos_token_id,
            eos_token_id,
            BpeMode::Gpt2,
            PreTokenizerType::Gpt2,
            merges,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn from_parts_with_mode(
        vocab: Vec<String>,
        scores: Vec<f32>,
        token_types: Vec<TokenType>,
        bos_token_id: u32,
        eos_token_id: u32,
        mode: BpeMode,
        pre_type: PreTokenizerType,
        merges: &[String],
    ) -> Result<Self, GgufError> {
        // Build reverse lookup
        let mut token_to_id = HashMap::with_capacity(vocab.len());
        for (id, token) in vocab.iter().enumerate() {
            token_to_id.insert(token.clone(), id as u32);
        }

        // Build byte fallback table
        let mut byte_to_token = [u32::MAX; 256];
        match mode {
            BpeMode::SentencePiece => {
                // SentencePiece uses "<0xHH>" format
                for byte_val in 0..=255u8 {
                    let hex_token = format!("<0x{:02X}>", byte_val);
                    if let Some(&id) = token_to_id.get(&hex_token) {
                        byte_to_token[byte_val as usize] = id;
                    }
                }
            }
            BpeMode::Gpt2 => {
                // GPT-2 uses Unicode-mapped single characters for each byte
                for byte_val in 0..=255u8 {
                    let ch = gpt2_byte_to_char(byte_val);
                    let s: String = std::iter::once(ch).collect();
                    if let Some(&id) = token_to_id.get(&s) {
                        byte_to_token[byte_val as usize] = id;
                    }
                }
            }
        }

        // Build merge rank table for GPT-2 keyed by `"left\0right"` for zero-allocation pair lookup
        let mut merge_ranks = HashMap::with_capacity(merges.len());
        for (rank, merge_str) in merges.iter().enumerate() {
            if let Some((left, right)) = merge_str.split_once(' ') {
                let mut key = String::with_capacity(left.len() + 1 + right.len());
                key.push_str(left);
                key.push('\0');
                key.push_str(right);
                merge_ranks.insert(key, rank as u32);
            }
        }

        // Collect all end-of-sequence / end-of-turn token IDs (e.g. BitNet-b1.58-2B-4T uses
        // both 128001 `<|end_of_text|>` and 128009 `<|eot_id|>`).
        let mut eos_token_ids = vec![eos_token_id];
        for candidate in [
            "<|eot_id|>",
            "<|end_of_text|>",
            "<|endoftext|>",
            "<|im_end|>",
            "</s>",
            "<|end|>",
        ] {
            if let Some(&id) = token_to_id.get(candidate) {
                if !eos_token_ids.contains(&id) {
                    eos_token_ids.push(id);
                }
            }
        }

        // Collect control / user-defined special tokens so chat templates like `<|eot_id|>`
        // or `<|start_header_id|>` encode as single token IDs rather than splitting into ASCII punctuation.
        let mut special_tokens: Vec<(String, u32)> = vocab
            .iter()
            .enumerate()
            .filter_map(|(idx, tok_str)| {
                if tok_str.is_empty() {
                    return None;
                }
                let ttype = token_types.get(idx).copied().unwrap_or(TokenType::Normal);
                let is_delimited_special = tok_str.starts_with("<|") && tok_str.ends_with("|>");
                if matches!(ttype, TokenType::Control | TokenType::UserDefined)
                    || is_delimited_special
                {
                    Some((tok_str.clone(), idx as u32))
                } else {
                    None
                }
            })
            .collect();
        special_tokens.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then_with(|| a.1.cmp(&b.1)));
        let mut special_first_bytes = [false; 256];
        for (s, _) in &special_tokens {
            if let Some(&b0) = s.as_bytes().first() {
                special_first_bytes[b0 as usize] = true;
            }
        }

        Ok(Self {
            vocab,
            scores,
            token_types,
            token_to_id,
            byte_to_token,
            bos_token_id,
            eos_token_id,
            add_bos_token: bos_token_id != eos_token_id,
            eos_token_ids,
            special_tokens,
            special_first_bytes,
            chat_template_raw: None,
            mode,
            pre_type,
            merge_ranks,
        })
    }

    /// Vocabulary size.
    pub fn vocab_size(&self) -> usize {
        self.vocab.len()
    }

    /// Beginning-of-sequence token ID.
    pub fn bos_token_id(&self) -> u32 {
        self.bos_token_id
    }

    /// Whether prompts should automatically prepend `bos_token_id` on initial encoding.
    #[inline]
    pub fn should_add_bos(&self) -> bool {
        self.add_bos_token
    }

    /// End-of-sequence token ID.
    pub fn eos_token_id(&self) -> u32 {
        self.eos_token_id
    }

    /// All recognized end-of-sequence / end-of-turn stop token IDs.
    pub fn eos_token_ids(&self) -> &[u32] {
        &self.eos_token_ids
    }

    /// Whether `id` is any recognized end-of-sequence or end-of-turn stop token.
    #[inline]
    pub fn is_eos_token(&self, id: u32) -> bool {
        self.eos_token_ids.contains(&id)
    }

    /// Raw Jinja `tokenizer.chat_template` string from GGUF metadata, if present.
    pub fn chat_template_raw(&self) -> Option<&str> {
        self.chat_template_raw.as_deref()
    }

    /// Whether this tokenizer carries Qwen3 `<think>` / `</think>` reasoning tags.
    pub(crate) fn uses_qwen3_thinking_tags(&self) -> bool {
        self.chat_template_raw
            .as_deref()
            .is_some_and(|tpl| tpl.contains("<think>"))
            || self.token_to_id.contains_key("<think>")
    }

    /// Detect the appropriate chat/prompt template from GGUF `tokenizer.chat_template` metadata, vocabulary tokens, and optional model name.
    ///
    /// # Arguments
    /// * `model_name` - optional model name hint (e.g., `ModelConfig::model_name`)
    pub fn detect_chat_template(&self, model_name: Option<&str>) -> ChatTemplate {
        if let Some(ref tpl) = self.chat_template_raw {
            if tpl.contains("<|start_header_id|>") {
                return ChatTemplate::Llama3Header;
            }
            if (tpl.contains("Assistant:") && tpl.contains("<|eot_id|>"))
                || (tpl.contains("BITNETAssistant:") && self.token_to_id.contains_key("<|eot_id|>"))
            {
                return ChatTemplate::BitNetRoleEot;
            }
            if tpl.contains("<|im_start|>") {
                return ChatTemplate::ChatMl;
            }
            if tpl.contains("<|user|>") {
                return ChatTemplate::Falcon3Role;
            }
        }

        let name_lower = model_name.unwrap_or("").to_lowercase();
        if name_lower.contains("instruct") || name_lower.contains("chat") {
            if self.token_to_id.contains_key("<|user|>") {
                return ChatTemplate::Falcon3Role;
            }
            if self.token_to_id.contains_key("<|start_header_id|>") && name_lower.contains("llama")
            {
                return ChatTemplate::Llama3Header;
            }
            if self.token_to_id.contains_key("<|im_start|>") {
                return ChatTemplate::ChatMl;
            }
            if self.token_to_id.contains_key("<|eot_id|>") {
                return ChatTemplate::BitNetRoleEot;
            }
        }

        ChatTemplate::Raw
    }

    /// Format a single user turn according to `template` and append the assistant generation prompt.
    ///
    /// # Arguments
    /// * `template` - `ChatTemplate` style to apply
    /// * `user_msg` - user prompt text
    pub fn format_chat_user_turn(&self, template: ChatTemplate, user_msg: &str) -> String {
        self.format_chat_messages(template, &[("user", user_msg)])
    }

    /// Format a multi-turn conversation (`(role, content)` pairs) according to `template`,
    /// appending the assistant generation prompt at the end.
    ///
    /// # Arguments
    /// * `template` - `ChatTemplate` style to apply
    /// * `messages` - ordered slice of `(role, content)` tuples (`"system"`, `"developer"`, `"user"`, `"assistant"`, `"tool"`)
    pub fn format_chat_messages(
        &self,
        template: ChatTemplate,
        messages: &[(&str, &str)],
    ) -> String {
        match template {
            ChatTemplate::Raw => {
                if messages.len() == 1 && messages[0].0.eq_ignore_ascii_case("user") {
                    return messages[0].1.to_string();
                }
                let mut out = String::new();
                for &(role, content) in messages {
                    let label = match role.to_ascii_lowercase().as_str() {
                        "system" | "developer" => "System",
                        "assistant" => "Assistant",
                        "tool" => "Tool",
                        _ => "User",
                    };
                    out.push_str(label);
                    out.push_str(": ");
                    out.push_str(content.trim());
                    out.push('\n');
                }
                out.push_str("Assistant: ");
                out
            }
            ChatTemplate::BitNetRoleEot => {
                let mut out = String::new();
                for &(role, content) in messages {
                    let label = match role.to_ascii_lowercase().as_str() {
                        "system" | "developer" => "System",
                        "assistant" => "Assistant",
                        "tool" => "Tool",
                        _ => "User",
                    };
                    out.push_str(label);
                    out.push_str(": ");
                    out.push_str(content.trim());
                    out.push_str("<|eot_id|>");
                }
                out.push_str("Assistant: ");
                out
            }
            ChatTemplate::Llama3Header => {
                let mut out = String::new();
                for &(role, content) in messages {
                    let norm_role = match role.to_ascii_lowercase().as_str() {
                        "system" | "developer" => "system",
                        "assistant" => "assistant",
                        "tool" => "ipython",
                        _ => "user",
                    };
                    out.push_str("<|start_header_id|>");
                    out.push_str(norm_role);
                    out.push_str("<|end_header_id|>\n\n");
                    out.push_str(content.trim());
                    out.push_str("<|eot_id|>");
                }
                out.push_str("<|start_header_id|>assistant<|end_header_id|>\n\n");
                out
            }
            ChatTemplate::Falcon3Role => {
                let mut out = String::new();
                for &(role, content) in messages {
                    match role.to_ascii_lowercase().as_str() {
                        "system" | "developer" => {
                            out.push_str("<|system|>\n");
                            out.push_str(content.trim());
                            out.push('\n');
                        }
                        "assistant" => {
                            out.push_str("<|assistant|>\n");
                            out.push_str(content.trim());
                            out.push_str("<|endoftext|>\n");
                        }
                        _ => {
                            out.push_str("<|user|>\n");
                            out.push_str(content.trim());
                            out.push('\n');
                        }
                    }
                }
                out.push_str("<|assistant|>\n");
                out
            }
            ChatTemplate::ChatMl => {
                let mut out = String::new();
                let mut i = 0usize;
                while i < messages.len() {
                    let (role, content) = messages[i];
                    if role.eq_ignore_ascii_case("tool") {
                        // Qwen2.5/Qwen3 ChatML groups consecutive tool results inside a `<|im_start|>user` turn.
                        out.push_str("<|im_start|>user");
                        while i < messages.len() && messages[i].0.eq_ignore_ascii_case("tool") {
                            let c = messages[i].1.trim();
                            out.push('\n');
                            if c.starts_with("<tool_response>") && c.ends_with("</tool_response>") {
                                out.push_str(c);
                            } else {
                                out.push_str("<tool_response>\n");
                                out.push_str(c);
                                out.push_str("\n</tool_response>");
                            }
                            i += 1;
                        }
                        out.push_str("<|im_end|>\n");
                        continue;
                    }
                    let norm_role = match role.to_ascii_lowercase().as_str() {
                        "system" | "developer" => "system",
                        "assistant" => "assistant",
                        _ => "user",
                    };
                    out.push_str("<|im_start|>");
                    out.push_str(norm_role);
                    out.push('\n');
                    out.push_str(content.trim());
                    out.push_str("<|im_end|>\n");
                    i += 1;
                }
                out.push_str("<|im_start|>assistant\n");
                if self.uses_qwen3_thinking_tags() {
                    out.push_str("<think>\n\n</think>\n\n");
                }
                out
            }
        }
    }

    /// Return the default role-boundary stop strings associated with `template`.
    ///
    /// # Arguments
    /// * `template` - active `ChatTemplate`
    pub fn default_stop_markers(template: ChatTemplate) -> &'static [&'static str] {
        match template {
            ChatTemplate::Raw => &[],
            ChatTemplate::BitNetRoleEot => &[
                "User: ",
                "\nUser:",
                "<|eot_id|>",
                "<|end_of_text|>",
                "<|begin_of_text|>",
            ],
            _ => &[
                "<|user|>",
                "<|assistant|>",
                "<|system|>",
                "<|endoftext|>",
                "<|eot_id|>",
                "<|im_end|>",
                "<|start_header_id|>",
            ],
        }
    }

    /// Look up the raw vocabulary token string for `id`.
    ///
    /// # Arguments
    /// * `id` - vocabulary token index (`< vocab_size()`)
    ///
    /// # Panics
    /// Panics if `id as usize >= self.vocab_size()`.
    pub fn token(&self, id: u32) -> &str {
        &self.vocab[id as usize]
    }

    /// Look up the token ID for an exact raw vocabulary string, returning `None` if absent.
    ///
    /// # Arguments
    /// * `token` - raw vocabulary entry (e.g., `"ĠParis"` or `"<|eot_id|>"`)
    pub fn token_id(&self, token: &str) -> Option<u32> {
        self.token_to_id.get(token).copied()
    }

    /// Get token type.
    #[cfg(test)]
    pub(crate) fn token_type(&self, id: u32) -> TokenType {
        self.token_types[id as usize]
    }

    /// Encode UTF-8 `text` into BPE token IDs, matching special/control tokens verbatim before pre-tokenization.
    ///
    /// # Arguments
    /// * `text` - input text or formatted chat prompt
    /// * `add_bos` - whether to prepend `bos_token_id()` if not already present (pass `should_add_bos()` for model default)
    pub fn encode(&self, text: &str, add_bos: bool) -> Vec<u32> {
        if text.is_empty() {
            return if add_bos {
                vec![self.bos_token_id]
            } else {
                Vec::new()
            };
        }

        let mut encoded = Vec::new();
        let mut seg_start = 0usize;
        let mut pos = 0usize;

        while pos < text.len() {
            let mut matched: Option<(&str, u32)> = None;
            let b0 = text.as_bytes()[pos];
            if self.special_first_bytes[b0 as usize] {
                let rest = &text[pos..];
                for (spec_str, spec_id) in &self.special_tokens {
                    if rest.starts_with(spec_str.as_str()) {
                        matched = Some((spec_str.as_str(), *spec_id));
                        break;
                    }
                }
            }

            if let Some((spec_str, spec_id)) = matched {
                if seg_start < pos {
                    self.encode_plain_segment(&text[seg_start..pos], seg_start == 0, &mut encoded);
                }
                encoded.push(spec_id);
                pos += spec_str.len();
                seg_start = pos;
            } else {
                let ch = text[pos..].chars().next().unwrap();
                pos += ch.len_utf8();
            }
        }

        if seg_start < text.len() {
            self.encode_plain_segment(&text[seg_start..], seg_start == 0, &mut encoded);
        }

        if add_bos && encoded.first() != Some(&self.bos_token_id) {
            let mut with_bos = Vec::with_capacity(encoded.len() + 1);
            with_bos.push(self.bos_token_id);
            with_bos.extend_from_slice(&encoded);
            return with_bos;
        }

        encoded
    }

    fn encode_plain_segment(&self, segment: &str, is_first_segment: bool, tokens: &mut Vec<u32>) {
        if segment.is_empty() {
            return;
        }
        match self.mode {
            BpeMode::SentencePiece => {
                self.encode_sentencepiece_segment(segment, is_first_segment, tokens)
            }
            BpeMode::Gpt2 => self.encode_gpt2(segment, tokens),
        }
    }

    /// Decode a slice of token IDs back into a UTF-8 string, skipping BOS, EOS, and control tokens.
    ///
    /// # Arguments
    /// * `tokens` - slice of vocabulary token IDs
    pub fn decode(&self, tokens: &[u32]) -> String {
        match self.mode {
            BpeMode::SentencePiece => self.decode_sentencepiece(tokens),
            BpeMode::Gpt2 => self.decode_gpt2(tokens),
        }
    }

    /// Decode a single generated token ID into its raw UTF-8 bytes for incremental streaming,
    /// allowing multi-byte UTF-8 sequences split across consecutive byte-level BPE tokens to
    /// reassemble without `U+FFFD` replacement characters.
    ///
    /// # Arguments
    /// * `id` - generated token ID
    /// * `is_first_sentencepiece_tok` - strip leading SentencePiece space when `id` is the first completion token
    pub fn decode_token_bytes(&self, id: u32, is_first_sentencepiece_tok: bool) -> Vec<u8> {
        if (id as usize) >= self.vocab.len() || id == self.bos_token_id || self.is_eos_token(id) {
            return Vec::new();
        }
        let token_type = self.token_types[id as usize];
        if token_type == TokenType::Control {
            return Vec::new();
        }
        let token_str = &self.vocab[id as usize];
        match self.mode {
            BpeMode::Gpt2 => {
                let mut bytes = Vec::with_capacity(token_str.len());
                gpt2_append_token_bytes(token_str, token_type, &mut bytes);
                bytes
            }
            BpeMode::SentencePiece => {
                if token_type == TokenType::Byte {
                    if let Some(b) = parse_byte_token(token_str) {
                        return vec![b];
                    }
                    return Vec::new();
                }
                let mut replaced = token_str.replace('\u{2581}', " ");
                if is_first_sentencepiece_tok && replaced.starts_with(' ') {
                    replaced.remove(0);
                }
                replaced.into_bytes()
            }
        }
    }

    // -----------------------------------------------------------------------
    // SentencePiece BPE
    // -----------------------------------------------------------------------

    fn encode_sentencepiece_segment(&self, text: &str, prepend_space: bool, tokens: &mut Vec<u32>) {
        let text = if prepend_space {
            format!(" {}", text).replace(' ', "\u{2581}")
        } else {
            text.replace(' ', "\u{2581}")
        };

        let mut symbols = self.sp_initial_tokenize(&text);
        self.sp_bpe_merge(&mut symbols);
        tokens.extend(symbols.iter().map(|s| s.token_id));
    }

    fn decode_sentencepiece(&self, tokens: &[u32]) -> String {
        let mut text = String::new();

        for &id in tokens {
            if id == self.bos_token_id || self.is_eos_token(id) {
                continue;
            }
            let token_str = &self.vocab[id as usize];
            let token_type = self.token_types[id as usize];

            match token_type {
                TokenType::Byte => {
                    if let Some(byte_val) = parse_byte_token(token_str) {
                        text.push(byte_val as char);
                    }
                }
                TokenType::Control => {}
                _ => {
                    text.push_str(token_str);
                }
            }
        }

        text = text.replace('\u{2581}', " ");
        if text.starts_with(' ') {
            text = text[1..].to_string();
        }
        text
    }

    fn sp_initial_tokenize(&self, text: &str) -> Vec<Symbol> {
        let mut symbols = Vec::new();
        for ch in text.chars() {
            let ch_str = ch.to_string();
            if let Some(&id) = self.token_to_id.get(&ch_str) {
                symbols.push(Symbol {
                    text: ch_str,
                    token_id: id,
                });
            } else {
                let mut buf = [0u8; 4];
                let bytes = ch.encode_utf8(&mut buf);
                for b in bytes.bytes() {
                    let byte_id = self.byte_to_token[b as usize];
                    if byte_id != u32::MAX {
                        symbols.push(Symbol {
                            text: format!("<0x{:02X}>", b),
                            token_id: byte_id,
                        });
                    }
                }
            }
        }
        symbols
    }

    fn sp_bpe_merge(&self, symbols: &mut Vec<Symbol>) {
        loop {
            if symbols.len() < 2 {
                break;
            }

            let mut best_score = f32::INFINITY;
            let mut best_idx = usize::MAX;
            let mut best_id = 0u32;

            for i in 0..symbols.len() - 1 {
                let merged = format!("{}{}", symbols[i].text, symbols[i + 1].text);
                if let Some(&id) = self.token_to_id.get(&merged) {
                    let score = self.scores[id as usize];
                    if score < best_score {
                        best_score = score;
                        best_idx = i;
                        best_id = id;
                    }
                }
            }

            if best_idx == usize::MAX {
                break;
            }

            let merged_text = format!("{}{}", symbols[best_idx].text, symbols[best_idx + 1].text);
            symbols[best_idx] = Symbol {
                text: merged_text,
                token_id: best_id,
            };
            symbols.remove(best_idx + 1);
        }
    }

    // -----------------------------------------------------------------------
    // GPT-2 BPE
    // -----------------------------------------------------------------------

    fn encode_gpt2(&self, text: &str, tokens: &mut Vec<u32>) {
        // Pre-tokenize: split into words using the appropriate regex pattern
        let words = match self.pre_type {
            PreTokenizerType::Gpt2 => gpt2_pre_tokenize(text),
            PreTokenizerType::Llama3 => llama3_pre_tokenize(text),
            PreTokenizerType::Qwen2 => qwen2_pre_tokenize(text),
            PreTokenizerType::Falcon3 => falcon3_pre_tokenize(text),
        };

        for word in &words {
            // Convert each byte to its GPT-2 Unicode character
            let chars: Vec<String> = word
                .bytes()
                .map(|b| gpt2_byte_to_char(b).to_string())
                .collect();

            // Apply BPE merges
            let merged = self.gpt2_bpe_merge(chars);

            // Look up each merged piece in vocabulary
            for piece in &merged {
                if let Some(&id) = self.token_to_id.get(piece) {
                    tokens.push(id);
                } else {
                    // Byte-level fallback: shouldn't happen in GPT-2 (every byte is in vocab)
                    for b in piece.bytes() {
                        let byte_id = self.byte_to_token[b as usize];
                        if byte_id != u32::MAX {
                            tokens.push(byte_id);
                        }
                    }
                }
            }
        }
    }

    fn decode_gpt2(&self, tokens: &[u32]) -> String {
        let mut bytes = Vec::new();

        for &id in tokens {
            if id == self.bos_token_id || self.is_eos_token(id) {
                continue;
            }
            let token_type = self.token_types[id as usize];
            if token_type == TokenType::Control {
                continue;
            }

            let token_str = &self.vocab[id as usize];
            gpt2_append_token_bytes(token_str, token_type, &mut bytes);
        }

        String::from_utf8_lossy(&bytes).to_string()
    }

    fn gpt2_bpe_merge(&self, mut symbols: Vec<String>) -> Vec<String> {
        if symbols.len() < 2 || self.merge_ranks.is_empty() {
            return symbols;
        }
        let mut pair_key = String::with_capacity(32);
        loop {
            if symbols.len() < 2 {
                break;
            }

            // Find the pair with the lowest merge rank without per-pair heap allocations
            let mut best_rank = u32::MAX;
            let mut best_idx = usize::MAX;

            for i in 0..symbols.len() - 1 {
                pair_key.clear();
                pair_key.push_str(&symbols[i]);
                pair_key.push('\0');
                pair_key.push_str(&symbols[i + 1]);
                if let Some(&rank) = self.merge_ranks.get(&pair_key) {
                    if rank < best_rank {
                        best_rank = rank;
                        best_idx = i;
                    }
                }
            }

            if best_idx == usize::MAX {
                break;
            }

            let right = symbols.remove(best_idx + 1);
            symbols[best_idx].push_str(&right);
        }

        symbols
    }
}

impl std::fmt::Debug for Tokenizer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "Tokenizer(vocab={}, bos={}, eos={}, mode={:?})",
            self.vocab.len(),
            self.bos_token_id,
            self.eos_token_id,
            self.mode,
        )
    }
}

/// A symbol during BPE processing.
#[derive(Debug, Clone)]
struct Symbol {
    text: String,
    token_id: u32,
}

/// Parse a byte fallback token like "<0x41>" → Some(0x41).
fn parse_byte_token(s: &str) -> Option<u8> {
    if s.len() == 6 && s.starts_with("<0x") && s.ends_with('>') {
        u8::from_str_radix(&s[3..5], 16).ok()
    } else {
        None
    }
}

// ---------------------------------------------------------------------------
// GPT-2 byte ↔ Unicode mapping
// ---------------------------------------------------------------------------

/// GPT-2's byte→Unicode mapping. Printable ASCII and Latin-1 supplement map
/// to themselves; control chars and gaps map to U+0100 onwards.
pub(crate) fn gpt2_byte_to_char(b: u8) -> char {
    // Build the mapping: printable ranges stay put, gaps fill from U+0100
    let b = b as u32;
    let ch = match b {
        // ASCII printable: ! (33) through ~ (126)
        33..=126 => b,
        // Latin-1 supplement: ¡ (161) through ¬ (172)
        161..=172 => b,
        // Latin-1 supplement: ® (174) through ÿ (255)
        174..=255 => b,
        // Everything else: map to U+0100+
        _ => {
            // Count how many "direct" bytes come before this one
            let mut offset = 0u32;
            for i in 0..=255u32 {
                let is_direct = matches!(i, 33..=126 | 161..=172 | 174..=255);
                if i == b {
                    return char::from_u32(256 + offset).unwrap();
                }
                if !is_direct {
                    offset += 1;
                }
            }
            unreachable!()
        }
    };
    char::from_u32(ch).unwrap()
}

/// Try reversing GPT-2's 256-codepoint Unicode→byte table, returning `None` for literal
/// unmapped characters (e.g. raw `'\n'`, `'\t'`, `' '`, or Unicode codepoints >= U+0144).
fn gpt2_try_char_to_byte(ch: char) -> Option<u8> {
    let cp = ch as u32;
    if matches!(cp, 33..=126 | 161..=172 | 174..=255) {
        return Some(cp as u8);
    }
    if cp >= 256 {
        let offset = (cp - 256) as usize;
        const GAP_BYTES: [u8; 68] = [
            0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23,
            24, 25, 26, 27, 28, 29, 30, 31, 32, 127, 128, 129, 130, 131, 132, 133, 134, 135, 136,
            137, 138, 139, 140, 141, 142, 143, 144, 145, 146, 147, 148, 149, 150, 151, 152, 153,
            154, 155, 156, 157, 158, 159, 160, 173,
        ];
        if offset < GAP_BYTES.len() {
            return Some(GAP_BYTES[offset]);
        }
    }
    None
}

/// Reverse GPT-2 Unicode→byte mapping.
#[cfg(test)]
fn gpt2_char_to_byte(ch: char) -> u8 {
    gpt2_try_char_to_byte(ch).unwrap_or(b'?')
}

/// Append the decoded UTF-8 bytes of a GPT-2 vocabulary token.
///
/// `TokenType::UserDefined` tokens (such as Falcon-3's added literal `"\n"` token ID 12)
/// store raw UTF-8 strings directly in GGUF `tokenizer.ggml.tokens` rather than GPT-2
/// byte-mapped codepoints (`"Ċ"`). Standard BPE tokens decode through GPT-2's 256-entry
/// byte table, falling back to literal UTF-8 encoding for any unmapped character.
fn gpt2_append_token_bytes(token_str: &str, token_type: TokenType, out: &mut Vec<u8>) {
    if token_type == TokenType::UserDefined {
        out.extend_from_slice(token_str.as_bytes());
        return;
    }
    let mut utf8_buf = [0u8; 4];
    for ch in token_str.chars() {
        if let Some(b) = gpt2_try_char_to_byte(ch) {
            out.push(b);
        } else {
            out.extend_from_slice(ch.encode_utf8(&mut utf8_buf).as_bytes());
        }
    }
}

// ---------------------------------------------------------------------------
// GPT-2 pre-tokenization
// ---------------------------------------------------------------------------

/// Split text into words using a simplified GPT-2 regex pattern.
///
/// GPT-2 pattern: `'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+`
///
/// We implement this without a regex crate via manual character-class matching.
fn gpt2_pre_tokenize(text: &str) -> Vec<String> {
    let chars: Vec<char> = text.chars().collect();
    let n = chars.len();
    let mut result = Vec::new();
    let mut i = 0;

    while i < n {
        // Try contractions first: 's, 't, 're, 've, 'm, 'll, 'd
        if chars[i] == '\'' && i + 1 < n {
            if let Some(contraction) = try_contraction(&chars, i) {
                result.push(contraction.0.to_string());
                i += contraction.1;
                continue;
            }
        }

        // Optional leading space + letters
        if (chars[i] == ' ' && i + 1 < n && chars[i + 1].is_alphabetic())
            || chars[i].is_alphabetic()
        {
            let start = i;
            if chars[i] == ' ' {
                i += 1;
            }
            while i < n && chars[i].is_alphabetic() {
                i += 1;
            }
            let word: String = chars[start..i].iter().collect();
            result.push(word);
            continue;
        }

        // Optional leading space + digits
        if (chars[i] == ' ' && i + 1 < n && chars[i + 1].is_ascii_digit())
            || chars[i].is_ascii_digit()
        {
            let start = i;
            if chars[i] == ' ' {
                i += 1;
            }
            while i < n && chars[i].is_ascii_digit() {
                i += 1;
            }
            let word: String = chars[start..i].iter().collect();
            result.push(word);
            continue;
        }

        // Optional leading space + other (non-whitespace, non-letter, non-digit)
        if (chars[i] == ' ' && i + 1 < n && is_other(chars[i + 1]))
            || (chars[i] != ' ' && is_other(chars[i]))
        {
            let start = i;
            if chars[i] == ' ' {
                i += 1;
            }
            while i < n && is_other(chars[i]) {
                i += 1;
            }
            let word: String = chars[start..i].iter().collect();
            result.push(word);
            continue;
        }

        // Whitespace (including lone spaces not followed by letter/digit/other)
        if chars[i].is_whitespace() {
            let start = i;
            let mut j = i;
            while j < n && chars[j].is_whitespace() {
                j += 1;
            }
            // GPT-2: `\s+(?!\S)|\s+` — when multiple whitespace chars precede non-whitespace,
            // emit all but the final space so the final space attaches to the next word.
            if j < n && j - start > 1 && chars[j - 1] == ' ' {
                i = j - 1;
            } else {
                i = j;
            }
            let word: String = chars[start..i].iter().collect();
            result.push(word);
            continue;
        }

        // Catch-all: single character
        result.push(chars[i].to_string());
        i += 1;
    }

    result
}

fn try_contraction(chars: &[char], i: usize) -> Option<(&'static str, usize)> {
    let remaining = chars.len() - i;
    if remaining >= 3 {
        let two: String = chars[i..i + 3].iter().collect();
        match two.to_lowercase().as_str() {
            "'re" => return Some(("'re", 3)),
            "'ve" => return Some(("'ve", 3)),
            "'ll" => return Some(("'ll", 3)),
            _ => {}
        }
    }
    if remaining >= 2 {
        let one: String = chars[i..i + 2].iter().collect();
        match one.to_lowercase().as_str() {
            "'s" => return Some(("'s", 2)),
            "'t" => return Some(("'t", 2)),
            "'m" => return Some(("'m", 2)),
            "'d" => return Some(("'d", 2)),
            _ => {}
        }
    }
    None
}

fn is_other(ch: char) -> bool {
    !ch.is_whitespace() && !ch.is_alphabetic() && !ch.is_ascii_digit()
}

fn is_other_llama3(ch: char) -> bool {
    !ch.is_whitespace() && !ch.is_alphabetic() && !ch.is_numeric()
}

// ---------------------------------------------------------------------------
// LLaMA3 / Falcon3 pre-tokenization
// ---------------------------------------------------------------------------

/// Split text using the LLaMA3 regex pattern (`\p{N}{1,3}` 3-digit grouping).
///
/// Pattern: `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
fn llama3_pre_tokenize(text: &str) -> Vec<String> {
    llama3_like_pre_tokenize(text, 3)
}

/// Split text using the Qwen2 / Qwen3 regex pattern (identical to LLaMA3 except `\p{N}` splits individual digits).
///
/// Pattern: `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
fn qwen2_pre_tokenize(text: &str) -> Vec<String> {
    llama3_like_pre_tokenize(text, 1)
}

fn llama3_like_pre_tokenize(text: &str, max_digits: usize) -> Vec<String> {
    let chars: Vec<char> = text.chars().collect();
    let n = chars.len();
    let mut result = Vec::new();
    let mut i = 0;

    while i < n {
        // 1. Case-insensitive contractions: 's|'t|'re|'ve|'m|'ll|'d
        if (chars[i] == '\'' || chars[i] == '\u{2019}') && i + 1 < n {
            if let Some(contraction) = try_contraction_ci(&chars, i) {
                result.push(contraction.0);
                i += contraction.1;
                continue;
            }
        }

        // 2. [^\r\n\p{L}\p{N}]?\p{L}+ — optional single non-newline, non-alphanumeric prefix
        //    (including ASCII space `' '` or punctuation) attached to letters.
        if chars[i].is_alphabetic() {
            let start = i;
            while i < n && chars[i].is_alphabetic() {
                i += 1;
            }
            let word: String = chars[start..i].iter().collect();
            result.push(word);
            continue;
        }
        if !chars[i].is_alphabetic()
            && !chars[i].is_numeric()
            && chars[i] != '\r'
            && chars[i] != '\n'
            && i + 1 < n
            && chars[i + 1].is_alphabetic()
        {
            let start = i;
            i += 1; // consume the single prefix char (e.g. leading space `' '`)
            while i < n && chars[i].is_alphabetic() {
                i += 1;
            }
            let word: String = chars[start..i].iter().collect();
            result.push(word);
            continue;
        }

        // 3. \p{N}{1,max_digits} — digits in groups of 1..=max_digits (1 for Qwen2/Qwen3, 3 for LLaMA3)
        if chars[i].is_numeric() {
            let start = i;
            let mut count = 0;
            while i < n && chars[i].is_numeric() && count < max_digits {
                i += 1;
                count += 1;
            }
            let word: String = chars[start..i].iter().collect();
            result.push(word);
            continue;
        }

        // 4. " ?[^\s\p{L}\p{N}]+[\r\n]*" — optional single space + punctuation/symbols + trailing \r\n
        if is_other_llama3(chars[i])
            || (chars[i] == ' ' && i + 1 < n && is_other_llama3(chars[i + 1]))
        {
            let start = i;
            if chars[i] == ' ' {
                i += 1;
            }
            while i < n && is_other_llama3(chars[i]) {
                i += 1;
            }
            while i < n && (chars[i] == '\r' || chars[i] == '\n') {
                i += 1;
            }
            let word: String = chars[start..i].iter().collect();
            result.push(word);
            continue;
        }

        // 5. \s*[\r\n]+ — optional whitespace followed by one or more newlines
        if chars[i] == '\r' || chars[i] == '\n' {
            let start = i;
            while i < n && (chars[i] == '\r' || chars[i] == '\n') {
                i += 1;
            }
            let word: String = chars[start..i].iter().collect();
            result.push(word);
            continue;
        }
        if chars[i].is_whitespace() {
            let start = i;
            let mut j = i;
            while j < n && chars[j].is_whitespace() && chars[j] != '\r' && chars[j] != '\n' {
                j += 1;
            }
            if j < n && (chars[j] == '\r' || chars[j] == '\n') {
                i = j;
                while i < n && (chars[i] == '\r' || chars[i] == '\n') {
                    i += 1;
                }
                let word: String = chars[start..i].iter().collect();
                result.push(word);
                continue;
            }

            // 6. \s+(?!\S) | 7. \s+
            // When multiple spaces precede non-whitespace (e.g. "    def"), `\s+(?!\S)` emits
            // all but the last space ("   ") so the final space attaches to " def" on the next step.
            if j < n && j - start > 1 {
                i = j - 1;
            } else {
                i = j;
            }
            let word: String = chars[start..i].iter().collect();
            result.push(word);
            continue;
        }

        // Catch-all: single character
        result.push(chars[i].to_string());
        i += 1;
    }

    result
}

/// Case-insensitive contraction matching for LLaMA3.
fn try_contraction_ci(chars: &[char], i: usize) -> Option<(String, usize)> {
    let remaining = chars.len() - i;
    if remaining >= 3 {
        let c1 = chars[i + 1].to_ascii_lowercase();
        let c2 = chars[i + 2].to_ascii_lowercase();
        match (c1, c2) {
            ('r', 'e') | ('v', 'e') | ('l', 'l') => {
                let s: String = chars[i..i + 3].iter().collect();
                return Some((s, 3));
            }
            _ => {}
        }
    }
    if remaining >= 2 {
        let c1 = chars[i + 1].to_ascii_lowercase();
        match c1 {
            's' | 't' | 'm' | 'd' => {
                let s: String = chars[i..i + 2].iter().collect();
                return Some((s, 2));
            }
            _ => {}
        }
    }
    None
}

// ---------------------------------------------------------------------------
// Falcon3 pre-tokenization
// ---------------------------------------------------------------------------

/// HuggingFace `tokenizers` `Punctuation` character predicate (ASCII punctuation/symbols
/// `33..=47 | 58..=64 | 91..=96 | 123..=126` plus Unicode General Category `P`).
fn is_falcon3_punctuation(ch: char) -> bool {
    if ch.is_ascii_punctuation() {
        return true;
    }
    let cp = ch as u32;
    matches!(
        cp,
        0x00A1
            | 0x00A7
            | 0x00AB
            | 0x00B6..=0x00B7
            | 0x00BB
            | 0x00BF
            | 0x037E
            | 0x0387
            | 0x055A..=0x055F
            | 0x0589..=0x058A
            | 0x05BE
            | 0x05C0
            | 0x05C3
            | 0x05C6
            | 0x05F3..=0x05F4
            | 0x0609..=0x060A
            | 0x060C..=0x060D
            | 0x061B
            | 0x061E..=0x061F
            | 0x066A..=0x066D
            | 0x06D4
            | 0x2010..=0x2027
            | 0x2030..=0x205E
            | 0x2E00..=0x2E52
            | 0x3001..=0x3003
            | 0x3008..=0x3011
            | 0x3014..=0x301F
            | 0x3030
            | 0x303D
            | 0x30A0
            | 0x30FB
            | 0xFE10..=0xFE19
            | 0xFE30..=0xFE52
            | 0xFE54..=0xFE61
            | 0xFE63
            | 0xFE68
            | 0xFE6A..=0xFE6B
            | 0xFF01..=0xFF03
            | 0xFF05..=0xFF0A
            | 0xFF0C..=0xFF0F
            | 0xFF1A..=0xFF1B
            | 0xFF1F..=0xFF20
            | 0xFF3B..=0xFF3D
            | 0xFF3F
            | 0xFF5B
            | 0xFF5D
            | 0xFF5F..=0xFF65
    )
}

/// Split text using Falcon3's 3-stage `tokenizer.json` pre-tokenizer pipeline:
/// 1. `Punctuation(Contiguous)` — isolate contiguous runs of ASCII/Unicode punctuation
/// 2. `ByteLevel(add_prefix_space=false, use_regex=true)` — GPT-2 byte-level regex split
/// 3. `Digits(individual_digits=true)` — split every numeric digit into its own 1-char token
fn falcon3_pre_tokenize(text: &str) -> Vec<String> {
    if text.is_empty() {
        return Vec::new();
    }

    // Stage 1: Punctuation(Contiguous)
    let mut stage1 = Vec::new();
    let mut chars = text.char_indices().peekable();
    while let Some((start, first_ch)) = chars.next() {
        let is_punc = is_falcon3_punctuation(first_ch);
        let mut end = start + first_ch.len_utf8();
        while let Some(&(idx, next_ch)) = chars.peek() {
            if is_falcon3_punctuation(next_ch) == is_punc {
                end = idx + next_ch.len_utf8();
                chars.next();
            } else {
                break;
            }
        }
        stage1.push((is_punc, &text[start..end]));
    }

    // Stage 2: ByteLevel regex on non-punctuation segments (punctuation runs are already isolated)
    // Stage 3: Digits(individual_digits=true)
    let mut result = Vec::new();
    for (is_punc, seg) in stage1 {
        if is_punc {
            result.push(seg.to_string());
            continue;
        }
        for piece in gpt2_pre_tokenize(seg) {
            if !piece.chars().any(|c| c.is_numeric()) {
                result.push(piece);
                continue;
            }
            let mut non_digit_buf = String::new();
            for ch in piece.chars() {
                if ch.is_numeric() {
                    if !non_digit_buf.is_empty() {
                        result.push(std::mem::take(&mut non_digit_buf));
                    }
                    result.push(ch.to_string());
                } else {
                    non_digit_buf.push(ch);
                }
            }
            if !non_digit_buf.is_empty() {
                result.push(non_digit_buf);
            }
        }
    }

    result
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    // =======================================================================
    // SentencePiece tests (existing)
    // =======================================================================

    fn make_test_tokenizer() -> Tokenizer {
        let mut vocab = Vec::new();
        let mut scores = Vec::new();
        let mut token_types = Vec::new();

        // 0: unknown
        vocab.push("<unk>".to_string());
        scores.push(0.0);
        token_types.push(TokenType::Unknown);

        // 1: BOS
        vocab.push("<s>".to_string());
        scores.push(0.0);
        token_types.push(TokenType::Control);

        // 2: EOS
        vocab.push("</s>".to_string());
        scores.push(0.0);
        token_types.push(TokenType::Control);

        // 3..258: byte tokens
        for b in 0..=255u8 {
            vocab.push(format!("<0x{:02X}>", b));
            scores.push(0.0);
            token_types.push(TokenType::Byte);
        }

        let extra_tokens: Vec<(&str, f32)> = vec![
            ("\u{2581}", 0.0),       // 259
            ("h", 0.0),              // 260
            ("e", 0.0),              // 261
            ("l", 0.0),              // 262
            ("o", 0.0),              // 263
            ("w", 0.0),              // 264
            ("r", 0.0),              // 265
            ("d", 0.0),              // 266
            ("he", 1.0),             // 267
            ("ll", 2.0),             // 268
            ("lo", 3.0),             // 269
            ("hel", 4.0),            // 270
            ("hell", 5.0),           // 271
            ("hello", 6.0),          // 272
            ("\u{2581}he", 7.0),     // 273
            ("wo", 8.0),             // 274
            ("wor", 9.0),            // 275
            ("worl", 10.0),          // 276
            ("world", 11.0),         // 277
            ("\u{2581}world", 12.0), // 278
        ];

        for (text, score) in extra_tokens {
            vocab.push(text.to_string());
            scores.push(score);
            token_types.push(TokenType::Normal);
        }

        Tokenizer::from_parts(vocab, scores, token_types, 1, 2).unwrap()
    }

    #[test]
    fn construction() {
        let tok = make_test_tokenizer();
        assert_eq!(tok.vocab_size(), 279);
        assert_eq!(tok.bos_token_id(), 1);
        assert_eq!(tok.eos_token_id(), 2);
    }

    #[test]
    fn token_lookup() {
        let tok = make_test_tokenizer();
        assert_eq!(tok.token(0), "<unk>");
        assert_eq!(tok.token(1), "<s>");
        assert_eq!(tok.token(272), "hello");
    }

    #[test]
    fn token_id_lookup() {
        let tok = make_test_tokenizer();
        assert_eq!(tok.token_id("hello"), Some(272));
        assert_eq!(tok.token_id("<s>"), Some(1));
        assert_eq!(tok.token_id("nonexistent"), None);
    }

    #[test]
    fn token_types() {
        let tok = make_test_tokenizer();
        assert_eq!(tok.token_type(0), TokenType::Unknown);
        assert_eq!(tok.token_type(1), TokenType::Control);
        assert_eq!(tok.token_type(3), TokenType::Byte);
        assert_eq!(tok.token_type(272), TokenType::Normal);
    }

    #[test]
    fn byte_fallback_table() {
        let tok = make_test_tokenizer();
        assert_eq!(tok.byte_to_token[0x41], 68);
        assert_eq!(tok.byte_to_token[0x00], 3);
        assert_eq!(tok.byte_to_token[0xFF], 258);
    }

    #[test]
    fn encode_hello() {
        let tok = make_test_tokenizer();
        let tokens = tok.encode("hello", false);
        assert_eq!(tokens, vec![259, 272]);
    }

    #[test]
    fn encode_with_bos() {
        let tok = make_test_tokenizer();
        let tokens = tok.encode("hello", true);
        assert_eq!(tokens[0], 1);
        assert_eq!(tokens.len(), 3);
    }

    #[test]
    fn encode_empty() {
        let tok = make_test_tokenizer();
        assert_eq!(tok.encode("", false), Vec::<u32>::new());
        assert_eq!(tok.encode("", true), vec![1]);
    }

    #[test]
    fn encode_hello_world() {
        let tok = make_test_tokenizer();
        let tokens = tok.encode("hello world", false);
        assert_eq!(tokens, vec![259, 272, 278]);
    }

    #[test]
    fn decode_hello() {
        let tok = make_test_tokenizer();
        let text = tok.decode(&[259, 272]);
        assert_eq!(text, "hello");
    }

    #[test]
    fn decode_skips_bos_eos() {
        let tok = make_test_tokenizer();
        let text = tok.decode(&[1, 259, 272, 2]);
        assert_eq!(text, "hello");
    }

    #[test]
    fn decode_byte_fallback() {
        let tok = make_test_tokenizer();
        let text = tok.decode(&[68]);
        assert_eq!(text, "A");
    }

    #[test]
    fn roundtrip_hello() {
        let tok = make_test_tokenizer();
        let tokens = tok.encode("hello", false);
        let decoded = tok.decode(&tokens);
        assert_eq!(decoded, "hello");
    }

    #[test]
    fn roundtrip_hello_world() {
        let tok = make_test_tokenizer();
        let tokens = tok.encode("hello world", false);
        let decoded = tok.decode(&tokens);
        assert_eq!(decoded, "hello world");
    }

    #[test]
    fn parse_byte_token_valid() {
        assert_eq!(parse_byte_token("<0x00>"), Some(0x00));
        assert_eq!(parse_byte_token("<0x41>"), Some(0x41));
        assert_eq!(parse_byte_token("<0xFF>"), Some(0xFF));
    }

    #[test]
    fn parse_byte_token_invalid() {
        assert_eq!(parse_byte_token("hello"), None);
        assert_eq!(parse_byte_token("<0xGG>"), None);
        assert_eq!(parse_byte_token("<0x0>"), None);
    }

    #[test]
    fn debug_format() {
        let tok = make_test_tokenizer();
        let debug = format!("{:?}", tok);
        assert!(debug.contains("Tokenizer"));
        assert!(debug.contains("vocab=279"));
    }

    // =======================================================================
    // GPT-2 byte mapping tests
    // =======================================================================

    #[test]
    fn gpt2_byte_char_roundtrip() {
        for b in 0..=255u8 {
            let ch = gpt2_byte_to_char(b);
            let back = gpt2_char_to_byte(ch);
            assert_eq!(b, back, "roundtrip failed for byte {b}: char={ch}");
        }
    }

    #[test]
    fn gpt2_printable_ascii_identity() {
        // Printable ASCII (33-126) maps to itself
        for b in 33..=126u8 {
            let ch = gpt2_byte_to_char(b);
            assert_eq!(ch as u32, b as u32, "byte {b} should map to itself");
        }
    }

    #[test]
    fn gpt2_space_maps_to_unicode() {
        // Space (32) is NOT in the direct range, should map to U+0100+
        let ch = gpt2_byte_to_char(b' ');
        assert!(
            ch as u32 >= 256,
            "space should map above U+00FF, got U+{:04X}",
            ch as u32
        );
    }

    #[test]
    fn gpt2_all_chars_unique() {
        let mut seen = std::collections::HashSet::new();
        for b in 0..=255u8 {
            let ch = gpt2_byte_to_char(b);
            assert!(seen.insert(ch), "duplicate char for byte {b}");
        }
    }

    // =======================================================================
    // GPT-2 pre-tokenization tests
    // =======================================================================

    #[test]
    fn gpt2_pretokenize_simple() {
        let words = gpt2_pre_tokenize("hello world");
        assert_eq!(words, vec!["hello", " world"]);
    }

    #[test]
    fn gpt2_pretokenize_contractions() {
        let words = gpt2_pre_tokenize("I'm don't");
        // "I" "'m" " don" "'t"
        assert_eq!(words.len(), 4);
        assert_eq!(words[1], "'m");
        assert_eq!(words[3], "'t");
    }

    #[test]
    fn gpt2_pretokenize_numbers() {
        let words = gpt2_pre_tokenize("test 123 abc");
        assert!(words.contains(&" 123".to_string()));
    }

    #[test]
    fn gpt2_pretokenize_punctuation() {
        let words = gpt2_pre_tokenize("hello, world!");
        // "hello" "," " world" "!"
        assert!(words.contains(&",".to_string()));
        assert!(words.contains(&"!".to_string()));
    }

    // =======================================================================
    // GPT-2 BPE tests
    // =======================================================================

    /// Build a minimal GPT-2 tokenizer for testing.
    fn make_gpt2_tokenizer() -> Tokenizer {
        let mut vocab = Vec::new();
        let mut token_types = Vec::new();

        // Token 0: BOS (control)
        vocab.push("<|endoftext|>".to_string());
        token_types.push(TokenType::Control);

        // Tokens 1-256: single-byte tokens (GPT-2 Unicode mapping)
        for b in 0..=255u8 {
            let ch = gpt2_byte_to_char(b);
            vocab.push(ch.to_string());
            token_types.push(TokenType::Normal);
        }

        // Token 257: "he" (merge of "h" + "e")
        vocab.push("he".to_string());
        token_types.push(TokenType::Normal);

        // Token 258: "ll" (merge of "l" + "l")
        vocab.push("ll".to_string());
        token_types.push(TokenType::Normal);

        // Token 259: "lo" (merge of "l" + "o")
        vocab.push("lo".to_string());
        token_types.push(TokenType::Normal);

        // Token 260: "hel" (merge of "he" + "l")
        vocab.push("hel".to_string());
        token_types.push(TokenType::Normal);

        // Token 261: "hell" (merge of "hel" + "l")
        vocab.push("hell".to_string());
        token_types.push(TokenType::Normal);

        // Token 262: "hello" (merge of "hell" + "o")
        vocab.push("hello".to_string());
        token_types.push(TokenType::Normal);

        // Merge list (order = priority)
        let merges = vec![
            "h e".to_string(),    // rank 0: h+e → he
            "l l".to_string(),    // rank 1: l+l → ll
            "l o".to_string(),    // rank 2: l+o → lo
            "he l".to_string(),   // rank 3: he+l → hel
            "hel l".to_string(),  // rank 4: hel+l → hell
            "hell o".to_string(), // rank 5: hell+o → hello
        ];

        // BOS=0, EOS=0 (simplified)
        Tokenizer::from_parts_gpt2(vocab, token_types, 0, 0, &merges).unwrap()
    }

    #[test]
    fn gpt2_encode_hello() {
        let tok = make_gpt2_tokenizer();
        let tokens = tok.encode("hello", false);
        // "hello" → pre-tokenize → ["hello"]
        // bytes: h(104) e(101) l(108) l(108) o(111) → GPT-2 chars: same (all printable ASCII)
        // BPE merges: h+e→he, l+l→ll, he+l→hel, hel+l→hell... wait.
        // Initial: ["h", "e", "l", "l", "o"]
        // Rank 0 (h+e): ["he", "l", "l", "o"]
        // Rank 1 (l+l): ["he", "ll", "o"]
        // No l+o pair (it's "ll" now). Rank 3 (he+l): need "he"+"l", but we have "he"+"ll", not a match.
        // Actually rank 3 is "he"+"l". The symbols are ["he", "ll", "o"]. The pair (he, ll) != (he, l).
        // So no more merges! Result: ["he", "ll", "o"]
        // That's token IDs for "he"(257), "ll"(258), "o"(1 + 'o' offset)
        // 'o' is byte 111, and since 111 is in 33..=126, gpt2_byte_to_char(111) = 'o'
        // The single-byte tokens start at index 1. So 'o' is at index 1 + 111 = 112? No.
        // Token index = 1 + byte_value. Token for byte 0 is index 1, byte 1 is index 2, etc.
        // Wait, I iterate 0..=255 starting at token 1. So byte 0 → token 1, byte 111 → token 112.
        // Actually no. Let me re-check. We push byte 0's char at index 1, byte 1 at index 2, ..., byte 255 at index 256.
        // So byte 111 ('o') → token 112.
        let o_token = 1 + 111; // = 112
        assert_eq!(tokens, vec![257, 258, o_token]);
    }

    #[test]
    fn gpt2_encode_with_space() {
        let tok = make_gpt2_tokenizer();
        let tokens = tok.encode("hi there", false);
        // Pre-tokenize: ["hi", " there"]
        // Both words get byte-encoded, and since we have limited merges, most stay as bytes
        assert!(!tokens.is_empty());
        // Decode should roundtrip
        let decoded = tok.decode(&tokens);
        assert_eq!(decoded, "hi there");
    }

    #[test]
    fn gpt2_roundtrip_ascii() {
        let tok = make_gpt2_tokenizer();
        for text in &["hello", "test", "a b c", "123"] {
            let tokens = tok.encode(text, false);
            let decoded = tok.decode(&tokens);
            assert_eq!(&decoded, text, "roundtrip failed for {:?}", text);
        }
    }

    #[test]
    fn gpt2_merge_priority() {
        let tok = make_gpt2_tokenizer();
        // "hell" should merge: h+e→he, l+l→ll. Then he+ll doesn't match any merge.
        // So result should be ["he", "ll"]
        let tokens = tok.encode("hell", false);
        assert_eq!(tokens, vec![257, 258]); // he=257, ll=258
    }

    #[test]
    fn gpt2_debug_format() {
        let tok = make_gpt2_tokenizer();
        let debug = format!("{:?}", tok);
        assert!(debug.contains("Gpt2"));
    }

    // =======================================================================
    // LLaMA3 pre-tokenization tests
    // =======================================================================

    #[test]
    fn llama3_pretokenize_simple() {
        // LLaMA3 `[^\r\n\p{L}\p{N}]?\p{L}+` attaches a single leading space to words (`" world"` -> `"Ġworld"`).
        let words = llama3_pre_tokenize("hello world");
        assert_eq!(words, vec!["hello", " world"]);
    }

    #[test]
    fn llama3_pretokenize_contractions_case_insensitive() {
        let words = llama3_pre_tokenize("I'M DON'T");
        assert_eq!(words, vec!["I", "'M", " DON", "'T"]);
    }

    #[test]
    fn llama3_pretokenize_numbers_grouped() {
        // Unlike words, `\p{N}{1,3}` does NOT consume a leading space, and groups digits by 1..=3.
        let words = llama3_pre_tokenize("test 123456 abc");
        assert_eq!(words, vec!["test", " ", "123", "456", " abc"]);
    }

    #[test]
    fn llama3_pretokenize_punctuation() {
        let words = llama3_pre_tokenize("hello, world! 2 + 2 = 4");
        assert_eq!(
            words,
            vec!["hello", ",", " world", "!", " ", "2", " +", " ", "2", " =", " ", "4"]
        );
    }

    #[test]
    fn llama3_pretokenize_newlines() {
        let words = llama3_pre_tokenize("hello\nworld");
        assert_eq!(words, vec!["hello", "\n", "world"]);
    }

    #[test]
    fn llama3_pretokenize_indentation_lookahead() {
        // `\s+(?!\S)` splits 4 leading spaces before `def` into `"   "` + `" def"`.
        let words = llama3_pre_tokenize("    def foo():");
        assert_eq!(words, vec!["   ", " def", " foo", "():"]);
    }

    #[test]
    fn gpt2_special_tokens_encode_verbatim_and_prevent_double_bos_and_detect_eot() {
        let mut vocab = vec!["<|begin_of_text|>".to_string()];
        let mut types = vec![TokenType::Control];
        for b in 0..=255u8 {
            vocab.push(gpt2_byte_to_char(b).to_string());
            types.push(TokenType::Normal);
        }
        let end_of_text_id = vocab.len() as u32;
        vocab.push("<|end_of_text|>".to_string());
        types.push(TokenType::Control);
        let eot_id = vocab.len() as u32;
        vocab.push("<|eot_id|>".to_string());
        types.push(TokenType::Control);

        let tok = Tokenizer::from_parts_gpt2(vocab, types, 0, end_of_text_id, &[]).unwrap();
        assert!(tok.is_eos_token(end_of_text_id));
        assert!(tok.is_eos_token(eot_id));
        assert!(!tok.is_eos_token(0));

        let formatted = tok.format_chat_user_turn(ChatTemplate::BitNetRoleEot, "Hi");
        assert_eq!(formatted, "User: Hi<|eot_id|>Assistant: ");

        let ids = tok.encode(&formatted, true);
        assert_eq!(ids[0], 0);
        assert!(
            ids.contains(&eot_id),
            "expected single <|eot_id|> token {eot_id} in {ids:?}"
        );

        // Input already starting with <|begin_of_text|> must not double-insert BOS.
        let with_explicit_bos = format!("<|begin_of_text|>{formatted}");
        let ids2 = tok.encode(&with_explicit_bos, true);
        assert_eq!(ids, ids2);

        // Also verify GGUF `BITNETAssistant:` converter placeholder maps to BitNetRoleEot when `<|eot_id|>` is in vocab.
        let mut tok_with_tpl = tok;
        tok_with_tpl.chat_template_raw = Some(
            "{% for message in messages %}{{ 'Human: ' + message['content'] + '\\n\\nBITNETAssistant: ' + eos_token }}{% endfor %}".to_string(),
        );
        assert_eq!(
            tok_with_tpl.detect_chat_template(Some("bitnet2b")),
            ChatTemplate::BitNetRoleEot
        );
    }

    #[test]
    fn falcon3_pretokenize_contiguous_punctuation_and_individual_digits() {
        let pieces = falcon3_pre_tokenize("What is 24 + 2? Don't wait...");
        assert_eq!(
            pieces,
            vec![
                "What", " is", " ", "2", "4", " ", "+", " ", "2", "?", " Don", "'", "t", " wait",
                "..."
            ]
        );
    }

    #[test]
    fn falcon3_bos_equals_eos_disables_default_add_bos_and_formats_role_prompt() {
        let mut vocab: Vec<String> = (0..=255u8)
            .map(|b| gpt2_byte_to_char(b).to_string())
            .collect();
        let mut types = vec![TokenType::Normal; vocab.len()];

        let endoftext_id = vocab.len() as u32;
        vocab.push("<|endoftext|>".to_string());
        types.push(TokenType::Control);
        let user_id = vocab.len() as u32;
        vocab.push("<|user|>".to_string());
        types.push(TokenType::Control);
        let assistant_id = vocab.len() as u32;
        vocab.push("<|assistant|>".to_string());
        types.push(TokenType::Control);

        // Falcon3 sets both `bos_token_id` and `eos_token_id` to `<|endoftext|>` (11 in real model).
        let tok =
            Tokenizer::from_parts_gpt2(vocab, types, endoftext_id, endoftext_id, &[]).unwrap();
        assert!(!tok.should_add_bos());
        assert!(tok.is_eos_token(endoftext_id));

        let prompt = tok.format_chat_user_turn(ChatTemplate::Falcon3Role, "Hello!");
        assert_eq!(prompt, "<|user|>\nHello!\n<|assistant|>\n");
        let ids = tok.encode(&prompt, tok.should_add_bos());
        assert_eq!(ids.first().copied(), Some(user_id));
        assert!(ids.contains(&assistant_id));
        assert!(!ids.contains(&endoftext_id));
    }

    #[test]
    fn falcon3_user_defined_literal_newline_decodes_and_streams_without_question_marks() {
        let mut vocab: Vec<String> = (0..=255u8)
            .map(|b| gpt2_byte_to_char(b).to_string())
            .collect();
        let mut types = vec![TokenType::Normal; vocab.len()];

        let endoftext_id = vocab.len() as u32;
        vocab.push("<|endoftext|>".to_string());
        types.push(TokenType::Control);

        // Falcon-3 stores literal `"\n"` as a `TokenType::UserDefined` added token (ID 12 in real GGUF).
        let literal_nl_id = vocab.len() as u32;
        vocab.push("\n".to_string());
        types.push(TokenType::UserDefined);

        let tok =
            Tokenizer::from_parts_gpt2(vocab, types, endoftext_id, endoftext_id, &[]).unwrap();
        let ids = tok.encode("Paris.\n\nThus", false);
        assert!(ids.contains(&literal_nl_id));
        assert_eq!(tok.decode(&ids), "Paris.\n\nThus");
        assert_eq!(tok.decode_token_bytes(literal_nl_id, false), b"\n");
    }

    #[test]
    fn qwen3_pretokenize_splits_individual_digits_formats_think_and_tool_responses() {
        assert_eq!(
            qwen2_pre_tokenize("Year 2026: 42"),
            vec!["Year", " ", "2", "0", "2", "6", ":", " ", "4", "2"]
        );

        // Build Qwen3-like vocabulary where ID 0 = '!', ID 1 = '"', and `bos_token_id` defaults to `eos_token_id`.
        let mut vocab = vec!["!".to_string(), "\"".to_string()];
        let mut types = vec![TokenType::Normal, TokenType::Normal];
        for b in 0..=255u8 {
            let s = gpt2_byte_to_char(b).to_string();
            if !vocab.contains(&s) {
                vocab.push(s);
                types.push(TokenType::Normal);
            }
        }
        let im_start_id = vocab.len() as u32;
        vocab.push("<|im_start|>".to_string());
        types.push(TokenType::Control);
        let im_end_id = vocab.len() as u32;
        vocab.push("<|im_end|>".to_string());
        types.push(TokenType::Control);
        let think_id = vocab.len() as u32;
        vocab.push("<think>".to_string());
        types.push(TokenType::UserDefined);
        let think_end_id = vocab.len() as u32;
        vocab.push("</think>".to_string());
        types.push(TokenType::UserDefined);
        let tc_id = vocab.len() as u32;
        vocab.push("<tool_call>".to_string());
        types.push(TokenType::UserDefined);
        let tc_end_id = vocab.len() as u32;
        vocab.push("</tool_call>".to_string());
        types.push(TokenType::UserDefined);

        let mut tok = Tokenizer::from_parts_with_mode(
            vocab,
            vec![0.0; types.len()],
            types,
            im_end_id,
            im_end_id,
            BpeMode::Gpt2,
            PreTokenizerType::Qwen2,
            &[],
        )
        .unwrap();
        tok.chat_template_raw = Some("<|im_start|>assistant\n<think>\n\n</think>\n\n".to_string());

        // Token ID 1 (`"`) MUST NOT be treated as BOS!
        assert_eq!(tok.decode_token_bytes(1, false), b"\"");
        assert_eq!(tok.decode_token_bytes(tc_id, false), b"<tool_call>");
        assert_eq!(tok.decode_token_bytes(tc_end_id, false), b"</tool_call>");

        let formatted = tok.format_chat_messages(
            ChatTemplate::ChatMl,
            &[
                ("user", "Fetch RSS"),
                (
                    "assistant",
                    "<tool_call>\n{\"name\":\"WebFetch\",\"arguments\":{}}\n</tool_call>",
                ),
                ("tool", "{\"ok\":true}"),
            ],
        );
        assert!(formatted.contains(
            "<|im_start|>user\n<tool_response>\n{\"ok\":true}\n</tool_response><|im_end|>\n"
        ));
        assert!(formatted.ends_with("<|im_start|>assistant\n<think>\n\n</think>\n\n"));

        let ids = tok.encode(&formatted, tok.should_add_bos());
        assert_eq!(ids.first().copied(), Some(im_start_id));
        assert!(ids.contains(&think_id));
        assert!(ids.contains(&think_end_id));
        assert!(ids.contains(&tc_id));
        assert!(ids.contains(&tc_end_id));
    }
}
