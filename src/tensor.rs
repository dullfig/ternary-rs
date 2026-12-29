//! Tensor types for 1.58-bit inference.
//!
//! Ternary weights are packed 4 per byte (2 bits each).
//! When `cols >= 128 && cols % 128 == 0` (all real transformer projections),
//! weights are stored in row-aligned 128-weight SIMD-interleaved 32-byte blocks
//! matching the GGUF `I2_S` lane layout so a single 256-bit AVX2 load + shifts
//! unpacks 4×32 contiguous weights with zero byte shuffles.
//! Smaller or non-128-aligned tensors use sequential 2-bit packing.
//!
//! Activations are quantized to 8-bit integers with an f32 scale factor.

use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

/// Monotonic ID generator so GPU backends can cache immutable packed weights in VRAM.
fn next_tensor_id() -> u64 {
    static NEXT_ID: AtomicU64 = AtomicU64::new(1);
    NEXT_ID.fetch_add(1, Ordering::Relaxed)
}

/// SIMD block width for interleaved ternary weight storage (32 packed bytes = 128 weights).
pub const INTERLEAVE_WIDTH: usize = 128;

/// Bytes per 128-weight interleaved block.
pub const INTERLEAVE_BYTES: usize = INTERLEAVE_WIDTH / 4; // 32

// ---------------------------------------------------------------------------
// Ternary value
// ---------------------------------------------------------------------------

/// A single ternary weight: {-1, 0, +1}.
///
/// Encoded as 2 bits: 0b00 = -1, 0b01 = 0, 0b10 = +1.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum Ternary {
    Neg = 0b00,
    Zero = 0b01,
    Pos = 0b10,
}

impl Ternary {
    /// Decode a 2-bit value from the encoding scheme.
    #[inline]
    pub fn from_bits(bits: u8) -> Self {
        match bits & 0b11 {
            0b00 => Ternary::Neg,
            0b01 => Ternary::Zero,
            0b10 => Ternary::Pos,
            _ => Ternary::Zero, // 0b11 is unused, treat as zero
        }
    }

    /// The integer value: -1, 0, or +1.
    #[inline]
    pub fn value(self) -> i8 {
        match self {
            Ternary::Neg => -1,
            Ternary::Zero => 0,
            Ternary::Pos => 1,
        }
    }
}

/// Sanitize a single 2-bit crumb so unused `0b11` maps to `0b01` (`Zero`).
/// Guarantees every crumb is in `{0, 1, 2}` so `(crumb as i32) - 1` equals the weight.
#[inline(always)]
fn sanitize_crumb(c: u8) -> u8 {
    c & !((c & 1) << 1)
}

/// Sanitize all 2-bit crumbs in a byte slice in-place (`0b11 -> 0b01`).
pub fn sanitize_packed_bytes_in_place(data: &mut [u8]) {
    let mut chunks = data.chunks_exact_mut(8);
    for chunk in &mut chunks {
        let word = u64::from_le_bytes([
            chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
        ]);
        let lo_bits = word & 0x5555_5555_5555_5555;
        let clean = word & !(lo_bits << 1);
        chunk.copy_from_slice(&clean.to_le_bytes());
    }
    for b in chunks.into_remainder() {
        let lo_bits = *b & 0x55;
        *b &= !(lo_bits << 1);
    }
}

#[inline]
fn use_interleaved_layout(cols: usize) -> bool {
    cols >= INTERLEAVE_WIDTH && cols.is_multiple_of(INTERLEAVE_WIDTH)
}

// ---------------------------------------------------------------------------
// Ternary tensor — 2-bit packed weight storage
// ---------------------------------------------------------------------------

/// A dense tensor of ternary weights, packed 4 values per byte.
///
/// Memory layout:
/// - **Sequential** (`cols < 128 || cols % 128 != 0`): values are packed in
///   little-endian bit order `[w0:2][w1:2][w2:2][w3:2]` across flat indices.
/// - **Interleaved-128** (`cols >= 128 && cols % 128 == 0`): each row consists of
///   `cols / 128` blocks of 32 bytes (`I2_S` layout). Within each 32-byte block,
///   byte `lane` (`0..32`) holds:
///   - bits `7:6` → weight at `lane + 0`
///   - bits `5:4` → weight at `lane + 32`
///   - bits `3:2` → weight at `lane + 64`
///   - bits `1:0` → weight at `lane + 96`
///
/// Both layouts use `ceil(rows * cols / 4)` bytes — a 16× reduction vs f32 — and
/// sanitize any `0b11` pattern to `0b01` (`Zero`) at construction time.
#[derive(Clone)]
pub struct TernaryTensor {
    /// Unique ID for VRAM weight-buffer caching (regenerated on `set()`).
    id: u64,
    /// Packed 2-bit ternary values, 4 per byte.
    data: Vec<u8>,
    /// Number of rows (output features).
    rows: usize,
    /// Number of columns (input features).
    cols: usize,
    /// Whether `data` uses 128-weight SIMD-interleaved 32-byte blocks.
    interleaved_128: bool,
    /// Optional per-subblock IEEE 754 `f16` (`u16` bits) weight scales (`PQ2_0`, `Q2_0`, `TQ2_0`, `TQ1_0`).
    /// When `interleaved_128` is `true`, always normalized to `scale_block_size == 64`
    /// (`rows * (cols / 64)` elements, i.e., `[d_lo64, d_hi64]` per 128-weight block).
    block_scales_f16: Option<Vec<u16>>,
    /// Number of weights covered by each entry in `block_scales_f16` (`0` when `block_scales_f16.is_none()`).
    scale_block_size: usize,
}

impl TernaryTensor {
    /// Create a new ternary tensor from unpacked values.
    ///
    /// `values` must have exactly `rows * cols` elements.
    pub fn pack(values: &[Ternary], rows: usize, cols: usize) -> Self {
        assert_eq!(
            values.len(),
            rows * cols,
            "value count must equal rows × cols"
        );

        let n = values.len();
        let packed_len = n.div_ceil(4);
        let interleaved_128 = use_interleaved_layout(cols);
        let mut data = vec![0u8; packed_len];

        if interleaved_128 {
            let blocks_per_row = cols / INTERLEAVE_WIDTH;
            for r in 0..rows {
                let row_vals = &values[r * cols..(r + 1) * cols];
                let row_bytes_base = r * blocks_per_row * INTERLEAVE_BYTES;
                for b in 0..blocks_per_row {
                    let blk_vals = &row_vals[b * INTERLEAVE_WIDTH..(b + 1) * INTERLEAVE_WIDTH];
                    let blk_out = &mut data[row_bytes_base + b * INTERLEAVE_BYTES
                        ..row_bytes_base + (b + 1) * INTERLEAVE_BYTES];
                    for lane in 0..INTERLEAVE_BYTES {
                        let c0 = blk_vals[lane] as u8;
                        let c1 = blk_vals[lane + 32] as u8;
                        let c2 = blk_vals[lane + 64] as u8;
                        let c3 = blk_vals[lane + 96] as u8;
                        blk_out[lane] = (c0 << 6) | (c1 << 4) | (c2 << 2) | c3;
                    }
                }
            }
        } else {
            for (i, &v) in values.iter().enumerate() {
                let byte_idx = i / 4;
                let bit_offset = (i % 4) * 2;
                data[byte_idx] |= (v as u8) << bit_offset;
            }
        }

        Self {
            id: next_tensor_id(),
            data,
            rows,
            cols,
            interleaved_128,
            block_scales_f16: None,
            scale_block_size: 0,
        }
    }

    /// Create a zero-initialized ternary tensor.
    pub fn zeros(rows: usize, cols: usize) -> Self {
        let n = rows * cols;
        let packed_len = n.div_ceil(4);
        // 0b01 = Zero for each slot → 0b01_01_01_01 = 0x55 in both layouts
        let data = vec![0x55u8; packed_len];
        let interleaved_128 = use_interleaved_layout(cols);
        Self {
            id: next_tensor_id(),
            data,
            rows,
            cols,
            interleaved_128,
            block_scales_f16: None,
            scale_block_size: 0,
        }
    }

    /// Unique content identifier (refreshed if mutated via `set()`).
    #[inline]
    pub fn id(&self) -> u64 {
        self.id
    }

    /// Whether this tensor stores weights in 128-weight SIMD-interleaved blocks.
    #[inline]
    pub fn is_interleaved_128(&self) -> bool {
        self.interleaved_128
    }

    /// Number of rows (output dimension).
    #[inline]
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Number of columns (input dimension).
    #[inline]
    pub fn cols(&self) -> usize {
        self.cols
    }

    /// Read a single ternary weight at (row, col).
    #[inline]
    pub fn get(&self, row: usize, col: usize) -> Ternary {
        debug_assert!(row < self.rows && col < self.cols);
        if self.interleaved_128 {
            let blocks_per_row = self.cols / INTERLEAVE_WIDTH;
            let block_in_row = col / INTERLEAVE_WIDTH;
            let in_block = col % INTERLEAVE_WIDTH;
            let group = in_block / INTERLEAVE_BYTES;
            let lane = in_block % INTERLEAVE_BYTES;
            let byte_idx = (row * blocks_per_row + block_in_row) * INTERLEAVE_BYTES + lane;
            let shift = 6 - group * 2;
            Ternary::from_bits(self.data[byte_idx] >> shift)
        } else {
            let idx = row * self.cols + col;
            let byte_idx = idx / 4;
            let bit_offset = (idx % 4) * 2;
            Ternary::from_bits(self.data[byte_idx] >> bit_offset)
        }
    }

    /// Set a single ternary weight at (row, col).
    #[inline]
    pub fn set(&mut self, row: usize, col: usize, value: Ternary) {
        debug_assert!(row < self.rows && col < self.cols);
        self.id = next_tensor_id();
        if self.interleaved_128 {
            let blocks_per_row = self.cols / INTERLEAVE_WIDTH;
            let block_in_row = col / INTERLEAVE_WIDTH;
            let in_block = col % INTERLEAVE_WIDTH;
            let group = in_block / INTERLEAVE_BYTES;
            let lane = in_block % INTERLEAVE_BYTES;
            let byte_idx = (row * blocks_per_row + block_in_row) * INTERLEAVE_BYTES + lane;
            let shift = 6 - group * 2;
            let mask = !(0b11u8 << shift);
            self.data[byte_idx] = (self.data[byte_idx] & mask) | ((value as u8) << shift);
        } else {
            let idx = row * self.cols + col;
            let byte_idx = idx / 4;
            let bit_offset = (idx % 4) * 2;
            let mask = !(0b11u8 << bit_offset);
            self.data[byte_idx] = (self.data[byte_idx] & mask) | ((value as u8) << bit_offset);
        }
    }

    /// Raw packed data (in `Interleaved128` layout if `is_interleaved_128()`, else sequential).
    #[inline]
    pub fn packed_data(&self) -> &[u8] {
        &self.data
    }

    /// Number of packed bytes.
    #[inline]
    pub fn packed_len(&self) -> usize {
        self.data.len()
    }

    /// Unpack an entire row into a Vec of Ternary values.
    pub fn unpack_row(&self, row: usize) -> Vec<Ternary> {
        debug_assert!(row < self.rows);
        (0..self.cols).map(|c| self.get(row, c)).collect()
    }

    /// Iterate over the packed bytes for a single row.
    ///
    /// Returns `(byte_slice, start_offset, values_in_last_byte)`:
    /// - `start_offset`: number of 2-bit slots to skip in the first byte
    ///   (non-zero when `row * cols` is not a multiple of 4).
    /// - `values_in_last_byte`: valid value count in the last byte (1-4).
    pub fn row_bytes(&self, row: usize) -> (&[u8], usize, usize) {
        debug_assert!(row < self.rows);
        let start_val = row * self.cols;
        let end_val = start_val + self.cols;
        let start_byte = start_val / 4;
        let start_offset = start_val % 4;
        let end_byte = end_val.div_ceil(4);
        let end_remainder = end_val % 4;
        let vals_in_last = if end_remainder == 0 { 4 } else { end_remainder };
        (&self.data[start_byte..end_byte], start_offset, vals_in_last)
    }

    /// Create from sequential 2-bit packed bytes (`[w0:2][w1:2][w2:2][w3:2]`).
    ///
    /// `data` must have at least `ceil(rows * cols / 4)` bytes.
    /// Automatically transposes into 128-weight SIMD-interleaved blocks when
    /// `cols >= 128 && cols % 128 == 0`, and sanitizes any `0b11` crumbs to `Zero`.
    pub fn from_packed(mut data: Vec<u8>, rows: usize, cols: usize) -> Self {
        let expected = (rows * cols).div_ceil(4);
        assert!(data.len() >= expected, "packed data too short");
        data.truncate(expected);

        if use_interleaved_layout(cols) {
            let n_blocks = (rows * cols) / INTERLEAVE_WIDTH;
            let mut interleaved = vec![0u8; expected];
            for b in 0..n_blocks {
                let src = &data[b * INTERLEAVE_BYTES..(b + 1) * INTERLEAVE_BYTES];
                let dst = &mut interleaved[b * INTERLEAVE_BYTES..(b + 1) * INTERLEAVE_BYTES];
                for j in 0..8 {
                    let b0 = src[j];
                    let b1 = src[j + 8];
                    let b2 = src[j + 16];
                    let b3 = src[j + 24];
                    for s in 0..4 {
                        let shift = s * 2;
                        let c0 = sanitize_crumb((b0 >> shift) & 3);
                        let c1 = sanitize_crumb((b1 >> shift) & 3);
                        let c2 = sanitize_crumb((b2 >> shift) & 3);
                        let c3 = sanitize_crumb((b3 >> shift) & 3);
                        dst[j * 4 + s] = (c0 << 6) | (c1 << 4) | (c2 << 2) | c3;
                    }
                }
            }
            Self {
                id: next_tensor_id(),
                data: interleaved,
                rows,
                cols,
                interleaved_128: true,
                block_scales_f16: None,
                scale_block_size: 0,
            }
        } else {
            sanitize_packed_bytes_in_place(&mut data);
            Self {
                id: next_tensor_id(),
                data,
                rows,
                cols,
                interleaved_128: false,
                block_scales_f16: None,
                scale_block_size: 0,
            }
        }
    }

    /// Create directly from pre-interleaved 128-element `I2_S` blocks (zero-unpack GGUF fast path).
    ///
    /// Requires `cols >= 128 && cols % 128 == 0` and `data.len() >= rows * cols / 4`.
    pub fn from_interleaved_128(mut data: Vec<u8>, rows: usize, cols: usize) -> Self {
        assert!(
            use_interleaved_layout(cols),
            "from_interleaved_128 requires cols ({cols}) to be a positive multiple of 128"
        );
        let expected = (rows * cols) / 4;
        assert!(data.len() >= expected, "interleaved data too short");
        data.truncate(expected);
        sanitize_packed_bytes_in_place(&mut data);
        Self {
            id: next_tensor_id(),
            data,
            rows,
            cols,
            interleaved_128: true,
            block_scales_f16: None,
            scale_block_size: 0,
        }
    }

    /// Attach flat GGUF per-block IEEE 754 `f16` (`u16` bits) scales (`block_elems` in `{64, 128, 256}`).
    ///
    /// When `self.is_interleaved_128()` is `true`, scales are normalized once into 64-weight
    /// sub-block pairs (`rows * (cols / 64)` halves = `[d_lo64, d_hi64]` per 128-weight block)
    /// so AVX2, AVX-512, NEON, and WGSL shaders share a single branch-free scale layout across
    /// `Q2_0` (`g64`), `PQ2_0` (`g128`), and `TQ1_0`/`TQ2_0` (`g256`).
    pub fn with_flat_block_scales_f16(mut self, block_elems: usize, flat_scales: Vec<u16>) -> Self {
        assert!(
            matches!(block_elems, 64 | 128 | 256),
            "unsupported ternary scale block size: {block_elems}"
        );
        let total_elems = self.rows * self.cols;
        let expected_flat = total_elems.div_ceil(block_elems);
        assert!(
            flat_scales.len() >= expected_flat,
            "flat_scales length ({}) < expected ({expected_flat})",
            flat_scales.len()
        );
        self.id = next_tensor_id();
        if self.interleaved_128 {
            let subblocks_per_row = self.cols / 64;
            let mut norm = Vec::with_capacity(self.rows * subblocks_per_row);
            for r in 0..self.rows {
                let row_elem_base = r * self.cols;
                for sb in 0..subblocks_per_row {
                    let flat_elem = row_elem_base + sb * 64;
                    norm.push(flat_scales[flat_elem / block_elems]);
                }
            }
            self.block_scales_f16 = Some(norm);
            self.scale_block_size = 64;
        } else {
            let mut trimmed = flat_scales;
            trimmed.truncate(expected_flat);
            self.block_scales_f16 = Some(trimmed);
            self.scale_block_size = block_elems;
        }
        self
    }

    /// Whether this tensor carries per-block `f16` weight scales rather than a single matrix scalar.
    #[inline]
    pub fn has_block_scales(&self) -> bool {
        self.block_scales_f16.is_some()
    }

    /// Raw per-block `f16` (`u16` bits) scale buffer, if present.
    #[inline]
    pub fn block_scales_f16(&self) -> Option<&[u16]> {
        self.block_scales_f16.as_deref()
    }

    /// Normalized 64-element sub-block `f16` scales (`rows * (cols / 64)` entries, i.e.,
    /// `[d_lo64, d_hi64]` per 128-weight block) when `is_interleaved_128()` and block-scaled.
    #[inline]
    pub fn subblock64_scales_f16(&self) -> Option<&[u16]> {
        if self.interleaved_128 && self.scale_block_size == 64 {
            self.block_scales_f16.as_deref()
        } else {
            None
        }
    }

    /// Effective `f32` weight scale at `(row, col)` multiplied by `global_scale`.
    #[inline]
    pub fn weight_scale_at(&self, row: usize, col: usize, global_scale: f32) -> f32 {
        match &self.block_scales_f16 {
            Some(sc) if self.interleaved_128 && self.scale_block_size == 64 => {
                let sb_per_row = self.cols / 64;
                f16_to_f32(sc[row * sb_per_row + (col / 64)]) * global_scale
            }
            Some(sc) => {
                let flat_idx = row * self.cols + col;
                f16_to_f32(sc[flat_idx / self.scale_block_size]) * global_scale
            }
            None => global_scale,
        }
    }
}

impl fmt::Debug for TernaryTensor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "TernaryTensor({}×{}, {} bytes packed, interleaved_128={})",
            self.rows,
            self.cols,
            self.data.len(),
            self.interleaved_128,
        )
    }
}

// ---------------------------------------------------------------------------
// Activation tensor — 8-bit quantized with f32 scale
// ---------------------------------------------------------------------------

/// A quantized activation vector or matrix.
///
/// Values are stored as `i8` with a per-tensor scale factor such that
/// `real_value ≈ quantized_value * scale`.
///
/// Quantization uses absmax: `scale = max(|x|) / 127.0`,
/// `quantized = round(x / scale)`.
#[derive(Clone)]
pub struct ActivationTensor {
    /// Quantized 8-bit values.
    data: Vec<i8>,
    /// Scale factor: `real = quantized * scale`.
    scale: f32,
    /// Shape dimensions.
    shape: Vec<usize>,
}

impl ActivationTensor {
    /// Quantize a float slice to 8-bit using absmax scaling.
    ///
    /// `shape` describes the tensor dimensions (e.g., `[batch, features]`).
    /// The total number of elements must equal the product of shape dimensions.
    pub fn quantize(values: &[f32], shape: Vec<usize>) -> Self {
        let expected: usize = shape.iter().product();
        assert_eq!(values.len(), expected, "value count must match shape");

        let (data, scale) = crate::ops::quantize::quantize_absmax(values);
        Self { data, scale, shape }
    }

    /// Create from pre-quantized data.
    pub fn from_raw(data: Vec<i8>, scale: f32, shape: Vec<usize>) -> Self {
        let expected: usize = shape.iter().product();
        assert_eq!(data.len(), expected, "data length must match shape");
        Self { data, scale, shape }
    }

    /// Dequantize back to f32.
    pub fn dequantize(&self) -> Vec<f32> {
        self.data.iter().map(|&q| q as f32 * self.scale).collect()
    }

    /// Raw quantized data.
    #[inline]
    pub fn data(&self) -> &[i8] {
        &self.data
    }

    /// Scale factor.
    #[inline]
    pub fn scale(&self) -> f32 {
        self.scale
    }

    /// Shape dimensions.
    #[inline]
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    /// Total number of elements.
    #[inline]
    pub fn len(&self) -> usize {
        self.data.len()
    }

    /// Whether the tensor is empty.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }
}

impl fmt::Debug for ActivationTensor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "ActivationTensor({:?}, scale={:.6})",
            self.shape, self.scale
        )
    }
}

// ---------------------------------------------------------------------------
// Float tensor — for layers that stay in f32 (embeddings, norms)
// ---------------------------------------------------------------------------

/// A simple f32 tensor for non-quantized operations (embeddings, RMSNorm, logits).
#[derive(Clone)]
pub struct FloatTensor {
    data: Vec<f32>,
    shape: Vec<usize>,
}

impl FloatTensor {
    pub fn new(data: Vec<f32>, shape: Vec<usize>) -> Self {
        let expected: usize = shape.iter().product();
        assert_eq!(data.len(), expected, "data length must match shape");
        Self { data, shape }
    }

    pub fn zeros(shape: Vec<usize>) -> Self {
        let n: usize = shape.iter().product();
        Self {
            data: vec![0.0; n],
            shape,
        }
    }

    #[inline]
    pub fn data(&self) -> &[f32] {
        &self.data
    }

    #[inline]
    pub fn data_mut(&mut self) -> &mut [f32] {
        &mut self.data
    }

    #[inline]
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.data.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    /// Consume this tensor and return its underlying `f32` storage without copying.
    #[inline]
    pub fn into_data(self) -> Vec<f32> {
        self.data
    }

    /// Quantize this float tensor to an 8-bit activation tensor.
    pub fn to_activation(&self) -> ActivationTensor {
        ActivationTensor::quantize(&self.data, self.shape.clone())
    }
}

impl fmt::Debug for FloatTensor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "FloatTensor({:?})", self.shape)
    }
}

// ---------------------------------------------------------------------------
// IEEE 754 f16 helpers & source-precision EmbeddingTable
// ---------------------------------------------------------------------------

/// Convert an IEEE 754 half-precision (`f16`) bit pattern to `f32`.
///
/// Layout: `1 sign | 5 exponent | 10 mantissa`.
#[inline]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) & 1) as u32;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let mant = (bits & 0x3FF) as u32;

    if exp == 0 {
        if mant == 0 {
            f32::from_bits(sign << 31)
        } else {
            // Subnormal: (-1)^sign * 2^-14 * (mant / 1024) = (-1)^sign * mant * 2^-24.
            // 0x3380_0000 is exact 2^-24 in IEEE 754 f32.
            let val = (mant as f32) * f32::from_bits(0x3380_0000);
            if sign == 1 {
                -val
            } else {
                val
            }
        }
    } else if exp == 31 {
        let f32_mant = if mant == 0 { 0 } else { (mant | 0x200) << 13 };
        f32::from_bits((sign << 31) | (0xFF << 23) | f32_mant)
    } else {
        let f32_exp = exp + 127 - 15;
        f32::from_bits((sign << 31) | (f32_exp << 23) | (mant << 13))
    }
}

/// Convert an `f32` value to IEEE 754 half-precision (`f16`) bits using round-to-nearest-even.
///
/// Finite values beyond normal `f16` range clamp to `±65504.0` (`0x7BFF` / `0xFBFF`).
#[inline]
pub fn f32_to_f16(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;

    if exp == 255 {
        return sign | 0x7C00 | if mant != 0 { 0x0200 } else { 0 };
    }
    let new_exp = exp - 127 + 15;
    if new_exp >= 31 {
        return sign | 0x7BFF;
    }
    if new_exp <= 0 {
        if new_exp < -10 {
            return sign;
        }
        let full_mant = mant | 0x0080_0000;
        let shift = (14 - new_exp) as u32;
        return sign | ((full_mant >> shift) as u16);
    }
    let rne = (mant + 0x0FFF + ((mant >> 13) & 1)) >> 13;
    if rne >= 0x0400 {
        if new_exp + 1 >= 31 {
            sign | 0x7BFF
        } else {
            sign | (((new_exp + 1) as u16) << 10)
        }
    } else {
        sign | ((new_exp as u16) << 10) | (rne as u16)
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c")]
unsafe fn convert_f16_to_f32_f16c(src: &[u16], dst: &mut [f32]) {
    use std::arch::x86_64::*;
    let n = src.len();
    let sp = src.as_ptr();
    let dp = dst.as_mut_ptr();
    let mut i = 0usize;
    while i + 8 <= n {
        let h = _mm_loadu_si128(sp.add(i) as *const __m128i);
        let f = _mm256_cvtph_ps(h);
        _mm256_storeu_ps(dp.add(i), f);
        i += 8;
    }
    while i < n {
        *dp.add(i) = f16_to_f32(*sp.add(i));
        i += 1;
    }
}

/// Convert a slice of IEEE 754 `f16` values into `f32` activations.
#[inline]
pub fn convert_f16_slice_to_f32(src: &[u16], dst: &mut [f32]) {
    assert_eq!(src.len(), dst.len(), "f16->f32 slice lengths must match");
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("f16c") {
        // SAFETY: AVX2 and F16C are detected at runtime and src.len() == dst.len().
        unsafe { convert_f16_to_f32_f16c(src, dst) };
        return;
    }

    for (d, &bits) in dst.iter_mut().zip(src.iter()) {
        *d = f16_to_f32(bits);
    }
}

/// Precision-preserving 2D weight matrix for token embeddings and float output heads.
///
/// Keeps GGUF `F16` weights as packed `u16` halves in host memory instead of eagerly
/// expanding 128K-row tables to `f32`, while still producing `f32` activations at
/// layer boundaries on every row lookup.
#[derive(Clone)]
pub struct EmbeddingTable {
    storage: EmbeddingStorage,
    rows: usize,
    cols: usize,
}

#[derive(Clone)]
enum EmbeddingStorage {
    F32(Vec<f32>),
    F16(Vec<u16>),
    Ternary {
        weights: Arc<TernaryTensor>,
        scale: f32,
    },
}

impl EmbeddingTable {
    /// Construct an `f32`-backed `[rows, cols]` table.
    pub fn from_f32(data: Vec<f32>, rows: usize, cols: usize) -> Self {
        let expected = rows
            .checked_mul(cols)
            .expect("embedding table dimensions overflow usize");
        assert_eq!(
            data.len(),
            expected,
            "f32 embedding data length ({}) must match rows*cols ({rows}*{cols}={expected})",
            data.len()
        );
        Self {
            storage: EmbeddingStorage::F32(data),
            rows,
            cols,
        }
    }

    /// Construct an IEEE 754 `f16`-backed `[rows, cols]` table from raw `u16` bit patterns.
    pub fn from_f16(data: Vec<u16>, rows: usize, cols: usize) -> Self {
        let expected = rows
            .checked_mul(cols)
            .expect("embedding table dimensions overflow usize");
        assert_eq!(
            data.len(),
            expected,
            "f16 embedding data length ({}) must match rows*cols ({rows}*{cols}={expected})",
            data.len()
        );
        Self {
            storage: EmbeddingStorage::F16(data),
            rows,
            cols,
        }
    }

    /// Convert a 2D `FloatTensor` into an `EmbeddingTable` without copying its `Vec<f32>`.
    pub fn from_float_tensor(tensor: FloatTensor) -> Self {
        assert_eq!(tensor.shape().len(), 2, "embedding must be 2D");
        let rows = tensor.shape()[0];
        let cols = tensor.shape()[1];
        Self::from_f32(tensor.into_data(), rows, cols)
    }

    /// Construct a compressed ternary-backed `[rows, cols]` embedding table (`PQ2_0`, `Q2_0`, `TQ1_0`, `TQ2_0`, or `I2_S`).
    pub fn from_ternary(weights: TernaryTensor, scale: f32) -> Self {
        let rows = weights.rows();
        let cols = weights.cols();
        Self {
            storage: EmbeddingStorage::Ternary {
                weights: Arc::new(weights),
                scale,
            },
            rows,
            cols,
        }
    }

    #[inline]
    pub fn rows(&self) -> usize {
        self.rows
    }

    #[inline]
    pub fn cols(&self) -> usize {
        self.cols
    }

    #[inline]
    pub fn shape(&self) -> [usize; 2] {
        [self.rows, self.cols]
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.rows * self.cols
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Whether this table stores raw IEEE 754 `f16` weights rather than `f32`.
    #[inline]
    pub fn is_f16(&self) -> bool {
        matches!(self.storage, EmbeddingStorage::F16(_))
    }

    /// Whether this table stores 2-bit packed ternary weights (`PQ2_0` / `Q2_0` / `TQ1_0` / `TQ2_0` / `I2_S`).
    #[inline]
    pub fn is_ternary(&self) -> bool {
        matches!(self.storage, EmbeddingStorage::Ternary { .. })
    }

    /// Borrow the underlying packed `TernaryTensor` and global scale if stored in ternary format.
    #[inline]
    pub fn as_ternary(&self) -> Option<(&Arc<TernaryTensor>, f32)> {
        match &self.storage {
            EmbeddingStorage::Ternary { weights, scale } => Some((weights, *scale)),
            _ => None,
        }
    }

    /// Resident host memory footprint of the weight buffer in bytes.
    #[inline]
    pub fn byte_len(&self) -> usize {
        match &self.storage {
            EmbeddingStorage::F32(v) => v.len() * std::mem::size_of::<f32>(),
            EmbeddingStorage::F16(v) => v.len() * std::mem::size_of::<u16>(),
            EmbeddingStorage::Ternary { weights, .. } => {
                weights.packed_len() + weights.block_scales_f16().map_or(0, std::mem::size_of_val)
            }
        }
    }

    /// Borrow the underlying `f32` slice if stored in `f32` precision.
    #[inline]
    pub fn as_f32_slice(&self) -> Option<&[f32]> {
        match &self.storage {
            EmbeddingStorage::F32(v) => Some(v.as_slice()),
            _ => None,
        }
    }

    /// Borrow the underlying `f16` (`u16` bits) slice if stored in `f16` precision.
    #[inline]
    pub fn as_f16_slice(&self) -> Option<&[u16]> {
        match &self.storage {
            EmbeddingStorage::F16(v) => Some(v.as_slice()),
            _ => None,
        }
    }

    /// Look up a single row and write its `f32` activation vector into `dst` (zero heap allocation).
    #[inline]
    pub fn write_row_f32(&self, row: usize, dst: &mut [f32]) {
        assert!(
            row < self.rows,
            "row {row} out of range (rows={})",
            self.rows
        );
        assert_eq!(
            dst.len(),
            self.cols,
            "destination slice len ({}) must match cols ({})",
            dst.len(),
            self.cols
        );
        let start = row * self.cols;
        let end = start + self.cols;
        match &self.storage {
            EmbeddingStorage::F32(data) => dst.copy_from_slice(&data[start..end]),
            EmbeddingStorage::F16(data) => convert_f16_slice_to_f32(&data[start..end], dst),
            EmbeddingStorage::Ternary { weights, scale } => {
                if weights.is_interleaved_128() {
                    let n_blocks = self.cols / INTERLEAVE_WIDTH;
                    let row_byte_base = row * n_blocks * INTERLEAVE_BYTES;
                    let packed = weights.packed_data();
                    let sub_scales = weights.subblock64_scales_f16();
                    for b in 0..n_blocks {
                        let (s_lo, s_hi) = match sub_scales {
                            Some(sc) => {
                                let idx = (row * n_blocks + b) * 2;
                                (f16_to_f32(sc[idx]) * scale, f16_to_f32(sc[idx + 1]) * scale)
                            }
                            None => (*scale, *scale),
                        };
                        let blk_bytes = &packed[row_byte_base + b * INTERLEAVE_BYTES
                            ..row_byte_base + (b + 1) * INTERLEAVE_BYTES];
                        let out_blk = &mut dst[b * INTERLEAVE_WIDTH..(b + 1) * INTERLEAVE_WIDTH];
                        for lane in 0..INTERLEAVE_BYTES {
                            let byte = blk_bytes[lane];
                            out_blk[lane] = (((byte >> 6) & 3) as i32 - 1) as f32 * s_lo;
                            out_blk[lane + 32] = (((byte >> 4) & 3) as i32 - 1) as f32 * s_lo;
                            out_blk[lane + 64] = (((byte >> 2) & 3) as i32 - 1) as f32 * s_hi;
                            out_blk[lane + 96] = ((byte & 3) as i32 - 1) as f32 * s_hi;
                        }
                    }
                } else {
                    for (c, out) in dst.iter_mut().enumerate() {
                        *out = (weights.get(row, c).value() as f32)
                            * weights.weight_scale_at(row, c, *scale);
                    }
                }
            }
        }
    }

    /// Look up a single row as an owned `Vec<f32>`.
    pub fn row_to_f32(&self, row: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; self.cols];
        self.write_row_f32(row, &mut out);
        out
    }
}

impl From<FloatTensor> for EmbeddingTable {
    fn from(tensor: FloatTensor) -> Self {
        Self::from_float_tensor(tensor)
    }
}

impl fmt::Debug for EmbeddingTable {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let dtype = if self.is_ternary() {
            "ternary"
        } else if self.is_f16() {
            "f16"
        } else {
            "f32"
        };
        write!(f, "EmbeddingTable([{}, {}], {dtype})", self.rows, self.cols)
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ternary_value_roundtrip() {
        assert_eq!(Ternary::Neg.value(), -1);
        assert_eq!(Ternary::Zero.value(), 0);
        assert_eq!(Ternary::Pos.value(), 1);
    }

    #[test]
    fn ternary_bits_roundtrip() {
        for t in [Ternary::Neg, Ternary::Zero, Ternary::Pos] {
            assert_eq!(Ternary::from_bits(t as u8), t);
        }
    }

    #[test]
    fn pack_unpack_identity() {
        let values = vec![
            Ternary::Pos,
            Ternary::Neg,
            Ternary::Zero,
            Ternary::Pos,
            Ternary::Zero,
            Ternary::Neg,
            Ternary::Neg,
            Ternary::Pos,
        ];
        let tensor = TernaryTensor::pack(&values, 2, 4);

        // Verify dimensions.
        assert_eq!(tensor.rows(), 2);
        assert_eq!(tensor.cols(), 4);
        assert_eq!(tensor.packed_len(), 2); // 8 values / 4 per byte
        assert!(!tensor.is_interleaved_128());

        // Verify individual access.
        assert_eq!(tensor.get(0, 0), Ternary::Pos);
        assert_eq!(tensor.get(0, 1), Ternary::Neg);
        assert_eq!(tensor.get(0, 2), Ternary::Zero);
        assert_eq!(tensor.get(0, 3), Ternary::Pos);
        assert_eq!(tensor.get(1, 0), Ternary::Zero);
        assert_eq!(tensor.get(1, 1), Ternary::Neg);
        assert_eq!(tensor.get(1, 2), Ternary::Neg);
        assert_eq!(tensor.get(1, 3), Ternary::Pos);

        // Verify row unpack.
        assert_eq!(tensor.unpack_row(0), &values[0..4]);
        assert_eq!(tensor.unpack_row(1), &values[4..8]);
    }

    #[test]
    fn interleaved_128_pack_get_set_and_from_packed() {
        let rows = 3;
        let cols = 256; // 2 blocks of 128 per row
        let values: Vec<Ternary> = (0..rows * cols)
            .map(|i| match (i * 7 + 3) % 3 {
                0 => Ternary::Neg,
                1 => Ternary::Zero,
                _ => Ternary::Pos,
            })
            .collect();

        let t_pack = TernaryTensor::pack(&values, rows, cols);
        assert!(t_pack.is_interleaved_128());
        assert_eq!(t_pack.packed_len(), rows * cols / 4);

        // Also build sequential bytes manually and load via from_packed
        let mut seq_bytes = vec![0u8; rows * cols / 4];
        for (i, &v) in values.iter().enumerate() {
            seq_bytes[i / 4] |= (v as u8) << ((i % 4) * 2);
        }
        let mut t_from_seq = TernaryTensor::from_packed(seq_bytes, rows, cols);
        assert!(t_from_seq.is_interleaved_128());
        assert_eq!(t_pack.packed_data(), t_from_seq.packed_data());

        for r in 0..rows {
            assert_eq!(t_pack.unpack_row(r), &values[r * cols..(r + 1) * cols]);
        }

        // Test set() on interleaved tensor
        t_from_seq.set(1, 173, Ternary::Pos);
        assert_eq!(t_from_seq.get(1, 173), Ternary::Pos);
        t_from_seq.set(1, 173, Ternary::Neg);
        assert_eq!(t_from_seq.get(1, 173), Ternary::Neg);
    }

    #[test]
    fn sanitize_packed_bytes_clears_invalid_0b11() {
        // 0xFF = four 0b11 crumbs → should become 0x55 = four 0b01 (Zero) crumbs
        // 0b11_10_01_00 = 0xE4 → should become 0b01_10_01_00 = 0x64
        let mut buf = vec![0xFFu8, 0xE4, 0x00, 0x55, 0xAA, 0xFF, 0xE4, 0xFF, 0xFF];
        sanitize_packed_bytes_in_place(&mut buf);
        assert_eq!(
            buf,
            vec![0x55u8, 0x64, 0x00, 0x55, 0xAA, 0x55, 0x64, 0x55, 0x55]
        );
    }

    #[test]
    fn pack_non_aligned_cols() {
        // 3 cols — not a multiple of 4, exercises padding logic.
        let values = vec![
            Ternary::Pos,
            Ternary::Neg,
            Ternary::Zero,
            Ternary::Neg,
            Ternary::Pos,
            Ternary::Pos,
        ];
        let tensor = TernaryTensor::pack(&values, 2, 3);
        assert_eq!(tensor.rows(), 2);
        assert_eq!(tensor.cols(), 3);

        assert_eq!(tensor.get(0, 0), Ternary::Pos);
        assert_eq!(tensor.get(0, 2), Ternary::Zero);
        assert_eq!(tensor.get(1, 0), Ternary::Neg);
        assert_eq!(tensor.get(1, 2), Ternary::Pos);
    }

    #[test]
    fn zeros_are_zero() {
        for cols in [8, 128] {
            let tensor = TernaryTensor::zeros(4, cols);
            for r in 0..4 {
                for c in 0..cols {
                    assert_eq!(tensor.get(r, c), Ternary::Zero);
                }
            }
        }
    }

    #[test]
    fn set_value() {
        let mut tensor = TernaryTensor::zeros(2, 4);
        tensor.set(0, 1, Ternary::Pos);
        tensor.set(1, 3, Ternary::Neg);

        assert_eq!(tensor.get(0, 0), Ternary::Zero);
        assert_eq!(tensor.get(0, 1), Ternary::Pos);
        assert_eq!(tensor.get(1, 3), Ternary::Neg);
    }

    #[test]
    fn row_bytes_aligned() {
        let values = vec![Ternary::Pos; 8];
        let tensor = TernaryTensor::pack(&values, 2, 4);
        let (bytes, start_offset, vals_in_last) = tensor.row_bytes(0);
        assert_eq!(bytes.len(), 1); // 4 values = 1 byte
        assert_eq!(start_offset, 0);
        assert_eq!(vals_in_last, 4);
    }

    #[test]
    fn row_bytes_unaligned() {
        let values = vec![Ternary::Pos; 10];
        let tensor = TernaryTensor::pack(&values, 2, 5);
        let (bytes, start_offset, vals_in_last) = tensor.row_bytes(0);
        assert_eq!(bytes.len(), 2); // ceil(5/4) = 2 bytes
        assert_eq!(start_offset, 0); // first row always starts at 0
        assert_eq!(vals_in_last, 1); // 5 % 4 = 1

        // Row 1 starts at value 5 → byte 1, offset 1.
        let (bytes1, start_offset1, vals_in_last1) = tensor.row_bytes(1);
        assert_eq!(start_offset1, 1); // 5 % 4 = 1
        assert!(bytes1.len() >= 2); // spans 2 bytes
        assert_eq!(vals_in_last1, 2); // (5+5)%4 = 2
    }

    #[test]
    fn from_packed_roundtrip() {
        let values = vec![Ternary::Pos, Ternary::Neg, Ternary::Zero, Ternary::Pos];
        let original = TernaryTensor::pack(&values, 1, 4);
        let restored = TernaryTensor::from_packed(original.packed_data().to_vec(), 1, 4);
        for c in 0..4 {
            assert_eq!(original.get(0, c), restored.get(0, c));
        }
    }

    #[test]
    fn activation_quantize_dequantize() {
        let values = vec![1.0, -0.5, 0.0, 0.75, -1.0];
        let quant = ActivationTensor::quantize(&values, vec![5]);

        assert_eq!(quant.len(), 5);
        assert_eq!(quant.shape(), &[5]);

        // Dequantize and check within tolerance.
        let restored = quant.dequantize();
        for (orig, rest) in values.iter().zip(restored.iter()) {
            assert!((orig - rest).abs() < 0.02, "expected ~{orig}, got {rest}");
        }
    }

    #[test]
    fn activation_zero_input() {
        let values = vec![0.0; 4];
        let quant = ActivationTensor::quantize(&values, vec![4]);
        let restored = quant.dequantize();
        for v in &restored {
            assert_eq!(*v, 0.0);
        }
    }

    #[test]
    fn activation_scale_correctness() {
        let values = vec![127.0, -127.0];
        let quant = ActivationTensor::quantize(&values, vec![2]);
        // absmax = 127.0, scale = 127.0/127.0 = 1.0
        assert!((quant.scale() - 1.0).abs() < f32::EPSILON);
        assert_eq!(quant.data(), &[127i8, -127i8]);
    }

    #[test]
    fn float_tensor_to_activation() {
        let ft = FloatTensor::new(vec![0.5, -0.3, 0.0, 1.0], vec![2, 2]);
        let act = ft.to_activation();
        assert_eq!(act.shape(), &[2, 2]);
        assert_eq!(act.len(), 4);
    }

    // 16× compression ratio test.
    #[test]
    fn compression_ratio() {
        let n = 1024;
        let f32_bytes = n * 4;
        let ternary_bytes = (n + 3) / 4;
        let ratio = f32_bytes as f64 / ternary_bytes as f64;
        assert!(
            (ratio - 16.0).abs() < 0.1,
            "expected ~16× compression, got {ratio}×"
        );
    }

    #[test]
    fn f16_slice_conversion_matches_scalar_all_65536_patterns() {
        // 65,536 exhaustive u16 values + 5 extra tail items to cover both 8-wide F16C and scalar tail.
        let mut all_bits: Vec<u16> = (0u32..=65_535).map(|b| b as u16).collect();
        all_bits.extend_from_slice(&[0x0001, 0x3C00, 0xBC00, 0x7BFF, 0x8000]);

        let mut actual = vec![0.0f32; all_bits.len()];
        convert_f16_slice_to_f32(&all_bits, &mut actual);

        for (&bits, &got) in all_bits.iter().zip(actual.iter()) {
            let expected = f16_to_f32(bits);
            if expected.is_nan() {
                assert!(got.is_nan(), "expected NaN for 0x{bits:04X}, got {got}");
            } else {
                assert_eq!(
                    got.to_bits(),
                    expected.to_bits(),
                    "f16->f32 bit mismatch for 0x{bits:04X}: got {got} (0x{:08X}), expected {expected} (0x{:08X})",
                    got.to_bits(),
                    expected.to_bits()
                );
            }
        }
    }

    #[test]
    fn embedding_table_f16_preserves_half_footprint_and_lookup_f32() {
        let rows = 4;
        let cols = 19; // intentionally non-multiple of 8 to test SIMD + scalar remainder
        let f32_vals: Vec<f32> = (0..rows * cols)
            .map(|i| (i as f32 - 35.0) * 0.125) // exact binary fractions in f16
            .collect();
        let f16_vals: Vec<u16> = f32_vals.iter().map(|&v| f32_to_f16(v)).collect();

        let table = EmbeddingTable::from_f16(f16_vals.clone(), rows, cols);
        assert!(table.is_f16());
        assert_eq!(table.shape(), [rows, cols]);
        assert_eq!(table.byte_len(), rows * cols * 2);
        assert!(table.as_f32_slice().is_none());
        assert_eq!(table.as_f16_slice(), Some(f16_vals.as_slice()));

        for r in 0..rows {
            let looked_up = table.row_to_f32(r);
            assert_eq!(looked_up, &f32_vals[r * cols..(r + 1) * cols]);
        }
    }
}
