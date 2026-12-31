//! Full GPU-resident transformer forward-pass engine (`wgpu` / WGSL 1.0).
//!
//! Keeps all packed ternary weights, RMSNorm scales, KV cache tensors, and output
//! vocabulary projection weights (ternary or packed IEEE `f16`) permanently resident
//! in discrete GPU VRAM. Executes all decoder layers, RoPE, causal GQA attention,
//! gated FFN, and vocabulary projection in a **single `wgpu::ComputePass` and single
//! `queue.submit()` per step**, eliminating per-layer PCIe transfers and CPU↔GPU syncs.

use std::sync::{Arc, Mutex};

use rayon::prelude::*;
use vram_heap::{DeviceBudget, MemoryTier, VramAllocation, VramHeap, COPY_BUFFER_ALIGNMENT};

use crate::compute::wgpu_backend::{poll_device_wait, write_alloc_padded4, WgpuContext};
use crate::layers::bitlinear::BitLinear;
use crate::layers::kv_cache::ModelKvCache;
use crate::layers::model::OutputProjection;
use crate::layers::rmsnorm::RmsNorm;
use crate::layers::rope::RoPELayout;
use crate::layers::swiglu::GateActivation;
use crate::layers::transformer::TransformerBlock;
use crate::tensor::{f32_to_f16, EmbeddingTable, INTERLEAVE_WIDTH};

/// Maximum tokens processed per single GPU dispatch batch during prompt prefill.
const MAX_GPU_BATCH: usize = 64;

/// Initial GPU KV cache capacity (grows dynamically on demand).
const INITIAL_GPU_MAX_SEQ: usize = 2048;

/// Cap individual `f16` vocabulary projection chunks at 128 MiB so 700+ MiB untied heads
/// (e.g. Falcon3-7B `131,080 × 3,072 × 2 = 768 MiB`) upload cleanly without large host
/// staging spikes or contiguous-VRAM fragmentation on 8 GB cards.
const F16_HEAD_MAX_CHUNK_BYTES: usize = 128 * 1024 * 1024;

// ---------------------------------------------------------------------------
// WGSL Shaders (100% portable WGSL 1.0 — zero extension gates)
// ---------------------------------------------------------------------------

const SHADER_NORM_QUANT: &str = r#"
struct StepParams {
    start_pos: u32,
    batch_size: u32,
    last_token_offset: u32,
    active_out_tokens: u32,
}

struct NormQuantParams {
    dim: u32,
    // 0 = RmsNorm + Quantize [0..batch]
    // 1 = Quantize only [0..batch]
    // 2 = RmsNorm only [0..batch]
    // 3 = RmsNorm only on last token (step.last_token_offset -> slot 0)
    // 4 = RmsNorm + Quantize on last token (step.last_token_offset -> slot 0)
    mode: u32,
    eps: f32,
    // Input token stride. Normally `dim`; Gate|Up uses `2 * intermediate`
    // so down-projection normalization reads only each token's Gate half.
    input_stride: u32,
}

@group(0) @binding(0) var<storage, read> input: array<f32>;
@group(0) @binding(1) var<storage, read> norm_weight: array<f32>;
@group(0) @binding(2) var<storage, read_write> out_normed: array<f32>;
@group(0) @binding(3) var<storage, read_write> out_quant: array<u32>;
@group(0) @binding(4) var<storage, read_write> out_scale: array<f32>;
@group(0) @binding(5) var<uniform> params: NormQuantParams;
@group(0) @binding(6) var<uniform> step: StepParams;

var<workgroup> shared_val: array<f32, 256>;

@compute @workgroup_size(256)
fn rmsnorm_quantize(
    @builtin(local_invocation_index) lid: u32,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let dim = params.dim;
    let is_last_only = params.mode >= 3u;
    let src_tok = select(wid.x, step.last_token_offset, is_last_only);
    let dst_tok = select(wid.x, 0u, is_last_only);
    let src_base = src_tok * params.input_stride;
    let dst_base = dst_tok * dim;

    let do_norm = params.mode != 1u;
    let do_quant = (params.mode == 0u) || (params.mode == 1u) || (params.mode == 4u);
    let write_normed = (params.mode == 2u) || (params.mode == 3u);

    // 1. Optional RMS computation
    var inv_rms: f32 = 1.0;
    var sum_sq: f32 = 0.0;
    if (do_norm) {
        var i = lid;
        while (i < dim) {
            let x = input[src_base + i];
            sum_sq += x * x;
            i += 256u;
        }
    }
    shared_val[lid] = sum_sq;
    workgroupBarrier();

    for (var s = 128u; s > 0u; s >>= 1u) {
        if (lid < s) {
            shared_val[lid] += shared_val[lid + s];
        }
        workgroupBarrier();
    }
    if (do_norm) {
        inv_rms = 1.0 / sqrt(shared_val[0] / f32(dim) + params.eps);
    }

    if (write_normed) {
        var i = lid;
        while (i < dim) {
            out_normed[dst_base + i] = input[src_base + i] * inv_rms * norm_weight[i];
            i += 256u;
        }
    }

    // 2. Optional Absmax + 8-bit Quantize (4 × i8 packed per u32)
    var local_max: f32 = 0.0;
    if (do_quant) {
        var i = lid;
        while (i < dim) {
            var v = input[src_base + i];
            if (do_norm) {
                v = v * inv_rms * norm_weight[i];
            }
            local_max = max(local_max, abs(v));
            i += 256u;
        }
    }
    shared_val[lid] = local_max;
    workgroupBarrier();

    for (var s = 128u; s > 0u; s >>= 1u) {
        if (lid < s) {
            shared_val[lid] = max(shared_val[lid], shared_val[lid + s]);
        }
        workgroupBarrier();
    }

    if (do_quant) {
        let absmax = shared_val[0];
        let scale = select(absmax / 127.0, 1.0, absmax < 1.1920929e-7);
        if (lid == 0u) {
            out_scale[dst_tok] = scale;
        }
        let inv_scale = 1.0 / scale;
        let n_u32 = dim >> 2u;
        let q_base = dst_tok * n_u32;

        var u = lid;
        while (u < n_u32) {
            let idx = u << 2u;
            var v0 = input[src_base + idx];
            var v1 = input[src_base + idx + 1u];
            var v2 = input[src_base + idx + 2u];
            var v3 = input[src_base + idx + 3u];
            if (do_norm) {
                v0 = v0 * inv_rms * norm_weight[idx];
                v1 = v1 * inv_rms * norm_weight[idx + 1u];
                v2 = v2 * inv_rms * norm_weight[idx + 2u];
                v3 = v3 * inv_rms * norm_weight[idx + 3u];
            }
            let q0 = u32(i32(round(clamp(v0 * inv_scale, -127.0, 127.0))) & 0xFF);
            let q1 = u32(i32(round(clamp(v1 * inv_scale, -127.0, 127.0))) & 0xFF);
            let q2 = u32(i32(round(clamp(v2 * inv_scale, -127.0, 127.0))) & 0xFF);
            let q3 = u32(i32(round(clamp(v3 * inv_scale, -127.0, 127.0))) & 0xFF);
            out_quant[q_base + u] = q0 | (q1 << 8u) | (q2 << 16u) | (q3 << 24u);
            u += 256u;
        }
    }
}
"#;

const SHADER_TERNARY_MATVEC_DECODE: &str = r#"
struct StepParams {
    start_pos: u32,
    batch_size: u32,
    last_token_offset: u32,
    active_out_tokens: u32,
}

struct MatmulParams {
    rows: u32,
    cols: u32,
    accumulate_mode: u32,
    residual_scale: f32,
    has_block_scales: u32,
    row_offset: u32,
    out_stride: u32,
    _pad0: u32,
}

@group(0) @binding(0) var<storage, read> weights: array<u32>;
@group(0) @binding(1) var<storage, read> activations: array<u32>;
@group(0) @binding(2) var<storage, read> act_scales: array<f32>;
@group(0) @binding(3) var<storage, read_write> output: array<f32>;
@group(0) @binding(4) var<uniform> params: MatmulParams;
@group(0) @binding(5) var<uniform> step: StepParams;
@group(0) @binding(6) var<storage, read> row_weight_scales: array<f32>;
@group(0) @binding(7) var<storage, read> block_scales: array<u32>;

var<workgroup> shared_dec: array<f32, 256>;

fn dot16_decode_pair(w_u32: u32, a0_u32: u32, a1_u32: u32, a2_u32: u32, a3_u32: u32) -> vec2<i32> {
    let a0 = bitcast<i32>(a0_u32);
    let a1 = bitcast<i32>(a1_u32);
    let a2 = bitcast<i32>(a2_u32);
    let a3 = bitcast<i32>(a3_u32);

    var s_lo: i32 = 0;
    s_lo += (i32((w_u32 >> 6u)  & 3u) - 1) * extractBits(a0, 0u, 8u);
    s_lo += (i32((w_u32 >> 4u)  & 3u) - 1) * extractBits(a1, 0u, 8u);
    s_lo += (i32((w_u32 >> 14u) & 3u) - 1) * extractBits(a0, 8u, 8u);
    s_lo += (i32((w_u32 >> 12u) & 3u) - 1) * extractBits(a1, 8u, 8u);
    s_lo += (i32((w_u32 >> 22u) & 3u) - 1) * extractBits(a0, 16u, 8u);
    s_lo += (i32((w_u32 >> 20u) & 3u) - 1) * extractBits(a1, 16u, 8u);
    s_lo += (i32((w_u32 >> 30u) & 3u) - 1) * extractBits(a0, 24u, 8u);
    s_lo += (i32((w_u32 >> 28u) & 3u) - 1) * extractBits(a1, 24u, 8u);

    var s_hi: i32 = 0;
    s_hi += (i32((w_u32 >> 2u)  & 3u) - 1) * extractBits(a2, 0u, 8u);
    s_hi += (i32((w_u32 >> 0u)  & 3u) - 1) * extractBits(a3, 0u, 8u);
    s_hi += (i32((w_u32 >> 10u) & 3u) - 1) * extractBits(a2, 8u, 8u);
    s_hi += (i32((w_u32 >> 8u)  & 3u) - 1) * extractBits(a3, 8u, 8u);
    s_hi += (i32((w_u32 >> 18u) & 3u) - 1) * extractBits(a2, 16u, 8u);
    s_hi += (i32((w_u32 >> 16u) & 3u) - 1) * extractBits(a3, 16u, 8u);
    s_hi += (i32((w_u32 >> 26u) & 3u) - 1) * extractBits(a2, 24u, 8u);
    s_hi += (i32((w_u32 >> 24u) & 3u) - 1) * extractBits(a3, 24u, 8u);

    return vec2<i32>(s_lo, s_hi);
}

fn dot16_decode(w_u32: u32, a0_u32: u32, a1_u32: u32, a2_u32: u32, a3_u32: u32) -> i32 {
    let p = dot16_decode_pair(w_u32, a0_u32, a1_u32, a2_u32, a3_u32);
    return p.x + p.y;
}

@compute @workgroup_size(256)
fn ternary_matvec_decode(
    @builtin(local_invocation_index) lid: u32,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let warp_id = lid >> 5u;
    let lane_id = lid & 31u;
    let row = wid.x * 8u + warp_id;
    let valid_row = row < params.rows;
    let row_u32s = params.cols >> 4u;
    let _unused_batch = step.batch_size;

    var lane_sum: f32 = 0.0;
    if (valid_row) {
        let w_row_base = row * row_u32s;
        if (params.has_block_scales == 0u) {
            var acc: i32 = 0;
            var u_col = lane_id;
            while (u_col < row_u32s) {
                let w_u32 = weights[w_row_base + u_col];
                let off = ((u_col >> 3u) << 5u) + (u_col & 7u);
                acc += dot16_decode(
                    w_u32,
                    activations[off],
                    activations[off + 8u],
                    activations[off + 16u],
                    activations[off + 24u],
                );
                u_col += 32u;
            }
            lane_sum = f32(acc);
        } else {
            let n_blocks = params.cols >> 7u;
            let sc_row_base = row * n_blocks;
            var facc: f32 = 0.0;
            var u_col = lane_id;
            while (u_col < row_u32s) {
                let w_u32 = weights[w_row_base + u_col];
                let blk = u_col >> 3u;
                let off = (blk << 5u) + (u_col & 7u);
                let sc = unpack2x16float(block_scales[sc_row_base + blk]);
                let p = dot16_decode_pair(
                    w_u32,
                    activations[off],
                    activations[off + 8u],
                    activations[off + 16u],
                    activations[off + 24u],
                );
                facc += f32(p.x) * sc.x + f32(p.y) * sc.y;
                u_col += 32u;
            }
            lane_sum = facc;
        }
    }

    shared_dec[lid] = lane_sum;
    workgroupBarrier();

    if (lane_id < 16u) { shared_dec[lid] += shared_dec[lid + 16u]; }
    workgroupBarrier();
    if (lane_id < 8u)  { shared_dec[lid] += shared_dec[lid + 8u]; }
    workgroupBarrier();
    if (lane_id < 4u)  { shared_dec[lid] += shared_dec[lid + 4u]; }
    workgroupBarrier();
    if (lane_id < 2u)  { shared_dec[lid] += shared_dec[lid + 2u]; }
    workgroupBarrier();
    if (lane_id < 1u)  { shared_dec[lid] += shared_dec[lid + 1u]; }
    workgroupBarrier();

    if (lane_id == 0u && valid_row) {
        let val = shared_dec[lid] * (act_scales[0u] * row_weight_scales[row >> 2u]);
        let dst_idx = params.row_offset + row;
        output[dst_idx] = select(val, output[dst_idx] + params.residual_scale * val, params.accumulate_mode == 1u);
    }
}
"#;

const SHADER_TERNARY_MATMUL: &str = r#"
struct StepParams {
    start_pos: u32,
    batch_size: u32,
    last_token_offset: u32,
    active_out_tokens: u32,
}

struct MatmulParams {
    rows: u32,
    cols: u32,
    // 0 = write [0..step.batch_size]
    // 1 = residual += [0..step.batch_size]
    // 2 = write [0..step.active_out_tokens] (output head)
    accumulate_mode: u32,
    residual_scale: f32,
    has_block_scales: u32,
    row_offset: u32,
    out_stride: u32,
    _pad0: u32,
}

@group(0) @binding(0) var<storage, read> weights: array<u32>;
@group(0) @binding(1) var<storage, read> activations: array<u32>;
@group(0) @binding(2) var<storage, read> act_scales: array<f32>;
@group(0) @binding(3) var<storage, read_write> output: array<f32>;
@group(0) @binding(4) var<uniform> params: MatmulParams;
@group(0) @binding(5) var<uniform> step: StepParams;
// One f32 scale per four output rows. Replicated when building a single projection,
// or packed from sibling scales for fused QKV and Gate+Up projections.
@group(0) @binding(6) var<storage, read> row_weight_scales: array<f32>;
@group(0) @binding(7) var<storage, read> block_scales: array<u32>;

// 8 batch tokens × 128 threads = 1024 slots (4 KB shared memory; exact for integers < 2^24 and f32 block scales).
var<workgroup> shared_acc: array<f32, 1024>;

struct UnpackedW16 {
    b0: vec4<i32>,
    b1: vec4<i32>,
    b2: vec4<i32>,
    b3: vec4<i32>,
}

fn unpack_w16(w_u32: u32) -> UnpackedW16 {
    return UnpackedW16(
        vec4<i32>(
            i32((w_u32 >> 6u) & 3u) - 1,
            i32((w_u32 >> 4u) & 3u) - 1,
            i32((w_u32 >> 2u) & 3u) - 1,
            i32((w_u32 >> 0u) & 3u) - 1,
        ),
        vec4<i32>(
            i32((w_u32 >> 14u) & 3u) - 1,
            i32((w_u32 >> 12u) & 3u) - 1,
            i32((w_u32 >> 10u) & 3u) - 1,
            i32((w_u32 >>  8u) & 3u) - 1,
        ),
        vec4<i32>(
            i32((w_u32 >> 22u) & 3u) - 1,
            i32((w_u32 >> 20u) & 3u) - 1,
            i32((w_u32 >> 18u) & 3u) - 1,
            i32((w_u32 >> 16u) & 3u) - 1,
        ),
        vec4<i32>(
            i32((w_u32 >> 30u) & 3u) - 1,
            i32((w_u32 >> 28u) & 3u) - 1,
            i32((w_u32 >> 26u) & 3u) - 1,
            i32((w_u32 >> 24u) & 3u) - 1,
        ),
    );
}

fn dot16_with_unpacked_pair(w: UnpackedW16, act_idx: u32) -> vec2<i32> {
    let a0 = bitcast<i32>(activations[act_idx]);
    let a1 = bitcast<i32>(activations[act_idx + 8u]);
    let a2 = bitcast<i32>(activations[act_idx + 16u]);
    let a3 = bitcast<i32>(activations[act_idx + 24u]);

    var s_lo: i32 = 0;
    s_lo += w.b0.x * extractBits(a0, 0u, 8u) + w.b0.y * extractBits(a1, 0u, 8u);
    s_lo += w.b1.x * extractBits(a0, 8u, 8u) + w.b1.y * extractBits(a1, 8u, 8u);
    s_lo += w.b2.x * extractBits(a0, 16u, 8u) + w.b2.y * extractBits(a1, 16u, 8u);
    s_lo += w.b3.x * extractBits(a0, 24u, 8u) + w.b3.y * extractBits(a1, 24u, 8u);

    var s_hi: i32 = 0;
    s_hi += w.b0.z * extractBits(a2, 0u, 8u) + w.b0.w * extractBits(a3, 0u, 8u);
    s_hi += w.b1.z * extractBits(a2, 8u, 8u) + w.b1.w * extractBits(a3, 8u, 8u);
    s_hi += w.b2.z * extractBits(a2, 16u, 8u) + w.b2.w * extractBits(a3, 16u, 8u);
    s_hi += w.b3.z * extractBits(a2, 24u, 8u) + w.b3.w * extractBits(a3, 24u, 8u);
    return vec2<i32>(s_lo, s_hi);
}

fn dot16_with_unpacked(w: UnpackedW16, act_idx: u32) -> i32 {
    let p = dot16_with_unpacked_pair(w, act_idx);
    return p.x + p.y;
}

fn dot16_scaled(w: UnpackedW16, act_idx: u32, sc: vec2<f32>) -> f32 {
    let p = dot16_with_unpacked_pair(w, act_idx);
    return f32(p.x) * sc.x + f32(p.y) * sc.y;
}

fn dot16_interleaved(w_u32: u32, a0_u32: u32, a1_u32: u32, a2_u32: u32, a3_u32: u32) -> i32 {
    let a0 = bitcast<i32>(a0_u32);
    let a1 = bitcast<i32>(a1_u32);
    let a2 = bitcast<i32>(a2_u32);
    let a3 = bitcast<i32>(a3_u32);

    var s: i32 = 0;
    s += (i32((w_u32 >> 6u)  & 3u) - 1) * extractBits(a0, 0u, 8u);
    s += (i32((w_u32 >> 4u)  & 3u) - 1) * extractBits(a1, 0u, 8u);
    s += (i32((w_u32 >> 2u)  & 3u) - 1) * extractBits(a2, 0u, 8u);
    s += (i32((w_u32 >> 0u)  & 3u) - 1) * extractBits(a3, 0u, 8u);

    s += (i32((w_u32 >> 14u) & 3u) - 1) * extractBits(a0, 8u, 8u);
    s += (i32((w_u32 >> 12u) & 3u) - 1) * extractBits(a1, 8u, 8u);
    s += (i32((w_u32 >> 10u) & 3u) - 1) * extractBits(a2, 8u, 8u);
    s += (i32((w_u32 >> 8u)  & 3u) - 1) * extractBits(a3, 8u, 8u);

    s += (i32((w_u32 >> 22u) & 3u) - 1) * extractBits(a0, 16u, 8u);
    s += (i32((w_u32 >> 20u) & 3u) - 1) * extractBits(a1, 16u, 8u);
    s += (i32((w_u32 >> 18u) & 3u) - 1) * extractBits(a2, 16u, 8u);
    s += (i32((w_u32 >> 16u) & 3u) - 1) * extractBits(a3, 16u, 8u);

    s += (i32((w_u32 >> 30u) & 3u) - 1) * extractBits(a0, 24u, 8u);
    s += (i32((w_u32 >> 28u) & 3u) - 1) * extractBits(a1, 24u, 8u);
    s += (i32((w_u32 >> 26u) & 3u) - 1) * extractBits(a2, 24u, 8u);
    s += (i32((w_u32 >> 24u) & 3u) - 1) * extractBits(a3, 24u, 8u);
    return s;
}

@compute @workgroup_size(128)
fn ternary_matmul(
    @builtin(local_invocation_index) lid: u32,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let warp_id = lid >> 5u;
    let lane_id = lid & 31u;
    let row = wid.x * 4u + warp_id;
    let valid_row = row < params.rows;

    let active_batch = select(step.batch_size, step.active_out_tokens, params.accumulate_mode == 2u);
    let t_base = wid.y * 8u;
    let nt = min(select(0u, active_batch - t_base, active_batch > t_base), 8u);

    let row_u32s = params.cols >> 4u;
    let act_stride = params.cols >> 2u;

    var facc0: f32 = 0.0;
    var facc1: f32 = 0.0;
    var facc2: f32 = 0.0;
    var facc3: f32 = 0.0;
    var facc4: f32 = 0.0;
    var facc5: f32 = 0.0;
    var facc6: f32 = 0.0;
    var facc7: f32 = 0.0;

    if (valid_row && nt > 0u) {
        let w_row_base = row * row_u32s;
        if (params.has_block_scales == 0u) {
            var acc0: i32 = 0;
            var acc1: i32 = 0;
            var acc2: i32 = 0;
            var acc3: i32 = 0;
            var acc4: i32 = 0;
            var acc5: i32 = 0;
            var acc6: i32 = 0;
            var acc7: i32 = 0;

            if (nt == 1u) {
                let b0 = t_base * act_stride;
                var u_col = lane_id;
                while (u_col < row_u32s) {
                    let w_u32 = weights[w_row_base + u_col];
                    let off = b0 + ((u_col >> 3u) << 5u) + (u_col & 7u);
                    acc0 += dot16_interleaved(
                        w_u32,
                        activations[off],
                        activations[off + 8u],
                        activations[off + 16u],
                        activations[off + 24u],
                    );
                    u_col += 32u;
                }
            } else if (nt == 8u) {
                let b0 = t_base * act_stride;
                let b1 = b0 + act_stride;
                let b2 = b1 + act_stride;
                let b3 = b2 + act_stride;
                let b4 = b3 + act_stride;
                let b5 = b4 + act_stride;
                let b6 = b5 + act_stride;
                let b7 = b6 + act_stride;
                var u_col = lane_id;
                while (u_col < row_u32s) {
                    let uw = unpack_w16(weights[w_row_base + u_col]);
                    let sub = ((u_col >> 3u) << 5u) + (u_col & 7u);
                    acc0 += dot16_with_unpacked(uw, b0 + sub);
                    acc1 += dot16_with_unpacked(uw, b1 + sub);
                    acc2 += dot16_with_unpacked(uw, b2 + sub);
                    acc3 += dot16_with_unpacked(uw, b3 + sub);
                    acc4 += dot16_with_unpacked(uw, b4 + sub);
                    acc5 += dot16_with_unpacked(uw, b5 + sub);
                    acc6 += dot16_with_unpacked(uw, b6 + sub);
                    acc7 += dot16_with_unpacked(uw, b7 + sub);
                    u_col += 32u;
                }
            } else {
                let b0 = t_base * act_stride;
                var u_col = lane_id;
                while (u_col < row_u32s) {
                    let uw = unpack_w16(weights[w_row_base + u_col]);
                    let sub = ((u_col >> 3u) << 5u) + (u_col & 7u);
                    acc0 += dot16_with_unpacked(uw, b0 + sub);
                    acc1 += dot16_with_unpacked(uw, b0 + act_stride + sub);
                    if (nt > 2u) { acc2 += dot16_with_unpacked(uw, b0 + 2u * act_stride + sub); }
                    if (nt > 3u) { acc3 += dot16_with_unpacked(uw, b0 + 3u * act_stride + sub); }
                    if (nt > 4u) { acc4 += dot16_with_unpacked(uw, b0 + 4u * act_stride + sub); }
                    if (nt > 5u) { acc5 += dot16_with_unpacked(uw, b0 + 5u * act_stride + sub); }
                    if (nt > 6u) { acc6 += dot16_with_unpacked(uw, b0 + 6u * act_stride + sub); }
                    u_col += 32u;
                }
            }

            facc0 = f32(acc0);
            facc1 = f32(acc1);
            facc2 = f32(acc2);
            facc3 = f32(acc3);
            facc4 = f32(acc4);
            facc5 = f32(acc5);
            facc6 = f32(acc6);
            facc7 = f32(acc7);
        } else {
            let n_blocks = params.cols >> 7u;
            let sc_row_base = row * n_blocks;
            let b0 = t_base * act_stride;
            var u_col = lane_id;
            while (u_col < row_u32s) {
                let uw = unpack_w16(weights[w_row_base + u_col]);
                let blk = u_col >> 3u;
                let sc = unpack2x16float(block_scales[sc_row_base + blk]);
                let sub = (blk << 5u) + (u_col & 7u);
                facc0 += dot16_scaled(uw, b0 + sub, sc);
                if (nt > 1u) { facc1 += dot16_scaled(uw, b0 + act_stride + sub, sc); }
                if (nt > 2u) { facc2 += dot16_scaled(uw, b0 + 2u * act_stride + sub, sc); }
                if (nt > 3u) { facc3 += dot16_scaled(uw, b0 + 3u * act_stride + sub, sc); }
                if (nt > 4u) { facc4 += dot16_scaled(uw, b0 + 4u * act_stride + sub, sc); }
                if (nt > 5u) { facc5 += dot16_scaled(uw, b0 + 5u * act_stride + sub, sc); }
                if (nt > 6u) { facc6 += dot16_scaled(uw, b0 + 6u * act_stride + sub, sc); }
                if (nt > 7u) { facc7 += dot16_scaled(uw, b0 + 7u * act_stride + sub, sc); }
                u_col += 32u;
            }
        }
    }

    shared_acc[lid] = facc0;
    if (nt > 1u) { shared_acc[128u + lid] = facc1; }
    if (nt > 2u) { shared_acc[256u + lid] = facc2; }
    if (nt > 3u) { shared_acc[384u + lid] = facc3; }
    if (nt > 4u) { shared_acc[512u + lid] = facc4; }
    if (nt > 5u) { shared_acc[640u + lid] = facc5; }
    if (nt > 6u) { shared_acc[768u + lid] = facc6; }
    if (nt > 7u) { shared_acc[896u + lid] = facc7; }
    workgroupBarrier();

    for (var s = 16u; s > 0u; s >>= 1u) {
        if (lane_id < s) {
            shared_acc[lid] += shared_acc[lid + s];
            for (var k = 1u; k < nt; k += 1u) {
                let slot = k * 128u + lid;
                shared_acc[slot] += shared_acc[slot + s];
            }
        }
        workgroupBarrier();
    }

    if (lane_id == 0u && valid_row) {
        let is_res = params.accumulate_mode == 1u;
        let ws = row_weight_scales[row >> 2u];
        let rs = params.residual_scale;

        for (var k = 0u; k < nt; k += 1u) {
            let tok = t_base + k;
            let idx = tok * params.out_stride + params.row_offset + row;
            let val = shared_acc[k * 128u + lid] * (act_scales[tok] * ws);
            output[idx] = select(val, output[idx] + rs * val, is_res);
        }
    }
}
"#;

const SHADER_QK_NORM: &str = r#"
struct StepParams {
    start_pos: u32,
    batch_size: u32,
    last_token_offset: u32,
    active_out_tokens: u32,
}

struct QkNormParams {
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    qkv_stride: u32,
    has_q_norm: u32,
    has_k_norm: u32,
    q_eps: f32,
    k_eps: f32,
}

@group(0) @binding(0) var<storage, read_write> qkv_buf: array<f32>;
@group(0) @binding(1) var<storage, read> q_norm_w: array<f32>;
@group(0) @binding(2) var<storage, read> k_norm_w: array<f32>;
@group(0) @binding(3) var<uniform> params: QkNormParams;
@group(0) @binding(4) var<uniform> step: StepParams;

var<workgroup> shared_sq: array<f32, 64>;

@compute @workgroup_size(64)
fn qk_head_rmsnorm(
    @builtin(local_invocation_index) lid: u32,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let head_idx = wid.x;
    let t = wid.y;
    let head_dim = params.head_dim;
    let is_q = head_idx < params.n_heads;
    let kv_head = select(head_idx - params.n_heads, 0u, is_q);
    let valid = (t < step.batch_size)
        && select(
            (kv_head < params.n_kv_heads) && (params.has_k_norm != 0u),
            params.has_q_norm != 0u,
            is_q,
        );

    let q_dim = params.n_heads * head_dim;
    let base = t * params.qkv_stride
        + select(q_dim + kv_head * head_dim, head_idx * head_dim, is_q);

    var sum_sq: f32 = 0.0;
    if (valid) {
        var d = lid;
        while (d < head_dim) {
            let x = qkv_buf[base + d];
            sum_sq += x * x;
            d += 64u;
        }
    }
    shared_sq[lid] = sum_sq;
    workgroupBarrier();

    for (var s = 32u; s > 0u; s >>= 1u) {
        if (lid < s) {
            shared_sq[lid] += shared_sq[lid + s];
        }
        workgroupBarrier();
    }

    if (valid) {
        let eps = select(params.k_eps, params.q_eps, is_q);
        let inv_rms = 1.0 / sqrt(shared_sq[0] / f32(head_dim) + eps);
        var d = lid;
        while (d < head_dim) {
            let w = select(k_norm_w[d], q_norm_w[d], is_q);
            qkv_buf[base + d] = qkv_buf[base + d] * inv_rms * w;
            d += 64u;
        }
    }
}
"#;

const SHADER_ROPE_KV: &str = r#"
struct StepParams {
    start_pos: u32,
    batch_size: u32,
    last_token_offset: u32,
    active_out_tokens: u32,
}

struct RopeParams {
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    rope_layout: u32, // 0 = Interleaved, 1 = Halved
    qkv_stride: u32,
    mscale: f32,
    _pad1: u32,
    _pad2: u32,
}

@group(0) @binding(0) var<storage, read_write> qkv_buf: array<f32>;
@group(0) @binding(1) var<storage, read> inv_freq: array<f32>;
@group(0) @binding(2) var<storage, read_write> k_cache: array<u32>;
@group(0) @binding(3) var<storage, read_write> v_cache: array<u32>;
@group(0) @binding(4) var<uniform> params: RopeParams;
@group(0) @binding(5) var<uniform> step: StepParams;

fn rotate_k_halved(kv_src_base: u32, j: u32, half: u32, pos: f32, mscale: f32) -> f32 {
    if (j < half) {
        let ang = pos * inv_freq[j];
        let cj = cos(ang) * mscale;
        let sj = sin(ang) * mscale;
        return qkv_buf[kv_src_base + j] * cj - qkv_buf[kv_src_base + j + half] * sj;
    }
    let p = j - half;
    let ang = pos * inv_freq[p];
    let cj = cos(ang) * mscale;
    let sj = sin(ang) * mscale;
    return qkv_buf[kv_src_base + p] * sj + qkv_buf[kv_src_base + j] * cj;
}

@compute @workgroup_size(64)
fn rope_kv_append(@builtin(global_invocation_id) gid: vec3<u32>) {
    let half = params.head_dim >> 1u;
    let q_pairs_per_tok = params.n_heads * half;
    let idx = gid.x;
    if (idx >= step.batch_size * q_pairs_per_tok) {
        return;
    }

    let t = idx / q_pairs_per_tok;
    let rem = idx % q_pairs_per_tok;
    let head = rem / half;
    let pair = rem % half;

    let pos = f32(step.start_pos + t);
    let angle = pos * inv_freq[pair];
    let c = cos(angle) * params.mscale;
    let s = sin(angle) * params.mscale;

    let q_dim = params.n_heads * params.head_dim;
    let kv_dim = params.n_kv_heads * params.head_dim;
    let i0 = select(pair * 2u, pair, params.rope_layout == 1u);
    let i1 = select(pair * 2u + 1u, pair + half, params.rope_layout == 1u);

    // Rotate Q in-place (f32)
    let q_base = t * params.qkv_stride + head * params.head_dim;
    let q0 = qkv_buf[q_base + i0];
    let q1 = qkv_buf[q_base + i1];
    qkv_buf[q_base + i0] = q0 * c - q1 * s;
    qkv_buf[q_base + i1] = q0 * s + q1 * c;

    // Rotate K and write packed IEEE f16 pairs (`2 × f16` per u32) into VRAM KV cache
    if (head < params.n_kv_heads) {
        let kv_src_base = t * params.qkv_stride + q_dim + head * params.head_dim;
        let v_src_base = kv_src_base + kv_dim;
        let half_kv_dim = kv_dim >> 1u;
        let kv_dst_u32 = (step.start_pos + t) * half_kv_dim + head * half + pair;
        let j0 = pair * 2u;
        let j1 = j0 + 1u;

        var kr0: f32;
        var kr1: f32;
        if (params.rope_layout == 0u) {
            let k0 = qkv_buf[kv_src_base + j0];
            let k1 = qkv_buf[kv_src_base + j1];
            kr0 = k0 * c - k1 * s;
            kr1 = k0 * s + k1 * c;
        } else {
            kr0 = rotate_k_halved(kv_src_base, j0, half, pos, params.mscale);
            kr1 = rotate_k_halved(kv_src_base, j1, half, pos, params.mscale);
        }

        let k_clamped = clamp(vec2<f32>(kr0, kr1), vec2<f32>(-65504.0), vec2<f32>(65504.0));
        let v_clamped = clamp(
            vec2<f32>(qkv_buf[v_src_base + j0], qkv_buf[v_src_base + j1]),
            vec2<f32>(-65504.0),
            vec2<f32>(65504.0),
        );
        k_cache[kv_dst_u32] = pack2x16float(k_clamped);
        v_cache[kv_dst_u32] = pack2x16float(v_clamped);
    }
}
"#;

const SHADER_GQA_ATTN: &str = r#"
struct StepParams {
    start_pos: u32,
    batch_size: u32,
    last_token_offset: u32,
    active_out_tokens: u32,
}

struct AttnParams {
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    scale: f32,
}

@group(0) @binding(0) var<storage, read> q_buf: array<f32>;
@group(0) @binding(1) var<storage, read> k_cache: array<u32>;
@group(0) @binding(2) var<storage, read> v_cache: array<u32>;
@group(0) @binding(3) var<storage, read_write> attn_out: array<f32>;
@group(0) @binding(4) var<uniform> params: AttnParams;
@group(0) @binding(5) var<uniform> step: StepParams;

var<workgroup> shared_q: array<f32, 256>;
var<workgroup> shared_red: array<f32, 128>;
var<workgroup> tile_weights: array<f32, 32>;
var<workgroup> tile_ctrl: array<f32, 3>;

@compute @workgroup_size(128)
fn gqa_attention(
    @builtin(local_invocation_index) lid: u32,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let qh = wid.x;
    let t = wid.y;
    let head_dim = params.head_dim;
    let half_dim = head_dim >> 1u;
    let q_dim = params.n_heads * head_dim;
    let kv_dim = params.n_kv_heads * head_dim;
    let half_kv_dim = kv_dim >> 1u;
    let qkv_stride = q_dim + 2u * kv_dim;
    let hpg = params.n_heads / params.n_kv_heads;
    let kv_h = qh / hpg;
    let kv_head_u32 = kv_h * half_dim;
    let attend_len = step.start_pos + t + 1u;

    // Cache query head vector in shared SRAM
    var d = lid;
    let q_off = t * qkv_stride + qh * head_dim;
    while (d < head_dim) {
        shared_q[d] = q_buf[q_off + d];
        d += 128u;
    }
    workgroupBarrier();

    // 1-pass coalesced Online Softmax (Flash-Decoding / Flash-Attention tile in shared SRAM):
    // Zero global `scores_buf`, 100% coalesced `u32` (`2 × f16`) reads on both K and V at any context length.
    var acc: vec2<f32> = vec2<f32>(0.0, 0.0);
    var m_running: f32 = -3.402823e38;
    var l_running: f32 = 0.0;

    let team = lid >> 4u;
    let sub = lid & 15u;

    var s_base: u32 = 0u;
    while (s_base < attend_len) {
        let tile_count = min(32u, attend_len - s_base);

        // Phase 1: 4 coalesced 8-key waves (16 contiguous threads per key)
        for (var wave: u32 = 0u; wave < 32u; wave += 8u) {
            let slot = wave + team;
            var part: f32 = 0.0;
            if (slot < tile_count) {
                let k_base = (s_base + slot) * half_kv_dim + kv_head_u32;
                var u = sub;
                while (u < half_dim) {
                    let kp = unpack2x16float(k_cache[k_base + u]);
                    let qi = u << 1u;
                    part += shared_q[qi] * kp.x + shared_q[qi + 1u] * kp.y;
                    u += 16u;
                }
            }
            shared_red[lid] = part;
            workgroupBarrier();

            if (sub < 8u) { shared_red[lid] += shared_red[lid + 8u]; }
            workgroupBarrier();
            if (sub < 4u) { shared_red[lid] += shared_red[lid + 4u]; }
            workgroupBarrier();
            if (sub < 2u) { shared_red[lid] += shared_red[lid + 2u]; }
            workgroupBarrier();
            if (sub == 0u) {
                tile_weights[slot] = select(
                    -3.402823e38,
                    (shared_red[lid] + shared_red[lid + 1u]) * params.scale,
                    slot < tile_count,
                );
            }
            workgroupBarrier();
        }

        // Phase 2: Online softmax tile max + running rescale factor `alpha`
        shared_red[lid] = select(-3.402823e38, tile_weights[lid], lid < tile_count);
        workgroupBarrier();
        if (lid < 16u) { shared_red[lid] = max(shared_red[lid], shared_red[lid + 16u]); }
        workgroupBarrier();
        if (lid < 8u)  { shared_red[lid] = max(shared_red[lid], shared_red[lid + 8u]); }
        workgroupBarrier();
        if (lid < 4u)  { shared_red[lid] = max(shared_red[lid], shared_red[lid + 4u]); }
        workgroupBarrier();
        if (lid < 2u)  { shared_red[lid] = max(shared_red[lid], shared_red[lid + 2u]); }
        workgroupBarrier();
        if (lid == 0u) {
            let tile_max = max(shared_red[0u], shared_red[1u]);
            let m_new = max(m_running, tile_max);
            let alpha = select(exp(m_running - m_new), 0.0, m_running <= -3.4e38);
            tile_ctrl[0u] = alpha;
            tile_ctrl[1u] = m_new;
        }
        workgroupBarrier();

        let alpha = tile_ctrl[0u];
        let m_new = tile_ctrl[1u];

        var w_entry: f32 = 0.0;
        if (lid < tile_count) {
            w_entry = exp(tile_weights[lid] - m_new);
            tile_weights[lid] = w_entry;
        }
        shared_red[lid] = w_entry;
        workgroupBarrier();
        if (lid < 16u) { shared_red[lid] += shared_red[lid + 16u]; }
        workgroupBarrier();
        if (lid < 8u)  { shared_red[lid] += shared_red[lid + 8u]; }
        workgroupBarrier();
        if (lid < 4u)  { shared_red[lid] += shared_red[lid + 4u]; }
        workgroupBarrier();
        if (lid < 2u)  { shared_red[lid] += shared_red[lid + 2u]; }
        workgroupBarrier();
        if (lid == 0u) {
            tile_ctrl[2u] = shared_red[0u] + shared_red[1u];
        }
        workgroupBarrier();

        m_running = m_new;
        l_running = l_running * alpha + tile_ctrl[2u];

        // Phase 3: Coalesced f16 V pair accumulation across `lid < half_dim`
        if (lid < half_dim) {
            acc = acc * alpha;
            for (var p: u32 = 0u; p < tile_count; p += 1u) {
                let vp = unpack2x16float(v_cache[(s_base + p) * half_kv_dim + kv_head_u32 + lid]);
                acc += tile_weights[p] * vp;
            }
        }
        workgroupBarrier();

        s_base += 32u;
    }

    if (lid < half_dim) {
        let inv_l = select(1.0 / l_running, 0.0, l_running <= 0.0);
        let out_off = t * q_dim + qh * head_dim + (lid << 1u);
        attn_out[out_off] = acc.x * inv_l;
        attn_out[out_off + 1u] = acc.y * inv_l;
    }
}
"#;

const SHADER_GATED_ACT: &str = r#"
struct StepParams {
    start_pos: u32,
    batch_size: u32,
    last_token_offset: u32,
    active_out_tokens: u32,
}

struct ActParams {
    intermediate: u32,
    act_type: u32, // 0 = SiLU, 1 = ReLU²
    _pad0: u32,
    _pad1: u32,
}

@group(0) @binding(0) var<storage, read_write> gate_up_buf: array<f32>;
@group(0) @binding(1) var<uniform> params: ActParams;
@group(0) @binding(2) var<uniform> step: StepParams;

@compute @workgroup_size(256)
fn gated_act(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= step.batch_size * params.intermediate) {
        return;
    }
    let t = idx / params.intermediate;
    let i = idx % params.intermediate;
    let base = t * (2u * params.intermediate);
    let g = gate_up_buf[base + i];
    let u = gate_up_buf[base + params.intermediate + i];
    if (params.act_type == 1u) {
        let r = max(g, 0.0);
        gate_up_buf[base + i] = r * r * u;
    } else {
        gate_up_buf[base + i] = (g / (1.0 + exp(-g))) * u;
    }
}
"#;

const SHADER_F16_OUTPUT: &str = r#"
struct StepParams {
    start_pos: u32,
    batch_size: u32,
    last_token_offset: u32,
    active_out_tokens: u32,
}

struct F16ProjParams {
    row_offset: u32,
    chunk_rows: u32,
    total_vocab: u32,
    embed_dim: u32,
}

@group(0) @binding(0) var<storage, read> weights_f16: array<u32>;
@group(0) @binding(1) var<storage, read> normed: array<f32>;
@group(0) @binding(2) var<storage, read_write> logits: array<f32>;
@group(0) @binding(3) var<uniform> params: F16ProjParams;
@group(0) @binding(4) var<uniform> step: StepParams;

var<workgroup> shared_f32: array<f32, 256>;

@compute @workgroup_size(256)
fn f16_output_proj(
    @builtin(local_invocation_index) lid: u32,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let warp_id = lid >> 5u;
    let lane_id = lid & 31u;
    let local_row = wid.x * 8u + warp_id;
    let tok = wid.y;
    let valid = (local_row < params.chunk_rows) && (tok < step.active_out_tokens);
    let half_cols = params.embed_dim >> 1u;

    var acc: f32 = 0.0;
    if (valid) {
        let w_base = local_row * half_cols;
        let x_base = tok * params.embed_dim;
        var u_col = lane_id;
        while (u_col < half_cols) {
            let pair = unpack2x16float(weights_f16[w_base + u_col]);
            let x_idx = x_base + (u_col << 1u);
            acc += pair.x * normed[x_idx] + pair.y * normed[x_idx + 1u];
            u_col += 32u;
        }
    }

    shared_f32[lid] = acc;
    workgroupBarrier();

    if (lane_id < 16u) { shared_f32[lid] += shared_f32[lid + 16u]; }
    workgroupBarrier();
    if (lane_id < 8u)  { shared_f32[lid] += shared_f32[lid + 8u]; }
    workgroupBarrier();
    if (lane_id < 4u)  { shared_f32[lid] += shared_f32[lid + 4u]; }
    workgroupBarrier();
    if (lane_id < 2u)  { shared_f32[lid] += shared_f32[lid + 2u]; }
    workgroupBarrier();
    if (lane_id < 1u)  { shared_f32[lid] += shared_f32[lid + 1u]; }
    workgroupBarrier();

    if (lane_id == 0u && valid) {
        logits[tok * params.total_vocab + params.row_offset + local_row] = shared_f32[lid];
    }
}
"#;

// ---------------------------------------------------------------------------
// Uniform Structs
// ---------------------------------------------------------------------------

#[repr(C)]
#[derive(Copy, Clone)]
struct StepParams {
    start_pos: u32,
    batch_size: u32,
    last_token_offset: u32,
    active_out_tokens: u32,
}

#[repr(C)]
#[derive(Copy, Clone)]
struct NormQuantParams {
    dim: u32,
    mode: u32,
    eps: f32,
    input_stride: u32,
}

#[repr(C)]
#[derive(Copy, Clone)]
struct MatmulParams {
    rows: u32,
    cols: u32,
    accumulate_mode: u32,
    residual_scale: f32,
    has_block_scales: u32,
    row_offset: u32,
    out_stride: u32,
    _pad0: u32,
}

#[repr(C)]
#[derive(Copy, Clone)]
struct QkNormParams {
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    qkv_stride: u32,
    has_q_norm: u32,
    has_k_norm: u32,
    q_eps: f32,
    k_eps: f32,
}

#[repr(C)]
#[derive(Copy, Clone)]
struct RopeParams {
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    rope_layout: u32,
    qkv_stride: u32,
    mscale: f32,
    _pad1: u32,
    _pad2: u32,
}

#[repr(C)]
#[derive(Copy, Clone)]
struct AttnParams {
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    scale: f32,
}

#[repr(C)]
#[derive(Copy, Clone)]
struct ActParams {
    intermediate: u32,
    act_type: u32,
    _pad0: u32,
    _pad1: u32,
}

#[repr(C)]
#[derive(Copy, Clone)]
struct F16ProjParams {
    row_offset: u32,
    chunk_rows: u32,
    total_vocab: u32,
    embed_dim: u32,
}

fn as_bytes<T: Copy>(val: &T) -> &[u8] {
    let ptr = val as *const T as *const u8;
    // SAFETY: All uniform structs above are repr(C) composed solely of u32/f32 with explicit padding.
    unsafe { std::slice::from_raw_parts(ptr, std::mem::size_of::<T>()) }
}

fn slice_as_bytes<T: Copy>(vals: &[T]) -> &[u8] {
    let ptr = vals.as_ptr() as *const u8;
    // SAFETY: Used only for plain f32, u32, and little-endian u16 slices (all POD with no padding).
    unsafe { std::slice::from_raw_parts(ptr, std::mem::size_of_val(vals)) }
}

/// Pack row-major `[rows, cols]` `f32` matrix into `[rows, cols / 2]` `u32` words (`2 × f16` per `u32`).
fn pack_f32_matrix_to_f16_u32(data: &[f32], rows: usize, cols: usize) -> Vec<u32> {
    assert!(cols.is_multiple_of(2));
    let half_cols = cols / 2;
    let mut out = vec![0u32; rows * half_cols];

    out.par_chunks_mut(1024 * half_cols)
        .zip(data.par_chunks(1024 * cols))
        .for_each(|(dst_chunk, src_chunk)| {
            for (u_dst, pair) in dst_chunk.iter_mut().zip(src_chunk.chunks_exact(2)) {
                let lo = f32_to_f16(pair[0]) as u32;
                let hi = f32_to_f16(pair[1]) as u32;
                *u_dst = lo | (hi << 16);
            }
        });

    out
}

/// Pack pairs of `u16` (`f16` bits `[d_lo64, d_hi64]`) into `u32` words for WGSL `unpack2x16float`.
fn pack_subblock64_scales_u32(sub_scales: &[u16]) -> Vec<u32> {
    assert!(sub_scales.len().is_multiple_of(2));
    sub_scales
        .chunks_exact(2)
        .map(|pair| (pair[0] as u32) | ((pair[1] as u32) << 16))
        .collect()
}

/// Pack sibling projections row-by-row, preserving per-row scalars and optional per-64-subblock `f16` scales.
/// A single dispatch can then share activation reads across the fused matrix.
fn pack_fused_projections(
    projections: &[&BitLinear],
) -> (Vec<u8>, Vec<f32>, Option<Vec<u32>>, usize) {
    let mut packed = Vec::new();
    let mut row_scales = Vec::new();
    let mut total_rows = 0usize;
    let any_block_scaled = projections.iter().any(|p| p.weights().has_block_scales());
    let cols = projections[0].in_features();
    let n_blocks = cols / INTERLEAVE_WIDTH;
    let mut fused_block_scales = any_block_scaled.then(Vec::new);

    for proj in projections {
        let rows = proj.out_features();
        assert_eq!(proj.in_features(), cols);
        assert!(proj.weights().is_interleaved_128());
        assert!(rows.is_multiple_of(4));
        packed.extend_from_slice(proj.weights().packed_data());
        row_scales.resize(row_scales.len() + rows.div_ceil(4), proj.weight_scale());
        if let Some(ref mut bsc) = fused_block_scales {
            if let Some(sub) = proj.weights().subblock64_scales_f16() {
                bsc.extend(pack_subblock64_scales_u32(sub));
            } else {
                // `0x3C00` is IEEE 754 `f16` `1.0`, so `row_weight_scales` carries `proj.weight_scale()`.
                bsc.resize(bsc.len() + rows * n_blocks, 0x3C00_3C00u32);
            }
        }
        total_rows += rows;
    }
    (packed, row_scales, fused_block_scales, total_rows)
}

// ---------------------------------------------------------------------------
// Pre-built GPU BindGroups per Layer & Output Head (`vram-heap`-backed)
// ---------------------------------------------------------------------------

/// Result of attempting to initialize the VRAM-resident `GpuModelRunner`.
pub(crate) enum GpuInitOutcome {
    /// Model weights, workspaces, and initial KV cache are resident in GPU VRAM.
    Ready(Box<GpuModelRunner>),
    /// Model dimensions or configured backend do not use the resident GPU runner.
    NotEligible,
    /// Model weights/workspaces/KV exceed the `vram-heap` `DeviceBudget` (caller should fall back to CPU SIMD).
    OutOfVramBudget,
}

type KvRoleSlabs = (Vec<VramAllocation>, Vec<Arc<VramHeap>>, u64);
type SavedKvPrefix = (Vec<(VramAllocation, VramAllocation)>, Arc<VramHeap>);

#[inline]
fn align_up(byte_len: u64, align: u64) -> u64 {
    byte_len.max(16).div_ceil(align) * align
}

/// Multi-slab static `RO` weight allocator backed by `VramHeap::new_in_budget`.
struct WeightSlabAllocator {
    budget: Arc<DeviceBudget>,
    storage_align: u64,
    max_slab_bytes: u64,
    remaining_bytes: u64,
    slabs: Vec<Arc<VramHeap>>,
    committed_bytes: u64,
}

impl WeightSlabAllocator {
    fn new(
        device: &wgpu::Device,
        budget: Arc<DeviceBudget>,
        storage_align: u64,
        expected_total_bytes: u64,
    ) -> Self {
        let max_slab_bytes = device
            .limits()
            .max_buffer_size
            .min(1024 * 1024 * 1024)
            .max(storage_align);
        Self {
            budget,
            storage_align,
            max_slab_bytes,
            remaining_bytes: expected_total_bytes,
            slabs: Vec::new(),
            committed_bytes: 0,
        }
    }

    fn upload_bytes(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        label: &str,
        bytes: &[u8],
    ) -> Result<VramAllocation, vram_heap::Error> {
        let size = align_up(bytes.len() as u64, self.storage_align);
        if let Some(last) = self.slabs.last() {
            if last.can_fit(size, self.storage_align) {
                let alloc = last.allocate_static(size, self.storage_align, label)?;
                self.remaining_bytes = self.remaining_bytes.saturating_sub(size);
                write_alloc_padded4(&alloc, queue, bytes);
                return Ok(alloc);
            }
        }

        let slab_cap = self
            .remaining_bytes
            .max(size)
            .min(self.max_slab_bytes)
            .max(size);
        let slab = VramHeap::new_in_budget(
            device,
            &self.budget,
            MemoryTier::DeviceLocal,
            slab_cap,
            "gpu_weights_slab",
        )?;
        self.committed_bytes += slab_cap;
        let alloc = slab.allocate_static(size, self.storage_align, label)?;
        self.slabs.push(slab);
        self.remaining_bytes = self.remaining_bytes.saturating_sub(size);
        write_alloc_padded4(&alloc, queue, bytes);
        Ok(alloc)
    }

    fn upload_f32(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        label: &str,
        floats: &[f32],
    ) -> Result<VramAllocation, vram_heap::Error> {
        self.upload_bytes(device, queue, label, slice_as_bytes(floats))
    }
}

/// Static `UNIFORM` parameter slab backed by `VramHeap::new_in_budget`.
struct UniformSlabAllocator {
    heap: Arc<VramHeap>,
    uniform_align: u64,
}

impl UniformSlabAllocator {
    fn new(
        device: &wgpu::Device,
        budget: &Arc<DeviceBudget>,
        uniform_align: u64,
        slot_budget: usize,
    ) -> Result<Self, vram_heap::Error> {
        let cap = (slot_budget.max(4) as u64) * uniform_align;
        let heap = VramHeap::new_in_budget(
            device,
            budget,
            MemoryTier::DeviceLocal,
            cap,
            "gpu_uniform_params",
        )?;
        Ok(Self {
            heap,
            uniform_align,
        })
    }

    fn upload<T: Copy>(
        &self,
        queue: &wgpu::Queue,
        label: &str,
        val: &T,
    ) -> Result<VramAllocation, vram_heap::Error> {
        let bytes = as_bytes(val);
        let size = align_up(bytes.len() as u64, self.uniform_align);
        let alloc = self.heap.allocate_static(size, self.uniform_align, label)?;
        write_alloc_padded4(&alloc, queue, bytes);
        Ok(alloc)
    }

    fn alloc_uninit(&self, label: &str, byte_len: usize) -> Result<VramAllocation, vram_heap::Error> {
        let size = align_up(byte_len as u64, self.uniform_align);
        self.heap.allocate_static(size, self.uniform_align, label)
    }
}

struct GpuLayerStatic {
    attn_norm_bg: wgpu::BindGroup,
    qkv_bg: wgpu::BindGroup,
    qk_norm_bg: Option<wgpu::BindGroup>,
    o_prep_bg: wgpu::BindGroup,
    o_bg: wgpu::BindGroup,
    ffn_norm_bg: wgpu::BindGroup,
    gate_up_bg: wgpu::BindGroup,
    act_bg: wgpu::BindGroup,
    down_prep_bg: wgpu::BindGroup,
    down_bg: wgpu::BindGroup,

    // Stored static allocations needed when KV cache grows dynamically
    inv_freq_alloc: VramAllocation,
    rope_params_alloc: VramAllocation,
    attn_params_alloc: VramAllocation,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
}

struct GpuLayerKvState {
    k_cache_alloc: VramAllocation,
    v_cache_alloc: VramAllocation,
    rope_kv_bg: wgpu::BindGroup,
    gqa_attn_bg: wgpu::BindGroup,
}

enum GpuOutputHead {
    F16Chunks {
        final_norm_all_bg: wgpu::BindGroup,
        final_norm_last_bg: wgpu::BindGroup,
        chunks: Vec<(u32, wgpu::BindGroup)>, // (chunk_rows, bind_group)
    },
    TernaryChunks {
        final_norm_quant_all_bg: wgpu::BindGroup,
        final_norm_quant_last_bg: wgpu::BindGroup,
        chunks: Vec<(u32, wgpu::BindGroup, wgpu::BindGroup)>, // (chunk_rows, proj_all_bg, proj_last_bg)
    },
}

struct GpuDynamicState {
    max_seq_len: usize,
    committed_bytes: u64,
    layer_kv: Vec<GpuLayerKvState>,
    _kv_heaps: Vec<Arc<VramHeap>>,
}

/// GPU-resident transformer execution engine (`device-probe` + `vram-heap`).
pub struct GpuModelRunner {
    ctx: Arc<WgpuContext>,
    embed_dim: usize,
    q_dim: usize,
    kv_dim: usize,
    intermediate: usize,
    vocab_size: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    storage_align: u64,
    static_committed_bytes: u64,

    // Pipelines
    pipe_norm_quant: wgpu::ComputePipeline,
    pipe_matvec: wgpu::ComputePipeline,
    pipe_matmul: wgpu::ComputePipeline,
    pipe_qk_norm: wgpu::ComputePipeline,
    pipe_rope_kv: wgpu::ComputePipeline,
    pipe_gqa_attn: wgpu::ComputePipeline,
    pipe_gated_act: wgpu::ComputePipeline,
    pipe_f16_out: wgpu::ComputePipeline,

    // Layouts needed for dynamic KV resize
    bgl_rope_kv: wgpu::BindGroupLayout,
    bgl_gqa_attn: wgpu::BindGroupLayout,

    // Shared workspace sub-allocations in VRAM (declared before backing `_resident_heaps` for clean drop order)
    hidden_alloc: VramAllocation,
    qkv_alloc: VramAllocation,
    attn_out_alloc: VramAllocation,
    logits_alloc: VramAllocation,
    staging_logits_alloc: VramAllocation,
    step_alloc: VramAllocation,

    layers_static: Vec<GpuLayerStatic>,
    output_head: GpuOutputHead,
    dynamic: Mutex<GpuDynamicState>,

    // Backing `VramHeap` lanes kept alive for the lifetime of the resident model
    _resident_heaps: Vec<Arc<VramHeap>>,
}

impl std::fmt::Debug for GpuModelRunner {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "GpuModelRunner({}, layers={}, vocab={})",
            self.ctx.adapter_name,
            self.layers_static.len(),
            self.vocab_size
        )
    }
}

impl GpuModelRunner {
    /// Total VRAM bytes currently committed across this runner's static and KV `vram-heap` lanes.
    #[cfg(test)]
    pub(crate) fn vram_committed_bytes(&self) -> u64 {
        self.static_committed_bytes + self.dynamic.lock().unwrap().committed_bytes
    }

    /// Number of active `VramHeap` lanes owned by this runner (static + KV).
    #[cfg(test)]
    pub(crate) fn vram_lane_count(&self) -> usize {
        self._resident_heaps.len() + self.dynamic.lock().unwrap()._kv_heaps.len()
    }

    /// Attempt to upload a `TransformerModel`'s weights to VRAM and build a single-pass runner.
    ///
    /// Returns `None` if dimensions are not multiples of 128 (`Interleaved128` requirement),
    /// if no `WgpuContext` is available, or if the model exceeds the GPU's `DeviceBudget`.
    #[allow(dead_code)]
    pub fn try_new(
        embedding: &EmbeddingTable,
        blocks: &[TransformerBlock],
        final_norm: &RmsNorm,
        output_proj: &OutputProjection,
        vocab_size: usize,
        embed_dim: usize,
    ) -> Option<Self> {
        match Self::try_init(
            embedding,
            blocks,
            final_norm,
            output_proj,
            vocab_size,
            embed_dim,
        ) {
            GpuInitOutcome::Ready(r) => Some(*r),
            GpuInitOutcome::NotEligible | GpuInitOutcome::OutOfVramBudget => None,
        }
    }

    /// Attempt to upload a `TransformerModel`'s weights into budgeted `VramHeap` lanes,
    /// distinguishing non-eligible shapes/backends from `DeviceBudget` exhaustion.
    pub(crate) fn try_init(
        embedding: &EmbeddingTable,
        blocks: &[TransformerBlock],
        final_norm: &RmsNorm,
        output_proj: &OutputProjection,
        vocab_size: usize,
        embed_dim: usize,
    ) -> GpuInitOutcome {
        // Check that blocks were actually wired to the `wgpu` backend
        let Some(first_block) = blocks.first() else {
            return GpuInitOutcome::NotEligible;
        };
        let (_, first_attn, _, first_ffn, _, _) = first_block.components();
        let (q0, _, _, _) = first_attn.projections();
        if q0.effective_backend().name() != "wgpu" {
            return GpuInitOutcome::NotEligible;
        }

        let n_heads = first_attn.n_heads();
        let n_kv_heads = first_attn.n_kv_heads();
        let head_dim = first_attn.head_dim();
        let q_dim = n_heads * head_dim;
        let kv_dim = n_kv_heads * head_dim;
        let intermediate = first_ffn.intermediate_size();

        // Require 128-column alignment for warp-coalesced Interleaved128 matmul shaders
        if embed_dim < INTERLEAVE_WIDTH
            || !embed_dim.is_multiple_of(INTERLEAVE_WIDTH)
            || q_dim < INTERLEAVE_WIDTH
            || !q_dim.is_multiple_of(INTERLEAVE_WIDTH)
            || kv_dim < INTERLEAVE_WIDTH
            || !kv_dim.is_multiple_of(INTERLEAVE_WIDTH)
            || intermediate < INTERLEAVE_WIDTH
            || !intermediate.is_multiple_of(INTERLEAVE_WIDTH)
            || head_dim > 256
            || !head_dim.is_multiple_of(2)
        {
            return GpuInitOutcome::NotEligible;
        }
        if let OutputProjection::Linear(proj) = output_proj {
            if !proj.weights().is_interleaved_128() {
                return GpuInitOutcome::NotEligible;
            }
        }

        let Some(ctx) = WgpuContext::global() else {
            return GpuInitOutcome::NotEligible;
        };

        match Self::try_init_on_context(
            ctx,
            embedding,
            blocks,
            final_norm,
            output_proj,
            vocab_size,
            embed_dim,
            n_heads,
            n_kv_heads,
            head_dim,
            q_dim,
            kv_dim,
            intermediate,
        ) {
            Ok(runner) => GpuInitOutcome::Ready(Box::new(runner)),
            Err(err) => {
                tracing::warn!(
                    error = %err,
                    "vram-heap budget or device limit exceeded while initializing GpuModelRunner"
                );
                GpuInitOutcome::OutOfVramBudget
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn try_init_on_context(
        ctx: Arc<WgpuContext>,
        embedding: &EmbeddingTable,
        blocks: &[TransformerBlock],
        final_norm: &RmsNorm,
        output_proj: &OutputProjection,
        vocab_size: usize,
        embed_dim: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        q_dim: usize,
        kv_dim: usize,
        intermediate: usize,
    ) -> Result<Self, vram_heap::Error> {
        let device = &ctx.device;
        let queue = &ctx.queue;
        let storage_align = (device.limits().min_storage_buffer_offset_alignment as u64).max(16);
        let uniform_align = (device.limits().min_uniform_buffer_offset_alignment as u64).max(256);
        let max_binding_bytes = (ctx.profile.max_storage_buffer_binding_size as usize)
            .min(device.limits().max_storage_buffer_binding_size as usize)
            .min(device.limits().max_buffer_size as usize)
            .min(F16_HEAD_MAX_CHUNK_BYTES);

        // Compile the WGSL pipelines
        let (pipe_norm_quant, bgl_norm_quant) = Self::build_pipeline(
            device,
            "rmsnorm_quantize",
            SHADER_NORM_QUANT,
            &[
                storage_entry(0, true),
                storage_entry(1, true),
                storage_entry(2, false),
                storage_entry(3, false),
                storage_entry(4, false),
                uniform_entry(5),
                uniform_entry(6),
            ],
        );

        let (pipe_matmul, bgl_matmul) = Self::build_pipeline(
            device,
            "ternary_matmul",
            SHADER_TERNARY_MATMUL,
            &[
                storage_entry(0, true),
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(3, false),
                uniform_entry(4),
                uniform_entry(5),
                storage_entry(6, true),
                storage_entry(7, true),
            ],
        );

        let pipe_matvec = {
            let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("ternary_matvec_decode"),
                source: wgpu::ShaderSource::Wgsl(SHADER_TERNARY_MATVEC_DECODE.into()),
            });
            let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("ternary_matvec_decode"),
                bind_group_layouts: &[Some(&bgl_matmul)],
                ..Default::default()
            });
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("ternary_matvec_decode"),
                layout: Some(&layout),
                module: &shader,
                entry_point: Some("ternary_matvec_decode"),
                compilation_options: Default::default(),
                cache: None,
            })
        };

        let (pipe_qk_norm, bgl_qk_norm) = Self::build_pipeline(
            device,
            "qk_head_rmsnorm",
            SHADER_QK_NORM,
            &[
                storage_entry(0, false),
                storage_entry(1, true),
                storage_entry(2, true),
                uniform_entry(3),
                uniform_entry(4),
            ],
        );

        let (pipe_rope_kv, bgl_rope_kv) = Self::build_pipeline(
            device,
            "rope_kv_append",
            SHADER_ROPE_KV,
            &[
                storage_entry(0, false),
                storage_entry(1, true),
                storage_entry(2, false),
                storage_entry(3, false),
                uniform_entry(4),
                uniform_entry(5),
            ],
        );

        let (pipe_gqa_attn, bgl_gqa_attn) = Self::build_pipeline(
            device,
            "gqa_attention",
            SHADER_GQA_ATTN,
            &[
                storage_entry(0, true),
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(3, false),
                uniform_entry(4),
                uniform_entry(5),
            ],
        );

        let (pipe_gated_act, bgl_gated_act) = Self::build_pipeline(
            device,
            "gated_act",
            SHADER_GATED_ACT,
            &[storage_entry(0, false), uniform_entry(1), uniform_entry(2)],
        );

        let (pipe_f16_out, bgl_f16_out) = Self::build_pipeline(
            device,
            "f16_output_proj",
            SHADER_F16_OUTPUT,
            &[
                storage_entry(0, true),
                storage_entry(1, true),
                storage_entry(2, false),
                uniform_entry(3),
                uniform_entry(4),
            ],
        );

        // Carve non-conflicting workspace lanes in `vram-heap` (`wgpu` 29 tracks read vs read_write per buffer):
        // - `ws_even_heap`: `hidden_alloc` + `attn_out_alloc` + `logits_alloc`
        // - `ws_odd_heap`: `qkv_alloc` + `gate_up_alloc`
        // - `ws_normed_heap`: `final_normed_alloc` + `dummy_norm_out_alloc`
        // - `ws_act_q_heap`: `act_q_alloc` + `dummy_quant_alloc`
        // - `ws_act_scale_heap`: `act_scale_alloc` + `dummy_scale_alloc`
        // - `readback_heap` (`HostReadback`): `staging_logits_alloc`
        let max_dim = embed_dim.max(q_dim).max(intermediate);
        let hidden_bytes = align_up((MAX_GPU_BATCH * embed_dim * 4) as u64, storage_align);
        let attn_out_bytes = align_up((MAX_GPU_BATCH * q_dim * 4) as u64, storage_align);
        let logits_raw_bytes = (MAX_GPU_BATCH * vocab_size * 4) as u64;
        let logits_bytes = align_up(logits_raw_bytes, storage_align);

        let qkv_bytes = align_up(
            (MAX_GPU_BATCH * (q_dim + 2 * kv_dim) * 4) as u64,
            storage_align,
        );
        let gate_up_bytes = align_up((MAX_GPU_BATCH * 2 * intermediate * 4) as u64, storage_align);

        let final_normed_bytes = align_up((MAX_GPU_BATCH * embed_dim * 4) as u64, storage_align);
        let dummy_bytes = align_up(16, storage_align);
        let act_q_bytes = align_up((MAX_GPU_BATCH * max_dim) as u64, storage_align);
        let act_scale_bytes = align_up((MAX_GPU_BATCH * 4) as u64, storage_align);
        let staging_bytes = logits_raw_bytes
            .max(16)
            .div_ceil(COPY_BUFFER_ALIGNMENT)
            * COPY_BUFFER_ALIGNMENT;

        let mut resident_heaps: Vec<Arc<VramHeap>> = Vec::new();
        let mut static_committed_bytes: u64 = 0;

        let ws_even_cap = hidden_bytes + attn_out_bytes + logits_bytes;
        let ws_even_heap = VramHeap::new_in_budget(
            device,
            &ctx.budget,
            MemoryTier::DeviceLocal,
            ws_even_cap,
            "gpu_ws_even",
        )?;
        static_committed_bytes += ws_even_cap;
        let hidden_alloc =
            ws_even_heap.allocate_static(hidden_bytes, storage_align, "gpu_hidden")?;
        let attn_out_alloc =
            ws_even_heap.allocate_static(attn_out_bytes, storage_align, "gpu_attn_out")?;
        let logits_alloc =
            ws_even_heap.allocate_static(logits_bytes, storage_align, "gpu_logits")?;
        resident_heaps.push(ws_even_heap);

        let ws_odd_cap = qkv_bytes + gate_up_bytes;
        let ws_odd_heap = VramHeap::new_in_budget(
            device,
            &ctx.budget,
            MemoryTier::DeviceLocal,
            ws_odd_cap,
            "gpu_ws_odd",
        )?;
        static_committed_bytes += ws_odd_cap;
        let qkv_alloc =
            ws_odd_heap.allocate_static(qkv_bytes, storage_align, "gpu_qkv_fused")?;
        let gate_up_alloc =
            ws_odd_heap.allocate_static(gate_up_bytes, storage_align, "gpu_gate_up_fused")?;
        resident_heaps.push(ws_odd_heap);

        let ws_normed_cap = final_normed_bytes + dummy_bytes;
        let ws_normed_heap = VramHeap::new_in_budget(
            device,
            &ctx.budget,
            MemoryTier::DeviceLocal,
            ws_normed_cap,
            "gpu_ws_normed",
        )?;
        static_committed_bytes += ws_normed_cap;
        let final_normed_alloc = ws_normed_heap.allocate_static(
            final_normed_bytes,
            storage_align,
            "gpu_final_normed",
        )?;
        let dummy_norm_out =
            ws_normed_heap.allocate_static(dummy_bytes, storage_align, "gpu_dummy_norm_out")?;
        resident_heaps.push(ws_normed_heap);

        let ws_act_q_cap = act_q_bytes + dummy_bytes;
        let ws_act_q_heap = VramHeap::new_in_budget(
            device,
            &ctx.budget,
            MemoryTier::DeviceLocal,
            ws_act_q_cap,
            "gpu_ws_act_q",
        )?;
        static_committed_bytes += ws_act_q_cap;
        let act_q_alloc =
            ws_act_q_heap.allocate_static(act_q_bytes, storage_align, "gpu_act_q")?;
        let dummy_quant_alloc =
            ws_act_q_heap.allocate_static(dummy_bytes, storage_align, "gpu_dummy_q")?;
        resident_heaps.push(ws_act_q_heap);

        let ws_act_scale_cap = act_scale_bytes + dummy_bytes;
        let ws_act_scale_heap = VramHeap::new_in_budget(
            device,
            &ctx.budget,
            MemoryTier::DeviceLocal,
            ws_act_scale_cap,
            "gpu_ws_act_scale",
        )?;
        static_committed_bytes += ws_act_scale_cap;
        let act_scale_alloc =
            ws_act_scale_heap.allocate_static(act_scale_bytes, storage_align, "gpu_act_scale")?;
        let dummy_scale_alloc =
            ws_act_scale_heap.allocate_static(dummy_bytes, storage_align, "gpu_dummy_s")?;
        resident_heaps.push(ws_act_scale_heap);

        let readback_heap = VramHeap::new_in_budget(
            device,
            &ctx.budget,
            MemoryTier::HostReadback,
            staging_bytes,
            "gpu_logits_readback",
        )?;
        static_committed_bytes += staging_bytes;
        let staging_logits_alloc = readback_heap.allocate_static(
            staging_bytes,
            COPY_BUFFER_ALIGNMENT,
            "gpu_logits_staging",
        )?;
        resident_heaps.push(readback_heap);

        // Allocate dedicated `UNIFORM` slab (`step_alloc` + all static layer & output chunk params)
        let out_chunk_est = {
            let min_row_bytes = (embed_dim / 4).max(1);
            let max_rows = ((max_binding_bytes / min_row_bytes).max(8)) & !7usize;
            vocab_size.div_ceil(max_rows.max(8)).max(1)
        };
        let uniform_slots = 4 + blocks.len() * 14 + out_chunk_est * 4;
        let uniforms = UniformSlabAllocator::new(
            device,
            &ctx.budget,
            uniform_align,
            uniform_slots,
        )?;
        static_committed_bytes += uniforms.heap.stats().total_size;
        let step_alloc =
            uniforms.alloc_uninit("gpu_step_params", std::mem::size_of::<StepParams>())?;

        // Pre-calculate exact aligned static `RO` weight payload so `WeightSlabAllocator` reserves exact slabs
        let expected_weight_bytes = Self::estimate_static_weight_bytes(
            blocks,
            output_proj,
            vocab_size,
            embed_dim,
            q_dim,
            kv_dim,
            intermediate,
            head_dim,
            max_binding_bytes,
            storage_align,
        );
        let mut weights = WeightSlabAllocator::new(
            device,
            ctx.budget.clone(),
            storage_align,
            expected_weight_bytes,
        );
        let dummy_ro_alloc = weights.upload_f32(device, queue, "gpu_dummy_ro_w", &[1.0f32; 4])?;

        // Upload all decoder blocks, flushing staged PCIe transfers periodically so wgpu's
        // internal staging belt does not accumulate hundreds of MBs at once.
        let attn_scale = 1.0 / (head_dim as f32).sqrt();
        let mut layers_static = Vec::with_capacity(blocks.len());
        for (layer_idx, block) in blocks.iter().enumerate() {
            let (attn_norm, attn, ffn_norm, ffn, attn_res_scale, ffn_res_scale) =
                block.components();
            let (q_proj, k_proj, v_proj, o_proj) = attn.projections();
            let (gate_proj, up_proj, down_proj) = ffn.projections();

            let attn_norm_bg = Self::make_norm_quant_bg(
                device,
                queue,
                &bgl_norm_quant,
                &mut weights,
                &uniforms,
                &dummy_ro_alloc,
                &step_alloc,
                &hidden_alloc,
                Some(attn_norm),
                &dummy_norm_out,
                &act_q_alloc,
                &act_scale_alloc,
                embed_dim,
                0,
                embed_dim,
            )?;
            let qkv_bg = Self::make_fused_matmul_bg(
                device,
                queue,
                &bgl_matmul,
                &mut weights,
                &uniforms,
                &dummy_ro_alloc,
                &act_q_alloc,
                &act_scale_alloc,
                &step_alloc,
                &[q_proj, k_proj, v_proj],
                &qkv_alloc,
            )?;

            let (q_norm_opt, k_norm_opt) = attn.qk_norms();
            let qk_norm_bg = if q_norm_opt.is_some() || k_norm_opt.is_some() {
                let qw_owned = match q_norm_opt {
                    Some(n) => Some(weights.upload_f32(device, queue, "q_norm_w", n.weight())?),
                    None => None,
                };
                let kw_owned = match k_norm_opt {
                    Some(n) => Some(weights.upload_f32(device, queue, "k_norm_w", n.weight())?),
                    None => None,
                };
                let p_alloc = uniforms.upload(
                    queue,
                    "qk_norm_params",
                    &QkNormParams {
                        n_heads: n_heads as u32,
                        n_kv_heads: n_kv_heads as u32,
                        head_dim: head_dim as u32,
                        qkv_stride: (q_dim + 2 * kv_dim) as u32,
                        has_q_norm: u32::from(q_norm_opt.is_some()),
                        has_k_norm: u32::from(k_norm_opt.is_some()),
                        q_eps: q_norm_opt.map_or(1e-6, |n| n.eps()),
                        k_eps: k_norm_opt.map_or(1e-6, |n| n.eps()),
                    },
                )?;
                let qw_ref = qw_owned.as_ref().unwrap_or(&dummy_ro_alloc);
                let kw_ref = kw_owned.as_ref().unwrap_or(&dummy_ro_alloc);
                Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("qk_norm_bg"),
                    layout: &bgl_qk_norm,
                    entries: &[
                        bg_entry(0, &qkv_alloc),
                        bg_entry(1, qw_ref),
                        bg_entry(2, kw_ref),
                        bg_entry(3, &p_alloc),
                        bg_entry(4, &step_alloc),
                    ],
                }))
            } else {
                None
            };

            let o_prep_mode = if attn.o_sub_norm().is_some() { 0 } else { 1 };
            let o_prep_bg = Self::make_norm_quant_bg(
                device,
                queue,
                &bgl_norm_quant,
                &mut weights,
                &uniforms,
                &dummy_ro_alloc,
                &step_alloc,
                &attn_out_alloc,
                attn.o_sub_norm(),
                &dummy_norm_out,
                &act_q_alloc,
                &act_scale_alloc,
                q_dim,
                o_prep_mode,
                q_dim,
            )?;
            let o_bg = Self::make_matmul_bg(
                device,
                queue,
                &bgl_matmul,
                &mut weights,
                &uniforms,
                &dummy_ro_alloc,
                &act_q_alloc,
                &act_scale_alloc,
                &step_alloc,
                o_proj,
                &hidden_alloc,
                1,
                attn_res_scale,
            )?;

            let ffn_norm_bg = Self::make_norm_quant_bg(
                device,
                queue,
                &bgl_norm_quant,
                &mut weights,
                &uniforms,
                &dummy_ro_alloc,
                &step_alloc,
                &hidden_alloc,
                Some(ffn_norm),
                &dummy_norm_out,
                &act_q_alloc,
                &act_scale_alloc,
                embed_dim,
                0,
                embed_dim,
            )?;
            let gate_up_bg = Self::make_fused_matmul_bg(
                device,
                queue,
                &bgl_matmul,
                &mut weights,
                &uniforms,
                &dummy_ro_alloc,
                &act_q_alloc,
                &act_scale_alloc,
                &step_alloc,
                &[gate_proj, up_proj],
                &gate_up_alloc,
            )?;

            let act_type = match ffn.activation() {
                GateActivation::SiLU => 0u32,
                GateActivation::ReLU2 => 1u32,
            };
            let act_params_alloc = uniforms.upload(
                queue,
                "act_params",
                &ActParams {
                    intermediate: intermediate as u32,
                    act_type,
                    _pad0: 0,
                    _pad1: 0,
                },
            )?;
            let act_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("act_bg"),
                layout: &bgl_gated_act,
                entries: &[
                    bg_entry(0, &gate_up_alloc),
                    bg_entry(1, &act_params_alloc),
                    bg_entry(2, &step_alloc),
                ],
            });

            let down_prep_mode = if ffn.sub_norm().is_some() { 0 } else { 1 };
            let down_prep_bg = Self::make_norm_quant_bg(
                device,
                queue,
                &bgl_norm_quant,
                &mut weights,
                &uniforms,
                &dummy_ro_alloc,
                &step_alloc,
                &gate_up_alloc,
                ffn.sub_norm(),
                &dummy_norm_out,
                &act_q_alloc,
                &act_scale_alloc,
                intermediate,
                down_prep_mode,
                2 * intermediate,
            )?;
            let down_bg = Self::make_matmul_bg(
                device,
                queue,
                &bgl_matmul,
                &mut weights,
                &uniforms,
                &dummy_ro_alloc,
                &act_q_alloc,
                &act_scale_alloc,
                &step_alloc,
                down_proj,
                &hidden_alloc,
                1,
                ffn_res_scale,
            )?;

            let rope = attn.rope();
            let inv_freq_alloc =
                weights.upload_f32(device, queue, "rope_inv_freq", rope.inv_freq())?;
            let rope_layout = match rope.layout() {
                RoPELayout::Interleaved => 0u32,
                RoPELayout::Halved => 1u32,
            };
            let rope_params_alloc = uniforms.upload(
                queue,
                "rope_params",
                &RopeParams {
                    n_heads: n_heads as u32,
                    n_kv_heads: n_kv_heads as u32,
                    head_dim: head_dim as u32,
                    rope_layout,
                    qkv_stride: (q_dim + 2 * kv_dim) as u32,
                    mscale: rope.mscale(),
                    _pad1: 0,
                    _pad2: 0,
                },
            )?;
            let attn_params_alloc = uniforms.upload(
                queue,
                "attn_params",
                &AttnParams {
                    n_heads: n_heads as u32,
                    n_kv_heads: n_kv_heads as u32,
                    head_dim: head_dim as u32,
                    scale: attn_scale,
                },
            )?;

            layers_static.push(GpuLayerStatic {
                attn_norm_bg,
                qkv_bg,
                qk_norm_bg,
                o_prep_bg,
                o_bg,
                ffn_norm_bg,
                gate_up_bg,
                act_bg,
                down_prep_bg,
                down_bg,
                inv_freq_alloc,
                rope_params_alloc,
                attn_params_alloc,
                n_heads: n_heads as u32,
                n_kv_heads: n_kv_heads as u32,
                head_dim: head_dim as u32,
            });

            if (layer_idx + 1).is_multiple_of(8) {
                queue.submit(std::iter::empty());
            }
        }

        // Upload output projection head (chunked ternary or chunked packed IEEE f16)
        let output_head = match output_proj {
            OutputProjection::Linear(proj) => {
                let final_norm_quant_all_bg = Self::make_norm_quant_bg(
                    device,
                    queue,
                    &bgl_norm_quant,
                    &mut weights,
                    &uniforms,
                    &dummy_ro_alloc,
                    &step_alloc,
                    &hidden_alloc,
                    Some(final_norm),
                    &dummy_norm_out,
                    &act_q_alloc,
                    &act_scale_alloc,
                    embed_dim,
                    0,
                    embed_dim,
                )?;
                let final_norm_quant_last_bg = Self::make_norm_quant_bg(
                    device,
                    queue,
                    &bgl_norm_quant,
                    &mut weights,
                    &uniforms,
                    &dummy_ro_alloc,
                    &step_alloc,
                    &hidden_alloc,
                    Some(final_norm),
                    &dummy_norm_out,
                    &act_q_alloc,
                    &act_scale_alloc,
                    embed_dim,
                    4,
                    embed_dim,
                )?;

                let bytes_per_row = embed_dim / 4;
                let max_rows_per_chunk = ((max_binding_bytes / bytes_per_row).max(8)) & !7usize;
                let max_rows_per_chunk = max_rows_per_chunk.max(8);

                let packed_all = proj.weights().packed_data();
                let sub_scales_all = proj.weights().subblock64_scales_f16();
                let sb_per_row = (embed_dim / INTERLEAVE_WIDTH) * 2;

                let mut chunks = Vec::new();
                let mut row_offset = 0usize;
                while row_offset < vocab_size {
                    let chunk_rows = (vocab_size - row_offset).min(max_rows_per_chunk);
                    let w_slice = &packed_all
                        [row_offset * bytes_per_row..(row_offset + chunk_rows) * bytes_per_row];
                    let w_alloc =
                        weights.upload_bytes(device, queue, "out_ternary_w_chunk", w_slice)?;

                    let row_scales = vec![proj.weight_scale(); chunk_rows.div_ceil(4)];
                    let row_scales_alloc =
                        weights.upload_f32(device, queue, "out_row_weight_scales", &row_scales)?;

                    let chunk_bsc_owned = match sub_scales_all {
                        Some(sc) => {
                            let sc_slice = &sc
                                [row_offset * sb_per_row..(row_offset + chunk_rows) * sb_per_row];
                            let sc_u32 = pack_subblock64_scales_u32(sc_slice);
                            Some(weights.upload_bytes(
                                device,
                                queue,
                                "out_ternary_block_scales_chunk",
                                slice_as_bytes(&sc_u32),
                            )?)
                        }
                        None => None,
                    };
                    let has_block_scales = u32::from(chunk_bsc_owned.is_some());
                    let chunk_bsc_ref = chunk_bsc_owned.as_ref().unwrap_or(&dummy_ro_alloc);

                    let make_out_bg = |mode: u32| -> Result<wgpu::BindGroup, vram_heap::Error> {
                        let p_alloc = uniforms.upload(
                            queue,
                            "out_matmul_params",
                            &MatmulParams {
                                rows: chunk_rows as u32,
                                cols: embed_dim as u32,
                                accumulate_mode: mode,
                                residual_scale: 1.0,
                                has_block_scales,
                                row_offset: row_offset as u32,
                                out_stride: vocab_size as u32,
                                _pad0: 0,
                            },
                        )?;
                        Ok(device.create_bind_group(&wgpu::BindGroupDescriptor {
                            label: Some("out_matmul_chunk_bg"),
                            layout: &bgl_matmul,
                            entries: &[
                                bg_entry(0, &w_alloc),
                                bg_entry(1, &act_q_alloc),
                                bg_entry(2, &act_scale_alloc),
                                bg_entry(3, &logits_alloc),
                                bg_entry(4, &p_alloc),
                                bg_entry(5, &step_alloc),
                                bg_entry(6, &row_scales_alloc),
                                bg_entry(7, chunk_bsc_ref),
                            ],
                        }))
                    };

                    chunks.push((chunk_rows as u32, make_out_bg(0)?, make_out_bg(2)?));
                    row_offset += chunk_rows;
                }

                GpuOutputHead::TernaryChunks {
                    final_norm_quant_all_bg,
                    final_norm_quant_last_bg,
                    chunks,
                }
            }
            OutputProjection::Float(tensor) => Self::build_f16_head_from_f32(
                device,
                queue,
                &bgl_norm_quant,
                &bgl_f16_out,
                &mut weights,
                &uniforms,
                &dummy_ro_alloc,
                &hidden_alloc,
                final_norm,
                &final_normed_alloc,
                &dummy_quant_alloc,
                &dummy_scale_alloc,
                &logits_alloc,
                &step_alloc,
                tensor.data(),
                vocab_size,
                embed_dim,
                max_binding_bytes,
            )?,
            OutputProjection::FloatTable(table) => Self::build_f16_head_from_table(
                device,
                queue,
                &bgl_norm_quant,
                &bgl_f16_out,
                &mut weights,
                &uniforms,
                &dummy_ro_alloc,
                &hidden_alloc,
                final_norm,
                &final_normed_alloc,
                &dummy_quant_alloc,
                &dummy_scale_alloc,
                &logits_alloc,
                &step_alloc,
                table,
                vocab_size,
                embed_dim,
                max_binding_bytes,
            )?,
            OutputProjection::TiedEmbedding => Self::build_f16_head_from_table(
                device,
                queue,
                &bgl_norm_quant,
                &bgl_f16_out,
                &mut weights,
                &uniforms,
                &dummy_ro_alloc,
                &hidden_alloc,
                final_norm,
                &final_normed_alloc,
                &dummy_quant_alloc,
                &dummy_scale_alloc,
                &logits_alloc,
                &step_alloc,
                embedding,
                vocab_size,
                embed_dim,
                max_binding_bytes,
            )?,
        };

        static_committed_bytes += weights.committed_bytes;
        resident_heaps.push(uniforms.heap);
        resident_heaps.extend(weights.slabs);

        let dynamic = Self::allocate_kv_state(
            device,
            &ctx.budget,
            storage_align,
            &bgl_rope_kv,
            &bgl_gqa_attn,
            &layers_static,
            &qkv_alloc,
            &attn_out_alloc,
            &step_alloc,
            n_kv_heads,
            head_dim,
            INITIAL_GPU_MAX_SEQ,
        )?;

        // Ensure all staged model weights and uniform buffers finish transferring to VRAM
        // during model initialization (reclaiming host staging memory immediately) rather
        // than deferring ~1.18 GB of PCIe uploads onto the first prompt prefill submission.
        queue.submit(std::iter::empty());
        poll_device_wait(device);

        Ok(Self {
            ctx,
            embed_dim,
            q_dim,
            kv_dim,
            intermediate,
            vocab_size,
            n_heads,
            n_kv_heads,
            head_dim,
            storage_align,
            static_committed_bytes,
            pipe_norm_quant,
            pipe_matvec,
            pipe_matmul,
            pipe_qk_norm,
            pipe_rope_kv,
            pipe_gqa_attn,
            pipe_gated_act,
            pipe_f16_out,
            bgl_rope_kv,
            bgl_gqa_attn,
            hidden_alloc,
            qkv_alloc,
            attn_out_alloc,
            logits_alloc,
            staging_logits_alloc,
            step_alloc,
            layers_static,
            output_head,
            dynamic: Mutex::new(dynamic),
            _resident_heaps: resident_heaps,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn estimate_static_weight_bytes(
        blocks: &[TransformerBlock],
        output_proj: &OutputProjection,
        vocab_size: usize,
        embed_dim: usize,
        q_dim: usize,
        kv_dim: usize,
        intermediate: usize,
        head_dim: usize,
        max_binding_bytes: usize,
        storage_align: u64,
    ) -> u64 {
        let mut total = align_up(16, storage_align); // dummy_ro_alloc
        let qkv_rows = q_dim + 2 * kv_dim;
        let gu_rows = 2 * intermediate;
        let n_emb_blocks = embed_dim / INTERLEAVE_WIDTH;

        for block in blocks {
            let (_, attn, _, ffn, _, _) = block.components();
            let (q_proj, k_proj, v_proj, o_proj) = attn.projections();
            let (gate_proj, up_proj, down_proj) = ffn.projections();

            total += align_up((embed_dim * 4) as u64, storage_align); // attn_norm
            total += align_up((qkv_rows * (embed_dim / 4)) as u64, storage_align);
            total += align_up((qkv_rows.div_ceil(4) * 4) as u64, storage_align);
            if q_proj.weights().has_block_scales()
                || k_proj.weights().has_block_scales()
                || v_proj.weights().has_block_scales()
            {
                total += align_up((qkv_rows * n_emb_blocks * 4) as u64, storage_align);
            }

            let (qn, kn) = attn.qk_norms();
            if qn.is_some() {
                total += align_up((head_dim * 4) as u64, storage_align);
            }
            if kn.is_some() {
                total += align_up((head_dim * 4) as u64, storage_align);
            }
            if attn.o_sub_norm().is_some() {
                total += align_up((q_dim * 4) as u64, storage_align);
            }

            total += align_up(o_proj.weights().packed_data().len() as u64, storage_align);
            total += align_up((o_proj.out_features().div_ceil(4) * 4) as u64, storage_align);
            if let Some(sc) = o_proj.weights().subblock64_scales_f16() {
                total += align_up((sc.len() * 2) as u64, storage_align);
            }

            total += align_up((embed_dim * 4) as u64, storage_align); // ffn_norm
            total += align_up((gu_rows * (embed_dim / 4)) as u64, storage_align);
            total += align_up((gu_rows.div_ceil(4) * 4) as u64, storage_align);
            if gate_proj.weights().has_block_scales() || up_proj.weights().has_block_scales() {
                total += align_up((gu_rows * n_emb_blocks * 4) as u64, storage_align);
            }

            if ffn.sub_norm().is_some() {
                total += align_up((intermediate * 4) as u64, storage_align);
            }

            total += align_up(down_proj.weights().packed_data().len() as u64, storage_align);
            total += align_up(
                (down_proj.out_features().div_ceil(4) * 4) as u64,
                storage_align,
            );
            if let Some(sc) = down_proj.weights().subblock64_scales_f16() {
                total += align_up((sc.len() * 2) as u64, storage_align);
            }

            total += align_up((attn.rope().inv_freq().len() * 4) as u64, storage_align);
        }

        // Output head (`final_norm` × 2 + chunks)
        total += 2 * align_up((embed_dim * 4) as u64, storage_align);
        match output_proj {
            OutputProjection::Linear(proj) => {
                let bytes_per_row = embed_dim / 4;
                let max_rows_per_chunk = ((max_binding_bytes / bytes_per_row).max(8)) & !7usize;
                let max_rows_per_chunk = max_rows_per_chunk.max(8);
                let mut row_offset = 0usize;
                while row_offset < vocab_size {
                    let chunk_rows = (vocab_size - row_offset).min(max_rows_per_chunk);
                    total += align_up((chunk_rows * bytes_per_row) as u64, storage_align);
                    total += align_up((chunk_rows.div_ceil(4) * 4) as u64, storage_align);
                    if proj.weights().has_block_scales() {
                        total += align_up((chunk_rows * n_emb_blocks * 4) as u64, storage_align);
                    }
                    row_offset += chunk_rows;
                }
            }
            OutputProjection::Float(_)
            | OutputProjection::FloatTable(_)
            | OutputProjection::TiedEmbedding => {
                let bytes_per_row = embed_dim * 2;
                let max_rows_per_chunk = (max_binding_bytes / bytes_per_row).max(1) & !7usize;
                let max_rows_per_chunk = max_rows_per_chunk.max(8);
                let mut row_offset = 0usize;
                while row_offset < vocab_size {
                    let chunk_rows = (vocab_size - row_offset).min(max_rows_per_chunk);
                    total += align_up((chunk_rows * bytes_per_row) as u64, storage_align);
                    row_offset += chunk_rows;
                }
            }
        }

        total + 64 * 1024
    }

    #[allow(clippy::too_many_arguments)]
    fn make_norm_quant_bg(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        bgl_norm_quant: &wgpu::BindGroupLayout,
        weights: &mut WeightSlabAllocator,
        uniforms: &UniformSlabAllocator,
        dummy_ro_alloc: &VramAllocation,
        step_alloc: &VramAllocation,
        input_b: &VramAllocation,
        norm_opt: Option<&RmsNorm>,
        normed_out_b: &VramAllocation,
        q_out_b: &VramAllocation,
        s_out_b: &VramAllocation,
        dim: usize,
        mode: u32,
        input_stride: usize,
    ) -> Result<wgpu::BindGroup, vram_heap::Error> {
        let (w_alloc_owned, eps) = match norm_opt {
            Some(n) => (
                Some(weights.upload_f32(device, queue, "norm_w", n.weight())?),
                n.eps(),
            ),
            None => (None, 1e-5),
        };
        let p_alloc = uniforms.upload(
            queue,
            "norm_quant_params",
            &NormQuantParams {
                dim: dim as u32,
                mode,
                eps,
                input_stride: input_stride as u32,
            },
        )?;
        let w_ref = w_alloc_owned.as_ref().unwrap_or(dummy_ro_alloc);
        Ok(device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("norm_quant_bg"),
            layout: bgl_norm_quant,
            entries: &[
                bg_entry(0, input_b),
                bg_entry(1, w_ref),
                bg_entry(2, normed_out_b),
                bg_entry(3, q_out_b),
                bg_entry(4, s_out_b),
                bg_entry(5, &p_alloc),
                bg_entry(6, step_alloc),
            ],
        }))
    }

    #[allow(clippy::too_many_arguments)]
    fn make_matmul_bg(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        bgl_matmul: &wgpu::BindGroupLayout,
        weights: &mut WeightSlabAllocator,
        uniforms: &UniformSlabAllocator,
        dummy_ro_alloc: &VramAllocation,
        act_q_alloc: &VramAllocation,
        act_scale_alloc: &VramAllocation,
        step_alloc: &VramAllocation,
        proj: &BitLinear,
        out_b: &VramAllocation,
        accumulate_mode: u32,
        residual_scale: f32,
    ) -> Result<wgpu::BindGroup, vram_heap::Error> {
        let w_alloc =
            weights.upload_bytes(device, queue, "ternary_w", proj.weights().packed_data())?;
        let block_scales_opt = proj
            .weights()
            .subblock64_scales_f16()
            .map(pack_subblock64_scales_u32);
        let has_block_scales = u32::from(block_scales_opt.is_some());
        let block_scales_owned = match block_scales_opt {
            Some(ref sc_u32) => Some(weights.upload_bytes(
                device,
                queue,
                "ternary_block_scales",
                slice_as_bytes(sc_u32),
            )?),
            None => None,
        };
        let block_scales_ref = block_scales_owned.as_ref().unwrap_or(dummy_ro_alloc);
        let rows_u32 = proj.out_features() as u32;
        let p_alloc = uniforms.upload(
            queue,
            "matmul_params",
            &MatmulParams {
                rows: rows_u32,
                cols: proj.in_features() as u32,
                accumulate_mode,
                residual_scale,
                has_block_scales,
                row_offset: 0,
                out_stride: rows_u32,
                _pad0: 0,
            },
        )?;
        let row_scales = vec![proj.weight_scale(); proj.out_features().div_ceil(4)];
        let row_scales_alloc =
            weights.upload_f32(device, queue, "row_weight_scales", &row_scales)?;
        Ok(device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("matmul_bg"),
            layout: bgl_matmul,
            entries: &[
                bg_entry(0, &w_alloc),
                bg_entry(1, act_q_alloc),
                bg_entry(2, act_scale_alloc),
                bg_entry(3, out_b),
                bg_entry(4, &p_alloc),
                bg_entry(5, step_alloc),
                bg_entry(6, &row_scales_alloc),
                bg_entry(7, block_scales_ref),
            ],
        }))
    }

    #[allow(clippy::too_many_arguments)]
    fn make_fused_matmul_bg(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        bgl_matmul: &wgpu::BindGroupLayout,
        weights: &mut WeightSlabAllocator,
        uniforms: &UniformSlabAllocator,
        dummy_ro_alloc: &VramAllocation,
        act_q_alloc: &VramAllocation,
        act_scale_alloc: &VramAllocation,
        step_alloc: &VramAllocation,
        projections: &[&BitLinear],
        out_b: &VramAllocation,
    ) -> Result<wgpu::BindGroup, vram_heap::Error> {
        let (packed, row_scales, block_scales_opt, total_rows) =
            pack_fused_projections(projections);
        let w_alloc = weights.upload_bytes(device, queue, "fused_ternary_w", &packed)?;
        let row_scales_alloc =
            weights.upload_f32(device, queue, "fused_row_weight_scales", &row_scales)?;
        let has_block_scales = u32::from(block_scales_opt.is_some());
        let block_scales_owned = match block_scales_opt {
            Some(ref sc_u32) => Some(weights.upload_bytes(
                device,
                queue,
                "fused_ternary_block_scales",
                slice_as_bytes(sc_u32),
            )?),
            None => None,
        };
        let block_scales_ref = block_scales_owned.as_ref().unwrap_or(dummy_ro_alloc);
        let rows_u32 = total_rows as u32;
        let p_alloc = uniforms.upload(
            queue,
            "fused_matmul_params",
            &MatmulParams {
                rows: rows_u32,
                cols: projections[0].in_features() as u32,
                accumulate_mode: 0,
                residual_scale: 1.0,
                has_block_scales,
                row_offset: 0,
                out_stride: rows_u32,
                _pad0: 0,
            },
        )?;
        Ok(device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("fused_matmul_bg"),
            layout: bgl_matmul,
            entries: &[
                bg_entry(0, &w_alloc),
                bg_entry(1, act_q_alloc),
                bg_entry(2, act_scale_alloc),
                bg_entry(3, out_b),
                bg_entry(4, &p_alloc),
                bg_entry(5, step_alloc),
                bg_entry(6, &row_scales_alloc),
                bg_entry(7, block_scales_ref),
            ],
        }))
    }

    #[allow(clippy::too_many_arguments)]
    fn build_f16_head_from_table(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        bgl_norm_quant: &wgpu::BindGroupLayout,
        bgl_f16_out: &wgpu::BindGroupLayout,
        weights: &mut WeightSlabAllocator,
        uniforms: &UniformSlabAllocator,
        dummy_ro_alloc: &VramAllocation,
        hidden_alloc: &VramAllocation,
        final_norm: &RmsNorm,
        final_normed_alloc: &VramAllocation,
        dummy_quant_alloc: &VramAllocation,
        dummy_scale_alloc: &VramAllocation,
        logits_alloc: &VramAllocation,
        step_alloc: &VramAllocation,
        table: &EmbeddingTable,
        vocab_size: usize,
        embed_dim: usize,
        max_binding_bytes: usize,
    ) -> Result<GpuOutputHead, vram_heap::Error> {
        if let Some(weights_f16) = table.as_f16_slice() {
            return Self::build_f16_head_from_f16(
                device,
                queue,
                bgl_norm_quant,
                bgl_f16_out,
                weights,
                uniforms,
                dummy_ro_alloc,
                hidden_alloc,
                final_norm,
                final_normed_alloc,
                dummy_quant_alloc,
                dummy_scale_alloc,
                logits_alloc,
                step_alloc,
                weights_f16,
                vocab_size,
                embed_dim,
                max_binding_bytes,
            );
        }

        let weights_f32 = table
            .as_f32_slice()
            .expect("EmbeddingTable must store either f16 or f32 weights");
        Self::build_f16_head_from_f32(
            device,
            queue,
            bgl_norm_quant,
            bgl_f16_out,
            weights,
            uniforms,
            dummy_ro_alloc,
            hidden_alloc,
            final_norm,
            final_normed_alloc,
            dummy_quant_alloc,
            dummy_scale_alloc,
            logits_alloc,
            step_alloc,
            weights_f32,
            vocab_size,
            embed_dim,
            max_binding_bytes,
        )
    }

    /// Upload pre-packed IEEE 754 `f16` (`u16`) vocabulary weights directly to `vram-heap` slabs
    /// without materializing a temporary `f32` or repacked `Vec<u32>` table on little-endian hosts.
    #[allow(clippy::too_many_arguments)]
    fn build_f16_head_from_f16(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        bgl_norm_quant: &wgpu::BindGroupLayout,
        bgl_f16_out: &wgpu::BindGroupLayout,
        weights: &mut WeightSlabAllocator,
        uniforms: &UniformSlabAllocator,
        dummy_ro_alloc: &VramAllocation,
        hidden_alloc: &VramAllocation,
        final_norm: &RmsNorm,
        final_normed_alloc: &VramAllocation,
        dummy_quant_alloc: &VramAllocation,
        dummy_scale_alloc: &VramAllocation,
        logits_alloc: &VramAllocation,
        step_alloc: &VramAllocation,
        weights_f16: &[u16],
        vocab_size: usize,
        embed_dim: usize,
        max_binding_bytes: usize,
    ) -> Result<GpuOutputHead, vram_heap::Error> {
        assert!(embed_dim.is_multiple_of(2));
        assert_eq!(weights_f16.len(), vocab_size * embed_dim);

        let final_norm_all_bg = Self::make_norm_quant_bg(
            device,
            queue,
            bgl_norm_quant,
            weights,
            uniforms,
            dummy_ro_alloc,
            step_alloc,
            hidden_alloc,
            Some(final_norm),
            final_normed_alloc,
            dummy_quant_alloc,
            dummy_scale_alloc,
            embed_dim,
            2,
            embed_dim,
        )?;
        let final_norm_last_bg = Self::make_norm_quant_bg(
            device,
            queue,
            bgl_norm_quant,
            weights,
            uniforms,
            dummy_ro_alloc,
            step_alloc,
            hidden_alloc,
            Some(final_norm),
            final_normed_alloc,
            dummy_quant_alloc,
            dummy_scale_alloc,
            embed_dim,
            3,
            embed_dim,
        )?;

        let bytes_per_row = embed_dim * 2;
        let max_rows_per_chunk = (max_binding_bytes / bytes_per_row).max(1) & !7usize;
        let max_rows_per_chunk = max_rows_per_chunk.max(8);

        let mut chunks = Vec::new();
        let mut row_offset = 0usize;
        while row_offset < vocab_size {
            let chunk_rows = (vocab_size - row_offset).min(max_rows_per_chunk);
            let slice_u16 =
                &weights_f16[row_offset * embed_dim..(row_offset + chunk_rows) * embed_dim];

            #[cfg(target_endian = "little")]
            let w_alloc =
                weights.upload_bytes(device, queue, "f16_vocab_chunk", slice_as_bytes(slice_u16))?;

            #[cfg(not(target_endian = "little"))]
            let w_alloc = {
                let packed_chunk: Vec<u32> = slice_u16
                    .chunks_exact(2)
                    .map(|pair| (pair[0] as u32) | ((pair[1] as u32) << 16))
                    .collect();
                weights.upload_bytes(
                    device,
                    queue,
                    "f16_vocab_chunk",
                    slice_as_bytes(&packed_chunk),
                )?
            };

            let p_alloc = uniforms.upload(
                queue,
                "f16_proj_params",
                &F16ProjParams {
                    row_offset: row_offset as u32,
                    chunk_rows: chunk_rows as u32,
                    total_vocab: vocab_size as u32,
                    embed_dim: embed_dim as u32,
                },
            )?;
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("f16_out_bg"),
                layout: bgl_f16_out,
                entries: &[
                    bg_entry(0, &w_alloc),
                    bg_entry(1, final_normed_alloc),
                    bg_entry(2, logits_alloc),
                    bg_entry(3, &p_alloc),
                    bg_entry(4, step_alloc),
                ],
            });
            chunks.push((chunk_rows as u32, bg));
            queue.submit(std::iter::empty());
            row_offset += chunk_rows;
        }

        Ok(GpuOutputHead::F16Chunks {
            final_norm_all_bg,
            final_norm_last_bg,
            chunks,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn build_f16_head_from_f32(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        bgl_norm_quant: &wgpu::BindGroupLayout,
        bgl_f16_out: &wgpu::BindGroupLayout,
        weights: &mut WeightSlabAllocator,
        uniforms: &UniformSlabAllocator,
        dummy_ro_alloc: &VramAllocation,
        hidden_alloc: &VramAllocation,
        final_norm: &RmsNorm,
        final_normed_alloc: &VramAllocation,
        dummy_quant_alloc: &VramAllocation,
        dummy_scale_alloc: &VramAllocation,
        logits_alloc: &VramAllocation,
        step_alloc: &VramAllocation,
        weights_f32: &[f32],
        vocab_size: usize,
        embed_dim: usize,
        max_binding_bytes: usize,
    ) -> Result<GpuOutputHead, vram_heap::Error> {
        let final_norm_all_bg = Self::make_norm_quant_bg(
            device,
            queue,
            bgl_norm_quant,
            weights,
            uniforms,
            dummy_ro_alloc,
            step_alloc,
            hidden_alloc,
            Some(final_norm),
            final_normed_alloc,
            dummy_quant_alloc,
            dummy_scale_alloc,
            embed_dim,
            2,
            embed_dim,
        )?;
        let final_norm_last_bg = Self::make_norm_quant_bg(
            device,
            queue,
            bgl_norm_quant,
            weights,
            uniforms,
            dummy_ro_alloc,
            step_alloc,
            hidden_alloc,
            Some(final_norm),
            final_normed_alloc,
            dummy_quant_alloc,
            dummy_scale_alloc,
            embed_dim,
            3,
            embed_dim,
        )?;

        let packed_u32 = pack_f32_matrix_to_f16_u32(weights_f32, vocab_size, embed_dim);
        let half_cols = embed_dim / 2;
        let bytes_per_row = half_cols * 4;

        let max_rows_per_chunk = (max_binding_bytes / bytes_per_row).max(1) & !7usize;
        let max_rows_per_chunk = max_rows_per_chunk.max(8);

        let mut chunks = Vec::new();
        let mut row_offset = 0usize;
        while row_offset < vocab_size {
            let chunk_rows = (vocab_size - row_offset).min(max_rows_per_chunk);
            let slice_u32 =
                &packed_u32[row_offset * half_cols..(row_offset + chunk_rows) * half_cols];
            let w_alloc =
                weights.upload_bytes(device, queue, "f16_vocab_chunk", slice_as_bytes(slice_u32))?;
            let p_alloc = uniforms.upload(
                queue,
                "f16_proj_params",
                &F16ProjParams {
                    row_offset: row_offset as u32,
                    chunk_rows: chunk_rows as u32,
                    total_vocab: vocab_size as u32,
                    embed_dim: embed_dim as u32,
                },
            )?;
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("f16_out_bg"),
                layout: bgl_f16_out,
                entries: &[
                    bg_entry(0, &w_alloc),
                    bg_entry(1, final_normed_alloc),
                    bg_entry(2, logits_alloc),
                    bg_entry(3, &p_alloc),
                    bg_entry(4, step_alloc),
                ],
            });
            chunks.push((chunk_rows as u32, bg));
            row_offset += chunk_rows;
        }

        Ok(GpuOutputHead::F16Chunks {
            final_norm_all_bg,
            final_norm_last_bg,
            chunks,
        })
    }

    fn allocate_kv_role_slabs(
        device: &wgpu::Device,
        budget: &Arc<DeviceBudget>,
        n_layers: usize,
        layer_kv_bytes: u64,
        storage_align: u64,
        role_label: &str,
    ) -> Result<KvRoleSlabs, vram_heap::Error> {
        let max_buf = device.limits().max_buffer_size;
        let layers_per_slab = ((max_buf / layer_kv_bytes.max(1)) as usize).max(1);
        let mut allocs = Vec::with_capacity(n_layers);
        let mut heaps = Vec::new();
        let mut committed = 0u64;
        let mut idx = 0usize;
        while idx < n_layers {
            let count = (n_layers - idx).min(layers_per_slab);
            let slab_cap = layer_kv_bytes * (count as u64);
            let heap = VramHeap::new_in_budget(
                device,
                budget,
                MemoryTier::DeviceLocal,
                slab_cap,
                role_label,
            )?;
            committed += slab_cap;
            for _ in 0..count {
                let a = heap.allocate_static(layer_kv_bytes, storage_align, role_label)?;
                allocs.push(a);
            }
            heaps.push(heap);
            idx += count;
        }
        Ok((allocs, heaps, committed))
    }

    #[allow(clippy::too_many_arguments)]
    fn allocate_kv_state(
        device: &wgpu::Device,
        budget: &Arc<DeviceBudget>,
        storage_align: u64,
        bgl_rope_kv: &wgpu::BindGroupLayout,
        bgl_gqa_attn: &wgpu::BindGroupLayout,
        layers_static: &[GpuLayerStatic],
        qkv_alloc: &VramAllocation,
        attn_out_alloc: &VramAllocation,
        step_alloc: &VramAllocation,
        n_kv_heads: usize,
        head_dim: usize,
        max_seq_len: usize,
    ) -> Result<GpuDynamicState, vram_heap::Error> {
        let kv_dim = n_kv_heads * head_dim;
        // Packed IEEE `f16` KV cache (`2` bytes per element = `kv_dim * 2` bytes per position).
        let layer_kv_bytes = align_up((max_seq_len * kv_dim * 2) as u64, storage_align);
        let n_layers = layers_static.len();

        // Separate `K` and `V` `VramHeap` lanes so `SHADER_ROPE_KV` binds `k_cache` (RW) and
        // `v_cache` (RW) on distinct backing `wgpu::Buffer`s.
        let (k_allocs, mut kv_heaps, k_committed) = Self::allocate_kv_role_slabs(
            device,
            budget,
            n_layers,
            layer_kv_bytes,
            storage_align,
            "gpu_k_cache_f16",
        )?;
        let (v_allocs, v_heaps, v_committed) = Self::allocate_kv_role_slabs(
            device,
            budget,
            n_layers,
            layer_kv_bytes,
            storage_align,
            "gpu_v_cache_f16",
        )?;
        kv_heaps.extend(v_heaps);

        let mut layer_kv = Vec::with_capacity(n_layers);
        for ((ls, k_cache_alloc), v_cache_alloc) in layers_static
            .iter()
            .zip(k_allocs.into_iter())
            .zip(v_allocs.into_iter())
        {
            let rope_kv_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("rope_kv_bg"),
                layout: bgl_rope_kv,
                entries: &[
                    bg_entry(0, qkv_alloc),
                    bg_entry(1, &ls.inv_freq_alloc),
                    bg_entry(2, &k_cache_alloc),
                    bg_entry(3, &v_cache_alloc),
                    bg_entry(4, &ls.rope_params_alloc),
                    bg_entry(5, step_alloc),
                ],
            });

            let gqa_attn_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("gqa_attn_bg"),
                layout: bgl_gqa_attn,
                entries: &[
                    bg_entry(0, qkv_alloc),
                    bg_entry(1, &k_cache_alloc),
                    bg_entry(2, &v_cache_alloc),
                    bg_entry(3, attn_out_alloc),
                    bg_entry(4, &ls.attn_params_alloc),
                    bg_entry(5, step_alloc),
                ],
            });

            layer_kv.push(GpuLayerKvState {
                k_cache_alloc,
                v_cache_alloc,
                rope_kv_bg,
                gqa_attn_bg,
            });
        }

        Ok(GpuDynamicState {
            max_seq_len,
            committed_bytes: k_committed + v_committed,
            layer_kv,
            _kv_heaps: kv_heaps,
        })
    }

    fn ensure_kv_capacity(
        &self,
        dyn_state: &mut GpuDynamicState,
        needed_len: usize,
        keep_len: usize,
        max_cap_hint: usize,
    ) {
        if needed_len <= dyn_state.max_seq_len {
            return;
        }
        let device = &self.ctx.device;
        let queue = &self.ctx.queue;
        let n_layers = self.layers_static.len();
        let n_layers_u64 = n_layers as u64;

        let kv_total_for = |seq: usize| -> u64 {
            2 * n_layers_u64 * align_up((seq * self.kv_dim * 2) as u64, self.storage_align)
        };

        let available_for_kv = self.ctx.budget.remaining() + dyn_state.committed_bytes;
        let mut target_max = needed_len
            .next_power_of_two()
            .max(INITIAL_GPU_MAX_SEQ)
            .min(max_cap_hint.max(needed_len));
        if kv_total_for(target_max) > available_for_kv && kv_total_for(needed_len) <= available_for_kv
        {
            let mut lo = needed_len;
            let mut hi = target_max;
            while lo < hi {
                let mid = lo + (hi - lo).div_ceil(2);
                if kv_total_for(mid) <= available_for_kv {
                    lo = mid;
                } else {
                    hi = mid - 1;
                }
            }
            target_max = lo;
        }

        let copy_bytes = ((keep_len * self.kv_dim * 2) as u64)
            .div_ceil(COPY_BUFFER_ALIGNMENT)
            * COPY_BUFFER_ALIGNMENT;

        // Avoid holding old + new full-size KV caches in VRAM simultaneously (preventing WDDM
        // PCIe shared-memory paging on 8 GiB cards) and avoid `wgpu` 29 `SameSourceDestinationBuffer`
        // by copying the active `[0..keep_len)` prefix into a distinct temporary `VramHeap` lane,
        // waiting for the GPU copy, dropping old KV heaps (returning their reservation to
        // `DeviceBudget`), and then allocating the grown KV heaps.
        let saved_prefix: Option<SavedKvPrefix> =
            if keep_len > 0 && copy_bytes > 0 {
                let slot_bytes = align_up(copy_bytes, COPY_BUFFER_ALIGNMENT.max(16));
                let backup_cap = slot_bytes * 2 * n_layers_u64;
                let backup_heap = match VramHeap::new_in_budget(
                    device,
                    &self.ctx.budget,
                    MemoryTier::DeviceLocal,
                    backup_cap,
                    "kv_prefix_backup",
                ) {
                    Ok(h) => h,
                    Err(vram_heap::Error::BudgetExceeded { .. }) => VramHeap::new(
                        device,
                        MemoryTier::DeviceLocal,
                        backup_cap,
                        "kv_prefix_backup",
                    )
                    .expect("failed to allocate temporary KV prefix backup buffer"),
                    Err(e) => panic!("failed to allocate temporary KV prefix backup heap: {e}"),
                };

                let mut backups = Vec::with_capacity(n_layers);
                let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("kv_prefix_backup"),
                });
                for old_kv in &dyn_state.layer_kv {
                    let kb = backup_heap
                        .allocate_static(slot_bytes, COPY_BUFFER_ALIGNMENT, "kv_k_prefix_tmp")
                        .expect("backup_heap sized for all layer K prefixes");
                    let vb = backup_heap
                        .allocate_static(slot_bytes, COPY_BUFFER_ALIGNMENT, "kv_v_prefix_tmp")
                        .expect("backup_heap sized for all layer V prefixes");
                    enc.copy_buffer_to_buffer(
                        old_kv.k_cache_alloc.buffer(),
                        old_kv.k_cache_alloc.offset(),
                        kb.buffer(),
                        kb.offset(),
                        copy_bytes,
                    );
                    enc.copy_buffer_to_buffer(
                        old_kv.v_cache_alloc.buffer(),
                        old_kv.v_cache_alloc.offset(),
                        vb.buffer(),
                        vb.offset(),
                        copy_bytes,
                    );
                    backups.push((kb, vb));
                }
                queue.submit(Some(enc.finish()));
                poll_device_wait(device);
                Some((backups, backup_heap))
            } else {
                None
            };

        // Release old KV allocations & backing heaps back to `DeviceBudget` after GPU copy completes.
        dyn_state.layer_kv.clear();
        dyn_state._kv_heaps.clear();
        dyn_state.committed_bytes = 0;
        poll_device_wait(device);

        let new_state = Self::allocate_kv_state(
            device,
            &self.ctx.budget,
            self.storage_align,
            &self.bgl_rope_kv,
            &self.bgl_gqa_attn,
            &self.layers_static,
            &self.qkv_alloc,
            &self.attn_out_alloc,
            &self.step_alloc,
            self.n_kv_heads,
            self.head_dim,
            target_max,
        )
        .unwrap_or_else(|e| {
            panic!(
                "insufficient GPU vram-heap budget to grow KV cache to {target_max} tokens: {e}"
            )
        });

        if let Some((backups, backup_heap)) = saved_prefix {
            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("kv_prefix_restore"),
            });
            for ((kb, vb), new_kv) in backups.iter().zip(new_state.layer_kv.iter()) {
                enc.copy_buffer_to_buffer(
                    kb.buffer(),
                    kb.offset(),
                    new_kv.k_cache_alloc.buffer(),
                    new_kv.k_cache_alloc.offset(),
                    copy_bytes,
                );
                enc.copy_buffer_to_buffer(
                    vb.buffer(),
                    vb.offset(),
                    new_kv.v_cache_alloc.buffer(),
                    new_kv.v_cache_alloc.offset(),
                    copy_bytes,
                );
            }
            queue.submit(Some(enc.finish()));
            poll_device_wait(device);
            drop(backups);
            drop(backup_heap);
            poll_device_wait(device);
        }

        *dyn_state = new_state;
    }

    /// Execute a cached forward pass entirely on GPU.
    ///
    /// When `last_only == true`, computes KV cache updates for every token in `tokens`
    /// while projecting vocabulary logits only for the final token.
    pub fn forward_cached(
        &self,
        embedding: &EmbeddingTable,
        tokens: &[u32],
        cache: &mut ModelKvCache,
        last_only: bool,
    ) -> Vec<f32> {
        self.forward_cached_with_progress(embedding, tokens, cache, last_only, None)
    }

    /// Execute a cached GPU forward pass while invoking an optional `(completed_tokens, total_tokens)`
    /// progress callback periodically during multi-chunk prompt prefills (e.g. for SSE keepalives).
    pub fn forward_cached_with_progress(
        &self,
        embedding: &EmbeddingTable,
        tokens: &[u32],
        cache: &mut ModelKvCache,
        last_only: bool,
        on_progress: Option<&mut dyn FnMut(usize, usize)>,
    ) -> Vec<f32> {
        let start_pos = cache.seq_len();
        let max_cap = cache.max_seq_len();
        let total_needed = start_pos + tokens.len();
        assert!(
            total_needed <= max_cap,
            "KV cache overflow: {} + {} > {}",
            start_pos,
            tokens.len(),
            max_cap
        );
        let logits = self.run_sequence(
            embedding,
            tokens,
            start_pos,
            max_cap,
            last_only,
            on_progress,
        );
        cache.advance_gpu_seq_len(tokens.len());
        logits
    }

    /// Execute a stateless (non-cached) forward pass entirely on GPU.
    pub fn forward_stateless(
        &self,
        embedding: &EmbeddingTable,
        tokens: &[u32],
        start_pos: usize,
        last_only: bool,
    ) -> Vec<f32> {
        // Note: For non-zero start_pos without prior KV cache (synthetic start_pos test),
        // positions 0..start_pos have zeroed KV entries; attend only across the sequence
        // if start_pos == 0. When start_pos > 0, CPU path is used by caller so RoPE
        // relative-offset semantics match non-cached `forward(tokens, start_pos)`.
        debug_assert_eq!(start_pos, 0);
        self.run_sequence(embedding, tokens, 0, tokens.len(), last_only, None)
    }

    fn run_sequence(
        &self,
        embedding: &EmbeddingTable,
        tokens: &[u32],
        initial_pos: usize,
        max_cap_hint: usize,
        last_only: bool,
        mut on_progress: Option<&mut dyn FnMut(usize, usize)>,
    ) -> Vec<f32> {
        let seq_len = tokens.len();
        assert!(seq_len > 0);

        let mut dyn_state = self.dynamic.lock().unwrap();
        self.ensure_kv_capacity(
            &mut dyn_state,
            initial_pos + seq_len,
            initial_pos,
            max_cap_hint,
        );

        let mut all_logits = if last_only {
            Vec::new()
        } else {
            Vec::with_capacity(seq_len * self.vocab_size)
        };

        let mut emb_staging = vec![0.0f32; seq_len.min(MAX_GPU_BATCH) * self.embed_dim];
        let mut offset = 0usize;
        let mut chunk_idx = 0usize;

        while offset < seq_len {
            let chunk_len = (seq_len - offset).min(MAX_GPU_BATCH);
            let is_final_chunk = offset + chunk_len == seq_len;
            let emit_logits = !last_only || is_final_chunk;
            let emit_last_only = last_only && is_final_chunk;

            // Gather token embeddings on CPU as f32 activations (`chunk_len * embed_dim` floats — 10 KB for decode!)
            let active_floats = chunk_len * self.embed_dim;
            for (slot, &tok) in tokens[offset..offset + chunk_len].iter().enumerate() {
                let t = tok as usize;
                assert!(
                    t < self.vocab_size,
                    "token ID {tok} out of range (vocab_size={})",
                    self.vocab_size
                );
                embedding.write_row_f32(
                    t,
                    &mut emb_staging[slot * self.embed_dim..(slot + 1) * self.embed_dim],
                );
            }

            let chunk_logits = self.dispatch_chunk(
                &dyn_state,
                &emb_staging[..active_floats],
                initial_pos + offset,
                chunk_len,
                emit_logits,
                emit_last_only,
            );

            if emit_last_only {
                return chunk_logits;
            }
            if emit_logits {
                all_logits.extend_from_slice(&chunk_logits);
            } else {
                chunk_idx += 1;
                // Synchronize every 4 chunks (256 tokens) on long prefills so Windows WDDM never
                // accumulates multi-second command queues (avoiding 2s TDR resets) and SSE clients
                // can receive `: keepalive` heartbeats cleanly.
                if chunk_idx.is_multiple_of(4) {
                    poll_device_wait(&self.ctx.device);
                    if let Some(ref mut cb) = on_progress {
                        cb(offset + chunk_len, seq_len);
                    }
                }
            }

            offset += chunk_len;
        }

        all_logits
    }

    fn dispatch_chunk(
        &self,
        dyn_state: &GpuDynamicState,
        emb_slice: &[f32],
        start_pos: usize,
        batch_size: usize,
        emit_logits: bool,
        last_only: bool,
    ) -> Vec<f32> {
        let device = &self.ctx.device;
        let queue = &self.ctx.queue;

        let active_out_tokens = if !emit_logits {
            0usize
        } else if last_only {
            1usize
        } else {
            batch_size
        };

        let step = StepParams {
            start_pos: start_pos as u32,
            batch_size: batch_size as u32,
            last_token_offset: (batch_size - 1) as u32,
            active_out_tokens: active_out_tokens as u32,
        };

        write_alloc_padded4(&self.hidden_alloc, queue, slice_as_bytes(emb_slice));
        write_alloc_padded4(&self.step_alloc, queue, as_bytes(&step));

        let b_u32 = batch_size as u32;
        let is_decode = batch_size == 1;
        let matmul_pipe = if is_decode {
            &self.pipe_matvec
        } else {
            &self.pipe_matmul
        };
        let batch_tiles = if is_decode {
            1u32
        } else {
            batch_size.div_ceil(8) as u32
        };
        let rows_per_wg = if is_decode { 8usize } else { 4usize };
        let qkv_wg = (self.q_dim + 2 * self.kv_dim).div_ceil(rows_per_wg) as u32;
        let embed_wg = self.embed_dim.div_ceil(rows_per_wg) as u32;
        let gate_up_wg = (2 * self.intermediate).div_ceil(rows_per_wg) as u32;
        let rope_pairs = batch_size * self.n_heads * (self.head_dim / 2);
        let rope_wg = rope_pairs.div_ceil(64) as u32;
        let act_wg = (batch_size * self.intermediate).div_ceil(256) as u32;

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("gpu_transformer_step"),
        });

        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("gpu_transformer_pass"),
                timestamp_writes: None,
            });

            for (ls, lkv) in self.layers_static.iter().zip(dyn_state.layer_kv.iter()) {
                // 1. Pre-attention RMSNorm + i8 Quantize
                pass.set_pipeline(&self.pipe_norm_quant);
                pass.set_bind_group(0, &ls.attn_norm_bg, &[]);
                pass.dispatch_workgroups(b_u32, 1, 1);

                // 2. Fused Q+K+V ternary projections, sharing activation reads
                pass.set_pipeline(matmul_pipe);
                pass.set_bind_group(0, &ls.qkv_bg, &[]);
                pass.dispatch_workgroups(qkv_wg, batch_tiles, 1);

                // 2b. Optional per-head QK-Norm before RoPE (Qwen3)
                if let Some(ref qk_bg) = ls.qk_norm_bg {
                    pass.set_pipeline(&self.pipe_qk_norm);
                    pass.set_bind_group(0, qk_bg, &[]);
                    pass.dispatch_workgroups(ls.n_heads + ls.n_kv_heads, b_u32, 1);
                }

                // 3. RoPE on Q & K + append K/V directly to VRAM KV cache
                pass.set_pipeline(&self.pipe_rope_kv);
                pass.set_bind_group(0, &lkv.rope_kv_bg, &[]);
                pass.dispatch_workgroups(rope_wg, 1, 1);

                // 4. Causal GQA Attention
                pass.set_pipeline(&self.pipe_gqa_attn);
                pass.set_bind_group(0, &lkv.gqa_attn_bg, &[]);
                pass.dispatch_workgroups(ls.n_heads, b_u32, 1);

                // 5. Optional o_sub_norm + i8 Quantize -> O projection + residual add
                pass.set_pipeline(&self.pipe_norm_quant);
                pass.set_bind_group(0, &ls.o_prep_bg, &[]);
                pass.dispatch_workgroups(b_u32, 1, 1);

                pass.set_pipeline(matmul_pipe);
                pass.set_bind_group(0, &ls.o_bg, &[]);
                pass.dispatch_workgroups(embed_wg, batch_tiles, 1);

                // 6. Pre-FFN RMSNorm + i8 Quantize
                pass.set_pipeline(&self.pipe_norm_quant);
                pass.set_bind_group(0, &ls.ffn_norm_bg, &[]);
                pass.dispatch_workgroups(b_u32, 1, 1);

                // 7. Fused Gate+Up projections + gated activation (ReLU² / SiLU)
                pass.set_pipeline(matmul_pipe);
                pass.set_bind_group(0, &ls.gate_up_bg, &[]);
                pass.dispatch_workgroups(gate_up_wg, batch_tiles, 1);

                pass.set_pipeline(&self.pipe_gated_act);
                pass.set_bind_group(0, &ls.act_bg, &[]);
                pass.dispatch_workgroups(act_wg, 1, 1);

                // 8. Optional ffn_sub_norm + i8 Quantize -> Down projection + residual add
                pass.set_pipeline(&self.pipe_norm_quant);
                pass.set_bind_group(0, &ls.down_prep_bg, &[]);
                pass.dispatch_workgroups(b_u32, 1, 1);

                pass.set_pipeline(matmul_pipe);
                pass.set_bind_group(0, &ls.down_bg, &[]);
                pass.dispatch_workgroups(embed_wg, batch_tiles, 1);
            }

            // 9. Final RMSNorm + Output Vocabulary Projection (only when emitting logits)
            if emit_logits {
                let out_tok_u32 = active_out_tokens as u32;
                match &self.output_head {
                    GpuOutputHead::F16Chunks {
                        final_norm_all_bg,
                        final_norm_last_bg,
                        chunks,
                    } => {
                        pass.set_pipeline(&self.pipe_norm_quant);
                        if last_only {
                            pass.set_bind_group(0, final_norm_last_bg, &[]);
                            pass.dispatch_workgroups(1, 1, 1);
                        } else {
                            pass.set_bind_group(0, final_norm_all_bg, &[]);
                            pass.dispatch_workgroups(b_u32, 1, 1);
                        }

                        pass.set_pipeline(&self.pipe_f16_out);
                        for &(chunk_rows, ref bg) in chunks {
                            pass.set_bind_group(0, bg, &[]);
                            pass.dispatch_workgroups(chunk_rows.div_ceil(8), out_tok_u32, 1);
                        }
                    }
                    GpuOutputHead::TernaryChunks {
                        final_norm_quant_all_bg,
                        final_norm_quant_last_bg,
                        chunks,
                    } => {
                        pass.set_pipeline(&self.pipe_norm_quant);
                        if last_only {
                            pass.set_bind_group(0, final_norm_quant_last_bg, &[]);
                            pass.dispatch_workgroups(1, 1, 1);
                        } else {
                            pass.set_bind_group(0, final_norm_quant_all_bg, &[]);
                            pass.dispatch_workgroups(b_u32, 1, 1);
                        }

                        if last_only || out_tok_u32 == 1 {
                            pass.set_pipeline(&self.pipe_matvec);
                            for &(chunk_rows, ref proj_all_bg, ref proj_last_bg) in chunks {
                                let blk_bg = if last_only { proj_last_bg } else { proj_all_bg };
                                pass.set_bind_group(0, blk_bg, &[]);
                                pass.dispatch_workgroups(chunk_rows.div_ceil(8), 1, 1);
                            }
                        } else {
                            pass.set_pipeline(&self.pipe_matmul);
                            for &(chunk_rows, ref proj_all_bg, _) in chunks {
                                pass.set_bind_group(0, proj_all_bg, &[]);
                                pass.dispatch_workgroups(
                                    chunk_rows.div_ceil(4),
                                    out_tok_u32.div_ceil(8),
                                    1,
                                );
                            }
                        }
                    }
                }
            }
        }

        if !emit_logits {
            queue.submit(Some(encoder.finish()));
            return Vec::new();
        }

        let read_bytes = (active_out_tokens * self.vocab_size * 4) as u64;
        encoder.copy_buffer_to_buffer(
            self.logits_alloc.buffer(),
            self.logits_alloc.offset(),
            self.staging_logits_alloc.buffer(),
            self.staging_logits_alloc.offset(),
            read_bytes,
        );
        queue.submit(Some(encoder.finish()));

        let start = self.staging_logits_alloc.offset();
        let slice = self
            .staging_logits_alloc
            .buffer()
            .slice(start..start + read_bytes);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            tx.send(res).ok();
        });
        poll_device_wait(device);
        rx.recv()
            .expect("GPU logits readback channel closed")
            .expect("GPU logits staging buffer map failed");

        let mapped = slice.get_mapped_range();
        let mut out = vec![0.0f32; active_out_tokens * self.vocab_size];
        // SAFETY: `out` has exact byte size `read_bytes` and native little-endian f32 representation.
        unsafe {
            std::ptr::copy_nonoverlapping(
                mapped.as_ptr(),
                out.as_mut_ptr() as *mut u8,
                read_bytes as usize,
            );
        }
        drop(mapped);
        self.staging_logits_alloc.buffer().unmap();

        out
    }

    fn build_pipeline(
        device: &wgpu::Device,
        entry_point: &str,
        wgsl: &str,
        entries: &[wgpu::BindGroupLayoutEntry],
    ) -> (wgpu::ComputePipeline, wgpu::BindGroupLayout) {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(entry_point),
            source: wgpu::ShaderSource::Wgsl(wgsl.into()),
        });
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some(entry_point),
            entries,
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some(entry_point),
            bind_group_layouts: &[Some(&bgl)],
            ..Default::default()
        });
        let pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(entry_point),
            layout: Some(&layout),
            module: &shader,
            entry_point: Some(entry_point),
            compilation_options: Default::default(),
            cache: None,
        });
        (pipe, bgl)
    }
}

// ---------------------------------------------------------------------------
// wgpu Helper Builders
// ---------------------------------------------------------------------------

fn storage_entry(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn uniform_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn bg_entry(binding: u32, alloc: &VramAllocation) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: alloc.binding(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tensor::{Ternary, TernaryTensor};

    #[test]
    fn fused_packing_preserves_weights_and_sibling_scales() {
        let pack = |salt: u8, scale: f32| {
            let values: Vec<Ternary> = (0..8 * 128)
                .map(|i| match (i as u8 + salt) % 3 {
                    0 => Ternary::Neg,
                    1 => Ternary::Zero,
                    _ => Ternary::Pos,
                })
                .collect();
            BitLinear::new(TernaryTensor::pack(&values, 8, 128), scale)
        };
        let q = pack(0, 0.01);
        let k = pack(1, 0.02);
        let v = pack(2, 0.04);
        let (packed, scales, block_scales, rows) = pack_fused_projections(&[&q, &k, &v]);
        assert!(block_scales.is_none());

        let expected_packed: Vec<u8> = [&q, &k, &v]
            .into_iter()
            .flat_map(|p| p.weights().packed_data().iter().copied())
            .collect();
        assert_eq!(packed, expected_packed);
        assert_eq!(
            scales,
            [0.01; 2]
                .into_iter()
                .chain([0.02; 2])
                .chain([0.04; 2])
                .collect::<Vec<_>>()
        );
        assert_eq!(rows, 24);
    }

    #[test]
    fn gpu_vs_cpu_qwen3_qk_norm_and_block_scaled_pq2_equivalence() {
        use crate::compute::wgpu_backend::WgpuBackend;
        use crate::compute::ComputeBackend;
        use crate::layers::attention::MultiHeadAttention;
        use crate::layers::model::TransformerModel;

        let Some(wgpu_be) = WgpuBackend::try_new() else {
            return;
        };
        let gpu_be: Arc<dyn ComputeBackend> = Arc::new(wgpu_be);
        let cpu_be: Arc<dyn ComputeBackend> = crate::compute::detect_cpu_only();

        // Odd vocab size (131 % 4 == 3) + GQA (4 Q heads, 2 KV heads, head_dim = 64 -> kv_dim = 128)
        let vocab_size = 131usize;
        let embed_dim = 256usize;
        let inter = 256usize;
        let n_heads = 4usize;
        let n_kv_heads = 2usize;
        let head_dim = 64usize;
        let kv_dim = n_kv_heads * head_dim;

        let make_pq2_tensor = |rows: usize, cols: usize, salt: usize| -> TernaryTensor {
            let vals: Vec<Ternary> = (0..rows * cols)
                .map(|i| match (i * 19 + salt) % 3 {
                    0 => Ternary::Neg,
                    1 => Ternary::Zero,
                    _ => Ternary::Pos,
                })
                .collect();
            let n_blocks = (rows * cols) / 128;
            let scales_f16: Vec<u16> = (0..n_blocks)
                .map(|b| f32_to_f16(0.015 + ((b + salt) % 7) as f32 * 0.005))
                .collect();
            TernaryTensor::pack(&vals, rows, cols).with_flat_block_scales_f16(128, scales_f16)
        };

        let build_model = |be: Arc<dyn ComputeBackend>| -> TransformerModel {
            let q =
                BitLinear::with_backend(make_pq2_tensor(embed_dim, embed_dim, 1), 1.0, be.clone());
            let k = BitLinear::with_backend(make_pq2_tensor(kv_dim, embed_dim, 2), 1.0, be.clone());
            let v = BitLinear::with_backend(make_pq2_tensor(kv_dim, embed_dim, 3), 1.0, be.clone());
            let o =
                BitLinear::with_backend(make_pq2_tensor(embed_dim, embed_dim, 4), 1.0, be.clone());

            let mut attn = MultiHeadAttention::with_rope_layout(
                q,
                k,
                v,
                o,
                n_heads,
                n_kv_heads,
                head_dim,
                1_000_000.0,
                RoPELayout::Halved,
            );
            let qn = RmsNorm::new(
                (0..head_dim).map(|i| 0.8 + (i % 9) as f32 * 0.05).collect(),
                1e-6,
            );
            let kn = RmsNorm::new(
                (0..head_dim).map(|i| 1.1 - (i % 7) as f32 * 0.04).collect(),
                1e-6,
            );
            attn.set_qk_norms(Some(qn), Some(kn));

            let gate =
                BitLinear::with_backend(make_pq2_tensor(inter, embed_dim, 5), 1.0, be.clone());
            let up = BitLinear::with_backend(make_pq2_tensor(inter, embed_dim, 6), 1.0, be.clone());
            let down =
                BitLinear::with_backend(make_pq2_tensor(embed_dim, inter, 7), 1.0, be.clone());
            let ffn = crate::layers::swiglu::SwiGLU::new(gate, up, down);

            let block = TransformerBlock::new(
                RmsNorm::new(vec![1.05; embed_dim], 1e-6),
                attn,
                RmsNorm::new(vec![0.95; embed_dim], 1e-6),
                ffn,
            );

            let emb = EmbeddingTable::from_ternary(make_pq2_tensor(vocab_size, embed_dim, 8), 1.0);
            let out_head =
                BitLinear::with_backend(make_pq2_tensor(vocab_size, embed_dim, 9), 1.0, be.clone());
            TransformerModel::with_embedding_table(
                emb,
                vec![block],
                RmsNorm::new(vec![1.0; embed_dim], 1e-6),
                OutputProjection::Linear(out_head),
            )
        };

        let gpu_model = build_model(gpu_be);
        let cpu_model = build_model(cpu_be);
        assert!(
            gpu_model.is_gpu_resident(),
            "expected GpuModelRunner to engage on Qwen3 QK-Norm + PQ2_0 model"
        );
        assert!(!cpu_model.is_gpu_resident());

        let mut gpu_cache = gpu_model.create_kv_cache(32);
        let mut cpu_cache = cpu_model.create_kv_cache(32);

        let prefill_gpu = gpu_model.forward_cached_last(&[3, 17, 42, 99], &mut gpu_cache);
        let prefill_cpu = cpu_model.forward_cached_last(&[3, 17, 42, 99], &mut cpu_cache);
        assert_eq!(prefill_gpu.len(), vocab_size);
        for i in 0..vocab_size {
            let diff = (prefill_gpu[i] - prefill_cpu[i]).abs();
            assert!(
                diff < 1e-3,
                "prefill logit[{i}] GPU ({}) vs CPU ({}) diff = {diff}",
                prefill_gpu[i],
                prefill_cpu[i]
            );
        }

        let decode_gpu = gpu_model.forward_cached_last(&[12], &mut gpu_cache);
        let decode_cpu = cpu_model.forward_cached_last(&[12], &mut cpu_cache);
        for i in 0..vocab_size {
            let diff = (decode_gpu[i] - decode_cpu[i]).abs();
            assert!(
                diff < 1e-3,
                "decode logit[{i}] GPU ({}) vs CPU ({}) diff = {diff}",
                decode_gpu[i],
                decode_cpu[i]
            );
        }
    }

    #[test]
    fn gpu_vs_cpu_long_context_yarn_online_softmax_and_kv_resize_equivalence() {
        use crate::compute::wgpu_backend::WgpuBackend;
        use crate::compute::ComputeBackend;
        use crate::layers::attention::MultiHeadAttention;
        use crate::layers::model::TransformerModel;
        use crate::layers::rope::RoPE;

        let Some(wgpu_be) = WgpuBackend::try_new() else {
            return;
        };
        let gpu_be: Arc<dyn ComputeBackend> = Arc::new(wgpu_be);
        let cpu_be: Arc<dyn ComputeBackend> = crate::compute::detect_cpu_only();

        let vocab_size = 132usize;
        let embed_dim = 128usize;
        let inter = 128usize;
        let n_heads = 2usize;
        let n_kv_heads = 2usize;
        let head_dim = 64usize;

        let make_w = |rows: usize, cols: usize, salt: usize| -> BitLinear {
            let vals: Vec<Ternary> = (0..rows * cols)
                .map(|i| match (i * 29 + salt) % 3 {
                    0 => Ternary::Neg,
                    1 => Ternary::Zero,
                    _ => Ternary::Pos,
                })
                .collect();
            BitLinear::new(TernaryTensor::pack(&vals, rows, cols), 0.025)
        };

        let build_model = |be: Arc<dyn ComputeBackend>| -> TransformerModel {
            let mut q = make_w(embed_dim, embed_dim, 1);
            let mut k = make_w(embed_dim, embed_dim, 2);
            let mut v = make_w(embed_dim, embed_dim, 3);
            let mut o = make_w(embed_dim, embed_dim, 4);
            q.set_backend(be.clone());
            k.set_backend(be.clone());
            v.set_backend(be.clone());
            o.set_backend(be.clone());

            let mut attn = MultiHeadAttention::with_rope_layout(
                q,
                k,
                v,
                o,
                n_heads,
                n_kv_heads,
                head_dim,
                1_000_000.0,
                RoPELayout::Halved,
            );
            attn.set_rope(RoPE::with_yarn(
                head_dim,
                1_000_000.0,
                RoPELayout::Halved,
                4.0,
                512,
                32.0,
                1.0,
                1.0,
            ));

            let mut gate = make_w(inter, embed_dim, 5);
            let mut up = make_w(inter, embed_dim, 6);
            let mut down = make_w(embed_dim, inter, 7);
            gate.set_backend(be.clone());
            up.set_backend(be.clone());
            down.set_backend(be.clone());
            let ffn = crate::layers::swiglu::SwiGLU::new(gate, up, down);

            let block = TransformerBlock::new(
                RmsNorm::new(vec![1.0; embed_dim], 1e-6),
                attn,
                RmsNorm::new(vec![1.0; embed_dim], 1e-6),
                ffn,
            );

            let emb_f16: Vec<u16> = (0..vocab_size * embed_dim)
                .map(|i| f32_to_f16((((i * 11 + 3) % 89) as f32 - 44.0) * 0.01))
                .collect();
            let emb = EmbeddingTable::from_f16(emb_f16, vocab_size, embed_dim);
            TransformerModel::with_embedding_table(
                emb,
                vec![block],
                RmsNorm::new(vec![1.0; embed_dim], 1e-6),
                OutputProjection::TiedEmbedding,
            )
        };

        let gpu_model = build_model(gpu_be);
        let cpu_model = build_model(cpu_be);
        assert!(gpu_model.is_gpu_resident());

        // GPU `ModelKvCache` allocates 0 bytes of unused host `Vec<f32>` buffers!
        let mut gpu_cache = gpu_model.create_kv_cache(2304);
        assert_eq!(gpu_cache.memory_bytes(), 0);
        let mut cpu_cache = cpu_model.create_kv_cache(2304);

        // Step 1: Prefill 300 tokens (> 256 -> multiple 32-key Online-Softmax tiles + chunk sync)
        let turn1: Vec<u32> = (0..300)
            .map(|i| ((i * 7 + 3) % vocab_size) as u32)
            .collect();
        let mut progress_calls = 0usize;
        let mut cb = |_done: usize, _tot: usize| progress_calls += 1;
        let g1 = gpu_model.forward_cached_last_with_progress(&turn1, &mut gpu_cache, Some(&mut cb));
        let c1 = cpu_model.forward_cached_last(&turn1, &mut cpu_cache);
        assert_eq!(progress_calls, 1, "expected 1 progress sync at 256 tokens");
        for i in 0..vocab_size {
            let diff = (g1[i] - c1[i]).abs();
            assert!(diff < 2e-3, "300-tok YaRN prefill diff[{i}] = {diff}");
        }

        // Step 2: Append 1850 more tokens (total 2150 > INITIAL_GPU_MAX_SEQ = 2048), exercising
        // zero-overlap `ensure_kv_capacity` prefix backup/restore (`keep_len = 300`)!
        let turn2: Vec<u32> = (0..1850)
            .map(|i| ((i * 13 + 19) % vocab_size) as u32)
            .collect();
        let g2 = gpu_model.forward_cached_last(&turn2, &mut gpu_cache);
        let c2 = cpu_model.forward_cached_last(&turn2, &mut cpu_cache);
        for i in 0..vocab_size {
            let diff = (g2[i] - c2[i]).abs();
            assert!(diff < 2e-3, "2150-tok KV-resize prefill diff[{i}] = {diff}");
        }
    }

    #[test]
    fn vram_heap_budget_accounting_reclaim_and_budget_exceeded_handling() {
        use crate::compute::wgpu_backend::WgpuBackend;
        use crate::compute::ComputeBackend;
        use crate::layers::attention::MultiHeadAttention;
        use crate::layers::model::TransformerModel;

        let Some(ctx) = WgpuContext::global() else {
            return;
        };
        let Some(wgpu_be) = WgpuBackend::try_new() else {
            return;
        };
        let gpu_be: Arc<dyn ComputeBackend> = Arc::new(wgpu_be);

        let vocab_size = 128usize;
        let embed_dim = 128usize;
        let inter = 128usize;
        let n_heads = 2usize;
        let n_kv_heads = 2usize;
        let head_dim = 64usize;

        let make_w = |rows: usize, cols: usize, salt: usize| -> BitLinear {
            let vals: Vec<Ternary> = (0..rows * cols)
                .map(|i| match (i * 17 + salt) % 3 {
                    0 => Ternary::Neg,
                    1 => Ternary::Zero,
                    _ => Ternary::Pos,
                })
                .collect();
            BitLinear::with_backend(TernaryTensor::pack(&vals, rows, cols), 0.02, gpu_be.clone())
        };

        let build_parts = || {
            let attn = MultiHeadAttention::with_rope_layout(
                make_w(embed_dim, embed_dim, 1),
                make_w(embed_dim, embed_dim, 2),
                make_w(embed_dim, embed_dim, 3),
                make_w(embed_dim, embed_dim, 4),
                n_heads,
                n_kv_heads,
                head_dim,
                10_000.0,
                RoPELayout::Interleaved,
            );
            let ffn = crate::layers::swiglu::SwiGLU::new(
                make_w(inter, embed_dim, 5),
                make_w(inter, embed_dim, 6),
                make_w(embed_dim, inter, 7),
            );
            let block = TransformerBlock::new(
                RmsNorm::new(vec![1.0; embed_dim], 1e-5),
                attn,
                RmsNorm::new(vec![1.0; embed_dim], 1e-5),
                ffn,
            );
            let emb_f16: Vec<u16> = (0..vocab_size * embed_dim)
                .map(|i| f32_to_f16(((i % 31) as f32 - 15.0) * 0.01))
                .collect();
            let emb = EmbeddingTable::from_f16(emb_f16, vocab_size, embed_dim);
            let norm = RmsNorm::new(vec![1.0; embed_dim], 1e-5);
            (emb, vec![block], norm)
        };

        // 1. Live `DeviceBudget` tracks exact `VramHeap` commitment and reclaims 100% on drop
        let baseline_committed = ctx.budget.committed();
        {
            let (emb, blocks, norm) = build_parts();
            let runner = match GpuModelRunner::try_init(
                &emb,
                &blocks,
                &norm,
                &OutputProjection::TiedEmbedding,
                vocab_size,
                embed_dim,
            ) {
                GpuInitOutcome::Ready(r) => *r,
                _ => panic!("expected GpuModelRunner::try_init to succeed under global budget"),
            };
            let runner_bytes = runner.vram_committed_bytes();
            assert!(runner_bytes > 0);
            assert!(
                runner.vram_lane_count() >= 10,
                "expected distinct workspace, uniform, weight, readback, and K/V VramHeap lanes"
            );
            assert_eq!(ctx.budget.committed(), baseline_committed + runner_bytes);

            let mut cache = ModelKvCache::new_unallocated(1, n_kv_heads, head_dim, 4096);
            let logits = runner.forward_cached(&emb, &[1, 2, 3, 4], &mut cache, true);
            assert_eq!(logits.len(), vocab_size);
        }
        assert_eq!(
            ctx.budget.committed(),
            baseline_committed,
            "dropping GpuModelRunner must return 100% of reserved VramHeap bytes to DeviceBudget"
        );

        // 2. Undersized `DeviceBudget` fails cleanly with `BudgetExceeded` and releases partial lanes
        let tiny_budget = DeviceBudget::explicit(64 * 1024); // 64 KiB < workspace + weights + KV
        let (emb, blocks, norm) = build_parts();
        let constrained_ctx = Arc::new(WgpuContext {
            device: ctx.device.clone(),
            queue: ctx.queue.clone(),
            profile: ctx.profile.clone(),
            budget: tiny_budget.clone(),
            adapter_name: ctx.adapter_name.clone(),
            is_discrete: ctx.is_discrete,
        });
        let res = GpuModelRunner::try_init_on_context(
            constrained_ctx,
            &emb,
            &blocks,
            &norm,
            &OutputProjection::TiedEmbedding,
            vocab_size,
            embed_dim,
            n_heads,
            n_kv_heads,
            head_dim,
            n_heads * head_dim,
            n_kv_heads * head_dim,
            inter,
        );
        assert!(
            matches!(res, Err(vram_heap::Error::BudgetExceeded { .. })),
            "expected Error::BudgetExceeded on undersized DeviceBudget"
        );
        assert_eq!(
            tiny_budget.committed(),
            0,
            "partial VramHeap allocations must unwind to 0 committed bytes on failure"
        );

        // 3. Full `TransformerModel` still runs cleanly
        let (emb2, blocks2, norm2) = build_parts();
        let model = TransformerModel::with_embedding_table(
            emb2,
            blocks2,
            norm2,
            OutputProjection::TiedEmbedding,
        );
        assert!(model.is_gpu_resident());
    }
}
