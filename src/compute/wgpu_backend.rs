//! wgpu compute backend — VRAM-cached, warp-coalesced WGSL ternary matvec.
//!
//! Features:
//! - Shared process-wide `WgpuContext` initialized once using `wgpu::Backends::PRIMARY`
//!   and full `adapter.limits()` (supporting multi-hundred-MB storage buffers).
//! - Automatic **VRAM weight caching** keyed by `TernaryTensor::id()`, eliminating
//!   repeated PCIe uploads and buffer allocations across calls.
//! - Persistent reusable GPU activation, output, staging, and uniform buffers.
//! - **8-rows-per-workgroup warp-coalesced WGSL kernel** for `Interleaved128` matrices:
//!   each warp (32 threads) streams 128 contiguous bytes (512 ternary weights = 16 per
//!   `u32`) per iteration with branchless `(code - 1)` arithmetic and `extractBits`.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

use super::ComputeBackend;
use crate::tensor::TernaryTensor;

/// WGSL compute shader supporting both fast 8-row/WG warp-coalesced `Interleaved128`
/// matrices and arbitrary non-aligned sequential matrices.
const SHADER_SOURCE: &str = r#"
struct Params {
    rows: u32,
    cols: u32,
    interleaved: u32,
    _pad: u32,
}

@group(0) @binding(0) var<storage, read> weights: array<u32>;
@group(0) @binding(1) var<storage, read> activations: array<u32>;
@group(0) @binding(2) var<storage, read_write> output: array<i32>;
@group(0) @binding(3) var<uniform> params: Params;

const WG_SIZE: u32 = 256u;
var<workgroup> shared_acc: array<i32, 256>;

fn dot16_interleaved(w_u32: u32, a0_u32: u32, a1_u32: u32, a2_u32: u32, a3_u32: u32) -> i32 {
    let a0 = bitcast<i32>(a0_u32);
    let a1 = bitcast<i32>(a1_u32);
    let a2 = bitcast<i32>(a2_u32);
    let a3 = bitcast<i32>(a3_u32);

    var s: i32 = 0;
    // Byte 0 (lane + 0)
    s += (i32((w_u32 >> 6u) & 3u) - 1) * extractBits(a0, 0u, 8u);
    s += (i32((w_u32 >> 4u) & 3u) - 1) * extractBits(a1, 0u, 8u);
    s += (i32((w_u32 >> 2u) & 3u) - 1) * extractBits(a2, 0u, 8u);
    s += (i32((w_u32 >> 0u) & 3u) - 1) * extractBits(a3, 0u, 8u);
    // Byte 1 (lane + 1)
    s += (i32((w_u32 >> 14u) & 3u) - 1) * extractBits(a0, 8u, 8u);
    s += (i32((w_u32 >> 12u) & 3u) - 1) * extractBits(a1, 8u, 8u);
    s += (i32((w_u32 >> 10u) & 3u) - 1) * extractBits(a2, 8u, 8u);
    s += (i32((w_u32 >> 8u)  & 3u) - 1) * extractBits(a3, 8u, 8u);
    // Byte 2 (lane + 2)
    s += (i32((w_u32 >> 22u) & 3u) - 1) * extractBits(a0, 16u, 8u);
    s += (i32((w_u32 >> 20u) & 3u) - 1) * extractBits(a1, 16u, 8u);
    s += (i32((w_u32 >> 18u) & 3u) - 1) * extractBits(a2, 16u, 8u);
    s += (i32((w_u32 >> 16u) & 3u) - 1) * extractBits(a3, 16u, 8u);
    // Byte 3 (lane + 3)
    s += (i32((w_u32 >> 30u) & 3u) - 1) * extractBits(a0, 24u, 8u);
    s += (i32((w_u32 >> 28u) & 3u) - 1) * extractBits(a1, 24u, 8u);
    s += (i32((w_u32 >> 26u) & 3u) - 1) * extractBits(a2, 24u, 8u);
    s += (i32((w_u32 >> 24u) & 3u) - 1) * extractBits(a3, 24u, 8u);
    return s;
}

@compute @workgroup_size(256)
fn ternary_matvec_interleaved(
    @builtin(local_invocation_index) lid: u32,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let warp_id = lid / 32u;
    let lane_id = lid % 32u;
    let row = wid.x * 8u + warp_id;
    let valid_row = row < params.rows;
    let row_u32s = params.cols / 16u;

    var acc: i32 = 0;
    if (valid_row) {
        let w_row_base = row * row_u32s;
        var u_col = lane_id;
        while (u_col < row_u32s) {
            let w_u32 = weights[w_row_base + u_col];
            let blk = u_col >> 3u;
            let u_in_blk = u_col & 7u;
            let act_off = blk * 32u + u_in_blk;
            acc += dot16_interleaved(
                w_u32,
                activations[act_off],
                activations[act_off + 8u],
                activations[act_off + 16u],
                activations[act_off + 24u],
            );
            u_col += 32u;
        }
    }

    shared_acc[lid] = acc;
    workgroupBarrier();

    if (lane_id < 16u) { shared_acc[lid] += shared_acc[lid + 16u]; }
    workgroupBarrier();
    if (lane_id < 8u)  { shared_acc[lid] += shared_acc[lid + 8u]; }
    workgroupBarrier();
    if (lane_id < 4u)  { shared_acc[lid] += shared_acc[lid + 4u]; }
    workgroupBarrier();
    if (lane_id < 2u)  { shared_acc[lid] += shared_acc[lid + 2u]; }
    workgroupBarrier();
    if (lane_id < 1u)  { shared_acc[lid] += shared_acc[lid + 1u]; }
    workgroupBarrier();

    if (lane_id == 0u && valid_row) {
        output[row] = shared_acc[lid];
    }
}

@compute @workgroup_size(256)
fn ternary_matvec_sequential(
    @builtin(local_invocation_index) lid: u32,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let row = wid.x;
    let valid_row = row < params.rows;
    let cols = params.cols;
    var acc: i32 = 0;

    if (valid_row) {
        var col = lid;
        while (col < cols) {
            let flat = row * cols + col;
            let w_byte_idx = flat / 4u;
            let w_bit_shift = (flat % 4u) * 2u;
            let w_u32 = weights[w_byte_idx / 4u];
            let w_byte = (w_u32 >> ((w_byte_idx % 4u) * 8u)) & 0xFFu;
            let w_bits = (w_byte >> w_bit_shift) & 3u;

            let act_i32 = bitcast<i32>(activations[col / 4u]);
            let act_val = extractBits(act_i32, (col % 4u) * 8u, 8u);

            if (w_bits == 0u) {
                acc -= act_val;
            } else if (w_bits == 2u) {
                acc += act_val;
            }
            col += WG_SIZE;
        }
    }

    shared_acc[lid] = acc;
    workgroupBarrier();

    for (var s = WG_SIZE / 2u; s > 0u; s /= 2u) {
        if (lid < s) {
            shared_acc[lid] += shared_acc[lid + s];
        }
        workgroupBarrier();
    }

    if (lid == 0u && valid_row) {
        output[row] = shared_acc[0];
    }
}
"#;

/// Shared process-wide wgpu device & queue so backends and `GpuModelRunner` share one device.
pub struct WgpuContext {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub adapter_name: String,
    pub is_discrete: bool,
}

impl WgpuContext {
    /// Get or initialize the global high-performance `WgpuContext`.
    pub fn global() -> Option<Arc<Self>> {
        static CTX: OnceLock<Option<Arc<WgpuContext>>> = OnceLock::new();
        CTX.get_or_init(Self::init).clone()
    }

    fn init() -> Option<Arc<Self>> {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends: wgpu::Backends::PRIMARY,
            ..Default::default()
        });

        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
        }))?;

        let info = adapter.get_info();
        let is_discrete = info.device_type == wgpu::DeviceType::DiscreteGpu;
        tracing::info!(
            name = %info.name,
            backend = ?info.backend,
            device_type = ?info.device_type,
            "wgpu adapter selected"
        );

        // Request adapter's full storage & buffer size limits so large vocab/KV buffers succeed
        let adapter_limits = adapter.limits();
        let required_limits = wgpu::Limits {
            max_buffer_size: adapter_limits.max_buffer_size,
            max_storage_buffer_binding_size: adapter_limits.max_storage_buffer_binding_size,
            max_storage_buffers_per_shader_stage: adapter_limits
                .max_storage_buffers_per_shader_stage,
            max_compute_workgroup_storage_size: adapter_limits.max_compute_workgroup_storage_size,
            ..wgpu::Limits::default()
        };

        let (device, queue) = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("ternary-rs"),
                required_features: wgpu::Features::empty(),
                required_limits,
                memory_hints: wgpu::MemoryHints::Performance,
            },
            None,
        ))
        .ok()?;

        Some(Arc::new(Self {
            device,
            queue,
            adapter_name: info.name,
            is_discrete,
        }))
    }
}

struct ReusableScratch {
    act_buf: wgpu::Buffer,
    act_cap: u64,
    out_buf: wgpu::Buffer,
    out_cap: u64,
    staging_buf: wgpu::Buffer,
    staging_cap: u64,
    params_buf: wgpu::Buffer,
}

#[repr(C)]
#[derive(Copy, Clone)]
struct Params {
    rows: u32,
    cols: u32,
    interleaved: u32,
    _pad: u32,
}

impl Params {
    fn as_bytes(&self) -> &[u8] {
        let ptr = self as *const Self as *const u8;
        // SAFETY: Params is repr(C) with 4 plain u32 fields and no padding.
        unsafe { std::slice::from_raw_parts(ptr, std::mem::size_of::<Self>()) }
    }
}

/// GPU compute backend using wgpu with automatic VRAM weight caching.
pub struct WgpuBackend {
    ctx: Arc<WgpuContext>,
    pipeline_interleaved: wgpu::ComputePipeline,
    pipeline_sequential: wgpu::ComputePipeline,
    bind_group_layout: wgpu::BindGroupLayout,
    weight_cache: Mutex<HashMap<u64, Arc<wgpu::Buffer>>>,
    scratch: Mutex<ReusableScratch>,
}

impl std::fmt::Debug for WgpuBackend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "WgpuBackend({})", self.ctx.adapter_name)
    }
}

impl WgpuBackend {
    /// Try to create a wgpu backend (shares the global `WgpuContext`).
    pub fn try_new() -> Option<Self> {
        let ctx = WgpuContext::global()?;
        let device = &ctx.device;

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("ternary_matvec"),
            source: wgpu::ShaderSource::Wgsl(SHADER_SOURCE.into()),
        });

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("ternary_matvec_layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("ternary_matvec_pipeline_layout"),
            bind_group_layouts: &[&bind_group_layout],
            push_constant_ranges: &[],
        });

        let pipeline_interleaved =
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("ternary_matvec_interleaved"),
                layout: Some(&pipeline_layout),
                module: &shader,
                entry_point: Some("ternary_matvec_interleaved"),
                compilation_options: Default::default(),
                cache: None,
            });

        let pipeline_sequential =
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("ternary_matvec_sequential"),
                layout: Some(&pipeline_layout),
                module: &shader,
                entry_point: Some("ternary_matvec_sequential"),
                compilation_options: Default::default(),
                cache: None,
            });

        let init_act_cap = 16 * 1024u64;
        let init_out_cap = 64 * 1024u64;
        let scratch = ReusableScratch {
            act_buf: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("wgpu_act_scratch"),
                size: init_act_cap,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            act_cap: init_act_cap,
            out_buf: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("wgpu_out_scratch"),
                size: init_out_cap,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            }),
            out_cap: init_out_cap,
            staging_buf: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("wgpu_staging_scratch"),
                size: init_out_cap,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            staging_cap: init_out_cap,
            params_buf: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("wgpu_params_scratch"),
                size: std::mem::size_of::<Params>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
        };

        Some(Self {
            ctx,
            pipeline_interleaved,
            pipeline_sequential,
            bind_group_layout,
            weight_cache: Mutex::new(HashMap::new()),
            scratch: Mutex::new(scratch),
        })
    }

    /// Returns `Some(WgpuBackend)` only if the selected adapter is a discrete GPU.
    pub fn try_new_discrete() -> Option<Self> {
        let ctx = WgpuContext::global()?;
        if !ctx.is_discrete {
            return None;
        }
        Self::try_new()
    }

    /// Shared underlying `WgpuContext`.
    pub fn context(&self) -> &Arc<WgpuContext> {
        &self.ctx
    }

    /// Fetch or upload a weight tensor's VRAM buffer (cached permanently by `weights.id()`).
    fn get_or_upload_weights(&self, weights: &TernaryTensor) -> Arc<wgpu::Buffer> {
        let id = weights.id();
        if let Some(buf) = self.weight_cache.lock().unwrap().get(&id).cloned() {
            return buf;
        }

        let raw = weights.packed_data();
        let aligned_len = raw.len().div_ceil(4) * 4;
        let buf = self.ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("cached_ternary_weights"),
            size: aligned_len.max(4) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        if raw.len().is_multiple_of(4) {
            self.ctx.queue.write_buffer(&buf, 0, raw);
        } else {
            let mut padded = raw.to_vec();
            padded.resize(aligned_len, 0);
            self.ctx.queue.write_buffer(&buf, 0, &padded);
        }

        let arc_buf = Arc::new(buf);
        self.weight_cache
            .lock()
            .unwrap()
            .insert(id, arc_buf.clone());
        arc_buf
    }

    fn pack_activations_into(input: &[i8], dst: &mut Vec<u8>) {
        let aligned = input.len().div_ceil(4) * 4;
        dst.clear();
        dst.reserve(aligned);
        // SAFETY: &[i8] and &[u8] have identical size/alignment.
        let as_u8 = unsafe { std::slice::from_raw_parts(input.as_ptr() as *const u8, input.len()) };
        dst.extend_from_slice(as_u8);
        dst.resize(aligned.max(4), 0);
    }
}

impl ComputeBackend for WgpuBackend {
    fn name(&self) -> &str {
        "wgpu"
    }

    fn ternary_matvec(&self, weights: &TernaryTensor, input: &[i8]) -> Vec<i32> {
        assert_eq!(weights.cols(), input.len(), "dimension mismatch");

        let rows = weights.rows();
        let cols = weights.cols();

        if rows == 0 || cols == 0 {
            return vec![0i32; rows];
        }

        let weight_buf = self.get_or_upload_weights(weights);
        let mut act_bytes = Vec::new();
        Self::pack_activations_into(input, &mut act_bytes);
        let act_size = act_bytes.len() as u64;
        let output_size = (rows * std::mem::size_of::<i32>()) as u64;

        let mut scratch = self.scratch.lock().unwrap();
        let device = &self.ctx.device;
        let queue = &self.ctx.queue;

        if scratch.act_cap < act_size {
            let new_cap = act_size.next_power_of_two();
            scratch.act_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("wgpu_act_scratch"),
                size: new_cap,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            scratch.act_cap = new_cap;
        }
        if scratch.out_cap < output_size {
            let new_cap = output_size.next_power_of_two();
            scratch.out_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("wgpu_out_scratch"),
                size: new_cap,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            scratch.out_cap = new_cap;
        }
        if scratch.staging_cap < output_size {
            let new_cap = output_size.next_power_of_two();
            scratch.staging_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("wgpu_staging_scratch"),
                size: new_cap,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            scratch.staging_cap = new_cap;
        }

        queue.write_buffer(&scratch.act_buf, 0, &act_bytes);

        let is_interleaved = weights.is_interleaved_128();
        let params = Params {
            rows: rows as u32,
            cols: cols as u32,
            interleaved: u32::from(is_interleaved),
            _pad: 0,
        };
        queue.write_buffer(&scratch.params_buf, 0, params.as_bytes());

        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("ternary_matvec_bind"),
            layout: &self.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: weight_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: scratch.act_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: scratch.out_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: scratch.params_buf.as_entire_binding(),
                },
            ],
        });

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("ternary_matvec_encoder"),
        });

        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("ternary_matvec_pass"),
                timestamp_writes: None,
            });
            if is_interleaved {
                pass.set_pipeline(&self.pipeline_interleaved);
                pass.set_bind_group(0, &bind_group, &[]);
                pass.dispatch_workgroups(rows.div_ceil(8) as u32, 1, 1);
            } else {
                pass.set_pipeline(&self.pipeline_sequential);
                pass.set_bind_group(0, &bind_group, &[]);
                pass.dispatch_workgroups(rows as u32, 1, 1);
            }
        }

        encoder.copy_buffer_to_buffer(&scratch.out_buf, 0, &scratch.staging_buf, 0, output_size);
        queue.submit(Some(encoder.finish()));

        let slice = scratch.staging_buf.slice(..output_size);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            tx.send(result).ok();
        });
        device.poll(wgpu::Maintain::Wait);
        rx.recv()
            .expect("GPU readback failed")
            .expect("buffer map failed");

        let data = slice.get_mapped_range();
        let result: Vec<i32> = data
            .chunks_exact(4)
            .map(|chunk| i32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
            .collect();

        drop(data);
        scratch.staging_buf.unmap();

        result
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tensor::{Ternary, TernaryTensor};

    fn weights_from_i8(values: &[i8], rows: usize, cols: usize) -> TernaryTensor {
        let ternary: Vec<Ternary> = values
            .iter()
            .map(|&v| match v {
                -1 => Ternary::Neg,
                0 => Ternary::Zero,
                1 => Ternary::Pos,
                _ => panic!("not ternary"),
            })
            .collect();
        TernaryTensor::pack(&ternary, rows, cols)
    }

    fn get_backend() -> Option<&'static WgpuBackend> {
        static BACKEND: OnceLock<Option<WgpuBackend>> = OnceLock::new();
        BACKEND.get_or_init(WgpuBackend::try_new).as_ref()
    }

    #[test]
    fn identity_matvec() {
        let Some(backend) = get_backend() else { return };
        let w = weights_from_i8(&[1, 0, 0, 1], 2, 2);
        let x = vec![42i8, -17i8];
        let y = backend.ternary_matvec(&w, &x);
        assert_eq!(y, vec![42, -17]);
    }

    #[test]
    fn negation_matvec() {
        let Some(backend) = get_backend() else { return };
        let w = weights_from_i8(&[-1, 0, 0, -1], 2, 2);
        let x = vec![42i8, -17i8];
        let y = backend.ternary_matvec(&w, &x);
        assert_eq!(y, vec![-42, 17]);
    }

    #[test]
    fn mixed_weights() {
        let Some(backend) = get_backend() else { return };
        let w = weights_from_i8(&[1, -1, 0, 1], 1, 4);
        let x = vec![10i8, 20, 30, 40];
        let y = backend.ternary_matvec(&w, &x);
        assert_eq!(y, vec![30]);
    }

    #[test]
    fn all_zeros() {
        let Some(backend) = get_backend() else { return };
        let w = weights_from_i8(&[0, 0, 0, 0], 1, 4);
        let x = vec![100i8, -50, 25, -12];
        let y = backend.ternary_matvec(&w, &x);
        assert_eq!(y, vec![0]);
    }

    #[test]
    fn non_aligned_cols() {
        let Some(backend) = get_backend() else { return };
        let w = weights_from_i8(&[1, -1, 1, 0, -1], 1, 5);
        let x = vec![10i8, 20, 30, 40, 50];
        let y = backend.ternary_matvec(&w, &x);
        assert_eq!(y, vec![-30]);
    }

    #[test]
    fn multi_row() {
        let Some(backend) = get_backend() else { return };
        let w = weights_from_i8(&[1, 0, 0, 0, 0, 1, 0, 0, -1, -1, -1, -1], 3, 4);
        let x = vec![5i8, 10, 15, 20];
        let y = backend.ternary_matvec(&w, &x);
        assert_eq!(y, vec![5, 10, -50]);
    }

    #[test]
    fn matches_scalar_random() {
        let Some(backend) = get_backend() else { return };
        let scalar = crate::compute::scalar::ScalarBackend;

        // 67 rows (non-multiple of 8) × 128 cols (Interleaved128)
        let rows = 67;
        let cols = 128;
        let mut weights_i8 = Vec::with_capacity(rows * cols);
        let mut rng: u64 = 0xDEAD_BEEF;
        for _ in 0..(rows * cols) {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            let v = ((rng >> 33) % 3) as i8 - 1;
            weights_i8.push(v);
        }
        let w = weights_from_i8(&weights_i8, rows, cols);

        let mut activations = Vec::with_capacity(cols);
        for _ in 0..cols {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            activations.push(((rng >> 33) % 255) as i8);
        }

        let gpu_result = backend.ternary_matvec(&w, &activations);
        let cpu_result = scalar.ternary_matvec(&w, &activations);
        assert_eq!(gpu_result, cpu_result);

        // Second call exercises VRAM weight cache hit
        let gpu_cached = backend.ternary_matvec(&w, &activations);
        assert_eq!(gpu_cached, cpu_result);
    }

    #[test]
    fn large_matrix() {
        let Some(backend) = get_backend() else { return };
        let scalar = crate::compute::scalar::ScalarBackend;

        let rows = 256;
        let cols = 2048;
        let mut weights_i8 = Vec::with_capacity(rows * cols);
        let mut rng: u64 = 42;
        for _ in 0..(rows * cols) {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            weights_i8.push(((rng >> 33) % 3) as i8 - 1);
        }
        let w = weights_from_i8(&weights_i8, rows, cols);

        let mut activations = Vec::with_capacity(cols);
        for _ in 0..cols {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            activations.push(((rng >> 33) % 127) as i8);
        }

        let gpu_result = backend.ternary_matvec(&w, &activations);
        let cpu_result = scalar.ternary_matvec(&w, &activations);
        assert_eq!(gpu_result, cpu_result);
    }

    #[test]
    fn backend_name() {
        let Some(backend) = get_backend() else { return };
        assert_eq!(backend.name(), "wgpu");
    }
}
