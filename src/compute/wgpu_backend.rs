//! wgpu compute backend — `device-probe` Vulkan selection + `vram-heap`-backed WGSL ternary matvec.
//!
//! Features:
//! - Shared process-wide `WgpuContext` initialized once via
//!   `device_probe::select_best_measured(WorkloadHint::BandwidthBound)` (Vulkan-only, rejecting
//!   software emulation adapters, binding full `adapter.limits()`) paired with a shared
//!   `vram_heap::DeviceBudget` derived from live `VK_EXT_memory_budget` free VRAM.
//! - Automatic **VRAM weight caching** keyed by `TernaryTensor::id()` inside `VramHeap` slabs,
//!   eliminating repeated PCIe uploads and per-call `wgpu::Device::create_buffer` allocations.
//! - Separate `VramHeap` lanes for activations, outputs, uniform params, and host readback so
//!   `wgpu` 29 whole-buffer read vs read-write usage tracking never conflicts.
//! - **8-rows-per-workgroup warp-coalesced WGSL kernel** for `Interleaved128` matrices.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

use vram_heap::{DeviceBudget, MemoryTier, VramAllocation, VramHeap, COPY_BUFFER_ALIGNMENT};

use super::device::usable_vram_from_profile;
use super::ComputeBackend;
use crate::tensor::TernaryTensor;

/// Synchronously block until all submitted work on `device` finishes (`wgpu` 29 `PollType::Wait`).
#[inline]
pub(crate) fn poll_device_wait(device: &wgpu::Device) {
    let _ = device.poll(wgpu::PollType::Wait {
        submission_index: None,
        timeout: None,
    });
}

/// Write an arbitrary byte slice into a `VramAllocation` without unaligned tail writes
/// (`wgpu::Queue::write_buffer` requires 4-byte `COPY_BUFFER_ALIGNMENT` lengths).
pub(crate) fn write_alloc_padded4(alloc: &VramAllocation, queue: &wgpu::Queue, bytes: &[u8]) {
    if bytes.is_empty() {
        alloc.write(queue, &[0u8; 4]);
        return;
    }
    let prefix_len = bytes.len() & !3usize;
    if prefix_len > 0 {
        alloc.write(queue, &bytes[..prefix_len]);
    }
    let rem = bytes.len() - prefix_len;
    if rem > 0 {
        let mut tail = [0u8; 4];
        tail[..rem].copy_from_slice(&bytes[prefix_len..]);
        alloc.write_at(queue, prefix_len as u64, &tail);
    }
}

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

/// Shared process-wide `wgpu` device, queue, `device-probe` profile, and `vram-heap` budget.
pub struct WgpuContext {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub profile: device_probe::DeviceProfile,
    pub budget: Arc<DeviceBudget>,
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
        let sel =
            match device_probe::select_best_measured(device_probe::WorkloadHint::BandwidthBound) {
                Ok(sel) => sel,
                Err(
                    err @ (device_probe::Error::NoAdapters { .. }
                    | device_probe::Error::OnlySoftwareAdapters { .. }
                    | device_probe::Error::DeviceRequest { .. }),
                ) => {
                    tracing::info!(
                        error = %err,
                        "device-probe rejected or found no hardware GPU; staying on CPU SIMD"
                    );
                    return None;
                }
                #[allow(unreachable_patterns)]
                Err(err) => {
                    tracing::info!(
                        error = %err,
                        "device-probe selection returned error; staying on CPU SIMD"
                    );
                    return None;
                }
            };

        let is_discrete = sel.profile.device_type == device_probe::DeviceType::DiscreteGpu;
        let usable_bytes = usable_vram_from_profile(&sel.profile);
        if usable_bytes == 0 {
            tracing::warn!(
                adapter = %sel.profile.adapter_name,
                "GPU reports 0 free VRAM bytes; falling back to CPU SIMD"
            );
            return None;
        }
        let budget = DeviceBudget::explicit(usable_bytes);
        let adapter_name = sel.profile.adapter_name.clone();

        tracing::info!(
            name = %adapter_name,
            backend = ?sel.profile.backend,
            device_type = ?sel.profile.device_type,
            measured_bandwidth_gbps = ?sel.profile.measured_bandwidth_gbps,
            measured_f32_tflops = ?sel.profile.measured_f32_tflops,
            vram_total_bytes = ?sel.profile.vram_total_bytes,
            vram_available_bytes = ?sel.profile.vram_available_bytes,
            usable_budget_mb = usable_bytes / (1024 * 1024),
            "device-probe GPU selected and vram-heap DeviceBudget initialized"
        );

        Some(Arc::new(Self {
            device: sel.device,
            queue: sel.queue,
            profile: sel.profile,
            budget,
            adapter_name,
            is_discrete,
        }))
    }
}

/// Single-allocation `VramHeap` lane whose `VramAllocation` drops before its backing `Arc<VramHeap>`.
struct OwnedLane {
    alloc: VramAllocation,
    _heap: Arc<VramHeap>,
    cap: u64,
}

impl OwnedLane {
    fn new(
        device: &wgpu::Device,
        budget: &Arc<DeviceBudget>,
        tier: MemoryTier,
        byte_cap: u64,
        align: u64,
        label: &str,
    ) -> Option<Self> {
        let cap = byte_cap.max(16).div_ceil(align) * align;
        let heap = VramHeap::new_in_budget(device, budget, tier, cap, label).ok()?;
        let alloc = heap.allocate_static(cap, align, label).ok()?;
        Some(Self {
            alloc,
            _heap: heap,
            cap,
        })
    }
}

struct ReusableScratch {
    act: Option<OwnedLane>,
    out: Option<OwnedLane>,
    staging: Option<OwnedLane>,
    params: OwnedLane,
}

struct WeightSlabCache {
    slabs: Vec<Arc<VramHeap>>,
    entries: HashMap<u64, Arc<VramAllocation>>,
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

/// GPU compute backend using `wgpu` 29 with `vram-heap` weight caching and workspace lanes.
pub struct WgpuBackend {
    ctx: Arc<WgpuContext>,
    pipeline_interleaved: wgpu::ComputePipeline,
    pipeline_sequential: wgpu::ComputePipeline,
    bind_group_layout: wgpu::BindGroupLayout,
    storage_align: u64,
    weight_cache: Mutex<WeightSlabCache>,
    scratch: Mutex<ReusableScratch>,
}

impl std::fmt::Debug for WgpuBackend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "WgpuBackend({})", self.ctx.adapter_name)
    }
}

impl WgpuBackend {
    /// Try to create a wgpu backend (shares the global `WgpuContext` and `DeviceBudget`).
    pub fn try_new() -> Option<Self> {
        let ctx = WgpuContext::global()?;
        let device = &ctx.device;
        let storage_align = (device.limits().min_storage_buffer_offset_alignment as u64).max(16);
        let uniform_align = (device.limits().min_uniform_buffer_offset_alignment as u64).max(256);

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
            bind_group_layouts: &[Some(&bind_group_layout)],
            ..Default::default()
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
            act: Some(OwnedLane::new(
                device,
                &ctx.budget,
                MemoryTier::DeviceLocal,
                init_act_cap,
                storage_align,
                "wgpu_act_scratch",
            )?),
            out: Some(OwnedLane::new(
                device,
                &ctx.budget,
                MemoryTier::DeviceLocal,
                init_out_cap,
                storage_align,
                "wgpu_out_scratch",
            )?),
            staging: Some(OwnedLane::new(
                device,
                &ctx.budget,
                MemoryTier::HostReadback,
                init_out_cap,
                COPY_BUFFER_ALIGNMENT,
                "wgpu_staging_scratch",
            )?),
            params: OwnedLane::new(
                device,
                &ctx.budget,
                MemoryTier::DeviceLocal,
                std::mem::size_of::<Params>() as u64,
                uniform_align,
                "wgpu_params_scratch",
            )?,
        };

        Some(Self {
            ctx,
            pipeline_interleaved,
            pipeline_sequential,
            bind_group_layout,
            storage_align,
            weight_cache: Mutex::new(WeightSlabCache {
                slabs: Vec::new(),
                entries: HashMap::new(),
            }),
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

    /// Fetch or upload a weight tensor's `VramAllocation` (cached permanently by `weights.id()`).
    fn get_or_upload_weights(&self, weights: &TernaryTensor) -> Arc<VramAllocation> {
        let id = weights.id();
        let mut cache = self.weight_cache.lock().unwrap();
        if let Some(alloc) = cache.entries.get(&id).cloned() {
            return alloc;
        }

        let raw = weights.packed_data();
        let aligned_len = (raw.len().max(16) as u64).div_ceil(self.storage_align) * self.storage_align;

        let alloc = if let Some(last) = cache.slabs.last() {
            if last.can_fit(aligned_len, self.storage_align) {
                last.allocate_static(aligned_len, self.storage_align, "cached_ternary_weights")
                    .ok()
            } else {
                None
            }
        } else {
            None
        };

        let alloc = match alloc {
            Some(a) => a,
            None => {
                let default_slab = (16 * 1024 * 1024u64).max(aligned_len);
                let slab_cap = self
                    .ctx
                    .budget
                    .remaining()
                    .min(default_slab)
                    .max(aligned_len);
                let slab = VramHeap::new_in_budget(
                    &self.ctx.device,
                    &self.ctx.budget,
                    MemoryTier::DeviceLocal,
                    slab_cap,
                    "wgpu_be_weights_slab",
                )
                .expect("insufficient VRAM budget for WgpuBackend weight slab");
                let a = slab
                    .allocate_static(aligned_len, self.storage_align, "cached_ternary_weights")
                    .expect("fresh VramHeap slab must fit weight tensor");
                cache.slabs.push(slab);
                a
            }
        };

        write_alloc_padded4(&alloc, &self.ctx.queue, raw);
        let arc_alloc = Arc::new(alloc);
        cache.entries.insert(id, arc_alloc.clone());
        arc_alloc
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

        let weight_alloc = self.get_or_upload_weights(weights);
        let mut act_bytes = Vec::new();
        Self::pack_activations_into(input, &mut act_bytes);
        let act_size = act_bytes.len() as u64;
        let output_size = (rows * std::mem::size_of::<i32>()) as u64;

        let mut scratch = self.scratch.lock().unwrap();
        let device = &self.ctx.device;
        let queue = &self.ctx.queue;

        if scratch.act.as_ref().map_or(0, |l| l.cap) < act_size {
            scratch.act = None;
            let new_cap = act_size.next_power_of_two();
            scratch.act = Some(
                OwnedLane::new(
                    device,
                    &self.ctx.budget,
                    MemoryTier::DeviceLocal,
                    new_cap,
                    self.storage_align,
                    "wgpu_act_scratch",
                )
                .expect("VRAM budget exceeded growing WgpuBackend activation scratch"),
            );
        }
        if scratch.out.as_ref().map_or(0, |l| l.cap) < output_size {
            scratch.out = None;
            let new_cap = output_size.next_power_of_two();
            scratch.out = Some(
                OwnedLane::new(
                    device,
                    &self.ctx.budget,
                    MemoryTier::DeviceLocal,
                    new_cap,
                    self.storage_align,
                    "wgpu_out_scratch",
                )
                .expect("VRAM budget exceeded growing WgpuBackend output scratch"),
            );
        }
        if scratch.staging.as_ref().map_or(0, |l| l.cap) < output_size {
            scratch.staging = None;
            let new_cap = output_size.next_power_of_two();
            scratch.staging = Some(
                OwnedLane::new(
                    device,
                    &self.ctx.budget,
                    MemoryTier::HostReadback,
                    new_cap,
                    COPY_BUFFER_ALIGNMENT,
                    "wgpu_staging_scratch",
                )
                .expect("VRAM budget exceeded growing WgpuBackend staging scratch"),
            );
        }

        let act_alloc = &scratch.act.as_ref().unwrap().alloc;
        let out_alloc = &scratch.out.as_ref().unwrap().alloc;
        let staging_alloc = &scratch.staging.as_ref().unwrap().alloc;
        let params_alloc = &scratch.params.alloc;

        act_alloc.write(queue, &act_bytes);

        let is_interleaved = weights.is_interleaved_128();
        let params = Params {
            rows: rows as u32,
            cols: cols as u32,
            interleaved: u32::from(is_interleaved),
            _pad: 0,
        };
        params_alloc.write(queue, params.as_bytes());

        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("ternary_matvec_bind"),
            layout: &self.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: weight_alloc.binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: act_alloc.binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: out_alloc.binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: params_alloc.binding(),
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

        encoder.copy_buffer_to_buffer(
            out_alloc.buffer(),
            out_alloc.offset(),
            staging_alloc.buffer(),
            staging_alloc.offset(),
            output_size,
        );
        queue.submit(Some(encoder.finish()));

        let start = staging_alloc.offset();
        let slice = staging_alloc.buffer().slice(start..start + output_size);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            tx.send(result).ok();
        });
        poll_device_wait(device);
        rx.recv()
            .expect("GPU readback failed")
            .expect("buffer map failed");

        let data = slice.get_mapped_range();
        let result: Vec<i32> = data
            .chunks_exact(4)
            .map(|chunk| i32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
            .collect();

        drop(data);
        staging_alloc.buffer().unmap();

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
    fn device_probe_and_vram_budget_are_initialized() {
        let Some(ctx) = WgpuContext::global() else {
            return;
        };
        assert!(!ctx.profile.is_software_fallback);
        assert!(ctx.profile.max_storage_buffer_binding_size > 0);
        assert!(ctx.budget.total() > 0);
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
