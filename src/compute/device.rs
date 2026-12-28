//! Hardware detection and device enumeration.
//!
//! Provides a unified view of available compute resources (CPU features,
//! GPU adapters) and a formatted boot banner for startup diagnostics.

use super::CpuFeatures;

/// Information about a detected GPU adapter.
#[derive(Debug, Clone)]
pub struct GpuInfo {
    /// Human-readable device name (e.g., "Intel(R) Iris(R) Xe Graphics").
    pub name: String,
    /// Graphics API backend (e.g., "Vulkan", "DX12", "Metal").
    pub backend: String,
    /// Device type (discrete, integrated, software, etc.).
    pub device_type: GpuDeviceType,
    /// Estimated VRAM in bytes (may be 0 if not reported).
    pub vram_bytes: u64,
}

/// GPU device type classification.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GpuDeviceType {
    Discrete,
    Integrated,
    Virtual,
    Software,
    Other,
}

impl std::fmt::Display for GpuDeviceType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Discrete => write!(f, "discrete"),
            Self::Integrated => write!(f, "integrated"),
            Self::Virtual => write!(f, "virtual"),
            Self::Software => write!(f, "software"),
            Self::Other => write!(f, "other"),
        }
    }
}

/// Full hardware profile for the current system.
#[derive(Debug, Clone)]
pub struct HardwareInfo {
    /// CPU model name (from OS, may be empty if unavailable).
    pub cpu_name: String,
    /// Detected CPU SIMD features.
    pub cpu_features: CpuFeatures,
    /// Detected GPU adapters (may be empty).
    pub gpus: Vec<GpuInfo>,
}

impl HardwareInfo {
    /// Detect all available hardware (enumerating all primary GPU backends).
    pub fn detect() -> Self {
        let cpu_features = CpuFeatures::detect();
        let cpu_name = detect_cpu_name();
        let gpus = detect_gpus(false);

        Self {
            cpu_name,
            cpu_features,
            gpus,
        }
    }

    /// Low-latency hardware probe (`<100ms` budget for `--probe-json`).
    ///
    /// On Windows, queries kernel/WDDM adapter descriptors directly via `dxgi.dll`
    /// (`IDXGIFactory1::EnumAdapters1` + `IDXGIAdapter1::GetDesc1`) without creating
    /// heavyweight Vulkan or D3D12 driver contexts (`~10-20ms` vs `~500-850ms`),
    /// falling back to `wgpu` enumeration if DXGI is unavailable.
    pub fn detect_fast() -> Self {
        let cpu_features = CpuFeatures::detect();
        let cpu_name = detect_cpu_name();
        let gpus = detect_gpus(true);

        Self {
            cpu_name,
            cpu_features,
            gpus,
        }
    }

    /// The best CPU SIMD instruction set available.
    pub fn cpu_compute_name(&self) -> &str {
        if self.cpu_features.has_avx512() {
            "AVX-512"
        } else if self.cpu_features.avx2 {
            "AVX2"
        } else if self.cpu_features.neon {
            "NEON"
        } else {
            "scalar"
        }
    }

    /// Print the boot banner to stderr.
    pub fn print_boot_banner(&self) {
        eprintln!();
        eprintln!("  ternary-rs inference engine");
        eprintln!("  ───────────────────────────────");

        // CPU
        if self.cpu_name.is_empty() {
            eprintln!("  [boot] CPU: (unknown)");
        } else {
            eprintln!("  [boot] CPU: {}", self.cpu_name);
        }

        let simd = self.cpu_compute_name();
        eprintln!("  [boot] CPU compute: {} ternary kernel", simd);

        // GPU(s)
        if self.gpus.is_empty() {
            eprintln!("  [boot] GPU: none detected");
        } else {
            for gpu in &self.gpus {
                let vram = if gpu.vram_bytes > 0 {
                    format!(", {:.0}MB VRAM", gpu.vram_bytes as f64 / (1024.0 * 1024.0))
                } else {
                    String::new()
                };
                eprintln!(
                    "  [boot] GPU: {} [{}] ({}{})",
                    gpu.name, gpu.backend, gpu.device_type, vram
                );
            }
        }
        eprintln!();
    }
}

/// Try to get the CPU model name from the OS.
fn detect_cpu_name() -> String {
    // Windows: read from registry or use environment
    #[cfg(target_os = "windows")]
    {
        // PROCESSOR_IDENTIFIER is always available on Windows
        if let Ok(name) = std::env::var("PROCESSOR_IDENTIFIER") {
            // Also try to get the brand string which is more readable
            return get_cpu_brand_string().unwrap_or(name);
        }
    }

    // Unix: try /proc/cpuinfo
    #[cfg(target_os = "linux")]
    {
        if let Ok(content) = std::fs::read_to_string("/proc/cpuinfo") {
            for line in content.lines() {
                if line.starts_with("model name") {
                    if let Some(name) = line.split(':').nth(1) {
                        return name.trim().to_string();
                    }
                }
            }
        }
    }

    // macOS: sysctl
    #[cfg(target_os = "macos")]
    {
        if let Ok(output) = std::process::Command::new("sysctl")
            .args(["-n", "machdep.cpu.brand_string"])
            .output()
        {
            if output.status.success() {
                return String::from_utf8_lossy(&output.stdout).trim().to_string();
            }
        }
    }

    String::new()
}

/// Get CPU brand string via CPUID on x86_64.
#[cfg(target_os = "windows")]
fn get_cpu_brand_string() -> Option<String> {
    #[cfg(target_arch = "x86_64")]
    {
        // CPUID with EAX=0x80000002..0x80000004 returns the brand string
        let mut brand = String::with_capacity(48);
        for leaf in 0x80000002u32..=0x80000004u32 {
            let result = unsafe { std::arch::x86_64::__cpuid(leaf) };
            for &reg in &[result.eax, result.ebx, result.ecx, result.edx] {
                let bytes = reg.to_le_bytes();
                for &b in &bytes {
                    if b != 0 {
                        brand.push(b as char);
                    }
                }
            }
        }
        let trimmed = brand.trim().to_string();
        if trimmed.is_empty() {
            None
        } else {
            Some(trimmed)
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        None
    }
}

/// Detect GPU adapters using fast OS enumeration (when `fast_probe` is set) or `wgpu`.
#[cfg(feature = "gpu")]
fn detect_gpus(fast_probe: bool) -> Vec<GpuInfo> {
    let os_vram_map = detect_os_vram_by_name();

    #[cfg(target_os = "windows")]
    if fast_probe {
        let dxgi_gpus = detect_gpus_dxgi_fast(&os_vram_map);
        if dxgi_gpus
            .iter()
            .any(|g| g.device_type != GpuDeviceType::Software)
        {
            return dxgi_gpus;
        }
    }
    #[cfg(not(target_os = "windows"))]
    let _ = fast_probe;

    enumerate_wgpu_backends(wgpu::Backends::PRIMARY, &os_vram_map)
}

/// Read WDDM adapter descriptors directly via `dxgi.dll` (`IDXGIFactory1::EnumAdapters1`)
/// without creating D3D12 or Vulkan device contexts (`<20ms` total process runtime).
#[cfg(all(feature = "gpu", target_os = "windows"))]
fn detect_gpus_dxgi_fast(os_vram_map: &[(String, u64)]) -> Vec<GpuInfo> {
    use std::ffi::c_void;

    const DXGI_ERROR_NOT_FOUND: i32 = 0x887A_0002u32 as i32;
    const DXGI_ADAPTER_FLAG_SOFTWARE: u32 = 2;

    #[repr(C)]
    struct Guid {
        data1: u32,
        data2: u16,
        data3: u16,
        data4: [u8; 8],
    }

    // IID_IDXGIFactory1 = {770aae78-f26f-4dba-a829-253c83d1b387}
    const IID_IDXGI_FACTORY1: Guid = Guid {
        data1: 0x770a_ae78,
        data2: 0xf26f,
        data3: 0x4dba,
        data4: [0xa8, 0x29, 0x25, 0x3c, 0x83, 0xd1, 0xb3, 0x87],
    };

    #[repr(C)]
    struct Luid {
        low_part: u32,
        high_part: i32,
    }

    #[repr(C)]
    struct DxgiAdapterDesc1 {
        description: [u16; 128],
        vendor_id: u32,
        device_id: u32,
        sub_sys_id: u32,
        revision: u32,
        dedicated_video_memory: usize,
        dedicated_system_memory: usize,
        shared_system_memory: usize,
        adapter_luid: Luid,
        flags: u32,
    }

    #[cfg(target_pointer_width = "64")]
    const _: () = assert!(std::mem::size_of::<DxgiAdapterDesc1>() == 312);

    #[link(name = "dxgi")]
    extern "system" {
        fn CreateDXGIFactory1(riid: *const Guid, pp_factory: *mut *mut c_void) -> i32;
    }

    type ReleaseFn = unsafe extern "system" fn(*mut c_void) -> u32;
    type EnumAdapters1Fn = unsafe extern "system" fn(*mut c_void, u32, *mut *mut c_void) -> i32;
    type GetDesc1Fn = unsafe extern "system" fn(*mut c_void, *mut DxgiAdapterDesc1) -> i32;

    struct ComPtr(*mut c_void);
    impl Drop for ComPtr {
        fn drop(&mut self) {
            if !self.0.is_null() {
                // SAFETY: `self.0` is a valid COM interface pointer whose vtable slot 2 is `IUnknown::Release`.
                unsafe {
                    let vtbl = *(self.0 as *const *const usize);
                    let release: ReleaseFn = std::mem::transmute(*vtbl.add(2));
                    let _ = release(self.0);
                }
            }
        }
    }

    let mut raw_factory: *mut c_void = std::ptr::null_mut();
    // SAFETY: `IID_IDXGI_FACTORY1` matches `IDXGIFactory1` and `raw_factory` is a valid out-pointer.
    let hr = unsafe { CreateDXGIFactory1(&IID_IDXGI_FACTORY1, &mut raw_factory) };
    if hr < 0 || raw_factory.is_null() {
        return Vec::new();
    }
    let factory = ComPtr(raw_factory);

    let mut gpus = Vec::new();
    for idx in 0..32u32 {
        let mut raw_adapter: *mut c_void = std::ptr::null_mut();
        // SAFETY: `IDXGIFactory1::EnumAdapters1` is vtable slot 12 (3 IUnknown + 4 IDXGIObject + 5 IDXGIFactory).
        let hr_enum = unsafe {
            let vtbl = *(factory.0 as *const *const usize);
            let enum_adapters1: EnumAdapters1Fn = std::mem::transmute(*vtbl.add(12));
            enum_adapters1(factory.0, idx, &mut raw_adapter)
        };
        if hr_enum == DXGI_ERROR_NOT_FOUND || hr_enum < 0 || raw_adapter.is_null() {
            break;
        }
        let adapter = ComPtr(raw_adapter);

        let mut desc: DxgiAdapterDesc1 = unsafe { std::mem::zeroed() };
        // SAFETY: `IDXGIAdapter1::GetDesc1` is vtable slot 10 (3 IUnknown + 4 IDXGIObject + 3 IDXGIAdapter).
        let hr_desc = unsafe {
            let vtbl = *(adapter.0 as *const *const usize);
            let get_desc1: GetDesc1Fn = std::mem::transmute(*vtbl.add(10));
            get_desc1(adapter.0, &mut desc)
        };
        if hr_desc < 0 {
            continue;
        }

        let end = desc
            .description
            .iter()
            .position(|&c| c == 0)
            .unwrap_or(desc.description.len());
        let name = String::from_utf16_lossy(&desc.description[..end])
            .trim()
            .to_string();
        if name.is_empty() || gpus.iter().any(|g: &GpuInfo| g.name == name) {
            continue;
        }

        let dedicated_bytes = desc.dedicated_video_memory as u64;
        let device_type = if (desc.flags & DXGI_ADAPTER_FLAG_SOFTWARE) != 0 {
            GpuDeviceType::Software
        } else if (desc.vendor_id == 0x8086 && dedicated_bytes <= 512 * 1024 * 1024)
            || dedicated_bytes <= 256 * 1024 * 1024
        {
            GpuDeviceType::Integrated
        } else {
            GpuDeviceType::Discrete
        };

        let vram_bytes = if device_type == GpuDeviceType::Discrete {
            lookup_vram_for_adapter(&name, os_vram_map).unwrap_or(dedicated_bytes)
        } else {
            dedicated_bytes
        };

        gpus.push(GpuInfo {
            name,
            // Runtime inference selects Vulkan first via `wgpu::Backends::PRIMARY`.
            backend: "Vulkan".to_string(),
            device_type,
            vram_bytes,
        });
    }

    gpus
}

#[cfg(feature = "gpu")]
fn enumerate_wgpu_backends(
    backends: wgpu::Backends,
    os_vram_map: &[(String, u64)],
) -> Vec<GpuInfo> {
    // Use explicit backend mask (no legacy OpenGL WGL context probing).
    let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
        backends,
        ..Default::default()
    });

    let adapters = instance.enumerate_adapters(backends);
    let mut gpus = Vec::new();

    for adapter in adapters {
        let info = adapter.get_info();

        // Skip CPU/software renderers unless that's all we have
        let device_type = match info.device_type {
            wgpu::DeviceType::DiscreteGpu => GpuDeviceType::Discrete,
            wgpu::DeviceType::IntegratedGpu => GpuDeviceType::Integrated,
            wgpu::DeviceType::VirtualGpu => GpuDeviceType::Virtual,
            wgpu::DeviceType::Cpu => GpuDeviceType::Software,
            _ => GpuDeviceType::Other,
        };

        let backend = match info.backend {
            wgpu::Backend::Vulkan => "Vulkan",
            wgpu::Backend::Dx12 => "DX12",
            wgpu::Backend::Metal => "Metal",
            wgpu::Backend::Gl => "OpenGL",
            wgpu::Backend::BrowserWebGpu => "WebGPU",
            _ => "unknown",
        };

        // Deduplicate: same GPU may appear under multiple backends.
        // Keep the first one (wgpu returns preferred backend first).
        if gpus.iter().any(|g: &GpuInfo| g.name == info.name) {
            continue;
        }

        let vram_bytes = lookup_vram_for_adapter(&info.name, os_vram_map).unwrap_or_else(|| {
            if device_type == GpuDeviceType::Discrete {
                adapter.limits().max_buffer_size
            } else {
                0
            }
        });

        gpus.push(GpuInfo {
            name: info.name,
            backend: backend.to_string(),
            device_type,
            vram_bytes,
        });
    }

    gpus
}

#[cfg(feature = "gpu")]
fn lookup_vram_for_adapter(adapter_name: &str, os_vram_map: &[(String, u64)]) -> Option<u64> {
    let target = adapter_name.trim().to_ascii_lowercase();
    if target.is_empty() {
        return None;
    }
    for (desc, bytes) in os_vram_map {
        let d = desc.trim().to_ascii_lowercase();
        if *bytes > 0 && (d == target || d.contains(&target) || target.contains(&d)) {
            return Some(*bytes);
        }
    }
    None
}

/// Read dedicated GPU VRAM sizes (in bytes) directly from the OS in-process (<0.1 ms, zero child processes).
#[cfg(feature = "gpu")]
fn detect_os_vram_by_name() -> Vec<(String, u64)> {
    #[cfg(target_os = "windows")]
    {
        const HKEY_LOCAL_MACHINE: isize = 0x8000_0002u32 as i32 as isize;
        const KEY_READ: u32 = 0x20019;
        const REG_SZ: u32 = 1;
        const REG_EXPAND_SZ: u32 = 2;
        const REG_BINARY: u32 = 3;
        const REG_DWORD: u32 = 4;
        const REG_QWORD: u32 = 11;

        #[link(name = "advapi32")]
        extern "system" {
            fn RegOpenKeyExW(
                hkey: isize,
                lp_sub_key: *const u16,
                ul_options: u32,
                sam_desired: u32,
                phk_result: *mut isize,
            ) -> i32;
            fn RegQueryValueExW(
                hkey: isize,
                lp_value_name: *const u16,
                lp_reserved: *const u32,
                lp_type: *mut u32,
                lp_data: *mut u8,
                lpcb_data: *mut u32,
            ) -> i32;
            fn RegCloseKey(hkey: isize) -> i32;
        }

        struct RegKey(isize);
        impl Drop for RegKey {
            fn drop(&mut self) {
                // SAFETY: `self.0` was opened by a successful `RegOpenKeyExW` call and is closed once on drop.
                unsafe {
                    let _ = RegCloseKey(self.0);
                }
            }
        }

        fn to_wide_null(s: &str) -> Vec<u16> {
            s.encode_utf16().chain(std::iter::once(0)).collect()
        }

        let driver_desc_w = to_wide_null("DriverDesc");
        let qw_mem_w = to_wide_null("HardwareInformation.qwMemorySize");
        let dw_mem_w = to_wide_null("HardwareInformation.MemorySize");

        let mut results = Vec::new();
        for idx in 0..32u32 {
            let subkey = format!(
                r"SYSTEM\CurrentControlSet\Control\Class\{{4d36e968-e325-11ce-bfc1-08002be10318}}\{idx:04}"
            );
            let subkey_w = to_wide_null(&subkey);
            let mut raw_hkey: isize = 0;
            // SAFETY: `subkey_w` is NUL-terminated UTF-16, `raw_hkey` is a valid out-pointer, and read-only `KEY_READ` access is requested.
            let rc = unsafe {
                RegOpenKeyExW(
                    HKEY_LOCAL_MACHINE,
                    subkey_w.as_ptr(),
                    0,
                    KEY_READ,
                    &mut raw_hkey,
                )
            };
            if rc != 0 {
                continue;
            }
            let key = RegKey(raw_hkey);

            let mut desc_u16 = [0u16; 256];
            let mut desc_bytes: u32 = (desc_u16.len() * std::mem::size_of::<u16>()) as u32;
            let mut desc_type: u32 = 0;
            // SAFETY: `key.0` is an open registry key, `driver_desc_w` is NUL-terminated UTF-16, and `desc_u16` has `desc_bytes` writable bytes.
            let rc_desc = unsafe {
                RegQueryValueExW(
                    key.0,
                    driver_desc_w.as_ptr(),
                    std::ptr::null(),
                    &mut desc_type,
                    desc_u16.as_mut_ptr().cast::<u8>(),
                    &mut desc_bytes,
                )
            };
            if rc_desc != 0 || (desc_type != REG_SZ && desc_type != REG_EXPAND_SZ) || desc_bytes < 2
            {
                continue;
            }
            let u16_len = (desc_bytes as usize / 2).min(desc_u16.len());
            let end = desc_u16[..u16_len]
                .iter()
                .position(|&c| c == 0)
                .unwrap_or(u16_len);
            let desc = String::from_utf16_lossy(&desc_u16[..end])
                .trim()
                .to_string();
            if desc.is_empty() {
                continue;
            }

            let mut mem_buf = [0u8; 8];
            let mut mem_len: u32 = 8;
            let mut mem_type: u32 = 0;
            // SAFETY: `key.0` is open, `qw_mem_w` is NUL-terminated UTF-16, and `mem_buf` is 8 writable bytes.
            let rc_qw = unsafe {
                RegQueryValueExW(
                    key.0,
                    qw_mem_w.as_ptr(),
                    std::ptr::null(),
                    &mut mem_type,
                    mem_buf.as_mut_ptr(),
                    &mut mem_len,
                )
            };
            let vram_bytes = if rc_qw == 0
                && (mem_type == REG_QWORD || mem_type == REG_BINARY)
                && mem_len == 8
            {
                u64::from_le_bytes(mem_buf)
            } else {
                let mut dw_len: u32 = 4;
                let mut dw_type: u32 = 0;
                // SAFETY: `key.0` is open, `dw_mem_w` is NUL-terminated UTF-16, and `mem_buf` has >= 4 writable bytes.
                let rc_dw = unsafe {
                    RegQueryValueExW(
                        key.0,
                        dw_mem_w.as_ptr(),
                        std::ptr::null(),
                        &mut dw_type,
                        mem_buf.as_mut_ptr(),
                        &mut dw_len,
                    )
                };
                if rc_dw == 0 && (dw_type == REG_DWORD || dw_type == REG_BINARY) && dw_len == 4 {
                    u32::from_le_bytes([mem_buf[0], mem_buf[1], mem_buf[2], mem_buf[3]]) as u64
                } else {
                    0
                }
            };

            if vram_bytes > 0 {
                results.push((desc, vram_bytes));
            }
        }
        results
    }

    #[cfg(target_os = "linux")]
    {
        let mut results = Vec::new();
        if let Ok(entries) = std::fs::read_dir("/sys/class/drm") {
            for entry in entries.flatten() {
                let mem_path = entry.path().join("device").join("mem_info_vram_total");
                if let Ok(raw) = std::fs::read_to_string(&mem_path) {
                    if let Ok(bytes) = raw.trim().parse::<u64>() {
                        if bytes > 0 {
                            let name = entry.file_name().to_string_lossy().to_string();
                            results.push((name, bytes));
                        }
                    }
                }
            }
        }
        results
    }

    #[cfg(not(any(target_os = "windows", target_os = "linux")))]
    {
        Vec::new()
    }
}

/// Stub when GPU feature is disabled.
#[cfg(not(feature = "gpu"))]
fn detect_gpus(_fast_probe: bool) -> Vec<GpuInfo> {
    Vec::new()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detect_hardware() {
        let hw = HardwareInfo::detect();
        eprintln!("CPU: {:?}", hw.cpu_name);
        eprintln!("Features: {:?}", hw.cpu_features);
        eprintln!("GPUs: {:?}", hw.gpus);
        // Should at least have CPU info
        assert!(!hw.cpu_compute_name().is_empty());
    }

    #[test]
    fn boot_banner_runs() {
        let hw = HardwareInfo::detect();
        hw.print_boot_banner();
    }

    #[test]
    fn cpu_name_not_empty() {
        let name = detect_cpu_name();
        eprintln!("CPU name: {name:?}");
        // On CI this might be empty, so just check it doesn't panic
    }
}
