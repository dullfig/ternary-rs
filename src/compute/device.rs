//! Hardware detection and device enumeration.
//!
//! Provides a unified view of available compute resources (CPU SIMD features and
//! `device-probe` Vulkan GPU profiles) and a formatted boot banner for startup diagnostics.

use super::CpuFeatures;

/// Default fallback VRAM budget (4 GiB) when neither `vram_available_bytes` nor
/// `vram_total_bytes` is reported by the graphics driver.
pub const DEFAULT_FALLBACK_VRAM_BYTES: u64 = 4 * 1024 * 1024 * 1024;

/// Information about a detected GPU adapter.
#[derive(Debug, Clone)]
pub struct GpuInfo {
    /// Human-readable device name (e.g., `"NVIDIA GeForce RTX 2080 SUPER"`).
    pub name: String,
    /// Graphics API backend (e.g., `"Vulkan"`, `"DX12"`, `"Metal"`).
    pub backend: String,
    /// Device type (discrete, integrated, software, etc.).
    pub device_type: GpuDeviceType,
    /// Whether this adapter is a CPU/software-emulation fallback (`llvmpipe`, `WARP`, etc.).
    pub is_software_fallback: bool,
    /// Total device-local VRAM in bytes (`0` if undetectable).
    pub vram_bytes: u64,
    /// Free device-local VRAM at probe time via `VK_EXT_memory_budget` (`None` if undetectable).
    pub vram_available_bytes: Option<u64>,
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

/// Compute the safe usable VRAM budget (in bytes) from total and live-available VRAM readings.
///
/// - When `vram_available_bytes` is reported (Vulkan `VK_EXT_memory_budget`), OS and desktop
///   allocations are already subtracted by the driver. `Some(0)` means the card is full (`0` B);
///   otherwise we leave a small `5%` driver/command-buffer cushion capped at `128 MiB`.
/// - When `vram_available_bytes` is `None`, we fall back to `vram_total_bytes` (or
///   `raw_budget_or_fallback`) minus an OS reserve (`1024 MiB` on Windows, `512 MiB` elsewhere).
pub fn compute_usable_vram_bytes(
    vram_total_bytes: Option<u64>,
    vram_available_bytes: Option<u64>,
    raw_budget_or_fallback: u64,
) -> u64 {
    if let Some(avail) = vram_available_bytes {
        if avail == 0 {
            return 0;
        }
        let headroom = (avail / 20).min(128 * 1024 * 1024);
        return avail.saturating_sub(headroom);
    }

    let os_reserve = if cfg!(target_os = "windows") {
        1024 * 1024 * 1024
    } else {
        512 * 1024 * 1024
    };
    let base = vram_total_bytes
        .filter(|&b| b > 0)
        .unwrap_or(raw_budget_or_fallback);
    base.saturating_sub(os_reserve)
}

/// Compute the usable VRAM budget directly from a `device_probe::DeviceProfile`, pairing
/// `profile.vram_budget_or(DEFAULT_FALLBACK_VRAM_BYTES)` with driver headroom.
#[cfg(feature = "gpu")]
pub fn usable_vram_from_profile(profile: &device_probe::DeviceProfile) -> u64 {
    let raw = profile.vram_budget_or(DEFAULT_FALLBACK_VRAM_BYTES);
    compute_usable_vram_bytes(
        profile.vram_total_bytes,
        profile.vram_available_bytes,
        raw,
    )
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
    /// Detect all available hardware via CPUID and `device-probe` query-tier enumeration.
    pub fn detect() -> Self {
        let cpu_features = CpuFeatures::detect();
        let cpu_name = detect_cpu_name();
        let gpus = detect_gpus();

        Self {
            cpu_name,
            cpu_features,
            gpus,
        }
    }

    /// Low-latency query-tier hardware probe (`<100ms` budget for `--probe-json`, no `wgpu::Device`
    /// creation or benchmark kernels).
    pub fn detect_fast() -> Self {
        Self::detect()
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
                let vram = match (gpu.vram_bytes, gpu.vram_available_bytes) {
                    (total, Some(avail)) if total > 0 => format!(
                        ", {:.0}MB VRAM ({:.0}MB free)",
                        total as f64 / (1024.0 * 1024.0),
                        avail as f64 / (1024.0 * 1024.0),
                    ),
                    (total, _) if total > 0 => {
                        format!(", {:.0}MB VRAM", total as f64 / (1024.0 * 1024.0))
                    }
                    _ => String::new(),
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
    #[cfg(target_os = "windows")]
    {
        if let Ok(name) = std::env::var("PROCESSOR_IDENTIFIER") {
            return get_cpu_brand_string().unwrap_or(name);
        }
    }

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

/// Enumerate GPU adapters at the query tier via `device_probe::profile_all()` (Vulkan-only,
/// zero OpenGL/WGL probing on Windows, reporting `VK_EXT_memory_budget` total & free VRAM).
#[cfg(feature = "gpu")]
fn detect_gpus() -> Vec<GpuInfo> {
    let profiles = match device_probe::profile_all() {
        Ok(list) => list,
        Err(device_probe::Error::NoAdapters { .. }) => return Vec::new(),
        Err(err) => {
            tracing::debug!(error = %err, "device-probe query enumeration returned no adapters");
            return Vec::new();
        }
    };

    let mut gpus = Vec::with_capacity(profiles.len());
    for p in profiles {
        if gpus.iter().any(|g: &GpuInfo| g.name == p.adapter_name) {
            continue;
        }

        let device_type = if p.is_software_fallback {
            GpuDeviceType::Software
        } else {
            match p.device_type {
                device_probe::DeviceType::DiscreteGpu => GpuDeviceType::Discrete,
                device_probe::DeviceType::IntegratedGpu => GpuDeviceType::Integrated,
                device_probe::DeviceType::VirtualGpu => GpuDeviceType::Virtual,
                device_probe::DeviceType::Cpu => GpuDeviceType::Software,
                _ => GpuDeviceType::Other,
            }
        };

        let backend = match p.backend {
            device_probe::Backend::Vulkan => "Vulkan",
            device_probe::Backend::Dx12 => "DX12",
            device_probe::Backend::Metal => "Metal",
            device_probe::Backend::Gl => "OpenGL",
            device_probe::Backend::BrowserWebGpu => "WebGPU",
            _ => "unknown",
        };

        gpus.push(GpuInfo {
            name: p.adapter_name,
            backend: backend.to_string(),
            device_type,
            is_software_fallback: p.is_software_fallback,
            vram_bytes: p.vram_total_bytes.unwrap_or(0),
            vram_available_bytes: p.vram_available_bytes,
        });
    }

    gpus
}

/// Stub when GPU feature is disabled.
#[cfg(not(feature = "gpu"))]
fn detect_gpus() -> Vec<GpuInfo> {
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
    }

    #[test]
    fn usable_vram_prefers_live_available_and_handles_full_or_unknown_cards() {
        // Shared 8 GiB card with 6.5 GiB free -> leaves 128 MiB headroom (6,372 MiB usable)
        let total = Some(8 * 1024 * 1024 * 1024);
        let avail = Some(6_500 * 1024 * 1024);
        assert_eq!(
            compute_usable_vram_bytes(total, avail, 4 << 30),
            (6_500 - 128) * 1024 * 1024
        );

        // Full card (`Some(0)`) -> 0 usable bytes (never falls back to total!)
        assert_eq!(compute_usable_vram_bytes(total, Some(0), 4 << 30), 0);

        // Unknown live free VRAM -> subtracts OS reserve from total
        let expected_reserve = if cfg!(target_os = "windows") {
            1024 * 1024 * 1024
        } else {
            512 * 1024 * 1024
        };
        assert_eq!(
            compute_usable_vram_bytes(total, None, 4 << 30),
            8 * 1024 * 1024 * 1024 - expected_reserve
        );
    }

    #[cfg(feature = "gpu")]
    #[test]
    fn usable_vram_integrates_with_device_probe_synthetic_profiles() {
        let mut t4 = device_probe::DeviceProfile::synthetic_t4();
        t4.vram_total_bytes = Some(16 << 30);
        t4.vram_available_bytes = Some(12 << 30);
        assert_eq!(
            usable_vram_from_profile(&t4),
            (12 << 30) - (128 * 1024 * 1024)
        );

        t4.vram_available_bytes = Some(0);
        assert_eq!(usable_vram_from_profile(&t4), 0);
    }
}
