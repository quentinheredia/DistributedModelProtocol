use dmp_core::proto::{MemoryCategory, MemoryTier};
use sysinfo::{CpuRefreshKind, System};

use super::command;
use crate::{ComputeDevice, ProbeError};

const BYTES_PER_MIB: u64 = 1024 * 1024;
const BYTES_PER_GIB: u64 = 1024 * BYTES_PER_MIB;

struct MemoryReading {
    chip: String,
    total: u64,
    used: u64,
    /// `iogpu.wired_limit_mb`, where 0 means the macOS default.
    gpu_limit_mib: u64,
    swap_total: u64,
    swap_free: u64,
}

/// Apple Silicon shares one pool between CPU and GPU. It is split at the GPU's limit
/// into Category 1 and Category 2, so the same bytes are never counted twice.
/// Since the memory is shared, it does not matter which device does the computing.
pub(crate) async fn memory_tiers(_device: &ComputeDevice) -> Result<Vec<MemoryTier>, ProbeError> {
    let mut system = System::new()?;
    system.refresh_memory();
    system.refresh_cpu_list(CpuRefreshKind::nothing());
    let chip = crate::cpu_model(&system);
    let gpu_limit_mib = if is_apple_silicon(&chip) {
        let limit = command::run("/usr/sbin/sysctl", &["-n", "iogpu.wired_limit_mb"]).await?;
        limit.trim().parse().unwrap_or(0)
    } else {
        0
    };
    Ok(classify(&MemoryReading {
        chip,
        total: system.total_memory(),
        // sysinfo's available_memory() counts pages that apps are actively using on
        // macOS, so availability is derived from used memory instead.
        used: system.used_memory(),
        gpu_limit_mib,
        swap_total: system.total_swap(),
        swap_free: system.free_swap(),
    }))
}

fn classify(reading: &MemoryReading) -> Vec<MemoryTier> {
    let available = reading.total.saturating_sub(reading.used);
    let bandwidth_mbps = apple_bandwidth_mbps(&reading.chip);
    let mut tiers = Vec::new();

    let gpu_total = if is_apple_silicon(&reading.chip) {
        gpu_limit(reading)
    } else {
        0
    };
    let gpu_available = available.min(gpu_total);
    if gpu_total > 0 {
        tiers.push(MemoryTier {
            category: MemoryCategory::Cat1Gpu.into(),
            total_bytes: gpu_total,
            available_bytes: gpu_available,
            bandwidth_mbps,
            hardware_label: format!("{} GPU (unified)", reading.chip),
        });
    }
    tiers.push(MemoryTier {
        category: MemoryCategory::Cat2SysRam.into(),
        total_bytes: reading.total - gpu_total,
        available_bytes: available - gpu_available,
        bandwidth_mbps,
        hardware_label: "System RAM".into(),
    });
    // macOS creates swap files on demand, so this tier is absent until it has done so.
    if reading.swap_total > 0 {
        tiers.push(MemoryTier {
            category: MemoryCategory::Cat3NvmeSwap.into(),
            total_bytes: reading.swap_total,
            available_bytes: reading.swap_free.min(reading.swap_total),
            bandwidth_mbps: 0,
            hardware_label: "macOS swap".into(),
        });
    }
    tiers
}

/// The GPU's share of unified memory. The default split is not documented by Apple;
/// these fractions match what Metal reports as its recommended working set.
fn gpu_limit(reading: &MemoryReading) -> u64 {
    let limit = match reading.gpu_limit_mib {
        0 if reading.total <= 36 * BYTES_PER_GIB => reading.total / 3 * 2,
        0 => reading.total / 4 * 3,
        configured => configured.saturating_mul(BYTES_PER_MIB),
    };
    limit.min(reading.total)
}

fn is_apple_silicon(chip: &str) -> bool {
    chip.starts_with("Apple ")
}

/// Apple's published memory bandwidth in MB/s, or 0 when unknown. macOS does not report
/// it. Chips sold with two bandwidths use the lower one.
fn apple_bandwidth_mbps(chip: &str) -> u32 {
    match chip {
        "Apple M1" => 68_000,
        "Apple M2" | "Apple M3" => 100_000,
        "Apple M4" => 120_000,
        "Apple M5" => 153_000,
        "Apple M3 Pro" => 150_000,
        "Apple M1 Pro" | "Apple M2 Pro" => 200_000,
        "Apple M4 Pro" => 273_000,
        "Apple M3 Max" => 300_000,
        "Apple M1 Max" | "Apple M2 Max" => 400_000,
        "Apple M4 Max" => 410_000,
        "Apple M1 Ultra" | "Apple M2 Ultra" => 800_000,
        "Apple M3 Ultra" => 819_000,
        _ => 0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reading(total_gib: u64, used_gib: u64) -> MemoryReading {
        MemoryReading {
            chip: "Apple M2 Pro".into(),
            total: total_gib * BYTES_PER_GIB,
            used: used_gib * BYTES_PER_GIB,
            gpu_limit_mib: 0,
            swap_total: 0,
            swap_free: 0,
        }
    }

    fn available_gib(tiers: &[MemoryTier]) -> Vec<u64> {
        tiers
            .iter()
            .map(|t| t.available_bytes / BYTES_PER_GIB)
            .collect()
    }

    #[test]
    fn unified_memory_is_split_without_double_counting() {
        let tiers = classify(&reading(48, 4));
        assert_eq!(available_gib(&tiers), [36, 8]);
        assert_eq!(
            tiers.iter().map(|t| t.total_bytes).sum::<u64>(),
            48 * BYTES_PER_GIB
        );
    }

    #[test]
    fn a_busy_mac_offers_all_remaining_memory_as_gpu() {
        assert_eq!(available_gib(&classify(&reading(48, 40))), [8, 0]);
    }

    #[test]
    fn a_configured_gpu_limit_overrides_the_default() {
        let tiers = classify(&MemoryReading {
            gpu_limit_mib: 40 * 1024,
            ..reading(48, 0)
        });
        assert_eq!(available_gib(&tiers), [40, 8]);
    }

    #[test]
    fn intel_macs_have_no_gpu_tier() {
        let tiers = classify(&MemoryReading {
            chip: "Intel(R) Core(TM) i7".into(),
            ..reading(16, 6)
        });
        assert_eq!(tiers.len(), 1);
        assert_eq!(tiers[0].category(), MemoryCategory::Cat2SysRam);
    }

    #[test]
    fn existing_swap_is_category_3() {
        let tiers = classify(&MemoryReading {
            swap_total: 2 * BYTES_PER_GIB,
            swap_free: BYTES_PER_GIB,
            ..reading(48, 4)
        });
        assert_eq!(tiers[2].category(), MemoryCategory::Cat3NvmeSwap);
        assert_eq!(tiers[2].available_bytes, BYTES_PER_GIB);
    }
}
