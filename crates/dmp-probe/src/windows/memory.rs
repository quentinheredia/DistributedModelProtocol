use dmp_core::proto::{MemoryCategory, MemoryTier};
use sysinfo::System;

use super::system_calls::{self, GraphicsAdapter};
use crate::{ComputeDevice, ProbeError};

struct MemoryReading {
    total: u64,
    available: u64,
    page_file_total: u64,
    page_file_free: u64,
}

pub(crate) async fn memory_tiers(device: &ComputeDevice) -> Result<Vec<MemoryTier>, ProbeError> {
    let gpus = match device {
        ComputeDevice::Any => system_calls::graphics_adapters()?,
        _ => Vec::new(),
    };
    let mut system = System::new()?;
    system.refresh_memory();
    let reading = MemoryReading {
        total: system.total_memory(),
        available: system.available_memory(),
        page_file_total: system.total_swap(),
        page_file_free: system.free_swap(),
    };
    Ok(classify(device, gpus, &reading))
}

/// llama.cpp runs all of a worker's layers either on the GPU or on the processor, so only
/// the memory of the one in use is offered when it is known.
fn classify(
    device: &ComputeDevice,
    gpus: Vec<GraphicsAdapter>,
    reading: &MemoryReading,
) -> Vec<MemoryTier> {
    match device {
        ComputeDevice::Gpu {
            label,
            total_bytes,
            available_bytes,
        } => vec![gpu_tier(label, *total_bytes, *available_bytes)],
        ComputeDevice::Cpu => system_tiers(reading),
        ComputeDevice::Any => {
            // Integrated graphics have next to no memory of their own; they use system RAM.
            let mut tiers: Vec<_> = gpus
                .into_iter()
                .filter(|gpu| gpu.dedicated_bytes >= MIN_DISCRETE_BYTES)
                .map(|gpu| gpu_tier(&gpu.name, gpu.dedicated_bytes, gpu.available_bytes))
                .collect();
            tiers.extend(system_tiers(reading));
            tiers
        }
    }
}

const MIN_DISCRETE_BYTES: u64 = 2 * 1024 * 1024 * 1024;

fn gpu_tier(label: &str, total_bytes: u64, available_bytes: u64) -> MemoryTier {
    MemoryTier {
        category: MemoryCategory::Cat1Gpu.into(),
        total_bytes,
        available_bytes: available_bytes.min(total_bytes),
        bandwidth_mbps: gpu_bandwidth_mbps(label),
        hardware_label: label.to_owned(),
    }
}

fn system_tiers(reading: &MemoryReading) -> Vec<MemoryTier> {
    let mut tiers = vec![MemoryTier {
        category: MemoryCategory::Cat2SysRam.into(),
        total_bytes: reading.total,
        available_bytes: reading.available.min(reading.total),
        // Windows does not report it: the speed of the modules alone does not tell how
        // many channels they fill.
        bandwidth_mbps: 0,
        hardware_label: "System RAM".into(),
    }];
    if reading.page_file_total > 0 {
        tiers.push(MemoryTier {
            category: MemoryCategory::Cat3NvmeSwap.into(),
            total_bytes: reading.page_file_total,
            available_bytes: reading.page_file_free.min(reading.page_file_total),
            bandwidth_mbps: 0,
            hardware_label: "Windows page file".into(),
        });
    }
    tiers
}

/// Published memory bandwidth of common desktop cards in MB/s, or 0 when unknown.
/// Cards sold with two bandwidths use the lower one. Laptop versions are slower and have
/// names of their own, so they are not matched.
fn gpu_bandwidth_mbps(name: &str) -> u32 {
    let model = name.trim().trim_start_matches("NVIDIA ");
    match model {
        "GeForce RTX 3060" => 240_000,
        "GeForce RTX 3070" => 448_000,
        "GeForce RTX 3080" => 760_000,
        "GeForce RTX 3090" => 936_000,
        "GeForce RTX 4060" => 272_000,
        "GeForce RTX 4060 Ti" => 288_000,
        "GeForce RTX 4070" | "GeForce RTX 4070 SUPER" | "GeForce RTX 4070 Ti" => 504_000,
        "GeForce RTX 4070 Ti SUPER" => 672_000,
        "GeForce RTX 4080" => 716_000,
        "GeForce RTX 4080 SUPER" => 736_000,
        "GeForce RTX 4090" => 1_008_000,
        "GeForce RTX 5060" | "GeForce RTX 5060 Ti" => 448_000,
        "GeForce RTX 5070" => 672_000,
        "GeForce RTX 5070 Ti" => 896_000,
        "GeForce RTX 5080" => 960_000,
        "GeForce RTX 5090" => 1_792_000,
        _ => 0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const GIB: u64 = 1024 * 1024 * 1024;

    fn reading() -> MemoryReading {
        MemoryReading {
            total: 32 * GIB,
            available: 20 * GIB,
            page_file_total: 8 * GIB,
            page_file_free: 7 * GIB,
        }
    }

    fn adapter(name: &str, dedicated_bytes: u64) -> GraphicsAdapter {
        GraphicsAdapter {
            name: name.into(),
            dedicated_bytes,
            available_bytes: dedicated_bytes,
        }
    }

    fn categories(tiers: &[MemoryTier]) -> Vec<MemoryCategory> {
        tiers.iter().map(MemoryTier::category).collect()
    }

    #[test]
    fn everything_is_reported_while_the_device_is_unknown() {
        let gpus = vec![adapter("NVIDIA GeForce RTX 4070", 12 * GIB)];
        let tiers = classify(&ComputeDevice::Any, gpus, &reading());
        assert_eq!(
            categories(&tiers),
            [
                MemoryCategory::Cat1Gpu,
                MemoryCategory::Cat2SysRam,
                MemoryCategory::Cat3NvmeSwap
            ]
        );
        assert_eq!(tiers[0].bandwidth_mbps, 504_000);
    }

    #[test]
    fn integrated_graphics_are_not_counted_on_top_of_system_memory() {
        let gpus = vec![adapter("Intel(R) UHD Graphics", GIB / 8)];
        let tiers = classify(&ComputeDevice::Any, gpus, &reading());
        assert_eq!(tiers[0].category(), MemoryCategory::Cat2SysRam);
    }

    #[test]
    fn a_gpu_worker_offers_only_gpu_memory() {
        let device = ComputeDevice::Gpu {
            label: "NVIDIA GeForce RTX 4070".into(),
            total_bytes: 12 * GIB,
            available_bytes: 11 * GIB,
        };
        let tiers = classify(&device, Vec::new(), &reading());
        assert_eq!(categories(&tiers), [MemoryCategory::Cat1Gpu]);
        assert_eq!(tiers[0].available_bytes, 11 * GIB);
    }

    #[test]
    fn a_processor_worker_offers_no_gpu_memory() {
        let tiers = classify(&ComputeDevice::Cpu, Vec::new(), &reading());
        assert_eq!(tiers[0].category(), MemoryCategory::Cat2SysRam);
        assert_eq!(tiers[0].available_bytes, 20 * GIB);
    }

    #[test]
    fn laptop_cards_are_not_mistaken_for_desktop_ones() {
        assert_eq!(gpu_bandwidth_mbps("NVIDIA GeForce RTX 4070 Laptop GPU"), 0);
    }
}
