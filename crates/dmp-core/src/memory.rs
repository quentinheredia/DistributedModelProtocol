use crate::proto::{MemoryCategory, MemoryTier};

const PPM: u128 = 1_000_000;

/// Whether layers may ever be placed in this category. Category 4 never qualifies.
pub(crate) fn is_allocatable(category: MemoryCategory, allow_cat3_overflow: bool) -> bool {
    match category {
        MemoryCategory::Cat1Gpu | MemoryCategory::Cat2SysRam => true,
        MemoryCategory::Cat3NvmeSwap => allow_cat3_overflow,
        MemoryCategory::Cat4Legacy | MemoryCategory::Unspecified => false,
    }
}

/// Whole layers that fit in a tier once the safety margin is held back.
pub(crate) fn layer_capacity(tier: &MemoryTier, bytes_per_layer: u64, safety_margin: f32) -> u64 {
    // Integer parts-per-million, because 0.15_f32 is slightly more than 15 percent.
    let reserved_ppm = (f64::from(safety_margin) * PPM as f64).round() as u128;
    let usable_bytes = u128::from(tier.available_bytes) * (PPM - reserved_ppm) / PPM;
    usable_bytes as u64 / bytes_per_layer
}
