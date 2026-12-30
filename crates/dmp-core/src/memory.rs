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

/// Bytes of a tier that may be used once the safety margin is held back.
pub(crate) fn usable_bytes(tier: &MemoryTier, safety_margin: f32) -> u64 {
    // Integer parts-per-million, because 0.15_f32 is slightly more than 15 percent.
    let reserved_ppm = (f64::from(safety_margin) * PPM as f64).round() as u128;
    (u128::from(tier.available_bytes) * (PPM - reserved_ppm) / PPM) as u64
}

/// The most consecutive layers that fit, wherever in the model they start.
///
/// Which layers a tier receives is only known after all of them are shared out, so the
/// answer must hold for the largest run of layers, not just for an average one.
pub(crate) fn layer_capacity(usable_bytes: u64, layer_bytes: &[u64]) -> u64 {
    let mut capacity = layer_bytes.len();
    let mut end = 0;
    let mut run_bytes = 0;
    for (start, first_layer) in layer_bytes.iter().enumerate() {
        while let Some(next) = layer_bytes.get(end) {
            // `run_bytes` never exceeds `usable_bytes`, so this cannot overflow.
            if *next > usable_bytes - run_bytes {
                break;
            }
            run_bytes += next;
            end += 1;
        }
        if end == layer_bytes.len() {
            break;
        }
        capacity = capacity.min(end - start);
        if capacity == 0 {
            break;
        }
        run_bytes -= first_layer;
    }
    capacity as u64
}
