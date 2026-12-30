use std::{cmp::Reverse, collections::HashSet};

use crate::{
    error::DmpError,
    memory::{is_allocatable, layer_capacity},
    proto::{LayerAssignment, LayerLocationTable, MemoryCategory, MemoryTier, WorkerHandshake},
    types::ModelMetadata,
};

const INITIAL_LLT_VERSION: u64 = 1;

#[derive(Debug, Clone, PartialEq)]
pub struct SolverConfig {
    /// Fraction of available memory reserved for the OS and KV cache, in `0.0..1.0`.
    pub safety_margin_pct: f32,
    /// Whether NVMe or virtual RAM may be used once Categories 1 and 2 are full.
    pub allow_cat3_overflow: bool,
    /// Workers further away than this are left out of the pipeline.
    pub max_wireless_hops: u8,
}

impl Default for SolverConfig {
    fn default() -> Self {
        Self {
            safety_margin_pct: 0.15,
            allow_cat3_overflow: true,
            max_wireless_hops: 2,
        }
    }
}

/// One memory tier on one worker, and how many layers it has been given.
struct Slot<'a> {
    worker: &'a WorkerHandshake,
    category: MemoryCategory,
    bandwidth_mbps: u32,
    capacity: u64,
    layers: u32,
}

impl Slot<'_> {
    fn has_room(&self) -> bool {
        u64::from(self.layers) < self.capacity
    }

    /// Relative cost if this slot took one more layer, as an exact fraction.
    /// Unknown (zero) bandwidth counts as the slowest possible tier.
    fn next_layer_cost(&self) -> (u128, u128) {
        let layers = u128::from(self.layers) + 1;
        let distance = u128::from(wireless_hops(self.worker)) + 1;
        (layers * distance, u128::from(self.bandwidth_mbps.max(1)))
    }
}

/// Computes a deterministic Layer Location Table from the active workers.
///
/// Categories are filled strictly in order (GPU, RAM, then NVMe). Within a category,
/// layers are shared in proportion to bandwidth, discounted by wireless hops.
/// Layers are numbered from 1. An empty `next_hop_endpoint` means "return to the Host".
/// The table is always version 1; callers that recompute it must raise the version.
pub fn solve_llt(
    model_meta: &ModelMetadata,
    workers: &[WorkerHandshake],
    config: &SolverConfig,
) -> Result<LayerLocationTable, DmpError> {
    validate_model(model_meta)?;
    validate_config(config)?;
    validate_workers(workers)?;

    let mut slots = collect_slots(model_meta, workers, config);
    let usable_layers = slots
        .iter()
        .fold(0u64, |total, slot| total.saturating_add(slot.capacity));
    if usable_layers < u64::from(model_meta.layer_count) {
        return Err(DmpError::InsufficientClusterMemory {
            required_layers: model_meta.layer_count,
            usable_layers,
        });
    }

    distribute_layers(&mut slots, model_meta.layer_count);
    Ok(LayerLocationTable {
        model_id: model_meta.model_id.clone(),
        quantization_format: model_meta.quantization_format.clone(),
        llt_version: INITIAL_LLT_VERSION,
        pipeline: build_pipeline(&slots),
    })
}

fn validate_model(model: &ModelMetadata) -> Result<(), DmpError> {
    if model.layer_count == 0 {
        return Err(DmpError::InvalidModel(
            "layer_count must be positive".into(),
        ));
    }
    if model.bytes_per_layer == 0 {
        return Err(DmpError::InvalidModel(
            "bytes_per_layer must be positive".into(),
        ));
    }
    Ok(())
}

fn validate_config(config: &SolverConfig) -> Result<(), DmpError> {
    if !(0.0..1.0).contains(&config.safety_margin_pct) {
        return Err(DmpError::InvalidConfig(
            "safety_margin_pct must be at least 0 and below 1".into(),
        ));
    }
    Ok(())
}

fn validate_workers(workers: &[WorkerHandshake]) -> Result<(), DmpError> {
    let mut seen = HashSet::new();
    for worker in workers {
        validate_handshake(worker)?;
        if !seen.insert(&worker.worker_id) {
            return Err(invalid_telemetry(
                worker,
                "worker_id is used more than once",
            ));
        }
    }
    Ok(())
}

/// Checks that a single handshake is usable by the solver.
pub fn validate_handshake(worker: &WorkerHandshake) -> Result<(), DmpError> {
    let overstated = |tier: &MemoryTier| tier.available_bytes > tier.total_bytes;
    let reason = if worker.worker_id.is_empty() {
        "worker_id is empty"
    } else if worker.tensor_endpoint.is_empty() {
        "tensor_endpoint is empty"
    } else if worker.network.is_none() {
        "network telemetry is missing"
    } else if worker.memory_tiers.iter().any(overstated) {
        "a memory tier reports more available than total bytes"
    } else {
        return Ok(());
    };
    Err(invalid_telemetry(worker, reason))
}

fn invalid_telemetry(worker: &WorkerHandshake, reason: &str) -> DmpError {
    DmpError::InvalidTelemetry {
        worker_id: worker.worker_id.clone(),
        reason: reason.into(),
    }
}

/// Returns usable slots in pipeline order, with each worker's slots adjacent so that
/// activations never return to a worker they have already left.
fn collect_slots<'a>(
    model: &ModelMetadata,
    workers: &'a [WorkerHandshake],
    config: &SolverConfig,
) -> Vec<Slot<'a>> {
    let mut slots: Vec<Slot> = workers
        .iter()
        .filter(|worker| wireless_hops(worker) <= u32::from(config.max_wireless_hops))
        .flat_map(|worker| worker.memory_tiers.iter().map(move |tier| (worker, tier)))
        .filter(|(_, tier)| is_allocatable(tier.category(), config.allow_cat3_overflow))
        .map(|(worker, tier)| Slot {
            worker,
            category: tier.category(),
            bandwidth_mbps: tier.bandwidth_mbps,
            capacity: layer_capacity(tier, model.bytes_per_layer, config.safety_margin_pct),
            layers: 0,
        })
        .filter(|slot| slot.capacity > 0)
        .collect();

    let gpu_workers: HashSet<&str> = slots
        .iter()
        .filter(|slot| slot.category == MemoryCategory::Cat1Gpu)
        .map(|slot| slot.worker.worker_id.as_str())
        .collect();
    slots.sort_by_key(|slot| {
        let worker_id = slot.worker.worker_id.as_str();
        (
            !gpu_workers.contains(worker_id),
            wireless_hops(slot.worker),
            worker_id,
            slot.category,
            Reverse(slot.bandwidth_mbps),
        )
    });
    slots
}

/// Gives out layers one at a time to the cheapest slot in the best category with room.
/// Ties go to the earliest slot, which keeps the result deterministic.
fn distribute_layers(slots: &mut [Slot], layer_count: u32) {
    for _ in 0..layer_count {
        let cheapest = slots
            .iter_mut()
            .filter(|slot| slot.has_room())
            .min_by(|a, b| {
                let (a_cost, a_bandwidth) = a.next_layer_cost();
                let (b_cost, b_bandwidth) = b.next_layer_cost();
                a.category
                    .cmp(&b.category)
                    .then_with(|| (a_cost * b_bandwidth).cmp(&(b_cost * a_bandwidth)))
            })
            .expect("total capacity was checked before distribution");
        cheapest.layers += 1;
    }
}

fn build_pipeline(slots: &[Slot]) -> Vec<LayerAssignment> {
    let used: Vec<&Slot> = slots.iter().filter(|slot| slot.layers > 0).collect();
    let mut pipeline: Vec<LayerAssignment> = Vec::new();
    let mut next_layer = 1;

    for (index, slot) in used.iter().enumerate() {
        let worker_id = &slot.worker.worker_id;
        let end_layer = next_layer + (slot.layers - 1);
        match pipeline.last_mut() {
            // Two pools of the same category on one worker form a single block.
            Some(last) if last.worker_id == *worker_id && last.target_tier() == slot.category => {
                last.end_layer = end_layer;
            }
            _ => pipeline.push(LayerAssignment {
                worker_id: worker_id.clone(),
                start_layer: next_layer,
                end_layer,
                target_tier: slot.category.into(),
                next_hop_endpoint: used[index..]
                    .iter()
                    .find(|later| later.worker.worker_id != *worker_id)
                    .map(|later| later.worker.tensor_endpoint.clone())
                    .unwrap_or_default(),
                tensor_endpoint: slot.worker.tensor_endpoint.clone(),
            }),
        }
        next_layer = end_layer.saturating_add(1);
    }
    pipeline
}

fn wireless_hops(worker: &WorkerHandshake) -> u32 {
    worker
        .network
        .as_ref()
        .map_or(0, |network| network.wireless_hops)
}
