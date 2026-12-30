use std::{cmp::Reverse, collections::HashSet};

use crate::{
    error::DmpError,
    memory::{is_allocatable, layer_capacity, usable_bytes},
    proto::{LayerAssignment, LayerLocationTable, MemoryCategory, MemoryTier, WorkerHandshake},
    types::ModelMetadata,
};

const INITIAL_LLT_VERSION: u64 = 1;

#[derive(Debug, Clone, PartialEq)]
pub struct SolverConfig {
    /// Fraction of available memory held back for whatever the model's sizes do not count,
    /// such as the OS and other programs, in `0.0..1.0`.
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
#[derive(Clone)]
struct Slot<'a> {
    worker: &'a WorkerHandshake,
    category: MemoryCategory,
    bandwidth_mbps: u32,
    usable_bytes: u64,
    capacity: u64,
    layers: u32,
}

impl Slot<'_> {
    fn is_on(&self, worker: &WorkerHandshake) -> bool {
        self.worker.worker_id == worker.worker_id
    }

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
/// The worker with the last layers also has room for the output layer.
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

    let slots = collect_slots(model_meta, workers, config);
    let slots = place_layers(&slots, model_meta)?;
    Ok(LayerLocationTable {
        model_id: model_meta.model_id.clone(),
        quantization_format: model_meta.quantization_format.clone(),
        llt_version: INITIAL_LLT_VERSION,
        pipeline: build_pipeline(&slots),
    })
}

fn validate_model(model: &ModelMetadata) -> Result<(), DmpError> {
    if model.layer_bytes.is_empty() {
        return Err(DmpError::InvalidModel("it has no layers".into()));
    }
    if model.layer_bytes.contains(&0) {
        return Err(DmpError::InvalidModel(
            "every layer must have a size".into(),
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
            usable_bytes: usable_bytes(tier, config.safety_margin_pct),
            capacity: 0,
            layers: 0,
        })
        .collect();
    // Fastest tiers first, since that is where a runtime puts its buffers.
    slots.sort_by_key(|slot| (slot.category, Reverse(slot.bandwidth_mbps)));
    for worker in workers {
        let own = slots.iter_mut().filter(|slot| slot.is_on(worker));
        reserve(own, model.worker_bytes);
    }
    for slot in &mut slots {
        slot.capacity = layer_capacity(slot.usable_bytes, &model.layer_bytes);
    }
    slots.retain(Slot::has_room);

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

/// Takes memory from one worker's slots, moving on to the next when one is used up.
fn reserve<'a, 'b: 'a>(slots: impl Iterator<Item = &'a mut Slot<'b>>, mut bytes: u64) {
    for slot in slots {
        let taken = bytes.min(slot.usable_bytes);
        slot.usable_bytes -= taken;
        bytes -= taken;
    }
}

/// Shares out all layers, with room for the output layer on the worker that ends up last.
///
/// Which worker that is depends on the result, so each is tried as the last one, starting
/// from the end of the pipeline. Workers after it get nothing.
fn place_layers<'a>(slots: &[Slot<'a>], model: &ModelMetadata) -> Result<Vec<Slot<'a>>, DmpError> {
    let layer_count = model.layer_bytes.len() as u64;
    let mut usable_layers = 0;
    let mut last_is_idle = None;
    let mut end = slots.len();
    while let Some(last) = slots[..end].last() {
        let mut candidate = slots[..end].to_vec();
        let start = slots
            .iter()
            .position(|slot| slot.is_on(last.worker))
            .expect("the last slot is on this worker");
        let own = &mut candidate[start..];
        reserve(own.iter_mut(), model.output_bytes);
        for slot in own.iter_mut() {
            slot.capacity = layer_capacity(slot.usable_bytes, &model.layer_bytes);
        }
        end = start;
        if !own.iter().any(Slot::has_room) {
            continue;
        }
        let capacity = candidate
            .iter()
            .fold(0u64, |total, slot| total.saturating_add(slot.capacity));
        usable_layers = usable_layers.max(capacity);
        if capacity < layer_count {
            continue;
        }
        let mut shared = candidate.clone();
        distribute_layers(&mut shared, layer_count);
        if shared[start..].iter().any(|slot| slot.layers > 0) {
            return Ok(shared);
        }
        last_is_idle = Some((start, candidate));
    }

    // The other workers have room for every layer but not for the output as well, so the
    // last one has to take a layer that it would not get otherwise.
    let Some((start, mut candidate)) = last_is_idle else {
        return Err(DmpError::InsufficientClusterMemory {
            required_layers: layer_count,
            usable_layers,
        });
    };
    distribute_layers(&mut candidate[start..], 1);
    distribute_layers(&mut candidate, layer_count - 1);
    Ok(candidate)
}

/// Gives out layers one at a time to the cheapest slot in the best category with room.
/// Ties go to the earliest slot, which keeps the result deterministic.
fn distribute_layers(slots: &mut [Slot], layer_count: u64) {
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
