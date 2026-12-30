use crate::{
    DmpError, ModelMetadata, SolverConfig,
    proto::{
        LayerAssignment, LayerLocationTable, MemoryCategory, MemoryTier, NetworkTelemetry,
        WorkerHandshake,
    },
    solve_llt,
};

use MemoryCategory::{Cat1Gpu, Cat2SysRam, Cat3NvmeSwap, Cat4Legacy};

const LAYER: u64 = 1_000;

fn model(layer_count: usize) -> ModelMetadata {
    ModelMetadata {
        model_id: "test-model".into(),
        quantization_format: "Q4_K_M".into(),
        layer_bytes: vec![LAYER; layer_count],
        output_bytes: 0,
        worker_bytes: 0,
    }
}

fn no_margin() -> SolverConfig {
    SolverConfig {
        safety_margin_pct: 0.0,
        ..SolverConfig::default()
    }
}

fn tier(category: MemoryCategory, layers: u64, bandwidth_mbps: u32) -> MemoryTier {
    MemoryTier {
        category: category.into(),
        total_bytes: layers * LAYER,
        available_bytes: layers * LAYER,
        bandwidth_mbps,
        hardware_label: String::new(),
    }
}

fn worker(id: &str, wireless_hops: u32, memory_tiers: Vec<MemoryTier>) -> WorkerHandshake {
    WorkerHandshake {
        worker_id: id.into(),
        tensor_endpoint: format!("{id}:9001"),
        memory_tiers,
        network: Some(NetworkTelemetry {
            wireless_hops,
            ..Default::default()
        }),
        ..Default::default()
    }
}

/// The cluster named in docs/PROGRESS.md: RTX 4070 desktop, two phones, a SATA laptop.
fn reference_cluster() -> Vec<WorkerHandshake> {
    vec![
        worker("laptop", 1, vec![tier(Cat4Legacy, 500, 500)]),
        worker("phone-b", 1, vec![tier(Cat2SysRam, 20, 25_600)]),
        worker("phone-a", 1, vec![tier(Cat2SysRam, 20, 51_200)]),
        worker("desktop", 0, vec![tier(Cat1Gpu, 20, 504_000)]),
    ]
}

fn layers_on(llt: &LayerLocationTable, worker_id: &str) -> u32 {
    llt.pipeline
        .iter()
        .filter(|a| a.worker_id == worker_id)
        .map(|a| a.end_layer - a.start_layer + 1)
        .sum()
}

fn assignment(id: &str, layers: (u32, u32), tier: MemoryCategory, next: &str) -> LayerAssignment {
    LayerAssignment {
        worker_id: id.into(),
        start_layer: layers.0,
        end_layer: layers.1,
        target_tier: tier.into(),
        next_hop_endpoint: next.into(),
        tensor_endpoint: format!("{id}:9001"),
    }
}

#[test]
fn reference_cluster_fills_gpu_then_shares_ram_by_bandwidth() {
    let llt = solve_llt(&model(32), &reference_cluster(), &no_margin()).unwrap();
    assert_eq!(
        llt.pipeline,
        [
            assignment("desktop", (1, 20), Cat1Gpu, "phone-a:9001"),
            assignment("phone-a", (21, 28), Cat2SysRam, "phone-b:9001"),
            assignment("phone-b", (29, 32), Cat2SysRam, ""),
        ]
    );
}

#[test]
fn result_does_not_depend_on_worker_order() {
    let mut reversed = reference_cluster();
    reversed.reverse();
    assert_eq!(
        solve_llt(&model(32), &reference_cluster(), &no_margin()),
        solve_llt(&model(32), &reversed, &no_margin())
    );
}

#[test]
fn category_4_never_counts_towards_capacity() {
    assert_eq!(
        solve_llt(&model(61), &reference_cluster(), &no_margin()),
        Err(DmpError::InsufficientClusterMemory {
            required_layers: 61,
            usable_layers: 60,
        })
    );
}

#[test]
fn model_that_exactly_fits_is_accepted() {
    let llt = solve_llt(&model(60), &reference_cluster(), &no_margin()).unwrap();
    assert_eq!(llt.pipeline.last().unwrap().end_layer, 60);
}

#[test]
fn default_margin_reserves_15_percent() {
    let workers = [worker("a", 0, vec![tier(Cat2SysRam, 100, 1)])];
    assert_eq!(
        solve_llt(&model(86), &workers, &SolverConfig::default()),
        Err(DmpError::InsufficientClusterMemory {
            required_layers: 86,
            usable_layers: 85,
        })
    );
}

#[test]
fn category_3_is_untouched_while_ram_has_room() {
    let workers = [
        worker("a", 0, vec![tier(Cat3NvmeSwap, 50, 900_000)]),
        worker("b", 1, vec![tier(Cat2SysRam, 10, 1)]),
    ];
    let llt = solve_llt(&model(10), &workers, &no_margin()).unwrap();
    assert_eq!(layers_on(&llt, "a"), 0);
}

#[test]
fn category_3_takes_only_the_overflow() {
    let workers = [worker(
        "a",
        0,
        vec![tier(Cat3NvmeSwap, 5, 1_800), tier(Cat2SysRam, 10, 25_600)],
    )];
    let llt = solve_llt(&model(12), &workers, &no_margin()).unwrap();
    assert_eq!(
        llt.pipeline,
        [
            assignment("a", (1, 10), Cat2SysRam, ""),
            assignment("a", (11, 12), Cat3NvmeSwap, ""),
        ]
    );
}

#[test]
fn category_3_can_be_disabled() {
    let workers = [worker("a", 0, vec![tier(Cat3NvmeSwap, 5, 1)])];
    let config = SolverConfig {
        allow_cat3_overflow: false,
        ..no_margin()
    };
    assert!(matches!(
        solve_llt(&model(1), &workers, &config),
        Err(DmpError::InsufficientClusterMemory { .. })
    ));
}

#[test]
fn extra_hops_reduce_a_workers_share() {
    let workers = [
        worker("near", 0, vec![tier(Cat2SysRam, 100, 1_000)]),
        worker("far", 1, vec![tier(Cat2SysRam, 100, 1_000)]),
    ];
    let llt = solve_llt(&model(30), &workers, &no_margin()).unwrap();
    assert_eq!((layers_on(&llt, "near"), layers_on(&llt, "far")), (20, 10));
}

#[test]
fn workers_beyond_the_hop_limit_are_skipped() {
    let workers = [
        worker("ok", 2, vec![tier(Cat2SysRam, 10, 1)]),
        worker("too-far", 3, vec![tier(Cat1Gpu, 10, 1_000)]),
    ];
    let llt = solve_llt(&model(10), &workers, &no_margin()).unwrap();
    assert_eq!(layers_on(&llt, "ok"), 10);
}

#[test]
fn a_worker_is_visited_once_even_when_it_uses_two_tiers() {
    let workers = [
        worker("a", 0, vec![tier(Cat1Gpu, 2, 9), tier(Cat2SysRam, 2, 1)]),
        worker("b", 0, vec![tier(Cat1Gpu, 2, 9), tier(Cat2SysRam, 2, 1)]),
    ];
    let llt = solve_llt(&model(8), &workers, &no_margin()).unwrap();
    assert_eq!(
        llt.pipeline,
        [
            assignment("a", (1, 2), Cat1Gpu, "b:9001"),
            assignment("a", (3, 4), Cat2SysRam, "b:9001"),
            assignment("b", (5, 6), Cat1Gpu, ""),
            assignment("b", (7, 8), Cat2SysRam, ""),
        ]
    );
}

#[test]
fn matching_pools_on_one_worker_merge_into_one_block() {
    let workers = [worker(
        "a",
        0,
        vec![tier(Cat1Gpu, 4, 9), tier(Cat1Gpu, 4, 9)],
    )];
    let llt = solve_llt(&model(8), &workers, &no_margin()).unwrap();
    assert_eq!(llt.pipeline, [assignment("a", (1, 8), Cat1Gpu, "")]);
}

#[test]
fn duplicate_worker_ids_are_rejected() {
    let workers = [worker("a", 0, vec![]), worker("a", 0, vec![])];
    assert!(matches!(
        solve_llt(&model(1), &workers, &no_margin()),
        Err(DmpError::InvalidTelemetry { .. })
    ));
}

#[test]
fn a_nan_margin_is_rejected() {
    let config = SolverConfig {
        safety_margin_pct: f32::NAN,
        ..no_margin()
    };
    assert!(matches!(
        solve_llt(&model(1), &reference_cluster(), &config),
        Err(DmpError::InvalidConfig(_))
    ));
}

/// Layers 1, 3, 5... need one unit of memory and layers 2, 4, 6... need three.
fn uneven_model(layer_count: usize) -> ModelMetadata {
    ModelMetadata {
        layer_bytes: [LAYER, 3 * LAYER].repeat(layer_count.div_ceil(2))[..layer_count].to_vec(),
        ..model(layer_count)
    }
}

/// Checks a table against the memory of each worker, counting everything it must hold.
fn assert_nothing_is_overfilled(
    llt: &LayerLocationTable,
    model: &ModelMetadata,
    workers: &[WorkerHandshake],
) {
    let last = &llt.pipeline.last().unwrap().worker_id;
    for worker in workers {
        let layers: u64 = llt
            .pipeline
            .iter()
            .filter(|block| block.worker_id == worker.worker_id)
            .flat_map(|block| block.start_layer..=block.end_layer)
            .map(|layer| model.layer_bytes[layer as usize - 1])
            .sum();
        if layers == 0 {
            continue;
        }
        let output = if worker.worker_id == *last {
            model.output_bytes
        } else {
            0
        };
        let available: u64 = worker.memory_tiers.iter().map(|t| t.available_bytes).sum();
        let needed = layers + output + model.worker_bytes;
        assert!(needed <= available, "{}: {needed}", worker.worker_id);
    }
}

#[test]
fn uneven_layers_fit_wherever_they_land() {
    let workers = [
        worker("a", 0, vec![tier(Cat2SysRam, 8, 1)]),
        worker("b", 0, vec![tier(Cat2SysRam, 8, 1)]),
    ];
    let model = uneven_model(8);
    let llt = solve_llt(&model, &workers, &no_margin()).unwrap();
    assert_nothing_is_overfilled(&llt, &model, &workers);
    assert_eq!((layers_on(&llt, "a"), layers_on(&llt, "b")), (4, 4));
}

#[test]
fn a_run_of_large_layers_limits_a_worker() {
    // Two of the three-unit layers in a row never fit, although seven small ones would.
    let model = ModelMetadata {
        layer_bytes: [vec![LAYER; 7], vec![3 * LAYER; 2]].concat(),
        ..model(9)
    };
    let workers = [worker("a", 0, vec![tier(Cat2SysRam, 5, 1)])];
    assert_eq!(
        solve_llt(&model, &workers, &no_margin()),
        Err(DmpError::InsufficientClusterMemory {
            required_layers: 9,
            usable_layers: 1,
        })
    );
}

#[test]
fn the_output_layer_takes_room_on_the_last_worker_only() {
    let workers = [
        worker("a", 0, vec![tier(Cat2SysRam, 10, 1)]),
        worker("b", 0, vec![tier(Cat2SysRam, 10, 1)]),
    ];
    let model = ModelMetadata {
        output_bytes: 4 * LAYER,
        ..model(16)
    };
    let llt = solve_llt(&model, &workers, &no_margin()).unwrap();
    assert_nothing_is_overfilled(&llt, &model, &workers);
    assert_eq!((layers_on(&llt, "a"), layers_on(&llt, "b")), (10, 6));
}

#[test]
fn an_unused_worker_does_not_hold_the_output_layer() {
    let workers = [
        worker("gpu", 0, vec![tier(Cat1Gpu, 10, 1)]),
        worker("ram", 0, vec![tier(Cat2SysRam, 10, 1)]),
    ];
    let model = ModelMetadata {
        output_bytes: 2 * LAYER,
        ..model(8)
    };
    let llt = solve_llt(&model, &workers, &no_margin()).unwrap();
    assert_eq!(layers_on(&llt, "gpu"), 8);
}

#[test]
fn a_layer_moves_when_only_the_output_layer_does_not_fit() {
    let workers = [
        worker("gpu", 0, vec![tier(Cat1Gpu, 10, 1)]),
        worker("ram", 0, vec![tier(Cat2SysRam, 10, 1)]),
    ];
    let model = ModelMetadata {
        output_bytes: 2 * LAYER,
        ..model(10)
    };
    let llt = solve_llt(&model, &workers, &no_margin()).unwrap();
    assert_nothing_is_overfilled(&llt, &model, &workers);
    assert_eq!((layers_on(&llt, "gpu"), layers_on(&llt, "ram")), (9, 1));
}

#[test]
fn a_worker_too_small_for_the_output_layer_is_left_out() {
    let workers = [
        worker("a", 0, vec![tier(Cat2SysRam, 10, 1)]),
        worker("b", 0, vec![tier(Cat2SysRam, 2, 1)]),
    ];
    let model = ModelMetadata {
        output_bytes: 3 * LAYER,
        ..model(7)
    };
    let llt = solve_llt(&model, &workers, &no_margin()).unwrap();
    assert_eq!(layers_on(&llt, "a"), 7);
}

#[test]
fn every_used_worker_keeps_room_for_its_buffers() {
    let workers = [
        worker("a", 0, vec![tier(Cat2SysRam, 10, 1)]),
        worker("b", 0, vec![tier(Cat2SysRam, 10, 1)]),
    ];
    let model = |layer_count| ModelMetadata {
        worker_bytes: 3 * LAYER,
        output_bytes: LAYER,
        ..model(layer_count)
    };
    let llt = solve_llt(&model(13), &workers, &no_margin()).unwrap();
    assert_nothing_is_overfilled(&llt, &model(13), &workers);
    assert_eq!(
        solve_llt(&model(14), &workers, &no_margin()),
        Err(DmpError::InsufficientClusterMemory {
            required_layers: 14,
            usable_layers: 13,
        })
    );
}

#[test]
fn buffers_larger_than_one_tier_continue_in_the_next() {
    let workers = [worker(
        "a",
        0,
        vec![tier(Cat1Gpu, 2, 9), tier(Cat2SysRam, 10, 1)],
    )];
    let model = ModelMetadata {
        worker_bytes: 5 * LAYER,
        ..model(7)
    };
    let llt = solve_llt(&model, &workers, &no_margin()).unwrap();
    assert_eq!(llt.pipeline, [assignment("a", (1, 7), Cat2SysRam, "")]);
}

#[test]
fn a_layer_without_a_size_is_rejected() {
    let model = ModelMetadata {
        layer_bytes: vec![LAYER, 0],
        ..model(2)
    };
    assert!(matches!(
        solve_llt(&model, &reference_cluster(), &no_margin()),
        Err(DmpError::InvalidModel(_))
    ));
}

#[test]
fn documented_example_payload_parses() {
    let payload = include_str!("../../../example_payload.json");
    let handshake: WorkerHandshake = serde_json::from_str(payload).unwrap();
    assert_eq!(handshake.memory_tiers[0].category(), Cat2SysRam);
}
