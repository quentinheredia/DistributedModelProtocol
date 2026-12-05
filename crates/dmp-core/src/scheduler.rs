//! Goal: Compute a deterministic Layer Location Table for heterogeneous workers.
//! Required types: SolverConfig.
//! Required functions: solve_llt(model_meta, workers, config); validate cluster
//! capacity; exclude Cat 4; reserve safety margin; weight assignments by memory
//! bandwidth and hop count; and produce contiguous layer assignments.
