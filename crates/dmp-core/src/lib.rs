//! Shared DMP types, memory tier rules, and the Layer Location Table solver.

mod error;
mod memory;
mod scheduler;
mod types;

#[cfg(test)]
mod tests;

/// Types generated from `proto/dmp/v1`, with proto3 JSON support.
#[allow(clippy::all)] // generated code
pub mod proto {
    include!(concat!(env!("OUT_DIR"), "/dmp.v1.rs"));
    include!(concat!(env!("OUT_DIR"), "/dmp.v1.serde.rs"));
}

pub use error::DmpError;
pub use scheduler::{SolverConfig, solve_llt, validate_handshake};
pub use types::ModelMetadata;
