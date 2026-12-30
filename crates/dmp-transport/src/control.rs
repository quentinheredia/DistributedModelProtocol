//! UDP control plane. Workers send a heartbeat every few seconds and the Host answers
//! each one with the current Layer Location Table, so a lost datagram is repaired by the
//! next heartbeat and no idle connection has to stay open.
//!
//! Messages are neither encrypted nor authenticated: use it on trusted networks only.

pub(crate) mod codec;
mod host;
mod registry;
mod worker;

use std::time::Duration;

pub use host::{HostEvent, run_host};
pub use registry::{Registry, Rejection};
pub use worker::{WorkerEvent, WorkerLink};

#[derive(Debug, Clone, Copy)]
pub struct ControlTimings {
    pub heartbeat_interval: Duration,
    /// Silence after which the other side is considered gone.
    pub peer_timeout: Duration,
}

impl Default for ControlTimings {
    fn default() -> Self {
        Self {
            heartbeat_interval: Duration::from_secs(5),
            peer_timeout: Duration::from_secs(16),
        }
    }
}
