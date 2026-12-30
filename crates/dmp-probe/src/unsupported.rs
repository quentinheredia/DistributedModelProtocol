//! Lets the workspace compile on platforms that cannot be probed yet.

use std::{env::consts::OS, net::IpAddr};

use dmp_core::proto::{MemoryTier, NetworkTelemetry};

use crate::{Battery, ComputeDevice, ProbeError};

pub(crate) async fn memory_tiers(_: &ComputeDevice) -> Result<Vec<MemoryTier>, ProbeError> {
    Err(ProbeError::UnsupportedPlatform(OS))
}

pub(crate) async fn link_telemetry(_: Option<IpAddr>) -> Result<NetworkTelemetry, ProbeError> {
    Err(ProbeError::UnsupportedPlatform(OS))
}

pub(crate) async fn measure_rtt(_: IpAddr) -> Result<u32, ProbeError> {
    Err(ProbeError::UnsupportedPlatform(OS))
}

pub(crate) async fn battery() -> Result<Battery, ProbeError> {
    Err(ProbeError::UnsupportedPlatform(OS))
}

pub(crate) fn is_thermally_throttled() -> bool {
    false
}
