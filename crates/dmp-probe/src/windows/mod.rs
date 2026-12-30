mod memory;
mod network;
mod system_calls;

use std::net::IpAddr;

pub(crate) use memory::memory_tiers;
pub(crate) use network::{link_telemetry, measure_rtt};

use crate::{Battery, ProbeError};

pub(crate) async fn battery() -> Result<Battery, ProbeError> {
    Ok(system_calls::battery()?)
}

/// Windows has no general way for an ordinary program to ask this.
pub(crate) fn is_thermally_throttled() -> bool {
    false
}

/// Any public address will do to find the default route, as nothing is sent to it.
/// This one is reserved for documentation (RFC 5737).
const ANY_REMOTE: IpAddr = IpAddr::V4(std::net::Ipv4Addr::new(192, 0, 2, 1));
