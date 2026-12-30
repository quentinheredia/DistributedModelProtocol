//! Hardware and network telemetry for the local machine, on macOS and Windows so far.

mod error;

#[cfg_attr(target_os = "macos", path = "macos/mod.rs")]
#[cfg_attr(windows, path = "windows/mod.rs")]
#[cfg_attr(not(any(target_os = "macos", windows)), path = "unsupported.rs")]
mod platform;

use std::net::{IpAddr, SocketAddr};

use dmp_core::proto::{DeviceTelemetry, MemoryTier, NetworkTelemetry};
use sysinfo::{MINIMUM_CPU_UPDATE_INTERVAL, System};
use tokio::time::sleep;

pub use error::ProbeError;

/// The device that will run the layers. It decides which memory counts on machines where
/// the GPU has memory of its own, because layers cannot be split between the two.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ComputeDevice {
    /// Not known, so all memory is reported.
    Any,
    Cpu,
    Gpu {
        label: String,
        total_bytes: u64,
        available_bytes: u64,
    },
}

struct Battery {
    in_use: bool,
    /// 0 when there is no battery.
    level_pct: u32,
}

/// Probes the memory that `device` can use and classifies it into Categories 1-3.
pub async fn collect_memory_tiers(device: &ComputeDevice) -> Result<Vec<MemoryTier>, ProbeError> {
    platform::memory_tiers(device).await
}

/// Measures the link that carries traffic to `host_addr`, or the default route if absent.
///
/// `rtt_microseconds` is 0 when no host is given. A Wi-Fi link counts as one hop, since
/// a node cannot see mesh relays behind its access point.
pub async fn collect_network_telemetry(
    host_addr: Option<SocketAddr>,
) -> Result<NetworkTelemetry, ProbeError> {
    let host = host_addr.map(|addr| addr.ip());
    let mut telemetry = collect_link_telemetry(host).await?;
    if let Some(host) = host {
        telemetry.rtt_microseconds = platform::measure_rtt(host).await?;
    }
    Ok(telemetry)
}

/// Describes the link towards `host` without sending anything over it.
pub async fn collect_link_telemetry(host: Option<IpAddr>) -> Result<NetworkTelemetry, ProbeError> {
    platform::link_telemetry(host).await
}

/// Collects processor, thermal and battery state. CPU use is one short sample; a
/// rolling average needs a long-running worker.
pub async fn collect_device_telemetry() -> Result<DeviceTelemetry, ProbeError> {
    let battery = platform::battery().await?;
    let mut system = System::new()?;
    system.refresh_cpu_usage();
    sleep(MINIMUM_CPU_UPDATE_INTERVAL).await;
    system.refresh_cpu_usage();
    Ok(DeviceTelemetry {
        soc_or_cpu_model: cpu_model(&system),
        cpu_utilization_pct: system.global_cpu_usage(),
        thermal_throttling: platform::is_thermally_throttled(),
        battery_powered: battery.in_use,
        battery_level_pct: battery.level_pct,
    })
}

fn cpu_model(system: &System) -> String {
    system
        .cpus()
        .first()
        .map(|cpu| cpu.brand().trim().to_owned())
        .unwrap_or_default()
}
