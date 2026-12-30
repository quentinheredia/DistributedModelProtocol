use dmp_core::proto::DeviceTelemetry;
use sysinfo::{MINIMUM_CPU_UPDATE_INTERVAL, System};
use tokio::time::sleep;

use crate::{ProbeError, command, ensure_supported, macos};

/// Collects processor, thermal and battery state. CPU use is one short sample; a
/// rolling average needs a long-running worker.
pub async fn collect_device_telemetry() -> Result<DeviceTelemetry, ProbeError> {
    ensure_supported()?;
    let battery = command::run("/usr/bin/pmset", &["-g", "batt"]).await?;
    let mut system = System::new()?;
    system.refresh_cpu_usage();
    sleep(MINIMUM_CPU_UPDATE_INTERVAL).await;
    system.refresh_cpu_usage();
    Ok(DeviceTelemetry {
        soc_or_cpu_model: cpu_model(&system),
        cpu_utilization_pct: system.global_cpu_usage(),
        thermal_throttling: macos::is_thermally_throttled(),
        battery_powered: battery.contains("'Battery Power'"),
        battery_level_pct: battery_level(&battery).unwrap_or(0),
    })
}

pub(crate) fn cpu_model(system: &System) -> String {
    system
        .cpus()
        .first()
        .map(|cpu| cpu.brand().trim().to_owned())
        .unwrap_or_default()
}

/// Reads the charge from `pmset -g batt`; desktops have no battery line.
fn battery_level(pmset: &str) -> Option<u32> {
    let (before, _) = pmset.split_once('%')?;
    before.split_whitespace().last()?.parse().ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn battery_level_is_read_from_pmset() {
        let output = "Now drawing from 'AC Power'\n -InternalBattery-0 (id=1)\t80%; AC attached;";
        assert_eq!(battery_level(output), Some(80));
    }

    #[test]
    fn a_desktop_has_no_battery_level() {
        assert_eq!(battery_level("Now drawing from 'AC Power'\n"), None);
    }
}
