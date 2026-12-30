//! Calls into Apple frameworks. This is the only module allowed to use `unsafe`.
#![allow(unsafe_code)]

use dmp_core::proto::WifiGeneration;
use objc2_core_wlan::{CWPHYMode, CWWiFiClient};
use objc2_foundation::{NSProcessInfo, NSProcessInfoThermalState, NSString};

pub(super) struct WifiLink {
    pub(super) generation: WifiGeneration,
    pub(super) rate_mbps: u32,
    pub(super) bssid: String,
}

/// `kCWPHYMode11be`, which the bindings do not name yet.
const MODE_11BE: CWPHYMode = CWPHYMode(7);

/// Returns the link state if `interface` is a Wi-Fi interface.
pub(super) fn wifi_link(interface: &str) -> Option<WifiLink> {
    let name = NSString::from_str(interface);
    // SAFETY: these are plain property reads with no preconditions. Every object is
    // retained by the bindings and stays on this thread.
    unsafe {
        let client = CWWiFiClient::sharedWiFiClient();
        let is_wifi = client.interfaceNames()?.iter().any(|known| known == name);
        if !is_wifi {
            return None;
        }
        let wifi = client.interfaceWithName(Some(&name))?;
        Some(WifiLink {
            generation: generation(wifi.activePHYMode()),
            rate_mbps: wifi.transmitRate() as u32,
            // macOS returns nothing here unless the app has Location permission.
            bssid: wifi.bssid().map(|b| b.to_string()).unwrap_or_default(),
        })
    }
}

/// Wi-Fi 4 and older have no value in the DMP schema, so they are unspecified.
fn generation(mode: CWPHYMode) -> WifiGeneration {
    match mode {
        CWPHYMode::Mode11ac => WifiGeneration::Wifi5,
        CWPHYMode::Mode11ax => WifiGeneration::Wifi6,
        MODE_11BE => WifiGeneration::Wifi7,
        _ => WifiGeneration::Unspecified,
    }
}

pub(crate) fn is_thermally_throttled() -> bool {
    matches!(
        NSProcessInfo::processInfo().thermalState(),
        NSProcessInfoThermalState::Serious | NSProcessInfoThermalState::Critical
    )
}
