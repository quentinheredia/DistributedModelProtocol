//! Hardware and network telemetry for the local machine. Only macOS is supported so far.

mod command;
mod device;
mod error;
#[cfg(target_os = "macos")]
mod macos;
mod memory;
mod network;

pub use device::collect_device_telemetry;
pub use error::ProbeError;
pub use memory::collect_memory_tiers;
pub use network::{collect_link_telemetry, collect_network_telemetry};

#[cfg(target_os = "macos")]
fn ensure_supported() -> Result<(), ProbeError> {
    Ok(())
}

#[cfg(not(target_os = "macos"))]
fn ensure_supported() -> Result<(), ProbeError> {
    Err(ProbeError::UnsupportedPlatform(std::env::consts::OS))
}

/// Stand-ins that let the crate compile elsewhere; `ensure_supported` fails first.
#[cfg(not(target_os = "macos"))]
mod macos {
    use crate::network::WifiLink;

    pub(crate) fn wifi_link(_interface: &str) -> Option<WifiLink> {
        None
    }

    pub(crate) fn is_thermally_throttled() -> bool {
        false
    }
}
