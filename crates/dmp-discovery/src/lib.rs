//! Finding the Host. Only discovery on the local network exists so far; BLE and
//! Wireless LAN Controller discovery are still to come.

mod error;
pub mod mesh;

pub use error::DiscoveryError;
