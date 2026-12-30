use std::net::IpAddr;

use dmp_core::proto::{NetworkTelemetry, WifiGeneration};
use tokio::task::spawn_blocking;

use super::{
    ANY_REMOTE,
    system_calls::{self, Interface, InterfaceKind, WifiDetails},
};
use crate::ProbeError;

pub(crate) async fn link_telemetry(host: Option<IpAddr>) -> Result<NetworkTelemetry, ProbeError> {
    let interface = system_calls::outgoing_interface(host.unwrap_or(ANY_REMOTE))
        .map_err(|_| ProbeError::NoRoute)?;
    let wifi = match interface.kind {
        InterfaceKind::Wifi => system_calls::wifi_details(&interface),
        _ => None,
    };
    Ok(describe_link(&interface, wifi))
}

fn describe_link(interface: &Interface, wifi: Option<WifiDetails>) -> NetworkTelemetry {
    let rate = u32::try_from(interface.transmit_bits_per_second / 1_000_000).unwrap_or(u32::MAX);
    match interface.kind {
        InterfaceKind::Loopback => NetworkTelemetry::default(),
        InterfaceKind::Ethernet => NetworkTelemetry {
            link_type: WifiGeneration::Wired.into(),
            phy_rate_mbps: rate,
            ..Default::default()
        },
        InterfaceKind::Wifi => {
            // Recent versions of Windows keep these private unless location access is on.
            let details = wifi.unwrap_or(WifiDetails {
                generation: WifiGeneration::Unspecified,
                bssid: String::new(),
            });
            NetworkTelemetry {
                link_type: details.generation.into(),
                phy_rate_mbps: rate,
                wireless_hops: 1,
                associated_ap_bssid: details.bssid,
                ..Default::default()
            }
        }
        // A VPN or other tunnel may be running over Wi-Fi, so assume that it is.
        InterfaceKind::Other => NetworkTelemetry {
            wireless_hops: 1,
            ..Default::default()
        },
    }
}

/// Returns 0, meaning unknown, for IPv6 hosts, which are not measured yet.
pub(crate) async fn measure_rtt(host: IpAddr) -> Result<u32, ProbeError> {
    let IpAddr::V4(address) = host else {
        return Ok(0);
    };
    // The call waits for the answer, so it needs a thread of its own.
    spawn_blocking(move || system_calls::ping(address))
        .await
        .ok()
        .flatten()
        .ok_or(ProbeError::HostUnreachable(host))
}

#[cfg(test)]
mod tests {
    use std::net::Ipv4Addr;

    use super::*;

    fn interface(kind: InterfaceKind) -> Interface {
        Interface {
            kind,
            transmit_bits_per_second: 866_700_000,
            id: Default::default(),
        }
    }

    #[test]
    fn wifi_counts_as_a_hop_even_when_its_details_are_private() {
        let link = describe_link(&interface(InterfaceKind::Wifi), None);
        assert_eq!((link.wireless_hops, link.phy_rate_mbps), (1, 866));
    }

    #[test]
    fn ethernet_is_wired() {
        let link = describe_link(&interface(InterfaceKind::Ethernet), None);
        assert_eq!(link.link_type(), WifiGeneration::Wired);
        assert_eq!(link.wireless_hops, 0);
    }

    #[tokio::test]
    async fn this_machine_answers_itself_without_a_hop() {
        let local = IpAddr::V4(Ipv4Addr::LOCALHOST);
        assert_eq!(link_telemetry(Some(local)).await.unwrap().wireless_hops, 0);
        measure_rtt(local).await.unwrap();
    }
}
