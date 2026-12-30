use std::net::{IpAddr, SocketAddr};

use dmp_core::proto::{NetworkTelemetry, WifiGeneration};

use crate::{ProbeError, command, ensure_supported, macos};

const LOOPBACK: &str = "lo0";

pub(crate) struct WifiLink {
    pub(crate) generation: WifiGeneration,
    pub(crate) rate_mbps: u32,
    pub(crate) bssid: String,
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
        telemetry.rtt_microseconds = measure_rtt(host).await?;
    }
    Ok(telemetry)
}

/// Describes the link towards `host` without sending anything over it.
pub async fn collect_link_telemetry(host: Option<IpAddr>) -> Result<NetworkTelemetry, ProbeError> {
    ensure_supported()?;
    let interface = outgoing_interface(host).await?;
    describe_link(&interface).await
}

async fn outgoing_interface(host: Option<IpAddr>) -> Result<String, ProbeError> {
    let address = host.map(|ip| ip.to_string());
    let args = match (&host, &address) {
        (Some(IpAddr::V6(_)), Some(ip)) => vec!["-n", "get", "-inet6", ip],
        (_, Some(ip)) => vec!["-n", "get", ip],
        _ => vec!["-n", "get", "default"],
    };
    match command::run("/sbin/route", &args).await {
        Ok(output) => parse_interface(&output).ok_or(ProbeError::NoRoute),
        Err(ProbeError::CommandFailed { .. }) => Err(ProbeError::NoRoute),
        Err(error) => Err(error),
    }
}

async fn describe_link(interface: &str) -> Result<NetworkTelemetry, ProbeError> {
    if let Some(wifi) = macos::wifi_link(interface) {
        return Ok(NetworkTelemetry {
            link_type: wifi.generation.into(),
            phy_rate_mbps: wifi.rate_mbps,
            wireless_hops: 1,
            associated_ap_bssid: wifi.bssid,
            ..Default::default()
        });
    }
    if interface.starts_with("en") {
        let details = command::run("/sbin/ifconfig", &[interface]).await?;
        return Ok(NetworkTelemetry {
            link_type: WifiGeneration::Wired.into(),
            phy_rate_mbps: parse_ethernet_rate(&details).unwrap_or(0),
            ..Default::default()
        });
    }
    // A VPN or other tunnel may be running over Wi-Fi, so assume that it is.
    Ok(NetworkTelemetry {
        wireless_hops: u32::from(interface != LOOPBACK),
        ..Default::default()
    })
}

async fn measure_rtt(host: IpAddr) -> Result<u32, ProbeError> {
    let program = match host {
        IpAddr::V4(_) => "/sbin/ping",
        IpAddr::V6(_) => "/sbin/ping6",
    };
    let address = host.to_string();
    match command::run(program, &["-n", "-c", "3", "-i", "0.2", &address]).await {
        Ok(output) => parse_average_rtt(&output).ok_or(ProbeError::HostUnreachable(host)),
        Err(ProbeError::CommandFailed { .. } | ProbeError::CommandTimeout { .. }) => {
            Err(ProbeError::HostUnreachable(host))
        }
        Err(error) => Err(error),
    }
}

fn parse_interface(route: &str) -> Option<String> {
    route
        .lines()
        .find_map(|line| line.trim().strip_prefix("interface: "))
        .map(str::to_owned)
}

/// Reads the speed from a line such as `media: autoselect (2500Base-T <full-duplex>)`.
fn parse_ethernet_rate(ifconfig: &str) -> Option<u32> {
    let media = ifconfig
        .lines()
        .find_map(|line| line.trim().strip_prefix("media: "))?
        .to_ascii_lowercase();
    let speed = media.split_once("base")?.0.rsplit([' ', '(']).next()?;
    match speed.strip_suffix('g') {
        Some(gigabits) => Some((gigabits.parse::<f64>().ok()? * 1_000.0) as u32),
        None => speed.parse().ok(),
    }
}

/// Reads the average, in microseconds, from ping's `min/avg/max` summary line.
fn parse_average_rtt(ping: &str) -> Option<u32> {
    let summary = ping.lines().find(|line| line.contains("min/avg/max"))?;
    let average_ms: f64 = summary
        .split_once(" = ")?
        .1
        .split('/')
        .nth(1)?
        .parse()
        .ok()?;
    Some((average_ms * 1_000.0).round() as u32)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn interface_is_read_from_route() {
        assert_eq!(
            parse_interface("  route to: default\n  interface: en0\n").as_deref(),
            Some("en0")
        );
    }

    #[test]
    fn ethernet_rates_are_read_in_every_notation() {
        for (media, expected) in [
            ("1000baseT <full-duplex>", Some(1_000)),
            ("2500Base-T <full-duplex>", Some(2_500)),
            ("10Gbase-T <full-duplex>", Some(10_000)),
            ("none", None),
        ] {
            let output = format!("en7: flags\n\tmedia: autoselect ({media})\n");
            assert_eq!(parse_ethernet_rate(&output), expected, "{media}");
        }
    }

    #[test]
    fn average_rtt_is_read_for_ipv4_and_ipv6() {
        for summary in [
            "round-trip min/avg/max/stddev = 0.066/3.4/9.119/0.026 ms",
            "round-trip min/avg/max/std-dev = 0.066/3.400/9.119/0.026 ms",
        ] {
            assert_eq!(parse_average_rtt(summary), Some(3_400));
        }
    }
}
