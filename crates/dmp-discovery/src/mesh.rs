//! Finds the Host on the local network with mDNS (DNS-SD), so no addresses have to be
//! typed in. Announcements are not authenticated.

use std::{net::SocketAddr, time::Duration};

use mdns_sd::{IfKind, ServiceDaemon, ServiceEvent, ServiceInfo};
use tokio::time::timeout;

use crate::DiscoveryError;

const SERVICE_TYPE: &str = "_dmp._udp.local.";
const CLUSTER_KEY: &str = "cluster";

/// Announces a Host for as long as it is kept alive.
pub struct Advertisement {
    daemon: ServiceDaemon,
    fullname: String,
}

impl Advertisement {
    /// Announces that the Host of `cluster` listens for heartbeats on `control_port`.
    pub fn start(cluster: &str, control_port: u16) -> Result<Self, DiscoveryError> {
        // The process ID keeps names unique without revealing the computer's name.
        let name = format!("dmp-{}", std::process::id());
        let service = ServiceInfo::new(
            SERVICE_TYPE,
            &name,
            &format!("{name}.local."),
            "",
            control_port,
            &[(CLUSTER_KEY, cluster)][..],
        )?
        .enable_addr_auto();
        let fullname = service.get_fullname().to_owned();
        let daemon = start_daemon()?;
        daemon.register(service)?;
        Ok(Self { daemon, fullname })
    }
}

impl Drop for Advertisement {
    fn drop(&mut self) {
        // Best effort: if the goodbye is lost, the record simply times out.
        if let Ok(done) = self.daemon.unregister(&self.fullname) {
            let _ = done.recv_timeout(Duration::from_millis(500));
        }
        let _ = self.daemon.shutdown();
    }
}

/// Starts mDNS without loopback. A Host on the same machine would otherwise answer there
/// first, with an address that is useless to the rest of the cluster.
fn start_daemon() -> Result<ServiceDaemon, DiscoveryError> {
    let daemon = ServiceDaemon::new()?;
    daemon.disable_interface(vec![IfKind::LoopbackV4, IfKind::LoopbackV6])?;
    Ok(daemon)
}

/// Looks for the Host of `cluster` and returns every IPv4 address it announced. A Host
/// with several interfaces may announce some that this machine cannot reach.
pub async fn find_host(
    cluster: &str,
    patience: Duration,
) -> Result<Vec<SocketAddr>, DiscoveryError> {
    let daemon = start_daemon()?;
    let events = daemon.browse(SERVICE_TYPE)?;
    let search = async {
        while let Ok(event) = events.recv_async().await {
            let ServiceEvent::ServiceResolved(service) = event else {
                continue;
            };
            if service.get_property_val_str(CLUSTER_KEY) != Some(cluster) {
                continue;
            }
            let mut addresses: Vec<SocketAddr> = service
                .get_addresses_v4()
                .into_iter()
                // The daemon can still pick up loopback records announced by others.
                .filter(|ip| !ip.is_loopback())
                .map(|ip| SocketAddr::from((ip, service.get_port())))
                .collect();
            if !addresses.is_empty() {
                addresses.sort();
                return Some(addresses);
            }
        }
        None
    };
    let found = timeout(patience, search).await.ok().flatten();
    let _ = daemon.shutdown();
    found.ok_or_else(|| DiscoveryError::NotFound(cluster.to_owned()))
}
