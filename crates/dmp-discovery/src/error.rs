use thiserror::Error;

#[derive(Debug, Error)]
pub enum DiscoveryError {
    #[error("mDNS failed: {0}")]
    Mdns(#[from] mdns_sd::Error),
    #[error("no host for cluster {0:?} was found on this network")]
    NotFound(String),
}
