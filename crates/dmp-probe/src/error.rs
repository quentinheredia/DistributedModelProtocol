use std::net::IpAddr;

use thiserror::Error;

#[derive(Debug, Error)]
pub enum ProbeError {
    #[error("hardware probing is not supported on {0} yet")]
    UnsupportedPlatform(&'static str),
    #[error("could not read system information: {0}")]
    SystemInfo(#[from] sysinfo::Error),
    #[error("could not run {program}: {source}")]
    CommandIo {
        program: &'static str,
        source: std::io::Error,
    },
    #[error("{program} failed: {stderr}")]
    CommandFailed {
        program: &'static str,
        stderr: String,
    },
    #[error("{program} did not finish in time")]
    CommandTimeout { program: &'static str },
    #[error("no network route to the host")]
    NoRoute,
    #[error("host {0} did not answer ping")]
    HostUnreachable(IpAddr),
}
