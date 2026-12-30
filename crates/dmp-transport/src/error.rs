use std::{io, net::SocketAddr};

use thiserror::Error;

#[derive(Debug, Error)]
pub enum TransportError {
    #[error("control socket failed: {0}")]
    Socket(#[from] io::Error),
    #[error("no word from host {0} within the timeout")]
    HostLost(SocketAddr),
    #[error("control message is {0} bytes, which is too large for one datagram")]
    MessageTooLarge(usize),
}
