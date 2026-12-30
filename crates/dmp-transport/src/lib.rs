//! Control-plane heartbeats between Host and Workers, and the proxy that carries tensor
//! traffic. Activation compression is still to come.

pub mod control;
mod error;
pub mod relay;

#[cfg(test)]
mod tests;

pub use error::TransportError;
