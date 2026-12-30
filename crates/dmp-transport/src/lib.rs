//! Control-plane heartbeats between Host and Workers. Tensor relay and activation
//! compression are still to come.

pub mod control;
mod error;

#[cfg(test)]
mod tests;

pub use error::TransportError;
