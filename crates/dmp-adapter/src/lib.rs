//! Runs the inference engine on behalf of DMP. Only llama.cpp is supported so far: an
//! `rpc-server` on each Worker, and a `llama-server` on the Host that uses them.

mod error;
pub mod llama;
mod shutdown;

pub use error::AdapterError;
pub use shutdown::shutdown_signal;
