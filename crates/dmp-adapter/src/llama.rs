//! llama.cpp, built with `-DGGML_RPC=ON`.

mod flags;
mod host;
mod worker;

pub use flags::split_flags;
pub use host::{LlamaServer, LlamaServerEvent};
pub use worker::RpcServer;
