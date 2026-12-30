//! llama.cpp, built with `-DGGML_RPC=ON`.

mod flags;
mod gguf;
mod host;
mod worker;

pub use flags::split_flags;
pub use gguf::{GgufError, read_metadata};
pub use host::{LlamaServer, LlamaServerEvent};
pub use worker::RpcServer;
