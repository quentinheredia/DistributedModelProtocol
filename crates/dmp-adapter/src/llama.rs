//! llama.cpp, built with `-DGGML_RPC=ON`.

mod context;
mod estimate;
mod flags;
mod gguf;
mod host;
mod worker;

pub use context::{CacheType, ContextOptions, planned_option};
pub use flags::split_flags;
pub use gguf::{GgufError, read_metadata};
pub use host::{LlamaServer, LlamaServerEvent};
pub use worker::RpcServer;
