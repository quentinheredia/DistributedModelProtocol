//! llama.cpp, built with `-DGGML_RPC=ON`.

mod context;
mod device;
mod estimate;
mod flags;
mod gguf;
mod host;
mod worker;

pub use context::{CacheType, ContextOptions, planned_option};
pub use device::RpcDevice;
pub use flags::split_flags;
pub use gguf::{GgufError, read_metadata};
pub use host::{LlamaServer, LlamaServerEvent};
pub use worker::RpcServer;

/// Finds a stand-in for a llama.cpp program in the `tests` folder.
#[cfg(test)]
fn fake_program(name: &str) -> std::path::PathBuf {
    let extension = if cfg!(windows) { "cmd" } else { "sh" };
    std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join(name)
        .with_extension(extension)
}
