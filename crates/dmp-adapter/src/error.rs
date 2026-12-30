use std::{io, path::PathBuf, process::ExitStatus};

use thiserror::Error;

#[derive(Debug, Error)]
pub enum AdapterError {
    #[error("could not start {}: {source}", program.display())]
    Spawn { program: PathBuf, source: io::Error },
    #[error("{} stopped ({status}): {output}", program.display())]
    Exited {
        program: PathBuf,
        status: ExitStatus,
        /// The last lines it wrote to standard error.
        output: String,
    },
    #[error("{} did not start listening in time", program.display())]
    NotReady { program: PathBuf },
    #[error(
        "{} offers {}, but DMP can only use one device; choose it with --rpc-device",
        program.display(),
        devices.join(", ")
    )]
    SeveralDevices {
        program: PathBuf,
        devices: Vec<String>,
    },
    #[error("runtime process failed: {0}")]
    Process(#[from] io::Error),
}
