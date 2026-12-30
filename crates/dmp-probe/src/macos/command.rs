use std::time::Duration;

use tokio::{process::Command, time::timeout};

use crate::ProbeError;

const COMMAND_TIMEOUT: Duration = Duration::from_secs(3);

/// Runs a system tool and returns its standard output, or an error if it fails or hangs.
pub(crate) async fn run(program: &'static str, args: &[&str]) -> Result<String, ProbeError> {
    let running = Command::new(program)
        .args(args)
        .env("LC_ALL", "C")
        .kill_on_drop(true)
        .output();
    let output = timeout(COMMAND_TIMEOUT, running)
        .await
        .map_err(|_| ProbeError::CommandTimeout { program })?
        .map_err(|source| ProbeError::CommandIo { program, source })?;
    if !output.status.success() {
        return Err(ProbeError::CommandFailed {
            program,
            stderr: String::from_utf8_lossy(&output.stderr).trim().to_owned(),
        });
    }
    Ok(String::from_utf8_lossy(&output.stdout).into_owned())
}
