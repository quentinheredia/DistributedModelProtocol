use std::{
    collections::VecDeque,
    net::{Ipv4Addr, SocketAddr},
    path::{Path, PathBuf},
    process::Stdio,
    time::Duration,
};

use tokio::{
    io::{AsyncBufReadExt, BufReader},
    net::{TcpListener, TcpStream},
    process::{Child, Command},
    task::JoinHandle,
    time::{Instant, sleep},
};

use crate::AdapterError;

/// Starting a GPU backend for the first time can take several seconds.
const START_TIMEOUT: Duration = Duration::from_secs(30);
const READY_POLL_INTERVAL: Duration = Duration::from_millis(50);
const ERROR_LINES_KEPT: usize = 5;

/// A local llama.cpp `rpc-server`, stopped when dropped.
///
/// It listens on loopback only, because it has no access control of its own.
pub struct RpcServer {
    program: PathBuf,
    child: Child,
    address: SocketAddr,
    last_errors: JoinHandle<VecDeque<String>>,
}

impl RpcServer {
    /// Starts the server on a free port and waits until it accepts connections.
    pub async fn start(program: &Path) -> Result<Self, AdapterError> {
        let address = free_loopback_address().await?;
        let mut child = Command::new(program)
            .args(["--host", &address.ip().to_string()])
            .args(["--port", &address.port().to_string()])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .kill_on_drop(true)
            .spawn()
            .map_err(|source| AdapterError::Spawn {
                program: program.to_owned(),
                source,
            })?;
        let stderr = child.stderr.take().expect("stderr was piped");
        let last_errors = tokio::spawn(async move {
            // Reading continuously also keeps the server from blocking on a full pipe.
            let mut lines = BufReader::new(stderr).lines();
            let mut kept = VecDeque::new();
            while let Ok(Some(line)) = lines.next_line().await {
                if kept.len() == ERROR_LINES_KEPT {
                    kept.pop_front();
                }
                kept.push_back(line);
            }
            kept
        });
        let mut server = Self {
            program: program.to_owned(),
            child,
            address,
            last_errors,
        };
        tokio::select! {
            ready = server_is_listening(address) => if ready {
                Ok(server)
            } else {
                Err(AdapterError::NotReady { program: program.to_owned() })
            },
            error = server.stopped() => Err(error),
        }
    }

    pub fn address(&self) -> SocketAddr {
        self.address
    }

    /// Waits for the server to stop by itself, which it is not supposed to do.
    pub async fn stopped(&mut self) -> AdapterError {
        match self.child.wait().await {
            Ok(status) => {
                let lines = (&mut self.last_errors).await.unwrap_or_default();
                AdapterError::Exited {
                    program: self.program.clone(),
                    status,
                    output: Vec::from(lines).join("; "),
                }
            }
            Err(error) => error.into(),
        }
    }
}

/// Another program could take the port before the server does. That is unlikely, and
/// then the server exits with an error and is started again.
async fn free_loopback_address() -> Result<SocketAddr, AdapterError> {
    let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).await?;
    Ok(listener.local_addr()?)
}

async fn server_is_listening(address: SocketAddr) -> bool {
    let deadline = Instant::now() + START_TIMEOUT;
    while Instant::now() < deadline {
        if TcpStream::connect(address).await.is_ok() {
            return true;
        }
        sleep(READY_POLL_INTERVAL).await;
    }
    false
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;

    #[tokio::test]
    async fn a_missing_program_is_reported() {
        let result = RpcServer::start(Path::new("/nonexistent/rpc-server")).await;
        assert!(matches!(result, Err(AdapterError::Spawn { .. })));
    }

    #[tokio::test]
    async fn the_reason_for_a_failed_start_is_reported() {
        let program = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fake-crash.sh");
        let Err(error) = RpcServer::start(Path::new(program)).await else {
            panic!("the server should not have started");
        };
        assert!(error.to_string().contains("no usable device"), "{error}");
    }
}
